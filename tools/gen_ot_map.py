#!/usr/bin/env python3
"""
Surgical 3-Tier Memory Partitioner for Qwen4-35B-A3B on 4 GB VRAM + 16 GB DDR5 + NVMe SSD.

Reads ONLY the GGUF header + tensor info table (zero weight loading) and generates
exact `-ot` (--override-tensor) regex rules and `--moe-cache-mib` budgets tailored to
configs/hardware_profile.json.

Tiers:
  Tier 1 (RTX 2050 VRAM <= 3.6 GB):
    - Embeddings, lm_head, hc_head_*
    - All 40 layers: Gated DeltaNet + QSA attention + hyper-connections + PLE mixer
    - All 40 shared experts + routers + native MTP/NextN head
    - Compressed KV (10 QSA layers @ q4_0) + DeltaNet state + CUDA compute buffer
    - Remaining ~1.5-1.7 GB filled with top 15-18% hottest routed experts
      (via ik_llama.cpp per-expert --moe-cache-mib AND/OR hot-layer -ot pinning)
  Tier 2 (16 GB DDR5 RAM, --no-mmap --mlock + HugePages):
    - Cold routed experts (CPU SIMD repacked)
  Tier 3 (NVMe SSD):
    - 20.5B Engram N-gram table (per_layer_token_embd.weight via --ple-file --defer-ple)
"""

import argparse
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# GGML type block sizes and bytes per block (for exact tensor size calculation)
# (block_size, type_size_bytes)
GGML_TYPE_INFO: Dict[int, Tuple[str, int, int]] = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",    32,  18),
    3:  ("Q4_1",    32,  20),
    6:  ("Q5_0",    32,  22),
    7:  ("Q5_1",    32,  24),
    8:  ("Q8_0",    32,  34),
    9:  ("Q8_1",    32,  36),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    12: ("Q4_K",    256, 144),
    13: ("Q5_K",    256, 176),
    14: ("Q6_K",    256, 210),
    15: ("Q8_K",    256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",  32,  18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    24: ("I8",      1,   1),
    25: ("I16",     1,   2),
    26: ("I32",     1,   4),
    27: ("I64",     1,   8),
    28: ("F64",     1,   8),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",    1,   2),
    # ik_llama.cpp extended IQK types (approximate bpw if encountered)
    34: ("TQ1_0",   256, 54),
    35: ("TQ2_0",   256, 66),
}

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
GGUF_VAL_SCALAR_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8, # UINT64
    11: 8, # INT64
    12: 8, # FLOAT64
}


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _skip_value(f, vtype: int) -> None:
    if vtype in GGUF_VAL_SCALAR_SIZES:
        f.seek(GGUF_VAL_SCALAR_SIZES[vtype], os.SEEK_CUR)
    elif vtype == 8:  # STRING
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in GGUF_VAL_SCALAR_SIZES:
            f.seek(count * GGUF_VAL_SCALAR_SIZES[elem_type], os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _read_scalar(f, vtype: int):
    fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if vtype in fmts:
        return struct.unpack(fmts[vtype], f.read(GGUF_VAL_SCALAR_SIZES[vtype]))[0]
    if vtype == 8:
        return _read_str(f)
    _skip_value(f, vtype)
    return None


def calc_tensor_bytes(dims: List[int], ggml_type: int) -> int:
    ne = 1
    for d in dims:
        ne *= d
    if ggml_type in GGML_TYPE_INFO:
        _, bs, ts = GGML_TYPE_INFO[ggml_type]
        return ((ne + bs - 1) // bs) * ts
    # Fallback estimate (~4 bits/weight) for unknown custom IQK quant IDs
    return max(32, (ne * 4) // 8)


def parse_gguf_header(path: Path) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Read ONLY the GGUF header, metadata KVs, and tensor info descriptors (zero weight I/O)."""
    meta: Dict[str, object] = {}
    tensors: List[Dict[str, object]] = []
    wanted_meta_suffixes = (
        "general.architecture",
        ".block_count",
        ".embedding_length",
        ".expert_count",
        ".expert_used_count",
        ".attention.head_count_kv",
        ".nextn_predict_layers",
    )

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path} is not a valid GGUF file (magic={magic!r})")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)

        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if any(key.endswith(s) for s in wanted_meta_suffixes):
                meta[key] = _read_scalar(f, vtype)
            else:
                _skip_value(f, vtype)

        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(n_dims)]
            ggml_type = _read_u32(f)
            offset = _read_u64(f)
            type_name = GGML_TYPE_INFO.get(ggml_type, (f"TYPE_{ggml_type}", 1, 1))[0]
            nbytes = calc_tensor_bytes(dims, ggml_type)
            tensors.append({
                "name": name,
                "dims": dims,
                "type_id": ggml_type,
                "type": type_name,
                "offset": offset,
                "bytes": nbytes,
            })

    return meta, tensors


def synthesize_qwen4_layout(quant: str = "IQ2_S") -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """
    Synthetic Qwen4-35B-A3B tensor layout matching ik_llama.cpp `qwen4exp` architecture
    (40 trunk layers + 1 MTP layer = 41 blocks, 256 experts, top-8, 1 shared expert,
    3:1 Gated DeltaNet : QSA, PLE Engram on layer 2). Used when weights are not yet on disk.
    """
    q_map = {"IQ2_S": 22, "IQ1_S": 19, "IQ4_NL": 20, "Q4_K": 12}
    exp_type = q_map.get(quant.upper(), 22)
    attn_type = 12  # Q4_K for attention / shared experts
    q8_type = 8     # Q8_0 for routers / small projections

    n_embd = 2048
    n_vocab = 248320
    n_layers = 40
    n_experts = 256
    n_ff_exp = 512
    n_ff_shexp = 1024

    meta = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": n_layers + 1,
        "qwen4exp.embedding_length": n_embd,
        "qwen4exp.expert_count": n_experts,
        "qwen4exp.expert_used_count": 8,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.nextn_predict_layers": 1,
    }
    tensors: List[Dict[str, object]] = []

    def add(name: str, dims: List[int], tid: int):
        tname = GGML_TYPE_INFO.get(tid, (f"TYPE_{tid}", 1, 1))[0]
        tensors.append({
            "name": name,
            "dims": dims,
            "type_id": tid,
            "type": tname,
            "offset": 0,
            "bytes": calc_tensor_bytes(dims, tid),
        })

    # Embeddings & output head
    add("token_embd.weight", [n_embd, n_vocab], attn_type)
    add("output.weight", [n_embd, n_vocab], attn_type)
    add("hc_head_norm.weight", [n_embd * 4], 0)
    add("hc_head_down.weight", [n_embd * 4, 256], 1)
    add("hc_head_up.weight", [256, n_embd * 4], 1)

    for i in range(n_layers + 1):
        # Hyper-connections
        add(f"blk.{i}.hc_attn_norm.weight", [n_embd * 4], 0)
        add(f"blk.{i}.hc_attn_down.weight", [n_embd * 4, 256], 1)
        add(f"blk.{i}.hc_attn_up.weight", [256, n_embd * 4], 1)
        add(f"blk.{i}.hc_ffn_norm.weight", [n_embd * 4], 0)
        add(f"blk.{i}.hc_ffn_down.weight", [n_embd * 4, 256], 1)
        add(f"blk.{i}.hc_ffn_up.weight", [256, n_embd * 4], 1)

        if i == 2:
            add(f"blk.{i}.ple_key.weight", [1024, n_embd * 4], attn_type)
            add(f"blk.{i}.ple_value.weight", [1024, n_embd], attn_type)
            add(f"blk.{i}.ple_conv1d.weight", [4, n_embd * 4], 0)

        if (i + 1) % 4 == 0:  # QSA layer (10/40)
            add(f"blk.{i}.attn_q.weight", [n_embd, 4096], attn_type)
            add(f"blk.{i}.attn_k.weight", [n_embd, 512], attn_type)
            add(f"blk.{i}.attn_v.weight", [n_embd, 512], attn_type)
            add(f"blk.{i}.attn_output.weight", [2048, n_embd], attn_type)
            add(f"blk.{i}.indexer_q_proj.weight", [n_embd, 512], q8_type)
            add(f"blk.{i}.indexer_k_proj.weight", [n_embd, 64], q8_type)
        else:  # Gated DeltaNet layer (30/40)
            add(f"blk.{i}.attn_qkv.weight", [n_embd, 4096], attn_type)
            add(f"blk.{i}.attn_gate.weight", [n_embd, 2048], attn_type)
            add(f"blk.{i}.ssm_conv1d.weight", [4, 4096], 0)
            add(f"blk.{i}.ssm_out.weight", [2048, n_embd], attn_type)

        # Router + Shared Expert
        add(f"blk.{i}.ffn_gate_inp.weight", [n_embd, n_experts], 0)
        add(f"blk.{i}.ffn_gate_shexp.weight", [n_embd, n_ff_shexp], attn_type)
        add(f"blk.{i}.ffn_up_shexp.weight", [n_embd, n_ff_shexp], attn_type)
        add(f"blk.{i}.ffn_down_shexp.weight", [n_ff_shexp, n_embd], attn_type)

        # Routed Experts (256 per layer)
        add(f"blk.{i}.ffn_gate_exps.weight", [n_embd, n_ff_exp, n_experts], exp_type)
        add(f"blk.{i}.ffn_up_exps.weight", [n_embd, n_ff_exp, n_experts], exp_type)
        add(f"blk.{i}.ffn_down_exps.weight", [n_ff_exp, n_embd, n_experts], exp_type)

    return meta, tensors


ROUTED_EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")
PLE_TABLE_RE = re.compile(r"^(per_layer_token_embd|ple\.token_embd)\.weight$")


def classify_tensors(tensors: List[Dict[str, object]]):
    always_gpu = []
    routed_by_layer: Dict[int, List[Dict[str, object]]] = {}
    ssd_engram = []

    for t in tensors:
        name = t["name"]
        if PLE_TABLE_RE.match(name):
            ssd_engram.append(t)
            continue
        m = ROUTED_EXP_RE.match(name)
        if m:
            layer = int(m.group(1))
            routed_by_layer.setdefault(layer, []).append(t)
            continue
        always_gpu.append(t)

    return always_gpu, routed_by_layer, ssd_engram


def estimate_kv_and_runtime_mib(ctx_size: int, kv_type: str = "q4_0", n_qsa_layers: int = 10) -> int:
    # Qwen4-35B-A3B has only 10 QSA layers with 2 KV heads (head_dim=256)
    bytes_per_elem = {"f16": 2.0, "q8_0": 1.06, "q4_0": 0.56, "iq4_nl": 0.56, "tq2_0": 0.30}.get(kv_type, 0.56)
    kv_bytes = n_qsa_layers * 2 * (2 * 256) * ctx_size * bytes_per_elem
    # Plus 30 Gated DeltaNet recurrent states (fixed size, independent of ctx_size: ~24 MiB total)
    deltanet_state_mib = 24
    # Plus CUDA compute graph scratch + cuBLAS workspace
    cuda_scratch_mib = 320
    return int(math.ceil(kv_bytes / (1024 * 1024))) + deltanet_state_mib + cuda_scratch_mib


def build_partition(
    meta: Dict[str, object],
    tensors: List[Dict[str, object]],
    hw: Dict[str, object],
    ctx_size: int,
    kv_type: str,
    expert_profile: Optional[Dict[str, object]] = None,
    strategy: str = "moe-cache",
    vram_budget_override_mib: Optional[int] = None,
) -> Dict[str, object]:
    always_gpu, routed_by_layer, ssd_engram = classify_tensors(tensors)

    gpu_hw = hw.get("gpu", {})
    vram_budget_mib = vram_budget_override_mib or int(gpu_hw.get("recommended_vram_budget_mib", 3570))
    vram_budget_mib = min(vram_budget_mib, 3600)

    always_gpu_mib = sum(t["bytes"] for t in always_gpu) / (1024 * 1024)
    total_routed_mib = sum(t["bytes"] for ls in routed_by_layer.values() for t in ls) / (1024 * 1024)
    engram_mib = sum(t["bytes"] for t in ssd_engram) / (1024 * 1024)
    runtime_mib = estimate_kv_and_runtime_mib(ctx_size=ctx_size, kv_type=kv_type)

    # Check if embeddings/output need to spill to CPU if always_gpu + runtime > vram_budget
    ot_rules: List[str] = []
    pinned_gpu_layers: List[int] = []
    cpu_routed_layers: List[int] = sorted(routed_by_layer.keys())
    moe_cache_mib = 0

    headroom_mib = vram_budget_mib - always_gpu_mib - runtime_mib

    # If token_embd/output push fixed GPU usage too high (> 2100 MiB), offload token_embd to CPU
    # so we always preserve >= 1400 MiB for hot routed experts on RTX 2050 4 GB
    embd_offloaded = False
    if headroom_mib < 1300:
        tok_bytes = sum(t["bytes"] for t in always_gpu if t["name"] == "token_embd.weight")
        if tok_bytes > 0:
            ot_rules.append(r"token_embd\.weight=CPU")
            always_gpu_mib -= tok_bytes / (1024 * 1024)
            headroom_mib = vram_budget_mib - always_gpu_mib - runtime_mib
            embd_offloaded = True

    # Keep all non-routed tensors (DeltaNet, QSA, shared experts, routers, hyper-connections, MTP) on CUDA0.
    # For routed experts:
    if strategy == "moe-cache":
        # Route all cold routed expert 3D tensors to CPU, and let ik_llama.cpp's --moe-cache-mib
        # dynamically pin the hottest individual experts (~15-18% across all 40 layers) into VRAM
        # with GPU/CPU compute overlap!
        ot_rules.append(r"blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU")
        moe_cache_mib = max(256, int(headroom_mib * 0.92))
    else:
        # Static hot-layer pinning: rank layers by expert_profile (or early+late layers heuristic)
        layer_order = list(cpu_routed_layers)
        if expert_profile and "layer_hotness" in expert_profile:
            hot_map = {int(k): float(v) for k, v in expert_profile["layer_hotness"].items()}
            layer_order.sort(key=lambda l: hot_map.get(l, 0.0), reverse=True)
        else:
            # Heuristic: MTP tail layer + first 3 + last 3 layers carry highest routing skew
            n_max = max(layer_order) if layer_order else 0
            layer_order.sort(key=lambda l: (0 if l == n_max else (1 if l < 3 or l >= n_max - 3 else 2), l))

        used_hot_mib = 0.0
        for l in layer_order:
            l_mib = sum(t["bytes"] for t in routed_by_layer[l]) / (1024 * 1024)
            if used_hot_mib + l_mib <= headroom_mib * 0.92:
                pinned_gpu_layers.append(l)
                used_hot_mib += l_mib

        pinned_set = set(pinned_gpu_layers)
        cpu_only = [l for l in sorted(routed_by_layer.keys()) if l not in pinned_set]
        if pinned_gpu_layers:
            pinned_regex = "|".join(str(l) for l in sorted(pinned_gpu_layers))
            ot_rules.append(rf"blk\.({pinned_regex})\.ffn_(gate|up|down|gate_up)_exps\.weight=CUDA0")
        if cpu_only:
            cpu_regex = "|".join(str(l) for l in cpu_only)
            ot_rules.append(rf"blk\.({cpu_regex})\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU")
        # Use any remaining VRAM slack for dynamic expert cache
        slack = int((headroom_mib * 0.92) - used_hot_mib)
        if slack >= 128:
            moe_cache_mib = slack

    hot_pct = 0.0
    if total_routed_mib > 0:
        pinned_mib = sum(
            t["bytes"] for l in pinned_gpu_layers for t in routed_by_layer[l]
        ) / (1024 * 1024)
        hot_pct = min(100.0, ((pinned_mib + moe_cache_mib) / total_routed_mib) * 100.0)

    ram_routed_mib = max(0.0, total_routed_mib - sum(
        t["bytes"] for l in pinned_gpu_layers for t in routed_by_layer[l]
    ) / (1024 * 1024))

    return {
        "architecture": meta.get("general.architecture", "qwen4exp"),
        "strategy": strategy,
        "ctx_size": ctx_size,
        "kv_type": kv_type,
        "budgets_mib": {
            "vram_limit_mib": vram_budget_mib,
            "vram_fixed_backbone_mib": round(always_gpu_mib, 1),
            "vram_kv_and_runtime_mib": runtime_mib,
            "vram_hot_experts_cache_mib": moe_cache_mib,
            "vram_pinned_expert_layers": sorted(pinned_gpu_layers),
            "vram_total_estimated_mib": round(
                always_gpu_mib + runtime_mib + moe_cache_mib +
                sum(t["bytes"] for l in pinned_gpu_layers for t in routed_by_layer[l]) / (1024 * 1024),
                1,
            ),
            "hot_experts_pct_of_routed": round(hot_pct, 1),
            "ram_cold_experts_mib": round(ram_routed_mib, 1),
            "ssd_engram_mib": round(engram_mib, 1),
            "token_embd_offloaded_to_cpu": embd_offloaded,
        },
        "override_tensor_rules": ot_rules,
        "moe_cache_mib": moe_cache_mib,
        "moe_cache_policy": "classlru",
        "moe_cache_cpu_share": 0.25,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate surgical 3-tier -ot map for Qwen4-35B-A3B")
    ap.add_argument("--model", type=Path, help="Path to Qwen4 GGUF file (reads header only, zero weights)")
    ap.add_argument("--synthetic-qwen4", choices=["IQ2_S", "IQ1_S", "IQ4_NL", "Q4_K"],
                    help="Synthesize Qwen4-35B-A3B layout when weights are not yet on disk")
    ap.add_argument("--hw-profile", type=Path,
                    default=Path(__file__).resolve().parent.parent / "configs" / "hardware_profile.json")
    ap.add_argument("--expert-profile", type=Path, default=None,
                    help="Optional JSON from tools/profile_experts.py")
    ap.add_argument("--strategy", choices=["moe-cache", "static-layers"], default="moe-cache",
                    help="moe-cache (per-expert GPU hot cache + CPU overlap) or static-layers")
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--kv-type", default="q4_0")
    ap.add_argument("--vram-budget-mib", type=int, default=None)
    ap.add_argument("--out-prefix", type=Path, default=None,
                    help="Output prefix for .json and .args files (default: configs/ot_map_default)")
    args = ap.parse_args()

    if not args.model and not args.synthetic_qwen4:
        ap.error("Provide either --model <path.gguf> or --synthetic-qwen4 <quant>")

    hw = json.loads(args.hw_profile.read_text()) if args.hw_profile.exists() else {}
    expert_prof = json.loads(args.expert_profile.read_text()) if (args.expert_profile and args.expert_profile.exists()) else None

    if args.model:
        meta, tensors = parse_gguf_header(args.model)
    else:
        meta, tensors = synthesize_qwen4_layout(args.synthetic_qwen4)

    result = build_partition(
        meta=meta,
        tensors=tensors,
        hw=hw,
        ctx_size=args.ctx_size,
        kv_type=args.kv_type,
        expert_profile=expert_prof,
        strategy=args.strategy,
        vram_budget_override_mib=args.vram_budget_mib,
    )

    out_prefix = args.out_prefix or (Path(__file__).resolve().parent.parent / "configs" / "ot_map_default")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    args_path = out_prefix.with_suffix(".args")

    json_path.write_text(json.dumps(result, indent=2) + "\n")

    cli_args: List[str] = []
    for rule in result["override_tensor_rules"]:
        cli_args.extend(["-ot", rule])
    if result["moe_cache_mib"] > 0:
        cli_args.extend([
            "--moe-cache-mib", str(result["moe_cache_mib"]),
            "--moe-cache-policy", result["moe_cache_policy"],
            "--moe-cache-cpu-share", str(result["moe_cache_cpu_share"]),
        ])
    args_path.write_text(" ".join(cli_args) + "\n")

    b = result["budgets_mib"]
    print(f"[gen_ot_map] Strategy={result['strategy']} | VRAM limit={b['vram_limit_mib']} MiB")
    print(f"  Tier 1 (VRAM): backbone={b['vram_fixed_backbone_mib']} MiB + KV/runtime={b['vram_kv_and_runtime_mib']} MiB + hot_experts={b['vram_hot_experts_cache_mib']} MiB (~{b['hot_experts_pct_of_routed']}% of routed) => total={b['vram_total_estimated_mib']} MiB")
    print(f"  Tier 2 (DDR5): cold_experts={b['ram_cold_experts_mib']} MiB (--no-mmap --mlock)")
    print(f"  Tier 3 (NVMe): engram={b['ssd_engram_mib']} MiB (--ple-file --defer-ple)")
    print(f"  Wrote: {json_path} and {args_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
