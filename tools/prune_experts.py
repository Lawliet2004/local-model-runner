#!/usr/bin/env python3
"""
Offline Structural GGUF Expert Pruner for Qwen4-35B-A3B.

When hardware probing detects single-channel DDR5, pruning the bottom 20-30% dead domain
experts (256 -> ~180-192 experts) shrinks RAM footprint by ~2.5-3.0 GB and raises the
VRAM hot-expert hit rate without dequantizing or requantizing any weights.

Performs exact GGML block-aligned slicing on:
  - Router weights: blk.<L>.ffn_gate_inp.weight      [n_embd, n_exp] -> [n_embd, keep_n]
  - Expert 3D tensors: blk.<L>.ffn_*_exps.weight     [d0, d1, n_exp] -> [d0, d1, keep_n]
  - GGUF metadata: <arch>.expert_count               n_exp -> keep_n
"""

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from gen_ot_map import GGML_TYPE_INFO, GGUF_MAGIC, GGUF_VAL_SCALAR_SIZES, calc_tensor_bytes

ROUTER_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")
EXPS_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")
ALIGNMENT = 32


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8")


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _read_raw_value(f, vtype: int) -> bytes:
    if vtype in GGUF_VAL_SCALAR_SIZES:
        return f.read(GGUF_VAL_SCALAR_SIZES[vtype])
    if vtype == 8:
        n = _read_u64(f)
        return struct.pack("<Q", n) + f.read(n)
    if vtype == 9:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        chunks = [struct.pack("<IQ", elem_type, count)]
        if elem_type in GGUF_VAL_SCALAR_SIZES:
            chunks.append(f.read(count * GGUF_VAL_SCALAR_SIZES[elem_type]))
        else:
            for _ in range(count):
                chunks.append(_read_raw_value(f, elem_type))
        return b"".join(chunks)
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def align_up(x: int, align: int = ALIGNMENT) -> int:
    return (x + align - 1) // align * align


def choose_kept_experts(
    expert_profile: Dict[str, object],
    n_experts: int,
    keep_n: int,
    layer: int,
) -> List[int]:
    """Return sorted list of `keep_n` expert indices to retain for `layer`."""
    per_layer = expert_profile.get("per_layer", {})
    layer_info = per_layer.get(str(layer))
    dead_map = expert_profile.get("dead_experts_by_layer", {})
    dead_set = set(dead_map.get(str(layer), []))

    if layer_info and "hot_experts" in layer_info:
        # Prioritize hot experts first, then non-dead, then remaining
        ordered = list(layer_info["hot_experts"])
        seen = set(ordered)
        for e in range(n_experts):
            if e not in seen and e not in dead_set:
                ordered.append(e)
                seen.add(e)
        for e in range(n_experts):
            if e not in seen:
                ordered.append(e)
                seen.add(e)
        return sorted(ordered[:keep_n])

    # Fallback if layer wasn't in log: keep first keep_n
    return list(range(keep_n))


def prune_gguf(
    src_path: Path,
    dst_path: Path,
    expert_profile: Dict[str, object],
    keep_n: int,
    dry_run: bool = False,
) -> Dict[str, object]:
    with open(src_path, "rb") as fin:
        magic = fin.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic in {src_path}")
        version = _read_u32(fin)
        n_tensors = _read_u64(fin)
        n_kv = _read_u64(fin)

        kvs: List[Tuple[str, int, bytes]] = []
        arch = "qwen4exp"
        orig_n_experts = None

        for _ in range(n_kv):
            key = _read_str(fin)
            vtype = _read_u32(fin)
            raw = _read_raw_value(fin, vtype)
            if key == "general.architecture" and vtype == 8:
                n = struct.unpack("<Q", raw[:8])[0]
                arch = raw[8:8 + n].decode("utf-8")
            if key.endswith(".expert_count") and vtype == 4:
                orig_n_experts = struct.unpack("<I", raw)[0]
                raw = struct.pack("<I", keep_n)
            kvs.append((key, vtype, raw))

        if orig_n_experts is None:
            raise ValueError("Source GGUF has no *.expert_count metadata key")
        if keep_n <= 0 or keep_n >= orig_n_experts:
            raise ValueError(f"keep_n ({keep_n}) must be in [1, {orig_n_experts - 1}]")

        tensors = []
        for _ in range(n_tensors):
            name = _read_str(fin)
            n_dims = _read_u32(fin)
            dims = [_read_u64(fin) for _ in range(n_dims)]
            ggml_type = _read_u32(fin)
            offset = _read_u64(fin)
            tensors.append({
                "name": name,
                "dims": dims,
                "type_id": ggml_type,
                "src_offset": offset,
                "src_bytes": calc_tensor_bytes(dims, ggml_type),
            })

        data_start = align_up(fin.tell(), ALIGNMENT)

        # Compute new dims & offsets
        kept_by_layer: Dict[int, List[int]] = {}
        new_offset = 0
        total_src_bytes = 0
        total_dst_bytes = 0

        for t in tensors:
            total_src_bytes += t["src_bytes"]
            name = t["name"]
            dims = list(t["dims"])
            m_r = ROUTER_RE.match(name)
            m_e = EXPS_RE.match(name)
            if m_r and len(dims) == 2 and dims[1] == orig_n_experts:
                layer = int(m_r.group(1))
                kept_by_layer.setdefault(layer, choose_kept_experts(expert_profile, orig_n_experts, keep_n, layer))
                t["new_dims"] = [dims[0], keep_n]
                t["slice_layer"] = layer
            elif m_e and len(dims) == 3 and dims[2] == orig_n_experts:
                layer = int(m_e.group(1))
                kept_by_layer.setdefault(layer, choose_kept_experts(expert_profile, orig_n_experts, keep_n, layer))
                t["new_dims"] = [dims[0], dims[1], keep_n]
                t["slice_layer"] = layer
            else:
                t["new_dims"] = dims
                t["slice_layer"] = None

            t["dst_bytes"] = calc_tensor_bytes(t["new_dims"], t["type_id"])
            t["dst_offset"] = new_offset
            new_offset = align_up(new_offset + t["dst_bytes"], ALIGNMENT)
            total_dst_bytes += t["dst_bytes"]

        summary = {
            "architecture": arch,
            "orig_experts": orig_n_experts,
            "pruned_experts": keep_n,
            "layers_pruned": len(kept_by_layer),
            "src_payload_mib": round(total_src_bytes / (1024 * 1024), 2),
            "dst_payload_mib": round(total_dst_bytes / (1024 * 1024), 2),
            "saved_mib": round((total_src_bytes - total_dst_bytes) / (1024 * 1024), 2),
        }

        if dry_run:
            return summary

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_path, "wb") as fout:
            fout.write(GGUF_MAGIC)
            fout.write(struct.pack("<IQQ", version, len(tensors), len(kvs)))
            for key, vtype, raw in kvs:
                fout.write(_pack_str(key))
                fout.write(struct.pack("<I", vtype))
                fout.write(raw)
            for t in tensors:
                fout.write(_pack_str(t["name"]))
                fout.write(struct.pack("<I", len(t["new_dims"])))
                for d in t["new_dims"]:
                    fout.write(struct.pack("<Q", d))
                fout.write(struct.pack("<IQ", t["type_id"], t["dst_offset"]))

            pad = align_up(fout.tell(), ALIGNMENT) - fout.tell()
            if pad:
                fout.write(b"\x00" * pad)
            dst_data_start = fout.tell()

            for t in tensors:
                fin.seek(data_start + t["src_offset"])
                fout.seek(dst_data_start + t["dst_offset"])
                if t["slice_layer"] is None:
                    # Stream copy verbatim
                    rem = t["src_bytes"]
                    while rem > 0:
                        chunk = fin.read(min(rem, 4 * 1024 * 1024))
                        if not chunk:
                            break
                        fout.write(chunk)
                        rem -= len(chunk)
                else:
                    # Exact per-expert slice: each expert occupies (src_bytes // orig_n_experts) bytes
                    if t["src_bytes"] % orig_n_experts != 0:
                        raise ValueError(f"Tensor {t['name']} size not divisible by expert count {orig_n_experts}")
                    exp_stride = t["src_bytes"] // orig_n_experts
                    kept = kept_by_layer[t["slice_layer"]]
                    base_off = data_start + t["src_offset"]
                    for e_idx in kept:
                        fin.seek(base_off + e_idx * exp_stride)
                        fout.write(fin.read(exp_stride))

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline structural GGUF expert pruner (256 -> ~180-192 experts)")
    ap.add_argument("--input", type=Path, required=True, help="Source Qwen4 GGUF path")
    ap.add_argument("--output", type=Path, required=True, help="Output pruned GGUF path")
    ap.add_argument("--expert-profile", type=Path, required=True, help="JSON from tools/profile_experts.py")
    ap.add_argument("--keep-experts", type=int, default=192, help="Number of experts to retain per layer (default: 192)")
    ap.add_argument("--dry-run", action="store_true", help="Compute size savings without writing output GGUF")
    args = ap.parse_args()

    prof = json.loads(args.expert_profile.read_text())
    summary = prune_gguf(args.input, args.output, prof, keep_n=args.keep_experts, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
