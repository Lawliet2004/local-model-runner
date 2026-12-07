#!/usr/bin/env python3
"""Unit tests for Phase 2 tools (gen_ot_map.py & profile_experts.py) using synthetic GGUF headers."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import gen_ot_map  # noqa: E402
import profile_experts  # noqa: E402


def write_synthetic_gguf(path: Path) -> None:
    """Write a minimal valid GGUF v3 file with header + metadata + tensor descriptors (zero weights)."""
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pack_str("qwen4exp")),
        ("qwen4exp.block_count", 4, struct.pack("<I", 41)),
        ("qwen4exp.expert_count", 4, struct.pack("<I", 256)),
        ("qwen4exp.expert_used_count", 4, struct.pack("<I", 8)),
    ]
    tensors = [
        ("token_embd.weight", [2048, 248320], 12, 0),
        ("output.weight", [2048, 248320], 12, 1024),
        ("per_layer_token_embd.weight", [64, 16000000], 20, 2048),
        ("blk.0.attn_qkv.weight", [2048, 4096], 12, 4096),
        ("blk.0.ffn_gate_shexp.weight", [2048, 1024], 12, 8192),
        ("blk.0.ffn_gate_exps.weight", [2048, 512, 256], 22, 16384),
        ("blk.0.ffn_up_exps.weight", [2048, 512, 256], 22, 32768),
        ("blk.0.ffn_down_exps.weight", [512, 2048, 256], 22, 65536),
    ]

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", len(tensors)))
        f.write(struct.pack("<Q", len(kvs)))
        for k, vtype, payload in kvs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vtype))
            f.write(payload)
        for name, dims, tid, off in tensors:
            f.write(pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", tid))
            f.write(struct.pack("<Q", off))


class TestPhase2Tools(unittest.TestCase):
    def test_gguf_header_parser(self):
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "mini_qwen4.gguf"
            write_synthetic_gguf(gguf_path)
            meta, tensors = gen_ot_map.parse_gguf_header(gguf_path)
            self.assertEqual(meta["general.architecture"], "qwen4exp")
            self.assertEqual(meta["qwen4exp.expert_count"], 256)
            self.assertEqual(len(tensors), 8)
            always_gpu, routed, ssd = gen_ot_map.classify_tensors(tensors)
            self.assertEqual(len(ssd), 1)
            self.assertEqual(ssd[0]["name"], "per_layer_token_embd.weight")
            self.assertIn(0, routed)
            self.assertEqual(len(routed[0]), 3)

    def test_synthetic_qwen4_vram_budget(self):
        hw = json.loads((PROJECT_ROOT / "configs" / "hardware_profile.json").read_text())
        meta, tensors = gen_ot_map.synthesize_qwen4_layout("IQ2_S")
        res = gen_ot_map.build_partition(meta, tensors, hw, ctx_size=8192, kv_type="q4_0", strategy="moe-cache")
        b = res["budgets_mib"]
        self.assertLessEqual(b["vram_total_estimated_mib"], b["vram_limit_mib"])
        self.assertGreaterEqual(b["vram_hot_experts_cache_mib"], 1200)
        self.assertTrue(any("ffn_(gate|up|down|gate_up)_exps" in r for r in res["override_tensor_rules"]))

    def test_profile_experts_and_regen(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "router.log"
            out_prof = Path(td) / "expert_profile.json"
            lines = []
            for l in range(4):
                # Skewed traffic: experts 0..19 get 80% of hits
                for _ in range(80):
                    lines.append(json.dumps({"layer": l, "experts": [0, 1, 2, 3, 4, 5, 6, 7]}))
                for e in range(20, 40):
                    lines.append(f"moe_route layer={l} experts={e},{(e+1)%256}")
            log_path.write_text("\n".join(lines) + "\n")

            counts = profile_experts.parse_router_log(log_path)
            prof = profile_experts.analyze_counts(counts, n_experts=256, hot_fraction=0.17)
            self.assertGreater(prof["overall_top_hot_coverage_pct"], 80.0)
            self.assertEqual(len(prof["per_layer"]), 4)

            # End-to-end CLI invocation
            r = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "tools" / "profile_experts.py"),
                 "--log", str(log_path), "--out", str(out_prof)],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("Saved profile", r.stdout)
            self.assertTrue(out_prof.exists())


if __name__ == "__main__":
    unittest.main()
