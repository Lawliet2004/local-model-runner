#!/usr/bin/env python3
"""Unit test for tools/prune_experts.py on a synthetic quantized GGUF v3 file."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import gen_ot_map  # noqa: E402
import prune_experts  # noqa: E402


def make_prunable_gguf(path: Path, n_experts: int = 8) -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pack_str("qwen4exp")),
        ("qwen4exp.block_count", 4, struct.pack("<I", 1)),
        ("qwen4exp.expert_count", 4, struct.pack("<I", n_experts)),
    ]

    # Use F32 for router [4, n_experts] and Q4_0 for 3D expert tensor [32, 2, n_experts]
    router_dims = [4, n_experts]
    exp_dims = [32, 2, n_experts]
    router_bytes = gen_ot_map.calc_tensor_bytes(router_dims, 0)  # 4 * 4 * n_experts
    exp_bytes = gen_ot_map.calc_tensor_bytes(exp_dims, 2)        # 2 blocks * 18B * n_experts

    off0 = 0
    off1 = prune_experts.align_up(off0 + router_bytes, 32)

    tensors = [
        ("blk.0.ffn_gate_inp.weight", router_dims, 0, off0, router_bytes),
        ("blk.0.ffn_gate_exps.weight", exp_dims, 2, off1, exp_bytes),
    ]

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for k, vt, raw in kvs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vt))
            f.write(raw)
        for name, dims, tid, off, _ in tensors:
            f.write(pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", tid, off))

        pad = prune_experts.align_up(f.tell(), 32) - f.tell()
        f.write(b"\x00" * pad)
        data_start = f.tell()

        # Write recognizable per-expert marker bytes
        f.seek(data_start + off0)
        for e in range(n_experts):
            f.write(struct.pack("<ffff", float(e), float(e), float(e), float(e)))

        f.seek(data_start + off1)
        exp_stride = exp_bytes // n_experts
        for e in range(n_experts):
            f.write(bytes([0x10 + e]) * exp_stride)


class TestPruneExperts(unittest.TestCase):
    def test_structural_prune_preserves_selected_experts(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "dst.gguf"
            make_prunable_gguf(src, n_experts=8)

            prof = {
                "per_layer": {"0": {"hot_experts": [1, 3, 5, 7]}},
                "dead_experts_by_layer": {"0": [0, 2, 4, 6]},
            }
            summary = prune_experts.prune_gguf(src, dst, prof, keep_n=6, dry_run=False)
            self.assertEqual(summary["orig_experts"], 8)
            self.assertEqual(summary["pruned_experts"], 6)
            self.assertEqual(summary["layers_pruned"], 1)

            # Re-parse pruned GGUF header with gen_ot_map
            meta, tensors = gen_ot_map.parse_gguf_header(dst)
            self.assertEqual(meta["qwen4exp.expert_count"], 6)
            by_name = {t["name"]: t for t in tensors}
            self.assertEqual(by_name["blk.0.ffn_gate_inp.weight"]["dims"], [4, 6])
            self.assertEqual(by_name["blk.0.ffn_gate_exps.weight"]["dims"], [32, 2, 6])


if __name__ == "__main__":
    unittest.main()
