#!/usr/bin/env python3
"""Convert Avalon's STRP v2 expert heat profile (moe-cache-ranking.bin) into
Strata's STRP v1 expert-profile.bin (with full layer x expert lookup table)
and print Zipf activation coverage statistics for 4 GB VRAM slot budgets.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True, help="Input STRP v1/v2 file")
    ap.add_argument("--out", required=True, help="Output Strata STRP v1 file")
    ap.add_argument("--max-layers", type=int, default=40, help="Truncate layer count to trunk layers (default: 40 for Qwen4-35B-A3B)")
    args = ap.parse_args()

    data = Path(args.src).read_bytes()
    magic = data[:4]
    if magic != b"STRP":
        raise SystemExit(f"Invalid magic {magic!r}, expected b'STRP'")
    ver, nl, ne, slots, pairs = struct.unpack_from("<5I", data, 4)
    off = 24
    ranked: list[tuple[int, int, int]] = []
    if ver == 2:
        for _ in range(pairs):
            l, e, h = struct.unpack_from("<HHI", data, off)
            off += 8
            if l < args.max_layers:
                ranked.append((l, e, h))
    elif ver == 1:
        for _ in range(pairs):
            l, e = struct.unpack_from("<HH", data, off)
            off += 4
            if l < args.max_layers:
                ranked.append((l, e, 1))
    else:
        raise SystemExit(f"Unsupported STRP version {ver}")
    nl = min(nl, args.max_layers)

    # Fill any missing (layer, expert) pairs at the tail so all NL*NE pairs exist
    seen = {(l, e) for l, e, _ in ranked}
    for l in range(nl):
        for e in range(ne):
            if (l, e) not in seen:
                ranked.append((l, e, 0))

    table = [[-1] * ne for _ in range(nl)]
    for idx, (l, e, _) in enumerate(ranked):
        if 0 <= l < nl and 0 <= e < ne:
            table[l][e] = idx

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"STRP" + struct.pack("<5I", 1, nl, ne, len(ranked), len(ranked)))
        for l, e, _ in ranked:
            f.write(struct.pack("<HH", l, e))
        for l in range(nl):
            f.write(struct.pack(f"<{ne}i", *table[l]))

    total_heat = sum(h for _, _, h in ranked)
    print(f"Converted STRP v{ver} ({args.src}) -> STRP v1 ({args.out}): {nl}x{ne} = {len(ranked)} pairs")
    if ver == 2 and total_heat > 0:
        cum = 0
        checkpoints = [256, 512, 768, 1024, 1280, 1536, 2048, 3072]
        cp_idx = 0
        for idx, (_, _, h) in enumerate(ranked, 1):
            cum += h
            while cp_idx < len(checkpoints) and idx == checkpoints[cp_idx]:
                pct = 100.0 * cum / total_heat
                mib = idx * 0.939
                print(f"  Top {idx:4d} experts (~{mib:6.0f} MiB VRAM, {100.0*idx/(nl*ne):4.1f}%): {pct:5.1f}% of routed activations")
                cp_idx += 1


if __name__ == "__main__":
    main()
