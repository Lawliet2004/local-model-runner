#!/usr/bin/env python3
"""
Hot-Expert Activation Profiler for Qwen4-35B-A3B.

Parses router activation logs from a calibration run (code/reasoning/chat),
ranks expert frequencies per layer, identifies dead/cold experts for optional pruning,
and automatically regenerates the VRAM hot-expert -ot map via tools/gen_ot_map.py.

Supported log formats:
  1. JSONL lines: {"layer": 0, "experts": [12, 45, ...]} or {"layer": 0, "expert": 12, "weight": 0.23}
  2. Text trace lines: "moe_route layer=0 experts=12,45,88,..." or "layer=0 expert=12"
  3. CSV/TSV: layer,expert[,count]
"""

import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

TEXT_MULTI_RE = re.compile(r"layer[=:\s]+(\d+).*?experts?[=:\s]+\[?([\d,\s]+)\]?")
TEXT_SINGLE_RE = re.compile(r"layer[=:\s]+(\d+).*?expert[=:\s]+(\d+)")


def parse_router_log(log_path: Path) -> Dict[int, Counter]:
    counts: Dict[int, Counter] = defaultdict(Counter)
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            # 1. JSONL
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    layer = int(obj["layer"])
                    if "experts" in obj and isinstance(obj["experts"], list):
                        for e in obj["experts"]:
                            counts[layer][int(e)] += 1
                    elif "expert" in obj:
                        counts[layer][int(obj["expert"])] += int(obj.get("count", 1))
                    continue
                except (json.JSONDecodeError, KeyError, ValueError):
                    pass

            # 2. Text trace
            m = TEXT_MULTI_RE.search(line)
            if m:
                layer = int(m.group(1))
                for tok in re.split(r"[,\s]+", m.group(2).strip()):
                    if tok.isdigit():
                        counts[layer][int(tok)] += 1
                continue

            m = TEXT_SINGLE_RE.search(line)
            if m:
                counts[int(m.group(1))][int(m.group(2))] += 1
                continue

            # 3. CSV/TSV
            parts = [p.strip() for p in re.split(r"[,\t]+", line)]
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                c = int(parts[2]) if (len(parts) >= 3 and parts[2].isdigit()) else 1
                counts[int(parts[0])][int(parts[1])] += c

    return counts


def gini(values: List[int]) -> float:
    if not values or sum(values) == 0:
        return 0.0
    s = sorted(values)
    n = len(s)
    cum = sum((i + 1) * v for i, v in enumerate(s))
    return (2.0 * cum) / (n * sum(s)) - (n + 1.0) / n


def analyze_counts(
    counts: Dict[int, Counter],
    n_experts: int = 256,
    hot_fraction: float = 0.17,
    dead_threshold_pct: float = 0.05,
) -> Dict[str, object]:
    top_n = max(1, int(round(n_experts * hot_fraction)))
    per_layer = {}
    layer_hotness = {}
    dead_experts_by_layer = {}

    total_hits_all = 0
    total_hot_hits_all = 0

    for layer in sorted(counts.keys()):
        c = counts[layer]
        total_hits = sum(c.values())
        if total_hits == 0:
            continue
        all_freqs = [c.get(e, 0) for e in range(n_experts)]
        ranked = sorted(range(n_experts), key=lambda e: c.get(e, 0), reverse=True)
        hot_ids = ranked[:top_n]
        hot_hits = sum(c.get(e, 0) for e in hot_ids)
        hot_cov = hot_hits / total_hits

        min_hits = (dead_threshold_pct / 100.0) * total_hits
        dead_ids = [e for e in range(n_experts) if c.get(e, 0) <= min_hits]

        per_layer[str(layer)] = {
            "total_activations": total_hits,
            "gini_skew": round(gini(all_freqs), 4),
            "top_hot_count": top_n,
            "top_hot_coverage_pct": round(hot_cov * 100.0, 2),
            "hot_experts": hot_ids,
            "dead_expert_count": len(dead_ids),
        }
        # Layer hotness score = hot_coverage * gini (prioritizes layers where pinning saves max DDR5 traffic)
        layer_hotness[str(layer)] = round(hot_cov * (0.5 + gini(all_freqs)), 4)
        dead_experts_by_layer[str(layer)] = dead_ids

        total_hits_all += total_hits
        total_hot_hits_all += hot_hits

    overall_cov = (total_hot_hits_all / total_hits_all * 100.0) if total_hits_all > 0 else 0.0
    return {
        "n_experts": n_experts,
        "hot_fraction": hot_fraction,
        "overall_top_hot_coverage_pct": round(overall_cov, 2),
        "total_activations_logged": total_hits_all,
        "layer_hotness": layer_hotness,
        "per_layer": per_layer,
        "dead_experts_by_layer": dead_experts_by_layer,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Profile Qwen4-35B-A3B expert activations and regenerate -ot map")
    ap.add_argument("--log", type=Path, required=True, help="Router activation log file")
    ap.add_argument("--n-experts", type=int, default=256)
    ap.add_argument("--hot-fraction", type=float, default=0.17, help="Fraction of experts to treat as VRAM-hot (default 0.17)")
    ap.add_argument("--dead-threshold-pct", type=float, default=0.05, help="Max %% activation to classify an expert as dead")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "configs" / "expert_profile.json")
    ap.add_argument("--regen-ot", action="store_true", help="Automatically regenerate -ot map via gen_ot_map.py")
    ap.add_argument("--model", type=Path, default=None, help="GGUF model path for --regen-ot")
    ap.add_argument("--synthetic-qwen4", default=None, help="Synthetic quant (IQ2_S/IQ1_S) for --regen-ot without model")
    args = ap.parse_args()

    counts = parse_router_log(args.log)
    if not counts:
        print(f"[profile_experts] ERROR: No router activations parsed from {args.log}", file=sys.stderr)
        return 1

    profile = analyze_counts(
        counts,
        n_experts=args.n_experts,
        hot_fraction=args.hot_fraction,
        dead_threshold_pct=args.dead_threshold_pct,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=2) + "\n")

    print(f"[profile_experts] Parsed {profile['total_activations_logged']} activations across {len(profile['per_layer'])} layers")
    print(f"[profile_experts] Top {int(args.hot_fraction * 100)}% experts cover {profile['overall_top_hot_coverage_pct']}% of all routed traffic")
    print(f"[profile_experts] Saved profile to {args.out}")

    if args.regen_ot:
        gen_script = Path(__file__).resolve().parent / "gen_ot_map.py"
        cmd = [sys.executable, str(gen_script), "--expert-profile", str(args.out), "--strategy", "static-layers"]
        if args.model:
            cmd.extend(["--model", str(args.model)])
        elif args.synthetic_qwen4:
            cmd.extend(["--synthetic-qwen4", args.synthetic_qwen4])
        else:
            cmd.extend(["--synthetic-qwen4", "IQ2_S"])
        subprocess.run(cmd, check=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
