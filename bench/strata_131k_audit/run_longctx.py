#!/usr/bin/env python3
"""
Tier 4 (Long-Context Scaling & Needle-in-a-Haystack) and
Tier 5 (Persistent Multi-Turn & Compaction Stress Test) for Strata 131K.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_audit import (
    AUDIT_DIR,
    LOG_DIR,
    OUT_DIR,
    ROOT,
    HardwareMonitor,
    ServerHandle,
    chat_completion,
    query_gpu,
    query_mem,
)


def build_repo_corpus(target_chars: int) -> str:
    """Concatenate real repository source files (read-only) to reach target_chars."""
    exts = {".py", ".sh", ".md", ".json", ".patch"}
    skip_dirs = {".git", ".venv", ".venv-strata", "models", "bench", "node_modules", ".cuda-toolkit", "engine"}
    chunks: List[str] = []
    total = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(sd in p.parts for sd in skip_dirs):
            continue
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        if not txt.strip():
            continue
        block = f"\n\n### FILE: {p.relative_to(ROOT)}\n{txt}\n"
        chunks.append(block)
        total += len(block)
        if total >= target_chars:
            break
    # Repeat if repo text alone is shorter than target_chars
    base = "".join(chunks)
    if not base:
        base = "def placeholder(x): return x + 1\n" * 100
    out = []
    while sum(len(x) for x in out) < target_chars:
        out.append(base)
    return "".join(out)[:target_chars]


def run_tier4(mode: str, lengths_k: List[int]) -> List[Dict[str, Any]]:
    out_path = OUT_DIR / f"tier4_{mode}.jsonl"
    results = []
    mon = HardwareMonitor(interval=1.0)
    srv = ServerHandle(mode, "t4")
    try:
        mon.start()
        srv.start(timeout_s=180)
        with open(out_path, "w") as f:
            for lk in lengths_k:
                if mon.safety_tripped:
                    break
                # ~3.6 chars per token conservative estimate for code
                target_chars = int(lk * 1024 * 3.6)
                corpus = build_repo_corpus(target_chars)
                n1 = f"NEEDLE_ALPHA_{lk}K = 'OMEGA-{lk}17-PINE'"
                n2 = f"NEEDLE_BETA_{lk}K = 'DELTA-{lk}42-CEDAR'"
                n3 = f"NEEDLE_GAMMA_{lk}K = 'SIGMA-{lk}89-MAPLE'"
                p1 = int(len(corpus) * 0.10)
                p2 = int(len(corpus) * 0.50)
                p3 = int(len(corpus) * 0.90)
                haystack = (
                    corpus[:p1]
                    + f"\n# NOTE: {n1}\n"
                    + corpus[p1:p2]
                    + f"\n# NOTE: {n2}\n"
                    + corpus[p2:p3]
                    + f"\n# NOTE: {n3}\n"
                    + corpus[p3:]
                )
                prompt = (
                    f"{haystack}\n\n"
                    f"TASK: Find all three hidden constants `NEEDLE_ALPHA_{lk}K`, `NEEDLE_BETA_{lk}K`, "
                    f"and `NEEDLE_GAMMA_{lk}K` in the code above and output them verbatim, one per line."
                )
                g0 = query_gpu()
                res = chat_completion(
                    [{"role": "user", "content": prompt}],
                    max_tokens=256,
                    temperature=0.0,
                    timeout=900,
                )
                g1 = query_gpu()
                ct = res["content"]
                hits = sum(
                    1
                    for tok in [f"OMEGA-{lk}17-PINE", f"DELTA-{lk}42-CEDAR", f"SIGMA-{lk}89-MAPLE"]
                    if tok in ct
                )
                rec = {
                    "tier": 4,
                    "mode": mode,
                    "target_k": lk,
                    "needle_hits": hits,
                    "needle_total": 3,
                    "gpu_before": g0,
                    "gpu_after": g1,
                    "mem_after": query_mem(),
                    **res,
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                results.append(rec)
                print(
                    f"  [T4:{mode}] {lk}K: recall={hits}/3 | prompt={res['prompt_tokens']} tok "
                    f"| prefill={res['prefill_tps']} tok/s | TTFT={res['ttft_s']}s "
                    f"| decode_wall={res['wall_decode_tps']} tok/s | engine={res['engine_tps']} tok/s"
                )
    finally:
        srv.stop()
        hw = mon.stop()
        print(f"  [HW:T4:{mode}] peak_vram={hw['peak_vram_mib']} MiB, peak_swap={hw['peak_swap_mib']} MiB, max_temp={hw['max_temp_c']}C, safety_tripped={hw['safety_tripped']}")
    return results


def run_tier5(mode: str, n_turns: int = 10) -> List[Dict[str, Any]]:
    out_path = OUT_DIR / f"tier5_{mode}.jsonl"
    results = []
    mon = HardwareMonitor(interval=1.0)
    srv = ServerHandle(mode, "t5")
    try:
        mon.start()
        srv.start(timeout_s=180)
        messages: List[Dict[str, str]] = []
        base_chunk = build_repo_corpus(28000)  # ~8K tokens per injection
        with open(out_path, "w") as f:
            for turn in range(1, n_turns + 1):
                if mon.safety_tripped:
                    break
                if turn == 1:
                    user_msg = (
                        f"We are auditing this repository snippet:\n{base_chunk}\n\n"
                        f"Turn {turn}: Summarize the main purpose of these files in 3 short sentences."
                    )
                elif turn == 6:
                    # Simulate compaction after growing context
                    summary = "Compacted summary of turns 1-5: reviewed Strata launcher, configs, and audit harness."
                    messages = [
                        {"role": "system", "content": summary},
                    ]
                    user_msg = f"Turn {turn} (post-compaction): Write a 10-line Python helper to parse JSONL files and compute mean."
                else:
                    user_msg = (
                        f"Turn {turn}: Add one short Python utility function `util_{turn}(x)` that returns `x * {turn}` "
                        f"and explain in 1 sentence."
                    )
                messages.append({"role": "user", "content": user_msg})
                g0 = query_gpu()
                res = chat_completion(messages, max_tokens=256, temperature=0.0, timeout=600)
                g1 = query_gpu()
                messages.append({"role": "assistant", "content": res["content"]})
                rec = {
                    "tier": 5,
                    "mode": mode,
                    "turn": turn,
                    "compacted": turn == 6,
                    "gpu_before": g0,
                    "gpu_after": g1,
                    "mem_after": query_mem(),
                    **res,
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                results.append(rec)
                print(
                    f"  [T5:{mode}] turn {turn}: prompt={res['prompt_tokens']} tok | TTFT={res['ttft_s']}s "
                    f"| decode_wall={res['wall_decode_tps']} tok/s | temp={g1['temp_c']}C | clk={g1['clock_mhz']}MHz"
                )
    finally:
        srv.stop()
        hw = mon.stop()
        print(f"  [HW:T5:{mode}] peak_vram={hw['peak_vram_mib']} MiB, peak_swap={hw['peak_swap_mib']} MiB, max_temp={hw['max_temp_c']}C, safety_tripped={hw['safety_tripped']}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="turbo")
    parser.add_argument("--tier", type=int, choices=[4, 5], required=True)
    parser.add_argument("--lengths", default="8,32,64,96,120")
    parser.add_argument("--turns", type=int, default=10)
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]

    for mode in modes:
        if args.tier == 4:
            print(f"\n=== TIER 4 ({mode}) lengths={lengths}K ===")
            run_tier4(mode, lengths)
        elif args.tier == 5:
            print(f"\n=== TIER 5 ({mode}) turns={args.turns} ===")
            run_tier5(mode, args.turns)


if __name__ == "__main__":
    main()
