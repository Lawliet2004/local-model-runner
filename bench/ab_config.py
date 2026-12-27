#!/usr/bin/env python3
"""Interleaved A/B of one Strata config change, judged by ab_stats.verdict.

  bench/ab_config.py fuse_wait --a-env STRATA_FUSE_WAIT=0 --b-env STRATA_FUSE_WAIT=1
  bench/ab_config.py k8v4 --b-arg=--kv=k8v4
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_harness as h
from ab_stats import MIN_PAIRS, MIN_TIER_GIB, verdict

PROMPTS = [
    "Write a Python class `LRUCache(capacity)` with O(1) get and put, then explain each method.",
    "Explain step by step how to compute (17^5 + 23^3) mod 97, showing every intermediate value.",
    "Write a Python function that merges overlapping intervals, with five unit tests and commentary.",
]


def server_running() -> bool:
    return subprocess.run(["pgrep", "-f", "build-q4lite/strata|llama-server"], stdout=subprocess.DEVNULL).returncode == 0


def run_once(out: Path, tag: str, env, args, tier: float, tokens: int) -> dict:
    cfg = h.build_strata_cfg(tier, args, env, reasoning_budget=128)
    log = out / f"{tag}.log"
    dog = h.VramWatchdog()
    dog.start()
    rates = []
    try:
        proc, _ = h.start_strata(cfg, {}, log)
        try:
            h.stream_chat([{"role": "user", "content": "Say hello."}], max_tokens=32)  # warm-up, not counted
            for p in PROMPTS:
                r = h.stream_chat([{"role": "user", "content": p}], max_tokens=tokens)
                rates.append(r["wall_decode_tps"] if r["sanity_ok"] else 0.0)
        finally:
            h.stop_proc(proc)
    finally:
        hw = dog.stop()
    parsed = h.parse_strata_log(h.read_strata_logs(log))
    return {
        "tag": tag,
        "tps": 0.0 if hw["safety_tripped"] or 0.0 in rates else round(statistics.harmonic_mean(rates), 2),
        "rates": rates,
        "resident_gib": parsed["resident_gib"],
        "hw": hw,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    for arm in "ab":
        ap.add_argument(f"--{arm}-env", action="append", default=[], metavar="K=V")
        ap.add_argument(f"--{arm}-arg", action="append", default=[], metavar="--flag=value")
    ap.add_argument("--pairs", type=int, default=MIN_PAIRS)
    ap.add_argument("--resident-gib", type=float, default=MIN_TIER_GIB)
    ap.add_argument("--tokens", type=int, default=384)
    a = ap.parse_args()
    if server_running():
        sys.exit("A model server is already running. Stop it first: this benchmark restarts the server.")

    out = h.ROOT / "bench" / "ab_runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    arms = {
        arm: (
            dict(x.split("=", 1) for x in getattr(a, f"{arm}_env")),
            {f"--{k}": v for k, v in (x.lstrip("-").split("=", 1) for x in getattr(a, f"{arm}_arg"))},
        )
        for arm in "ab"
    }
    runs = {"a": [], "b": []}
    for i in range(a.pairs):
        for arm in ("ab" if i % 2 == 0 else "ba"):  # alternate the order so drift hits both arms
            r = run_once(out, f"{arm}{i}", *arms[arm], a.resident_gib, a.tokens)
            runs[arm].append(r)
            print(f"{r['tag']}: {r['tps']} tok/s, tier {r['resident_gib']} GiB, peak VRAM {r['hw']['peak_vram_mib']} MiB", flush=True)
    result = verdict(
        [r["tps"] for r in runs["a"]],
        [r["tps"] for r in runs["b"]],
        [r["resident_gib"] for arm in "ab" for r in runs[arm]],
        min_tier_gib=a.resident_gib - 0.1,
    )
    (out / "summary.json").write_text(json.dumps({"arms": arms, "verdict": result, "runs": runs}, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
