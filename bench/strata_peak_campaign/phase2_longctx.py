#!/usr/bin/env python3
"""
Phase 2: Linear Context-Window Scaling & High-Volume Stress Matrix (131K -> 262K -> 512K -> 1M)
Tests 3 distinct needles (10%, 50%, 90% depth) + 1 cross-file multi-hop coding question,
cold vs prompt-cache-warm TTFT, prefill/decode tok/s, VRAM/RAM/swap, and safe ceiling probing.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import (
    BASE_TURBO_CONFIG,
    CAMPAIGN_DIR,
    ROOT,
    HardwareMonitor,
    StrataServer,
    build_config,
    chat_completion,
    parse_strata_log,
    query_gpu,
    query_mem,
)

P2_DIR = CAMPAIGN_DIR / "phase2_longctx"
P2_LOGS = P2_DIR / "logs"
RESULTS_PATH = P2_DIR / "longctx_matrix.jsonl"


def build_repo_corpus(target_chars: int) -> str:
    """Concatenate real repository source files, configs, and logs to reach target_chars."""
    exts = {".py", ".sh", ".md", ".json", ".patch", ".hpp", ".cpp"}
    skip_dirs = {".git", ".venv", ".venv-strata", ".venv-hf", ".venv-neutrino", "models", "node_modules", ".cuda-toolkit"}
    chunks: List[str] = []
    total = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(sd in p.parts for sd in skip_dirs):
            continue
        if "strata_peak_campaign" in p.parts:
            continue
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        if not txt.strip():
            continue
        block = f"\n\n### FILE: {p.relative_to(ROOT)}\n{txt[:25000]}\n"
        chunks.append(block)
        total += len(block)
        if total >= target_chars:
            break
    base = "".join(chunks) or ("def placeholder(x): return x + 1\n" * 200)
    out: List[str] = []
    cur = 0
    rep = 0
    while cur < target_chars:
        header = f"\n# === ARCHIVE SHARD {rep} ===\n"
        out.append(header)
        out.append(base)
        cur += len(header) + len(base)
        rep += 1
    return "".join(out)[:target_chars]


def build_haystack_prompt(lk: int) -> Dict[str, Any]:
    # Calibrated from repo corpus: ~3.05 chars per token
    target_chars = int(lk * 1024 * 3.05)
    corpus = build_repo_corpus(target_chars)

    n1 = f"NEEDLE_ALPHA_{lk}K = 'OMEGA-{lk}17-PINE'"
    n2 = f"NEEDLE_BETA_{lk}K = 'DELTA-{lk}42-CEDAR'"
    n3 = f"NEEDLE_GAMMA_{lk}K = 'SIGMA-{lk}89-MAPLE'"

    # Multi-hop cross-file coding facts placed at 20% and 80% depth
    base_val = 17 + (lk % 13)
    mult_val = 3 + (lk % 5)
    offset_val = 11 + (lk % 7)
    expected_hop = base_val * mult_val + offset_val

    hop_a = (
        f"\n### FILE: services/quota_alpha_{lk}k.py\n"
        f"QUOTA_BASE_{lk}K = {base_val}\n"
        f"QUOTA_MULTIPLIER_{lk}K = {mult_val}\n"
    )
    hop_b = (
        f"\n### FILE: services/quota_beta_{lk}k.py\n"
        f"# Uses QUOTA_BASE_{lk}K and QUOTA_MULTIPLIER_{lk}K from services/quota_alpha_{lk}k.py\n"
        f"QUOTA_OFFSET_{lk}K = {offset_val}\n"
        f"def compute_effective_quota_{lk}k():\n"
        f"    return QUOTA_BASE_{lk}K * QUOTA_MULTIPLIER_{lk}K + QUOTA_OFFSET_{lk}K\n"
    )

    L = len(corpus)
    cuts = [int(L * f) for f in (0.10, 0.20, 0.50, 0.80, 0.90)]
    haystack = (
        corpus[: cuts[0]]
        + f"\n# NOTE: {n1}\n"
        + corpus[cuts[0] : cuts[1]]
        + hop_a
        + corpus[cuts[1] : cuts[2]]
        + f"\n# NOTE: {n2}\n"
        + corpus[cuts[2] : cuts[3]]
        + hop_b
        + corpus[cuts[3] : cuts[4]]
        + f"\n# NOTE: {n3}\n"
        + corpus[cuts[4] :]
    )

    cold_q = (
        f"{haystack}\n\n"
        f"TASK:\n"
        f"1. Output the exact string values of `NEEDLE_ALPHA_{lk}K`, `NEEDLE_BETA_{lk}K`, and `NEEDLE_GAMMA_{lk}K`, one per line.\n"
        f"2. Compute the exact integer returned by `compute_effective_quota_{lk}k()` using the constants from "
        f"`services/quota_alpha_{lk}k.py` and `services/quota_beta_{lk}k.py`, and write `EFFECTIVE_QUOTA=<int>` on the final line."
    )
    warm_q = (
        f"{haystack}\n\n"
        f"QUICK CHECK: Repeat only `NEEDLE_GAMMA_{lk}K` and `EFFECTIVE_QUOTA=<int>`."
    )
    return {
        "cold_prompt": cold_q,
        "warm_prompt": warm_q,
        "needles": [f"OMEGA-{lk}17-PINE", f"DELTA-{lk}42-CEDAR", f"SIGMA-{lk}89-MAPLE"],
        "expected_hop": expected_hop,
    }


def load_done() -> set:
    done = set()
    if RESULTS_PATH.exists():
        for line in RESULTS_PATH.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                done.add((r["tier_label"], r["target_k"], r.get("kv_mode", "")))
            except Exception:
                pass
    return done


def append_result(rec: Dict[str, Any]):
    P2_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")


def run_tier(
    tier_label: str,
    max_context: int,
    fill_ks: List[int],
    base_cfg_path: Path,
    kv_mode: str = "k8v4",
    kv_resident: str = "4096",
    vram_reserve: str = "640",
    tail_skip: int = 3,
    prior: float = 3.0,
    extra_args: Optional[Dict[str, Optional[str]]] = None,
    done: Optional[set] = None,
) -> bool:
    """Returns True if tier stayed safe, False if aborted due to VRAM/RAM/startup limit."""
    print(
        f"\n=== PHASE 2 TIER: {tier_label} (max_ctx={max_context}, kv={kv_mode}, kv_res={kv_resident}, vram_res={vram_reserve}) ===",
        flush=True,
    )
    args_ov: Dict[str, Optional[str]] = {
        "--max-context": str(max_context),
        "--kv": kv_mode,
        "--kv-resident": kv_resident,
        "--vram-reserve-mib": vram_reserve,
    }
    if extra_args:
        args_ov.update(extra_args)

    cfg = build_config(
        base_cfg_path,
        arg_overrides=args_ov,
        reasoning_budget_tokens=512,
        enable_profiling=True,
    )

    tag = f"p2_{tier_label}_{kv_mode}_kr{kv_resident}"
    mon = HardwareMonitor(interval=1.0)
    srv = StrataServer(tag, cfg, mode="turbo", tail_skip=tail_skip, prior=prior, log_dir=P2_LOGS)
    safe = True

    try:
        mon.start()
        t_start = srv.start(timeout_s=240)
        mon.pgid = srv.pgid
        print(f"[server] {tag} started in {t_start}s | gpu={query_gpu()} mem={query_mem()}", flush=True)

        for lk in fill_ks:
            if done and (tier_label, lk, f"{kv_mode}_kr{kv_resident}") in done:
                print(f"  [SKIP] {tier_label} {lk}K ({kv_mode}_kr{kv_resident})", flush=True)
                continue
            if mon.safety_tripped:
                safe = False
                break

            hp = build_haystack_prompt(lk)
            g0 = query_gpu()
            m0 = query_mem()
            # Timeout scales with prompt size (at ~100 tok/s prefill, 480K takes ~4800s; cap cleanly)
            req_timeout = max(600, int(lk * 14))
            cold_res = chat_completion(
                [{"role": "user", "content": hp["cold_prompt"]}],
                max_tokens=384,
                temperature=0.0,
                timeout=req_timeout,
            )
            g1 = query_gpu()
            m1 = query_mem()

            ct = cold_res["content"] + "\n" + cold_res["reasoning"]
            needle_hits = sum(1 for tok in hp["needles"] if tok in ct)
            hop_m = re.search(r"EFFECTIVE_QUOTA\s*=\s*(\d+)", cold_res["content"])
            hop_val = int(hop_m.group(1)) if hop_m else None
            hop_ok = (hop_val == hp["expected_hop"]) or (str(hp["expected_hop"]) in cold_res["content"])

            warm_ttft = -1.0
            warm_tps = 0.0
            if not cold_res["error"] and not mon.safety_tripped:
                warm_res = chat_completion(
                    [
                        {"role": "user", "content": hp["cold_prompt"]},
                        {"role": "assistant", "content": cold_res["content"] or "OK"},
                        {"role": "user", "content": f"QUICK CHECK: Repeat only `NEEDLE_GAMMA_{lk}K` and `EFFECTIVE_QUOTA=<int>`."},
                    ],
                    max_tokens=128,
                    temperature=0.0,
                    timeout=300,
                )
                warm_ttft = warm_res["ttft_s"]
                warm_tps = warm_res["wall_decode_tps"]

            log_stats = parse_strata_log(srv.log_path)
            rec = {
                "tier_label": tier_label,
                "max_context": max_context,
                "kv_mode": f"{kv_mode}_kr{kv_resident}",
                "target_k": lk,
                "prompt_tokens": cold_res["prompt_tokens"],
                "completion_tokens": cold_res["completion_tokens"],
                "prefill_tps": cold_res["prefill_tps"],
                "cold_ttft_s": cold_res["ttft_s"],
                "warm_ttft_s": warm_ttft,
                "wall_decode_tps": cold_res["wall_decode_tps"],
                "engine_tps": cold_res["engine_tps"],
                "warm_decode_tps": warm_tps,
                "needle_hits": needle_hits,
                "needle_total": 3,
                "multihop_ok": hop_ok,
                "multihop_expected": hp["expected_hop"],
                "multihop_got": hop_val,
                "error": cold_res["error"] or (mon.trip_reason if mon.safety_tripped else None),
                "gpu_before": g0,
                "gpu_after": g1,
                "mem_before": m0,
                "mem_after": m1,
                "peak_vram_mib": mon.peak_vram_mib,
                "peak_swap_mib": mon.peak_swap_mib,
                "peak_rss_mib": mon.peak_rss_mib,
                "min_ram_avail_mib": mon.min_ram_avail_mib,
                "max_temp_c": mon.max_temp_c,
                "log_stats": log_stats,
                "log_path": str(srv.log_path),
            }
            append_result(rec)
            print(
                f"  [{tier_label} {lk:3d}K] actual={rec['prompt_tokens']:6d}t | prefill={rec['prefill_tps']:5.1f}t/s "
                f"| cold_ttft={rec['cold_ttft_s']:6.1f}s warm_ttft={rec['warm_ttft_s']:5.2f}s "
                f"| dec={rec['wall_decode_tps']:5.2f}t/s | needles={needle_hits}/3 hop={hop_ok} "
                f"| vram={mon.peak_vram_mib}M swap={mon.peak_swap_mib}M err={rec['error']}",
                flush=True,
            )
            if rec["error"] or mon.safety_tripped:
                safe = False
                break
    except Exception as e:
        safe = False
        hw = mon.stop()
        rec = {
            "tier_label": tier_label,
            "max_context": max_context,
            "kv_mode": f"{kv_mode}_kr{kv_resident}",
            "target_k": 0,
            "error": f"STARTUP_OR_RUN_ERROR: {e}",
            "peak_vram_mib": hw["peak_vram_mib"],
            "peak_swap_mib": hw["peak_swap_mib"],
            "peak_rss_mib": hw["peak_rss_mib"],
            "min_ram_avail_mib": hw["min_ram_avail_mib"],
            "log_path": str(srv.log_path),
        }
        append_result(rec)
        print(f"  [FAIL {tier_label}] {e}", flush=True)
        srv.stop()
        return False
    finally:
        srv.stop()
        mon.stop()
    return safe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BASE_TURBO_CONFIG))
    ap.add_argument("--tiers", nargs="+", default=["131k", "262k", "512k", "1m"])
    ap.add_argument("--kv", default="k8v4")
    ap.add_argument("--kv-resident", default="4096")
    ap.add_argument("--vram-reserve", default="640")
    ap.add_argument("--tail-skip", type=int, default=3)
    ap.add_argument("--prior", type=float, default=3.0)
    a = ap.parse_args()

    done = load_done()
    cfg_path = Path(a.config)

    tier_defs = {
        "131k": (131072, [8, 32, 64, 96, 120]),
        "262k": (262144, [64, 128, 192, 240]),
        "512k": (524288, [128, 256, 384, 480]),
        "1m": (1048576, [256, 512, 768, 960]),
    }

    for t in a.tiers:
        if t not in tier_defs:
            continue
        max_ctx, fills = tier_defs[t]
        ok = run_tier(
            t,
            max_ctx,
            fills,
            cfg_path,
            kv_mode=a.kv,
            kv_resident=a.kv_resident,
            vram_reserve=a.vram_reserve,
            tail_skip=a.tail_skip,
            prior=a.prior,
            done=done,
        )
        if not ok and t in ("512k", "1m"):
            print(f"[phase2] {t} hit limit with kv={a.kv} kv_resident={a.kv_resident}; trying fallback kv=q4_0 kv_resident=4096 --kv-grow...", flush=True)
            run_tier(
                t + "_fallback",
                max_ctx,
                fills[:2],
                cfg_path,
                kv_mode="q4_0",
                kv_resident="4096",
                vram_reserve=a.vram_reserve,
                tail_skip=a.tail_skip,
                prior=a.prior,
                extra_args={"--kv-grow": ""},
                done=done,
            )


if __name__ == "__main__":
    main()
