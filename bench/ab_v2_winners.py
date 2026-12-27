#!/usr/bin/env python3
"""
Controlled interleaved A/B verification for the winning Strata v2 optimizations:
  1. --prefill-head-alias --short-read 0 (reclaiming 333 MiB LM head -> 3x VRAM expert cache hit rate!)
  2. --kv k8v4 + --prefill-head-alias (INT8 K recall + 50% hit rate under 3750 MiB!)
  3. STRATA_FUSE_WAIT=1 & STRATA_VERIFY_ASYNC_LAUNCH=1
  4. head-alias + dynamic ssd-fast / turbo (with real route_prior_top8)
  5. 262K tier upgrade (layer-major + RAM_ADAPT=4 + head-alias)
  6. Long-prompt prefill regression check (8K cold prompt)
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from bench_new_opts import OUT_DIR, STRATA_262K_CFG, STRATA_PEAK_CFG, run_single_arm


def summarize_pair(name, a_rows, b_rows, key="mean_decode_tps"):
    a = [r[key] for r in a_rows]
    b = [r[key] for r in b_rows]
    ratios = [round(bv / av, 4) if av > 0 else 0.0 for av, bv in zip(a, b)]
    return {
        "name": name,
        "a": a,
        "b": b,
        "a_median": round(statistics.median(a), 2),
        "b_median": round(statistics.median(b), 2),
        "paired_ratios": ratios,
        "median_ratio": round(statistics.median(ratios), 4),
    }


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "head-alias"

    if cmd == "head-alias":
        # 2 interleaved pairs on pinned 4.0 GiB resident RAM, temp=0.0 for clean deterministic timing
        base, ha320, ha_k8v4, ha_fuse_async = [], [], [], []
        for p in range(2):
            base.append(run_single_arm(f"ab_base_p{p}", STRATA_PEAK_CFG, {}, {}, temperature=0.0))
            ha320.append(run_single_arm(
                f"ab_ha_r320_p{p}", STRATA_PEAK_CFG,
                {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "320"},
                {}, temperature=0.0,
            ))
            ha_fuse_async.append(run_single_arm(
                f"ab_ha_r220_fa_p{p}", STRATA_PEAK_CFG,
                {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "220"},
                {"STRATA_FUSE_WAIT": "1", "STRATA_VERIFY_ASYNC_LAUNCH": "1"},
                temperature=0.0,
            ))
            ha_k8v4.append(run_single_arm(
                f"ab_ha_k8v4_r220_p{p}", STRATA_PEAK_CFG,
                {"--prefill-head-alias": "", "--short-read": "0", "--kv": "k8v4", "--vram-reserve-mib": "220"},
                {"STRATA_FUSE_WAIT": "1", "STRATA_VERIFY_ASYNC_LAUNCH": "1"},
                temperature=0.0,
            ))
        summary = {
            "ha_r320_vs_base": summarize_pair("ha_r320_vs_base", base, ha320),
            "ha_r220_fa_vs_base": summarize_pair("ha_r220_fa_vs_base", base, ha_fuse_async),
            "ha_k8v4_r220_vs_base": summarize_pair("ha_k8v4_r220_vs_base", base, ha_k8v4),
            "runs": base + ha320 + ha_fuse_async + ha_k8v4,
        }
        (OUT_DIR / "ab_head_alias.json").write_text(json.dumps(summary, indent=2))
        print("\n=== AB HEAD ALIAS SUMMARY ===", flush=True)
        for k in ("ha_r320_vs_base", "ha_r220_fa_vs_base", "ha_k8v4_r220_vs_base"):
            print(k, json.dumps(summary[k]), flush=True)

    elif cmd == "turbo-and-prefill":
        rows = [
            # Check exact head-alias with 8K prefill (no regression vs non-alias!)
            run_single_arm(
                "pf8k_base", STRATA_PEAK_CFG, {}, {}, temperature=0.0, long_prompt_tokens=8000,
            ),
            run_single_arm(
                "pf8k_ha_r220", STRATA_PEAK_CFG,
                {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "220"},
                {"STRATA_FUSE_WAIT": "1", "STRATA_VERIFY_ASYNC_LAUNCH": "1"},
                temperature=0.0, long_prompt_tokens=8000,
            ),
            # Check head-alias + ssd-fast & turbo (route_prior_top8!)
            run_single_arm(
                "ha_ssdfast_p0", STRATA_PEAK_CFG,
                {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "220"},
                {"STRATA_FUSE_WAIT": "1", "STRATA_VERIFY_ASYNC_LAUNCH": "1", "STRATA_ROUTE_TAIL_SKIP": "3", "STRATA_ROUTE_TAIL_SKIP_SSD": "1"},
                temperature=0.0,
            ),
            run_single_arm(
                "ha_ssdfast_prior1p0", STRATA_PEAK_CFG,
                {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "220"},
                {"STRATA_FUSE_WAIT": "1", "STRATA_VERIFY_ASYNC_LAUNCH": "1", "STRATA_ROUTE_TAIL_SKIP": "3", "STRATA_ROUTE_TAIL_SKIP_SSD": "1", "STRATA_ROUTE_PRIOR": "1.0"},
                temperature=0.0,
            ),
            run_single_arm(
                "ha_turbo_prior1p0", STRATA_PEAK_CFG,
                {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "220"},
                {"STRATA_FUSE_WAIT": "1", "STRATA_VERIFY_ASYNC_LAUNCH": "1", "STRATA_ROUTE_TAIL_SKIP": "3", "STRATA_ROUTE_TAIL_SKIP_SSD": "0", "STRATA_ROUTE_PRIOR": "1.0"},
                temperature=0.0,
            ),
            # Check 262K upgrade
            run_single_arm("262k_base", STRATA_262K_CFG, {}, {}, temperature=0.0, long_prompt_tokens=8000),
            run_single_arm(
                "262k_lm_ram4_ha", STRATA_262K_CFG,
                {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "320"},
                {"STRATA_PREFILL_LAYER_MAJOR": "1", "STRATA_PREFILL_LM_MARGIN_MIB": "32", "STRATA_RAM_ADAPT": "4", "STRATA_FUSE_WAIT": "1", "STRATA_VERIFY_ASYNC_LAUNCH": "1"},
                temperature=0.0, long_prompt_tokens=8000,
            ),
        ]
        (OUT_DIR / "turbo_prefill_262k.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
