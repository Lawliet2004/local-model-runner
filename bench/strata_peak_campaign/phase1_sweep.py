#!/usr/bin/env python3
"""
Phase 1: Peak Hardware Speedup Optimization (Autonomous Keep/Revert Loop)
Runs isolated knob sweeps on Strata Qwen4-35B-A3B, logs full profiling telemetry,
and enforces hard safety guardrails (peak_vram_mib <= 3750, zero quality regression).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import (
    BASE_TURBO_CONFIG,
    CAMPAIGN_DIR,
    HardwareMonitor,
    StrataServer,
    build_config,
    chat_completion,
    eval_config,
    parse_strata_log,
)

P1_DIR = CAMPAIGN_DIR / "phase1_tuning"
P1_LOGS = P1_DIR / "logs"
TRIALS_PATH = P1_DIR / "trials.jsonl"
BEST_STATE_PATH = P1_DIR / "best_state.json"


def load_trials() -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if TRIALS_PATH.exists():
        for line in TRIALS_PATH.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done[rec["tag"]] = rec
            except Exception:
                pass
    return done


def append_trial(rec: Dict[str, Any]):
    P1_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRIALS_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")


def load_best_state() -> Dict[str, Any]:
    if BEST_STATE_PATH.exists():
        return json.loads(BEST_STATE_PATH.read_text())
    return {
        "arg_overrides": {},
        "env_overrides": {},
        "tail_skip": 3,
        "prior": 3.0,
        "best_wall_tps": 0.0,
        "best_passed": 0,
        "best_vram": 9999,
        "best_tag": "baseline",
    }


def save_best_state(state: Dict[str, Any]):
    BEST_STATE_PATH.write_text(json.dumps(state, indent=2))


def print_row(rec: Dict[str, Any]):
    hw = rec.get("hw", {})
    ls = rec.get("log_stats", {})
    status = "ABORT" if (rec.get("error") or hw.get("safety_tripped")) else "OK"
    print(
        f"[{status:5s}] {rec['tag']:30s} | wall={rec['mean_wall_tps']:5.2f} (pk {rec['peak_wall_tps']:5.2f}) "
        f"| eng={rec['mean_engine_tps']:5.2f} | pass={rec['passed']}/{rec['total']} "
        f"| vram={hw.get('peak_vram_mib', -1):4d}M | swap={hw.get('peak_swap_mib', -1):4d}M "
        f"| hit={ls.get('expert_hit_pct_mean')}% | mtp={ls.get('mtp_accept_pct')}% "
        f"| {rec.get('decision', '')}",
        flush=True,
    )


def run_trial(
    done: Dict[str, Dict[str, Any]],
    tag: str,
    arg_overrides: Dict[str, Optional[str]],
    env_overrides: Dict[str, Optional[str]],
    tail_skip: int = 3,
    prior: float = 3.0,
    mode: str = "turbo",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if tag in done:
        print(f"[SKIP ] {tag} (already in trials.jsonl)", flush=True)
        return done[tag]
    cfg = build_config(
        BASE_TURBO_CONFIG,
        arg_overrides=arg_overrides,
        env_overrides=env_overrides,
        reasoning_budget_tokens=1024,
        enable_profiling=True,
    )
    rec = eval_config(
        tag=tag,
        cfg=cfg,
        mode=mode,
        tail_skip=tail_skip,
        prior=prior,
        log_dir=P1_LOGS,
        warmup=True,
    )
    rec["arg_overrides"] = arg_overrides
    rec["env_overrides"] = env_overrides
    if extra_meta:
        rec.update(extra_meta)
    append_trial(rec)
    done[tag] = rec
    print_row(rec)
    return rec


def is_safe(rec: Dict[str, Any], vram_cap: int = 3740) -> bool:
    hw = rec.get("hw", {})
    return (
        not rec.get("error")
        and not hw.get("safety_tripped")
        and 0 < hw.get("peak_vram_mib", 9999) <= vram_cap
    )


def should_keep(rec: Dict[str, Any], best: Dict[str, Any], vram_cap: int = 3740, min_gain_pct: float = 2.0) -> bool:
    if not is_safe(rec, vram_cap=vram_cap):
        return False
    if rec["passed"] < best["best_passed"]:
        return False
    base_tps = best["best_wall_tps"]
    if base_tps <= 0:
        return True
    gain_pct = 100.0 * (rec["mean_wall_tps"] - base_tps) / base_tps
    vram_drop = best["best_vram"] - rec["hw"]["peak_vram_mib"]
    if gain_pct >= min_gain_pct:
        return True
    if gain_pct >= -0.5 and vram_drop >= 40:
        return True
    return False


def stage_baseline(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.0: BASELINE (turbo 131K, reserve=640, TAIL_SKIP=3, PRIOR=3.0) ===", flush=True)
    rec = run_trial(done, "p1_baseline_r640", {}, {}, tail_skip=3, prior=3.0)
    if is_safe(rec, vram_cap=3750) and best["best_wall_tps"] == 0.0:
        best["best_wall_tps"] = rec["mean_wall_tps"]
        best["best_passed"] = rec["passed"]
        best["best_vram"] = rec["hw"]["peak_vram_mib"]
        best["best_tag"] = rec["tag"]
        save_best_state(best)


def stage_vram(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.1: VRAM RESERVE & KV FORMAT SWEEP ===", flush=True)
    # 600, 616, 632, 640 already tested and hit 3755-3761 MiB; sweep 672, 688, 704, 736 to find safe <= 3740 MiB sweet spot
    for res in ["672", "688", "704", "736"]:
        args = dict(best["arg_overrides"])
        args["--vram-reserve-mib"] = res
        rec = run_trial(done, f"p1_vram_r{res}", args, dict(best["env_overrides"]), best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=1.0):
            best["arg_overrides"] = args
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']} (new best: {best['best_wall_tps']} tok/s, {best['best_vram']} MiB)", flush=True)

    # Test --kv k8v4 vs q4_0 at winning safe reserve
    win_res = best["arg_overrides"].get("--vram-reserve-mib", "704")
    for kv_tag, kv_args in [
        ("p1_kv_k8v4_safe", {"--kv": "k8v4", "--vram-reserve-mib": win_res}),
        ("p1_kv_k8v4_r640", {"--kv": "k8v4", "--vram-reserve-mib": "640"}),
    ]:
        args = dict(best["arg_overrides"])
        args.update(kv_args)
        rec = run_trial(done, kv_tag, args, dict(best["env_overrides"]), best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["arg_overrides"] = args
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']} (new best: {best['best_wall_tps']} tok/s, {best['best_vram']} MiB)", flush=True)


def stage_vram_borrow(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.1B: PROMPT-BORROW VRAM RESERVE SWEEP (280..440 MiB) ===", flush=True)
    # Lower reserve gives >= 250 VRAM expert slots so prompt path BORROWS the cache instead of double-allocating 245 MiB!
    candidates = [
        ("p1_borrow_q4_r280", {"--vram-reserve-mib": "280", "--kv": "q4_0"}, {}),
        ("p1_borrow_q4_r320", {"--vram-reserve-mib": "320", "--kv": "q4_0"}, {}),
        ("p1_borrow_q4_r360", {"--vram-reserve-mib": "360", "--kv": "q4_0"}, {}),
        ("p1_borrow_q4_r400", {"--vram-reserve-mib": "400", "--kv": "q4_0"}, {}),
        ("p1_borrow_k8v4_r280", {"--vram-reserve-mib": "280", "--kv": "k8v4"}, {}),
        ("p1_borrow_k8v4_r360", {"--vram-reserve-mib": "360", "--kv": "k8v4"}, {}),
        ("p1_borrow_q4_r280_nokeep", {"--vram-reserve-mib": "280", "--kv": "q4_0"}, {"STRATA_MTP_KEEP": "0"}),
        ("p1_borrow_k8v4_r280_nokeep", {"--vram-reserve-mib": "280", "--kv": "k8v4"}, {"STRATA_MTP_KEEP": "0"}),
    ]
    for tag, a_ov, e_ov in candidates:
        rec = run_trial(done, tag, a_ov, e_ov, tail_skip=3, prior=3.0)
        if should_keep(rec, best, vram_cap=3745, min_gain_pct=1.0):
            best["arg_overrides"] = dict(a_ov)
            best["env_overrides"] = dict(e_ov)
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']} (new best: {best['best_wall_tps']} tok/s, {best['best_passed']}/8, {best['best_vram']} MiB)", flush=True)


def stage_vram_unlock(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.1C: VRAM UNLOCK (--prefill 64 / --kv-resident / --spec 4 / reserve 520..660) ===", flush=True)
    candidates = [
        ("p1_unlock_pf64_r640", {"--prefill": "64", "--vram-reserve-mib": "640"}, {}),
        ("p1_unlock_pf64_r560", {"--prefill": "64", "--vram-reserve-mib": "560"}, {}),
        ("p1_unlock_pf64_r520", {"--prefill": "64", "--vram-reserve-mib": "520"}, {}),
        ("p1_unlock_pf64_r480", {"--prefill": "64", "--vram-reserve-mib": "480"}, {}),
        ("p1_unlock_pf64_r560_k8v4", {"--prefill": "64", "--vram-reserve-mib": "560", "--kv": "k8v4"}, {}),
        ("p1_unlock_pf64_r560_spec4", {"--prefill": "64", "--vram-reserve-mib": "560", "--spec": "4"}, {"STRATA_VERIFY_MAX_T": "5"}),
        ("p1_unlock_pf128_r640_s0", {"--prefill": "128", "--vram-reserve-mib": "640", "--suffix-draft": "0"}, {}),
    ]
    for tag, a_ov, e_ov in candidates:
        rec = run_trial(done, tag, a_ov, e_ov, tail_skip=3, prior=3.0)
        if should_keep(rec, best, vram_cap=3745, min_gain_pct=1.0):
            best["arg_overrides"] = dict(a_ov)
            best["env_overrides"] = dict(e_ov)
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']} (new best: {best['best_wall_tps']} tok/s, {best['best_passed']}/8, {best['best_vram']} MiB)", flush=True)


def stage_reprofile(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.2: MIXED-WORKLOAD EXPERT RE-PROFILING ===", flush=True)
    profile_out = P1_DIR / "expert-profile-mixed.bin"
    if not profile_out.exists():
        args = dict(best["arg_overrides"])
        args["--expert-profile-save"] = str(profile_out)
        args["--expert-profile-save-every"] = "0"
        cfg = build_config(
            BASE_TURBO_CONFIG,
            arg_overrides=args,
            env_overrides=dict(best["env_overrides"]),
            reasoning_budget_tokens=512,
            enable_profiling=False,
        )
        mon = HardwareMonitor(interval=0.5)
        srv = StrataServer("p1_reprofile_collect", cfg, mode="exact", tail_skip=0, prior=0.0, log_dir=P1_LOGS)
        cal_prompts = [
            "Write a complete Python async HTTP rate limiter with token bucket and unit tests.",
            "Write a C++17 lock-free single-producer single-consumer ring buffer class with acquire/release atomics.",
            "You are a coding agent with tools read_file, edit_file, run_command. Emit a JSON tool call to inspect src/server.py and explain your debugging plan for a 502 error.",
            "Write a Blender Python (bpy) script to build a procedural architectural pavilion with columns, roof, PBR marble material, and three-point lighting.",
            "Generate a standalone SVG technical architecture diagram showing GPU VRAM, DDR5 RAM, NVMe SSD, and PCIe dataflow with styled boxes and arrows.",
            "Build a responsive HTML5/CSS/JS Kanban board with drag-and-drop, localStorage persistence, and dark mode toggle.",
            "Prove by induction that the sum of the first n odd integers equals n^2, and solve 3x = 7 (mod 19).",
            "Write a bash pipeline using awk, sort, and jq to aggregate HTTP 5xx latency percentiles from JSON access logs.",
        ]
        try:
            mon.start()
            srv.start(timeout_s=180)
            mon.pgid = srv.pgid
            for i, p in enumerate(cal_prompts):
                if mon.safety_tripped:
                    print(f"[reprofile] safety tripped: {mon.trip_reason}", flush=True)
                    break
                r = chat_completion([{"role": "user", "content": p}], max_tokens=512, temperature=0.0, timeout=180)
                print(f"  [cal {i+1}/{len(cal_prompts)}] {r['completion_tokens']} tok @ {r['wall_decode_tps']} tok/s", flush=True)
        finally:
            srv.stop()
            mon.stop()
        print(f"  [reprofile] saved exists={profile_out.exists()} size={profile_out.stat().st_size if profile_out.exists() else 0}", flush=True)

    if profile_out.exists() and profile_out.stat().st_size > 1000:
        args = dict(best["arg_overrides"])
        args["--expert-profile"] = str(profile_out)
        rec = run_trial(done, "p1_profile_mixed", args, dict(best["env_overrides"]), best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["arg_overrides"] = args
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']} (new best: {best['best_wall_tps']} tok/s)", flush=True)


def stage_spec(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.3: SPECULATIVE DECODING & MTP SWEEP ===", flush=True)
    # 1. --spec 4, 6 (5 is baseline)
    for sp in ["4", "6"]:
        args = dict(best["arg_overrides"])
        args["--spec"] = sp
        env = dict(best["env_overrides"])
        if sp == "6":
            env["STRATA_VERIFY_MAX_T"] = "7"
        rec = run_trial(done, f"p1_spec_{sp}", args, env, best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["arg_overrides"] = args
            best["env_overrides"] = env
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']}", flush=True)

    # 2. --suffix-draft 2, 4 (3 is baseline)
    for sd in ["2", "4"]:
        args = dict(best["arg_overrides"])
        args["--suffix-draft"] = sd
        rec = run_trial(done, f"p1_suffix_{sd}", args, dict(best["env_overrides"]), best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["arg_overrides"] = args
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']}", flush=True)

    # 3. STRATA_VERIFY_MAX_T 5, 7 (6 is baseline)
    for vt in ["5", "7"]:
        env = dict(best["env_overrides"])
        env["STRATA_VERIFY_MAX_T"] = vt
        rec = run_trial(done, f"p1_vmaxt_{vt}", dict(best["arg_overrides"]), env, best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["env_overrides"] = env
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']}", flush=True)

    # 4. --mtp-q4 head (vs all)
    args = dict(best["arg_overrides"])
    args["--mtp-q4"] = "head"
    rec = run_trial(done, "p1_mtpq4_head", args, dict(best["env_overrides"]), best["tail_skip"], best["prior"])
    if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
        best["arg_overrides"] = args
        best["best_wall_tps"] = rec["mean_wall_tps"]
        best["best_passed"] = rec["passed"]
        best["best_vram"] = rec["hw"]["peak_vram_mib"]
        best["best_tag"] = rec["tag"]
        save_best_state(best)
        print(f"  -> KEPT {rec['tag']}", flush=True)

    # 5. STRATA_MAPPED_DRAFT=0 (vs 1)
    env = dict(best["env_overrides"])
    env["STRATA_MAPPED_DRAFT"] = "0"
    rec = run_trial(done, "p1_mapped_draft_0", dict(best["arg_overrides"]), env, best["tail_skip"], best["prior"])
    if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
        best["env_overrides"] = env
        best["best_wall_tps"] = rec["mean_wall_tps"]
        best["best_passed"] = rec["passed"]
        best["best_vram"] = rec["hw"]["peak_vram_mib"]
        best["best_tag"] = rec["tag"]
        save_best_state(best)
        print(f"  -> KEPT {rec['tag']}", flush=True)


def stage_routing(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.4: ROUTING & SPARSITY PARETO FRONTIER ===", flush=True)
    # Dense 2D grid covering TAIL_SKIP (0,2,3,4,5,7) x PRIOR (0,1.5,2.5,3.0,3.5)
    grid = [
        (0, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, 0.0), (7, 0.0),
        (0, 1.5), (0, 2.5), (0, 3.0), (0, 3.5),
        (3, 1.5), (3, 2.5), (3, 3.5),
        (2, 3.0), (4, 2.5), (4, 3.0), (5, 3.0), (5, 3.5), (7, 3.0),
    ]
    for ts, pr in grid:
        tag = f"p1_route_ts{ts}_pr{str(pr).replace('.', 'p')}"
        rec = run_trial(
            done,
            tag,
            dict(best["arg_overrides"]),
            dict(best["env_overrides"]),
            tail_skip=ts,
            prior=pr,
            mode="turbo" if (ts > 0 or pr > 0) else "exact",
        )
        # Only update best if quality does not regress and speed improves >= +2%
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["tail_skip"] = ts
            best["prior"] = pr
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']} (new Pareto best: {best['best_wall_tps']} tok/s, {best['best_passed']}/8)", flush=True)


def stage_cpuio(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.5: CPU POOL, DDR5 BANDWIDTH & NVME I/O SWEEP ===", flush=True)
    trials = [
        ("p1_hcq8_1", {}, {"STRATA_HC_Q8": "1"}),
        ("p1_reuse_aio_0", {}, {"STRATA_REUSE_AIO": "0"}),
        ("p1_adapt_nowait_0", {}, {"STRATA_ADAPT_NOWAIT": "0"}),
        ("p1_pool_0246810", {"--pool-cores": "0,2,4,6,8,10"}, {}),
        ("p1_pool_12345", {"--pool-cores": "1,2,3,4,5"}, {}),
        ("p1_host_core_0", {"--host-core": "0"}, {}),
        ("p1_prefill_256", {"--prefill": "256"}, {}),
        ("p1_prefill_512", {"--prefill": "512"}, {}),
    ]
    for tag, a_ov, e_ov in trials:
        args = dict(best["arg_overrides"])
        args.update(a_ov)
        env = dict(best["env_overrides"])
        env.update(e_ov)
        rec = run_trial(done, tag, args, env, best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["arg_overrides"] = args
            best["env_overrides"] = env
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']}", flush=True)


def stage_phase1_champion_opt(done: Dict[str, Dict[str, Any]], best: Dict[str, Any]):
    print("\n=== STAGE 1.4: CHAMPION OPTIMIZATION (VRAM + PROFILE + MTP + PARETO + CPU/IO) ===", flush=True)
    # 1. Convert freed 77 MiB VRAM headroom (--suffix-draft 0) into hot GPU expert slots
    for res in ["616", "600", "584", "568"]:
        args = dict(best["arg_overrides"])
        args["--vram-reserve-mib"] = res
        rec = run_trial(done, f"p1_s0_r{res}", args, dict(best["env_overrides"]), best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=1.5):
            best["arg_overrides"] = args
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']} ({best['best_wall_tps']} tok/s, {best['best_vram']} MiB)", flush=True)

    # 2. Test k8v4 at winning reserve
    args = dict(best["arg_overrides"])
    args["--kv"] = "k8v4"
    rec = run_trial(done, "p1_s0_kv_k8v4", args, dict(best["env_overrides"]), best["tail_skip"], best["prior"])
    if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
        best["arg_overrides"] = args
        best["best_wall_tps"] = rec["mean_wall_tps"]
        best["best_passed"] = rec["passed"]
        best["best_vram"] = rec["hw"]["peak_vram_mib"]
        best["best_tag"] = rec["tag"]
        save_best_state(best)
        print(f"  -> KEPT {rec['tag']}", flush=True)

    # 3. Test mixed-workload expert-profile-mixed.bin on safe champion
    prof_mixed = P1_DIR / "expert-profile-mixed.bin"
    if prof_mixed.exists():
        args = dict(best["arg_overrides"])
        args["--expert-profile"] = str(prof_mixed)
        rec = run_trial(done, "p1_s0_profile_mixed", args, dict(best["env_overrides"]), best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=1.5):
            best["arg_overrides"] = args
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']}", flush=True)

    # 4. MTP / Speculation sweep on safe champion
    for tag, a_ov, e_ov in [
        ("p1_s0_spec4", {"--spec": "4"}, {"STRATA_VERIFY_MAX_T": "5"}),
        ("p1_s0_spec6", {"--spec": "6"}, {"STRATA_VERIFY_MAX_T": "7"}),
        ("p1_s0_vmaxt5", {}, {"STRATA_VERIFY_MAX_T": "5"}),
        ("p1_s0_vmaxt7", {}, {"STRATA_VERIFY_MAX_T": "7"}),
        ("p1_s0_mtpq4_head", {"--mtp-q4": "head"}, {}),
    ]:
        args = dict(best["arg_overrides"]); args.update(a_ov)
        env = dict(best["env_overrides"]); env.update(e_ov)
        rec = run_trial(done, tag, args, env, best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["arg_overrides"] = args
            best["env_overrides"] = env
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']}", flush=True)

    # 5. CPU pool, DDR5 & NVMe I/O sweep on safe champion
    for tag, a_ov, e_ov in [
        ("p1_s0_hcq8_1", {}, {"STRATA_HC_Q8": "1"}),
        ("p1_s0_reuse_aio_0", {}, {"STRATA_REUSE_AIO": "0"}),
        ("p1_s0_adapt_nowait_0", {}, {"STRATA_ADAPT_NOWAIT": "0"}),
        ("p1_s0_pool_0246810", {"--pool-cores": "0,2,4,6,8,10"}, {}),
        ("p1_s0_pool_12345", {"--pool-cores": "1,2,3,4,5"}, {}),
        ("p1_s0_prefill_256", {"--prefill": "256"}, {}),
        ("p1_s0_prefill_512", {"--prefill": "512"}, {}),
    ]:
        args = dict(best["arg_overrides"]); args.update(a_ov)
        env = dict(best["env_overrides"]); env.update(e_ov)
        rec = run_trial(done, tag, args, env, best["tail_skip"], best["prior"])
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["arg_overrides"] = args
            best["env_overrides"] = env
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT {rec['tag']}", flush=True)

    # 6. Routing & Sparsity Pareto Frontier (TAIL_SKIP x PRIOR)
    pareto_grid = [
        (0, 0.0), (2, 0.0), (3, 0.0), (5, 0.0), (7, 0.0),
        (0, 1.5), (0, 2.5), (0, 3.0), (0, 3.5),
        (3, 1.5), (3, 2.5), (3, 3.5),
        (4, 2.5), (4, 3.0), (5, 3.0), (7, 3.0),
    ]
    for ts, pr in pareto_grid:
        tag = f"p1_pareto_ts{ts}_pr{str(pr).replace('.', 'p')}"
        rec = run_trial(
            done,
            tag,
            dict(best["arg_overrides"]),
            dict(best["env_overrides"]),
            tail_skip=ts,
            prior=pr,
            mode="turbo" if (ts > 0 or pr > 0) else "exact",
        )
        if should_keep(rec, best, vram_cap=3740, min_gain_pct=2.0):
            best["tail_skip"] = ts
            best["prior"] = pr
            best["best_wall_tps"] = rec["mean_wall_tps"]
            best["best_passed"] = rec["passed"]
            best["best_vram"] = rec["hw"]["peak_vram_mib"]
            best["best_tag"] = rec["tag"]
            save_best_state(best)
            print(f"  -> KEPT PARETO {rec['tag']} ({best['best_wall_tps']} tok/s, {best['best_passed']}/8)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["baseline", "vram", "vram_borrow", "vram_unlock", "champion_opt", "reprofile", "spec", "routing", "cpuio", "all"],
        default="all",
    )
    a = ap.parse_args()
    done = load_trials()
    best = load_best_state()

    stages = {
        "baseline": stage_baseline,
        "vram": stage_vram,
        "vram_borrow": stage_vram_borrow,
        "vram_unlock": stage_vram_unlock,
        "champion_opt": stage_phase1_champion_opt,
        "reprofile": stage_reprofile,
        "spec": stage_spec,
        "routing": stage_routing,
        "cpuio": stage_cpuio,
    }
    order = ["baseline", "vram", "vram_borrow", "reprofile", "spec", "routing", "cpuio"] if a.stage == "all" else [a.stage]
    for s in order:
        stages[s](done, best)
    print("\n=== BEST STATE ===", flush=True)
    print(json.dumps(best, indent=2), flush=True)


if __name__ == "__main__":
    main()
