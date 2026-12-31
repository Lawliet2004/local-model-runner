#!/usr/bin/env python3
"""
Thorough evaluation suite for Qwen4-35B-A3B-Compact.strata on Strata 0.1.94 (4 GB VRAM, 131K):
  Suite A: Phase 1 Micro-Eval (8 tasks, exact same grader as campaign_lib.py)
  Suite B: Multi-gen consistency (3x greedy + 3x sampled on same 6 tasks as current_iq2s_audit)
  Suite C: Code retries (4 tasks up to 3 attempts incl. fixed retry_json_subset) + 2 forced bug-fix retries
  Suite D: Prefill & Decode speed profile + needle recall (56, 1K, 4K, 12K, 32K + warm TTFT + gen 128/512/1024)
  Suite E: Audit Tiers 1 (5x3), 2 (10 tasks), 3 (8 tasks) from bench/strata_131k_audit/run_audit.py
Saves incrementally after every suite under bench/compact_audit/.
"""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "strata_peak_campaign"))
sys.path.insert(0, str(ROOT / "bench" / "strata_131k_audit"))
sys.path.insert(0, str(ROOT / "bench"))

from campaign_lib import (
    BASE_URL,
    MICRO_EVAL_TASKS,
    HardwareMonitor,
    StrataServer,
    extract_code_block,
    grade_micro_task,
    parse_strata_log,
    run_python_check,
)
import test_current_iq2s_consistency as cur_audit
import run_audit as audit131

OUT_DIR = ROOT / "bench" / "compact_audit"
LOG_DIR = OUT_DIR / "logs"
CFG_PATH = ROOT / "configs" / "strata_compact_131k_nomtp.json"
OUT_JSON = OUT_DIR / "compact_full.json"


def chat_call(messages, max_tokens=1536, temperature=0.0, top_p=0.95, seed=42, timeout=600):
    return cur_audit.chat_call(messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed, timeout=timeout)


def save(data):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, indent=2))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG_PATH.read_text())
    cfg["env"]["STRATA_DECODE_TIMING"] = "1"
    cfg["env"]["STRATA_IO_STATS"] = "1"
    cfg["env"]["STRATA_RESIDENT_HEADROOM_GIB"] = "2.0"

    mon = HardwareMonitor(interval=0.5)
    srv = StrataServer("compact_full", cfg, mode="exact", tail_skip=0, prior=0.0, log_dir=LOG_DIR)

    report: Dict[str, Any] = {
        "model": "Qwen4-35B-A3B-Compact.strata",
        "engine": "strata 0.1.94 (cuda13, no MTP, --spec 2, --expert-cache 64)",
        "micro_eval": [],
        "consistency": [],
        "retries": [],
        "forced_retries": [],
        "speed_profile": [],
        "gen_length_curve": [],
        "tier1": [],
        "tier2": [],
        "tier3": [],
        "error": None,
    }

    try:
        mon.start()
        t_start = srv.start(timeout_s=180)
        mon.pgid = srv.pgid
        report["startup_s"] = round(t_start, 2)
        print(f"[compact] Ready in {t_start:.1f}s", flush=True)

        # Warmup
        _ = chat_call([{"role": "user", "content": "Say OK."}], max_tokens=16, temperature=0.0)

        # --- SUITE A: Phase 1 Micro-Eval (8 tasks) ---
        print("\n=== SUITE A: MICRO-EVAL (8 tasks) ===", flush=True)
        for t in MICRO_EVAL_TASKS:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            res = chat_call([{"role": "user", "content": t["prompt"]}], max_tokens=max(1536, t.get("max_tokens", 1024)), temperature=0.0, seed=1)
            ok, detail = (False, f"err:{res['error']}") if res["error"] else grade_micro_task(t, res["content"])
            rec = {
                "id": t["id"], "passed": ok, "detail": detail,
                "wall_tps": res["wall_decode_tps"], "eng_tps": res["engine_tps"],
                "prefill_tps": res["prefill_tps"], "ttft_s": res["ttft_s"],
                "comp_tok": res["completion_tokens"], "finish": res["finish_reason"],
            }
            report["micro_eval"].append(rec)
            print(f"  [{t['id']:22s}] {'PASS' if ok else 'FAIL'} | {res['completion_tokens']:4d}t | {res['wall_decode_tps']:5.2f} w / {res['engine_tps']:5.2f} e t/s | {detail[:60]}", flush=True)
            save(report)
        print(f"  -> Micro-Eval total: {sum(r['passed'] for r in report['micro_eval'])}/{len(report['micro_eval'])}", flush=True)

        # --- SUITE B: Speed Profile + Needle Recall (run early so we get clean prefill/decode numbers) ---
        print("\n=== SUITE B: PREFILL & DECODE SPEED PROFILE + NEEDLES ===", flush=True)
        for label, target_words, gen_max in [
            ("short_60", 0, 256),
            ("med_1k", 750, 256),
            ("ctx_4k", 3000, 256),
            ("ctx_12k", 9000, 256),
            ("ctx_32k", 24000, 256),
        ]:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            needle = f"SIGMA-{label.upper()}-7429"
            prompt = (
                "Write a clear technical explanation of how a B+ tree differs from an LSM tree for SSD storage, covering read amplification, write amplification, and space amplification."
                if target_words == 0
                else cur_audit.make_filler_prompt(
                    target_words, needle,
                    "First state the exact verification code found in the audit record above. Then explain concisely how SSD-backed MoE inference balances PCIe, DRAM, and VRAM caching."
                )
            )
            msgs = [{"role": "user", "content": prompt}]
            res = chat_call(msgs, max_tokens=gen_max, temperature=0.0, seed=1, timeout=900)
            recalled = (needle in (res["content"] + res["reasoning"])) if target_words > 0 else True
            row = {
                "label": label, "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                "prefill_tps": res["prefill_tps"], "ttft_s": res["ttft_s"],
                "wall_decode_tps": res["wall_decode_tps"], "engine_tps": res["engine_tps"],
                "needle_recalled": recalled, "error": res["error"],
            }
            report["speed_profile"].append(row)
            print(f"  [{label:9s}] p_tok={row['prompt_tokens']:6d} | prefill={row['prefill_tps']:6.1f} t/s (TTFT {row['ttft_s']:6.2f}s) | decode={row['wall_decode_tps']:5.2f} w / {row['engine_tps']:5.2f} e t/s | recall={recalled}", flush=True)
            save(report)
            if label in ("ctx_4k", "ctx_12k"):
                msgs2 = msgs + [
                    {"role": "assistant", "content": res["content"][:200] or f"The code is {needle}."},
                    {"role": "user", "content": "Repeat only the verification code and list 3 concise tuning knobs."},
                ]
                res2 = chat_call(msgs2, max_tokens=192, temperature=0.0, seed=2)
                wrow = {
                    "label": f"{label}_warm", "prompt_tokens": res2["prompt_tokens"], "completion_tokens": res2["completion_tokens"],
                    "prefill_tps": res2["prefill_tps"], "ttft_s": res2["ttft_s"],
                    "wall_decode_tps": res2["wall_decode_tps"], "engine_tps": res2["engine_tps"],
                    "needle_recalled": needle in (res2["content"] + res2["reasoning"]), "error": res2["error"],
                }
                report["speed_profile"].append(wrow)
                print(f"  [{wrow['label']:9s}] p_tok={wrow['prompt_tokens']:6d} | prefill={wrow['prefill_tps']:6.1f} t/s (TTFT {wrow['ttft_s']:6.2f}s) | decode={wrow['wall_decode_tps']:5.2f} w / {wrow['engine_tps']:5.2f} e t/s | recall={wrow['needle_recalled']}", flush=True)
                save(report)

        # --- SUITE C: Multi-gen consistency (2x greedy + 2x sampled to compare variance cleanly) ---
        print("\n=== SUITE C: MULTI-GEN CONSISTENCY (3x greedy + 3x sampled) ===", flush=True)
        for task in cur_audit.CONSISTENCY_TASKS:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            g_runs, s_runs = [], []
            for rep, seed in enumerate([1, 2, 3]):
                res = chat_call([{"role": "user", "content": task["prompt"]}], max_tokens=task["max_tokens"], temperature=0.0, seed=seed)
                ok, detail = (False, f"err:{res['error']}") if res["error"] else cur_audit.grade_consistency_task(task, res["content"])
                g_runs.append({"rep": rep, "seed": seed, "passed": ok, "detail": detail[:120], "sha": res["content_sha16"], "finish": res["finish_reason"], "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"]})
            for rep, seed in enumerate([101, 202, 303]):
                res = chat_call([{"role": "user", "content": task["prompt"]}], max_tokens=task["max_tokens"], temperature=0.6, top_p=0.95, seed=seed)
                ok, detail = (False, f"err:{res['error']}") if res["error"] else cur_audit.grade_consistency_task(task, res["content"])
                s_runs.append({"rep": rep, "seed": seed, "passed": ok, "detail": detail[:120], "sha": res["content_sha16"], "finish": res["finish_reason"], "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"]})
            rec = {
                "id": task["id"],
                "greedy_pass": f"{sum(r['passed'] for r in g_runs)}/3",
                "greedy_uniq": len({r["sha"] for r in g_runs}),
                "sampled_pass": f"{sum(r['passed'] for r in s_runs)}/3",
                "sampled_uniq": len({r["sha"] for r in s_runs}),
                "greedy_runs": g_runs,
                "sampled_runs": s_runs,
            }
            report["consistency"].append(rec)
            print(f"  [{task['id']:16s}] greedy={rec['greedy_pass']} (uniq={rec['greedy_uniq']}) | sampled={rec['sampled_pass']} (uniq={rec['sampled_uniq']})", flush=True)
            save(report)

        # --- SUITE D: Code Retries + Forced Bug-Fix Retries ---
        print("\n=== SUITE D: CODE RETRIES & FORCED BUG-FIX RETRIES ===", flush=True)
        for task in cur_audit.RETRY_TASKS:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            msgs = [{"role": "user", "content": task["prompt"]}]
            attempts = []
            for att in range(1, 4):
                res = chat_call(msgs, max_tokens=task["max_tokens"], temperature=0.0 if att == 1 else 0.2, seed=42 + att)
                code = extract_code_block(res["content"], "python")
                ok, detail = (False, f"err:{res['error']}") if res["error"] else run_python_check(code, task["test"])
                attempts.append({"attempt": att, "passed": ok, "detail": detail[:200], "finish": res["finish_reason"], "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"]})
                if ok:
                    break
                msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
                msgs.append({"role": "user", "content": f"Your code failed with:\n```\n{detail}\n```\nFix the bug and output ONLY the complete corrected Python code in a ```python block."})
            report["retries"].append({"id": task["id"], "attempts": attempts, "final_passed": attempts[-1]["passed"]})
            print(f"  [{task['id']:24s}] " + " -> ".join(f"a{a['attempt']}:{'PASS' if a['passed'] else 'FAIL'}({a['comp_tok']}t,{a['wall_tps']}t/s)" for a in attempts), flush=True)
            save(report)

        for task in cur_audit.FORCED_BUG_RETRIES:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            init_ok, init_err = run_python_check(task["buggy_code"], task["test"])
            msgs = [{"role": "user", "content": f"Fix all bugs in this Python code so it passes the tests. Output only the corrected Python code in a ```python block.\n```python\n{task['buggy_code']}\n```\nFailure output:\n```\n{init_err}\n```"}]
            attempts = []
            for att in range(1, 3):
                res = chat_call(msgs, max_tokens=task["max_tokens"], temperature=0.0 if att == 1 else 0.2, seed=70 + att)
                code = extract_code_block(res["content"], "python")
                ok, detail = (False, f"err:{res['error']}") if res["error"] else run_python_check(code, task["test"])
                attempts.append({"attempt": att, "passed": ok, "detail": detail[:200], "finish": res["finish_reason"], "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"]})
                if ok:
                    break
                msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
                msgs.append({"role": "user", "content": f"Still failing:\n```\n{detail}\n```\nOutput ONLY the complete fixed Python code in a ```python block."})
            report["forced_retries"].append({"id": task["id"], "attempts": attempts, "final_passed": attempts[-1]["passed"]})
            print(f"  [{task['id']:24s}] " + " -> ".join(f"fix{a['attempt']}:{'PASS' if a['passed'] else 'FAIL'}({a['comp_tok']}t,{a['wall_tps']}t/s)" for a in attempts), flush=True)
            save(report)

        # --- SUITE E: Audit Tiers 1, 2, 3 ---
        print("\n=== SUITE E: AUDIT TIER 1 (5 tasks) ===", flush=True)
        for item in audit131.TIER1_PROMPTS:
            res = chat_call([{"role": "user", "content": item["prompt"]}], max_tokens=1024, temperature=0.0, seed=1)
            ok, detail = (False, f"err:{res['error']}") if res["error"] else audit131.grade_tier1(item, res["content"])
            report["tier1"].append({"id": item["id"], "passed": ok, "detail": detail[:120], "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"], "finish": res["finish_reason"]})
            print(f"  [{item['id']:16s}] {'PASS' if ok else 'FAIL'} | {res['completion_tokens']:4d}t | {res['wall_decode_tps']:5.2f} t/s | {detail[:50]}", flush=True)
            save(report)

        print("\n=== SUITE E: AUDIT TIER 2 (10 tasks, max_tokens=2048) ===", flush=True)
        for item in audit131.TIER2_PROMPTS:
            res = chat_call([{"role": "user", "content": item["prompt"]}], max_tokens=2048, temperature=0.0, seed=1)
            ok, detail = (False, f"err:{res['error']}") if res["error"] else audit131.run_tier2_test(item, res["content"])
            report["tier2"].append({"id": item["id"], "passed": ok, "detail": detail[:120], "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"], "finish": res["finish_reason"]})
            print(f"  [{item['id']:20s}] {'PASS' if ok else 'FAIL'} | {res['completion_tokens']:4d}t ({res['finish_reason']}) | {res['wall_decode_tps']:5.2f} t/s | {detail[:50]}", flush=True)
            save(report)

        print("\n=== SUITE E: AUDIT TIER 3 (8 tasks, max_tokens=2048) ===", flush=True)
        for item in audit131.TIER3_PROMPTS:
            res = chat_call([{"role": "user", "content": item["prompt"]}], max_tokens=2048, temperature=0.0, seed=1)
            ok, detail = (False, f"err:{res['error']}") if res["error"] else audit131.grade_tier3(item, res["content"])
            report["tier3"].append({"id": item["id"], "passed": ok, "detail": detail[:120], "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"], "finish": res["finish_reason"]})
            print(f"  [{item['id']:20s}] {'PASS' if ok else 'FAIL'} | {res['completion_tokens']:4d}t ({res['finish_reason']}) | {res['wall_decode_tps']:5.2f} t/s | {detail[:50]}", flush=True)
            save(report)

    except Exception as e:
        report["error"] = str(e)
        print(f"[compact] ERROR: {e}", flush=True)
    finally:
        srv.stop()
        report["hw"] = mon.stop()
        report["log_stats"] = parse_strata_log(srv.engine_log_path if srv.engine_log_path.exists() else srv.log_path)
        save(report)
        print(f"\n[compact] Saved {OUT_JSON}", flush=True)
        print(f"[compact] HW: {report['hw']}", flush=True)
        ls = report["log_stats"]
        print(f"[compact] Log stats: hit={ls.get('expert_hit_pct_mean')}% pcie={ls.get('pcie_pct_mean')}% mtp={ls.get('mtp_accept_pct')}%", flush=True)


if __name__ == "__main__":
    main()
