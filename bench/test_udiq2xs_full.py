#!/usr/bin/env python3
"""
Full quality/consistency/retry/tier1-3/speed audit for Unsloth UD-IQ2_XS on Strata 131K exact.
Identical tasks & graders to current_iq2s_audit and compact_audit.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "strata_peak_campaign"))
sys.path.insert(0, str(ROOT / "bench" / "strata_131k_audit"))
sys.path.insert(0, str(ROOT / "bench"))

from campaign_lib import HardwareMonitor, StrataServer, extract_code_block, parse_strata_log, run_python_check
import test_current_iq2s_consistency as cur_audit
import run_audit as audit131

OUT_DIR = ROOT / "bench" / "udiq2xs_audit"
LOG_DIR = OUT_DIR / "logs"
CFG_PATH = ROOT / "configs" / "strata_udiq2xs_131k_peak.json"
OUT_JSON = OUT_DIR / "udiq2xs_full.json"


def save(data):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, indent=2))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG_PATH.read_text())
    cfg["reasoning_budget_tokens"] = 1536
    cfg["env"]["STRATA_DECODE_TIMING"] = "1"
    cfg["env"]["STRATA_IO_STATS"] = "1"

    mon = HardwareMonitor(interval=0.5)
    srv = StrataServer("udiq2xs_full", cfg, mode="exact", tail_skip=0, prior=0.0, log_dir=LOG_DIR)
    report = {
        "model": "Qwen4-35B-A3B-UD-IQ2_XS (Unsloth Dynamic v3.5)",
        "engine": "strata 0.1.78 (exact, 131K, MTP)",
        "consistency": [],
        "retries": [],
        "forced_retries": [],
        "speed_profile": [],
        "tier1": [],
        "tier2": [],
        "tier3": [],
        "error": None,
    }
    try:
        mon.start()
        report["startup_s"] = srv.start(timeout_s=180)
        mon.pgid = srv.pgid
        print(f"[ud-iq2xs] Ready in {report['startup_s']}s", flush=True)
        _ = cur_audit.chat_call([{"role": "user", "content": "Say OK."}], max_tokens=16, temperature=0.0)

        print("\n=== 1. CONSISTENCY (3x greedy + 3x sampled) ===", flush=True)
        for task in cur_audit.CONSISTENCY_TASKS:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY:{mon.trip_reason}")
            g_runs, s_runs = [], []
            for rep, seed in enumerate([1, 2, 3]):
                r = cur_audit.chat_call([{"role": "user", "content": task["prompt"]}], max_tokens=task["max_tokens"], temperature=0.0, seed=seed)
                ok, det = (False, f"err:{r['error']}") if r["error"] else cur_audit.grade_consistency_task(task, r["content"])
                g_runs.append({"rep": rep, "passed": ok, "detail": det[:120], "sha": r["content_sha16"], "tok": r["completion_tokens"], "wall_tps": r["wall_decode_tps"]})
            for rep, seed in enumerate([101, 202, 303]):
                r = cur_audit.chat_call([{"role": "user", "content": task["prompt"]}], max_tokens=task["max_tokens"], temperature=0.6, top_p=0.95, seed=seed)
                ok, det = (False, f"err:{r['error']}") if r["error"] else cur_audit.grade_consistency_task(task, r["content"])
                s_runs.append({"rep": rep, "passed": ok, "detail": det[:120], "sha": r["content_sha16"], "tok": r["completion_tokens"], "wall_tps": r["wall_decode_tps"]})
            rec = {
                "id": task["id"],
                "greedy_pass": f"{sum(x['passed'] for x in g_runs)}/3",
                "greedy_uniq": len({x["sha"] for x in g_runs}),
                "sampled_pass": f"{sum(x['passed'] for x in s_runs)}/3",
                "sampled_uniq": len({x["sha"] for x in s_runs}),
                "greedy_runs": g_runs,
                "sampled_runs": s_runs,
            }
            report["consistency"].append(rec)
            print(f"  [{task['id']:16s}] greedy={rec['greedy_pass']} (uniq={rec['greedy_uniq']}) | sampled={rec['sampled_pass']} (uniq={rec['sampled_uniq']})", flush=True)
            save(report)

        print("\n=== 2. CODE RETRIES + FORCED BUG-FIX RETRIES ===", flush=True)
        for task in cur_audit.RETRY_TASKS:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY:{mon.trip_reason}")
            msgs = [{"role": "user", "content": task["prompt"]}]
            attempts = []
            for att in range(1, 4):
                r = cur_audit.chat_call(msgs, max_tokens=task["max_tokens"], temperature=0.0 if att == 1 else 0.2, seed=42 + att)
                code = extract_code_block(r["content"], "python")
                ok, det = (False, f"err:{r['error']}") if r["error"] else run_python_check(code, task["test"])
                attempts.append({"attempt": att, "passed": ok, "detail": det[:200], "finish": r["finish_reason"], "tok": r["completion_tokens"], "wall_tps": r["wall_decode_tps"]})
                if ok:
                    break
                msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
                msgs.append({"role": "user", "content": f"Your code failed with:\n```\n{det}\n```\nFix the bug and output ONLY the complete corrected Python code in a ```python block."})
            report["retries"].append({"id": task["id"], "attempts": attempts, "final_passed": attempts[-1]["passed"]})
            print(f"  [{task['id']:24s}] " + " -> ".join(f"a{a['attempt']}:{'PASS' if a['passed'] else 'FAIL'}({a['tok']}t,{a['wall_tps']}t/s)" for a in attempts), flush=True)
            save(report)

        for task in cur_audit.FORCED_BUG_RETRIES:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY:{mon.trip_reason}")
            _, init_err = run_python_check(task["buggy_code"], task["test"])
            msgs = [{"role": "user", "content": f"Fix all bugs in this Python code so it passes the tests. Output only the corrected Python code in a ```python block.\n```python\n{task['buggy_code']}\n```\nFailure output:\n```\n{init_err}\n```"}]
            attempts = []
            for att in range(1, 3):
                r = cur_audit.chat_call(msgs, max_tokens=task["max_tokens"], temperature=0.0 if att == 1 else 0.2, seed=70 + att)
                code = extract_code_block(r["content"], "python")
                ok, det = (False, f"err:{r['error']}") if r["error"] else run_python_check(code, task["test"])
                attempts.append({"attempt": att, "passed": ok, "detail": det[:200], "finish": r["finish_reason"], "tok": r["completion_tokens"], "wall_tps": r["wall_decode_tps"]})
                if ok:
                    break
                msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
                msgs.append({"role": "user", "content": f"Still failing:\n```\n{det}\n```\nOutput ONLY the complete fixed Python code in a ```python block."})
            report["forced_retries"].append({"id": task["id"], "attempts": attempts, "final_passed": attempts[-1]["passed"]})
            print(f"  [{task['id']:24s}] " + " -> ".join(f"fix{a['attempt']}:{'PASS' if a['passed'] else 'FAIL'}({a['tok']}t,{a['wall_tps']}t/s)" for a in attempts), flush=True)
            save(report)

        print("\n=== 3. SPEED PROFILE + NEEDLE RECALL (56..32K) ===", flush=True)
        for label, target_words, gen_max in [("short_60", 0, 256), ("med_1k", 750, 256), ("ctx_4k", 3000, 256), ("ctx_12k", 9000, 256), ("ctx_32k", 24000, 256)]:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY:{mon.trip_reason}")
            needle = f"SIGMA-{label.upper()}-7429"
            prompt = (
                "Write a clear technical explanation of how a B+ tree differs from an LSM tree for SSD storage."
                if target_words == 0
                else cur_audit.make_filler_prompt(target_words, needle, "First state the exact verification code found in the audit record above, then summarize 3 MoE caching trade-offs.")
            )
            msgs = [{"role": "user", "content": prompt}]
            r = cur_audit.chat_call(msgs, max_tokens=gen_max, temperature=0.0, seed=1, timeout=600)
            rec = (needle in (r["content"] + r["reasoning"])) if target_words > 0 else True
            row = {"label": label, "p_tok": r["prompt_tokens"], "prefill_tps": r["prefill_tps"], "ttft_s": r["ttft_s"], "wall_tps": r["wall_decode_tps"], "eng_tps": r["engine_tps"], "recall": rec}
            report["speed_profile"].append(row)
            print(f"  [{label:9s}] p_tok={row['p_tok']:6d} | pf={row['prefill_tps']:6.1f} t/s (TTFT {row['ttft_s']:6.2f}s) | dec={row['wall_tps']:5.2f} w / {row['eng_tps']:5.2f} e t/s | rec={rec}", flush=True)
            save(report)
            if label in ("ctx_4k", "ctx_12k"):
                msgs2 = msgs + [{"role": "assistant", "content": r["content"][:200] or f"The code is {needle}."}, {"role": "user", "content": "Repeat only the verification code."}]
                r2 = cur_audit.chat_call(msgs2, max_tokens=128, temperature=0.0, seed=2)
                wrow = {"label": f"{label}_warm", "p_tok": r2["prompt_tokens"], "prefill_tps": r2["prefill_tps"], "ttft_s": r2["ttft_s"], "wall_tps": r2["wall_decode_tps"], "eng_tps": r2["engine_tps"], "recall": needle in (r2["content"] + r2["reasoning"])}
                report["speed_profile"].append(wrow)
                print(f"  [{wrow['label']:9s}] p_tok={wrow['p_tok']:6d} | pf={wrow['prefill_tps']:6.1f} t/s (TTFT {wrow['ttft_s']:6.2f}s) | dec={wrow['wall_tps']:5.2f} w / {wrow['eng_tps']:5.2f} e t/s | rec={wrow['recall']}", flush=True)
                save(report)

        print("\n=== 4. AUDIT TIERS 1, 2, 3 ===", flush=True)
        for item in audit131.TIER1_PROMPTS:
            r = cur_audit.chat_call([{"role": "user", "content": item["prompt"]}], max_tokens=1024, temperature=0.0, seed=1)
            ok, det = (False, f"err:{r['error']}") if r["error"] else audit131.grade_tier1(item, r["content"])
            report["tier1"].append({"id": item["id"], "passed": ok, "detail": det[:120], "tok": r["completion_tokens"], "wall_tps": r["wall_decode_tps"]})
        print(f"  Tier 1: {sum(x['passed'] for x in report['tier1'])}/{len(report['tier1'])}", flush=True)
        save(report)

        for item in audit131.TIER2_PROMPTS:
            r = cur_audit.chat_call([{"role": "user", "content": item["prompt"]}], max_tokens=2048, temperature=0.0, seed=1)
            ok, det = (False, f"err:{r['error']}") if r["error"] else audit131.run_tier2_test(item, r["content"])
            report["tier2"].append({"id": item["id"], "passed": ok, "detail": det[:120], "tok": r["completion_tokens"], "finish": r["finish_reason"], "wall_tps": r["wall_decode_tps"]})
        print(f"  Tier 2: {sum(x['passed'] for x in report['tier2'])}/{len(report['tier2'])}", flush=True)
        save(report)

        for item in audit131.TIER3_PROMPTS:
            r = cur_audit.chat_call([{"role": "user", "content": item["prompt"]}], max_tokens=2048, temperature=0.0, seed=1)
            ok, det = (False, f"err:{r['error']}") if r["error"] else audit131.grade_tier3(item, r["content"])
            report["tier3"].append({"id": item["id"], "passed": ok, "detail": det[:120], "tok": r["completion_tokens"], "finish": r["finish_reason"], "wall_tps": r["wall_decode_tps"]})
        print(f"  Tier 3: {sum(x['passed'] for x in report['tier3'])}/{len(report['tier3'])}", flush=True)
        save(report)

    except Exception as e:
        report["error"] = str(e)
        print(f"[ud-iq2xs] ERROR: {e}", flush=True)
    finally:
        srv.stop()
        report["hw"] = mon.stop()
        report["log_stats"] = parse_strata_log(srv.engine_log_path if srv.engine_log_path.exists() else srv.log_path)
        save(report)
        print(f"\n[ud-iq2xs] Saved {OUT_JSON}", flush=True)
        print(f"[ud-iq2xs] HW: {report['hw']}", flush=True)


if __name__ == "__main__":
    main()
