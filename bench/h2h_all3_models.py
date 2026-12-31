#!/usr/bin/env python3
"""
Apples-to-apples 3-model head-to-head benchmark on Strata 131K (one model at a time):
  1. GSQ-RCO-IQ2_S      (exact + turbo PRIOR=1.0)
  2. Unsloth UD-IQ2_XS  (exact + turbo PRIOR=1.0)
  3. Strata Compact-slim (exact + turbo PRIOR=1.0)

Each arm runs the exact same 8 executable MICRO_EVAL_TASKS (deterministic grading,
temperature=0, thinking off) plus a 14.8K-token long prompt (cold prefill + needle
recall) and a warm follow-up turn (prompt-cache reuse).
"""
import json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "strata_peak_campaign"))
from campaign_lib import (
    MICRO_EVAL_TASKS, HardwareMonitor, StrataServer, chat_completion, grade_micro_task, parse_strata_log,
)

OUT_DIR = ROOT / "bench" / "h2h_all3"
LOG_DIR = OUT_DIR / "logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "results.json"

CFGS = {
    "gsq_iq2s": ROOT / "configs" / "strata_iq2s_131k_peak.json",
    "unsloth_udiq2xs": ROOT / "configs" / "strata_udiq2xs_131k_peak.json",
    "strata_compact_slim": ROOT / "bench" / "compact_audit" / "sweep_logs" / "cfg_ownmtp_exact_r240.json",
}

def make_long_prompt():
    chunks = [f"def module_helper_{i}(x, y):\n    return (x * 31 + y * 17) % 997\n\n" for i in range(450)]
    chunks.insert(225, "CONFIG_SECRET_TOKEN = 'ORBIT-7492-SIGMA'\n\n")
    return "".join(chunks) + "What is the exact value of CONFIG_SECRET_TOKEN in the code above, and write a 4-line Python validator for it?"

LONG_PROMPT = make_long_prompt()

NO_THINK = {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}

def set_arg(args, flag, val):
    if flag in args:
        idx = args.index(flag)
        args[idx + 1] = str(val)
    else:
        args.extend([flag, str(val)])

def run_arm(model_key: str, mode: str):
    tag = f"{model_key}_{mode}"
    cfg = json.loads(CFGS[model_key].read_text())
    cfg.pop("log", None)
    cfg["reasoning_budget_tokens"] = 1536
    # Uniform 320 MiB VRAM reserve across all 3 models to stay safely under 3750 MiB
    set_arg(cfg["args"], "--vram-reserve-mib", 320)
    if model_key == "strata_compact_slim":
        cfg["env"]["STRATA_Q4S_SWAP_FILE"] = "1"
    ts = 3 if mode == "ssd-fast" else 0
    ssd = 1 if mode == "ssd-fast" else 0
    pr = 0.0
    cfg["env"]["STRATA_ROUTE_TAIL_SKIP"] = str(ts)
    cfg["env"]["STRATA_ROUTE_TAIL_SKIP_SSD"] = str(ssd)
    cfg["env"]["STRATA_ROUTE_PRIOR"] = str(pr)

    mon = HardwareMonitor(interval=0.5)
    srv = StrataServer(tag, cfg, mode=mode, tail_skip=ts, prior=pr, log_dir=LOG_DIR)
    res = {"tag": tag, "model": model_key, "mode": mode, "error": None}
    t_arm = time.time()
    try:
        mon.start()
        res["startup_s"] = round(srv.start(timeout_s=150), 2)
        mon.pgid = srv.pgid
        # Warmup
        _ = chat_completion(
            [{"role": "user", "content": "Reply with only: OK"}],
            max_tokens=16, temperature=0.0, timeout=60, extra=NO_THINK,
        )
        # 8 executable coding + reasoning tasks
        tasks = []
        for t in MICRO_EVAL_TASKS:
            if mon.safety_tripped:
                res["error"] = f"SAFETY:{mon.trip_reason}"
                break
            r = chat_completion(
                [{"role": "user", "content": t["prompt"]}],
                max_tokens=1536, temperature=0.0, timeout=180,
            )
            ok, detail = (False, r["error"]) if r["error"] else grade_micro_task(t, r["content"])
            tasks.append({
                "id": t["id"], "passed": ok, "detail": str(detail)[:120],
                "wall_tps": r["wall_decode_tps"], "eng_tps": r["engine_tps"],
                "tok": r["completion_tokens"], "ttft_s": r["ttft_s"],
            })
        res["micro_pass"] = sum(x["passed"] for x in tasks)
        res["micro_total"] = len(MICRO_EVAL_TASKS)
        tps = [x["wall_tps"] for x in tasks if x["wall_tps"] > 0]
        res["micro_mean_tps"] = round(sum(tps) / len(tps), 2) if tps else 0.0
        res["micro_peak_tps"] = round(max(tps), 2) if tps else 0.0
        res["tasks"] = tasks

        # Long prompt (14.8K) cold + warm follow-up
        if not res["error"]:
            msgs = [{"role": "user", "content": LONG_PROMPT}]
            lc = chat_completion(msgs, max_tokens=160, temperature=0.0, timeout=240, extra=NO_THINK)
            has_needle = "ORBIT-7492-SIGMA" in (lc["content"] or "")
            res["long_cold"] = {
                "p_tok": lc["prompt_tokens"], "out_tok": lc["completion_tokens"],
                "ttft_s": lc["ttft_s"], "prefill_tps": lc["prefill_tps"],
                "wall_tps": lc["wall_decode_tps"], "recall": has_needle, "err": lc["error"],
            }
            if not lc["error"]:
                msgs.append({"role": "assistant", "content": lc["content"]})
                msgs.append({"role": "user", "content": "Write a 5-line pytest test for that validator."})
                lw = chat_completion(msgs, max_tokens=140, temperature=0.0, timeout=180, extra=NO_THINK)
                res["long_warm"] = {
                    "p_tok": lw["prompt_tokens"], "out_tok": lw["completion_tokens"],
                    "ttft_s": lw["ttft_s"], "wall_tps": lw["wall_decode_tps"], "err": lw["error"],
                }
    except Exception as e:
        res["error"] = str(e)[:200]
    finally:
        srv.stop()
        res["hw"] = mon.stop()
        res["elapsed_s"] = round(time.time() - t_arm, 1)
        logp = srv.engine_log_path if srv.engine_log_path.exists() else srv.log_path
        txt = logp.read_text(errors="replace") if logp.exists() else ""
        m = re.search(r"expert cache (\d+) slots", txt)
        m_ram = re.search(r"resident RAM mode: ([\d.]+ GiB)", txt)
        ls = parse_strata_log(logp)
        res["slots"] = int(m.group(1)) if m else None
        res["ram_tier"] = m_ram.group(1) if m_ram else None
        res["hit_pct"] = ls.get("expert_hit_pct_mean")
        res["mtp_pct"] = ls.get("mtp_accept_pct")
    lc = res.get("long_cold", {})
    lw = res.get("long_warm", {})
    print(
        f"[{tag:26s}] pass={res.get('micro_pass')}/{res.get('micro_total')} | "
        f"mean={res.get('micro_mean_tps',0):5.2f} pk={res.get('micro_peak_tps',0):5.2f} t/s | "
        f"15k_pf={lc.get('prefill_tps')} 15k_dec={lc.get('wall_tps')} rec={lc.get('recall')} warm_ttft={lw.get('ttft_s')}s warm_dec={lw.get('wall_tps')} | "
        f"slots={res['slots']} ram={res['ram_tier']} vram={res['hw']['peak_vram_mib']}M | {res['elapsed_s']}s err={res['error']}",
        flush=True,
    )
    return res

def main():
    t0 = time.time()
    all_res = []
    for model_key in ["gsq_iq2s", "unsloth_udiq2xs", "strata_compact_slim"]:
        for mode in ["exact", "ssd-fast"]:
            r = run_arm(model_key, mode)
            all_res.append(r)
            OUT_JSON.write_text(json.dumps({"results": all_res, "total_s": round(time.time() - t0, 1)}, indent=2))
            time.sleep(2)
    print(f"DONE total={round((time.time()-t0)/60, 1)} min -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
