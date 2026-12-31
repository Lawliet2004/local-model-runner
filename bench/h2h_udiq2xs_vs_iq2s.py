#!/usr/bin/env python3
"""
Apples-to-apples head-to-head benchmark (same RAM state, same tasks, same hardware monitor):
  1. Strata 131K exact: GSQ-RCO-IQ2_S vs UD-IQ2_XS (Micro-Eval + 4K/12K prefill & decode)
  2. Strata 131K ssd-fast (TS=3, SSD=1, PR=0): GSQ-RCO-IQ2_S vs UD-IQ2_XS
  3. Patched Avalon 64K exact: GSQ-RCO-IQ2_S vs UD-IQ2_XS (Micro-Eval + 4K prefill & decode)
"""
import json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "strata_peak_campaign"))
sys.path.insert(0, str(ROOT / "bench"))
from campaign_lib import (
    BASE_URL, MICRO_EVAL_TASKS, HardwareMonitor, StrataServer, chat_completion, grade_micro_task, parse_strata_log,
)
import test_current_iq2s_consistency as cur_audit

OUT_DIR = ROOT / "bench" / "udiq2xs_audit"
LOG_DIR = OUT_DIR / "logs"
OUT_JSON = OUT_DIR / "head_to_head.json"

IQ2S_STRATA_CFG = ROOT / "configs" / "strata_iq2s_131k_peak.json"
UD_STRATA_CFG = ROOT / "configs" / "strata_udiq2xs_131k_peak.json"

IQ2S_GGUF = ROOT / "models" / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
IQ2S_MTP = ROOT / "models" / "qwen4-iq2s-mtp-blk40-shared.gguf"
UD_GGUF = ROOT / "models" / "ud-iq2xs" / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
UD_MTP = ROOT / "models" / "ud-iq2xs" / "ud-iq2xs-mtp-blk40-shared.gguf"

PROMPT_4K = cur_audit.make_filler_prompt(
    3000, "SIGMA-H2H-4K-9182",
    "First state the exact verification code found in the audit record above, then list 3 concise MoE caching bottlenecks."
)


def run_strata_arm(tag: str, cfg_path: Path, mode: str, extra_env=None):
    cfg = json.loads(cfg_path.read_text())
    cfg["reasoning_budget_tokens"] = 1536
    if extra_env:
        cfg["env"].update(extra_env)
    ts = 3 if mode == "ssd-fast" else 0
    mon = HardwareMonitor(interval=0.5)
    srv = StrataServer(tag, cfg, mode=mode, tail_skip=ts, prior=0.0, log_dir=LOG_DIR)
    res = {"tag": tag, "engine": "strata_131k", "mode": mode, "error": None}
    try:
        mon.start()
        res["startup_s"] = srv.start(timeout_s=120)
        mon.pgid = srv.pgid
        _ = chat_completion([{"role": "user", "content": "Say OK."}], max_tokens=16, temperature=0.0)
        tasks = []
        for t in MICRO_EVAL_TASKS:
            if mon.safety_tripped:
                res["error"] = f"SAFETY:{mon.trip_reason}"
                break
            r = chat_completion([{"role": "user", "content": t["prompt"]}], max_tokens=1536, temperature=0.0, timeout=180)
            ok, detail = (False, r["error"]) if r["error"] else grade_micro_task(t, r["content"])
            tasks.append({"id": t["id"], "passed": ok, "wall_tps": r["wall_decode_tps"], "eng_tps": r["engine_tps"], "tok": r["completion_tokens"]})
        res["micro_pass"] = sum(x["passed"] for x in tasks)
        res["micro_total"] = len(MICRO_EVAL_TASKS)
        tps = [x["wall_tps"] for x in tasks if x["wall_tps"] > 0]
        res["micro_mean_tps"] = round(sum(tps) / len(tps), 2) if tps else 0.0
        res["micro_peak_tps"] = round(max(tps), 2) if tps else 0.0
        res["tasks"] = tasks
        if not res["error"]:
            p4 = chat_completion([{"role": "user", "content": PROMPT_4K}], max_tokens=256, temperature=0.0, timeout=300)
            res["ctx_4k"] = {
                "p_tok": p4["prompt_tokens"], "prefill_tps": p4["prefill_tps"], "ttft_s": p4["ttft_s"],
                "wall_tps": p4["wall_decode_tps"], "eng_tps": p4["engine_tps"],
                "recall": "SIGMA-H2H-4K-9182" in (p4["content"] + p4["reasoning"]),
            }
    except Exception as e:
        res["error"] = str(e)[:200]
    finally:
        srv.stop()
        res["hw"] = mon.stop()
        logp = srv.engine_log_path if srv.engine_log_path.exists() else srv.log_path
        txt = logp.read_text(errors="replace") if logp.exists() else ""
        m = re.search(r"expert cache (\d+) slots", txt)
        m_ram = re.search(r"resident RAM mode: ([\d.]+ GiB)", txt)
        ls = parse_strata_log(logp)
        res["slots"] = int(m.group(1)) if m else None
        res["ram_tier"] = m_ram.group(1) if m_ram else None
        res["hit_pct"] = ls.get("expert_hit_pct_mean")
        res["mtp_pct"] = ls.get("mtp_accept_pct")
    print(
        f"[{tag:22s}] pass={res.get('micro_pass')}/{res.get('micro_total')} | mean={res.get('micro_mean_tps'):5.2f} (pk {res.get('micro_peak_tps'):5.2f}) t/s "
        f"| 4k_pf={res.get('ctx_4k',{}).get('prefill_tps')} 4k_dec={res.get('ctx_4k',{}).get('wall_tps')} rec={res.get('ctx_4k',{}).get('recall')} "
        f"| slots={res['slots']} ram={res['ram_tier']} hit={res['hit_pct']}% mtp={res['mtp_pct']}% | vram={res['hw']['peak_vram_mib']}M | err={res['error']}",
        flush=True,
    )
    return res


def run_avalon_arm(tag: str, model_gguf: Path, mtp_gguf: Path, profile: str = "exact"):
    env = os.environ.copy()
    env["PORT"] = "8081"
    env["HOST"] = "127.0.0.1"
    env["MTP_GGUF"] = str(mtp_gguf)
    env["REASONING_BUDGET"] = "1536"
    log_path = LOG_DIR / f"avalon_{tag}.log"
    mon = HardwareMonitor(interval=0.5)
    res = {"tag": tag, "engine": "avalon_64k", "mode": profile, "error": None}
    proc = None
    lf = open(log_path, "w")
    try:
        mon.start()
        # Pass MTP_GGUF by checking if launch_avalon.sh honors it; if not, patch env or check
        proc = subprocess.Popen(
            ["bash", str(ROOT / "scripts" / "launch_avalon.sh"), str(model_gguf), profile],
            cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
        )
        t0 = time.time()
        ready = False
        while time.time() - t0 < 180:
            if proc.poll() is not None:
                raise RuntimeError(f"Avalon exited code {proc.returncode}")
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise TimeoutError("Avalon start timeout")
        res["startup_s"] = round(time.time() - t0, 2)
        mon.pgid = os.getpgid(proc.pid)
        _ = chat_completion([{"role": "user", "content": "Say OK."}], max_tokens=16, temperature=0.0)
        tasks = []
        for t in MICRO_EVAL_TASKS:
            if mon.safety_tripped:
                res["error"] = f"SAFETY:{mon.trip_reason}"
                break
            r = chat_completion([{"role": "user", "content": t["prompt"]}], max_tokens=1536, temperature=0.0, timeout=180)
            ok, detail = (False, r["error"]) if r["error"] else grade_micro_task(t, r["content"])
            tasks.append({"id": t["id"], "passed": ok, "wall_tps": r["wall_decode_tps"], "eng_tps": r["engine_tps"], "tok": r["completion_tokens"]})
        res["micro_pass"] = sum(x["passed"] for x in tasks)
        res["micro_total"] = len(MICRO_EVAL_TASKS)
        tps = [x["wall_tps"] for x in tasks if x["wall_tps"] > 0]
        res["micro_mean_tps"] = round(sum(tps) / len(tps), 2) if tps else 0.0
        res["micro_peak_tps"] = round(max(tps), 2) if tps else 0.0
        res["tasks"] = tasks
        if not res["error"]:
            p4 = chat_completion([{"role": "user", "content": PROMPT_4K}], max_tokens=256, temperature=0.0, timeout=300)
            res["ctx_4k"] = {
                "p_tok": p4["prompt_tokens"], "prefill_tps": p4["prefill_tps"], "ttft_s": p4["ttft_s"],
                "wall_tps": p4["wall_decode_tps"], "eng_tps": p4["engine_tps"],
                "recall": "SIGMA-H2H-4K-9182" in (p4["content"] + p4["reasoning"]),
            }
    except Exception as e:
        res["error"] = str(e)[:200]
    finally:
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        lf.close()
        time.sleep(2.0)
        res["hw"] = mon.stop()
    print(
        f"[{tag:22s}] pass={res.get('micro_pass')}/{res.get('micro_total')} | mean={res.get('micro_mean_tps'):5.2f} (pk {res.get('micro_peak_tps'):5.2f}) t/s "
        f"| 4k_pf={res.get('ctx_4k',{}).get('prefill_tps')} 4k_dec={res.get('ctx_4k',{}).get('wall_tps')} rec={res.get('ctx_4k',{}).get('recall')} "
        f"| vram={res['hw']['peak_vram_mib']}M | err={res['error']}",
        flush=True,
    )
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    # Interleaved Strata exact & ssd-fast
    results.append(run_strata_arm("strata_iq2s_exact", IQ2S_STRATA_CFG, "exact"))
    OUT_JSON.write_text(json.dumps(results, indent=2))
    results.append(run_strata_arm("strata_udiq2xs_exact", UD_STRATA_CFG, "exact"))
    OUT_JSON.write_text(json.dumps(results, indent=2))
    results.append(run_strata_arm("strata_iq2s_ssdfast", IQ2S_STRATA_CFG, "ssd-fast", {"STRATA_ROUTE_TAIL_SKIP_SSD": "1"}))
    OUT_JSON.write_text(json.dumps(results, indent=2))
    results.append(run_strata_arm("strata_udiq2xs_ssdfast", UD_STRATA_CFG, "ssd-fast", {"STRATA_ROUTE_TAIL_SKIP_SSD": "1"}))
    OUT_JSON.write_text(json.dumps(results, indent=2))
    # Avalon 64K exact
    results.append(run_avalon_arm("avalon_iq2s_exact", IQ2S_GGUF, IQ2S_MTP, "exact"))
    OUT_JSON.write_text(json.dumps(results, indent=2))
    results.append(run_avalon_arm("avalon_udiq2xs_exact", UD_GGUF, UD_MTP, "exact"))
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
