#!/usr/bin/env python3
"""Controlled speed+quality sweep on Compact-slim (Q4_K/Q5_K dense + Q5_K head + Q4S experts)."""
import copy, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "strata_peak_campaign"))
from campaign_lib import (
    MICRO_EVAL_TASKS, HardwareMonitor, StrataServer, chat_completion, grade_micro_task, parse_strata_log, set_cli_arg,
)

BASE_CFG = json.loads((ROOT / "configs" / "strata_compact_slim_131k.json").read_text())
LOG_DIR = ROOT / "bench" / "compact_audit" / "sweep_logs"
OUT_JSON = ROOT / "bench" / "compact_audit" / "slim_sweep.json"

TASKS = [t for t in MICRO_EVAL_TASKS if t["id"] in ("code_lru", "code_trie", "code_expr_eval", "reason_mod_math")]
SPEED_PROMPT = "Write a concise, practical engineering guide to lock-free SPSC ring buffers in C++20 with acquire/release atomics and false-sharing padding."

COMPACT_MTP = str(ROOT / "models/strata-compact/mtp-rt")
COMPACT_MTP_VOCAB = str(ROOT / "models/strata-compact/mtp-rt/draft_vocab_en.bin")

TRIALS = [
    ("ownmtp_exact_r240", {"--mtp": COMPACT_MTP, "--mtp-draft-vocab": COMPACT_MTP_VOCAB, "--vram-reserve-mib": "240"}, {}, 0, 0.0),
    ("ownmtp_exact_pcie", {"--mtp": COMPACT_MTP, "--mtp-draft-vocab": COMPACT_MTP_VOCAB, "--vram-reserve-mib": "240"}, {"STRATA_Q4S_PCIE_TIER_KEEP_MIB": "1200", "STRATA_Q4S_TIER_PCIE": "1", "STRATA_Q4S_SWAP_FILE": "1"}, 0, 0.0),
    ("ownmtp_ts3_pr25",   {"--mtp": COMPACT_MTP, "--mtp-draft-vocab": COMPACT_MTP_VOCAB, "--vram-reserve-mib": "240"}, {"STRATA_Q4S_PCIE_TIER_KEEP_MIB": "1200", "STRATA_Q4S_TIER_PCIE": "1", "STRATA_Q4S_SWAP_FILE": "1"}, 3, 2.5),
    ("ownmtp_ts3_nopcie", {"--mtp": COMPACT_MTP, "--mtp-draft-vocab": COMPACT_MTP_VOCAB, "--vram-reserve-mib": "240"}, {}, 3, 2.5),
    ("ownmtp_ts2_pr30",   {"--mtp": COMPACT_MTP, "--mtp-draft-vocab": COMPACT_MTP_VOCAB, "--vram-reserve-mib": "240"}, {}, 2, 3.0),
    ("ownmtp_ts1_pr30",   {"--mtp": COMPACT_MTP, "--mtp-draft-vocab": COMPACT_MTP_VOCAB, "--vram-reserve-mib": "240"}, {}, 1, 3.0),
]

# Also test IQ2_S's own 0.1.78? No, user asked specifically for Compact.strata!
def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for tag, a_ovr, e_ovr, ts, pr in TRIALS:
        cfg = copy.deepcopy(BASE_CFG)
        args = list(cfg["args"])
        for k, v in a_ovr.items():
            args = set_cli_arg(args, k, v)
        cfg["args"] = args
        cfg["env"].update(e_ovr)
        cfg["env"]["STRATA_DECODE_TIMING"] = "1"
        mon = HardwareMonitor(interval=0.5)
        srv = StrataServer(tag, cfg, mode="turbo" if ts > 0 else "exact", tail_skip=ts, prior=pr, log_dir=LOG_DIR)
        row = {"tag": tag, "ts": ts, "pr": pr, "error": None, "passed": 0, "total": len(TASKS), "tasks": []}
        try:
            mon.start()
            srv.start(timeout_s=120)
            mon.pgid = srv.pgid
            _ = chat_completion([{"role": "user", "content": "Say OK."}], max_tokens=16, temperature=0.0, timeout=90)
            for t in TASKS:
                if mon.safety_tripped:
                    row["error"] = f"SAFETY:{mon.trip_reason}"
                    break
                r = chat_completion([{"role": "user", "content": t["prompt"]}], max_tokens=1280, temperature=0.0, timeout=180)
                ok, detail = (False, f"err:{r['error']}") if r["error"] else grade_micro_task(t, r["content"])
                row["passed"] += int(ok)
                row["tasks"].append({"id": t["id"], "passed": ok, "wall_tps": r["wall_decode_tps"], "eng_tps": r["engine_tps"], "tok": r["completion_tokens"]})
            if not row["error"] and not mon.safety_tripped:
                sr = chat_completion([{"role": "user", "content": SPEED_PROMPT}], max_tokens=768, temperature=0.0, timeout=180)
                row["speed_prompt"] = {"wall_tps": sr["wall_decode_tps"], "eng_tps": sr["engine_tps"], "tok": sr["completion_tokens"], "ttft_s": sr["ttft_s"], "prefill_tps": sr["prefill_tps"]}
        except Exception as e:
            row["error"] = str(e)[:200]
        finally:
            srv.stop()
            row["hw"] = mon.stop()
            ls = parse_strata_log(srv.engine_log_path if srv.engine_log_path.exists() else srv.log_path)
            row["log"] = {k: ls.get(k) for k in ("expert_hit_pct_mean", "pcie_pct_mean", "mtp_accept_pct")}
            # extract exact slots count from log
            txt = (srv.engine_log_path if srv.engine_log_path.exists() else srv.log_path).read_text(errors="replace")
            import re
            m = re.search(r"expert cache (\d+) slots", txt)
            row["slots"] = int(m.group(1)) if m else None
        tps_list = [x["wall_tps"] for x in row["tasks"] if x["wall_tps"] > 0]
        if row.get("speed_prompt", {}).get("wall_tps", 0) > 0:
            tps_list.append(row["speed_prompt"]["wall_tps"])
        row["mean_wall_tps"] = round(sum(tps_list) / len(tps_list), 2) if tps_list else 0.0
        row["peak_wall_tps"] = round(max(tps_list), 2) if tps_list else 0.0
        results.append(row)
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(
            f"[{tag:18s}] slots={str(row['slots']):>4s} | pass={row['passed']}/{row['total']} "
            f"| mean={row['mean_wall_tps']:5.2f} (pk {row['peak_wall_tps']:5.2f}) t/s "
            f"| long={row.get('speed_prompt',{}).get('wall_tps',0):5.2f} "
            f"| hit={row['log']['expert_hit_pct_mean']}% pcie={row['log']['pcie_pct_mean']}% mtp={row['log']['mtp_accept_pct']}% "
            f"| vram={row['hw']['peak_vram_mib']}M | err={row['error']}",
            flush=True,
        )

if __name__ == "__main__":
    main()
