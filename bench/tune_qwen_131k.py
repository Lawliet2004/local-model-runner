"""Compare Qwen4 Strata draft confidence at full context, leaving production untouched."""
import csv
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from bench_131k_262k_matrix import ROOT, CELLS, run_cell

PROFILE = ROOT / "configs/strata_iq2s_131k_pi.json"
BENCH = ROOT / "bench"


def eligible(row):
    return (row["ok"] and row.get("sanity_ok") and 115000 <= row["prompt_tokens"] <= 131072
            and (row.get("completion_tokens") or 0) >= 128
            and 0 < (row.get("peak_vram_mib") or 0) <= 3750
            and (row.get("tg_tps_avg") or 0) > 0)


def trial(threshold):
    config = json.loads(PROFILE.read_text())
    args = config["args"]
    assert args[args.index("--max-context") + 1] == "131072"
    assert int(args[args.index("--spec") + 1]) <= 4
    label = f"qwen4_131k_turbo_minp_{threshold}"
    if threshold:
        args.extend(["--spec-min-p", str(threshold)])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "config.json"
        path.write_text(json.dumps(config))
        row = run_cell("qwen4_131k", 256, {"CONFIG": str(path),
                       "STRATA_ROUTE_TAIL_SKIP": "5", "STRATA_ROUTE_PRIOR": "1.5"}, label)
    stamp = datetime.now(timezone.utc).isoformat()
    with (BENCH / "qwen_131k_trials.jsonl").open("a") as out:
        out.write(json.dumps(dict(row, timestamp=stamp)) + "\n")
    acceptance = row.get("log_stats", {}).get("accept_pct")
    with (BENCH / "results.csv").open("a") as out:
        csv.writer(out, lineterminator="\n").writerow([
            stamp, label, "131k", Path(args[args.index("--native") + 1]).name, 131072,
            row.get("expert_cache_mib"), args[args.index("--spec") + 1],
            len(args[args.index("--pool-cores") + 1].split(",")), 1,
            row.get("tg_tps_avg"), row.get("pp_tps"), acceptance / 100 if acceptance is not None else None,
            row.get("peak_vram_mib"), row.get("peak_rss_mib"), int(bool(row.get("sanity_ok")))])
    return row


if __name__ == "__main__":
    CELLS["qwen4_131k"]["port"] = 18091
    baseline = trial(0)
    if not eligible(baseline):
        raise SystemExit("Baseline failed checks")
    candidate = trial(0.2)
    if not eligible(candidate) or candidate["prompt_tokens"] != baseline["prompt_tokens"]:
        raise SystemExit("Candidate failed checks")
    delta = candidate["tg_tps_avg"] / baseline["tg_tps_avg"] - 1
    print(f"Decode change {delta:+.1%}")
    print("Needs calibration and repeat run" if delta >= .02 else "Keep baseline")
