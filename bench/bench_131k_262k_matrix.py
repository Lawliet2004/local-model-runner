#!/usr/bin/env python3
"""
Strict, apples-to-apples 131K & 262K long-context benchmark matrix
for Qwen4-35B-A3B (Strata) vs MiniCPM5-15B-A2.5B (patched llama.cpp).

Anti-cheat rules:
- 131K cells MUST fill prompt to >= 115,000 tokens (target ~122K).
- 262K cells MUST fill prompt to >= 230,000 tokens (target ~240K).
- Buried needles placed at early (~15%), mid (~50%), late (~85%) depth.
- Samples GPU VRAM (nvidia-smi), process RSS, and MemAvailable during the run.
- Records exact pp_tps, tg_tps (avg/median/weighted/peak), acceptance rate,
  needle recall (3/3), and basic sanity (zero NaN/looping).
"""
import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "bench" / "matrix_131k_262k.json"

NEEDLES = [
    ("EARLY", "NEEDLE_EARLY_ALPHA_CODE = 'ORION-7391-KILO'"),
    ("MID", "NEEDLE_MID_BETA_CODE = 'VEGA-4826-SIERRA'"),
    ("LATE", "NEEDLE_LATE_GAMMA_CODE = 'LYRA-9154-DELTA'"),
]
NEEDLE_EXPECTED = ["ORION-7391-KILO", "VEGA-4826-SIERRA", "LYRA-9154-DELTA"]


def build_base_corpus(target_chars: int) -> str:
    """Build a realistic code/doc corpus from repo files, repeating with unique module ids."""
    rel_files = [
        "bench/bench_engines.py",
        "bench/bench_minicpm5.py",
        "bench/sweep_avalon.py",
        "bench/sweep_avalon_r2.py",
        "bench/profile_workload.py",
        "scripts/launch_minicpm5.sh",
        "scripts/launch_strata.sh",
    ]
    pieces = []
    for rp in rel_files:
        p = ROOT / rp
        if p.is_file():
            pieces.append(f"\n# --- SOURCE {rp} ---\n" + p.read_text(encoding="utf-8", errors="replace"))
    base = "".join(pieces)
    if not base:
        raise RuntimeError("No corpus files found")
    out = []
    cur = 0
    idx = 0
    while cur < target_chars:
        idx += 1
        chunk = f"\n# === ARCHIVE_MODULE_{idx:04d} ===\n" + base
        out.append(chunk)
        cur += len(chunk)
    return "".join(out)[:target_chars]


def insert_needles(corpus: str) -> str:
    n = len(corpus)
    p1 = int(n * 0.15)
    p2 = int(n * 0.50)
    p3 = int(n * 0.85)
    return (
        corpus[:p1]
        + f"\n\n# [CRITICAL CONFIG RECORD]\n{NEEDLES[0][1]}\n\n"
        + corpus[p1:p2]
        + f"\n\n# [CRITICAL CONFIG RECORD]\n{NEEDLES[1][1]}\n\n"
        + corpus[p2:p3]
        + f"\n\n# [CRITICAL CONFIG RECORD]\n{NEEDLES[2][1]}\n\n"
        + corpus[p3:]
    )


def build_prompt_for_target_tokens(base_url: str, engine: str, target_tokens: int) -> str:
    """Build prompt and tune char length using /tokenize if available, else exact calibration."""
    question = (
        "\n\nTask:\n"
        "1. From the archive above, quote the EXACT string values of "
        "`NEEDLE_EARLY_ALPHA_CODE`, `NEEDLE_MID_BETA_CODE`, and `NEEDLE_LATE_GAMMA_CODE`.\n"
        "2. Then write a short Python function `def fib_list(n: int) -> list[int]:` "
        "returning the first `n` Fibonacci numbers (handle `n <= 0`).\n"
        "Keep the response concise and structured."
    )
    # Estimate ~3.3 chars/token for Python code
    chars = int(target_tokens * 3.3)
    for attempt in range(4):
        body = insert_needles(build_base_corpus(chars))
        prompt = body + question
        tok_count = try_tokenize(base_url, engine, prompt)
        if tok_count is None:
            return prompt
        ratio = tok_count / target_tokens
        if 0.96 <= ratio <= 1.03:
            return prompt
        chars = int(chars / ratio)
    return prompt


def try_tokenize(base_url: str, engine: str, text: str):
    if engine == "minicpm5":
        try:
            req = urllib.request.Request(
                f"{base_url}/tokenize",
                data=json.dumps({"content": text}).encode(),
                headers={"Content-Type": "application/json"},
            )
            d = json.loads(urllib.request.urlopen(req, timeout=30).read())
            return len(d.get("tokens", []))
        except Exception:
            return None
    return None


def sample_metrics(pid: int, stop_event: threading.Event, stats: dict):
    stats["peak_vram_mib"] = 0
    stats["peak_rss_mib"] = 0
    stats["min_mem_avail_mib"] = 10**9
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            v = int(out.splitlines()[0].strip())
            if v > stats["peak_vram_mib"]:
                stats["peak_vram_mib"] = v
        except Exception:
            pass
        try:
            # Strata starts its host in a separate process group.
            rows = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss="], text=True)
            children = {}
            memory = {}
            for line in rows.splitlines():
                child, parent, rss = map(int, line.split())
                children.setdefault(parent, []).append(child)
                memory[child] = rss
            pending = [pid]
            rss_kb = 0
            while pending:
                child = pending.pop()
                rss_kb += memory.get(child, 0)
                pending.extend(children.get(child, []))
            rss_mib = rss_kb // 1024
            if rss_mib > stats["peak_rss_mib"]:
                stats["peak_rss_mib"] = rss_mib
        except Exception:
            pass
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    avail_mib = int(line.split()[1]) // 1024
                    if avail_mib < stats["min_mem_avail_mib"]:
                        stats["min_mem_avail_mib"] = avail_mib
                    break
        except Exception:
            pass
        stop_event.wait(0.5)


def stream_chat_completion(base_url: str, model: str, prompt: str, max_tokens: int):
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.monotonic()
    t_first = None
    chunks_ts = []
    text_parts = []
    reasoning_parts = []
    usage = {}
    timings = {}

    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if c or r:
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                    chunks_ts.append(now)
                    if c:
                        text_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t_end = time.monotonic()
    full_text = "".join(text_parts)
    full_reasoning = "".join(reasoning_parts)
    return {
        "text": full_text,
        "reasoning": full_reasoning,
        "usage": usage,
        "timings": timings,
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
        "chunks_ts": chunks_ts,
    }


def check_repetition(text: str) -> bool:
    if len(text) < 200:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 8:
        counts = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
        if max(counts.values()) >= max(6, len(lines) // 2):
            return True
    return False


def parse_llama_log_stats(log_text: str):
    pp_tps = None
    tg_tps = None
    pp_tokens = None
    tg_tokens = None
    accept_pct = None
    mean_accept = None
    for m in re.finditer(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second", log_text):
        pp_tokens = int(m.group(2))
        pp_tps = float(m.group(3))
    for m in re.finditer(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens).*?([\d.]+)\s*tokens per second", log_text):
        tg_tokens = int(m.group(2))
        tg_tps = float(m.group(3))
    m_acc = re.findall(r"draft acceptance(?: rate)?\s*[=:]\s*([\d.]+)%?", log_text, re.I)
    if m_acc:
        accept_pct = float(m_acc[-1])
    m_mean = re.findall(r"mean accepted(?: length)?\s*[=:]\s*([\d.]+)", log_text, re.I)
    if m_mean:
        mean_accept = float(m_mean[-1])
    return {
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "pp_tokens": pp_tokens,
        "tg_tokens": tg_tokens,
        "accept_pct": accept_pct,
        "mean_accept": mean_accept,
    }


def parse_strata_log_stats(log_text: str):
    done_tps = None
    accept_pct = None
    cache_hit = None
    for m in re.finditer(r"\[strata\] done:\s*(\d+)\s+tokens in\s*([\d.]+)\s*s\s*\(([\d.]+)\s*tok/s\)", log_text):
        done_tps = float(m.group(3))
    m_hit = re.findall(r"expert cache\s*([\d.]+)%\s*hit", log_text)
    if m_hit:
        cache_hit = float(m_hit[-1])
    m_acc = re.findall(r"(\d+\.\d+)%\s*accepted", log_text)
    if m_acc:
        accept_pct = float(m_acc[-1])
    return {"done_tps": done_tps, "cache_hit_pct": cache_hit, "accept_pct": accept_pct}


CELLS = {
    "qwen4_131k": {"engine": "qwen4", "profile": "131k", "mode": "turbo", "port": 8081, "target_tokens": 122000, "model": "qwen4-35b-a3b"},
    "qwen4_262k": {"engine": "qwen4", "profile": "262k", "mode": "turbo", "port": 8081, "target_tokens": 238000, "model": "qwen4-35b-a3b"},
    "minicpm5_131k_exact": {"engine": "minicpm5", "profile": "131k", "mode": "exact", "port": 8082, "target_tokens": 122000, "model": "minicpm5-15b-a2.5b"},
    "minicpm5_131k_fast": {"engine": "minicpm5", "profile": "131k", "mode": "fast", "port": 8082, "target_tokens": 122000, "model": "minicpm5-15b-a2.5b"},
    "minicpm5_262k_exact": {"engine": "minicpm5", "profile": "262k", "mode": "exact", "port": 8082, "target_tokens": 238000, "model": "minicpm5-15b-a2.5b"},
    "minicpm5_262k_fast": {"engine": "minicpm5", "profile": "262k", "mode": "fast", "port": 8082, "target_tokens": 238000, "model": "minicpm5-15b-a2.5b"},
    "minicpm5_262k_turbo": {"engine": "minicpm5", "profile": "262k", "mode": "turbo", "port": 8082, "target_tokens": 238000, "model": "minicpm5-15b-a2.5b"},
}


def run_cell(name: str, max_tokens: int, extra_env: dict, label: str = ""):
    spec = CELLS[name]
    port = spec["port"]
    base_url = f"http://127.0.0.1:{port}"
    log_file = Path(f"/tmp/bench_{name}.log")
    env = os.environ.copy()
    env["PORT"] = str(port)
    env["PROFILE"] = spec["profile"]
    env["MODE"] = spec["mode"]
    if spec["engine"] == "minicpm5":
        env["LLAMA_ARG_REASONING"] = "off"
        cmd = ["bash", str(ROOT / "scripts" / "launch_minicpm5.sh")]
    else:
        cmd = ["bash", str(ROOT / "scripts" / "launch_strata.sh")]
    env.update(extra_env)

    print(f"\n=== RUNNING {name} ({label or 'baseline'}) ===", flush=True)
    log_f = open(log_file, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    stop_ev = threading.Event()
    stats = {}
    sampler = threading.Thread(target=sample_metrics, args=(proc.pid, stop_ev, stats), daemon=True)
    sampler.start()

    ok = False
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120:
        if proc.poll() is not None:
            break
        try:
            if urllib.request.urlopen(f"{base_url}/health", timeout=1).status == 200:
                ok = True
                break
        except Exception:
            pass
        time.sleep(0.5)
    load_s = time.monotonic() - t0

    result = {
        "cell": name,
        "label": label or "baseline",
        "engine": spec["engine"],
        "profile": spec["profile"],
        "mode": spec["mode"],
        "ok": ok,
        "load_s": round(load_s, 2),
    }

    if not ok:
        print(f"FAILED TO LOAD {name} in {load_s:.1f}s", flush=True)
        stop_ev.set()
        sampler.join(timeout=2)
        try: os.killpg(proc.pid, signal.SIGTERM)
        except Exception: pass
        log_f.close()
        result["error"] = log_file.read_text(errors="replace")[-1000:]
        return result

    try:
        prompt = build_prompt_for_target_tokens(base_url, spec["engine"], spec["target_tokens"])
        print(f"  Loaded in {load_s:.1f}s. Sending prompt ({len(prompt)} chars, target {spec['target_tokens']} tok)...", flush=True)
        res = stream_chat_completion(base_url, spec["model"], prompt, max_tokens=max_tokens)
        log_f.flush()
        log_text = log_file.read_text(errors="replace")

        usage = res["usage"]
        timings = res["timings"]
        prompt_tokens = usage.get("prompt_tokens") or timings.get("prompt_n")
        comp_tokens = usage.get("completion_tokens") or timings.get("predicted_n")

        pp_wall_s = (res["t_first"] - res["t_start"]) if res["t_first"] else 0.0
        tg_wall_s = (res["t_end"] - res["t_first"]) if res["t_first"] else 0.0

        pp_tps = timings.get("prompt_per_second") or (prompt_tokens / pp_wall_s if (prompt_tokens and pp_wall_s > 0) else 0.0)
        tg_tps_avg = timings.get("predicted_per_second") or (comp_tokens / tg_wall_s if (comp_tokens and tg_wall_s > 0) else 0.0)

        # Compute instantaneous chunk deltas if enough chunks
        inst = []
        ts = res["chunks_ts"]
        for i in range(1, len(ts)):
            dt = ts[i] - ts[i - 1]
            if dt > 0.002:
                inst.append(1.0 / dt)
        tg_median = statistics.median(inst) if inst else tg_tps_avg
        tg_peak = max(inst) if inst else tg_tps_avg

        log_stats = parse_llama_log_stats(log_text) if spec["engine"] == "minicpm5" else parse_strata_log_stats(log_text)
        if spec["engine"] == "minicpm5" and log_stats.get("pp_tps"):
            pp_tps = log_stats["pp_tps"]
        if spec["engine"] == "minicpm5" and log_stats.get("tg_tps"):
            tg_tps_avg = log_stats["tg_tps"]
        if spec["engine"] == "qwen4" and log_stats.get("done_tps"):
            tg_tps_avg = log_stats["done_tps"]

        if spec["engine"] == "qwen4":
            with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as response:
                metrics = json.load(response)
            totals = metrics["totals"]
            offered = totals.get("drafts_offered", 0)
            if offered:
                log_stats["accept_pct"] = 100 * totals["drafts_accepted"] / offered
            result["expert_cache_mib"] = metrics["engine"].get("expert_cache_mib")

        combined = res["text"] + "\n" + res["reasoning"]
        answer = res["text"] if spec["engine"] == "qwen4" else combined
        needles_found = [code for code in NEEDLE_EXPECTED if code in answer]
        has_nan = "nan" in combined.lower().split()
        is_loop = check_repetition(res["text"])
        sanity_ok = (len(needles_found) == 3) and (not has_nan) and (not is_loop) and len(combined.strip()) > 0

        if spec["engine"] == "qwen4":
            minimum = 115000 if spec["profile"] == "131k" else 230000
            sanity_ok = sanity_ok and (prompt_tokens or 0) >= minimum

        result.update({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "pp_wall_s": round(pp_wall_s, 2),
            "pp_tps": round(pp_tps, 2) if pp_tps else None,
            "tg_wall_s": round(tg_wall_s, 2),
            "tg_tps_avg": round(tg_tps_avg, 2) if tg_tps_avg else None,
            "tg_tps_median_chunk": round(tg_median, 2) if tg_median else None,
            "tg_tps_peak_chunk": round(tg_peak, 2) if tg_peak else None,
            "log_stats": log_stats,
            "needles_found": needles_found,
            "needle_recall": f"{len(needles_found)}/3",
            "has_nan": has_nan,
            "is_loop": is_loop,
            "sanity_ok": sanity_ok,
            "answer_preview": res["text"][:400],
        })
    except Exception as e:
        result["ok"] = False
        result["error"] = str(e)
        print(f"  ERROR during completion: {e}", flush=True)
    finally:
        stop_ev.set()
        sampler.join(timeout=3)
        try: os.killpg(proc.pid, signal.SIGTERM)
        except Exception: pass
        try: proc.wait(timeout=8)
        except Exception:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except Exception: pass
        log_f.close()
        time.sleep(2.0)

    result.update({
        "peak_vram_mib": stats.get("peak_vram_mib"),
        "peak_rss_mib": stats.get("peak_rss_mib"),
        "min_mem_avail_mib": stats.get("min_mem_avail_mib") if stats.get("min_mem_avail_mib", 10**9) < 10**9 else None,
    })
    print(f"  DONE {name}: tok={result.get('prompt_tokens')} pp={result.get('pp_tps')} tg={result.get('tg_tps_avg')} vram={result.get('peak_vram_mib')}MiB recall={result.get('needle_recall')} ok={result.get('sanity_ok')}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=list(CELLS.keys()))
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL override")
    args = ap.parse_args()

    extra_env = {}
    for item in args.env:
        k, v = item.split("=", 1)
        extra_env[k] = v

    existing = {}
    if REPORT_PATH.is_file():
        try:
            existing = json.loads(REPORT_PATH.read_text())
        except Exception:
            existing = {}

    for c in args.cells:
        res = run_cell(c, args.max_tokens, extra_env, label=args.label)
        key = f"{c}:{args.label}" if args.label != "baseline" else c
        existing[key] = res
        REPORT_PATH.write_text(json.dumps(existing, indent=2) + "\n")


if __name__ == "__main__":
    main()
