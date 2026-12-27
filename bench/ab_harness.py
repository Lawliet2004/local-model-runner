#!/usr/bin/env python3
"""
Controlled, interleaved A/B benchmark harness for Qwen4-35B-A3B (Strata & Avalon).
Eliminates host-RAM drift confounds by:
  - Pinning --resident-budget-gib on Strata and logging actual resident GiB every run
  - Interleaving fresh A/B server starts (A0, B0, A1, B1, A2, B2)
  - Enforcing hard VRAM <= 3750 MiB safety watchdog
  - Logging prefill tok/s, TTFT, wall & engine decode tok/s, expert hit %, MTP accept %,
    VRAM slots, RAM adapts, layer-major activation, and output sanity.
"""

import argparse
import copy
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "bench" / "qwen4_opt_campaign"
STRATA_PEAK_CFG = ROOT / "configs" / "strata_iq2s_131k_peak.json"
AVALON_LAUNCH = ROOT / "scripts" / "launch_avalon.sh"
STRATA_PY = ROOT / ".venv-strata" / "bin" / "python"
PORT = int(os.environ.get("AB_BENCH_PORT", "8081"))
BASE_URL = f"http://127.0.0.1:{PORT}"
VRAM_LIMIT_MIB = 3750


def query_gpu() -> Dict[str, int]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,temperature.gpu,clocks.gr",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        p = [int(x.strip()) for x in out.split(",")]
        return {"vram_used_mib": p[0], "vram_free_mib": p[1], "temp_c": p[2], "clock_mhz": p[3]}
    except Exception:
        return {"vram_used_mib": -1, "vram_free_mib": -1, "temp_c": -1, "clock_mhz": -1}


def query_mem() -> Dict[str, int]:
    info: Dict[str, int] = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    info[k.strip()] = int(v.strip().split()[0]) // 1024
    except Exception:
        pass
    return {
        "ram_avail_mib": info.get("MemAvailable", 0),
        "swap_used_mib": info.get("SwapTotal", 0) - info.get("SwapFree", 0),
    }


def kill_servers():
    for pat in ["llama-server", "serve.server --engine strata", "engine/build-q4lite/strata"]:
        subprocess.run(["pkill", "-TERM", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    for pat in ["llama-server", "serve.server --engine strata", "engine/build-q4lite/strata"]:
        subprocess.run(["pkill", "-KILL", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        if query_gpu()["vram_used_mib"] < 200:
            break
        time.sleep(0.25)


class VramWatchdog:
    def __init__(self, limit_mib: int = VRAM_LIMIT_MIB):
        self.limit_mib = limit_mib
        self.stop_ev = threading.Event()
        self.peak_vram = 0
        self.peak_swap = 0
        self.min_ram_avail = 10**9
        self.max_temp = 0
        self.tripped = False
        self.trip_reason = ""
        self._th: Optional[threading.Thread] = None

    def start(self):
        self.stop_ev.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self) -> Dict[str, Any]:
        self.stop_ev.set()
        if self._th:
            self._th.join(timeout=3)
        return {
            "peak_vram_mib": self.peak_vram,
            "peak_swap_mib": self.peak_swap,
            "min_ram_avail_mib": self.min_ram_avail if self.min_ram_avail < 10**9 else -1,
            "max_temp_c": self.max_temp,
            "safety_tripped": self.tripped,
            "trip_reason": self.trip_reason,
        }

    def _loop(self):
        while not self.stop_ev.is_set():
            g = query_gpu()
            m = query_mem()
            if g["vram_used_mib"] > self.peak_vram:
                self.peak_vram = g["vram_used_mib"]
            if m["swap_used_mib"] > self.peak_swap:
                self.peak_swap = m["swap_used_mib"]
            if m["ram_avail_mib"] < self.min_ram_avail:
                self.min_ram_avail = m["ram_avail_mib"]
            if g["temp_c"] > self.max_temp:
                self.max_temp = g["temp_c"]
            if g["vram_used_mib"] > self.limit_mib:
                self.tripped = True
                self.trip_reason = f"VRAM {g['vram_used_mib']} > {self.limit_mib}"
            self.stop_ev.wait(0.4)


def wait_health(timeout_s: float = 120.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def stream_chat(
    messages: List[Dict[str, str]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    extra_body: Optional[Dict[str, Any]] = None,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    n_chunks = 0
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                txt = delta.get("content") or ""
                rtxt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (txt or rtxt) and t_first is None:
                    t_first = time.perf_counter()
                if txt:
                    content_parts.append(txt)
                    n_chunks += 1
                if rtxt:
                    reasoning_parts.append(rtxt)
                    n_chunks += 1

    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(1e-6, (t_end - t_first)) if t_first is not None else 0.0
    prompt_toks = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    comp_toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or n_chunks)
    wall_decode_tps = (comp_toks / decode_s) if (comp_toks > 0 and decode_s > 0.05) else 0.0
    wall_prefill_tps = (prompt_toks / ttft_s) if (prompt_toks > 0 and ttft_s > 0.05) else 0.0
    full_text = "".join(content_parts)
    full_reason = "".join(reasoning_parts)
    sanity_ok = bool((full_text.strip() or full_reason.strip()) and "NaN" not in full_text)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 3),
        "decode_s": round(decode_s, 3),
        "wall_prefill_tps": round(wall_prefill_tps, 2),
        "wall_decode_tps": round(wall_decode_tps, 2),
        "finish_reason": finish_reason,
        "sanity_ok": sanity_ok,
        "content": full_text,
        "reasoning": full_reason,
        "timings": timings,
    }


def patch_strata_args(base_args: List[str], overrides: Dict[str, Optional[str]]) -> List[str]:
    args = list(base_args)
    for flag, val in overrides.items():
        if flag in args:
            idx = args.index(flag)
            has_val = (idx + 1 < len(args)) and not args[idx + 1].startswith("--")
            if val is None:
                del args[idx : idx + (2 if has_val else 1)]
            elif val == "":
                if has_val:
                    del args[idx + 1]
            else:
                if has_val:
                    args[idx + 1] = str(val)
                else:
                    args.insert(idx + 1, str(val))
        else:
            if val is None:
                continue
            elif val == "":
                args.append(flag)
            else:
                args.extend([flag, str(val)])
    return args


def parse_strata_log(log_text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "resident_gib": None,
        "resident_experts": None,
        "vram_slots": None,
        "mtp_dropped": "runs without the draft layer" in log_text,
        "layer_major_refused": "layer-major" in log_text and "refus" in log_text.lower(),
        "layer_major_ran": bool(re.search(r"layer-major|lm_walk|super-chunk", log_text, re.I)),
        "expert_hit_pct": None,
        "mtp_accept_pct": None,
        "ram_adapts": None,
        "engine_done_tps": [],
        "prefill_lines": [],
    }
    m = re.search(r"RAM budget\s+([\d.]+)\s+GiB:\s+(\d+)\s+of", log_text)
    if m:
        out["resident_gib"] = float(m.group(1))
        out["resident_experts"] = int(m.group(2))
    # What the engine really holds, which can be less than the budget it was given.
    m = re.search(r"resident RAM(?: mode)?:\s+([\d.]+)\s+GiB of experts in RAM", log_text)
    if m:
        out["resident_gib"] = float(m.group(1))
    m = re.search(r"expert cache\s+(\d+)\s+slots,", log_text)
    if m:
        out["vram_slots"] = int(m.group(1))
    hits = [float(x) for x in re.findall(r"hit(?:s)?[=:\s]+([\d.]+)%", log_text)]
    if hits:
        out["expert_hit_pct"] = round(sum(hits) / len(hits), 2)
    accs = [float(x) for x in re.findall(r"accept(?:ed)?[=:\s]+([\d.]+)%", log_text)]
    if accs:
        out["mtp_accept_pct"] = round(sum(accs) / len(accs), 2)
    m = re.search(r"STRATA_RAM_ADAPT\):\s*(\d+)\s+promotions", log_text)
    if m:
        out["ram_adapts"] = int(m.group(1))
    for m in re.finditer(r"\[strata\] done:.*?\(([\d.]+)\s+tok/s\)", log_text):
        out["engine_done_tps"].append(float(m.group(1)))
    for m in re.finditer(r"prefill.*?\b([\d.]+)\s+tok/s", log_text, re.I):
        out["prefill_lines"].append(float(m.group(1)))
    return out


def parse_avalon_log(log_text: str) -> Dict[str, Any]:
    pp = [float(x) for x in re.findall(r"prompt eval time\s*=.*?([\d.]+)\s+tokens per second", log_text)]
    tg = [float(x) for x in re.findall(r"(?<!prompt )eval time\s*=.*?([\d.]+)\s+tokens per second", log_text)]
    preloaded = re.findall(r"preloaded\s+(\d+)", log_text)
    return {
        "prompt_tps": pp,
        "eval_tps": tg,
        "preloaded": int(preloaded[-1]) if preloaded else None,
        "oom": "out of memory" in log_text.lower() or "failed to allocate" in log_text.lower(),
    }


def read_strata_logs(log_path: Path) -> str:
    """Server log plus the engine's own log, which is where the RAM tier is reported."""
    paths = [log_path, log_path.with_suffix(".engine.log")]
    return "\n".join(p.read_text(errors="replace") for p in paths if p.exists())


def start_strata(
    cfg_dict: Dict[str, Any],
    extra_env: Dict[str, str],
    log_path: Path,
) -> Tuple[subprocess.Popen, Path]:
    kill_servers()
    tmp_cfg = log_path.with_suffix(".cfg.json")
    engine_log = log_path.with_suffix(".engine.log")
    engine_log.unlink(missing_ok=True)
    tmp_cfg.write_text(json.dumps({**cfg_dict, "log": str(engine_log)}, indent=2))
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONPATH"] = str(ROOT / "engine" / "strata" / "terminal")
    cuda_lib = ROOT / ".cuda-toolkit" / "cuda_root" / "lib64"
    gcc_lib = ROOT / ".cuda-toolkit" / "gcc14" / "usr" / "lib" / "x86_64-linux-gnu"
    env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{gcc_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    env.update(extra_env)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [
            str(STRATA_PY),
            "-m",
            "serve.server",
            "--engine",
            "strata",
            "--config",
            str(tmp_cfg),
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--no-api-key",
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    proc._log_f = log_f  # type: ignore[attr-defined]
    if not wait_health(120.0):
        stop_proc(proc)
        raise RuntimeError(f"Strata failed to start; see {log_path}")
    return proc, tmp_cfg


def start_avalon(
    profile: str,
    mode: str,
    extra_env: Dict[str, str],
    log_path: Path,
) -> subprocess.Popen:
    kill_servers()
    env = os.environ.copy()
    env["PROFILE"] = profile
    env["MODE"] = mode
    env["PORT"] = str(PORT)
    env.update(extra_env)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        ["bash", str(AVALON_LAUNCH)],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    proc._log_f = log_f  # type: ignore[attr-defined]
    if not wait_health(120.0):
        stop_proc(proc)
        raise RuntimeError(f"Avalon failed to start; see {log_path}")
    return proc


def stop_proc(proc: subprocess.Popen):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        proc._log_f.close()  # type: ignore[attr-defined]
    except Exception:
        pass
    kill_servers()


def make_synthetic_code_context(target_tokens: int, needle: str = "NEEDLE_ALPHA_7391") -> str:
    """Deterministic realistic code filler sized to ~target_tokens (~3.7 chars/tok)."""
    target_chars = int(target_tokens * 3.65)
    blocks: List[str] = []
    idx = 0
    total = 0
    needle_inserted = False
    while total < target_chars:
        idx += 1
        if not needle_inserted and total >= target_chars // 2:
            blk = (
                f"# module_{idx:04d}.py\n"
                f"DEPLOYMENT_VERIFICATION_TOKEN = '{needle}'\n"
                f"def verify_token_{idx}(val: str) -> bool:\n"
                f"    return val == DEPLOYMENT_VERIFICATION_TOKEN\n\n"
            )
            needle_inserted = True
        else:
            blk = (
                f"# module_{idx:04d}.py\n"
                f"class CacheBucket_{idx}:\n"
                f"    def __init__(self, cap: int = {64 + (idx % 128)}):\n"
                f"        self.cap = cap\n"
                f"        self.items = {{}}\n"
                f"    def put(self, k: str, v: int) -> int:\n"
                f"        if len(self.items) >= self.cap:\n"
                f"            self.items.pop(next(iter(self.items)))\n"
                f"        self.items[k] = v + {idx % 17}\n"
                f"        return len(self.items)\n\n"
            )
        blocks.append(blk)
        total += len(blk)
    return "".join(blocks)


def build_strata_cfg(
    resident_gib: float,
    arg_overrides: Optional[Dict[str, Optional[str]]] = None,
    env_overrides: Optional[Dict[str, str]] = None,
    reasoning_budget: int = 512,
) -> Dict[str, Any]:
    cfg = json.loads(STRATA_PEAK_CFG.read_text())
    cfg["reasoning_budget_tokens"] = reasoning_budget
    merged_args = {"--resident-budget-gib": f"{resident_gib:.2f}"}
    if arg_overrides:
        merged_args.update(arg_overrides)
    cfg["args"] = patch_strata_args(cfg["args"], merged_args)
    if env_overrides:
        cfg.setdefault("env", {}).update(env_overrides)
    return cfg


def summarize_pairs(name: str, a_vals: List[float], b_vals: List[float]) -> Dict[str, Any]:
    ratios = [b / a for a, b in zip(a_vals, b_vals) if a > 0]
    return {
        "metric": name,
        "a": [round(x, 2) for x in a_vals],
        "b": [round(x, 2) for x in b_vals],
        "a_median": round(statistics.median(a_vals), 2) if a_vals else 0.0,
        "b_median": round(statistics.median(b_vals), 2) if b_vals else 0.0,
        "paired_ratios": [round(r, 4) for r in ratios],
        "median_ratio": round(statistics.median(ratios), 4) if ratios else 0.0,
        "mean_ratio": round(statistics.mean(ratios), 4) if ratios else 0.0,
    }


def cmd_strata_prefill(args):
    """M2: Interleaved A/B test of STRATA_PREFILL_LAYER_MAJOR=1 + STRATA_PREFILL_LM_MARGIN_MIB=32."""
    exp_dir = OUT_DIR / "m2_layer_major"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ctx_11k = make_synthetic_code_context(10500, "ALPHA-LM-9042")
    ctx_500 = make_synthetic_code_context(480, "BETA-LM-3118")
    p_11k = f"Here is a codebase snapshot:\n\n{ctx_11k}\n\nWhat is the exact value of DEPLOYMENT_VERIFICATION_TOKEN? Reply with the token and a 3-line Python LRU cache."
    p_500 = f"Here is a small snippet:\n\n{ctx_500}\n\nWhat is DEPLOYMENT_VERIFICATION_TOKEN? Reply briefly."
    p_50 = "Write a 5-line Python function `is_prime(n)` and nothing else."

    results: List[Dict[str, Any]] = []
    for pair_idx in range(args.pairs):
        for arm in ["control", "layer_major"]:
            tag = f"{arm}_p{pair_idx}"
            env_ov = {}
            if arm == "layer_major":
                env_ov = {
                    "STRATA_PREFILL_LAYER_MAJOR": "1",
                    "STRATA_PREFILL_LM_MARGIN_MIB": str(args.margin_mib),
                }
            cfg = build_strata_cfg(
                resident_gib=args.resident_gib,
                env_overrides=env_ov,
                reasoning_budget=256,
            )
            log_path = exp_dir / f"{tag}.log"
            wd = VramWatchdog()
            rec: Dict[str, Any] = {"tag": tag, "arm": arm, "pair": pair_idx, "ok": False}
            try:
                wd.start()
                proc, _ = start_strata(
                    cfg,
                    {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_ROUTE_PRIOR": "0"},
                    log_path,
                )
                try:
                    t11k = stream_chat([{"role": "user", "content": p_11k}], max_tokens=160, extra_body={"reasoning_budget_tokens": 128})
                    t500 = stream_chat([{"role": "user", "content": p_500}], max_tokens=96, extra_body={"reasoning_budget_tokens": 64})
                    t50 = stream_chat([{"role": "user", "content": p_50}], max_tokens=96, extra_body={"reasoning_budget_tokens": 64})
                finally:
                    stop_proc(proc)
                hw = wd.stop()
                slog = parse_strata_log(read_strata_logs(log_path))
                rec.update({
                    "ok": (not hw["safety_tripped"]) and t11k["sanity_ok"] and ("ALPHA-LM-9042" in t11k["content"] or "ALPHA-LM-9042" in t11k["reasoning"]),
                    "hw": hw,
                    "log": slog,
                    "turn_11k": {k: t11k[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "wall_prefill_tps", "wall_decode_tps", "sanity_ok"]},
                    "turn_500": {k: t500[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "wall_prefill_tps", "wall_decode_tps", "sanity_ok"]},
                    "turn_50": {k: t50[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "wall_prefill_tps", "wall_decode_tps", "sanity_ok"]},
                    "needle_11k": "ALPHA-LM-9042" in (t11k["content"] + t11k["reasoning"]),
                })
            except Exception as e:
                rec["hw"] = wd.stop()
                rec["error"] = str(e)
            results.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != "log"} | {"resident_gib": rec.get("log", {}).get("resident_gib"), "vram_slots": rec.get("log", {}).get("vram_slots"), "mtp_dropped": rec.get("log", {}).get("mtp_dropped"), "lm_ran": rec.get("log", {}).get("layer_major_ran")}), flush=True)

    ctrl = [r for r in results if r["arm"] == "control" and r.get("turn_11k")]
    lm = [r for r in results if r["arm"] == "layer_major" and r.get("turn_11k")]
    summary = {
        "experiment": "m2_strata_layer_major",
        "resident_gib_pinned": args.resident_gib,
        "margin_mib": args.margin_mib,
        "prefill_11k": summarize_pairs("11k_prefill_tps", [r["turn_11k"]["wall_prefill_tps"] for r in ctrl], [r["turn_11k"]["wall_prefill_tps"] for r in lm]),
        "prefill_500": summarize_pairs("500_prefill_tps", [r["turn_500"]["wall_prefill_tps"] for r in ctrl], [r["turn_500"]["wall_prefill_tps"] for r in lm]),
        "ttft_50": summarize_pairs("50_ttft_s", [r["turn_50"]["ttft_s"] for r in ctrl], [r["turn_50"]["ttft_s"] for r in lm]),
        "decode_11k": summarize_pairs("11k_decode_tps", [r["turn_11k"]["wall_decode_tps"] for r in ctrl], [r["turn_11k"]["wall_decode_tps"] for r in lm]),
        "results": results,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== M2 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


def cmd_strata_ram_adapt(args):
    """M3: Interleaved A/B test of STRATA_RAM_ADAPT=4 with MTP at pinned resident GiB."""
    exp_dir = OUT_DIR / f"m3_ram_adapt_{str(args.resident_gib).replace('.', 'p')}g"
    exp_dir.mkdir(parents=True, exist_ok=True)

    prompts = [
        "Implement a thread-safe Python TokenBucket rate limiter with burst capacity, refill_rate, try_acquire(n), and unit tests. Output clean code.",
        "Write a concise C++17 lock-free single-producer single-consumer ring buffer with acquire/release atomics and explain memory ordering.",
    ]

    results: List[Dict[str, Any]] = []
    for pair_idx in range(args.pairs):
        for arm in ["control", "ram_adapt4"]:
            tag = f"{arm}_p{pair_idx}"
            env_ov = {}
            if arm == "ram_adapt4":
                env_ov["STRATA_RAM_ADAPT"] = "4"
            if args.layer_major:
                env_ov["STRATA_PREFILL_LAYER_MAJOR"] = "1"
                env_ov["STRATA_PREFILL_LM_MARGIN_MIB"] = "32"
            cfg = build_strata_cfg(
                resident_gib=args.resident_gib,
                env_overrides=env_ov,
                reasoning_budget=256,
            )
            log_path = exp_dir / f"{tag}.log"
            wd = VramWatchdog()
            rec: Dict[str, Any] = {"tag": tag, "arm": arm, "pair": pair_idx, "ok": False}
            try:
                wd.start()
                proc, _ = start_strata(
                    cfg,
                    {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_ROUTE_PRIOR": "0"},
                    log_path,
                )
                turns = []
                try:
                    for p in prompts:
                        t = stream_chat([{"role": "user", "content": p}], max_tokens=384, extra_body={"reasoning_budget_tokens": 128})
                        turns.append({k: t[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "wall_decode_tps", "sanity_ok"]})
                finally:
                    stop_proc(proc)
                hw = wd.stop()
                slog = parse_strata_log(read_strata_logs(log_path))
                mean_dec = statistics.mean([t["wall_decode_tps"] for t in turns if t["wall_decode_tps"] > 0])
                rec.update({
                    "ok": (not hw["safety_tripped"]) and all(t["sanity_ok"] for t in turns) and (not slog["mtp_dropped"]),
                    "hw": hw,
                    "log": slog,
                    "turns": turns,
                    "mean_decode_tps": round(mean_dec, 2),
                })
            except Exception as e:
                rec["hw"] = wd.stop()
                rec["error"] = str(e)
            results.append(rec)
            print(json.dumps({
                "tag": tag, "ok": rec["ok"], "mean_decode_tps": rec.get("mean_decode_tps"),
                "peak_vram": rec["hw"]["peak_vram_mib"], "resident_gib": rec.get("log", {}).get("resident_gib"),
                "vram_slots": rec.get("log", {}).get("vram_slots"), "ram_adapts": rec.get("log", {}).get("ram_adapts"),
                "mtp_dropped": rec.get("log", {}).get("mtp_dropped"),
            }), flush=True)

    ctrl = [r for r in results if r["arm"] == "control" and r.get("mean_decode_tps")]
    ra = [r for r in results if r["arm"] == "ram_adapt4" and r.get("mean_decode_tps")]
    summary = {
        "experiment": f"m3_ram_adapt_{args.resident_gib}g",
        "resident_gib_pinned": args.resident_gib,
        "decode": summarize_pairs("mean_decode_tps", [r["mean_decode_tps"] for r in ctrl], [r["mean_decode_tps"] for r in ra]),
        "results": results,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== M3 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


def cmd_avalon_ctx(args):
    """M4: Benchmark Avalon exact vs Strata exact at 4K, 16K, 32K, 48K context."""
    exp_dir = OUT_DIR / "m4_avalon_vs_strata_ctx"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ctx_sizes = [int(x) for x in args.contexts.split(",")]
    results: List[Dict[str, Any]] = []

    for engine in args.engines.split(","):
        for c_tok in ctx_sizes:
            tag = f"{engine}_{c_tok // 1024}k"
            needle = f"CTX-NEEDLE-{c_tok}"
            filler = make_synthetic_code_context(c_tok - 200, needle)
            prompt = f"Archive:\n\n{filler}\n\nReturn the exact value of DEPLOYMENT_VERIFICATION_TOKEN and write a 15-line Python binary search with docstring and edge cases."
            log_path = exp_dir / f"{tag}.log"
            wd = VramWatchdog()
            rec: Dict[str, Any] = {"tag": tag, "engine": engine, "target_ctx": c_tok, "ok": False}
            try:
                wd.start()
                if engine == "avalon":
                    proc = start_avalon("exact", "exact", {"TAIL_SKIP": "0"}, log_path)
                else:
                    env_ov = {}
                    if args.layer_major:
                        env_ov["STRATA_PREFILL_LAYER_MAJOR"] = "1"
                        env_ov["STRATA_PREFILL_LM_MARGIN_MIB"] = "32"
                    if args.ram_adapt:
                        env_ov["STRATA_RAM_ADAPT"] = "4"
                    cfg = build_strata_cfg(resident_gib=args.resident_gib, env_overrides=env_ov, reasoning_budget=256)
                    proc, _ = start_strata(cfg, {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_ROUTE_PRIOR": "0"}, log_path)
                try:
                    t = stream_chat([{"role": "user", "content": prompt}], max_tokens=256, extra_body={"reasoning_budget_tokens": 128}, timeout_s=1200.0)
                finally:
                    stop_proc(proc)
                hw = wd.stop()
                log_txt = read_strata_logs(log_path)
                elog = parse_avalon_log(log_txt) if engine == "avalon" else parse_strata_log(log_txt)
                found = needle in (t["content"] + t["reasoning"])
                rec.update({
                    "ok": (not hw["safety_tripped"]) and t["sanity_ok"] and found,
                    "needle_found": found,
                    "hw": hw,
                    "turn": {k: t[k] for k in ["prompt_tokens", "completion_tokens", "ttft_s", "wall_prefill_tps", "wall_decode_tps", "sanity_ok"]},
                    "engine_log": elog,
                })
            except Exception as e:
                rec["hw"] = wd.stop()
                rec["error"] = str(e)
            results.append(rec)
            print(json.dumps({
                "tag": tag, "ok": rec["ok"], "needle": rec.get("needle_found"),
                "prompt_tok": rec.get("turn", {}).get("prompt_tokens"),
                "pp_tps": rec.get("turn", {}).get("wall_prefill_tps"),
                "tg_tps": rec.get("turn", {}).get("wall_decode_tps"),
                "ttft_s": rec.get("turn", {}).get("ttft_s"),
                "peak_vram": rec["hw"]["peak_vram_mib"],
            }), flush=True)

    (exp_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print("\n=== M4 COMPLETE ===")


def cmd_strata_ssd_skip(args):
    """M6: Interleaved A/B/C test of exact vs SSD-only tail-skip vs standard tail-skip."""
    exp_dir = OUT_DIR / "m6_ssd_only_tail_skip"
    exp_dir.mkdir(parents=True, exist_ok=True)

    eval_tasks = [
        ("mod_math", "Compute (17^5 + 23^3) mod 97 step by step and end with FINAL=<integer>.", "FINAL=13"),
        ("lru_code", "Write a Python class `LRUCache(capacity: int)` with `get(key)` and `put(key, value)` in O(1) using OrderedDict. Keep it concise.", "OrderedDict"),
    ]

    results: List[Dict[str, Any]] = []
    for pair_idx in range(args.pairs):
        for arm, env_run in [
            ("exact", {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_ROUTE_PRIOR": "0", "STRATA_ROUTE_TAIL_SKIP_SSD": "0"}),
            ("ssd_skip3", {"STRATA_ROUTE_TAIL_SKIP": "3", "STRATA_ROUTE_PRIOR": "0", "STRATA_ROUTE_TAIL_SKIP_SSD": "1"}),
            ("all_skip3", {"STRATA_ROUTE_TAIL_SKIP": "3", "STRATA_ROUTE_PRIOR": "0", "STRATA_ROUTE_TAIL_SKIP_SSD": "0"}),
        ]:
            tag = f"{arm}_p{pair_idx}"
            env_ov = {}
            if args.ram_adapt:
                env_ov["STRATA_RAM_ADAPT"] = "4"
            cfg = build_strata_cfg(resident_gib=args.resident_gib, env_overrides=env_ov, reasoning_budget=512)
            log_path = exp_dir / f"{tag}.log"
            wd = VramWatchdog()
            rec: Dict[str, Any] = {"tag": tag, "arm": arm, "pair": pair_idx, "ok": False}
            try:
                wd.start()
                proc, _ = start_strata(cfg, env_run, log_path)
                turns = []
                passed = 0
                try:
                    for tname, prompt, expect in eval_tasks:
                        t = stream_chat([{"role": "user", "content": prompt}], max_tokens=384, extra_body={"reasoning_budget_tokens": 256})
                        hit = expect in (t["content"] + t["reasoning"])
                        if hit:
                            passed += 1
                        turns.append({"task": tname, "passed": hit, "wall_decode_tps": t["wall_decode_tps"], "comp_toks": t["completion_tokens"]})
                finally:
                    stop_proc(proc)
                hw = wd.stop()
                slog = parse_strata_log(read_strata_logs(log_path))
                mean_dec = statistics.mean([t["wall_decode_tps"] for t in turns if t["wall_decode_tps"] > 0])
                rec.update({
                    "ok": (not hw["safety_tripped"]) and passed == len(eval_tasks),
                    "passed": passed,
                    "total": len(eval_tasks),
                    "mean_decode_tps": round(mean_dec, 2),
                    "hw": hw,
                    "log": slog,
                    "turns": turns,
                })
            except Exception as e:
                rec["hw"] = wd.stop()
                rec["error"] = str(e)
            results.append(rec)
            print(json.dumps({
                "tag": tag, "passed": f"{rec.get('passed')}/{rec.get('total')}",
                "mean_decode_tps": rec.get("mean_decode_tps"),
                "peak_vram": rec["hw"]["peak_vram_mib"],
                "resident_gib": rec.get("log", {}).get("resident_gib"),
            }), flush=True)

    ex = [r["mean_decode_tps"] for r in results if r["arm"] == "exact" and r.get("mean_decode_tps")]
    ssd = [r["mean_decode_tps"] for r in results if r["arm"] == "ssd_skip3" and r.get("mean_decode_tps")]
    all3 = [r["mean_decode_tps"] for r in results if r["arm"] == "all_skip3" and r.get("mean_decode_tps")]
    summary = {
        "experiment": "m6_ssd_only_tail_skip",
        "ssd_vs_exact": summarize_pairs("ssd_skip3_vs_exact", ex, ssd),
        "all_vs_exact": summarize_pairs("all_skip3_vs_exact", ex, all3),
        "results": results,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== M6 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p2 = sub.add_parser("strata-prefill")
    p2.add_argument("--pairs", type=int, default=3)
    p2.add_argument("--resident-gib", type=float, default=3.0)
    p2.add_argument("--margin-mib", type=int, default=32)

    p3 = sub.add_parser("strata-ram-adapt")
    p3.add_argument("--pairs", type=int, default=3)
    p3.add_argument("--resident-gib", type=float, default=3.0)
    p3.add_argument("--layer-major", action="store_true")

    p4 = sub.add_parser("avalon-ctx")
    p4.add_argument("--engines", default="avalon,strata")
    p4.add_argument("--contexts", default="4096,16384,32768,48000")
    p4.add_argument("--resident-gib", type=float, default=4.5)
    p4.add_argument("--layer-major", action="store_true")
    p4.add_argument("--ram-adapt", action="store_true")

    p6 = sub.add_parser("strata-ssd-skip")
    p6.add_argument("--pairs", type=int, default=3)
    p6.add_argument("--resident-gib", type=float, default=3.0)
    p6.add_argument("--ram-adapt", action="store_true")

    args = ap.parse_args()
    if args.cmd == "strata-prefill":
        cmd_strata_prefill(args)
    elif args.cmd == "strata-ram-adapt":
        cmd_strata_ram_adapt(args)
    elif args.cmd == "avalon-ctx":
        cmd_avalon_ctx(args)
    elif args.cmd == "strata-ssd-skip":
        cmd_strata_ssd_skip(args)


if __name__ == "__main__":
    main()
