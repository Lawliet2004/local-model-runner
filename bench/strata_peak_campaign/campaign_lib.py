#!/usr/bin/env python3
"""
Shared library for the Qwen4-35B-A3B Strata Peak-Speedup & Capability Campaign.
Provides:
  - Hardware safety watchdog (VRAM <= 3750 MiB, RAM/swap guard)
  - Dynamic Strata server launcher (custom config/args/env overrides)
  - SSE streaming OpenAI client with wall/engine/prefill tok/s & TTFT
  - Strata log telemetry parser (expert hit rate, MTP accept, ms breakdowns)
  - Fast deterministic micro-eval suite (executable Python/JS + hard reasoning)
"""

import copy
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_DIR = ROOT / "bench" / "strata_peak_campaign"
LOG_DIR = CAMPAIGN_DIR / "logs"
PORT = int(os.environ.get("STRATA_CAMPAIGN_PORT", "8081"))
BASE_URL = f"http://127.0.0.1:{PORT}"
VRAM_LIMIT_MIB = 3750
RAM_MIN_AVAIL_MIB = 200  # hard guard against host swap thrash freeze

BASE_TURBO_CONFIG = ROOT / "configs" / "strata_iq2s_131k_mtp40.json"
BASE_FAST_CONFIG = ROOT / "configs" / "strata_iq2s_128k_turbo.json"
BASE_262K_CONFIG = ROOT / "configs" / "strata_iq2s_262k_turbo.json"


def query_gpu() -> Dict[str, int]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,temperature.gpu,clocks.gr,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        p = [x.strip() for x in out.split(",")]
        return {
            "vram_used_mib": int(p[0]),
            "vram_free_mib": int(p[1]),
            "temp_c": int(p[2]),
            "clock_mhz": int(p[3]),
            "util_pct": int(p[4]),
        }
    except Exception:
        return {"vram_used_mib": -1, "vram_free_mib": -1, "temp_c": -1, "clock_mhz": -1, "util_pct": -1}


def query_mem() -> Dict[str, int]:
    info: Dict[str, int] = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                info[k.strip()] = int(v.strip().split()[0]) // 1024
    except Exception:
        pass
    st = info.get("SwapTotal", 0)
    sf = info.get("SwapFree", 0)
    return {
        "ram_avail_mib": info.get("MemAvailable", 0),
        "ram_total_mib": info.get("MemTotal", 0),
        "ram_used_mib": info.get("MemTotal", 0) - info.get("MemAvailable", 0),
        "swap_used_mib": st - sf,
        "swap_total_mib": st,
    }


def query_process_rss_mib(pgid: Optional[int]) -> int:
    if not pgid:
        return 0
    total_kb = 0
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pgid,rss", "--no-headers"], text=True, timeout=3
        )
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and int(parts[0]) == pgid:
                total_kb += int(parts[1])
    except Exception:
        pass
    return total_kb // 1024


class HardwareMonitor:
    def __init__(self, interval: float = 0.5, vram_limit: int = VRAM_LIMIT_MIB):
        self.interval = interval
        self.vram_limit = vram_limit
        self.stop_event = threading.Event()
        self.pgid: Optional[int] = None
        self.reset()
        self._thread: Optional[threading.Thread] = None

    def reset(self):
        self.peak_vram_mib = 0
        self.peak_swap_mib = 0
        self.peak_rss_mib = 0
        self.min_ram_avail_mib = 10**9
        self.max_temp_c = 0
        self.min_clock_mhz = 10**9
        self.max_clock_mhz = 0
        self.safety_tripped = False
        self.trip_reason = ""
        self.n_samples = 0

    def start(self, pgid: Optional[int] = None):
        self.reset()
        self.pgid = pgid
        self.stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self.stop_event.set()
        if self._thread:
            self._thread.join(timeout=3)
        return {
            "peak_vram_mib": self.peak_vram_mib,
            "peak_swap_mib": self.peak_swap_mib,
            "peak_rss_mib": self.peak_rss_mib,
            "min_ram_avail_mib": self.min_ram_avail_mib if self.min_ram_avail_mib < 10**9 else -1,
            "max_temp_c": self.max_temp_c,
            "min_clock_mhz": self.min_clock_mhz if self.min_clock_mhz < 10**9 else -1,
            "max_clock_mhz": self.max_clock_mhz,
            "safety_tripped": self.safety_tripped,
            "trip_reason": self.trip_reason,
            "n_samples": self.n_samples,
        }

    def _run(self):
        low_ram_streak = 0
        while not self.stop_event.is_set():
            g = query_gpu()
            m = query_mem()
            self.n_samples += 1
            if g["vram_used_mib"] > self.peak_vram_mib:
                self.peak_vram_mib = g["vram_used_mib"]
            if m["swap_used_mib"] > self.peak_swap_mib:
                self.peak_swap_mib = m["swap_used_mib"]
            if m["ram_avail_mib"] < self.min_ram_avail_mib:
                self.min_ram_avail_mib = m["ram_avail_mib"]
            if g["temp_c"] > self.max_temp_c:
                self.max_temp_c = g["temp_c"]
            if g["clock_mhz"] > 0:
                if g["clock_mhz"] < self.min_clock_mhz:
                    self.min_clock_mhz = g["clock_mhz"]
                if g["clock_mhz"] > self.max_clock_mhz:
                    self.max_clock_mhz = g["clock_mhz"]
            if self.pgid and self.n_samples % 4 == 0:
                rss = query_process_rss_mib(self.pgid)
                if rss > self.peak_rss_mib:
                    self.peak_rss_mib = rss

            if g["vram_used_mib"] > self.vram_limit:
                self.safety_tripped = True
                self.trip_reason = f"VRAM {g['vram_used_mib']} MiB > {self.vram_limit} MiB"
                break
            if m["ram_avail_mib"] > 0 and m["ram_avail_mib"] < RAM_MIN_AVAIL_MIB:
                low_ram_streak += 1
                if low_ram_streak >= 6:
                    self.safety_tripped = True
                    self.trip_reason = f"RAM avail {m['ram_avail_mib']} MiB < {RAM_MIN_AVAIL_MIB} MiB (swap thrash guard)"
                    break
            else:
                low_ram_streak = 0
            self.stop_event.wait(self.interval)


def set_cli_arg(args: List[str], flag: str, value: Optional[str]) -> List[str]:
    """Set, replace, or remove (value=None) a CLI flag in an args list."""
    out = list(args)
    if flag in out:
        idx = out.index(flag)
        if value is None:
            # Check if flag takes a value
            if idx + 1 < len(out) and not out[idx + 1].startswith("--"):
                del out[idx : idx + 2]
            else:
                del out[idx]
        elif value == "":
            pass  # boolean flag already present
        else:
            if idx + 1 < len(out) and not out[idx + 1].startswith("--"):
                out[idx + 1] = value
            else:
                out.insert(idx + 1, value)
    else:
        if value is None:
            return out
        elif value == "":
            out.append(flag)
        else:
            out.extend([flag, value])
    return out


def build_config(
    base_path: Path = BASE_TURBO_CONFIG,
    arg_overrides: Optional[Dict[str, Optional[str]]] = None,
    env_overrides: Optional[Dict[str, Optional[str]]] = None,
    reasoning_budget_tokens: Optional[int] = None,
    enable_profiling: bool = True,
) -> Dict[str, Any]:
    cfg = json.loads(base_path.read_text())
    args = list(cfg.get("args", []))
    env = dict(cfg.get("env", {}))
    if reasoning_budget_tokens is not None:
        cfg["reasoning_budget_tokens"] = reasoning_budget_tokens
    if arg_overrides:
        for k, v in arg_overrides.items():
            args = set_cli_arg(args, k, v)
    if enable_profiling:
        env.update(
            {
                "STRATA_DECODE_TIMING": "1",
                "STRATA_VERIFY_PROFILE": "1",
                "STRATA_IO_STATS": "1",
                "STRATA_COMMIT_TIMING": "1",
            }
        )
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    cfg["args"] = args
    cfg["env"] = env
    return cfg


class StrataServer:
    def __init__(
        self,
        tag: str,
        cfg: Dict[str, Any],
        mode: str = "turbo",
        tail_skip: Optional[int] = None,
        prior: Optional[float] = None,
        log_dir: Path = LOG_DIR,
    ):
        self.tag = tag
        self.cfg = copy.deepcopy(cfg)
        self.mode = mode
        self.tail_skip = tail_skip
        self.prior = prior
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.cfg_path = self.log_dir / f"cfg_{tag}.json"
        self.log_path = self.log_dir / f"server_{tag}.log"
        self.engine_log_path = self.log_dir / f"engine_{tag}.log"
        self.cfg["log"] = str(self.engine_log_path)
        if self.tail_skip is not None:
            self.cfg.setdefault("env", {})["STRATA_ROUTE_TAIL_SKIP"] = str(self.tail_skip)
        if self.prior is not None:
            self.cfg.setdefault("env", {})["STRATA_ROUTE_PRIOR"] = str(self.prior)
        self.proc: Optional[subprocess.Popen] = None
        self._log_file = None

    def start(self, timeout_s: int = 180) -> float:
        self.cfg_path.write_text(json.dumps(self.cfg, indent=2))
        env = os.environ.copy()
        env["CONFIG"] = str(self.cfg_path)
        env["MODE"] = self.mode
        env["PROFILE"] = "131k"
        env["PORT"] = str(PORT)
        env["HOST"] = "127.0.0.1"
        if self.tail_skip is not None:
            env["STRATA_ROUTE_TAIL_SKIP"] = str(self.tail_skip)
        if self.prior is not None:
            env["STRATA_ROUTE_PRIOR"] = str(self.prior)

        self._log_file = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            ["bash", str(ROOT / "scripts" / "launch_strata.sh")],
            cwd=str(ROOT),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                self._close_log()
                tail = self.log_path.read_text(errors="replace")[-1500:]
                raise RuntimeError(
                    f"Server {self.tag} exited early (code {self.proc.returncode}). Tail:\n{tail}"
                )
            try:
                with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        return round(time.time() - t0, 2)
            except Exception:
                time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"Server {self.tag} timed out after {timeout_s}s")

    @property
    def pgid(self) -> Optional[int]:
        if self.proc and self.proc.poll() is None:
            try:
                return os.getpgid(self.proc.pid)
            except Exception:
                return None
        return None

    def _close_log(self):
        if self._log_file:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
        self._close_log()
        time.sleep(1.5)


def chat_completion(
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout: int = 600,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason: Optional[str] = None
    error: Optional[str] = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    evt = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if "usage" in evt and evt["usage"]:
                    usage = evt["usage"]
                if "timings" in evt and evt["timings"]:
                    timings = evt["timings"]
                choices = evt.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    ct = delta.get("content") or ""
                    if (rc or ct) and first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    if rc:
                        reasoning_parts.append(rc)
                    if ct:
                        content_parts.append(ct)
    except Exception as e:
        error = str(e)

    t1 = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else -1.0
    total_s = t1 - t0
    decode_s = (t1 - first_tok_t) if first_tok_t is not None else -1.0
    prompt_tokens = usage.get("prompt_tokens", timings.get("prompt_n", 0))
    completion_tokens = usage.get("completion_tokens", timings.get("predicted_n", 0))
    wall_decode_tps = (completion_tokens / decode_s) if (decode_s > 0 and completion_tokens > 0) else 0.0
    engine_tps = timings.get("predicted_per_second", 0.0)
    prefill_tps = timings.get(
        "prompt_per_second",
        (prompt_tokens / ttft_s if ttft_s > 0 and prompt_tokens > 0 else 0.0),
    )

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "finish_reason": finish_reason,
        "error": error,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 3),
        "decode_s": round(decode_s, 3),
        "total_s": round(total_s, 3),
        "wall_decode_tps": round(wall_decode_tps, 2),
        "engine_tps": round(engine_tps, 2),
        "prefill_tps": round(prefill_tps, 2),
        "timings": timings,
    }


def parse_strata_log(log_path: Path) -> Dict[str, Any]:
    """Parse Strata server/engine log for expert hit rate, MTP accept, VRAM slots, and timing breakdowns."""
    if not log_path.exists():
        return {}
    txt = log_path.read_text(errors="replace")

    hit_rates = [float(x) for x in re.findall(r"decode expert cache hit rate:\s+([\d.]+)%", txt)]
    pcie_pcts = [float(x) for x in re.findall(r"read by the GPU over PCIe.*?\(([\d.]+)%", txt)]
    draft_pairs = re.findall(r"drafts accepted\s+(\d+)\s+of\s+(\d+)", txt)
    tot_acc = sum(int(a) for a, _ in draft_pairs)
    tot_att = sum(int(b) for _, b in draft_pairs)
    mtp_rate = round(100.0 * tot_acc / tot_att, 1) if tot_att > 0 else 0.0

    # VRAM slots / hot experts
    vram_slots_m = re.search(r"expert cache:\s+(\d+)\s+VRAM slots|(\d+)\s+experts in VRAM|budget.*?(\d+)\s+slots", txt)
    vram_slots = None
    if vram_slots_m:
        vram_slots = int(next(g for g in vram_slots_m.groups() if g))
    else:
        m2 = re.search(r"pre-?loaded\s+(\d+)\s+experts", txt)
        if m2:
            vram_slots = int(m2.group(1))

    # KV streaming stats
    kv_hits = [float(x) for x in re.findall(r"KV streaming:\s+([\d.]+)%", txt)]
    kv_overflow = "OVERFLOW" in txt

    # Decode timing / verify profile / commit timing / IO stats lines
    decode_timing_lines = [l.strip() for l in txt.splitlines() if "decode timing:" in l or "decode_timing" in l.lower()]
    verify_prof_lines = [l.strip() for l in txt.splitlines() if "verify profile:" in l or "verify_profile" in l.lower() or "window T=" in l]
    commit_timing_lines = [l.strip() for l in txt.splitlines() if "commit timing:" in l or "commit_timing" in l.lower()]
    io_wait_ms = [float(x) for x in re.findall(r"decode waited\s+([\d.]+)\s+ms\s+in\s+(\d+)\s+fetches", txt) for x in [x[0]]]
    tail_skips = re.findall(r"tail_skip|skipped\s+(\d+)\s+tail", txt)

    return {
        "vram_slots": vram_slots,
        "expert_hit_pct_mean": round(sum(hit_rates) / len(hit_rates), 1) if hit_rates else None,
        "expert_hit_pct_last": hit_rates[-1] if hit_rates else None,
        "pcie_pct_mean": round(sum(pcie_pcts) / len(pcie_pcts), 1) if pcie_pcts else None,
        "drafts_accepted": tot_acc,
        "drafts_attempted": tot_att,
        "mtp_accept_pct": mtp_rate,
        "kv_vram_hit_pct_mean": round(sum(kv_hits) / len(kv_hits), 2) if kv_hits else None,
        "kv_overflow": kv_overflow,
        "io_wait_ms_total": round(sum(io_wait_ms), 1) if io_wait_ms else 0.0,
        "decode_timing_samples": decode_timing_lines[-5:],
        "verify_profile_samples": verify_prof_lines[-5:],
        "commit_timing_samples": commit_timing_lines[-5:],
        "tail_skip_mentions": len(tail_skips),
    }


def extract_code_block(text: str, lang_hint: str = "") -> str:
    if lang_hint:
        m = re.findall(rf"```{lang_hint}\s*\n(.*?)```", text, flags=re.S | re.I)
        if m:
            return m[-1].strip()
    m = re.findall(r"```(?:\w+)?\s*\n(.*?)```", text, flags=re.S)
    if m:
        return m[-1].strip()
    # Handle unclosed fenced block gracefully
    m_open = re.search(r"```(?:\w+)?\s*\n(.*)", text, flags=re.S)
    if m_open:
        return m_open.group(1).strip()
    return text.strip()


def run_python_check(code: str, test_code: str, timeout: int = 10) -> Tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + test_code + "\n")
        p = f.name
    try:
        proc = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return True, "ok"
        return False, (proc.stderr or proc.stdout).strip()[-300:]
    except Exception as e:
        return False, str(e)
    finally:
        try:
            os.unlink(p)
        except Exception:
            pass


# Fast deterministic 8-task micro-eval (5 executable coding + 3 hard reasoning/debug)
MICRO_EVAL_TASKS = [
    {
        "id": "code_lru",
        "kind": "code",
        "max_tokens": 1024,
        "prompt": (
            "Write a Python class `LRUCache(capacity: int)` with `get(key) -> int` (returns -1 if missing) "
            "and `put(key, value)` in O(1) time. Output only the Python code in a ```python block."
        ),
        "test": """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(4, 40)
assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40
""",
    },
    {
        "id": "code_merge_intervals",
        "kind": "code",
        "max_tokens": 768,
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping intervals and returns them sorted. Output only Python code in a ```python block."
        ),
        "test": """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([]) == []
assert merge_intervals([[5,7],[1,2],[2,5]]) == [[1,7]]
""",
    },
    {
        "id": "code_toposort",
        "kind": "code",
        "max_tokens": 1024,
        "prompt": (
            "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "using Kahn's algorithm for nodes 0..n-1. Return [] if there is a cycle. Output only Python code in a ```python block."
        ),
        "test": """
order = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])
assert len(order) == 4 and order[0] == 0 and order[-1] == 3
assert topo_sort(3, [(0,1),(1,2),(2,0)]) == []
assert sorted(topo_sort(3, [])) == [0, 1, 2]
""",
    },
    {
        "id": "code_trie",
        "kind": "code",
        "max_tokens": 1024,
        "prompt": (
            "Write a Python class `Trie` with `insert(word: str)`, `search(word: str) -> bool`, "
            "and `starts_with(prefix: str) -> bool`. Output only Python code in a ```python block."
        ),
        "test": """
t = Trie()
t.insert("apple")
assert t.search("apple") is True
assert t.search("app") is False
assert t.starts_with("app") is True
t.insert("app")
assert t.search("app") is True
assert t.starts_with("b") is False
""",
    },
    {
        "id": "code_expr_eval",
        "kind": "code",
        "max_tokens": 1024,
        "prompt": (
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation "
            "with +, -, *, / (truncating division toward zero). Output only Python code in a ```python block."
        ),
        "test": """
assert eval_rpn(["2","1","+","3","*"]) == 9
assert eval_rpn(["4","13","5","/","+"]) == 6
assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
""",
    },
    {
        "id": "reason_mod_math",
        "kind": "exact_int",
        "max_tokens": 1024,
        "prompt": "Compute (17^5 + 23^3) mod 97. Reply with only the final integer on the last line.",
        "expected": str((pow(17, 5) + pow(23, 3)) % 97),
    },
    {
        "id": "reason_py_bug",
        "kind": "code",
        "max_tokens": 1024,
        "prompt": (
            "Fix the mutable default argument and off-by-one bug in this Python function and output only the fixed "
            "function in a ```python block:\n```python\n"
            "def chunk_sums(nums, k, out=[]):\n"
            "    for i in range(0, len(nums) - 1, k):\n"
            "        out.append(sum(nums[i:i+k]))\n"
            "    return out\n```"
        ),
        "test": """
assert chunk_sums([1,2,3,4,5], 2) == [3, 7, 5]
assert chunk_sums([10], 3) == [10]
assert chunk_sums([], 2) == []
""",
    },
    {
        "id": "reason_logic_grid",
        "kind": "exact_str",
        "max_tokens": 1024,
        "prompt": (
            "Three engineers (Ada, Ben, Cam) use three languages (Rust, Go, Zig). "
            "Ada does not use Go. Ben uses neither Go nor Zig. "
            "Who uses Zig? Reply with only the single name on the last line."
        ),
        "expected": "Ada",
    },
]


def grade_micro_task(task: Dict[str, Any], content: str) -> Tuple[bool, str]:
    kind = task["kind"]
    if kind == "code":
        code = extract_code_block(content, "python")
        return run_python_check(code, task["test"])
    elif kind == "exact_int":
        nums = re.findall(r"-?\d+", content.strip())
        got = nums[-1] if nums else ""
        return (got == task["expected"], f"got={got} expected={task['expected']}")
    elif kind == "exact_str":
        lines = [l.strip() for l in content.strip().splitlines() if l.strip()]
        last = lines[-1] if lines else ""
        ok = task["expected"].lower() in last.lower()
        return (ok, f"got={last!r} expected={task['expected']!r}")
    return False, "unknown kind"


def eval_config(
    tag: str,
    cfg: Dict[str, Any],
    mode: str = "turbo",
    tail_skip: Optional[int] = None,
    prior: Optional[float] = None,
    tasks: Optional[List[Dict[str, Any]]] = None,
    log_dir: Path = LOG_DIR,
    warmup: bool = True,
) -> Dict[str, Any]:
    """Start Strata with cfg, run tasks under hardware safety watchdog, return full metrics."""
    if tasks is None:
        tasks = MICRO_EVAL_TASKS
    mon = HardwareMonitor(interval=0.5)
    srv = StrataServer(tag, cfg, mode=mode, tail_skip=tail_skip, prior=prior, log_dir=log_dir)
    task_results: List[Dict[str, Any]] = []
    startup_s = -1.0
    error_msg: Optional[str] = None

    try:
        mon.start()
        startup_s = srv.start(timeout_s=180)
        mon.pgid = srv.pgid
        if warmup:
            _ = chat_completion(
                [{"role": "user", "content": "Say OK."}], max_tokens=16, temperature=0.0, timeout=120
            )
        for t in tasks:
            if mon.safety_tripped:
                error_msg = f"SAFETY_ABORT: {mon.trip_reason}"
                break
            res = chat_completion(
                [{"role": "user", "content": t["prompt"]}],
                max_tokens=max(1536, t.get("max_tokens", 1024)),
                temperature=0.0,
                timeout=300,
            )
            passed = False
            detail = ""
            if res["error"]:
                detail = f"http_err: {res['error']}"
            else:
                passed, detail = grade_micro_task(t, res["content"])
            task_results.append(
                {
                    "id": t["id"],
                    "passed": passed,
                    "detail": detail,
                    "wall_decode_tps": res["wall_decode_tps"],
                    "engine_tps": res["engine_tps"],
                    "prefill_tps": res["prefill_tps"],
                    "ttft_s": res["ttft_s"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "finish_reason": res["finish_reason"],
                }
            )
            if mon.safety_tripped:
                error_msg = f"SAFETY_ABORT: {mon.trip_reason}"
                break
    except Exception as e:
        error_msg = str(e)
    finally:
        srv.stop()
        hw = mon.stop()

    log_stats = parse_strata_log(srv.engine_log_path if srv.engine_log_path.exists() else srv.log_path)
    valid_tps = [r["wall_decode_tps"] for r in task_results if r["wall_decode_tps"] > 0]
    valid_eng = [r["engine_tps"] for r in task_results if r["engine_tps"] > 0]
    valid_pre = [r["prefill_tps"] for r in task_results if r["prefill_tps"] > 0]
    valid_ttft = [r["ttft_s"] for r in task_results if r["ttft_s"] > 0]

    n_pass = sum(1 for r in task_results if r["passed"])
    n_tot = len(tasks)
    summary = {
        "tag": tag,
        "mode": mode,
        "tail_skip": tail_skip,
        "prior": prior,
        "startup_s": startup_s,
        "error": error_msg,
        "passed": n_pass,
        "total": n_tot,
        "pass_rate_pct": round(100.0 * n_pass / n_tot, 1) if n_tot else 0.0,
        "mean_wall_tps": round(sum(valid_tps) / len(valid_tps), 2) if valid_tps else 0.0,
        "peak_wall_tps": round(max(valid_tps), 2) if valid_tps else 0.0,
        "mean_engine_tps": round(sum(valid_eng) / len(valid_eng), 2) if valid_eng else 0.0,
        "mean_prefill_tps": round(sum(valid_pre) / len(valid_pre), 2) if valid_pre else 0.0,
        "mean_ttft_s": round(sum(valid_ttft) / len(valid_ttft), 3) if valid_ttft else -1.0,
        "hw": hw,
        "log_stats": log_stats,
        "tasks": task_results,
        "log_path": str(srv.log_path),
        "engine_log_path": str(srv.engine_log_path),
        "cfg_path": str(srv.cfg_path),
    }
    return summary
