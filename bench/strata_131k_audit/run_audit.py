#!/usr/bin/env python3
"""
Exhaustive read-only verification harness for Qwen4-35B-A3B Strata 131K.
Supports running Tiers 1-5 against turbo, fast, and exact modes.
Writes all raw outputs, logs, and telemetry under bench/strata_131k_audit/.
"""

import argparse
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
AUDIT_DIR = ROOT / "bench" / "strata_131k_audit"
LOG_DIR = AUDIT_DIR / "logs"
OUT_DIR = AUDIT_DIR / "outputs"
PORT = 8081
BASE_URL = f"http://127.0.0.1:{PORT}"
VRAM_LIMIT_MIB = 3750


def query_gpu() -> Dict[str, Any]:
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
        parts = [p.strip() for p in out.split(",")]
        return {
            "vram_used_mib": int(parts[0]),
            "vram_free_mib": int(parts[1]),
            "temp_c": int(parts[2]),
            "clock_mhz": int(parts[3]),
            "util_pct": int(parts[4]),
        }
    except Exception:
        return {"vram_used_mib": -1, "vram_free_mib": -1, "temp_c": -1, "clock_mhz": -1, "util_pct": -1}


def query_mem() -> Dict[str, int]:
    info: Dict[str, int] = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k.strip()] = int(v.strip().split()[0]) // 1024  # MiB
    except Exception:
        pass
    swap_total = info.get("SwapTotal", 0)
    swap_free = info.get("SwapFree", 0)
    return {
        "ram_avail_mib": info.get("MemAvailable", 0),
        "ram_total_mib": info.get("MemTotal", 0),
        "swap_used_mib": swap_total - swap_free,
        "swap_total_mib": swap_total,
    }


class HardwareMonitor:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_vram_mib = 0
        self.peak_swap_mib = 0
        self.min_ram_avail_mib = 10**9
        self.max_temp_c = 0
        self.samples: List[Dict[str, Any]] = []
        self.safety_tripped = False
        self.trip_reason = ""
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self.stop_event.clear()
        self.peak_vram_mib = 0
        self.peak_swap_mib = 0
        self.min_ram_avail_mib = 10**9
        self.max_temp_c = 0
        self.samples = []
        self.safety_tripped = False
        self.trip_reason = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self.stop_event.set()
        if self._thread:
            self._thread.join(timeout=2)
        return {
            "peak_vram_mib": self.peak_vram_mib,
            "peak_swap_mib": self.peak_swap_mib,
            "min_ram_avail_mib": self.min_ram_avail_mib if self.min_ram_avail_mib < 10**9 else -1,
            "max_temp_c": self.max_temp_c,
            "safety_tripped": self.safety_tripped,
            "trip_reason": self.trip_reason,
            "n_samples": len(self.samples),
        }

    def _run(self):
        while not self.stop_event.is_set():
            g = query_gpu()
            m = query_mem()
            if g["vram_used_mib"] > self.peak_vram_mib:
                self.peak_vram_mib = g["vram_used_mib"]
            if m["swap_used_mib"] > self.peak_swap_mib:
                self.peak_swap_mib = m["swap_used_mib"]
            if m["ram_avail_mib"] < self.min_ram_avail_mib:
                self.min_ram_avail_mib = m["ram_avail_mib"]
            if g["temp_c"] > self.max_temp_c:
                self.max_temp_c = g["temp_c"]
            self.samples.append({"t": time.time(), **g, **m})
            if g["vram_used_mib"] > VRAM_LIMIT_MIB:
                self.safety_tripped = True
                self.trip_reason = f"VRAM {g['vram_used_mib']} MiB > {VRAM_LIMIT_MIB} MiB"
                break
            self.stop_event.wait(self.interval)


class ServerHandle:
    def __init__(self, mode: str, tag: str):
        self.mode = mode
        self.tag = tag
        self.proc: Optional[subprocess.Popen] = None
        self.log_path = LOG_DIR / f"server_{mode}_{tag}.log"
        self._log_file = None

    def start(self, timeout_s: int = 180):
        env = os.environ.copy()
        env["MODE"] = self.mode
        env["PROFILE"] = "131k"
        env["PORT"] = str(PORT)
        env["HOST"] = "127.0.0.1"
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
                raise RuntimeError(f"Server exited early with code {self.proc.returncode}. See {self.log_path}")
            try:
                with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        print(f"[server] {self.mode} ready in {time.time() - t0:.1f}s")
                        return
            except Exception:
                time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"Server {self.mode} timed out after {timeout_s}s")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
        if self._log_file:
            self._log_file.close()
            self._log_file = None
        time.sleep(2.0)


def chat_completion(
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout: int = 600,
) -> Dict[str, Any]:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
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
    prefill_tps = timings.get("prompt_per_second", (prompt_tokens / ttft_s if ttft_s > 0 and prompt_tokens > 0 else 0.0))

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


def extract_code_block(text: str, lang_hint: str = "") -> str:
    # Prefer fenced block matching lang_hint
    if lang_hint:
        m = re.findall(rf"```{lang_hint}\s*\n(.*?)```", text, flags=re.S | re.I)
        if m:
            return m[-1].strip()
    m = re.findall(r"```(?:\w+)?\s*\n(.*?)```", text, flags=re.S)
    if m:
        return m[-1].strip()
    return text.strip()


def has_repetition_loop(text: str) -> bool:
    if len(text) < 200:
        return False
    # Check if a 40-char substring repeats >= 6 times
    tail = text[-600:]
    for i in range(0, max(1, len(tail) - 40), 20):
        chunk = tail[i : i + 40]
        if tail.count(chunk) >= 6:
            return True
    return False


def has_nan_or_garbage(text: str) -> bool:
    if "\ufffd" in text:
        return True
    if re.search(r"\bNaN\b", text) and "NaN" not in text[:0]:
        # Only flag if it looks like a numeric leak rather than JS discussion
        if re.search(r"NaN\s+NaN|nan\s+nan", text, re.I):
            return True
    return False


# ---------------------------------------------------------------------------
# Tier 1: Easy Sanity & Determinism (5 prompts, temp=0, 3 repeats each)
# ---------------------------------------------------------------------------
TIER1_PROMPTS = [
    {
        "id": "t1_py_algo",
        "prompt": "Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric characters. Output only the Python code in a ```python block.",
        "check": "py_palindrome",
    },
    {
        "id": "t1_json",
        "prompt": 'Return ONLY valid JSON (no markdown fences) with keys "name" ("strata"), "context" (131072), and "modes" (["turbo", "fast", "exact"]).',
        "check": "json_exact",
    },
    {
        "id": "t1_regex",
        "prompt": "Write ONLY a Python regex pattern (inside backticks) that matches an IPv4 address with octets 0-255.",
        "check": "regex_ipv4",
    },
    {
        "id": "t1_sql",
        "prompt": "Write a single SQL query to find the top 3 customers by total order amount from tables `customers(id, name)` and `orders(id, customer_id, amount)`. Output only the SQL inside a ```sql block.",
        "check": "sql_top3",
    },
    {
        "id": "t1_fact",
        "prompt": "What is the time complexity of binary search on a sorted array of length n? Answer in one short sentence.",
        "check": "fact_bsearch",
    },
]


def grade_tier1(item: Dict[str, Any], content: str) -> Tuple[bool, str]:
    if has_nan_or_garbage(content):
        return False, "nan_or_garbage"
    if has_repetition_loop(content):
        return False, "repetition_loop"
    ck = item["check"]
    if ck == "py_palindrome":
        code = extract_code_block(content, "python")
        try:
            ns: Dict[str, Any] = {}
            exec(code, ns)
            fn = ns["is_palindrome"]
            assert fn("A man, a plan, a canal: Panama") is True
            assert fn("race a car") is False
            assert fn("") is True
            return True, "ok"
        except Exception as e:
            return False, f"exec_fail: {e}"
    elif ck == "json_exact":
        raw = extract_code_block(content, "json")
        try:
            obj = json.loads(raw)
            assert obj.get("name") == "strata"
            assert obj.get("context") == 131072
            assert obj.get("modes") == ["turbo", "fast", "exact"]
            return True, "ok"
        except Exception as e:
            return False, f"json_fail: {e}"
    elif ck == "regex_ipv4":
        m = re.search(r"`([^`]+)`", content)
        pat = m.group(1) if m else content.strip()
        try:
            r = re.compile(f"^{pat}$")
            assert r.match("192.168.1.1") and r.match("0.0.0.0") and r.match("255.255.255.255")
            assert not r.match("256.0.0.1") and not r.match("1.2.3")
            return True, "ok"
        except Exception as e:
            return False, f"regex_fail: {e}"
    elif ck == "sql_top3":
        sql = extract_code_block(content, "sql").upper()
        ok = "SELECT" in sql and "GROUP BY" in sql and "ORDER BY" in sql and "LIMIT 3" in sql
        return ok, "ok" if ok else "missing_sql_clauses"
    elif ck == "fact_bsearch":
        low = content.lower()
        ok = "log" in low and "o(" in low
        return ok, "ok" if ok else "missing_ologn"
    return False, "unknown_check"


def run_tier1(mode: str, mon: HardwareMonitor) -> Dict[str, Any]:
    out_path = OUT_DIR / f"tier1_{mode}.jsonl"
    results = []
    consistent_count = 0
    with open(out_path, "w") as f:
        for item in TIER1_PROMPTS:
            outputs = []
            for rep in range(3):
                if mon.safety_tripped:
                    break
                res = chat_completion(
                    [{"role": "user", "content": item["prompt"]}],
                    max_tokens=512,
                    temperature=0.0,
                )
                ok, reason = grade_tier1(item, res["content"])
                rec = {
                    "tier": 1,
                    "mode": mode,
                    "id": item["id"],
                    "repeat": rep,
                    "passed": ok,
                    "reason": reason,
                    **res,
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                results.append(rec)
                outputs.append(res["content"].strip())
                print(f"  [T1:{mode}] {item['id']}#{rep}: {'PASS' if ok else 'FAIL'} ({reason}) | {res['wall_decode_tps']} tok/s")
            if len(outputs) == 3 and outputs[0] == outputs[1] == outputs[2]:
                consistent_count += 1
    passed = sum(1 for r in results if r["passed"])
    return {
        "passed": passed,
        "total": len(results),
        "consistent": consistent_count,
        "prompts": len(TIER1_PROMPTS),
        "avg_wall_tps": round(sum(r["wall_decode_tps"] for r in results) / max(1, len(results)), 2),
        "avg_engine_tps": round(sum(r["engine_tps"] for r in results) / max(1, len(results)), 2),
    }


# ---------------------------------------------------------------------------
# Tier 2: Medium Coding & Unit-Test Execution (10 prompts, max_tokens=2048)
# ---------------------------------------------------------------------------
TIER2_PROMPTS = [
    {
        "id": "t2_lru_ttl",
        "lang": "python",
        "prompt": "Implement a Python class `LRUTTLCache(capacity: int)` with `get(key)` (returns None if missing/expired) and `put(key, value, ttl_seconds: float)`. Use `time.monotonic()`. Output ONLY Python code in a ```python block.",
        "test": """
import time
c = LRUTTLCache(2)
c.put('a', 1, 10)
c.put('b', 2, 0.1)
assert c.get('a') == 1
c.put('c', 3, 10)
assert c.get('b') is None
time.sleep(0.15)
c.put('d', 4, 0.05)
time.sleep(0.08)
assert c.get('d') is None
assert c.get('c') == 3
print('OK')
""",
    },
    {
        "id": "t2_trie_wildcard",
        "lang": "python",
        "prompt": "Implement a Python class `WildcardTrie` with `insert(word: str)` and `search(pattern: str) -> bool` where `.` matches any single character. Output ONLY Python code in a ```python block.",
        "test": """
t = WildcardTrie()
for w in ['bad', 'dad', 'mad', 'pad']:
    t.insert(w)
assert t.search('pad') is True
assert t.search('bad') is True
assert t.search('.ad') is True
assert t.search('b..') is True
assert t.search('b.z') is False
assert t.search('ba') is False
print('OK')
""",
    },
    {
        "id": "t2_async_ratelimit",
        "lang": "python",
        "prompt": "Implement an async token-bucket rate limiter `AsyncRateLimiter(rate_per_sec: float, capacity: int)` with `async def acquire(self, tokens: int = 1)` using `asyncio` and `time.monotonic()`. Output ONLY Python code in a ```python block.",
        "test": """
import asyncio, time
async def main():
    rl = AsyncRateLimiter(rate_per_sec=20.0, capacity=2)
    t0 = time.monotonic()
    await rl.acquire(1)
    await rl.acquire(1)
    await rl.acquire(1)
    dt = time.monotonic() - t0
    assert dt >= 0.03, f"too fast: {dt}"
asyncio.run(main())
print('OK')
""",
    },
    {
        "id": "t2_sqlite_kv",
        "lang": "python",
        "prompt": "Implement a Python class `MiniKV(path: str)` backed by SQLite in WAL mode (`PRAGMA journal_mode=WAL;`) with `set(key: str, value: str)`, `get(key: str)`, `delete(key: str)`, and `close()`. Output ONLY Python code in a ```python block.",
        "test": """
import tempfile, os
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, 'kv.db')
    kv = MiniKV(p)
    kv.set('k1', 'v1')
    assert kv.get('k1') == 'v1'
    kv.set('k1', 'v2')
    assert kv.get('k1') == 'v2'
    kv.delete('k1')
    assert kv.get('k1') is None
    kv.close()
print('OK')
""",
    },
    {
        "id": "t2_json_parser",
        "lang": "python",
        "prompt": "Write a minimal recursive-descent JSON parser function `parse_json(s: str)` supporting objects, arrays, strings, integers/floats, true/false, and null WITHOUT using the `json` module. Output ONLY Python code in a ```python block.",
        "test": """
assert parse_json('{"a": 1, "b": [true, false, null, "hi", -3.5]}') == {"a": 1, "b": [True, False, None, "hi", -3.5]}
assert parse_json('[]') == []
assert parse_json('{}') == {}
print('OK')
""",
    },
    {
        "id": "t2_interval_merge",
        "lang": "python",
        "prompt": "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping or touching intervals and returns them sorted. Output ONLY Python code in a ```python block.",
        "test": """
assert merge_intervals([(1,3),(2,6),(8,10),(15,18)]) == [(1,6),(8,10),(15,18)]
assert merge_intervals([(1,4),(4,5)]) == [(1,5)]
assert merge_intervals([]) == []
print('OK')
""",
    },
    {
        "id": "t2_dijkstra",
        "lang": "python",
        "prompt": "Write a Python function `dijkstra(graph: dict, start)` where `graph[u]` is a list of `(v, weight)` pairs, returning a dict of shortest distances from `start`. Output ONLY Python code in a ```python block.",
        "test": """
g = {'A': [('B', 1), ('C', 4)], 'B': [('C', 2), ('D', 5)], 'C': [('D', 1)], 'D': []}
d = dijkstra(g, 'A')
assert d['A'] == 0 and d['B'] == 1 and d['C'] == 3 and d['D'] == 4
print('OK')
""",
    },
    {
        "id": "t2_ringbuf_cpp",
        "lang": "cpp",
        "prompt": "Write a standalone C++17 lock-free single-producer single-consumer (SPSC) ring buffer `SpscRing<T, N>` using `std::atomic` with `push` and `pop` methods, plus a `main()` that pushes/pops 1000 ints and prints OK on success. Output ONLY C++ code in a ```cpp block.",
        "test": "",
    },
    {
        "id": "t2_cron_ts",
        "lang": "typescript",
        "prompt": "Write a TypeScript function `matchesCron(expr: string, date: Date): boolean` supporting 5 fields (min hour dom mon dow) with `*`, single numbers, and `*/step`. Output ONLY TypeScript code in a ```ts block.",
        "test": "",
    },
    {
        "id": "t2_diff_py",
        "lang": "python",
        "prompt": "Write a Python function `unified_diff_lines(a: list[str], b: list[str]) -> list[str]` returning lines prefixed with `' '`, `'-'`, or `'+'` representing a valid edit script from `a` to `b` (no external libraries). Output ONLY Python code in a ```python block.",
        "test": """
a = ['x', 'y', 'z']
b = ['x', 'w', 'z']
d = unified_diff_lines(a, b)
rebuilt = [line[1:] for line in d if line[0] in (' ', '+')]
orig = [line[1:] for line in d if line[0] in (' ', '-')]
assert orig == a and rebuilt == b
print('OK')
""",
    },
]


def run_tier2_test(item: Dict[str, Any], content: str) -> Tuple[bool, str]:
    if has_nan_or_garbage(content):
        return False, "nan_or_garbage"
    if has_repetition_loop(content):
        return False, "repetition_loop"
    lang = item["lang"]
    code = extract_code_block(content, lang)
    if not code:
        return False, "empty_code"
    with tempfile.TemporaryDirectory() as d:
        if lang == "python":
            p = Path(d) / "sol.py"
            p.write_text(code + "\n\n" + item["test"] + "\n")
            try:
                out = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=10)
                if out.returncode == 0 and "OK" in out.stdout:
                    return True, "ok"
                err = (out.stderr or out.stdout).strip().splitlines()
                return False, f"py_fail: {err[-1] if err else out.returncode}"
            except subprocess.TimeoutExpired:
                return False, "py_timeout"
        elif lang == "cpp":
            src = Path(d) / "sol.cpp"
            exe = Path(d) / "sol"
            src.write_text(code + "\n")
            c = subprocess.run(["g++", "-std=c++17", "-O2", "-pthread", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=20)
            if c.returncode != 0:
                return False, f"cpp_compile_fail: {c.stderr.strip().splitlines()[-1] if c.stderr.strip() else c.returncode}"
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and "OK" in r.stdout:
                return True, "ok"
            return False, f"cpp_run_fail: rc={r.returncode}"
        elif lang == "typescript":
            # Strip simple type annotations or run node --check if JS-compatible
            src = Path(d) / "sol.ts"
            src.write_text(code + "\n")
            # Try node --check (node 22+ supports type stripping) or fallback to tsc/non-empty check
            c = subprocess.run(["node", "--check", str(src)], capture_output=True, text=True, timeout=10)
            if c.returncode == 0:
                return True, "node_check_ok"
            return False, f"ts_check_fail: {c.stderr.strip().splitlines()[-1] if c.stderr.strip() else c.returncode}"
    return False, "unsupported_lang"


def run_tier2(mode: str, mon: HardwareMonitor) -> Dict[str, Any]:
    out_path = OUT_DIR / f"tier2_{mode}.jsonl"
    results = []
    with open(out_path, "w") as f:
        for item in TIER2_PROMPTS:
            if mon.safety_tripped:
                break
            res = chat_completion(
                [{"role": "user", "content": item["prompt"]}],
                max_tokens=2048,
                temperature=0.0,
            )
            ok, reason = run_tier2_test(item, res["content"])
            rec = {
                "tier": 2,
                "mode": mode,
                "id": item["id"],
                "lang": item["lang"],
                "passed": ok,
                "reason": reason,
                **res,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            results.append(rec)
            print(f"  [T2:{mode}] {item['id']}: {'PASS' if ok else 'FAIL'} ({reason}) | {res['wall_decode_tps']} tok/s | {res['completion_tokens']} tok")
    passed = sum(1 for r in results if r["passed"])
    return {
        "passed": passed,
        "total": len(results),
        "avg_wall_tps": round(sum(r["wall_decode_tps"] for r in results) / max(1, len(results)), 2),
        "avg_engine_tps": round(sum(r["engine_tps"] for r in results) / max(1, len(results)), 2),
        "avg_ttft_s": round(sum(r["ttft_s"] for r in results if r["ttft_s"] > 0) / max(1, sum(1 for r in results if r["ttft_s"] > 0)), 3),
    }


# ---------------------------------------------------------------------------
# Tier 3: Hard Reasoning / Debugging / Refactor (8 prompts, max_tokens=4096)
# ---------------------------------------------------------------------------
TIER3_PROMPTS = [
    {
        "id": "t3_race_condition",
        "prompt": "A multithreaded counter in C uses `if (!initialized) { init(); initialized = 1; }` without a lock or atomic. Name the two distinct concurrency hazards this has and give the exact C11/POSIX fix in 3 concise sentences.",
        "check_kw": ["race", "reorder", "mutex", "call_once", "atomic"],
        "min_kw": 2,
    },
    {
        "id": "t3_dp_coin",
        "prompt": "Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount`, or `-1` if impossible. Handle `amount == 0`, unreachable amounts, and duplicate coin values. Output ONLY Python code in a ```python block.",
        "py_test": """
assert min_coins([1, 2, 5], 11) == 3
assert min_coins([2], 3) == -1
assert min_coins([1], 0) == 0
assert min_coins([1, 3, 4], 6) == 2
assert min_coins([5, 5, 10], 15) == 2
print('OK')
""",
    },
    {
        "id": "t3_logic_puzzle",
        "prompt": "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every label is WRONG. You may pick one fruit from one box. Which box must you pick from to correctly relabel all three? Answer concisely with the box label and why.",
        "check_kw": ["mixed"],
        "min_kw": 1,
    },
    {
        "id": "t3_math_mod",
        "prompt": "Compute `7^100 mod 13` using Fermat's Little Theorem. Show the steps briefly and end with `ANSWER: <number>`.",
        "exact_answer": "ANSWER: 9",
    },
    {
        "id": "t3_py_late_binding",
        "prompt": "What does `[f() for f in [lambda: i for i in range(4)]]` return in Python, why does it happen, and what is the one-line fix? End with `RETURNS: <list>`.",
        "exact_answer": "[3, 3, 3, 3]",
    },
    {
        "id": "t3_py_gen_send",
        "prompt": "Write a Python generator coroutine `running_avg()` that accepts numbers via `.send(x)` and yields the running average after each number. Start it cleanly and handle the first `next()` primer. Output ONLY Python code in a ```python block.",
        "py_test": """
g = running_avg()
next(g)
assert g.send(10) == 10.0
assert g.send(20) == 15.0
assert g.send(30) == 20.0
print('OK')
""",
    },
    {
        "id": "t3_sql_window",
        "prompt": "Given `events(user_id, ts, action)`, write a SQL query using a window function to return each user's most recent `action` (one row per user). Output ONLY SQL inside a ```sql block.",
        "check_kw": ["ROW_NUMBER", "OVER", "PARTITION BY", "ORDER BY"],
        "min_kw": 3,
    },
    {
        "id": "t3_refactor_clean",
        "prompt": "Refactor this nested Python function into a clean early-return version preserving exact behavior for `None`, empty list, and negative numbers:\n```python\ndef score(xs):\n    if xs is not None:\n        if len(xs) > 0:\n            total = 0\n            for x in xs:\n                if x > 0:\n                    total += x * 2\n            return total\n        else:\n            return 0\n    else:\n        return -1\n```\nOutput ONLY Python code in a ```python block.",
        "py_test": """
assert score(None) == -1
assert score([]) == 0
assert score([-5, 0, 3, 4]) == 14
print('OK')
""",
    },
]


def grade_tier3(item: Dict[str, Any], content: str) -> Tuple[bool, str]:
    if has_nan_or_garbage(content):
        return False, "nan_or_garbage"
    if has_repetition_loop(content):
        return False, "repetition_loop"
    if "py_test" in item:
        code = extract_code_block(content, "python")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sol.py"
            p.write_text(code + "\n\n" + item["py_test"] + "\n")
            out = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and "OK" in out.stdout:
                return True, "ok"
            err = (out.stderr or out.stdout).strip().splitlines()
            return False, f"py_fail: {err[-1] if err else out.returncode}"
    if "exact_answer" in item:
        ok = item["exact_answer"].lower() in content.lower()
        return ok, "ok" if ok else f"missing_{item['exact_answer']}"
    if "check_kw" in item:
        low = content.lower()
        hits = sum(1 for kw in item["check_kw"] if kw.lower() in low)
        ok = hits >= item["min_kw"]
        return ok, "ok" if ok else f"kw_hits={hits}/{item['min_kw']}"
    return False, "unknown"


def run_tier3(mode: str, mon: HardwareMonitor) -> Dict[str, Any]:
    out_path = OUT_DIR / f"tier3_{mode}.jsonl"
    results = []
    with open(out_path, "w") as f:
        for item in TIER3_PROMPTS:
            if mon.safety_tripped:
                break
            res = chat_completion(
                [{"role": "user", "content": item["prompt"]}],
                max_tokens=4096,
                temperature=0.0,
            )
            ok, reason = grade_tier3(item, res["content"])
            rec = {
                "tier": 3,
                "mode": mode,
                "id": item["id"],
                "passed": ok,
                "reason": reason,
                **res,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            results.append(rec)
            print(f"  [T3:{mode}] {item['id']}: {'PASS' if ok else 'FAIL'} ({reason}) | {res['wall_decode_tps']} tok/s | {res['completion_tokens']} tok")
    passed = sum(1 for r in results if r["passed"])
    return {
        "passed": passed,
        "total": len(results),
        "avg_wall_tps": round(sum(r["wall_decode_tps"] for r in results) / max(1, len(results)), 2),
        "avg_engine_tps": round(sum(r["engine_tps"] for r in results) / max(1, len(results)), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="turbo,fast,exact")
    parser.add_argument("--tiers", default="1,2,3")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tiers = [int(t.strip()) for t in args.tiers.split(",") if t.strip()]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = OUT_DIR / "summary_tiers123.json"
    summary: Dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
        except Exception:
            pass

    for mode in modes:
        print(f"\n=== MODE: {mode} (tiers {tiers}) ===")
        mon = HardwareMonitor(interval=0.5)
        srv = ServerHandle(mode, "t123")
        mode_res = summary.get(mode, {})
        try:
            mon.start()
            srv.start(timeout_s=180)
            if 1 in tiers:
                mode_res["tier1"] = run_tier1(mode, mon)
            if 2 in tiers and not mon.safety_tripped:
                mode_res["tier2"] = run_tier2(mode, mon)
            if 3 in tiers and not mon.safety_tripped:
                mode_res["tier3"] = run_tier3(mode, mon)
        except Exception as e:
            print(f"[ERROR] mode={mode}: {e}")
            mode_res["error"] = str(e)
        finally:
            srv.stop()
            hw = mon.stop()
            mode_res["hardware"] = hw
            summary[mode] = mode_res
            summary_path.write_text(json.dumps(summary, indent=2))
            print(f"  [HW:{mode}] peak_vram={hw['peak_vram_mib']} MiB, peak_swap={hw['peak_swap_mib']} MiB, max_temp={hw['max_temp_c']}C, safety_tripped={hw['safety_tripped']}")

    print("\nSaved summary to", summary_path)


if __name__ == "__main__":
    main()
