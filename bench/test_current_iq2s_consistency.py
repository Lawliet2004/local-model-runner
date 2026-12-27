#!/usr/bin/env python3
"""
Thorough evaluation of the CURRENT production model (GSQ-RCO-IQ2_S on Strata 131K exact):
  1. Multi-generation consistency (3x greedy temp=0 + 3x sampled temp=0.6 across coding/reasoning tasks)
  2. Code retry quality (up to 3 attempts feeding real execution tracebacks back on failure + 3 forced bug-retry tasks)
  3. Prefill & Decode speed profile across prompt lengths (60, 1K, 4K, 12K, 32K) + warm TTFT + gen-length curve
Uses HardwareMonitor with hard 3750 MiB VRAM safety ceiling.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "strata_peak_campaign"))
from campaign_lib import (
    BASE_URL,
    HardwareMonitor,
    StrataServer,
    build_config,
    extract_code_block,
    parse_strata_log,
    run_python_check,
)
import urllib.request

OUT_DIR = ROOT / "bench" / "current_iq2s_audit"
LOG_DIR = OUT_DIR / "logs"
PEAK_CFG = ROOT / "configs" / "strata_iq2s_131k_peak.json"


def chat_call(
    messages: List[Dict[str, str]],
    max_tokens: int = 1536,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 42,
    timeout: int = 600,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    finish_reason = None
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    error = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                try:
                    ev = json.loads(data_s)
                except Exception:
                    continue
                if "usage" in ev and ev["usage"]:
                    usage = ev["usage"]
                if "timings" in ev and ev["timings"]:
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if choices:
                    ch = choices[0]
                    delta = ch.get("delta") or {}
                    c = delta.get("content")
                    r = delta.get("reasoning_content")
                    if (c or r) and first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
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
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    return {
        "content": content,
        "reasoning": reasoning,
        "content_sha16": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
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


CONSISTENCY_TASKS = [
    {
        "id": "code_lru",
        "kind": "code",
        "max_tokens": 2048,
        "prompt": "Write a Python class `LRUCache(capacity: int)` with `get(key) -> int` (returns -1 if missing) and `put(key, value)` in O(1) time. Handle capacity=0 gracefully. Output only Python code in a ```python block.",
        "test": """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(4, 40)
assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40
c.put(3, 300)
assert c.get(3) == 300
c0 = LRUCache(0)
c0.put(1, 1)
assert c0.get(1) == -1
""",
    },
    {
        "id": "code_toposort",
        "kind": "code",
        "max_tokens": 2048,
        "prompt": "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` using Kahn's algorithm for nodes 0..n-1. Break ties in ascending node order using a min-heap. Return [] if there is a cycle. Output only Python code in a ```python block.",
        "test": """
assert topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]) == [0,1,2,3]
assert topo_sort(4, [(0,2),(0,1),(2,3),(1,3)]) == [0,1,2,3]
assert topo_sort(3, [(0,1),(1,2),(2,0)]) == []
assert topo_sort(3, []) == [0, 1, 2]
assert topo_sort(0, []) == []
""",
    },
    {
        "id": "code_dijkstra",
        "kind": "code",
        "max_tokens": 2048,
        "prompt": "Write a Python function `shortest_paths(n: int, edges: list[tuple[int,int,int]], src: int) -> list[int]` returning minimum distance from `src` to each node `0..n-1` with non-negative weights, or -1 if unreachable. Output only Python code in a ```python block.",
        "test": """
assert shortest_paths(5, [(0,1,2),(0,2,5),(1,2,1),(1,3,4),(2,3,1)], 0) == [0, 2, 3, 4, -1]
assert shortest_paths(3, [], 1) == [-1, 0, -1]
assert shortest_paths(4, [(0,1,0),(1,2,0),(2,3,0)], 0) == [0, 0, 0, 0]
""",
    },
    {
        "id": "code_expr_eval",
        "kind": "code",
        "max_tokens": 2048,
        "prompt": "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with +, -, *, / (truncating division toward zero). Output only Python code in a ```python block.",
        "test": """
assert eval_rpn(["2","1","+","3","*"]) == 9
assert eval_rpn(["4","13","5","/","+"]) == 6
assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
assert eval_rpn(["-7","2","/"]) == -3
assert eval_rpn(["7","-2","/"]) == -3
""",
    },
    {
        "id": "code_regex_ipv4",
        "kind": "exact_regex",
        "max_tokens": 1536,
        "prompt": "Write ONLY a Python regex pattern (inside backticks) that matches a strict IPv4 address with octets 0-255 and no leading zeros (except single '0').",
        "test": "",
    },
    {
        "id": "reason_mod_math",
        "kind": "exact_int",
        "max_tokens": 2048,
        "prompt": "Compute (17^5 + 23^3) mod 97. Reply with only the final integer on the last line.",
        "expected": str((pow(17, 5) + pow(23, 3)) % 97),
    },
]

RETRY_TASKS = [
    {
        "id": "retry_lru_ttl",
        "max_tokens": 2560,
        "prompt": (
            "Write a Python class `TTLCache(capacity: int, clock=time.monotonic)` with:\n"
            "- `set(key, value, ttl: float)`: stores value expiring at `clock() + ttl`. If `ttl <= 0`, delete key if present and do not store. If at capacity of non-expired keys, evict expired entries first, then LRU.\n"
            "- `get(key, default=None)`: returns value if present and not expired (`now < expiry`), refreshing LRU recency. Otherwise removes it and returns `default`.\n"
            "Handle `capacity <= 0`. Output only Python code in a ```python block."
        ),
        "test": """
t = [100.0]
clk = lambda: t[0]
c = TTLCache(2, clock=clk)
c.set("a", 1, 10)
c.set("b", 2, 20)
t[0] = 105.0
assert c.get("a") == 1  # refreshes a
t[0] = 110.0  # a now expired (set at 100+10)
c.set("c", 3, 15)  # should evict expired 'a', NOT 'b'
assert c.get("b") == 2 and c.get("c") == 3 and c.get("a") is None
t[0] = 111.0
c.set("d", 4, 5)  # evicts LRU ('c', since 'b' was just read)
assert c.get("c") is None and c.get("b") == 2 and c.get("d") == 4
c.set("b", 2, 0)  # ttl <= 0 removes
assert c.get("b") is None
c.set("e", 5, 10); c.set("f", 6, 10)
t[0] = 121.0
assert c.get("e") is None and c.get("d") is None
c0 = TTLCache(0, clock=clk)
c0.set("x", 1, 100)
assert c0.get("x") is None
""",
    },
    {
        "id": "retry_json_subset",
        "max_tokens": 3072,
        "prompt": (
            "Write a Python function `parse_json(s: str)` implementing a strict recursive-descent JSON parser "
            "WITHOUT importing `json` or using `eval`/`ast.literal_eval`. Support objects, arrays, strings (with \\\", \\\\, \\n, \\t, \\/), "
            "integers, floats (including negative and scientific notation), booleans, null. Raise ValueError on invalid JSON including trailing garbage or trailing commas. "
            "Output only Python code in a ```python block."
        ),
        "test": """
assert parse_json('{"a": [1, -2.5, 3e2, true, false, null], "b": "hi\\n\\"ok\\""}') == {"a": [1, -2.5, 300.0, True, False, None], "b": 'hi\n"ok"'}
assert parse_json('  {}  ') == {}
assert parse_json('[]') == []
assert parse_json('"a\\\\b\\tc\\/d"') == 'a\\b\tc/d'
for bad in ['{"a": 1,}', '[1, 2,]', '{"a": 1} extra', '01', 'tru', '"unterminated', '']:
    try:
        parse_json(bad)
        raise AssertionError(f"Should have failed: {bad!r}")
    except ValueError:
        pass
""",
    },
    {
        "id": "retry_fix_merge_bug",
        "max_tokens": 2048,
        "prompt": (
            "The following Python function fails the unit test below. Fix ALL bugs and output only the corrected Python code in a ```python block.\n\n"
            "```python\n"
            "def merge_k_sorted(lists):\n"
            "    import heapq\n"
            "    h = []\n"
            "    for i, lst in enumerate(lists):\n"
            "        if lst:\n"
            "            heapq.heappush(h, (lst[0], i, 0))\n"
            "    out = []\n"
            "    while h:\n"
            "        val, i, j = heapq.heappop(h)\n"
            "        out.append(val)\n"
            "        if j + 1 < len(lists[i]) - 1:\n"
            "            heapq.heappush(h, (lists[i][j + 1], i, j + 1))\n"
            "    return out\n"
            "```\n\n"
            "Also note: elements can be `(key, payload)` tuples where `payload` is a non-comparable dict, so keep tie-breaking safe! "
            "Write `merge_k_sorted(lists, key=lambda x: x)` supporting a custom key function and non-comparable payloads."
        ),
        "test": """
assert merge_k_sorted([[1, 4, 5], [1, 3, 4], [2, 6]]) == [1, 1, 2, 3, 4, 4, 5, 6]
assert merge_k_sorted([[], [1], []]) == [1]
assert merge_k_sorted([]) == []
items = [[(1, {"id": "a"}), (3, {"id": "b"})], [(1, {"id": "c"}), (2, {"id": "d"})]]
res = merge_k_sorted(items, key=lambda x: x[0])
assert [x[0] for x in res] == [1, 1, 2, 3]
assert {x[1]["id"] for x in res[:2]} == {"a", "c"}
""",
    },
    {
        "id": "retry_weighted_intervals",
        "max_tokens": 2560,
        "prompt": (
            "Write a Python function `max_weight_schedule(intervals: list[tuple[int, int, int]]) -> int` where each tuple is `(start, end, weight)`. "
            "Select a subset of non-overlapping intervals (`prev_end <= next_start` is allowed) maximizing total weight in O(n log n) time using DP + binary search. "
            "Handle empty input, zero/negative weights (skip negative-weight intervals), and duplicate end times. Output only Python code in a ```python block."
        ),
        "test": """
assert max_weight_schedule([(1,3,5),(2,5,6),(4,6,5),(6,7,4),(5,8,11),(7,9,2)]) == 17
assert max_weight_schedule([]) == 0
assert max_weight_schedule([(1,2,-5),(3,4,-1)]) == 0
assert max_weight_schedule([(0,5,10),(0,5,12),(5,10,8)]) == 20
assert max_weight_schedule([(1,2,3),(2,3,4),(3,4,5)]) == 12
""",
    },
]

FORCED_BUG_RETRIES = [
    {
        "id": "forced_retry_dijkstra_stale",
        "max_tokens": 2048,
        "buggy_code": """import heapq
def min_cost_path(n, edges, src, dst):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [10**9] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (dist[v], v))
    return dist[dst] if dist[dst] < 10**9 else -1
""",
        "test": """
assert min_cost_path(3, [(0,1,10**12),(1,2,10**12)], 0, 2) == 2*10**12
assert min_cost_path(4, [(0,1,2),(1,2,3),(0,2,10),(2,3,1)], 0, 3) == 6
assert min_cost_path(2, [(0,1,5)], 1, 0) == -1
assert min_cost_path(1, [], 0, 0) == 0
""",
    },
    {
        "id": "forced_retry_ringbuf",
        "max_tokens": 2048,
        "buggy_code": """class RingBuffer:
    def __init__(self, cap):
        self.cap = cap
        self.buf = [None] * cap
        self.head = 0
        self.tail = 0
        self.full = False

    def push(self, x):
        self.buf[self.tail] = x
        self.tail = (self.tail + 1) % self.cap
        if self.full:
            self.head = (self.head + 1) % self.cap
        if self.tail == self.head:
            self.full = True

    def pop(self):
        if self.head == self.tail and not self.full:
            raise IndexError("empty")
        x = self.buf[self.head]
        self.head = (self.head + 1) % self.cap
        return x

    def __len__(self):
        if self.full:
            return self.cap
        return (self.tail - self.head) % self.cap
""",
        "test": """
rb = RingBuffer(3)
assert len(rb) == 0
rb.push(1); rb.push(2); rb.push(3)
assert len(rb) == 3
assert rb.pop() == 1
assert len(rb) == 2
rb.push(4); rb.push(5)
assert len(rb) == 3
assert [rb.pop(), rb.pop(), rb.pop()] == [3, 4, 5]
assert len(rb) == 0
try:
    rb.pop()
    raise AssertionError("expected IndexError")
except IndexError:
    pass
""",
    },
]


def grade_consistency_task(task: Dict[str, Any], content: str) -> Tuple[bool, str]:
    k = task["kind"]
    if k == "code":
        code = extract_code_block(content, "python")
        return run_python_check(code, task["test"])
    elif k == "exact_int":
        nums = re.findall(r"-?\d+", content.strip())
        got = nums[-1] if nums else ""
        return (got == task["expected"], f"got={got} expected={task['expected']}")
    elif k == "exact_regex":
        m = re.search(r"`([^`]+)`", content)
        pat = m.group(1) if m else content.strip()
        try:
            r = re.compile(f"^{pat}$")
            assert r.match("192.168.1.1") and r.match("0.0.0.0") and r.match("255.255.255.255")
            assert not r.match("256.0.0.1") and not r.match("1.2.3")
            assert not r.match("01.2.3.4") and not r.match("1.00.3.4")
            return True, "ok"
        except Exception as e:
            return False, f"regex_fail: {e} pat={pat!r}"
    return False, "unknown"


def make_filler_prompt(target_words: int, needle: str, prompt_end: str) -> str:
    para = (
        "The telemetry subsystem records latency percentiles, queue depths, PCIe DMA burst timings, "
        "DRAM row-buffer hit rates, NVMe queue saturation, thermal headroom, and kernel scheduling jitter "
        "across concurrent inference workers. Each shard maintains an immutable ring log rotated every hour. "
    )
    words = para.split()
    reps = max(1, (target_words // len(words)) + 1)
    chunks = [f"[LOG-{i:04d}] " + para for i in range(reps)]
    mid = len(chunks) // 2
    chunks.insert(mid, f"\n[IMPORTANT AUDIT RECORD] The verification code is {needle}.\n")
    text = "\n".join(chunks)
    # Trim loosely by words
    all_w = text.split(" ")
    if len(all_w) > target_words + 60:
        # keep middle needle intact by trimming end
        text = text[: int(len(text) * (target_words / len(all_w)))]
        if needle not in text:
            text += f"\n[IMPORTANT AUDIT RECORD] The verification code is {needle}.\n"
    return text + "\n\n" + prompt_end


def run_suite(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = build_config(
        PEAK_CFG,
        reasoning_budget_tokens=1536,
        enable_profiling=True,
    )
    mon = HardwareMonitor(interval=0.5)
    srv = StrataServer("current_iq2s_audit", cfg, mode=args.mode, tail_skip=0, prior=0.0, log_dir=LOG_DIR)
    report: Dict[str, Any] = {
        "mode": args.mode,
        "config": str(PEAK_CFG),
        "consistency": [],
        "retries": [],
        "forced_retries": [],
        "speed_profile": [],
        "gen_length_curve": [],
        "error": None,
    }
    try:
        mon.start()
        t_start = srv.start(timeout_s=180)
        mon.pgid = srv.pgid
        report["startup_s"] = round(t_start, 2)
        print(f"[audit] Current IQ2_S Strata ({args.mode}) ready in {t_start:.1f}s", flush=True)

        # Warmup
        _ = chat_call([{"role": "user", "content": "Say OK."}], max_tokens=16, temperature=0.0)

        # ------------------------------------------------------------------
        # 1. MULTI-GENERATION CONSISTENCY
        # ------------------------------------------------------------------
        print("\n=== 1. MULTI-GENERATION CONSISTENCY (3x greedy + 3x sampled) ===", flush=True)
        for task in CONSISTENCY_TASKS:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            greedy_runs = []
            for rep, seed in enumerate([1, 2, 3]):
                res = chat_call(
                    [{"role": "user", "content": task["prompt"]}],
                    max_tokens=task["max_tokens"],
                    temperature=0.0,
                    seed=seed,
                )
                ok, detail = (False, f"err:{res['error']}") if res["error"] else grade_consistency_task(task, res["content"])
                greedy_runs.append({
                    "rep": rep, "seed": seed, "passed": ok, "detail": detail,
                    "sha": res["content_sha16"], "finish": res["finish_reason"],
                    "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"],
                    "eng_tps": res["engine_tps"], "ttft_s": res["ttft_s"],
                })
            sampled_runs = []
            for rep, seed in enumerate([101, 202, 303]):
                res = chat_call(
                    [{"role": "user", "content": task["prompt"]}],
                    max_tokens=task["max_tokens"],
                    temperature=0.6,
                    top_p=0.95,
                    seed=seed,
                )
                ok, detail = (False, f"err:{res['error']}") if res["error"] else grade_consistency_task(task, res["content"])
                sampled_runs.append({
                    "rep": rep, "seed": seed, "passed": ok, "detail": detail,
                    "sha": res["content_sha16"], "finish": res["finish_reason"],
                    "comp_tok": res["completion_tokens"], "wall_tps": res["wall_decode_tps"],
                    "eng_tps": res["engine_tps"], "ttft_s": res["ttft_s"],
                })
            g_pass = sum(r["passed"] for r in greedy_runs)
            s_pass = sum(r["passed"] for r in sampled_runs)
            g_uniq = len({r["sha"] for r in greedy_runs})
            s_uniq = len({r["sha"] for r in sampled_runs})
            rec = {
                "id": task["id"],
                "greedy_pass": f"{g_pass}/3",
                "greedy_unique_outputs": g_uniq,
                "sampled_pass": f"{s_pass}/3",
                "sampled_unique_outputs": s_uniq,
                "greedy_runs": greedy_runs,
                "sampled_runs": sampled_runs,
            }
            report["consistency"].append(rec)
            print(
                f"  [{task['id']:16s}] greedy={g_pass}/3 (uniq={g_uniq}) | sampled={s_pass}/3 (uniq={s_uniq}) "
                f"| g_tok={[r['comp_tok'] for r in greedy_runs]} s_tok={[r['comp_tok'] for r in sampled_runs]}",
                flush=True,
            )

        # ------------------------------------------------------------------
        # 2A. ITERATIVE CODE RETRIES (up to 3 attempts on hard tasks)
        # ------------------------------------------------------------------
        print("\n=== 2A. CODE RETRY QUALITY (up to 3 attempts with real stderr) ===", flush=True)
        for task in RETRY_TASKS:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            msgs = [{"role": "user", "content": task["prompt"]}]
            attempts = []
            for att in range(1, 4):
                res = chat_call(msgs, max_tokens=task["max_tokens"], temperature=0.0 if att == 1 else 0.2, seed=42 + att)
                code = extract_code_block(res["content"], "python")
                ok, detail = (False, f"err:{res['error']}") if res["error"] else run_python_check(code, task["test"])
                attempts.append({
                    "attempt": att, "passed": ok, "detail": detail,
                    "finish": res["finish_reason"], "comp_tok": res["completion_tokens"],
                    "wall_tps": res["wall_decode_tps"], "ttft_s": res["ttft_s"],
                })
                if ok:
                    break
                msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
                msgs.append({
                    "role": "user",
                    "content": (
                        f"Your code failed the unit test with this error:\n```\n{detail}\n```\n"
                        "Fix the bug and output ONLY the complete corrected Python code in a ```python block."
                    ),
                })
            report["retries"].append({"id": task["id"], "attempts": attempts, "final_passed": attempts[-1]["passed"]})
            summary_str = " -> ".join(f"a{a['attempt']}:{'PASS' if a['passed'] else 'FAIL'}({a['comp_tok']}t,{a['wall_tps']}t/s)" for a in attempts)
            print(f"  [{task['id']:24s}] {summary_str}", flush=True)

        # ------------------------------------------------------------------
        # 2B. FORCED BUG-FIX RETRIES (measure actual traceback repair rate)
        # ------------------------------------------------------------------
        print("\n=== 2B. FORCED BUG-FIX RETRIES ===", flush=True)
        for task in FORCED_BUG_RETRIES:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            init_ok, init_err = run_python_check(task["buggy_code"], task["test"])
            msgs = [
                {"role": "user", "content": f"Fix all bugs in this Python code so it passes the tests. Output only the corrected Python code in a ```python block.\n```python\n{task['buggy_code']}\n```\nFailure output:\n```\n{init_err}\n```"}
            ]
            attempts = []
            for att in range(1, 3):
                res = chat_call(msgs, max_tokens=task["max_tokens"], temperature=0.0 if att == 1 else 0.2, seed=70 + att)
                code = extract_code_block(res["content"], "python")
                ok, detail = (False, f"err:{res['error']}") if res["error"] else run_python_check(code, task["test"])
                attempts.append({
                    "attempt": att, "passed": ok, "detail": detail,
                    "finish": res["finish_reason"], "comp_tok": res["completion_tokens"],
                    "wall_tps": res["wall_decode_tps"], "ttft_s": res["ttft_s"],
                })
                if ok:
                    break
                msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
                msgs.append({"role": "user", "content": f"Still failing:\n```\n{detail}\n```\nOutput ONLY the complete fixed Python code in a ```python block."})
            report["forced_retries"].append({"id": task["id"], "initial_ok": init_ok, "attempts": attempts, "final_passed": attempts[-1]["passed"]})
            summary_str = " -> ".join(f"fix{a['attempt']}:{'PASS' if a['passed'] else 'FAIL'}({a['comp_tok']}t,{a['wall_tps']}t/s)" for a in attempts)
            print(f"  [{task['id']:24s}] init_err={init_err[:40]!r} | {summary_str}", flush=True)

        # ------------------------------------------------------------------
        # 3. PREFILL & DECODE SPEED PROFILE
        # ------------------------------------------------------------------
        print("\n=== 3. PREFILL & DECODE SPEED PROFILE ===", flush=True)
        for label, target_words, gen_max in [
            ("short_60", 0, 256),
            ("med_1k", 750, 512),
            ("ctx_4k", 3000, 512),
            ("ctx_12k", 9000, 512),
            ("ctx_32k", 24000, 256),
        ]:
            if mon.safety_tripped:
                raise RuntimeError(f"SAFETY_ABORT: {mon.trip_reason}")
            needle = f"SIGMA-{label.upper()}-7429"
            if target_words == 0:
                prompt = "Write a clear technical explanation of how a B+ tree differs from an LSM tree for SSD storage, covering read amplification, write amplification, and space amplification."
            else:
                prompt = make_filler_prompt(
                    target_words,
                    needle,
                    f"First state the exact verification code found in the audit record above. Then explain in detail how SSD-backed MoE inference balances PCIe bandwidth, DRAM bandwidth, and VRAM hot-expert caching.",
                )
            msgs = [{"role": "user", "content": prompt}]
            res = chat_call(msgs, max_tokens=gen_max, temperature=0.0, seed=1)
            recalled = (needle in (res["content"] + res["reasoning"])) if target_words > 0 else True
            row = {
                "label": label,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "prefill_tps": res["prefill_tps"],
                "ttft_s": res["ttft_s"],
                "wall_decode_tps": res["wall_decode_tps"],
                "engine_tps": res["engine_tps"],
                "needle_recalled": recalled,
                "error": res["error"],
            }
            report["speed_profile"].append(row)
            print(
                f"  [{label:9s}] p_tok={row['prompt_tokens']:6d} | prefill={row['prefill_tps']:6.1f} t/s (TTFT {row['ttft_s']:6.2f}s) "
                f"| decode={row['wall_decode_tps']:5.2f} wall / {row['engine_tps']:5.2f} eng t/s | recall={recalled}",
                flush=True,
            )
            # Warm 2nd turn check for 4k and 12k
            if label in ("ctx_4k", "ctx_12k"):
                msgs2 = msgs + [
                    {"role": "assistant", "content": res["content"][:200] or f"The code is {needle}."},
                    {"role": "user", "content": "Repeat only the verification code and list 3 concise tuning knobs."},
                ]
                res2 = chat_call(msgs2, max_tokens=256, temperature=0.0, seed=2)
                wrow = {
                    "label": f"{label}_warm",
                    "prompt_tokens": res2["prompt_tokens"],
                    "completion_tokens": res2["completion_tokens"],
                    "prefill_tps": res2["prefill_tps"],
                    "ttft_s": res2["ttft_s"],
                    "wall_decode_tps": res2["wall_decode_tps"],
                    "engine_tps": res2["engine_tps"],
                    "needle_recalled": needle in (res2["content"] + res2["reasoning"]),
                    "error": res2["error"],
                }
                report["speed_profile"].append(wrow)
                print(
                    f"  [{wrow['label']:9s}] p_tok={wrow['prompt_tokens']:6d} | prefill={wrow['prefill_tps']:6.1f} t/s (TTFT {wrow['ttft_s']:6.2f}s) "
                    f"| decode={wrow['wall_decode_tps']:5.2f} wall / {wrow['engine_tps']:5.2f} eng t/s | recall={wrow['needle_recalled']}",
                    flush=True,
                )

        # Decode length stability (128, 512, 1024 tokens)
        print("\n=== 4. DECODE LENGTH STABILITY ===", flush=True)
        long_prompt = "Write a detailed, well-structured engineering guide to implementing a lock-free SPSC ring buffer in C++20 with acquire/release atomics, cache-line padding, and benchmarks."
        for gmax in [128, 512, 1024]:
            res = chat_call([{"role": "user", "content": long_prompt}], max_tokens=gmax, temperature=0.0, seed=9)
            grow = {
                "gen_max": gmax,
                "completion_tokens": res["completion_tokens"],
                "wall_decode_tps": res["wall_decode_tps"],
                "engine_tps": res["engine_tps"],
                "ttft_s": res["ttft_s"],
                "decode_s": res["decode_s"],
            }
            report["gen_length_curve"].append(grow)
            print(f"  [gen={gmax:4d}] actual={grow['completion_tokens']:4d} | wall={grow['wall_decode_tps']:5.2f} / eng={grow['engine_tps']:5.2f} t/s | decode_s={grow['decode_s']:5.2f}s", flush=True)

    except Exception as e:
        report["error"] = str(e)
        print(f"[audit] ERROR: {e}", flush=True)
    finally:
        srv.stop()
        report["hw"] = mon.stop()
        report["log_stats"] = parse_strata_log(srv.engine_log_path if srv.engine_log_path.exists() else srv.log_path)
        out_path = OUT_DIR / f"report_{args.mode}.json"
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\n[audit] Saved {out_path}", flush=True)
        print(f"[audit] HW: {report['hw']}", flush=True)
        ls = report["log_stats"]
        print(f"[audit] Log stats: hit={ls.get('expert_hit_pct_mean')}% pcie={ls.get('pcie_pct_mean')}% mtp={ls.get('mtp_accept_pct')}% slots={ls.get('vram_slots')}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="exact")
    run_suite(ap.parse_args())
