#!/usr/bin/env python3
"""Score routing policies by time per solved task instead of tok/s.

  bench/task_suite.py --self-test                     check all 30 graders, no model needed
  bench/task_suite.py --policies exact,auto           run against the server on port 8081

Every policy runs each task back to back on the same server, so RAM tier and drift are shared.
Agent commands run in bubblewrap: no network, and only the task folder is writable.
"""
import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_defs import T

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "bench" / "tmp" / "tasks"  # on disk: /tmp is RAM-backed here
EXACT = {"moe_tail_skip": 0, "moe_tail_skip_ssd": False}
SSD_FAST = {"moe_tail_skip": 3, "moe_tail_skip_ssd": True}
SYSTEM = ("You are an engineer working in the current directory. Use the tools to inspect, change and verify. "
          "When the task is done and verified, reply with one short sentence and no tool call.")


def tool(name, desc, **props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}}}


TOOLS = [tool("run_shell", "Run a bash command in the workspace.", cmd="the command"),
         tool("write_file", "Write a whole file.", path="path relative to the workspace", content="full file contents")]


def sandbox(ws: Path, argv, timeout=30):
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", str(Path.home()),
           "--bind", str(ws), "/tmp/ws", "--chdir", "/tmp/ws", "--unshare-net", "--unshare-pid", "--die-with-parent",
           "--setenv", "HOME", "/tmp", "--setenv", "PYTHONDONTWRITEBYTECODE", "1", *argv]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout}s"


def prepare(t) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    ws = Path(tempfile.mkdtemp(prefix=f"{t.name}_", dir=WORK))
    write(ws, t.files)
    if t.setup:
        rc, out, err = sandbox(ws, ["bash", "-c", t.setup])
        if rc:
            raise RuntimeError(f"{t.name} setup failed: {out}{err}")
    return ws


def write(ws: Path, files):
    for name, text in files.items():
        if name != "$":
            (ws / name).parent.mkdir(parents=True, exist_ok=True)
            (ws / name).write_text(text)


def grade(t, ws: Path):
    rc, out, err = sandbox(ws, ["python3", "-c", "import sys; sys.path.insert(0, '.')\n" + t.check])
    return rc == 0, (err or out).strip()[-200:]


def gear(policy: str, turn: int, risky: bool):
    """Same rule as selectRoutingGear in pi-extensions/persistent-thinking/core.ts."""
    if policy == "exact":
        return EXACT
    if policy == "ssd-fast":
        return SSD_FAST
    return EXACT if turn == 0 or risky else SSD_FAST


def chat(url, messages, extra, max_tokens):
    body = {"model": "qwen4-35b-a3b", "messages": messages, "tools": TOOLS, "temperature": 0,
            "max_tokens": max_tokens, "reasoning_budget_tokens": 1024, **extra}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def run_task(t, policy, url, max_rounds, budget_s):
    ws = prepare(t)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t.prompt}]
    t0, tokens, rounds, risky, bad_calls, error = time.time(), 0, 0, False, 0, ""
    try:
        while rounds < max_rounds and time.time() - t0 < budget_s:
            r = chat(url, msgs, gear(policy, rounds, risky), 3072)
            rounds += 1
            tokens += (r.get("usage") or {}).get("completion_tokens", 0)
            m = r["choices"][0]["message"]
            msgs.append(m)
            calls = m.get("tool_calls") or []
            if not calls:
                break
            for c in calls:
                try:
                    args = json.loads(c["function"]["arguments"])
                    if c["function"]["name"] == "run_shell":
                        rc, out, err = sandbox(ws, ["bash", "-c", args["cmd"]])
                        risky = rc != 0
                        text = f"exit={rc}\n{out[-3000:]}\n{err[-1500:]}"
                    else:
                        p = (ws / args["path"]).resolve()
                        if not p.is_relative_to(ws.resolve()):
                            raise ValueError("path is outside the workspace")
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(args["content"])
                        risky, text = True, "written"  # stay exact until a command succeeds
                except Exception as e:
                    bad_calls, risky, text = bad_calls + 1, True, f"ERROR: {e}"
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": text})
        wall = time.time() - t0
        ok, detail = grade(t, ws)
    except Exception as e:
        wall, ok, detail, error = time.time() - t0, False, "", repr(e)
    finally:
        shutil.rmtree(ws, ignore_errors=True)
    return {"task": t.name, "kind": t.kind, "policy": policy, "passed": ok, "wall_s": round(wall, 1), "rounds": rounds,
            "tokens": tokens, "bad_calls": bad_calls, "detail": "" if ok else detail, "error": error}


def summarize(rows, policies):
    out = {}
    for p in policies:
        mine = [r for r in rows if r["policy"] == p]
        solved, wall = sum(r["passed"] for r in mine), sum(r["wall_s"] for r in mine)
        out[p] = {"solved": solved, "runs": len(mine), "wall_s": round(wall, 1), "s_per_solved": round(wall / solved, 1) if solved else None,
                  "tokens": sum(r["tokens"] for r in mine), "rounds": sum(r["rounds"] for r in mine)}
    base = {(r["task"], r["rep"]): r for r in rows if r["policy"] == policies[0]}
    for p in policies[1:]:
        both = [(base[r["task"], r["rep"]], r) for r in rows if r["policy"] == p and (r["task"], r["rep"]) in base]
        logs = [math.log(b["wall_s"] / a["wall_s"]) for a, b in both if a["passed"] and b["passed"]]
        out[p]["lost"] = sorted({a["task"] for a, b in both if a["passed"] and not b["passed"]})
        out[p]["gained"] = sorted({a["task"] for a, b in both if b["passed"] and not a["passed"]})
        if len(logs) >= 5:
            half = 2.0 * statistics.stdev(logs) / math.sqrt(len(logs))
            mid = statistics.mean(logs)
            out[p][f"time_vs_{policies[0]}"] = [round(math.exp(x), 3) for x in (mid - half, mid, mid + half)]
    return out


def check_grader(t):
    ws = prepare(t)
    try:
        before, _ = grade(t, ws)
        write(ws, t.solution)
        if "$" in t.solution:
            sandbox(ws, ["bash", "-c", t.solution["$"]])
        after, detail = grade(t, ws)
    finally:
        shutil.rmtree(ws, ignore_errors=True)
    return None if after and not before else f"BAD {t.name}: passes unsolved={before}, passes solved={after} {detail}"


def self_test() -> int:
    with ThreadPoolExecutor(4) as pool:
        bad = [m for m in pool.map(check_grader, T) if m]
    print("\n".join([*bad, f"{len(T) - len(bad)}/{len(T)} graders reject the start state and accept the reference solution"]))
    return len(bad)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--policies", default="exact,auto")
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--budget-s", type=float, default=420)
    ap.add_argument("--only", help="comma-separated task names")
    ap.add_argument("--out", type=Path, default=ROOT / "bench" / "task_suite_results.json")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    policies = a.policies.split(",")
    if not set(policies) <= {"exact", "ssd-fast", "auto"}:
        ap.error("policies are exact, ssd-fast and auto")
    tasks = [t for t in T if not a.only or t.name in a.only.split(",")]
    rows = []
    for rep in range(a.reps):
        for i, t in enumerate(tasks):
            for p in (policies if (i + rep) % 2 == 0 else policies[::-1]):
                r = {**run_task(t, p, a.url, a.rounds, a.budget_s), "rep": rep}
                rows.append(r)
                print(f"{t.name:18} {p:9} {'pass' if r['passed'] else 'FAIL'} {r['wall_s']:6.1f}s {r['rounds']:2} rounds {r['tokens']:5} tok {r['error'] or r['detail'][-90:]!r}", flush=True)
                a.out.write_text(json.dumps({"summary": summarize(rows, policies), "rows": rows}, indent=2))
    print(json.dumps(summarize(rows, policies), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
