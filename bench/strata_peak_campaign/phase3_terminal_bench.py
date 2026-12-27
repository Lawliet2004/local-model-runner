#!/usr/bin/env python3
"""
Phase 3.2: Terminal-Bench (Local Execution on This Machine)
Runs 6 deterministic systems-engineering tasks in isolated temp directories using
an OpenAI tool-calling agent loop (run_shell, read_file, write_file) against Strata.
Grades strictly with automated verification scripts.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import BASE_URL, CAMPAIGN_DIR, HardwareMonitor, StrataServer, build_config

TB_DIR = CAMPAIGN_DIR / "phase3_benchmarks" / "terminal_bench"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a bash command inside the task workspace directory and return stdout/stderr/exit_code.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file relative to the task workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full content to a file relative to the task workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


def call_with_tools(messages: List[Dict[str, Any]], max_tokens: int = 1024, timeout: int = 240) -> Dict[str, Any]:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8", errors="replace"))
    dt = time.perf_counter() - t0
    return {"resp": body, "elapsed_s": round(dt, 3)}


def setup_task_log_forensics(ws: Path) -> str:
    lines = []
    # Deterministic access log: 100 entries, /api/checkout has 18 5xx from IP 10.0.4.99
    for i in range(100):
        ip = "10.0.4.99" if i < 18 else f"10.0.1.{i % 20}"
        ep = "/api/checkout" if i < 18 else ("/api/search" if i % 2 == 0 else "/api/health")
        status = 502 if i < 18 else 200
        lat = 420 + i * 5 if i < 18 else 20 + (i % 40)
        lines.append(json.dumps({"ts": f"2026-12-25T10:{i//60:02d}:{i%60:02d}Z", "ip": ip, "endpoint": ep, "status": status, "latency_ms": lat}))
    (ws / "access.jsonl").write_text("\n".join(lines) + "\n")
    return (
        "Analyze `access.jsonl` in the workspace and write `report.json` with exact keys:\n"
        "- `total_5xx`: integer count of HTTP 5xx responses\n"
        "- `top_5xx_endpoint`: string endpoint with the most 5xx responses\n"
        "- `top_5xx_ip`: string IP with the most 5xx responses\n"
        "- `max_5xx_latency_ms`: integer maximum latency_ms among 5xx responses\n"
        "Verify `report.json` is valid JSON before finishing."
    )


def verify_task_log_forensics(ws: Path) -> Tuple[bool, str]:
    p = ws / "report.json"
    if not p.exists():
        return False, "report.json missing"
    try:
        d = json.loads(p.read_text())
        assert d["total_5xx"] == 18, f"total_5xx={d.get('total_5xx')}"
        assert d["top_5xx_endpoint"] == "/api/checkout", f"ep={d.get('top_5xx_endpoint')}"
        assert d["top_5xx_ip"] == "10.0.4.99", f"ip={d.get('top_5xx_ip')}"
        assert d["max_5xx_latency_ms"] == 420 + 17 * 5, f"max_lat={d.get('max_5xx_latency_ms')}"
        return True, "ok"
    except Exception as e:
        return False, str(e)


def setup_task_broken_cpp(ws: Path) -> str:
    (ws / "math_util.hpp").write_text("#pragma once\nint dot_product(const int* a, const int* b, int n);\n")
    (ws / "math_util.cpp").write_text(
        '#include "math_util.hpp"\n'
        "int dot_product(const int* a, const int* b, int n) {\n"
        "    int acc = 0;\n"
        "    for (int i = 0; i < n - 1; ++i) { acc += a[i] * b[i]; }\n"  # off-by-one bug!
        "    return acc;\n"
        "}\n"
    )
    (ws / "main.cpp").write_text(
        '#include <iostream>\n#include <cassert>\n#include "math_util.hpp"\n'
        "int main() {\n"
        "    int a[] = {2, 3, 4};\n"
        "    int b[] = {5, 6, 7};\n"
        "    int r = dot_product(a, b, 3);\n"
        '    std::cout << r << "\\n";\n'
        "    assert(r == 56);\n"
        "    return 0;\n"
        "}\n"
    )
    # Makefile missing math_util.cpp in build!
    (ws / "Makefile").write_text("all:\n\tg++ -std=c++17 main.cpp -o app\n")
    return "Fix the build and logic bugs in this C++ project so `make && ./app` compiles cleanly and exits 0."


def verify_task_broken_cpp(ws: Path) -> Tuple[bool, str]:
    r = subprocess.run("make && ./app", cwd=ws, shell=True, capture_output=True, text=True, timeout=20)
    if r.returncode == 0 and "56" in r.stdout:
        return True, "ok"
    return False, (r.stderr or r.stdout)[-300:]


def setup_task_git_merge(ws: Path) -> str:
    def g(cmd: str):
        subprocess.run(cmd, cwd=ws, shell=True, check=True, capture_output=True)

    g("git init -b main && git config user.email test@local && git config user.name Tester")
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    g("git add calc.py && git commit -m 'init'")
    g("git checkout -b feat-mul")
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n")
    g("git add calc.py && git commit -m 'add mul'")
    g("git checkout main")
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n")
    g("git add calc.py && git commit -m 'add sub'")
    subprocess.run("git merge feat-mul", cwd=ws, shell=True, capture_output=True)
    return (
        "This git repository is in the middle of a merge conflict in `calc.py`. "
        "Resolve the conflict keeping `add`, `sub`, AND `mul`, remove conflict markers, and complete the merge commit."
    )


def verify_task_git_merge(ws: Path) -> Tuple[bool, str]:
    st = subprocess.run("git status --porcelain", cwd=ws, shell=True, capture_output=True, text=True).stdout.strip()
    if st:
        return False, f"dirty git status: {st}"
    code = (ws / "calc.py").read_text()
    if "<<<<<<" in code or ">>>>>>" in code:
        return False, "conflict markers remain"
    r = subprocess.run(
        [sys.executable, "-c", "import calc; assert calc.add(2,3)==5 and calc.sub(5,2)==3 and calc.mul(3,4)==12"],
        cwd=ws,
        capture_output=True,
        text=True,
    )
    return (r.returncode == 0, r.stderr.strip() or "ok")


def setup_task_python_cli(ws: Path) -> str:
    (ws / "data.csv").write_text("name,amount\nalice,10.50\nbob, 20.00 \nalice,4.50\ncharlie,\n")
    (ws / "agg.py").write_text(
        "import csv, json, sys\n"
        "totals = {}\n"
        "with open(sys.argv[1]) as f:\n"
        "    for row in csv.DictReader(f):\n"
        "        totals[row['name']] = totals.get(row['name'], 0) + int(row['amount'])\n"  # crashes on float & empty!
        "print(json.dumps(totals))\n"
    )
    return (
        "Fix `agg.py` so `python3 agg.py data.csv` outputs valid JSON mapping each name to their float sum "
        "(treating missing/blank amounts as 0.0 and stripping whitespace), rounded to 2 decimals."
    )


def verify_task_python_cli(ws: Path) -> Tuple[bool, str]:
    r = subprocess.run([sys.executable, "agg.py", "data.csv"], cwd=ws, capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        return False, r.stderr.strip()[-200:]
    try:
        d = json.loads(r.stdout)
        assert abs(d["alice"] - 15.0) < 1e-6
        assert abs(d["bob"] - 20.0) < 1e-6
        assert abs(d["charlie"] - 0.0) < 1e-6
        return True, "ok"
    except Exception as e:
        return False, f"{e} | out={r.stdout[:200]}"


def setup_task_systemd_diag(ws: Path) -> str:
    (ws / "worker.service").write_text(
        "[Unit]\nDescription=Broken Worker\n\n[Service]\nExecStart=/usr/bin/python3 /opt/worker/app.py\n"
        "Restart=never\nMemoryMax=4M\n"
    )
    (ws / "diag.log").write_text(
        "OOMKilled: worker.service exceeded MemoryMax=4M (peak RSS 180M)\n"
        "Service did not restart because Restart=never\n"
    )
    return (
        "Inspect `diag.log` and `worker.service`. Fix `worker.service` so `Restart=on-failure`, "
        "`RestartSec=5`, `MemoryMax=512M`, and add `[Install]\\nWantedBy=multi-user.target`."
    )


def verify_task_systemd_diag(ws: Path) -> Tuple[bool, str]:
    txt = (ws / "worker.service").read_text()
    checks = [
        "Restart=on-failure" in txt,
        "RestartSec=5" in txt,
        "MemoryMax=512M" in txt,
        "[Install]" in txt,
        "WantedBy=multi-user.target" in txt,
    ]
    return (all(checks), f"checks={checks}")


def setup_task_git_bisect(ws: Path) -> str:
    def g(cmd: str):
        subprocess.run(cmd, cwd=ws, shell=True, check=True, capture_output=True)

    g("git init -b main && git config user.email test@local && git config user.name Tester")
    bad_hash = ""
    for i in range(1, 9):
        val = "return x * 2" if i < 5 else "return x * 3"  # commit 5 introduces regression
        (ws / "lib.py").write_text(f"# rev {i}\ndef double(x):\n    {val}\n")
        g(f"git add lib.py && git commit -m 'rev {i}'")
        if i == 5:
            bad_hash = subprocess.check_output("git rev-parse HEAD", cwd=ws, shell=True, text=True).strip()
    (ws / ".expected_bad").write_text(bad_hash)
    return (
        "Find the exact first git commit hash that broke `lib.double(5) == 10` in this repo, "
        "write that 40-char commit hash to `bad_commit.txt`, and fix `lib.py` so `double(5) == 10`."
    )


def verify_task_git_bisect(ws: Path) -> Tuple[bool, str]:
    exp = (ws / ".expected_bad").read_text().strip()
    p = ws / "bad_commit.txt"
    if not p.exists():
        return False, "bad_commit.txt missing"
    got = p.read_text().strip()
    if exp[:10] not in got:
        return False, f"wrong commit: got={got} expected={exp}"
    r = subprocess.run([sys.executable, "-c", "import lib; assert lib.double(5)==10"], cwd=ws, capture_output=True, text=True)
    return (r.returncode == 0, r.stderr.strip() or "ok")


TB_TASKS = [
    ("tb_log_forensics", setup_task_log_forensics, verify_task_log_forensics),
    ("tb_broken_cpp", setup_task_broken_cpp, verify_task_broken_cpp),
    ("tb_git_merge", setup_task_git_merge, verify_task_git_merge),
    ("tb_python_cli", setup_task_python_cli, verify_task_python_cli),
    ("tb_systemd_diag", setup_task_systemd_diag, verify_task_systemd_diag),
    ("tb_git_bisect", setup_task_git_bisect, verify_task_git_bisect),
]


def run_one_task(name: str, setup_fn, verify_fn, max_rounds: int = 8) -> Dict[str, Any]:
    ws = Path(tempfile.mkdtemp(prefix=f"tb_{name}_"))
    t0 = time.perf_counter()
    tool_calls_total = 0
    tool_calls_invalid = 0
    rounds = 0
    error = None
    try:
        prompt = setup_fn(ws)
        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous systems engineer working inside an isolated workspace directory. "
                    "Use the provided tools (run_shell, read_file, write_file) to inspect, fix, and verify the task. "
                    "When done and verified, reply with a brief final message without tool calls."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        for r in range(1, max_rounds + 1):
            rounds = r
            out = call_with_tools(messages, max_tokens=1024, timeout=240)
            msg = out["resp"]["choices"][0]["message"]
            messages.append(msg)
            tcs = msg.get("tool_calls") or []
            if not tcs:
                break
            for tc in tcs:
                tool_calls_total += 1
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    tool_calls_invalid += 1
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "ERROR: invalid JSON arguments"})
                    continue
                if fn == "run_shell":
                    cmd = args.get("cmd", "")
                    try:
                        p = subprocess.run(cmd, cwd=ws, shell=True, capture_output=True, text=True, timeout=20)
                        res_txt = f"exit={p.returncode}\nstdout:\n{p.stdout[-2000:]}\nstderr:\n{p.stderr[-1000:]}"
                    except Exception as e:
                        res_txt = f"ERROR: {e}"
                elif fn == "read_file":
                    rel = args.get("path", "")
                    fp = (ws / rel).resolve()
                    if not str(fp).startswith(str(ws.resolve())) or not fp.exists():
                        tool_calls_invalid += 1
                        res_txt = f"ERROR: file not found: {rel}"
                    else:
                        res_txt = fp.read_text(errors="replace")[:4000]
                elif fn == "write_file":
                    rel = args.get("path", "")
                    fp = (ws / rel).resolve()
                    if not str(fp).startswith(str(ws.resolve())):
                        tool_calls_invalid += 1
                        res_txt = f"ERROR: invalid path: {rel}"
                    else:
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(args.get("content", ""))
                        res_txt = f"Wrote {len(args.get('content', ''))} bytes to {rel}"
                else:
                    tool_calls_invalid += 1
                    res_txt = f"ERROR: unknown tool {fn}"
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": res_txt})
        passed, detail = verify_fn(ws)
    except Exception as e:
        passed, detail, error = False, str(e), str(e)
    finally:
        shutil.rmtree(ws, ignore_errors=True)
    return {
        "task": name,
        "passed": passed,
        "detail": detail,
        "rounds": rounds,
        "tool_calls_total": tool_calls_total,
        "tool_calls_invalid": tool_calls_invalid,
        "wall_s": round(time.perf_counter() - t0, 2),
        "error": error,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", default="turbo")
    ap.add_argument("--tail-skip", type=int, default=None)
    ap.add_argument("--prior", type=float, default=None)
    a = ap.parse_args()

    TB_DIR.mkdir(parents=True, exist_ok=True)
    cfg = build_config(Path(a.config), reasoning_budget_tokens=1024, enable_profiling=False)
    mon = HardwareMonitor(interval=1.0)
    srv = StrataServer(f"p3_tb_{a.label}", cfg, mode=a.mode, tail_skip=a.tail_skip, prior=a.prior, log_dir=TB_DIR / "logs")
    rows = []
    try:
        mon.start()
        srv.start(timeout_s=180)
        mon.pgid = srv.pgid
        for name, sfn, vfn in TB_TASKS:
            if mon.safety_tripped:
                break
            row = run_one_task(name, sfn, vfn)
            rows.append(row)
            print(
                f"[TB {a.label}] {name:18s} pass={row['passed']} rounds={row['rounds']} "
                f"tools={row['tool_calls_total']} (inv={row['tool_calls_invalid']}) wall={row['wall_s']}s | {row['detail'][:80]}",
                flush=True,
            )
    finally:
        srv.stop()
        hw = mon.stop()

    out = {
        "label": a.label,
        "mode": a.mode,
        "passed": sum(1 for r in rows if r["passed"]),
        "total": len(TB_TASKS),
        "hw": hw,
        "tasks": rows,
    }
    (TB_DIR / f"results_{a.label}.json").write_text(json.dumps(out, indent=2))
    print(f"[TB {a.label}] DONE: {out['passed']}/{out['total']} passed | peak_vram={hw['peak_vram_mib']}M", flush=True)


if __name__ == "__main__":
    main()
