#!/usr/bin/env python3
"""
Phase 3.1: Pi Coding Agent Harness Benchmark
Runs 3 real multi-file coding tasks through the installed pi-coding-agent CLI
against our local Strata server (127.0.0.1:8081), measuring completion rate,
wall time, prompt-cache hits, and deterministic pytest/unittest verification.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import CAMPAIGN_DIR, ROOT, HardwareMonitor, StrataServer, build_config, parse_strata_log

PI_DIR = CAMPAIGN_DIR / "phase3_benchmarks" / "pi_agent"
PI_CLI = Path.home() / ".local/lib/node_modules/@earendil-works/pi-coding-agent/dist/cli.js"
SKILL_PATH = ROOT / "skills" / "qwen-iterate" / "SKILL.md"


def setup_pi_bugfix(ws: Path) -> str:
    (ws / "store.py").write_text(
        "class Inventory:\n"
        "    def __init__(self):\n"
        "        self.items = {}\n"
        "    def add(self, sku: str, qty: int):\n"
        "        if qty <= 0:\n"
        "            raise ValueError('qty must be positive')\n"
        "        self.items[sku] = self.items.get(sku, 0) + qty\n"
        "    def reserve(self, sku: str, qty: int) -> bool:\n"
        "        if self.items.get(sku, 0) > qty:\n"  # BUG: should be >=
        "            self.items[sku] -= qty\n"
        "            return True\n"
        "        return False\n"
    )
    (ws / "pricing.py").write_text(
        "def apply_discount(price: float, pct: float) -> float:\n"
        "    if pct < 0 or pct > 100:\n"
        "        raise ValueError('bad pct')\n"
        "    return round(price * (1.0 - pct / 10.0), 2)\n"  # BUG: /10.0 instead of /100.0
    )
    (ws / "test_app.py").write_text(
        "import unittest\n"
        "from store import Inventory\n"
        "from pricing import apply_discount\n\n"
        "class TestApp(unittest.TestCase):\n"
        "    def test_exact_reserve(self):\n"
        "        inv = Inventory()\n"
        "        inv.add('A', 5)\n"
        "        self.assertTrue(inv.reserve('A', 5))\n"
        "        self.assertEqual(inv.items['A'], 0)\n"
        "    def test_discount(self):\n"
        "        self.assertEqual(apply_discount(200.0, 15.0), 170.0)\n"
        "        self.assertEqual(apply_discount(100.0, 0.0), 100.0)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )
    return "Run `python3 -m unittest test_app.py`, fix the bugs in `store.py` and `pricing.py` without modifying `test_app.py`, and confirm all tests pass."


def verify_pi_bugfix(ws: Path) -> Tuple[bool, str]:
    r = subprocess.run([sys.executable, "-m", "unittest", "test_app.py"], cwd=ws, capture_output=True, text=True, timeout=15)
    return (r.returncode == 0, (r.stderr or r.stdout).strip()[-250:])


def setup_pi_feature(ws: Path) -> str:
    (ws / "ratelimit.py").write_text(
        "class RateLimiter:\n"
        "    def __init__(self, max_calls: int, window_s: float):\n"
        "        self.max_calls = max_calls\n"
        "        self.window_s = window_s\n"
        "        self.calls = {}\n"
        "    def allow(self, key: str, now: float) -> bool:\n"
        "        raise NotImplementedError\n"
    )
    return (
        "Implement sliding-window `RateLimiter.allow(key, now)` in `ratelimit.py` (evicting timestamps <= now - window_s, "
        "allowing if len < max_calls) and write `test_ratelimit.py` using `unittest` covering burst limit, window expiry, "
        "and per-key isolation. Run the tests and confirm they pass."
    )


def verify_pi_feature(ws: Path) -> Tuple[bool, str]:
    check = (
        "from ratelimit import RateLimiter\n"
        "rl = RateLimiter(2, 10.0)\n"
        "assert rl.allow('u1', 0.0) is True\n"
        "assert rl.allow('u1', 5.0) is True\n"
        "assert rl.allow('u1', 9.0) is False\n"
        "assert rl.allow('u2', 9.0) is True\n"
        "assert rl.allow('u1', 10.1) is True\n"
    )
    r = subprocess.run([sys.executable, "-c", check], cwd=ws, capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        return False, f"behavior fail: {r.stderr.strip()[-200:]}"
    if not (ws / "test_ratelimit.py").exists():
        return False, "test_ratelimit.py not created"
    r2 = subprocess.run([sys.executable, "-m", "unittest", "test_ratelimit.py"], cwd=ws, capture_output=True, text=True, timeout=15)
    return (r2.returncode == 0, "ok" if r2.returncode == 0 else r2.stderr.strip()[-200:])


def setup_pi_refactor(ws: Path) -> str:
    (ws / "legacy.py").write_text(
        "def process_orders(orders):\n"
        "    res = []\n"
        "    for o in orders:\n"
        "        if o['status'] == 'paid':\n"
        "            tot = 0\n"
        "            for it in o['items']:\n"
        "                tot += it['price'] * it['qty']\n"
        "            if tot >= 100:\n"
        "                tot = tot * 0.9\n"
        "            res.append({'id': o['id'], 'total': round(tot, 2)})\n"
        "    return res\n"
    )
    (ws / "test_legacy.py").write_text(
        "import unittest\nfrom legacy import process_orders\n"
        "class T(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        orders = [\n"
        "            {'id': 1, 'status': 'paid', 'items': [{'price': 50, 'qty': 2}]},\n"
        "            {'id': 2, 'status': 'pending', 'items': [{'price': 10, 'qty': 1}]},\n"
        "            {'id': 3, 'status': 'paid', 'items': [{'price': 20, 'qty': 2}]},\n"
        "        ]\n"
        "        self.assertEqual(process_orders(orders), [{'id': 1, 'total': 90.0}, {'id': 3, 'total': 40.0}])\n"
        "if __name__ == '__main__': unittest.main()\n"
    )
    return (
        "Refactor `legacy.py` into clean helper functions (`compute_subtotal`, `apply_bulk_discount`, `process_orders`) "
        "with type hints while keeping `process_orders` 100% backwards compatible, then run `python3 -m unittest test_legacy.py` to verify."
    )


def verify_pi_refactor(ws: Path) -> Tuple[bool, str]:
    txt = (ws / "legacy.py").read_text()
    for fn in ("compute_subtotal", "apply_bulk_discount", "process_orders"):
        if f"def {fn}" not in txt:
            return False, f"missing helper {fn}"
    r = subprocess.run([sys.executable, "-m", "unittest", "test_legacy.py"], cwd=ws, capture_output=True, text=True, timeout=15)
    return (r.returncode == 0, "ok" if r.returncode == 0 else r.stderr.strip()[-200:])


PI_TASKS = [
    ("pi_bugfix", setup_pi_bugfix, verify_pi_bugfix),
    ("pi_feature", setup_pi_feature, verify_pi_feature),
    ("pi_refactor", setup_pi_refactor, verify_pi_refactor),
]


def run_pi_task(name: str, setup_fn, verify_fn, out_log: Path) -> Dict[str, Any]:
    ws = Path(tempfile.mkdtemp(prefix=f"pi_{name}_"))
    t0 = time.perf_counter()
    rc = -1
    error = None
    try:
        prompt = setup_fn(ws)
        cmd = [
            "node",
            str(PI_CLI),
            "-ne",
            "--provider",
            "local-qwen4",
            "--model",
            "qwen4-35b-a3b",
            "--append-system-prompt",
            str(SKILL_PATH) if SKILL_PATH.exists() else "Be concise and verify with tests.",
            "--append-system-prompt",
            "Limit work to 6 rounds.",
            "-p",
            prompt,
        ]
        env = os.environ.copy()
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        p = subprocess.run(cmd, cwd=ws, env=env, capture_output=True, text=True, timeout=360)
        rc = p.returncode
        out_log.write_text(f"=== STDOUT ===\n{p.stdout}\n=== STDERR ===\n{p.stderr}\n")
        passed, detail = verify_fn(ws)
    except Exception as e:
        passed, detail, error = False, str(e), str(e)
    finally:
        shutil.rmtree(ws, ignore_errors=True)
    return {
        "task": name,
        "passed": passed,
        "detail": detail,
        "rc": rc,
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

    PI_DIR.mkdir(parents=True, exist_ok=True)
    (PI_DIR / "logs").mkdir(exist_ok=True)
    cfg = build_config(Path(a.config), reasoning_budget_tokens=1024, enable_profiling=False)
    mon = HardwareMonitor(interval=1.0)
    srv = StrataServer(f"p3_pi_{a.label}", cfg, mode=a.mode, tail_skip=a.tail_skip, prior=a.prior, log_dir=PI_DIR / "logs")
    rows = []
    try:
        mon.start()
        srv.start(timeout_s=180)
        mon.pgid = srv.pgid
        for name, sfn, vfn in PI_TASKS:
            if mon.safety_tripped:
                break
            row = run_pi_task(name, sfn, vfn, PI_DIR / "logs" / f"pi_{a.label}_{name}.log")
            rows.append(row)
            print(f"[PI {a.label}] {name:14s} pass={row['passed']} wall={row['wall_s']}s | {row['detail'][:80]}", flush=True)
    finally:
        srv.stop()
        hw = mon.stop()

    log_stats = parse_strata_log(srv.log_path)
    out = {
        "label": a.label,
        "mode": a.mode,
        "passed": sum(1 for r in rows if r["passed"]),
        "total": len(PI_TASKS),
        "hw": hw,
        "log_stats": log_stats,
        "tasks": rows,
    }
    (PI_DIR / f"results_{a.label}.json").write_text(json.dumps(out, indent=2))
    print(f"[PI {a.label}] DONE: {out['passed']}/{out['total']} passed | peak_vram={hw['peak_vram_mib']}M", flush=True)


if __name__ == "__main__":
    main()
