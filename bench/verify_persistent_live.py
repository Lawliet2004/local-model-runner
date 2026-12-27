#!/usr/bin/env python3
"""
M7: Live end-to-end verification of Persistent Thinking Mode + upgraded Strata 131K exact
(STRATA_PREFILL_LAYER_MAJOR=1, STRATA_PREFILL_LM_MARGIN_MIB=32, STRATA_RAM_ADAPT=4, /slots/0)
on a real multi-file Python codebase via Pi (`pi -p --persist yolo --verify ...`).
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "bench" / "qwen4_opt_campaign" / "m7_live_persistent"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REAL_PI = "/home/papan/.local/lib/node_modules/@earendil-works/pi-coding-agent/dist/cli.js"

# Import server helpers from ab_harness
import sys
sys.path.insert(0, str(ROOT / "bench"))
from ab_harness import VramWatchdog, kill_servers, wait_health, query_gpu


def create_repo(repo_dir: Path):
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "app" / "__init__.py").write_text("")
    (repo_dir / "app" / "pricing.py").write_text(
        '''"""Pricing rules with tiered discounts."""

def apply_discount(subtotal_cents: int, tier: str) -> int:
    if subtotal_cents < 0:
        raise ValueError("subtotal_cents must be non-negative")
    rates = {"standard": 0, "silver": 10, "gold": 20}
    if tier not in rates:
        raise ValueError(f"Unknown tier: {tier}")
    # BUG 1: integer division truncates discount inconsistently and subtracts wrong percentage for gold
    pct = rates[tier]
    if tier == "gold":
        pct = 15  # planted bug: should be 20
    discount = (subtotal_cents * pct) // 100
    return subtotal_cents - discount
'''
    )
    (repo_dir / "app" / "cart.py").write_text(
        '''"""Shopping cart ledger."""
from dataclasses import dataclass
from typing import Dict
from app.pricing import apply_discount

@dataclass
class LineItem:
    sku: str
    unit_cents: int
    qty: int

class Cart:
    def __init__(self, tier: str = "standard"):
        self.tier = tier
        self.items: Dict[str, LineItem] = {}

    def add(self, sku: str, unit_cents: int, qty: int = 1) -> None:
        if qty <= 0:
            raise ValueError("qty must be positive")
        if sku in self.items:
            # BUG 2: overwrites qty instead of accumulating!
            self.items[sku] = LineItem(sku, unit_cents, qty)
        else:
            self.items[sku] = LineItem(sku, unit_cents, qty)

    def subtotal_cents(self) -> int:
        return sum(it.unit_cents * it.qty for it in self.items.values())

    def total_cents(self) -> int:
        return apply_discount(self.subtotal_cents(), self.tier)
'''
    )
    (repo_dir / "tests" / "test_cart.py").write_text(
        '''import unittest
from app.cart import Cart

class TestCart(unittest.TestCase):
    def test_accumulate_same_sku(self):
        c = Cart("standard")
        c.add("WIDGET", 500, 2)
        c.add("WIDGET", 500, 3)
        self.assertEqual(c.subtotal_cents(), 2500)
        self.assertEqual(c.total_cents(), 2500)

    def test_gold_discount_20_percent(self):
        c = Cart("gold")
        c.add("PRO", 1000, 2)
        self.assertEqual(c.total_cents(), 1600)

if __name__ == "__main__":
    unittest.main()
'''
    )


def main():
    kill_servers()
    repo_dir = Path(tempfile.mkdtemp(prefix="pi-real-repo-"))
    cache_root = Path.home() / ".cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    slot_dir = Path(tempfile.mkdtemp(prefix="pi-strata-slots-", dir=str(cache_root)))
    state_dir = Path(tempfile.mkdtemp(prefix="pi-persist-state-"))
    create_repo(repo_dir)

    server_log = OUT_DIR / "strata_server.log"
    env_srv = os.environ.copy()
    env_srv["PROFILE"] = "131k"
    env_srv["MODE"] = "exact"
    env_srv["PORT"] = "8081"
    env_srv["SLOT_SAVE_PATH"] = str(slot_dir)

    wd = VramWatchdog()
    wd.start()
    log_f = open(server_log, "w")
    srv = subprocess.Popen(
        ["bash", str(ROOT / "scripts" / "launch_strata.sh")],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env_srv,
        start_new_session=True,
    )

    report = {"repo": str(repo_dir), "slot_dir": str(slot_dir), "runs": []}
    try:
        if not wait_health(120.0):
            raise RuntimeError(f"Strata failed to start; check {server_log}")

        env_pi = os.environ.copy()
        env_pi["SLOT_SAVE_PATH"] = str(slot_dir)
        env_pi["PI_PERSISTENT_STATE_DIR"] = str(state_dir)
        env_pi["PI_PERSIST_MODE"] = "yolo"

        # Run 1 (Cold prefix): fix both planted bugs across app/cart.py and app/pricing.py
        t0 = time.perf_counter()
        p1 = subprocess.run(
            [
                "node", REAL_PI,
                "--provider", "local-qwen4",
                "--model", "qwen4-35b-a3b",
                "--thinking", "off",
                "--persist", "yolo",
                "--verify", "python3 -m unittest discover -s tests -v",
                "-p",
                "Run the unit tests in this repo, fix all failing bugs in app/cart.py and app/pricing.py, verify all tests pass, and summarize your fixes.",
            ],
            cwd=str(repo_dir),
            env=env_pi,
            capture_output=True,
            text=True,
            timeout=420,
        )
        t1 = time.perf_counter()
        test1 = subprocess.run(
            ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        slots_after_r1 = sorted([p.name for p in slot_dir.glob("*.bin")])
        report["runs"].append({
            "name": "run1_cold_bugfix",
            "wall_s": round(t1 - t0, 2),
            "pi_rc": p1.returncode,
            "tests_passed": test1.returncode == 0,
            "slots_saved": slots_after_r1,
            "stdout_tail": p1.stdout[-600:],
            "stderr_tail": p1.stderr[-400:],
        })
        print(json.dumps(report["runs"][-1], indent=2), flush=True)

        # Run 2 (Warm hashed prefix slot restore!): add a new feature + unit test
        t2 = time.perf_counter()
        p2 = subprocess.run(
            [
                "node", REAL_PI,
                "--provider", "local-qwen4",
                "--model", "qwen4-35b-a3b",
                "--thinking", "off",
                "--persist", "yolo",
                "--verify", "python3 -m unittest discover -s tests -v",
                "-p",
                "Add a `remove(self, sku: str, qty: int = 1) -> None` method to Cart in app/cart.py that decrements quantity (deleting the item if qty reaches <= 0, raising KeyError if missing) and add a unit test for it in tests/test_cart.py. Verify all tests pass.",
            ],
            cwd=str(repo_dir),
            env=env_pi,
            capture_output=True,
            text=True,
            timeout=420,
        )
        t3 = time.perf_counter()
        test2 = subprocess.run(
            ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        report["runs"].append({
            "name": "run2_warm_feature",
            "wall_s": round(t3 - t2, 2),
            "pi_rc": p2.returncode,
            "tests_passed": test2.returncode == 0,
            "test_output": (test2.stdout + test2.stderr)[-500:],
            "stdout_tail": p2.stdout[-600:],
        })
        print(json.dumps(report["runs"][-1], indent=2), flush=True)

        # Check server log for slot save/restore and prefix/root cache evidence
        srv_txt = server_log.read_text(errors="replace")
        report["slot_save_seen"] = "action=save" in srv_txt or len(slots_after_r1) > 0
        report["slots_after_r1"] = slots_after_r1
        report["slots_after_r2"] = sorted([p.name for p in slot_dir.glob("*.bin")])
        report["slot_log_lines"] = [ln.strip() for ln in srv_txt.splitlines() if any(k in ln.lower() for k in ("slot", "session", "root", "reused", "budget", "hit"))][-40:]
        report["ledger_files"] = sorted([p.name for p in state_dir.glob("*")])
    finally:
        try:
            os.killpg(os.getpgid(srv.pid), 15)
            srv.wait(timeout=5)
        except Exception:
            pass
        log_f.close()
        kill_servers()
        report["hw"] = wd.stop()
        (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2))
        shutil.rmtree(repo_dir, ignore_errors=True)
        shutil.rmtree(slot_dir, ignore_errors=True)
        shutil.rmtree(state_dir, ignore_errors=True)

    print("\n=== M7 LIVE PERSISTENT SUMMARY ===", flush=True)
    print(json.dumps({"hw": report["hw"], "slot_save_seen": report.get("slot_save_seen"), "ledger_files": report.get("ledger_files"), "runs": [{k: r[k] for k in ("name", "wall_s", "pi_rc", "tests_passed")} for r in report["runs"]]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
