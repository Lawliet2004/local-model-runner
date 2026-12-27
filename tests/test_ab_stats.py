import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "scripts")]
from ab_harness import parse_strata_log
from ab_stats import verdict
from preflight import estimate_tier_gib, meminfo

A = [20.0, 21.0, 20.5, 19.8, 20.2]


class Verdict(unittest.TestCase):
    def decide(self, a, b, tiers=None):
        return verdict(a, b, tiers or [3.0] * (len(a) + len(b)))["decision"]

    def test_clear_gain_is_kept(self):
        self.assertEqual(self.decide(A, [x * r for x, r in zip(A, [1.10, 1.12, 1.09, 1.11, 1.10])]), "KEEP")

    def test_slower_is_reverted(self):
        self.assertEqual(self.decide(A, [x * r for x, r in zip(A, [0.90, 0.91, 0.89, 0.9, 0.92])]), "REVERT")

    def test_the_december_27_noise_is_not_a_win(self):
        self.assertEqual(self.decide([11.4, 10.42], [8.29, 18.73]), "INVALID")
        self.assertEqual(self.decide(A, [x * r for x, r in zip(A, [0.73, 1.8, 1.1, 0.9, 1.3])]), "INCONCLUSIVE")

    def test_ram_tier_rules(self):
        good = [x * 1.1 for x in A]
        self.assertEqual(self.decide(A, good, [3.0] * 9 + [None]), "INVALID")
        self.assertEqual(self.decide(A, good, [3.0] * 9 + [1.03]), "INVALID")
        self.assertEqual(self.decide(A, good, [3.0] * 5 + [4.0] * 5), "INVALID")

    def test_failed_run_is_invalid(self):
        self.assertEqual(self.decide(A, [0.0] + A[1:]), "INVALID")


class Parsing(unittest.TestCase):
    def test_resident_tier_from_real_engine_line(self):
        line = "strata generate: resident RAM mode: 1.03 GiB of experts in RAM (pageable), 801 in the GPU cache;"
        self.assertEqual(parse_strata_log(line)["resident_gib"], 1.03)

    def test_preflight_estimate(self):
        self.assertAlmostEqual(estimate_tier_gib(3.06), 1.06)
        self.assertEqual(estimate_tier_gib(1.0), 0)
        self.assertEqual(estimate_tier_gib(30), 9.39)
        self.assertEqual(meminfo("MemAvailable:    2 kB\n")["MemAvailable"], 2048)


if __name__ == "__main__":
    unittest.main()
