"""Keep/revert decision for paired benchmark runs.

A result only counts when there are enough interleaved pairs AND every run had a known, sufficient,
matching RAM tier. Otherwise host RAM drift, which moves decode by 2x here, decides the outcome.
"""
import math
import statistics
from typing import Any, Dict, List, Optional

MIN_PAIRS = 5
MIN_GAIN = 1.02
MIN_TIER_GIB = 3.0
MAX_TIER_SPREAD_GIB = 0.25
# Two-sided 95% Student t critical values by degrees of freedom.
T95 = {4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145}


def verdict(
    a: List[float],
    b: List[float],
    tiers: List[Optional[float]],
    min_gain: float = MIN_GAIN,
    min_tier_gib: float = MIN_TIER_GIB,
) -> Dict[str, Any]:
    """Compare B with A. tiers holds the resident GiB of every run in both arms."""
    out: Dict[str, Any] = {"pairs": len(a), "a": a, "b": b, "tiers_gib": tiers}

    def done(decision: str, reason: str) -> Dict[str, Any]:
        return {**out, "decision": decision, "reason": reason}

    if len(a) != len(b) or any(x <= 0 for x in a + b):
        return done("INVALID", "unpaired or failed runs")
    if len(a) >= 2:
        logs = [math.log(y / x) for x, y in zip(a, b)]
        out["paired_ratios"] = [round(y / x, 3) for x, y in zip(a, b)]
        out["ratio"] = round(math.exp(statistics.mean(logs)), 4)
    if len(a) < MIN_PAIRS:
        return done("INVALID", f"{len(a)} pairs, need {MIN_PAIRS}")
    if len(tiers) != 2 * len(a) or any(t is None for t in tiers):
        return done("INVALID", "RAM tier not recorded for every run")
    if min(tiers) < min_tier_gib:
        return done("INVALID", f"RAM tier fell to {min(tiers)} GiB, need {min_tier_gib}")
    if max(tiers) - min(tiers) > MAX_TIER_SPREAD_GIB:
        return done("INVALID", f"RAM tier varied by {max(tiers) - min(tiers):.2f} GiB between runs")

    half = T95.get(len(a) - 1, 2.145) * statistics.stdev(logs) / math.sqrt(len(a))
    lo, hi = math.exp(statistics.mean(logs) - half), math.exp(statistics.mean(logs) + half)
    out["ci95"] = [round(lo, 4), round(hi, 4)]
    if lo > 1 and out["ratio"] >= min_gain:
        return done("KEEP", "gain is above the threshold and distinguishable from noise")
    if hi < 1:
        return done("REVERT", "slower")
    return done("INCONCLUSIVE", "not distinguishable from noise, or below the threshold: do not ship as a speedup")
