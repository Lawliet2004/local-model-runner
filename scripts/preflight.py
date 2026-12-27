#!/usr/bin/env python3
"""Report what is starving Strata of RAM before it starts. Read-only: it never frees anything.

Strata wants 9.39 GiB for its expert arena. When that does not fit it keeps a smaller copy in RAM and
reads the remaining experts from the SSD on every token, which is the largest decode cost on this machine.

  scripts/preflight.py            print a report
  scripts/preflight.py --quiet    print only when something is wrong
  scripts/preflight.py --strict   exit 1 when the RAM tier would be below --min-tier-gib
"""
import argparse
import os
import re
import resource
import sys
from collections import defaultdict
from pathlib import Path

ARENA_GIB = 9.39
# Observed 2026-12-28: 3.06 GiB available at start gave a 1.03 GiB tier.
STARTUP_COST_GIB = 2.0
GIB = 1024**3


def meminfo(text: str) -> dict:
    return {k: int(v) * 1024 for k, v in re.findall(r"^(\S+):\s+(\d+) kB", text, re.M)}


def estimate_tier_gib(available_gib: float) -> float:
    return round(min(ARENA_GIB, max(0.0, available_gib - STARTUP_COST_GIB)), 2)


def tmpfs_usage(mounts: str):
    rows, seen = [], set()
    for line in mounts.splitlines():
        _, path, fstype = line.split()[:3]
        if fstype != "tmpfs" or path in seen:
            continue
        seen.add(path)
        try:
            s = os.statvfs(path)
        except OSError:
            continue
        rows.append((path, (s.f_blocks - s.f_bfree) * s.f_frsize, s.f_blocks * s.f_frsize))
    return sorted(rows, key=lambda r: -r[1])


def top_apps(limit: int = 5):
    apps = defaultdict(lambda: [0, 0])
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            rollup = Path(f"/proc/{pid}/smaps_rollup").read_text()
            name = os.path.basename(os.readlink(f"/proc/{pid}/exe"))
        except OSError:
            continue
        for i, field in enumerate(("Pss", "SwapPss")):
            m = re.search(rf"^{field}:\s+(\d+)", rollup, re.M)
            apps[name][i] += int(m[1]) * 1024 if m else 0
    return sorted(apps.items(), key=lambda kv: -sum(kv[1]))[:limit]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-tier-gib", type=float, default=3.0)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()

    mem = meminfo(Path("/proc/meminfo").read_text())
    avail = mem["MemAvailable"] / GIB
    swap = (mem["SwapTotal"] - mem["SwapFree"]) / GIB
    tier = estimate_tier_gib(avail)
    big_tmpfs = [r for r in tmpfs_usage(Path("/proc/mounts").read_text()) if r[1] > 0.5 * GIB]
    memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]
    memlock_low = memlock != resource.RLIM_INFINITY and memlock < ARENA_GIB * GIB
    low = tier < a.min_tier_gib
    if a.quiet and not (low or memlock_low):
        return 0

    p = lambda s: print(f"[preflight] {s}", file=sys.stderr)
    p(f"{'WARNING: ' if low else ''}{avail:.1f} GiB RAM available -> about {tier:.1f} of {ARENA_GIB} GiB of experts in RAM"
      + (" (expect heavy SSD reads and slow decode)" if low else ""))
    if low:
        for path, used, total in big_tmpfs:
            p(f"  {path} is RAM-backed and holds {used / GIB:.1f} of {total / GIB:.1f} GiB")
        p(f"  swap in use: {swap:.1f} GiB")
        for name, (pss, sw) in top_apps():
            p(f"  {name}: {pss / GIB:.1f} GiB RAM + {sw / GIB:.1f} GiB swap")
    if memlock_low:
        p(f"  memlock limit is {memlock // 1024} KiB, so experts in RAM cannot be page-locked (see docs/BUILD.md)")
    return 1 if (a.strict and low) else 0


if __name__ == "__main__":
    sys.exit(main())
