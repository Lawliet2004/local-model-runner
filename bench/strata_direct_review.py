#!/usr/bin/env python3
"""Recheck saved Strata replies against the extended cases without launching a GPU job."""
import json
from pathlib import Path

from strata_direct_bench import OUT, TURNS, grade


def review(summary: Path, cases):
    series = json.loads(summary.read_text())
    print(summary.stem)
    checks = {}
    for arm, rows in series['runs'].items():
        failures = []
        decode_s = tokens = total_s = peak = passed = 0
        for index, row in rows.items():
            folder = OUT / row['tag']
            data = json.loads((folder / 'results.json').read_text())
            run = data['runs'][0]
            if (not data['complete'] or data['hw']['safety_tripped']
                    or data['pinned'] < 2 or run['reused'] < 128000
                    or run['name'] != TURNS[int(index)] or run['hash'] != row['hash']):
                raise ValueError(f"invalid run {folder}")
            names = [run['name']]
            if names == ['code_expr_eval']:
                names.append('large_integer_division')
            extra = {key: grade(run['content'], {'test': cases[key]}) for key in names}
            (folder / 'extra.json').write_text(json.dumps(extra, indent=2))
            if (run['passed'] and run['sanity_ok'] and all(ok for ok, _ in extra.values())
                    and (index != '0' or data.get('recall') == [True] * 3)):
                passed += 1
            else:
                failures.append(row['tag'])
            decode_s += run['decode_s']
            tokens += run['completion_tokens']
            total_s += run['total_s']
            peak = max(peak, data['hw']['peak_vram_mib'])
        checks[arm] = dict(tests=len(rows), passed=passed, failures=failures,
                           tps=round(tokens / decode_s, 2), peak_vram_mib=peak,
                           request_seconds=round(total_s, 2),
                           seconds_per_solved=round(total_s / passed, 2) if passed else None)
        print(arm, checks[arm])
    summary.with_name(summary.stem.replace('_summary', '_review') + '.json').write_text(
        json.dumps(checks, indent=2))


if __name__ == '__main__':
    tests = json.loads((OUT / 'extra_cases.json').read_text())
    for path in sorted(OUT.glob('*_summary.json')):
        review(path, tests)
