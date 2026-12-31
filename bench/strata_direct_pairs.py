#!/usr/bin/env python3
"""Run independent, paired Strata launches and evaluate each isolated change.

Use --rounds 0 for a single screening pair. Subsequent invocations resume by tag.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from statistics import median

import psutil

from ab_config import verdict
from strata_direct_bench import ROOT, OUT, TURNS

ARMS = {
    'base': [],
    'votes': ['--ahead', '1'],
    'reserve': ['--reserve', '560'],
    'ahead2': ['--ahead', '2'],
    'overlap': ['--overlap'],
    'adapt': ['--adapt', '8'],
    'spec3': ['--spec', '3'],
    'fixed': ['--mtp-fixed'],
    'head': ['--gpu-head'],
}


def attempt(series, arm, i, common, min_free_gib):
    prefix = f'{series}_{i}_{arm}'
    launches = 0
    for retry in range(100):
        tag = prefix + (f'_r{retry}' if retry else '')
        folder = OUT/tag
        path = folder/'results.json'
        if not folder.exists():
            if launches >= 9:
                break
            for _ in range(120):
                if (psutil.virtual_memory().available >= min_free_gib * 2**30
                        and not subprocess.run([sys.executable, 'scripts/preflight.py', '--strict'],
                                               capture_output=True).returncode):
                    break
                time.sleep(5)
            else:
                raise RuntimeError('insufficient available memory for another paired launch')
            launches += 1
            cmd = [sys.executable, '-Bu', 'bench/strata_direct_bench.py', tag,
                   '--candidate', *common, *ARMS[arm], '--task', TURNS[i]]
            if i == 0:
                cmd.append('--recall')
            trial = subprocess.run(cmd, cwd=ROOT)
            if trial.returncode and trial.returncode != 7 and not path.exists():
                raise RuntimeError(tag)
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        if d['hw']['safety_tripped'] or d['hw']['peak_vram_mib'] > 3750:
            raise RuntimeError(f"{tag} {d['hw']['trip_reason']}")
        if (d.get('error') in ('partial RAM lock', 'HTTP Error 503: Service Unavailable')
                or '[preflight] WARNING:' in d.get('error', '')):
            continue
        if not d.get('complete') or not d.get('runs'):
            raise RuntimeError(f"{tag} {d.get('error')}")
        r = d['runs'][0]
        if r['name'] != TURNS[i] or r['reused'] < 128000:
            raise RuntimeError('mismatched request')
        return dict(tag=tag, tps=r['wall_decode_tps'], seconds=r['total_s'], hash=r['hash'],
                    passed=r['passed'], sane=r['sanity_ok'], ram=d['pinned'],
                    vram=d['hw']['peak_vram_mib'], recall=sum(d.get('recall', [])),
                    completion_tokens=r['completion_tokens'], accept=r['accept'])
    raise RuntimeError('out of attempts for ' + prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('series')
    parser.add_argument('arms', nargs='+', choices=list(ARMS))
    parser.add_argument('--rounds', type=int, nargs='+', choices=range(len(TURNS)), default=list(range(len(TURNS))))
    parser.add_argument('--with-overlap', action='store_true')
    parser.add_argument('--min-free-gib', type=float, default=0,
                        help='Wait for extra launch headroom in addition to strict preflight.')
    args = parser.parse_args()
    os.chdir(ROOT)
    if 'base' not in args.arms or len(set(args.arms)) != len(args.arms):
        parser.error('include the baseline and each variant once')
    common = ['--overlap'] if args.with_overlap else []
    results = {}
    dropped = set()
    path = OUT/(args.series+'_summary.json')
    if path.exists():
        previous = json.loads(path.read_text())
        if previous['common'] != common:
            raise RuntimeError('baseline flags differ')
        results = previous['runs']
    for i in args.rounds:
        order = args.arms if i % 2 == 0 else list(reversed(args.arms))
        for arm in order:
            if arm in dropped:
                continue
            row = attempt(args.series, arm, i, common, args.min_free_gib)
            results.setdefault(arm, {})[str(i)] = row
            verdicts = {}
            for key, rows in results.items():
                if key == 'base':
                    continue
                ids = sorted(set(rows).intersection(results.get('base', {})))
                base = [results['base'][j] for j in ids]
                alt = [rows[j] for j in ids]
                stats = verdict([x['tps'] for x in base], [x['tps'] for x in alt],
                                [x['ram'] for x in base+alt])
                failures = [j for j in ids if not rows[j]['sane']
                            or rows[j]['passed'] < results['base'][j]['passed']
                            or rows[j]['recall'] < results['base'][j]['recall']]
                if failures:
                    dropped.add(key)
                stats.update(regressions=failures, matches=sum(x['hash']==y['hash'] for x,y in zip(base,alt)),
                             solved=sum(x['passed'] for x in alt),
                             baseline_solved=sum(x['passed'] for x in base),
                             median=median(x['tps'] for x in alt) if alt else None)
                verdicts[key] = stats
            path.write_text(json.dumps(dict(common=common, runs=results, comparisons=verdicts), indent=2))
        print('round', i, 'complete', {k:(v.get('ratio'), v['decision'], v['regressions'])
                                      for k,v in verdicts.items()}, flush=True)


if __name__ == '__main__':
    main()
