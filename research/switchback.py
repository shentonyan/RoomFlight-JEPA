"""Controller-switch interventions on the *previous* 48 clean room layouts.

Run from the repository root: python -m research.switchback
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from artifacts import REFERENCE, run_folder
from fly import fly, load
from trials.flight import Controller, rooms


ARCHIVE = REFERENCE.parent / 'trials' / 'results'
FULL_GRID = (10, 20, 30)
EXTRA_GRID = (5, 15, 25, 35, 40, 45, 50)


class Switch:
    """One scheduled controller change, without resetting the simulator."""
    def __init__(self, first, second, tick, controllers):
        self.before = controllers[first]
        self.after = controllers[second]
        self.tick = tick

    def available(self, k):
        self.current = self.before if k < self.tick else self.after
        return True

    def act(self, net, rgb, goals, vx):
        return self.current.act(net, rgb, goals, vx)


def identity(row):
    return int(row['layout']), int(row['left_lit']), row['goal']


def reference(method):
    name = 'planning.csv' if method == 'three' else 'base.csv'
    with (ARCHIVE / name).open(encoding='utf8', newline='') as f:
        rows = [r for r in csv.DictReader(f)
                if r['method'] == method and r['condition'] == 'clean']
    by_key = {identity(r): r for r in rows}
    if len(rows) != 192 or len(by_key) != len(rows):
        raise ValueError('Incomplete historical comparison')
    return by_key


def report(records):
    """Paired descriptive contrasts of switching against continuous planning."""
    def key(r):
        return int(r['layout']), int(r['left_lit']), r['goal']
    base = {key(r): r['reason'] == 'success' for r in records if r['first']==r['second']=='three'}
    for tick in sorted(FULL_GRID + EXTRA_GRID):
        for first in ('three','direct'):
            rows = [r for r in records if str(r['switch_tick'])==str(tick) and r['first']==first]
            rows = sorted(rows, key=key)
            diffs = np.array([int(r['reason']=='success')-int(base[key(r)]) for r in rows])
            ci = ''
            if tick in FULL_GRID:
                if len(rows)!=192 or len(set(map(key,rows)))!=192:
                    raise ValueError('Incomplete switch grid')
                rng = np.random.default_rng(5621)
                resample = rng.integers(0,48,(10000,48))
                means = diffs.reshape(48,4).mean(1)
                ci = np.quantile(100*means[resample].mean(1), [.025,.975]).round(3).tolist()
            print(tick/10, first, 'n',len(rows), 'rescued',int((diffs>0).sum()),
                  'lost',int((diffs<0).sum()),'pp CI', ci)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/science'))
    args = parser.parse_args()
    out = run_folder(args.output)
    if (Path(__file__).resolve().parent / 'results').resolve() == out:
        parser.error('Keep the published data read-only. Use runs/science.')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    net = load(REFERENCE / 'jepa-11.pt', 'cpu')
    scenes = rooms('clean')
    all_indices = np.arange(len(scenes))
    methods = ('direct', 'three')
    previous = {m: reference(m) for m in methods}
    failures = {k for k, r in previous['three'].items() if r['reason'] != 'success'}
    if len(failures) != 8 or any(r['reason'] != 'success' for r in previous['direct'].values()):
        raise ValueError('Not the original eight-failure cohort')
    # The two methods are memoryless. All plant and visual state is preserved.
    controls = {m: Controller(m, 'clean', len(scenes), ARCHIVE) for m in methods}
    output = []

    def run(first, second, tick, indices):
        rows = fly(net, scenes[indices], 'cpu', controller=Switch(first,second,tick,controls))
        for row, index in zip(rows, indices):
            # fly() enumerates a batch in groups of 4. Restore original layout IDs
            # after arbitrary filtering and match the original condition by key.
            row['layout'] = int(index // 4)
            key = identity(row)
            ref = previous[first][key]
            for col in ('x0','y0','left_x','right_x','left_w','right_w','gain'):
                if abs(float(row[col])-float(ref[col])) > 1e-6:
                    raise ValueError(f'Different geometry for {key}')
            if first == second and row['reason'] != ref['reason']:
                raise ValueError(f'Historical outcome changed for {first}, {key}')
            row.update(first=first, second=second, switch_tick=tick if first!=second else '',
                       full_grid=int(len(indices)==len(scenes)), selected=int(key in failures),
                       past_planner=previous['three'][key]['reason'])
        print(first, second, tick, dict(Counter(r['reason'] for r in rows)),flush=True)
        output.extend(rows)
        return rows

    runs = {m: run(m,m,0,all_indices) for m in methods}
    sub = np.array([i for i,r in enumerate(runs['three']) if r['reason'] != 'success'])
    for ticks, indices in [(FULL_GRID, all_indices), (EXTRA_GRID,sub)]:
        for tick in ticks:
            run('three','direct',tick,indices)
            run('direct','three',tick,indices)
    expected = 192*(2+2*len(FULL_GRID)) + 8*2*len(EXTRA_GRID)
    keys = {(*identity(r),r['first'],r['second'],r['switch_tick']) for r in output}
    if len(keys)!=expected or len(output)!=expected:
        raise ValueError('Repeated or missing switch trial')
    with (out/'switchback.csv').open('w', newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=output[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)
    report(output)


if __name__ == '__main__':
    main()
