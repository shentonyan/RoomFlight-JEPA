"""Paired controller tests. Run from repo root with python -m trials.flight."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from artifacts import REFERENCE, run_folder
from fly import fly, load
from scene import layouts
from .memory import Memory
from .recurrent import Recurrent

ALL = ('clean', 'shift', 'burst', 'long', 'mixed')
DROPS = ALL[2:]
PLAN = ('clean', 'shift', 'mixed')
PLANNERS = ('analytic', 'original', 'one', 'three')
SEED = 872341
SIZE = 48


def rooms(condition):
    if condition not in ALL:
        raise ValueError(condition)
    s = layouts(SIZE, SEED)
    if condition in ('shift', 'mixed'):
        s[:, 2:4] = .82 + (s[:, 2:4]-1.12)*.45
        s[:, 6] *= .62
    return s


class Controller:
    def __init__(self, method, condition, n, heads=None):
        self.condition = condition
        self.method = method
        self.mem = None
        self.search = None
        if method in ('hold', 'track'):
            self.mem = Memory(method, n)
        elif method == 'gru':
            self.mem = Recurrent(n)
        elif method in PLANNERS:
            from .planning import Search
            self.search = Search(method, heads)
        elif method not in ('bc', 'direct'):
            raise ValueError(method)

    def available(self, k):
        if self.condition == 'long':
            return not 14 <= k < 44
        if self.condition in ('burst', 'mixed'):
            return not (7 <= k < 17 or 27 <= k < 37)
        return True

    def act(self, net, rgb, goals, vx):
        if rgb is None:
            if self.mem is None:
                return np.zeros_like(vx)
            return self.mem.step(np.full_like(vx, np.nan), np.zeros(len(vx), bool), vx)
        if self.search:
            return self.search.action(net, rgb, goals).numpy()
        raw = net(rgb, goals).numpy()*1.8
        if self.mem:
            return self.mem.step(raw, np.ones(len(vx), bool), vx)
        return raw


def run(group, root, first=SIZE):
    if not 1 <= first <= SIZE:
        raise ValueError('Use 1 to 48 layouts')
    root = run_folder(root)
    root.mkdir(exist_ok=True, parents=True)
    jobs = {
        'base': [('direct', ALL), ('bc', ALL)],
        'memory': [(m, DROPS) for m in ('hold', 'track', 'gru')],
        'planning': [(m, PLAN) for m in PLANNERS]
    }[group]
    jepa = load(REFERENCE / 'jepa-11.pt', 'cpu')
    records = []
    for method, subset in jobs:
        net = load(REFERENCE / 'bc-11.pt', 'cpu') if method == 'bc' else jepa
        for condition in subset:
            batch = rooms(condition)[:first*4]
            controller = Controller(method, condition, len(batch), root)
            start = time.perf_counter()
            rows = fly(net, batch, 'cpu', controller=controller)
            for r in rows:
                r.update(method=method, condition=condition)
            records.extend(rows)
            print(method, condition, dict(Counter(r['reason'] for r in rows)),
                  round(time.perf_counter()-start, 2), flush=True)
    with (root / (group+'.csv')).open('w', encoding='utf8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', choices=['base', 'memory', 'planning'])
    p.add_argument('--output', type=Path, default=Path('runs/directions'))
    p.add_argument('--first', type=int, default=SIZE)
    args = p.parse_args()
    torch.set_num_threads(3)
    run(args.group, args.output, args.first)
