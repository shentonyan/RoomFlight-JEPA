"""Exploratory cross-backbone check with hidden start times and noisy velocity."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from artifacts import REFERENCE, run_folder
from fly import load, fly
from scene import layouts
from .flight import Controller

SEED = 425781
SIZE = 48


def cases(condition='jitter'):
    if condition not in ('jitter', 'late'):
        raise ValueError(condition)
    seed = SEED if condition=='jitter' else 923117
    s = layouts(SIZE, seed)
    rng = np.random.default_rng(seed+1)
    s[:, 2:4] = .82 + .45*(s[:, 2:4] - 1.12)
    s[:, 6] *= np.repeat(rng.uniform(.52, .90, SIZE), 4)
    start = rng.integers(4, 16, SIZE)
    length = rng.integers(5, 16, SIZE)
    start2 = rng.integers(32, 42, SIZE)
    length2 = rng.integers(5, 19, SIZE)
    t = np.arange(100)[:, None]
    visible = ~(((t >= start) & (t < start + length)) | ((t >= start2) & (t < start2 + length2)))
    if condition=='late':
        # New maps. One randomly timed outage persisting through approach.
        start = rng.integers(8, 23, SIZE)
        end = rng.integers(46, 59, SIZE)
        visible = ~((t>=start) & (t<end))
    noise = rng.normal(0, .03, SIZE) + rng.normal(0, .08, (100, SIZE))
    return s, visible.repeat(4, axis=1), noise.repeat(4, axis=1)


class Jitter(Controller):
    def __init__(self, method, mask, noise):
        super().__init__(method, 'mixed', mask.shape[1])
        self.mask, self.noise = mask, noise

    def available(self, k):
        self.k = k
        return True  # simulator passes a batch, the transport masks each row here

    def act(self, net, rgb, goals, vx):
        good = self.mask[self.k]
        raw = np.full(len(vx), np.nan)
        if good.any():
            # Unavailable images never enter the encoder or temporal model.
            raw[good] = net(rgb[good], goals[good]).numpy()*1.8
        if self.mem is None:
            return np.where(good, raw, 0.)
        return self.mem.step(raw, good, vx+self.noise[self.k])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/directions'))
    p.add_argument('--condition', choices=['jitter','late'], default='jitter')
    args = p.parse_args()
    root = run_folder(args.output)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    s, mask, noise = cases(args.condition)
    records = []
    for visual in ('jepa','bc'):
        net = load(REFERENCE / (visual+'-11.pt'), 'cpu')
        for method in ('direct','hold','track','gru'):
            actor = Jitter(method, mask, noise)
            rows = fly(net,s,'cpu',controller=actor)
            for i, row in enumerate(rows):
                missing = np.flatnonzero(~mask[:, i])
                row.update(method=method, visual=visual, condition=args.condition,
                           missing_ticks=' '.join(map(str,missing)))
            records.extend(rows)
            print(visual, method, dict(Counter(r['reason'] for r in rows)), flush=True)
    with (root/(args.condition+'.csv')).open('w', encoding='utf8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        wr.writeheader()
        wr.writerows(records)


if __name__ == '__main__':
    main()
