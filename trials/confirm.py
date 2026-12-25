"""Follow-up with 64 fresh geometries, randomized outage lengths and three model seeds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from artifacts import REFERENCE, run_folder
from fly import fly, load
from scene import layouts
from .robustness import Jitter

SIZE = 64
SEEDS = (11,22,33)
SCENE = 226894


def cases():
    rng = np.random.default_rng(SCENE+1)
    s = layouts(SIZE, SCENE)
    s[:, 2:4] = .82 + .45*(s[:, 2:4]-1.12)
    s[:, 6] *= np.repeat(rng.uniform(.52, .90, SIZE), 4)
    # Random packet loss interval between 0.5 and 4.0 s. No future timing to actor.
    start = rng.integers(6,28,SIZE)
    duration = rng.integers(5,41,SIZE)
    tick = np.arange(100)[:,None]
    valid = (tick < start) | (tick >= start+duration)
    noise = rng.normal(0,.03,SIZE) + rng.normal(0,.08,(100,SIZE))
    return s, valid.repeat(4,axis=1), noise.repeat(4,axis=1)


def analyze(rows):
    expected = {(p,m,s,l,b,g) for p in ('bc','jepa') for m in ('direct','track')
                for s in SEEDS for l in range(SIZE) for b in (0,1) for g in ('dark','lit')}
    actual = {(r['visual'],r['method'],int(r['seed']),int(r['layout']),
               int(r['left_lit']),r['goal']):int(r['success']) for r in rows}
    if len(actual)!=len(rows) or set(actual)!=expected:
        raise ValueError('Bad confirmation grid')
    report = {}
    for visual in ('bc','jepa'):
        def scores(m):
            return np.array([actual[visual,m,s,l,b,g] for s in SEEDS for l in range(SIZE)
                             for b in (0,1) for g in ('dark','lit')]).reshape(3,SIZE,4)
        a,b = scores('direct'),scores('track')
        d = b-a
        rng = np.random.default_rng(9904)
        i = rng.integers(len(SEEDS),size=(10000,len(SEEDS),1))
        j = rng.integers(SIZE,size=(10000,1,SIZE))
        boot = 100*d.mean(2)[i,j].mean((1,2))
        report[visual] = dict(n=a.size, seeds=list(SEEDS),
                              direct=a.sum((1,2)).tolist(), track=b.sum((1,2)).tolist(),
                              gained=int((d>0).sum()), lost=int((d<0).sum()),
                              delta_pp=round(100*d.mean(),3),
                              ci95_pp=np.quantile(boot,[.025,.975]).round(3).tolist())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',type=Path,default=REFERENCE)
    p.add_argument('--output',type=Path,default=Path('runs/directions'))
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    args = p.parse_args()
    dest = run_folder(args.output)
    dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    s,mask,noise = cases()
    data, hashes = [], {}
    for seed in args.seeds:
        for visual in ('bc','jepa'):
            ck = args.checkpoints/f'{visual}-{seed}.pt'
            if not ck.is_file():
                raise FileNotFoundError('Use --seeds 11 with bundled weights. Train the extra seeds for full testing.')
            hashes[ck.name] = hashlib.sha256(ck.read_bytes()).hexdigest()
            net = load(ck, 'cpu')
            for method in ('direct','track'):
                rows = fly(net, s, 'cpu', controller=Jitter(method, mask, noise))
                for i,r in enumerate(rows):
                    times = np.flatnonzero(~mask[:,i])
                    r.update(visual=visual,seed=seed,method=method,
                             start=int(times[0]),duration=len(times))
                print(visual,seed,method,sum(r['success'] for r in rows),len(rows),flush=True)
                data.extend(rows)
    with (dest/'confirmation.csv').open('w',newline='',encoding='utf8') as f:
        wr = csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(data)
    out = dict(weights=hashes, rows=len(data))
    if tuple(args.seeds)==SEEDS:
        out.update(analyze(data))
    (dest/'confirmation.json').write_bytes((json.dumps(out, indent=2)+'\n').encode())


if __name__=='__main__':
    main()
