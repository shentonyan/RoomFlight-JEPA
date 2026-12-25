"""Exploratory, matched closed-loop experiment on the same layouts as the fork audit."""
import argparse
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import torch

from artifacts import REFERENCE, run_folder
from fly import fly, load
from trials.dynamics import unroll
from trials.planning import Search
from .branches import scenes, HEADS, N

ARMS = ('direct','one','three','no_prior','strong_prior','reverse','short')


class Planner:
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.search = Search('one' if arm=='one' else 'three', HEADS)

    def available(self, k):
        return True

    def costs(self, net, h, goal, raw, u):
        n, width = u.shape
        penalty = (u-raw[:,None]).square()
        if self.arm=='direct':
            return .25*penalty  # same argmin as a predictor that copies the current state
        if self.arm in ('one','three'):
            return self.search.scores(net,h,goal,raw,u)
        # Only the predictor sees the reversed action in this negative control.
        inputs = -u if self.arm=='reverse' else u
        k = 1 if self.arm=='short' else 3
        states = unroll(self.search.head, h.repeat_interleave(width,0),inputs.reshape(-1,1).expand(-1,k))
        g = goal.repeat_interleave(width*k)
        future = 1.8*net.steer(states.flatten(0,1),g).clamp(-1,1).reshape(n,width,k)
        lam = {'no_prior':0., 'strong_prior':1.}.get(self.arm,.25)
        return future.square().mean(-1)+lam*penalty

    def act(self, net, rgb, goals, vx):
        h = net.encode(rgb)
        raw = 1.8*net.steer(h,goals).clamp(-1,1)
        u = self.search.proposals(raw)
        selected = self.costs(net,h,goals,raw,u).argmin(1)
        return u.gather(1,selected[:,None]).flatten().numpy()


def block(job):
    shift,arm,first = job
    torch.set_num_threads(2)
    net = load(REFERENCE/'jepa-11.pt','cpu')
    sc = scenes(shift)[:4*first]
    rows = fly(net,sc,'cpu',controller=Planner(arm))
    for r in rows:
        r.update(condition='shift' if shift else 'clean',method=arm)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--output',type=Path,default=Path('runs/science'))
    p.add_argument('--first',type=int,default=N)
    args=p.parse_args()
    if not (1<=args.first<=N and 1<=args.workers<=8):
        p.error('Expect 1 to 48 layouts and 1 to 8 workers.')
    out=run_folder(args.output)
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(s,m,args.first) for s in (False,True) for m in ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (out/'online.part').open(
            'w',encoding='utf8',newline='') as f:
        for i,rows in enumerate(pool.map(block,jobs)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(rows[0]['condition'],rows[0]['method'],sum(r['success'] for r in rows),len(rows),flush=True)
    (out/'online.part').replace(out/'online.csv')
