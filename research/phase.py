"""Fresh cohort for the one-second switch hypothesis selected from the old 48 rooms."""
import argparse
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import torch

from artifacts import REFERENCE, run_folder
from fly import load, fly
from scene import layouts
from trials.flight import Controller
from .branches import HEADS, N
from .switchback import Switch

SEED = 722196
SCHEDULES = {'direct':('direct','direct'), 'three':('three','three'),
             'delay':('direct','three'), 'early':('three','direct')}


def block(job):
    shift, key = job
    torch.set_num_threads(2)
    s = layouts(N, SEED)
    if shift:
        s[:,2:4] = .82 + .45*(s[:,2:4]-1.12)
        s[:,6] *= .62
    condition = 'shift' if shift else 'clean'
    net = load(REFERENCE/'jepa-11.pt','cpu')
    rows = []
    # Bounded number of simultaneous MuJoCo arenas. All methods use identical slices.
    for start in range(0,len(s),32):
        chunk = s[start:start+32]
        controls = {m:Controller(m,condition,len(chunk),HEADS) for m in ('direct','three')}
        controller = Switch(*SCHEDULES[key],10,controls)
        batch = fly(net,chunk,'cpu',controller=controller)
        for row in batch:
            row['layout'] += start//4
        rows.extend(batch)
    for r in rows:
        r.update(condition=condition, method=key)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('runs/science'))
    p.add_argument('--workers',type=int,default=1,choices=range(1,9))
    args = p.parse_args()
    folder = run_folder(args.output)
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [(s,k) for s in (False,True) for k in SCHEDULES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (folder/'phase.part').open(
            'w',encoding='utf8',newline='') as f:
        for i,rows in enumerate(pool.map(block,jobs)):
            if not i:
                w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
                w.writeheader()
            w.writerows(rows)
            print(rows[0]['condition'],rows[0]['method'],sum(r['success'] for r in rows),flush=True)
    (folder/'phase.part').replace(folder/'phase.csv')
