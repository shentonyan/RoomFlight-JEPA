"""Independent replication of the paired-instruction test at time zero."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from artifacts import REFERENCE, run_folder
from fly import load
from physics import Quad
from scene import doors, render
from trials.planning import Search
from .branches import N, HEADS, scenes, positions, finish, audit

SEED = 390187


@torch.inference_mode()
def block(job):
    shift, lo = job
    torch.set_num_threads(2)
    net = load(REFERENCE/'jepa-11.pt','cpu')
    search = Search('three',HEADS)
    sc = scenes(shift, SEED)[lo*4:(lo+2)*4]
    obs = torch.from_numpy(sc)
    env = [Quad(float(s[4]),float(s[5]),doors(s)) for s in sc]
    pos = positions(env)
    pixels = render(obs,pos[:,0],pos[:,1],z=pos[:,2])
    if not torch.equal(pixels[::2],pixels[1::2]):
        raise ValueError('The two goals must see identical pixels')
    z = net.encode(pixels)
    raw = 1.8*net.steer(z,obs[:,10].long()).clamp(-1,1)
    vel = search.grid.repeat(len(env))
    ids = torch.arange(len(env)).repeat_interleave(9)
    parents = [q for q in env for _ in range(9)]
    status,_,active,frames = finish(net,parents,sc[ids.numpy()],0,12,vel.numpy())
    for xy,live in frames:
        a = xy.reshape(len(env),9,-1)
        if not live.all() or not torch.equal(a[::2],a[1::2]):
            raise ValueError('The same speed must lead to the same observation point')
    values = audit(net,{'three':search},frames,obs[ids],pos[ids],z[ids],vel,raw[ids])
    rows = []
    for j,i in enumerate(ids.tolist()):
        if active[j]!=12:
            raise ValueError('Incomplete control interval')
        rows.append(dict(condition='shift' if shift else 'clean',layout=lo+i//4,
                         left_lit=int(sc[i,9]),goal='lit' if int(sc[i,10]) else 'dark',
                         tick=0,slot=j%9,speed=float(vel[j]),hold=status[j],
                         **{k:format(values[k][j],'.10g') for k in ('penalty','sim','three')}))
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('runs/science'))
    p.add_argument('--workers',type=int,default=1,choices=range(1,9))
    args = p.parse_args()
    folder = run_folder(args.output)
    folder.mkdir(exist_ok=True,parents=True)
    jobs = [(s,lo) for s in (False,True) for lo in range(0,N,2)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (folder/'goals.part').open(
            'w',encoding='utf8',newline='') as f:
        for n,rows in enumerate(pool.map(block,jobs),1):
            if n==1:
                writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
                writer.writeheader()
            writer.writerows(rows)
            if n%8==0:
                print(n,len(jobs),'blocks',flush=True)
    (folder/'goals.part').replace(folder/'goals.csv')
