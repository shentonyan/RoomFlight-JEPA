"""Fork identical MuJoCo integration states, then score open-loop and short actions.

From the project root: python -m research.branches --workers 3
"""
import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from artifacts import REFERENCE, run_folder
from fly import load
from physics import Quad
from scene import layouts, doors, render
from trials.dynamics import unroll
from trials.planning import Search

HERE = Path(__file__).resolve().parent
HEADS = HERE.parent / 'trials' / 'results'
N = 48
SEED = 840631
TICKS = (0, 32)
HORIZONS = (4, 8, 12)


def scenes(shift, seed=SEED):
    s = layouts(N, seed)
    if shift:
        s[:, 2:4] = .82 + .45 * (s[:, 2:4] - 1.12)
        s[:, 6] *= .62
    return s


def fork(q):
    other = copy.copy(q)
    other.d = copy.copy(q.d)
    return other


def advance(q, u):
    q.step(float(u) if q.y < -.75 else 0., 1. if q.y < 1.12 else 0.)


def positions(env):
    return torch.tensor([[q.x,q.y,q.z] for q in env],dtype=torch.float32)


def encode(net, obs, pos):
    return net.encode(render(obs,pos[:,0],pos[:,1],z=pos[:,2]))


def terminal(q, row, stable):
    if q.collision:
        return 'collision', 0
    ok = q.y >= 1. and abs(q.vx)<.12 and abs(q.vy)<.12 and abs(q.z-1.4)<.1
    stable = stable+1 if ok else 0
    if stable >= 6:
        lit = bool(row[9]) if q.x<0 else not bool(row[9])
        return ('success' if lit==bool(row[10]) else 'wrong'), stable
    return '', stable


def finish(net, states, repeated, start, hold, velocity):
    """A truthful branch. Predictions are never used in the continuation policy."""
    batch = [fork(s) for s in states]
    n = len(batch)
    status = ['']*n
    stable = [0]*n
    control_steps = [0]*n
    terminal_tick = [99]*n
    obs = torch.from_numpy(repeated)
    goals = obs[:,10].long()
    snapshots = []
    for t in range(hold):
        for i,q in enumerate(batch):
            if q.collision:
                continue
            control_steps[i] += int(q.y<-.75)
            advance(q,velocity[i])
            if q.collision:
                status[i] = 'collision'
                terminal_tick[i] = start+t+1
        if t+1 in HORIZONS:
            valid = torch.tensor([not q.collision for q in batch])
            snapshots.append((positions(batch), valid))
    for tick in range(start+hold,100):
        active = []
        for i,q in enumerate(batch):
            if status[i]:
                continue
            status[i],stable[i] = terminal(q,repeated[i],stable[i])
            if status[i]:
                terminal_tick[i] = tick
            elif tick==99:
                status[i]='timeout'
            else:
                active.append(i)
        if not active:
            break
        # The direct policy's lateral command is ignored once the cutoff is reached.
        steer = [i for i in active if batch[i].y < -.75]
        u = np.zeros(n,dtype='f')
        if steer:
            h = encode(net,obs[steer],positions([batch[i] for i in steer]))
            u[steer] = (1.8*net.steer(h,goals[steer]).clamp(-1,1)).numpy()
        for i in active:
            advance(batch[i],u[i])
    return status, terminal_tick, control_steps, snapshots


def score(net, states, goals):
    n,h,d = states.shape
    u = net.steer(states.reshape(n*h,d),goals.repeat_interleave(h)).clamp(-1,1)*1.8
    return u.reshape(n,h).square().mean(1)


def audit(net, searches, snapshots, obs, pos, z, candidates, raw):
    vel = candidates.flatten()
    cells = vel.shape[0]
    goal = obs[:,10].long()
    ts = torch.tensor(HORIZONS,dtype=torch.float32)*.1
    kinematics = pos[:,None,:].expand(-1,3,-1).clone()
    kinematics[:,:,0] += vel[:,None]*ts
    kinematics[:,:,1] += ts
    kinematics[:,:,2] = 1.4
    # No invalid frame is rendered. The two visibility masks are separate.
    valid = kinematics[:,:,0].abs()<4
    physical = torch.stack([s[0] for s in snapshots],1)
    live = torch.stack([s[1] for s in snapshots],1)
    def features(points, mask):
        a = torch.full((cells,3,z.shape[-1]),float('nan'))
        for j in range(3):
            m = mask[:,j]
            if m.any():
                a[m,j] = encode(net,obs[m],points[m,j])
        return a
    ideal = features(kinematics,valid)
    truth = features(physical,live)
    action = vel[:,None].expand(-1,3)
    penalty = .25 * (vel-raw).square()
    cols = dict(penalty=penalty, sim=score(net,truth,goal), kin=score(net,ideal,goal))
    models = {m:unroll(planner.head,z,action) for m,planner in searches.items()}
    for name,h in models.items():
        cols[name] = score(net,h,goal)
    for name,h in {**models, 'kin':ideal, 'copy':z[:,None,:].expand_as(truth)}.items():
        for target,y in [('sim',truth),('kin',ideal)]:
            if name=='kin' and target=='kin':
                continue
            for j,t in enumerate(HORIZONS):
                cols[f'{name}_{target}_{t}'] = (h[:,j]-y[:,j]).square().mean(1)
    for j,t in enumerate(HORIZONS):
        cols[f'sim_x_{t}'] = physical[:,j,0].masked_fill(~live[:,j],float('nan'))
        cols[f'sim_y_{t}'] = physical[:,j,1].masked_fill(~live[:,j],float('nan'))
    return {k:v.numpy() for k,v in cols.items()}


@torch.inference_mode()
def run_block(job):
    shift,lo,hi,threads = job
    torch.set_num_threads(threads)
    net = load(REFERENCE/'jepa-11.pt','cpu')
    searches = {m:Search(m,HEADS) for m in ('one','three')}
    sc = scenes(shift)[lo*4:hi*4]
    obs = torch.from_numpy(sc)
    goals = obs[:,10].long()
    env = [Quad(float(s[4]),float(s[5]),doors(s)) for s in sc]
    records = []
    for k in range(max(TICKS)+1):
        pos = positions(env)
        z = encode(net,obs,pos)
        raw = 1.8*net.steer(z,goals).clamp(-1,1)
        if k in TICKS:
            if any(q.collision or q.y>=-.75 for q in env):
                raise RuntimeError('Unexpected terminal or inactive parent')
            proposals = searches['one'].proposals(raw)
            # Evaluate each distinct speed once per parent. Resolve duplicates in slot order.
            slots = []
            for i,vs in enumerate(proposals.tolist()):
                seen = set()
                for j,v in enumerate(vs):
                    if v not in seen:
                        slots.append((i,j))
                        seen.add(v)
            ii,jj = map(list,zip(*slots))
            vel = proposals[ii,jj]
            parents = [env[i] for i in ii]
            samples = sc[ii]
            a,ta,ca,frames = finish(net,parents,samples,k,12,vel.numpy())
            b,tb,cb,_ = finish(net,parents,samples,k,1,vel.numpy())
            cols = audit(net,searches,frames,obs[ii],pos[ii],z[ii],vel,raw[ii])
            for idx,(i,j) in enumerate(slots):
                q = env[i]
                row = dict(condition='shift' if shift else 'clean',layout=lo+i//4,
                           left_lit=int(sc[i,9]),goal='lit' if int(goals[i]) else 'dark',
                           tick=k, x=round(q.x,7),y=round(q.y,7),vx=round(q.vx,7),
                           slot=j, speed=float(vel[idx]), raw=int(vel[idx]==raw[i]),
                           hold=a[idx], pulse=b[idx],hold_end=ta[idx],pulse_end=tb[idx],
                           hold_active=ca[idx],pulse_active=cb[idx])
                for key,v in cols.items():
                    val = float(v[idx])
                    row[key] = format(val,'.10g') if np.isfinite(val) else ''
                records.append(row)
        if k<max(TICKS):
            for q,v in zip(env,raw.numpy()):
                advance(q,v)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('runs/science'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--first',type=int,default=N)
    a = p.parse_args()
    if not (1<=a.first<=N and 1<=a.workers<=8 and 1<=a.threads<=8):
        p.error('Choose 1 to 48 layouts, 1 to 8 workers and 1 to 8 threads.')
    root=run_folder(a.output)
    root.mkdir(parents=True,exist_ok=True)
    jobs = [(shift,lo,min(lo+2,a.first),a.threads)
            for shift in (False,True) for lo in range(0,a.first,2)]
    start=time.perf_counter()
    tmp=root/'branches.part'
    with ProcessPoolExecutor(max_workers=a.workers) as pool, tmp.open('w',newline='',encoding='utf8') as out:
        count=0
        for i,rows in enumerate(pool.map(run_block,jobs)):
            if not i:
                writer=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
                writer.writeheader()
            writer.writerows(rows)
            count+=len(rows)
            out.flush()
            print(i+1,len(jobs),count,'distinct candidates',round(time.perf_counter()-start,1),'s',flush=True)
    tmp.replace(root/'branches.csv')


if __name__=='__main__':
    main()
