"""Fit matched heads on a frozen encoder. No simulator geometry is fed to a model."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from artifacts import REFERENCE, run_folder
from learn import Policy, predictor
from scene import layouts, render

N_TRAIN = 8192
EPOCHS = 20
BATCH = 256
DT = .4
H = 3
SEED = 954731
TEST = 741923
DEFAULT = Path('runs/directions')


def weights():
    return torch.load(REFERENCE/'jepa-11.pt', map_location='cpu', weights_only=True)


def load_head(method, root=DEFAULT):
    head = predictor()
    if method == 'original':
        head.load_state_dict(weights()['aux'])
    elif method in ('one', 'three'):
        with np.load(Path(root)/f'{method}.npz', allow_pickle=False) as z:
            head.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    else:
        raise ValueError(method)
    return head.eval()


def transition(head, z, vx):
    return head(torch.cat([z, vx[..., None], torch.ones_like(vx[..., None])], dim=-1))


def unroll(head, z0, actions):
    z = z0
    futures = []
    for a in actions.unbind(1):
        z = transition(head, z, a)
        futures.append(z)
    return torch.stack(futures, dim=1)


@torch.no_grad()
def encode(net, scenes, xs, ys, device):
    steps = []
    for x, y in zip(xs.T, ys.T):
        chunks = []
        for begin in range(0, len(scenes), 256):
            end = begin + 256
            s, u, v = (torch.as_tensor(a[begin:end], dtype=torch.float32, device=device)
                       for a in (scenes, x, y))
            chunks.append(net.encode(render(s, u, v)))
        steps.append(torch.cat(chunks, dim=0))
    return torch.stack(steps, dim=1)


def training_pairs(net, device):
    rng = np.random.default_rng(SEED)
    n = N_TRAIN
    # 512 geometries, both light assignments, eight starts per assignment.
    scenes = np.repeat(layouts(512, SEED)[::2], 8, axis=0)
    scenes[::2, 6] *= .62
    x0 = rng.uniform(-1.6, 1.6, (n, 1))
    y0 = rng.uniform(-6.15, -1.4, (n, 1))
    actions = rng.uniform(-1.8, 1.8, (n, H)).astype('f')
    # Half have fixed lateral actions and half change at each transition.
    mask = rng.random(n) < .5
    actions[mask] = actions[mask, :1]
    xs = x0 + DT * np.cumsum(np.column_stack([np.zeros(n), actions]), axis=1)
    ys = y0 + DT * np.arange(H+1)[None, :]
    features = encode(net, scenes, xs, ys, device)
    return features, torch.as_tensor(actions, device=device)


def fit(z, actions, method, root):
    # Identical initial weights, targets, optimizer, number of transitions and sample order.
    head = load_head('original').to(z.device).train()
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=.01)
    rng = torch.Generator().manual_seed(1701)
    losses = []
    for epoch in range(EPOCHS):
        epoch_losses = []
        order = torch.randperm(len(z), generator=rng).to(z.device)
        for idx in order.split(BATCH):
            batch, act = z[idx], actions[idx]
            if method == 'three':
                output = unroll(head, batch[:, 0], act)
            else:
                output = transition(head, batch[:, :-1], act)
            loss = F.mse_loss(output, batch[:, 1:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step()
            epoch_losses.append(loss.detach())
        losses.append(torch.stack(epoch_losses).mean().item())
    np.savez(root / (method+'.npz'), **{k: t.detach().cpu().numpy() for k, t in head.state_dict().items()})
    return losses


@torch.inference_mode()
def assess(net, root):
    """CPU test. Every condition uses the same frozen encoder and paired starts."""
    template = layouts(128, TEST)[::4].copy()
    template[:, 9] = np.arange(128) % 2
    heads = {m: load_head(m, root) for m in ('original','one','three')}
    rows = []
    for exposure in ['normal', 'dim']:
        s = template.copy()
        if exposure == 'dim':
            s[:, 6] *= .62
        for speed in (.5, 1.25, 1.8):
            scenes = np.concatenate((s,s))
            velocity = np.repeat([-speed,speed], len(s)).astype('f')
            v = torch.tensor(velocity)[:, None].repeat(1, H)
            time = np.arange(H+1)[None,:] * DT
            z = encode(net, scenes, scenes[:,4:5] + velocity[:,None]*time,
                       scenes[:,5:6] + time, 'cpu')
            pred = {'copy':z[:, :1].expand(-1,H,-1)}
            pred.update({m:unroll(head, z[:,0], v) for m,head in heads.items()})
            def error(p):
                return (p-z[:,1:]).square().mean(-1).reshape(2,128,H).mean(0)
            mse = {m:error(pred[m]) for m in pred}
            wrong = {m:error(pred[m].roll(128, dims=0)) for m in heads}
            for j in range(128):
                for t in range(H):
                    row = dict(exposure=exposure, speed=speed, layout=j, step=t+1)
                    row.update({m:e[j,t].item() for m,e in mse.items()})
                    row.update({m+'_swap':e[j,t].item() for m,e in wrong.items()})
                    rows.append(row)
    with (root/'forecast.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for t in (1,2,3):
        print(t, {m:round(np.mean([r[m] for r in rows if r['step']==t]),5) for m in pred})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--test-only',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(3)
    root = run_folder(args.output)
    root.mkdir(exist_ok=True, parents=True)
    net = Policy().eval()
    net.load_state_dict(weights()['policy'])
    if not args.test_only:
        info = dict(device=args.device, version=str(torch.__version__), seed=SEED, trajectories=N_TRAIN,
                    epochs=EPOCHS, batch=BATCH, steps=H)
        t = perf_counter()
        z, act = training_pairs(net.to(args.device), args.device)
        if args.device == 'cuda':
            torch.cuda.synchronize()
        info['encode_s'] = perf_counter()-t
        print('Encoded', list(z.shape), info['encode_s'], flush=True)
        for m in ('one','three'):
            start = perf_counter()
            losses = fit(z,act,m,root)
            info[m] = dict(loss=losses, fit_s=perf_counter()-start)
            print(m,losses[0],losses[-1],info[m]['fit_s'],flush=True)
        (root/'training.json').write_bytes((json.dumps(info,indent=2,allow_nan=False)+'\n').encode())
    assess(net.cpu(), root)


if __name__ == '__main__':
    main()
