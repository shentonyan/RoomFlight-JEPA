"""Batch-one CPU timing. Excludes scene rendering, physics and speech recognition."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from artifacts import REFERENCE, run_folder
from fly import load
from scene import render
from .flight import Controller, PLANNERS, rooms


@torch.inference_mode()
def measure(heads):
    torch.set_num_threads(3)
    net = load(REFERENCE/'jepa-11.pt', 'cpu')
    obs = torch.tensor(rooms('clean')[1:2])
    rgb = render(obs, obs[:,4], obs[:,5])
    goals = obs[:,10].long()
    vx = np.zeros(1)
    names = ['direct','hold','track','gru', *PLANNERS]
    rng = np.random.default_rng(708)
    actors = {m:Controller(m,'clean',1,heads) for m in names}
    durations = {m:[] for m in names}
    for step in range(330):
        for i in rng.permutation(len(names)):
            name = names[i]
            start = perf_counter_ns()
            actors[name].act(net,rgb,goals,vx)
            ms = (perf_counter_ns()-start)/1e6
            if step >= 30:
                durations[name].append(ms)
    times = {k:{'median_ms':round(float(np.median(a)),4),
                'p95_ms':round(float(np.quantile(a,.95)),4)} for k,a in durations.items()}
    return dict(threads=3, batch=1, samples=300, warmup=30, platform=platform.system(),
                torch=str(torch.__version__), times=times)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--heads', type=Path, default=Path(__file__).parent/'results')
    p.add_argument('--output', type=Path, default=Path('runs/directions'))
    args = p.parse_args()
    root = run_folder(args.output)
    root.mkdir(parents=True, exist_ok=True)
    results = measure(args.heads)
    (root/'latency.json').write_bytes((json.dumps(results,indent=2)+'\n').encode())
    print(results['times'])
