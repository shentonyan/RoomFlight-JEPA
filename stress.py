"""Post-hoc test on independent layouts. Keep maps fixed; vary exposure and width separately."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
from fly import fly, load
from scene import layouts
from artifacts import run_folder, require_checkpoints
if __name__=='__main__':
    torch.set_num_threads(2)
    seed=int(sys.argv[1])
    folder=run_folder(sys.argv[2] if len(sys.argv)>2 else 'runs')
    require_checkpoints([folder/f'{m}-{seed}.pt' for m in ['bc','jepa']])
    # All 4 factors for every map, task and seed. New independent generator.
    base=layouts(24,184732)
    rows=[]
    for m in ['bc','jepa']:
        net=load(folder/f'{m}-{seed}.pt','cpu')
        for kind in ('plain','narrow','dim','both'):
            s=base.copy()
            if kind in ('narrow','both'): s[:,2:4]=.82+(s[:,2:4]-1.12)*.45
            if kind in ('dim','both'): s[:,6]*=.62
            trials=fly(net,s,'cpu')
            for r in trials:r.update(method=m,seed=seed,condition=kind)
            rows.extend(trials)
            print(seed,m,kind,sum(r['success'] for r in trials),len(trials),flush=True)
    with (folder/f'stress-{seed}.csv').open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
