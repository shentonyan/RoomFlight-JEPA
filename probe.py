"""Independent matched action audit of training-only predictors, CPU by default.
This tests 400 ms kinematic forecasting, not a flight or a learned planner."""
from pathlib import Path
import torch
from torch import nn
from scene import layouts,render
import csv,sys
torch.set_num_threads(3)
from learn import Policy
from artifacts import run_folder, require_checkpoints

@torch.inference_mode()
def run(root):
    root=run_folder(root)
    require_checkpoints([root/f'{m}-{seed}.pt' for seed in (11,22,33) for m in ('jepa','shuffle')])
    # Independent generator seed. One image per layout, illumination balanced.
    s=torch.tensor(layouts(96,330141)[::4])
    s[:,9]=torch.arange(96)%2
    x=s[:,4]
    y=s[:,5]
    current=render(s,x,y)
    v=1.25
    worlds=torch.cat([current,render(s,x-.4*v,y+.4),render(s,x+.4*v,y+.4)])
    rows=[]
    for seed in (11,22,33):
        for m in ('jepa','shuffle'):
            ck=torch.load(root/f'{m}-{seed}.pt',map_location='cpu',weights_only=True)
            enc=Policy().eval()
            aux=nn.Sequential(nn.Linear(194,384),nn.GELU(),nn.Linear(384,192)).eval()
            enc.load_state_dict(ck['policy'])
            aux.load_state_dict(ck['aux'])
            h,fl,fr=enc.encode(worlds).chunk(3)
            def pred(speed): return aux(torch.cat((h,torch.tensor([speed,1.]).repeat(len(h),1)),1))
            pl,pr=pred(-v),pred(v)
            mse=lambda a,b: (a-b).square().mean(1)
            true=(mse(pl,fl)+mse(pr,fr))/2
            swapped=(mse(pl,fr)+mse(pr,fl))/2
            repeat=(mse(h,fl)+mse(h,fr))/2
            for j in range(len(s)):
                rows.append(dict(method=m,seed=seed,layout=j,true=float(true[j]),swapped=float(swapped[j]),
                              copy_current=float(repeat[j]),matched_win=int(true[j]<swapped[j])))
            print(seed,m,'correct pairing lower MSE',int((true<swapped).sum()),'of',len(s),
                  'correct',true.mean().item(),'swapped',swapped.mean().item(),'copy',repeat.mean().item())
    with (root/'probe.csv').open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('runs'))
