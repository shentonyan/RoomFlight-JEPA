"""Toy local control study, not Aersent. Requires a BF16 CUDA device for training."""
import json, time, math, sys, argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from sigreg import SIGReg
from artifacts import run_folder
from scene import dataset

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        conv=[]
        for a,b in ((3,32),(32,64),(64,128),(128,256)):
            conv.extend([nn.Conv2d(a,b,3,2,1,bias=False),nn.BatchNorm2d(b),nn.SiLU()])
        self.enc=nn.Sequential(*conv,nn.Flatten(),nn.Linear(3072,3072),nn.LayerNorm(3072),nn.GELU(),
            nn.Linear(3072,2496),nn.LayerNorm(2496),nn.GELU(),nn.Linear(2496,192))
        self.cmd=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,2))
        with torch.no_grad():
            self.cmd[1].weight.mul_(0.15)
            self.cmd[1].bias.zero_()
    def encode(self,frames):
        return self.enc(frames.float()/127.5-1)
    def steer(self,h,goals):
        return self.cmd(h).gather(1,goals[:,None]).flatten().float()
    def forward(self,frames,goals):
        return self.steer(self.encode(frames),goals).clamp(-1,1)

def train(mode,seed,data,epochs,batch,folder):
    torch.manual_seed(seed)
    net=Policy().cuda().to(memory_format=torch.channels_last)
    aux=nn.Sequential(nn.Linear(194,384),nn.GELU(),nn.Linear(384,192)).cuda()
    reg=SIGReg(num_proj=128).cuda()
    pars=list(net.parameters())+list(aux.parameters())
    opt=torch.optim.AdamW(pars,lr=0.00021,weight_decay=.015,fused=True)
    x,y,cmd,lab,ac=data
    N=len(lab)
    assert N%batch==0
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*(N//batch),eta_min=.00002)
    order=torch.Generator(device='cuda').manual_seed(seed+2026)
    nmodel=sum(p.numel() for p in net.parameters())
    print(mode,seed,'policy',nmodel,'aux',sum(p.numel() for p in aux.parameters()),flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    trace=[]
    for ep in range(epochs):
        scores=[]
        for ids in torch.randperm(N,generator=order,device='cuda').split(batch):
            opt.zero_grad(set_to_none=True)
            frames=torch.cat([x[ids],y[ids]],0).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',torch.bfloat16):
                z=net.encode(frames)
                h,future=z.chunk(2)
                u=net.steer(h,cmd[ids])
                pred=aux(torch.cat([h,ac[ids]],1)).float()
            # All arms execute same graph, including the future branch and regularizer.
            # BC excludes both terms by zero coefficients. Same BN batches across arms.
            supervised=F.mse_loss(u,lab[ids])
            zreg=reg(z.float().reshape(2,batch,192))
            pixels=F.adaptive_avg_pool2d(frames[batch:].float()/127.5-1,(8,8)).flatten(1)
            target=future.float()
            if mode=='pixel': target=pixels
            if mode=='shuffle': target=target.roll(1,0)
            loss_pred=F.mse_loss(pred,target)
            loss=supervised+(.01 if mode!='bc' else 0.)*zreg+(.15 if mode in ['jepa','pixel','shuffle'] else 0.)*loss_pred
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars,1.)
            opt.step()
            sched.step()
            scores.append(torch.stack([supervised.detach(),loss_pred.detach(),zreg.detach()]))
        torch.cuda.synchronize()
        mses=torch.stack(scores).mean(0).tolist()
        assert all(map(math.isfinite,mses))
        trace.append(mses)
        print('epoch',ep+1,'bc,pred,reg',*[round(z,5) for z in mses],'seconds',round(time.perf_counter()-start,2),flush=True)
    elapsed=time.perf_counter()-start
    rec=dict(method=mode,seed=seed,n_policy=nmodel,n_aux=sum(p.numel() for p in aux.parameters()),
        batch=batch,epochs=epochs,training_pairs=N,loss_history=trace,seconds=elapsed,
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1),
        peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20,1),
        effective_pairs_sec=round(epochs*N/elapsed,1),torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),python=sys.version.split()[0])
    stem=folder/f'{mode}-{seed}'
    torch.save({'policy':net.state_dict(),'aux':aux.state_dict()},stem.with_suffix('.pt'))
    stem.with_suffix('.json').write_text(json.dumps(rec,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33])
    p.add_argument('--modes',nargs='+',choices=['bc','reg','pixel','jepa','shuffle'],default=['bc','jepa','pixel','reg','shuffle'])
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--n',type=int,default=192)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--folder',type=Path,default=Path('runs'))
    args=p.parse_args()
    args.folder=run_folder(args.folder)
    args.folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    data=dataset(args.n,'cuda')
    print('data ready',len(data[0]),flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            train(mode,seed,data,args.epochs,args.batch,args.folder)
