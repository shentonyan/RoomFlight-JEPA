"""Paired two-door indoor benchmark. Right-handed metres, +y is forward."""
import numpy as np
import torch
from functools import lru_cache

def layouts(count,seed):
    # One row per episode; same geometry, starts and lighting/goal factorial.
    r=np.random.default_rng(seed)
    def un(a,b): return r.uniform(a,b,count)
    s=np.column_stack([-un(1.15,2.68),un(1.15,2.68),un(1.12,1.72),un(1.12,1.72),
                       un(-.6,.6), un(-6.15,-5.05),un(.82,1.13),un(-.055,.055),un(0,1)])
    s=np.repeat(s,4,axis=0)
    # 0 = dark, 1 = lit. Order dark-lit for each of two left-room states.
    return np.column_stack([s,np.tile([0,0,1,1],count),np.tile([0,1,0,1],count)]).astype('f')

def doors(s):
    return [dict(x=float(s[i]),w=float(s[i+2]),lit=bool(int(s[9])^i)) for i in range(2)]

@lru_cache(None)
def rays(h,w,device):
    x=(torch.arange(w,device=device)[None,None,:]+.5-w/2)/(.54*w)
    z=(h/2-torch.arange(h,device=device)[None,:,None]-.5)/(.54*w)
    return x,z

def render(s,x,y,h=48,w=64,z=None):
    """Stabilized perspective camera. Analytic pinhole intersections; no ID channels."""
    dev=s.device
    dx,dz=rays(h,w,dev)
    def v(a): return a.reshape(-1,1,1)
    x,y=v(x),v(y)
    z=torch.full_like(y,1.4) if z is None else v(z)
    l,r,wl,wr,_,_,gain,tone,phase,lit,_goal=[v(u) for u in s.T]
    d=-y
    wx=x+d*dx
    wz=z+d*dz
    gap=torch.minimum((wx-l).abs()-wl/2,(wx-r).abs()-wr/2)
    inroom=(y>=0)|((gap<0)&(wz<2.45)&(wz>0))
    left=torch.where(y>=0,x,wx)<0
    warm=(lit>.5)==left
    td=torch.where(dz>0,(3-z)/dz,-z/dz)
    side=torch.where(dx>0,(4-x)/dx,(-4-x)/dx)
    split=(-x/dx)
    split=torch.where((split>=d.clamp_min(0))&inroom,split,100.)
    back=torch.where(inroom,3-y,d)
    t=torch.minimum(torch.minimum(td,side),torch.minimum(split,back))
    X=x+dx*t
    Y=y+t
    Z=z+dz*t
    inside=Y>.0001
    floor=(td==t)&(dz<0)
    ceil=(td==t)&(dz>0)
    front=(back==t)&(~inroom)
    trim=front&(((gap<.105)&(wz<=2.55))|(wz<.095))
    tile=((torch.remainder(X+phase,.72)<.025)|(torch.remainder(Y,.72)<.025))
    panel=(torch.remainder(X+phase,2.)>.48)&(torch.remainder(X+phase,2.)<1.52)&(torch.remainder(Y,2.4)<.38)
    # Decorative details represent surfaces only, not the task label.
    a=.64+.05*torch.sin(X*1.6+phase)+.017*Z
    a=torch.where(~front,a*.81,a)
    a=torch.where(floor,.49-.11*tile+.05*torch.cos(Y*3),a)
    a=torch.where(ceil,.76+.20*panel,a)
    a=torch.where((Z<.10)&(~floor),.24,a)
    a=torch.where(trim,.18,a)
    a=torch.where(inside,torch.where(warm,.86+.18*(a-.45),.10+.19*a),a)
    accent=inside&warm
    # Lamp panel on the room's far wall
    lamp=(back==t)&inside&((X.abs()-1.92).abs()<.54)&((Z-2.1).abs()<.19)
    a=torch.where(lamp,torch.where(warm,1.25,.34),a)
    a=a*gain*(1-.05*dx.square()-.035*dz.square())
    rgb=torch.stack([a*(.94+tone+.24*accent),a,a*(1.065-tone-.36*accent)],1)
    return (rgb.clamp(0,1)*255+.5).to(torch.uint8)

def dataset(n,dev):
    s=torch.tensor(layouts(n,4183),device=dev)
    rng=torch.Generator(device=dev).manual_seed(330)
    goal=s[:,10].long()
    target=torch.where(s[:,9]==goal,s[:,0],s[:,1])
    x,y=s[:,4],s[:,5]
    data=[]
    # 12 observations with perturbed lateral states to teach recovery.
    for k in range(12):
        vx=((target-x)*1.85).clamp(-1.8,1.8)
        xn=x+.4*vx+.14*torch.randn(x.shape,generator=rng,device=dev)
        yn=y+.4
        data.append((render(s,x,y),render(s,xn,yn),goal,vx/1.8,torch.stack([vx,torch.ones_like(vx)],-1)))
        x,y=xn,yn
    return tuple(torch.cat(a) for a in zip(*data))
