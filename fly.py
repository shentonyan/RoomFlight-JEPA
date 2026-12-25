"""Local evaluation/replay. No connection to real flight hardware."""
from pathlib import Path
import csv, io, base64, time, argparse, subprocess, json, sys
import torch, numpy as np
from PIL import Image
from learn import Policy
from scene import layouts,doors,render
from physics import Quad
from artifacts import run_folder, require_checkpoints

ROOT=Path(__file__).resolve().parent

def scenario(count,kind='id'):
    s=layouts(count,95077 if kind=='shift' else 72041)
    if kind=='shift':
        # Separate test: darker exposure + narrower doors; changes are joint.
        s[:,2:4]=.82+(s[:,2:4]-1.12)*.45
        s[:,6]*=.62
    return s

def load(path,device):
    policy=Policy()
    ck=torch.load(path,map_location='cpu',weights_only=True)
    policy.load_state_dict(ck['policy'])
    return policy.eval().to(device)

def png(img):
    f=io.BytesIO()
    Image.fromarray(img.permute(1,2,0).cpu().numpy()).save(f,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()

@torch.inference_mode()
def fly(net,sc,device,record=False,masked=False,controller=None):
    # Direct velocities from the model are lateral only. The common autopilot
    # uses a known start and ideal odometry; it never accesses the correct side.
    env=[Quad(float(s[4]),float(s[5]),doors(s)) for s in sc]
    n=len(env)
    tracker=[[] for _ in env]
    obs=torch.tensor(sc,device=device)
    cmd=obs[:,10].long()
    if masked: cmd=torch.zeros_like(cmd)
    done=np.full(n,False)
    stable=np.zeros(n,dtype=int)
    step_num=np.zeros(n,dtype=int)
    reason=['timeout']*n
    for k in range(100):
        pose=np.array([[q.x,q.y,q.z] for q in env],dtype='f')
        p=torch.tensor(pose,device=device)
        rgb=render(obs,p[:,0],p[:,1],z=p[:,2])
        if controller is None:
            vx=net(rgb,cmd).cpu().numpy()*1.8
        else:
            # A simulated transport outage withholds the image from the controller.
            visible=controller.available(k)
            velocity=np.array([q.vx for q in env])
            vx=controller.act(net, rgb if visible else None, cmd, velocity)
            if vx.shape != (n,) or not np.isfinite(vx).all():
                raise ValueError("Invalid controller output")
        if record:
            viz=render(obs,p[:,0],p[:,1],h=288,w=384,z=p[:,2])
        for i,q in enumerate(env):
            if done[i]: continue
            step_num[i]=k
            if record:
                tracker[i].append(dict(t=round(k*.1,2),x=q.x,y=q.y,z=q.z,vx=q.vx,vy=q.vy,rgb=png(viz[i]),raw=png(rgb[i])))
            if q.collision:
                reason[i]='collision'
                done[i]=True
                continue
            hold=(q.y>=1.0 and abs(q.vx)<.12 and abs(q.vy)<.12 and abs(q.z-1.4)<.1)
            stable[i]=stable[i]+1 if hold else 0
            if stable[i]>=6:
                # Physics enforces crossing the actual opening without touching the wall.
                islit=bool(sc[i,9]) if q.x<0 else not bool(sc[i,9])
                reason[i]='success' if islit==bool(sc[i,10]) else 'wrong'
                done[i]=True
                continue
            if k<99:
                q.step(float(vx[i]) if q.y<-.75 else 0.,1.0 if q.y<1.12 else 0.)
        if done.all(): break
    rows=[]
    for i,(q,s) in enumerate(zip(env,sc)):
        row=dict(layout=i//4,left_lit=int(s[9]),goal='lit' if s[10] else 'dark',
                 x0=s[4],y0=s[5],left_x=s[0],right_x=s[1],left_w=s[2],right_w=s[3],gain=s[6],
                 reason=reason[i],success=int(reason[i]=='success'),last_x=q.x,last_y=q.y,
                 seconds=round(step_num[i]*.1,2))
        if record:row.update(doors=doors(s),frames=tracker[i])
        rows.append(row)
    return rows

def evaluate(args):
    args.folder=run_folder(args.folder)
    paths=[args.folder/(m+'-'+str(seed)+'.pt') for seed in args.seeds for m in args.methods]
    require_checkpoints(paths)
    for n,path in enumerate(paths):
        mode,seed=path.stem.split('-')
        t=time.perf_counter()
        net=load(path,args.device)
        for kind in ['id','shift']+(['mask'] if mode=='jepa' else []):
            rows=fly(net,scenario(args.count,kind),args.device,masked=kind=='mask')
            for row in rows:
                row.update(method=mode,seed=int(seed),condition=kind)
            with (args.folder/'episodes.csv').open('w' if n==0 and kind=='id' else 'a',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                if not f.tell(): writer.writeheader()
                writer.writerows(rows)
            print(path.name,kind,len(rows),[sum(r['reason']==j for r in rows) for j in ('success','collision','wrong','timeout')],round(time.perf_counter()-t,2),flush=True)

def speech(opt):
    if sys.platform != 'win32':
        raise RuntimeError('Speech needs Windows and the zh-CN desktop recognizer. Use --intent lit or --intent dark on any platform.')
    cmd=['powershell.exe','-NoProfile','-NonInteractive','-File',str(ROOT/'voice'/'voice.ps1')]+opt
    proc=subprocess.run(cmd,stdout=subprocess.PIPE,check=False)
    msg=json.loads(proc.stdout.decode('utf-8-sig'))
    if proc.returncode or not msg['ok']: raise RuntimeError(msg)
    return msg

def replay(args):
    output=run_folder(args.output)
    if output.suffix.lower() != '.html' or output in {
        ROOT/'template.html', ROOT/'demos/RoomFlight.html', ROOT/'demos/RoomFlight-Compare.html'
    }:
        raise ValueError('Use a new HTML filename, e.g. runs/replay.html')
    output.parent.mkdir(parents=True,exist_ok=True)
    voices=[]
    if args.intent:
        sources=[]
        voices.append(dict(goal=args.intent, text='飞进亮灯的房间' if args.intent=='lit' else '飞进关灯的房间',
                           confidence=None, wav=''))
    elif args.mic: sources=[None]
    elif args.wav: sources=[args.wav]
    else: sources=[ROOT/'voice'/(j+'.wav') for j in (['lit'] if args.compare else ['lit','dark'])]
    for src in sources:
        voice=speech(['-Mic'] if src is None else ['-Wav',str(Path(src).resolve())])
        voice['wav']='' if src is None else 'data:audio/wav;base64,'+base64.b64encode(Path(src).read_bytes()).decode()
        print(voice['text'],voice['goal'],voice['confidence'])
        voices.append(voice)
    cases=scenario(48,args.condition)
    samples=[]
    for v in voices:
        row=cases[4*args.layout+2*int(args.left_lit)+int(v['goal']=='lit')].copy()
        samples.append(row)
    episodes=[]
    for path in ([args.checkpoint,args.compare] if args.compare else [args.checkpoint]):
        net=load(path,args.device)
        method={'jepa':'BC + JEPA','bc':'BC','reg':'BC + SIGReg','pixel':'BC + SIGReg + RGB','shuffle':'打乱未来'}.get(path.stem.split('-')[0],path.stem)
        results=fly(net,np.stack(samples),args.device,record=True)
        for ep,v in zip(results,voices):
            ep.update(v,layout=args.layout,method=method,success=bool(ep['success']))
            if args.compare: ep['tab']=method
            print(method,ep['goal'],ep['reason'],ep['seconds'])
        episodes.extend(results)
    summary='布局 '+str(args.layout)+' · 10 Hz · 默认显示同位姿重绘，可切换至实际输入'
    if args.condition=='shift': summary='加暗与窄门 · '+summary
    blob=json.dumps(dict(episodes=episodes,summary=summary),ensure_ascii=False,default=float,allow_nan=False)
    html=(ROOT/'template.html').read_text(encoding='utf-8').replace('__REPLAY_JSON__',blob.replace('<', r'\u003c'))
    if args.wav or args.mic: html=html.replace('合成语音','输入语音')
    if args.intent:
        html=html.replace('合成语音 ·', '直接指定意图 · 跳过语音识别 ·').replace('语音识别结果','目标意图').replace('识别口令','指定口令')
    if args.compare: html=html.replace('室内飞行仿真回放','同一口令的对照回放')
    output.write_text(html,encoding='utf8')
    print('Saved', output)
    if args.open:
        import webbrowser
        webbrowser.open(args.output.resolve().as_uri())

if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--folder',type=Path,default=Path('runs'))
    p.add_argument('--count',type=int,default=48)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33])
    p.add_argument('--methods',nargs='+',choices=['bc','jepa','reg','pixel','shuffle'],default=['bc','jepa','reg','pixel','shuffle'])
    p.add_argument('--checkpoint',type=Path,default=ROOT/Path('matched/jepa-11.pt'))
    p.add_argument('--compare',type=Path)
    p.add_argument('--condition',choices=['id','shift'],default='id')
    p.add_argument('--layout',type=int,choices=range(48),default=0)
    p.add_argument('--output',type=Path,default=Path('replay.html'))
    p.add_argument('--open',action='store_true')
    v=p.add_mutually_exclusive_group()
    v.add_argument('--mic',action='store_true')
    v.add_argument('--wav',type=Path)
    v.add_argument('--intent',choices=['lit','dark'],help='Pass a known goal instead of recognizing speech')
    p.add_argument('--left-lit',action='store_true',help='Place the light on the left instead of right')
    args=p.parse_args()
    if args.count < 1 or min(args.seeds)<0 or len(set(args.seeds))!=len(args.seeds) or len(set(args.methods))!=len(args.methods):
        p.error('Use a positive layout count, nonnegative seeds and distinct seeds and methods.')
    if args.evaluate and (args.intent or args.mic or args.wav or args.compare or args.left_lit):
        p.error('Speech, direct intents, lighting and comparisons apply to individual replays only.')
    if args.evaluate: evaluate(args)
    else: replay(args)
