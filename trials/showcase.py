"""Offline command-to-episode demo, with optional matched comparison. Never opens a mic."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from artifacts import REFERENCE, run_folder
from fly import ROOT, fly, load
from .flight import ALL, Controller, PLANNERS, rooms
from .language import Mandarin, GRAMMAR, read
from .intent_net import IntentParser

NAMES = dict(direct='无记忆', hold='保持指令', track='速度推算', gru='GRU 记忆',
             analytic='解析规划', original='原预测头规划', one='单步规划', three='三步规划')
SCENES = dict(clean='普通环境',shift='暗光窄门',burst='两次丢帧',long='连续丢帧 3 秒',mixed='暗光窄门＋两次丢帧')


def record(net, goal, layout, left, method, condition, visual, text, stage):
    row = rooms(condition)[layout*4 + int(left)*2 + int(goal=='lit')]
    ctrl = Controller(method,condition,1,Path(__file__).parent/'results')
    ep = fly(net,np.stack([row]),'cpu',record=True,controller=ctrl)[0]
    for i, frame in enumerate(ep['frames']):
        frame['drop'] = not ctrl.available(i)
        if frame['drop']:
            # No pixels were delivered to the controller at this tick.
            frame['raw'] = frame['rgb'] = 'data:image/gif;base64,R0lGODlhAQABAIAAABYuOAAAACH5BAEAAAEALAAAAAABAAEAAAICRAEAOw=='
    tab = stage if stage else NAMES[method]
    ep.update(text=text, confidence=None, wav='',method=visual.upper()+' · '+NAMES[method],
              goal=goal,layout=layout,success=bool(ep['success']),tab=tab)
    return ep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sentence',default='请飞进亮灯的房间')
    p.add_argument('--parser',choices=['rule','net'],default='rule')
    p.add_argument('--scene',choices=ALL,default='mixed')
    p.add_argument('--layout',type=int,choices=range(48),default=10)
    p.add_argument('--visual',choices=('jepa','bc'),default='jepa')
    p.add_argument('--methods',nargs='+',choices=list(NAMES),default=None)
    p.add_argument('--output',type=Path,default=Path('runs/example.html'))
    args = p.parse_args()
    torch.set_num_threads(3)
    goals = (Mandarin(read(GRAMMAR)).parse(args.sentence) if args.parser=='rule'
             else IntentParser()(args.sentence))
    if not goals:
        p.error('未能确认目标，未执行。No simulation was run.')
    methods = args.methods or (['direct','gru'] if len(goals)==1 else ['gru'])
    if len(set(methods))!=len(methods) or len(goals)*len(methods)>2:
        p.error('Use up to two different methods for one leg, or one method for two legs.')
    if args.visual=='bc' and set(methods).intersection(PLANNERS):
        p.error('Planning heads were trained in the JEPA-11 feature space only.')
    out = run_folder(args.output)
    if out.suffix.lower()!='.html' or out==ROOT/'template.html':
        p.error('Use a new HTML filename under runs/.')
    net = load(REFERENCE/(args.visual+'-11.pt'),'cpu')
    episodes = []
    for j, goal in enumerate(goals):
        for method in methods:
            ep = record(net,goal,(args.layout+17*j)%48,j==1,method,args.scene,args.visual,args.sentence,
                        f'第 {j+1} 段' if len(goals)>1 else '')
            print(ep['tab'], ep['layout'], goal, ep['reason'])
            episodes.append(ep)
    summary = SCENES[args.scene]+' · '+('独立重置，切换上方标签看各段' if len(goals)>1 else
             f'布局 {args.layout} · 10 Hz · 丢帧时没有图像输入')
    payload = json.dumps(dict(episodes=episodes,summary=summary),ensure_ascii=False,
                         allow_nan=False,default=float).replace('<',r'\u003c')
    template = (ROOT/'template.html').read_text(encoding='utf8')
    template = template.replace('合成语音 ·',('规则解析' if args.parser=='rule' else '字符 GRU')+' ·')
    template = template.replace('语音识别结果','文字任务').replace('识别口令','输入文字')
    template = template.replace('<div class="hud">','<div id="offline">相机丢帧 · 无画面</div><div class="hud">')
    template = template.replace('</style>','''#offline{position:absolute;inset:0;display:none;align-items:center;justify-content:center;background:#142f39;color:white;font-size:20px}
</style>''')
    template = template.replace("    last=i;", "    $('offline').style.display=f.drop?'flex':'none';\n    last=i;")
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(template.replace('__REPLAY_JSON__',payload).encode('utf8'))


if __name__=='__main__':
    main()
