"""Generate paired flight/forecast summaries and join held-out commands to flown tasks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from artifacts import run_folder
from .flight import ALL, DROPS, PLAN, PLANNERS, SIZE

HERE = Path(__file__).resolve().parent
LANG = HERE / 'language'
REFERENCE = HERE / 'results'
OUTCOMES = ('success', 'collision', 'wrong', 'timeout')


def read_csv(file):
    with file.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def interval(d):
    rng = np.random.default_rng(75195)
    avg = d.reshape(len(d), -1).mean(axis=1)
    draws = rng.integers(0, len(d), (10000, len(d)))
    return np.quantile(avg[draws].mean(1), [.025, .975]).round(5).tolist()


def tasks(folder):
    main = {}
    geometry = {}
    for file in ('base', 'memory', 'planning', 'jitter', 'late'):
        for r in read_csv(folder/(file+'.csv')):
            policy = r.get('visual', 'bc' if r['method']=='bc' else 'jepa')
            method = 'direct' if r['method']=='bc' else r['method']
            c = r['condition']
            key = (int(r['layout']), int(r['left_lit']), r['goal'])
            config = tuple(r[k] for k in ('x0','y0','left_x','right_x','left_w','right_w','gain'))
            if geometry.setdefault((c, key), config) != config:
                raise ValueError('Non-matching geometry')
            cell = main.setdefault((c, policy, method), {})
            if key in cell or r['reason'] not in OUTCOMES or int(r['success']) != (r['reason']=='success'):
                raise ValueError('Invalid or duplicate flight')
            cell[key] = r['reason']
    grid = {(c, p, 'direct') for c in ALL for p in ('jepa','bc')}
    grid |= {(c, 'jepa', m) for c in DROPS for m in ('hold','track','gru')}
    grid |= {(c, 'jepa', m) for c in PLAN for m in PLANNERS}
    grid |= {(c, p, m) for c in ('jitter','late') for p in ('jepa','bc') for m in ('direct','hold','track','gru')}
    keys = [(i,b,g) for i in range(SIZE) for b in (0,1) for g in ('dark','lit')]
    if set(main)!=grid or any(set(group)!=set(keys) for group in main.values()):
        raise ValueError('Incomplete flight grid')
    report = []
    for (c,p,m), cell in sorted(main.items()):
        ref = main[c,p,'direct']
        d = np.array([int(cell[k]=='success')-int(ref[k]=='success') for k in keys]).reshape(SIZE,4)
        report.append(dict(scene=c, visual=p, method=m, n=len(keys),
                           **{reason:list(cell.values()).count(reason) for reason in OUTCOMES},
                           gained=int((d>0).sum()), lost=int((d<0).sum()),
                           delta_pp=round(d.mean()*100,3), ci95_pp=interval(100*d)))
    return main, report


def predictions(folder):
    rows = read_csv(folder/'forecast.csv')
    grid = {(light, speed, step, layout) for light in ('normal','dim') for speed in (.5,1.25,1.8)
            for step in range(1,4) for layout in range(128)}
    keys = {(r['exposure'],float(r['speed']),int(r['step']),int(r['layout'])) for r in rows}
    if grid != keys or len(keys)!=len(rows):
        raise ValueError('Bad forecast grid')
    out = []
    for step in range(1,4):
        block = sorted((r for r in rows if int(r['step']) == step),key=lambda r:int(r['layout']))
        v = {k:np.array([float(r[k]) for r in block]) for k in
             ('copy','original','one','three','one_swap','three_swap')}
        d = (v['three'] - v['one']).reshape(128,6)
        out.append(dict(seconds=round(step*.4,1), pairs=len(block),
                        **{k:float(x.mean()) for k,x in v.items()},
                        three_wins=int((d<0).sum()), three_minus_one_ci=interval(d),
                        relative_reduction_pct=round(100*(1-v['three'].mean()/v['one'].mean()),2)))
    return out


def commands():
    labels = read(LANG/'predictions.json')
    net = {x['id']:x for x in read(LANG/'intent_predictions.json')}
    if len(net)!=len(labels) or len(set(r['id'] for r in labels))!=len(labels):
        raise ValueError('Language set mismatch')
    for r in labels:
        x = net[r['id']]
        if any(r[k]!=x[k] for k in ('gold','text','family','split')):
            raise ValueError('Mismatched language gold label')
        r.update(text_net=x['text_net'],seen_train=x['seen_train'])
    return [r for r in labels if r['split']=='test']


def join(main, rows):
    # Deterministic post-processing only. Each first-leg geometry plays once
    # per lighting, followed by a DIFFERENT reset layout with flipped light.
    out = {}
    for name in ('text_exact','text_rule','text_net','tts_exact','tts_rule'):
        valid = [r for r in rows if r['gold']]
        accepted = [r for r in valid if r[name]]
        exact = [r for r in valid if r[name]==r['gold']]
        wrong = [r for r in rows if not r['gold'] and r[name]]
        scores = dict(total=len(rows),valid=len(valid),matched=len(exact),
                      rejected_valid=len(valid)-len(accepted),wrong_valid=len(accepted)-len(exact),
                      invalid=len(rows)-len(valid),false_accept=len(wrong),
                      hits_two=sum(len(r['gold'])==2 for r in exact),
                      n_two=sum(len(r['gold'])==2 for r in valid), joint={})
        for c in ('clean','shift','mixed'):
            for p in ('bc','jepa'):
                flights = main[c,p,'direct']
                completed = 0
                for r in exact:
                    for i in range(SIZE):
                        for b in (0,1):
                            ok = all(flights[(i+17*j)%SIZE,b^j,goal]=='success'
                                     for j,goal in enumerate(r[name]))
                            completed += int(ok)
                scores['joint'][c+'_'+p]=dict(complete=completed,possible=len(valid)*SIZE*2)
        out[name]=scores
    return out


def summarize(folder):
    main, report = tasks(folder)
    records = commands()
    return dict(flights=sum(map(len,main.values())), cells=report, forecast=predictions(folder),
                language=join(main, records), language_unseen=join(main,[r for r in records if not r['seen_train']]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=REFERENCE)
    p.add_argument('--output',type=Path,default=Path('runs/directions'))
    args=p.parse_args()
    result = summarize(args.source)
    dest = run_folder(args.output)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'summary.json').write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
    if args.source.resolve()==REFERENCE and read(REFERENCE/'summary.json')!=result:
        raise ValueError('Reference summary drift')
    print('Verified', result['flights'], 'flight outcomes across', len(result['cells']), 'cells.')
