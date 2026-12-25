"""Recompute the controlled study from CSV with the Python standard library and NumPy."""
import argparse
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from artifacts import run_folder

ARCHIVE = Path(__file__).resolve().parent/'results'
LAYOUTS = 48
LEVELS = ('clean','shift')
OUTCOMES = ('success','wrong','timeout','collision')
MODELS = ('direct','one','three','sim','sim_free','kin')
RNG = np.random.default_rng(7284)
DRAW = RNG.integers(0, LAYOUTS, size=(10000,LAYOUTS))
WEIGHTS = np.array([np.bincount(row,minlength=LAYOUTS) for row in DRAW],dtype='f8')


def read(p):
    with p.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def key(r):
    return (r['condition'],int(r['layout']),int(r['left_lit']),r['goal'])


def grid():
    return {(c,l,b,g) for c in LEVELS for l in range(LAYOUTS) for b in (0,1) for g in ('lit','dark')}


def clean(x):
    return round(float(x),7) if x is not None and np.isfinite(x) else None


def contrast(rows, a, b,scale=100):
    """Bootstrap a paired difference over layouts, retaining conditions and repeated observations."""
    subset=[r for r in rows if r[a] is not None and r[b] is not None]
    if not subset:
        return dict(n=0,layouts=0,delta=None,ci=None)
    delta = scale*np.array([float(r[a])-float(r[b]) for r in subset])
    ids = [int(r['layout']) for r in subset]
    sums = np.bincount(ids,weights=delta,minlength=LAYOUTS)
    counts = np.bincount(ids,minlength=LAYOUTS)
    denom = np.einsum('ij,j->i',WEIGHTS,counts)
    ok = denom>0
    boot = np.einsum('ij,j->i',WEIGHTS,sums)[ok]/denom[ok]
    interval = [clean(x) for x in np.quantile(boot,[.025,.975])]
    return dict(n=len(subset),layouts=len(set(ids)),delta=clean(delta.mean()),ci=interval)


def rank(score, success):
    """Fraction of success/failure pairs with lower cost for success, plus half ties."""
    if success.all() or not success.any():
        return None
    d = score[success,None] - score[~success][None,:]
    return float(((d<0)+.5*(d==0)).mean())


def parent(rows):
    rows = sorted(rows,key=lambda r:int(r['slot']))
    base = rows[0]
    p = dict(condition=base['condition'],layout=int(base['layout']),left_lit=int(base['left_lit']),
             goal=base['goal'],tick=int(base['tick']),n=len(rows))
    def f(col):
        return np.array([float(r[col]) if r[col] else np.nan for r in rows],dtype='f4')
    raw = np.flatnonzero(f('raw'))
    if len(raw)!=1 or set(range(9)) - set(f('slot')) or len(set(f('speed')))!=len(rows):
        raise ValueError('Candidate grid must include direct and all nine distinct fixed speeds')
    if not (9<=len(rows)<=10 and all(r[t] in OUTCOMES for r in rows for t in ('hold','pulse'))):
        raise ValueError('Invalid terminal outcome or count')
    for k in ('x','y','vx'):
        if np.ptp(f(k))!=0:
            raise ValueError('Different physical start in the same parent')
    if np.any(f('pulse_active')!=1):
        raise ValueError('No pulse control authority')
    u=f('speed')
    penalty = f('penalty')
    np.testing.assert_allclose(penalty,.25*(u-u[raw[0]])**2,rtol=1e-6,atol=1e-8)
    scores={'direct':penalty,'one':f('one')+penalty,'three':f('three')+penalty,
            'sim':f('sim')+penalty,'sim_free':f('sim'),'kin':f('kin')+penalty}
    if not all(np.isfinite(scores[k]).all() for k in ('one','three')):
        raise ValueError('Missing model cost')
    for model in MODELS:
        cost = scores[model]
        pick = int(cost.argmin()) if np.isfinite(cost).all() else None
        p[model+'_slot']=int(rows[pick]['slot']) if pick is not None else None
        for label in ('hold','pulse'):
            ok = np.array([r[label]=='success' for r in rows])
            p[label+'_ok']=int(ok.sum())
            p[label+'_'+model]=int(ok[pick]) if pick is not None else None
            p[label+'_rank_'+model]=rank(cost,ok) if pick is not None else None
    if p['direct_slot']!=int(rows[raw[0]]['slot']):
        raise ValueError('Prior did not reproduce the direct action')
    p['hold_to_pulse_fail']=sum(r['hold']=='success' and r['pulse']!='success' for r in rows)
    p['pulse_to_hold_fail']=sum(r['pulse']=='success' and r['hold']!='success' for r in rows)
    for tgt in ('sim','kin'):
        valid=np.isfinite(scores[tgt])
        p[tgt+'_full']=int(valid.all())
        for m in ('one','three','copy','kin'):
            if m==tgt:
                continue
            errors = np.stack([f(f'{m}_{tgt}_{t}') for t in (4,8,12)],axis=1)
            p[m+'_to_'+tgt] = clean(errors.mean()) if np.isfinite(errors).all() else None
            for j,t in enumerate((4,8,12)):
                p[f'{m}_to_{tgt}_{t}'] = clean(errors[:,j].mean()) if np.isfinite(errors[:,j]).all() else None
    return p


def avg(rows,col):
    v=[r[col] for r in rows if r[col] is not None]
    return clean(np.mean(v)) if v else None


def paired(rows,a,b):
    use=[r for r in rows if r[a] is not None and r[b] is not None]
    return dict(**contrast(rows,a,b),a=sum(int(r[a]) for r in use),b=sum(int(r[b]) for r in use),
                gained=sum(r[a]>r[b] for r in use),lost=sum(r[a]<r[b] for r in use))


def group(rows):
    report = dict(n=len(rows),candidates=sum(r['n'] for r in rows),
                  full_sim=sum(r['sim_full'] for r in rows),full_kin=sum(r['kin_full'] for r in rows),
                  hold_to_pulse_fail=sum(r['hold_to_pulse_fail'] for r in rows),
                  pulse_to_hold_fail=sum(r['pulse_to_hold_fail'] for r in rows))
    complete = [r for r in rows if r['sim_full'] and r['kin_full']]
    report['both_full']=len(complete)
    for target in ('sim','kin'):
        sub=[r for r in rows if r[target+'_full']]
        report['mse_'+target]={m:[avg(sub,m+'_to_'+target+t) for t in ('_4','_8','_12','')]
                                for m in ('one','three','copy')}
        report['mse_'+target]['three_minus_one']=contrast(sub,'three_to_'+target,'one_to_'+target,1)
    # Same tasks AND the same candidate slots when the two environment models are compared.
    report['mse_matched']={}
    for t in ('_4','_8','_12',''):
        report['mse_matched'][t or 'mean']={}
        for target in ('kin','sim'):
            one='one_to_'+target+t
            three='three_to_'+target+t
            report['mse_matched'][t or 'mean'][target]=dict(one=avg(complete,one),
                     three=avg(complete,three), copy=avg(complete,'copy_to_'+target+t),
                     diff=contrast(complete,three,one,1))
        report['mse_matched'][t or 'mean']['sim']['kin'] = avg(complete,'kin_to_sim'+t)
    for label in ('hold','pulse'):
        t = label+'_'
        rank_key=t+'rank_'
        mixed=[r for r in rows if 0<r[t+'ok']<r['n']]
        no=sum(r[t+'ok']==0 for r in rows)
        yes=sum(r[t+'ok']==r['n'] for r in rows)
        detail = dict(all_fail=no,all_pass=yes,mixed=len(mixed),
                      choice={m:paired(rows,t+m,t+'direct') for m in MODELS},
                      rank={m:avg(rows,rank_key+m) for m in MODELS},
                      rank_common={m:avg(complete,rank_key+m) for m in MODELS},
                      rank_common_n=sum(0<r[t+'ok']<r['n'] for r in complete))
        for a,b in [('three','one'),('sim','three'),('sim_free','sim'),('kin','three')]:
            detail[a+'_minus_'+b]=paired(rows,t+a,t+b)
            detail['rank_'+a+'_minus_'+b]=contrast(rows,rank_key+a,rank_key+b,1)
        if no+yes+len(mixed)!=len(rows):
            raise ValueError('Missing success partition')
        report[label]=detail
    return report


def directions(records,source):
    # At t=0, the two possible openings are strictly on opposite sides of the start.
    # Labels for analysis only. No actual room geometry enters the controller.
    tasks = {(key(r),r['method']):r['reason'] for r in read(source/'online.csv')}
    start = defaultdict(list)
    for r in records:
        if int(r['tick'])==0:
            start[key(r)].append(r)
    variants = [('direct',None,.25),('one','one',.25),('three','three',.25),
                ('no_prior','three',0.),('strong_prior','three',1.),
                ('sim','sim',.25),('sim_free','sim',0.),('kin','kin',.25)]
    result = {c:{} for c in LEVELS}
    for (c,l,b,g),rows in start.items():
        sign = -1 if bool(b)==(g=='lit') else 1
        vel = np.array([float(r['speed']) for r in rows])
        penalty = np.array([float(r['penalty']) for r in rows],dtype='f4')
        for name,head,lam in variants:
            cells = result[c].setdefault(name,dict(toward=0,away=0,idle=0,
                                         wrong_after_away=0,wrong_after_idle=0,wrong_after_toward=0))
            cost = penalty*(lam/.25)
            if head:
                if any(not r[head] for r in rows):
                    raise ValueError('Incomplete initial lookahead')
                cost += np.array([float(r[head]) for r in rows],dtype='f4')
            move = vel[cost.argmin()]*sign
            label = 'toward' if move>0 else ('away' if move<0 else 'idle')
            cells[label]+=1
            if ((c,l,b,g),name) in tasks:
                cells['wrong_after_'+label] += int(tasks[(c,l,b,g),name]=='wrong')
            else:
                for k in ('wrong_after_away','wrong_after_idle','wrong_after_toward'):
                    cells[k]=None
    return result


def branch_results(source):
    by = defaultdict(list)
    records=read(source/'branches.csv')
    for r in records:
        by[key(r)+(int(r['tick']),)].append(r)
    if set(by)!={x+(t,) for x in grid() for t in (0,32)}:
        raise ValueError('Incomplete snapshots')
    states=[parent(rows) for rows in by.values()]
    out={'all':group(states)}
    for t in (0,32):
        sub=[r for r in states if r['tick']==t]
        out[str(t)]=group(sub)
        for c in LEVELS:
            out[c+'_'+str(t)] = group([r for r in sub if r['condition']==c])
    out['controllable_ticks']=dict(Counter(r['hold_active'] for r in records))
    out['directions']=directions(records,source)
    out['goal_pairs']=goal_pairs(records)
    for t in (0,32):
        pairs = [x for x in records if int(x['tick'])==t and x['sim_x_12'] and abs(float(x['speed']))>1.79]
        error = [abs(float(x['sim_x_12'])-float(x['x'])-float(x['speed'])*1.2) for x in pairs]
        out[str(t)]['fast_displacement']=dict(n=len(pairs),mae=clean(np.mean(error)) if error else None)
    return states,out


def goal_pairs(records):
    """At a fixed initial image, constrain both instructions to the same nine grid actions."""
    tasks = defaultdict(dict)
    for r in records:
        j = int(r['slot'])
        if int(r['tick']) or j>=9:
            continue
        group = tasks[key(r)]
        if j in group or j<0 or r['hold'] not in OUTCOMES or abs(float(r['speed'])-.45*(j-4))>1e-6:
            raise ValueError('Invalid grid cell')
        group[j] = r
    if set(tasks)!=grid() or any(len(v)!=9 for v in tasks.values()):
        raise ValueError('Incomplete goal-pair grid')
    output = {}
    for c in LEVELS:
        paired_rows = []
        models = ('prior','three_free','three','sim_free','sim')
        for layout in range(LAYOUTS):
            for b in (0,1):
                entry = dict(layout=layout)
                # Order by requested physical side: left, right. Illumination swaps these goals.
                goals = ('lit','dark') if b else ('dark','lit')
                rows = [[tasks[c,layout,b,g][j] for j in range(9)] for g in goals]
                ok = np.array([[r['hold']=='success' for r in block] for block in rows])
                target = np.array([[-1],[1]]) * np.arange(-4,5) > 0
                entry['solvable'] = int(ok.any(axis=1).all())
                entry['solvable_toward'] = int((target & ok).any(axis=1).all())
                def col(k):
                    return np.array([[r[k] for r in block] for block in rows],dtype='f4')
                for name in models:
                    costs = col('penalty') if name=='prior' else col(name.split('_')[0])
                    if name in ('three','sim'):
                        costs += col('penalty')
                    if not np.isfinite(costs).all():
                        raise ValueError('Incomplete scores at time zero')
                    left,right = costs.argmin(axis=1)
                    tie = ((costs==costs.min(axis=1,keepdims=True)).sum(axis=1)>1).any()
                    entry[name] = int(ok[0,left] and ok[1,right])
                    entry[name+'_single'] = int(ok[0,left])+int(ok[1,right])
                    entry[name+'_toward'] = int(left<4<right)
                    entry[name+'_away'] = int(left>4>right)
                    entry[name+'_same'] = int(left==right)
                    entry[name+'_ties'] = int(tie)
                paired_rows.append(entry)
        output[c] = dict(n=len(paired_rows),**{k:sum(r[k] for r in paired_rows)
                         for k in paired_rows[0] if k!='layout'})
        for a,b in (('three','prior'),('sim','prior'),('three','three_free'),('sim','sim_free')):
            output[c][a+'_minus_'+b] = paired(paired_rows,a,b)
    return output


def online(source,phase=False):
    rows = read(source/('phase.csv' if phase else 'online.csv'))
    models = ('direct','three','delay','early') if phase else (
        'direct','one','three','no_prior','strong_prior','reverse','short')
    table = defaultdict(dict)
    configs = {}
    for r in rows:
        k=key(r)
        cfg=tuple(r[q] for q in ('x0','y0','left_x','right_x','left_w','right_w','gain'))
        if configs.setdefault(k,cfg)!=cfg or r['method'] in table[k]:
            raise ValueError('Mismatched or duplicate online task')
        if int(r['success'])!=(r['reason']=='success') or r['reason'] not in OUTCOMES:
            raise ValueError('Incorrect outcome')
        table[k][r['method']]=int(r['success'])
    if set(table)!=grid() or any(set(t)!=set(models) for t in table.values()):
        raise ValueError('Incomplete closed-loop grid')
    report = {}
    for c in LEVELS:
        subset=[dict(layout=k[1],**d) for k,d in table.items() if k[0]==c]
        report[c]={}
        for m in models:
            relevant=[r for r in rows if r['condition']==c and r['method']==m]
            report[c][m]=dict(outcomes=dict(Counter(r['reason'] for r in relevant)),
                vs_direct=paired(subset,m,'direct'),vs_three=paired(subset,m,'three'))
    return report,table


def study(source):
    states,branches=branch_results(source)
    loop, tasks=online(source)
    phase,_=online(source,True)
    # If we issue the raw action for one tick and then continue direct,
    # we should reproduce the direct trajectory from either reference time.
    direct={key(r):r['reason'] for r in read(source/'online.csv') if r['method']=='direct'}
    changed=sum(r['pulse']!=direct[key(r)] for r in read(source/'branches.csv') if int(r['raw']))
    if not changed and any(r['pulse_direct']!=tasks[key(r)]['direct'] for r in states):
        raise ValueError('Direct score failed to recover reference action')
    replication=goal_pairs(read(source/'goals.csv'))
    return states,dict(branches=branches,online=loop,phase=phase,goal_replication=replication,
                       direct_outcome_drift=changed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ARCHIVE)
    p.add_argument('--output',type=Path,default=Path('runs/recheck'))
    args=p.parse_args()
    dest=run_folder(args.output)
    dest.mkdir(parents=True,exist_ok=True)
    parents,report=study(args.source)
    with (dest/'parents.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=parents[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(parents)
    (dest/'summary.json').write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
    if args.source.resolve()==ARCHIVE.resolve():
        if report!=json.loads((ARCHIVE/'summary.json').read_text(encoding='utf8')):
            raise ValueError('Summary discrepancy')
        if (dest/'parents.csv').read_bytes()!=(ARCHIVE/'parents.csv').read_bytes():
            raise ValueError('Parent-state discrepancy')
    print(len(parents),'parents,',report['branches']['all']['candidates'],'candidates,',
          report['direct_outcome_drift'],'direct disagreements.')
