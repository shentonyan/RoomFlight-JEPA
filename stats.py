"""Paired descriptive results. Re-sample matched layouts and training seeds as blocks."""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from artifacts import REFERENCE, run_folder
from statistics import median
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('matched')
rows=list(csv.DictReader((root/'episodes.csv').open(encoding='utf-8-sig')))
seeds=sorted({int(r['seed']) for r in rows})
L=len(set(r['layout'] for r in rows))
methods=['bc','reg','pixel','shuffle','jepa']
def task_set(kind,m):
    return {tuple(r[c] for c in ('seed','layout','left_lit','goal','x0','y0',
                'left_x','right_x','left_w','right_w','gain')) for r in rows
            if r['condition']==kind and r['method']==m}
for kind in ['id','shift']:
    assert all(task_set(kind,m)==task_set(kind,'jepa') for m in methods), 'Unmatched maps'
assert task_set('mask','jepa')==task_set('id','jepa'), 'Intent control must use original maps'
info=[json.loads((root/f'{m}-{s}.json').read_text()) for m in methods for s in seeds]
assert all(j['n_policy']==info[0]['n_policy'] and j['training_pairs']==info[0]['training_pairs'] for j in info)
out={'rows':len(rows),'layouts_per_split':L,'seeds':seeds,'fit_seconds':sum(j['seconds'] for j in info),
     'fit_median_seconds':median(j['seconds'] for j in info),'peak_allocated_MiB':max(j['peak_allocated_MiB'] for j in info),
     'peak_reserved_MiB':max(j['peak_reserved_MiB'] for j in info)}
def measure(what,kind):
    subset=[r for r in rows if r['method']==what and r['condition']==kind]
    subset.sort(key=lambda r:(int(r['seed']),int(r['layout']),int(r['left_lit']),r['goal']))
    keys=[(r['seed'],r['layout'],r['left_lit'],r['goal']) for r in subset]
    assert len(set(keys))==len(keys)==len(seeds)*L*4
    a=np.array([int(r['success']) for r in subset]).reshape(len(seeds),L,4)
    stats=dict(n=a.size,by_seed=a.sum((1,2)).tolist(),all4=int(a.all(2).sum()),rate=round(100*a.mean(),3),
               outcomes=dict(Counter(r['reason'] for r in subset)))
    return a,stats
out['mask']=measure('jepa','mask')[1]
rng=np.random.default_rng(8700)
ss=rng.integers(len(seeds),size=(10000,len(seeds),1))
mm=rng.integers(L,size=(10000,1,L))
for kind in ('id','shift'):
    q=out[kind]={}
    z={}
    for m in methods:
        z[m],q[m]=measure(m,kind)
    q['contrasts']={}
    for m in methods[:-1]:
        y=z['jepa']-z[m]
        means=y.mean(2)
        boot=100*means[ss,mm].mean((1,2))
        q['contrasts'][m]=dict(only_jepa=int((y>0).sum()),only_comparator=int((y<0).sum()),
          pp=round(100*y.mean(),3),by_seed_pp=(100*means.mean(1)).round(3).tolist(),
          descriptive_ci95_pp=np.quantile(boot,[.025,.975]).round(3).tolist() if y.any() else None)
assert len(rows)==len(seeds)*L*4*11
probe=root/'probe.csv'
if probe.exists():
    pr=list(csv.DictReader(probe.open(encoding='utf8')))
    out['probe']={}
    for m in ['jepa','shuffle']:
        q=[r for r in pr if r['method']==m]
        assert len(q)==96*len(seeds)
        out['probe'][m]=dict(pairs=len(q),matched_wins=sum(int(r['matched_win']) for r in q),
               **{c:np.mean([float(r[c]) for r in q]).item() for c in ['true','swapped','copy_current']})
if all((root/f'stress-{s}.csv').exists() for s in seeds):
    sr=[r for s in seeds for r in csv.DictReader((root/f'stress-{s}.csv').open(encoding='utf8'))]
    assert len(sr)==24*4*4*2*len(seeds)
    out['stress']={}
    for cond in ['plain','narrow','dim','both']:
        out['stress'][cond]={}
        for method in ['bc','jepa']:
            q=[r for r in sr if r['condition']==cond and r['method']==method]
            assert len(q)==24*4*len(seeds)
            out['stress'][cond][method]=dict(n=len(q),success=sum(int(r['success']) for r in q))
blob=json.dumps(out,indent=2)
if root.resolve()==REFERENCE:
    if json.loads((root/'summary.json').read_text(encoding='utf8')) != out:
        raise ValueError("Recomputed statistics differ from matched/summary.json")
else:
    (run_folder(root)/'summary.json').write_text(blob,encoding='utf8')
print(blob)
