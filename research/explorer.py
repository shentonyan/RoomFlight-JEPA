"""Compile an offline viewer of candidate-level costs and actual simulator outcomes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from artifacts import run_folder
from .analyze import ARCHIVE, read, key


def number(s):
    return float(s) if s else None


def build(root=ARCHIVE):
    table = {key(r):r for r in read(root/'online.csv') if r['method']=='direct'}
    data = defaultdict(list)
    for r in read(root/'branches.csv'):
        data[key(r)+(int(r['tick']),)].append(r)
    groups = []
    for (c,l,b,g,t),rows in sorted(data.items()):
        scene = table[c,l,b,g]
        candidates = []
        for r in sorted(rows,key=lambda x:int(x['slot'])):
            candidates.append(dict(i=int(r['slot']),v=number(r['speed']),raw=int(r['raw']),
                h=r['hold'],p=r['pulse'],a=number(r['penalty']),
                **{k:number(r[k]) for k in ('one','three','sim','kin')},
                path=[[number(r['sim_x_'+s]),number(r['sim_y_'+s])] for s in ('4','8','12')]))
        groups.append(dict(c=c,l=l,b=b,g=g,t=t,x=number(rows[0]['x']),y=number(rows[0]['y']),
                           doors=[[float(scene[d+'_x']),float(scene[d+'_w'])] for d in ('left','right')],
                           choices=candidates))
    if len(groups)!=768:
        raise ValueError('Full study required.')
    template = Path(__file__).with_name('explorer.tpl').read_text(encoding='utf8')
    pairs = defaultdict(dict)
    for row in read(root/'goals.csv'):
        c,l,b,g = key(row)
        pair = pairs[c,l,b]
        # Scores and outcomes of each goal, ordered by the same nine fixed slots.
        pair.setdefault(g,[]).append([int(row['slot']),row['hold'],float(row['penalty']),
                                     float(row['three']),float(row['sim'])])
    tasks = [dict(c=c,l=l,b=b,lit=sorted(pair['lit']),dark=sorted(pair['dark']))
             for (c,l,b),pair in sorted(pairs.items())]
    if len(tasks)!=192 or any(len(p[g])!=9 for p in tasks for g in ('lit','dark')):
        raise ValueError('Paired-goal test incomplete.')
    def dump(x):
        return json.dumps(x,separators=(',',':'),allow_nan=False)
    return template.replace('@@DATA@@',dump(groups)).replace('@@PAIRS@@',dump(tasks))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ARCHIVE)
    parser.add_argument('--output',type=Path,default=Path('runs/recheck'))
    args = parser.parse_args()
    out = run_folder(args.output)
    out.mkdir(parents=True,exist_ok=True)
    (out/'explorer.html').write_bytes(build(args.source).encode('utf8'))
