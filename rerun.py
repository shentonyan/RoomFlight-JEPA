"""Re-run the released seed on CPU, retaining the exact reference layout generator."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch

from artifacts import REFERENCE, run_folder
from fly import fly, load, scenario

FIELDS = ('method', 'condition', 'layout', 'left_lit', 'goal')


def key(r):
    return tuple(str(r[f]) for f in FIELDS)


def compare(actual, reference):
    recorded = {key(r): r for r in reference}
    if len(actual) != len(reference) or len(recorded) != len(reference) or set(map(key, actual)) != set(recorded):
        raise ValueError('Unexpected trial count, duplicate trial or different set of tasks')
    for row in actual:
        original = recorded[key(row)]
        row['recorded_reason'] = original['reason']
        row['outcome_changed'] = int(original['reason'] != row['reason'])
        row['delta_x'] = abs(float(row['last_x']) - float(original['last_x']))
        row['delta_y'] = abs(float(row['last_y']) - float(original['last_y']))
    return {
        'trials': len(actual),
        'outcomes': dict(Counter(row['reason'] for row in actual)),
        'outcome_changes': sum(row['outcome_changed'] for row in actual),
        'max_abs_x_m': max(row['delta_x'] for row in actual),
        'max_abs_y_m': max(row['delta_y'] for row in actual),
        'torch': str(torch.__version__)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/seed11'))
    parser.add_argument('--first', type=int, choices=range(1, 49), default=48,
                        help='Test the first N layouts from the fixed set of 48')
    parser.add_argument('--strict', action='store_true', help='Fail on any outcome change')
    args = parser.parse_args()
    torch.set_num_threads(3)
    dest = run_folder(args.output)
    dest.mkdir(exist_ok=True, parents=True)
    with (REFERENCE / 'episodes.csv').open(encoding='utf-8-sig') as fh:
        reference = [r for r in csv.DictReader(fh)
                     if r['method'] in ('bc', 'jepa') and int(r['seed']) == 11 and int(r['layout']) < args.first]
    actual = []
    for method in ('bc', 'jepa'):
        model = load(REFERENCE / f'{method}-11.pt', 'cpu')
        for kind in (['id', 'shift', 'mask'] if method == 'jepa' else ['id', 'shift']):
            # Generate all 48 before slicing: numpy draws by column, so count affects geometry.
            scenes = scenario(48, kind)[:4*args.first]
            rows = fly(model, scenes, 'cpu', masked=kind == 'mask')
            for row in rows:
                row.update(method=method, condition=kind, seed=11)
            actual.extend(rows)
            print(method, kind, dict(Counter(r['reason'] for r in rows)), flush=True)
    summary = compare(actual, reference)
    with (dest / 'rerun.csv').open('w', encoding='utf8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=actual[0].keys())
        writer.writeheader()
        writer.writerows(actual)
    blob = json.dumps(summary, indent=2, allow_nan=False)
    (dest / 'comparison.json').write_text(blob + '\n', encoding='utf8')
    print(blob)
    if args.strict and summary['outcome_changes']:
        raise SystemExit('Outcome change detected. Inspect rerun.csv for details.')


if __name__ == '__main__':
    main()
