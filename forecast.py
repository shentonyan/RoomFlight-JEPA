"""Open-loop action audit on independent two-door scenes, no speech or physics."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import torch

from artifacts import run_folder
from learn import Policy, predictor
from scene import layouts, render

ROOT = Path(__file__).resolve().parent


def squared_error(x, y):
    return (x - y).square().mean(dim=-1)


def breakdown(left, right, target_l, target_r, start, straight):
    """Compare the same two observations with matched or exchanged predictions."""
    matched = (squared_error(left, target_l) + squared_error(right, target_r)) / 2
    swapped = (squared_error(left, target_r) + squared_error(right, target_l)) / 2

    def constant(z):
        return (squared_error(z, target_l) + squared_error(z, target_r)) / 2

    midpoint = squared_error((left + right) / 2, (target_l + target_r) / 2)
    direction = squared_error((left - right) / 2, (target_l - target_r) / 2)
    return dict(matched=matched, swapped=swapped, copy=constant(start),
                zero_lateral=constant(straight), midpoint=midpoint, direction=direction)


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['exposure'], row['speed'], row['steps']), []).append(row)
    result = []
    for (light, speed, steps), items in groups.items():
        means = {k: fmean(r[k] for r in items)
                 for k in ('matched', 'swapped', 'copy', 'zero_lateral', 'midpoint', 'direction')}
        result.append(dict(exposure=light, speed=speed, steps=steps, pairs=len(items),
                           beats_swap=sum(r['matched'] < r['swapped'] for r in items),
                           beats_copy=sum(r['matched'] < r['copy'] for r in items),
                           **means, skill=1 - means['matched'] / means['copy'] if means['copy'] else None))
    return result


@torch.inference_mode()
def evaluate(checkpoint, count=128, layout_seed=684239):
    if count < 2 or count % 2:
        raise ValueError("Use a positive even layout count to balance the left light.")
    ck = torch.load(checkpoint, weights_only=True, map_location='cpu')
    net, aux = Policy().eval(), predictor().eval()
    net.load_state_dict(ck['policy'])
    aux.load_state_dict(ck['aux'])
    base = torch.tensor(layouts(count, layout_seed)[::4])
    base[:, 9] = torch.arange(count) % 2
    rows = []
    for light, scale in [('normal', 1.), ('dim', .62)]:
        s = base.clone()
        s[:, 6] *= scale
        x, y = s[:, 4], s[:, 5]
        start = net.encode(render(s, x, y))
        for speed in (.5, 1.25, 1.8):
            def action(v):
                return torch.tensor([v, 1.]).repeat(count, 1)
            actions = torch.cat([action(v) for v in (-speed, speed, 0.)])
            rollout = start.repeat(3, 1)
            for steps in (1, 2, 3):
                # The next input is the prediction. No teacher forcing.
                rollout = aux(torch.cat([rollout, actions], dim=1))
                pred_l, pred_r, straight = rollout.chunk(3)
                dt = .4 * steps
                target_l = net.encode(render(s, x - dt * speed, y + dt))
                target_r = net.encode(render(s, x + dt * speed, y + dt))
                errors = breakdown(pred_l, pred_r, target_l, target_r, start, straight)
                for j in range(count):
                    rows.append(dict(exposure=light, speed=speed, steps=steps,
                                     layout=j, **{k: v[j].item() for k, v in errors.items()}))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'matched/jepa-11.pt')
    p.add_argument('--output', type=Path, default=Path('runs/forecast'))
    p.add_argument('--count', type=int, default=128)
    p.add_argument('--layout-seed', type=int, default=684239)
    args = p.parse_args()
    folder = run_folder(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    rows = evaluate(args.checkpoint, args.count, args.layout_seed)
    summary = dict(checkpoint=args.checkpoint.name, layout_seed=args.layout_seed,
                   count=args.count, step_seconds=.4, torch=str(torch.__version__),
                   cells=aggregate(rows))
    with (folder / 'pairs.csv').open('w', newline='', encoding='utf8') as stream:
        wr = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    (folder / 'results.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                         encoding='utf8', newline='\n')
    for q in summary['cells']:
        print(q['exposure'], q['speed'], f"{.4*q['steps']:.1f}s", q['beats_swap'],
              *(f"{q[k]:.5f}" for k in ('matched', 'copy', 'zero_lateral', 'midpoint', 'direction')))
    print('Wrote', len(rows), 'paired observations to', folder)


if __name__ == '__main__':
    main()
