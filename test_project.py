"""Invariants for the benchmark, predictor and matched comparisons. Runs on CPU."""
import csv
import json
import unittest
from pathlib import Path

import torch

from artifacts import REFERENCE, run_folder
from fly import scenario
from forecast import aggregate, breakdown
from learn import Policy, predictor
from rerun import compare
from scene import render
from sigreg import SIGReg

ROOT = Path(__file__).resolve().parent


class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_published_trees_are_read_only(self):
        self.assertEqual(run_folder(ROOT / 'runs'), ROOT / 'runs')
        for part in ('matched', 'studies', 'docs', 'demos'):
            for sub in (part, f'runs/../{part}/x'):
                with self.assertRaises(ValueError):
                    run_folder(ROOT / sub)

    def test_goal_is_never_visible_in_pixels(self):
        s = torch.tensor(scenario(4))
        images = render(s, s[:, 4], s[:, 5])
        self.assertEqual(images.shape, (16, 3, 48, 64))
        self.assertEqual(images.dtype, torch.uint8)
        self.assertTrue(torch.equal(images[::2], images[1::2]))
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(images[::4], images[2::4])))

    def test_same_geometry_for_intent_control(self):
        self.assertTrue((scenario(48, 'id') == scenario(48, 'mask')).all())
        shifted = scenario(48, 'shift')
        self.assertTrue(((shifted[:, 2:4] >= .82) & (shifted[:, 2:4] <= 1.09)).all())

    def test_parameter_contract(self):
        self.assertEqual(sum(p.numel() for p in Policy().parameters()), 17_990_690)
        self.assertEqual(sum(p.numel() for p in predictor().parameters()), 148_800)

    def test_predictive_loss_reaches_both_frames(self):
        torch.manual_seed(123)
        x = torch.randn(2, 12, 192, requires_grad=True)
        pred = predictor()(torch.cat((x[0], torch.ones(12, 2)), dim=1))
        loss = (pred - x[1]).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad.abs().sum((1, 2)) > 0).all())

    def test_sigreg_collapse(self):
        torch.manual_seed(11)
        reg = SIGReg(num_proj=32)
        good = torch.randn(2, 128, 192, requires_grad=True)
        score = reg(good)
        self.assertLess(score.item(), reg(torch.zeros_like(good)).item())
        score.backward()
        self.assertTrue(torch.isfinite(good.grad).all())

    def test_forecast_identity_and_perfect_fit(self):
        l, r = torch.randn(2, 20, 7, dtype=torch.float64)
        d = breakdown(l, r, l, r, l, r)
        self.assertTrue((d['matched'] == 0).all())
        self.assertTrue((d['swapped'] > 0).all())
        x, y = torch.randn(2, 20, 7, dtype=torch.float64)
        d = breakdown(x, y, l, r, l, r)
        torch.testing.assert_close(d['matched'], d['midpoint'] + d['direction'])
        torch.testing.assert_close(d['swapped'] - d['matched'], ((x-y)*(l-r)).mean(-1))

    def test_forecast_rows_reproduce_table(self):
        root = ROOT / 'studies/forecast'
        with (root / 'pairs.csv').open(encoding='utf8') as fh:
            pairs = list(csv.DictReader(fh))
        for row in pairs:
            for k in row.keys() - {'exposure'}:
                row[k] = float(row[k])
            self.assertAlmostEqual(row['matched'], row['midpoint'] + row['direction'], delta=2e-6)
        table = json.loads((root / 'results.json').read_text(encoding='utf8'))
        self.assertEqual(len(table['cells']), 18)
        self.assertEqual(aggregate(pairs), table['cells'])

    def test_comparison_rejects_duplicate_runs(self):
        row = dict(method='jepa', condition='id', layout=1, left_lit=0, goal='lit',
                   reason='success', last_x=1, last_y=1)
        changed = dict(row, reason='collision')
        self.assertEqual(compare([changed], [row])['outcome_changes'], 1)
        with self.assertRaises(ValueError):
            compare([row, row], [row, row])


if __name__ == '__main__':
    unittest.main()
