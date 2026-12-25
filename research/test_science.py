"""Mechanical, numerical and data-integrity tests for the counterfactual audit."""
import json
import unittest

import numpy as np
import torch

from artifacts import REFERENCE, run_folder
from fly import load
from physics import Quad
from scene import doors, render
from .analyze import ARCHIVE, read, study, rank, key, goal_pairs
from .branches import advance, fork, scenes, HEADS
from .online import Planner
from .explorer import build


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.net = load(REFERENCE/'jepa-11.pt','cpu')

    def test_clone(self):
        q = Quad(0.,-5.6,doors(scenes(False)[0]))
        for j in range(9):
            advance(q,.65)
        a = fork(q)
        b = fork(q)
        frozen = q.d.qpos.copy()
        for j in range(8):
            advance(a,1.)
            advance(b,1.)
        np.testing.assert_array_equal(q.d.qpos,frozen)
        np.testing.assert_array_equal(a.d.qpos,b.d.qpos)
        np.testing.assert_array_equal(a.d.qvel,b.d.qvel)
        advance(q,-1.)
        self.assertNotEqual(q.x,a.x)

    def test_success_pair_ranking(self):
        ok = np.array([True,False])
        self.assertEqual(rank(np.array([1,2]),ok),1.)
        self.assertEqual(rank(np.array([2,1]),ok),0.)
        self.assertEqual(rank(np.array([2,2]),ok),.5)
        self.assertIsNone(rank(np.ones(2),np.ones(2,dtype=bool)))
        self.assertIsNone(rank(np.ones(2),np.zeros(2,dtype=bool)))

    @torch.inference_mode()
    def test_planner_and_score_correspond(self):
        s = torch.from_numpy(scenes(False)[:4])
        rgb = render(s,s[:,4],s[:,5])
        g = s[:,10].long()
        h = self.net.encode(rgb)
        raw = 1.8*self.net(rgb,g)
        planner = Planner('three')
        u = planner.search.proposals(raw)
        scores = planner.costs(self.net,h,g,raw,u)
        original = planner.search.action(self.net,rgb,g)
        torch.testing.assert_close(original,u.gather(1,scores.argmin(1,keepdim=True)).flatten())
        np.testing.assert_allclose(Planner('direct').act(self.net,rgb,g,None),raw.numpy())
        free = Planner('no_prior').costs(self.net,h,g,raw,u)
        torch.testing.assert_close(free+.25*(u-raw[:,None]).square(),scores)
        np.testing.assert_allclose(Planner('strong_prior').costs(self.net,h,g,raw,u).numpy(),
                                   (free+(u-raw[:,None]).square()).numpy(),atol=1e-6)

    def test_archive(self):
        with self.assertRaises(ValueError):
            run_folder(ARCHIVE)
        states, report = study(ARCHIVE)
        self.assertEqual(len(states),768)
        self.assertEqual(report['direct_outcome_drift'],0)
        stored=json.loads((ARCHIVE/'summary.json').read_text(encoding='utf8'))
        self.assertEqual(stored,report)
        self.assertEqual(build(),(ARCHIVE/'explorer.html').read_text(encoding='utf8'))

    def test_first_action_matches_logged_candidates(self):
        rows=[r for r in read(ARCHIVE/'branches.csv')
              if r['condition']=='clean' and r['layout']=='0' and r['tick']=='0']
        s=torch.from_numpy(scenes(False)[:4])
        rgb=render(s,s[:,4],s[:,5])
        g=s[:,10].long()
        index=[(int(r[9]), 'lit' if int(r[10]) else 'dark') for r in s]
        with torch.inference_mode():
            for m in ('one','three'):
                decisions=Planner(m).act(self.net,rgb,g,None)
                for k,(b,goal) in enumerate(index):
                    candidates=[r for r in rows if r['goal']==goal and int(r['left_lit'])==b]
                    best=min(candidates,key=lambda r:float(r[m])+float(r['penalty']))
                    self.assertAlmostEqual(float(best['speed']),float(decisions[k]),places=4)

    def test_goal_pair_integrity(self):
        cases=read(ARCHIVE/'goals.csv')
        self.assertEqual(len(cases),3456)
        for c,v in goal_pairs(cases).items():
            self.assertEqual(v['n'],96)
            self.assertEqual(v['solvable_toward'],96)
            for model in ('prior','sim','sim_free','three','three_free'):
                self.assertLessEqual(2*v[model],v[model+'_single'])
                self.assertLessEqual(v[model+'_single'],96+v[model])
        with self.assertRaises(ValueError):
            goal_pairs(cases[:-1])
        with self.assertRaises(ValueError):
            goal_pairs(cases+[cases[0]])

    def test_switchback(self):
        data=read(ARCHIVE/'switchback.csv')
        self.assertEqual(len(data),1648)
        pure=[r for r in data if r['first']==r['second']]
        self.assertEqual(len(pure),384)
        for m,file in [('direct','base.csv'),('three','planning.csv')]:
            ref={key(r)[1:]:r['reason'] for r in read(HEADS/file)
                 if r['condition']=='clean' and r['method']==m}
            rerun={(int(r['layout']),int(r['left_lit']),r['goal']):r['reason']
                   for r in pure if r['first']==m}
            self.assertEqual(ref,rerun)


if __name__=='__main__':
    unittest.main()
