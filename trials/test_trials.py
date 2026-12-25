"""Tests for frozen predictors, causal simulator controls and archived result tables."""
import unittest
from pathlib import Path

import numpy as np
import torch

from artifacts import run_folder
from .confirm import analyze
from .dynamics import load_head, transition, unroll
from .flight import Controller, rooms
from .planning import Search
from .summary import REFERENCE, read, read_csv, summarize


class TestDirections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_no_future_pixels(self):
        class NoCall:
            def __call__(self, *_):
                raise AssertionError('Hidden frame reached policy')
        for method in ['direct','track','gru','hold','three']:
            c = Controller(method,'mixed',2,REFERENCE)
            self.assertEqual(sum(not c.available(k) for k in range(100)),20)
            self.assertTrue((c.act(NoCall(),None,None,np.zeros(2))==0).all())

    def test_original_appearance_when_camera_present(self):
        np.testing.assert_array_equal(rooms('clean'),rooms('burst'))
        np.testing.assert_array_equal(rooms('mixed'),rooms('shift'))
        for col in (0,1,4,5,9,10):
            np.testing.assert_array_equal(rooms('clean')[:,col],rooms('mixed')[:,col])

    def test_candidates_and_rollout(self):
        torch.manual_seed(11)
        base = torch.tensor([-.33,.81])
        for name in ('original','one','three'):
            search = Search(name,REFERENCE)
            candidates = search.proposals(base)
            self.assertEqual(tuple(candidates.shape),(2,10))
            torch.testing.assert_close(candidates[:,-1],base)
            z = torch.randn(2,192)
            head = load_head(name,REFERENCE)
            paths = unroll(head,z,candidates[:,:3])
            self.assertEqual(tuple(paths.shape),(2,3,192))
            torch.testing.assert_close(paths[:,0],transition(head,z,candidates[:,0]))
            torch.testing.assert_close(paths[:,2],transition(head,paths[:,1],candidates[:,2]))

    def test_protected_outputs(self):
        with self.assertRaises(ValueError):
            run_folder(REFERENCE/'summary.json')

    def test_summary(self):
        data = summarize(REFERENCE)
        self.assertEqual(data,read(REFERENCE/'summary.json'))
        self.assertEqual(data['flights'],9024)
        for row in data['language_unseen'].values():
            self.assertEqual(row['valid'],48)
            self.assertEqual(row['invalid'],15)
            self.assertEqual(row['joint']['clean_bc']['complete'],96*row['matched'])

    def test_confirmation(self):
        result = read(REFERENCE/'confirmation.json')
        rows = read_csv(REFERENCE/'confirmation.csv')
        self.assertEqual(len(rows),3072)
        self.assertEqual(result['rows'],len(rows))
        for p, report in analyze(rows).items():
            self.assertEqual(result[p],report)

    def test_replays(self):
        import json
        for name, goals, results in [('recovery',['lit','lit'],['collision','success']),
                                     ('command',['lit','dark'],['success','success'])]:
            src = (REFERENCE/(name+'.html')).read_text(encoding='utf8')
            data, _ = json.JSONDecoder().raw_decode(src.split('const DATA=',1)[1])
            eps = data['episodes']
            self.assertEqual([e['goal'] for e in eps],goals)
            self.assertEqual([e['reason'] for e in eps],results)
            for ep in eps:
                self.assertEqual(ep['wav'],'')
                self.assertEqual(sum(frame['drop'] for frame in ep['frames']),20 if name=='recovery' else 0)
                for f in ep['frames']:
                    if f['drop']:
                        self.assertEqual(f['raw'],f['rgb'])
                        self.assertLess(len(f['rgb']),128)


if __name__ == '__main__':
    unittest.main()
