"""Run from the project root with python -m unittest trials.test_memory."""
import unittest

import numpy as np

from trials.memory import Memory


class TestMemory(unittest.TestCase):
    def test_never_seen_then_reacquired(self):
        for kind in ('hold', 'track'):
            mem = Memory(kind, 2)
            vx = np.array([1., -1.])
            missing = np.array([False, False])
            np.testing.assert_equal(mem.step(np.full(2, np.nan), missing, vx), [0., 0.])
            valid = np.array([True, False])
            np.testing.assert_equal(mem.step(np.array([1., np.nan]), valid, vx), [1., 0.])
            visible = np.array([-.45, 1.8])
            np.testing.assert_equal(mem.step(visible, ~missing, vx), visible)

    def test_lost_packet_cannot_influence_later_output(self):
        for kind in ('hold', 'track'):
            a, b = Memory(kind, 2), Memory(kind, 2)
            rng = np.random.default_rng(1747)
            for _ in range(40):
                valid = rng.random(2) > .5
                raw = rng.uniform(-1.8, 1.8, 2)
                vx = rng.uniform(-1.3, 1.3, 2)
                one = a.step(np.where(valid, raw, np.nan), valid, vx)
                two = b.step(np.where(valid, raw, 1.e7), valid, vx)
                np.testing.assert_equal(one, two)
                np.testing.assert_equal(one[valid], raw[valid])
                self.assertTrue(np.all(np.abs(one) <= 1.8))

    def test_trapezoid_and_last_instruction(self):
        for kind in ('hold', 'track'):
            mem = Memory(kind, 2)
            vx = np.array([0., 0.])
            u = np.array([.925, -.925])
            shown = mem.step(u, np.ones(2, bool), vx)
            shown.fill(0.)  # caller may modify the returned commands
            vx[:] = [1., -1.]
            masked = np.full(2, np.nan)
            for displacement in [.05, .15, .25, .35, .45, .55]:
                y = mem.step(masked, np.zeros(2, bool), vx)
                expected = u if kind == 'hold' else u - vx * displacement * 1.85
                np.testing.assert_allclose(y, expected, atol=1.e-12)

    def test_clipping_gives_only_a_bound(self):
        mem = Memory('track', 2)
        vx = np.zeros(2)
        active = np.ones(2, bool)
        mem.step(np.array([1.8, -1.8]), active, vx)
        mem.step(np.array([1.72, -1.72]), active, vx)
        np.testing.assert_allclose(mem.step(np.full(2, np.nan), ~active, vx), [1.8, -1.8])
        mem.step(np.array([.37, -.37]), active, vx)
        mem.step(np.array([.74, -.74]), active, vx)
        np.testing.assert_allclose(mem.step(np.full(2, np.nan), ~active, vx), [.555, -.555])


if __name__ == '__main__':
    unittest.main()
