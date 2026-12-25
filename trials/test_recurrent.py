"""Causal masking, weight loading and state continuity for the GRU fallback."""
import unittest

import numpy as np
import torch

from trials.recurrent import LIMIT, Recurrent, synthetic


class TestRecurrent(unittest.TestCase):
    def test_invalid_rows_do_not_reach_the_gru(self):
        a, b = Recurrent(5), Recurrent(5)
        rng = np.random.default_rng(315)
        for i in range(26):
            show = (rng.random(5) > .4) if i else np.zeros(5, bool)
            raw = rng.uniform(-LIMIT, LIMIT, 5)
            vx = rng.uniform(-1., 1., 5)
            left = a.step(np.where(show, raw, np.nan), show, vx)
            right = b.step(np.where(show, raw, 1.e7), show, vx)
            np.testing.assert_equal(left, right)
            np.testing.assert_equal(left[show], raw[show])
            self.assertTrue((np.abs(left) <= LIMIT).all())
            if not i:
                np.testing.assert_equal(left, np.zeros(5))

    def test_stepwise_matches_full_sequence(self):
        mem = Recurrent(7)
        x, _ = synthetic(7, 600)
        with torch.inference_mode():
            output, _ = mem.net(x)
        for i in range(x.size(1)):
            x_i = x[:, i].numpy()
            valid = x_i[:, 1].astype(bool)
            speed = x_i[:, 2] * LIMIT
            raw = x_i[:, 0] * LIMIT
            y = mem.step(raw, valid, speed)
            expected = np.where(valid, raw, output[:, i].clamp(-1, 1).numpy() * LIMIT)
            np.testing.assert_allclose(y, expected, atol=3.e-6)


if __name__ == '__main__':
    unittest.main()
