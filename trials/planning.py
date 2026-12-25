"""Tiny receding-horizon controller, for the two-door simulator only."""
from pathlib import Path

import torch

from .dynamics import DT, H, load_head, unroll


class Search:
    """Ten constant-speed candidates. Choose one for the next 100 ms only.

    Proxy cost: the fixed policy's residual steering demand in the predicted
    observations. This is not ground-truth clearance or a collision detector.
    """
    def __init__(self, method, root=Path('runs/directions')):
        self.head = None if method == 'analytic' else load_head(method, root)
        self.grid = torch.linspace(-1.8, 1.8, 9)
        self.times = DT * torch.arange(1, H+1, dtype=torch.float32)

    def proposals(self, raw):
        return torch.cat([self.grid.expand(len(raw), -1), raw[:, None]], dim=1)

    def scores(self, net, z, goals, raw, candidates):
        n, k = candidates.shape
        if self.head is None:
            # Static-target proportional steering approximation for the same candidate speeds.
            remaining = raw[:,None,None] - 1.85*candidates[...,None]*self.times
            remaining = remaining.clamp(-1.8, 1.8)
        else:
            a = candidates.reshape(-1, 1).expand(-1, H)
            states = unroll(self.head, z.repeat_interleave(k, dim=0), a)
            g = goals.repeat_interleave(k * H)
            remaining = 1.8 * net.steer(states.flatten(0,1), g).clamp(-1,1).reshape(n,k,H)
        return remaining.square().mean(-1) + .25*(candidates - raw[:,None]).square()

    @torch.inference_mode()
    def action(self, net, frames, goals):
        z = net.encode(frames)
        raw = 1.8 * net.steer(z, goals).clamp(-1,1)
        choice = self.proposals(raw)
        cost = self.scores(net, z, goals, raw, choice)
        return choice.gather(1, cost.argmin(1, keepdim=True)).flatten()
