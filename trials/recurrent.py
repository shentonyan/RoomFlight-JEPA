"""Small causal GRU for indicated camera drops in the RoomFlight simulator.

Train from the project root: python -m trials.recurrent --train
No flight logs, test layouts or pretrained visual features are used here.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


FILES = Path(__file__).resolve().parent / 'memory'
WEIGHTS = FILES / 'gru.npz'
LIMIT = 1.8
STEPS = 48


class Estimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3, 24, batch_first=True)
        self.readout = nn.Linear(24, 1)

    def forward(self, x, state=None):
        hidden, state = self.gru(x, state)
        return self.readout(hidden).squeeze(-1), state


class Recurrent:
    """Create a new instance per batch. Row identity and intended door are fixed."""

    def __init__(self, n: int, weights: Path = WEIGHTS):
        if n < 1:
            raise ValueError('Expected a non-empty batch.')
        self.seen = np.zeros(n, dtype=bool)
        self.state = None
        with torch.random.fork_rng(devices=[]):
            self.net = Estimator().eval()
        with np.load(weights, allow_pickle=False) as values:
            self.net.load_state_dict({key: torch.from_numpy(values[key]) for key in values.files})

    @torch.inference_mode()
    def step(self, raw: np.ndarray, valid: np.ndarray, vx: np.ndarray) -> np.ndarray:
        valid = np.asarray(valid, dtype=bool)
        vx = np.asarray(vx, dtype=float)
        if not (raw.shape == valid.shape == vx.shape == self.seen.shape):
            raise ValueError('Expected a value per episode for each vector.')
        observed = raw[valid]
        if not np.isfinite(observed).all() or not np.isfinite(vx).all():
            raise ValueError('Received a non-finite observation or velocity.')
        features = np.zeros((len(valid), 1, 3), np.float32)
        features[valid, 0, 0] = observed / LIMIT
        features[:, 0, 1] = valid
        features[:, 0, 2] = vx / LIMIT
        y, self.state = self.net(torch.from_numpy(features), self.state)
        output = np.zeros_like(vx)
        output[valid] = observed
        hidden = ~valid & self.seen
        output[hidden] = np.clip(y[:, 0].numpy()[hidden].astype(float) * LIMIT, -LIMIT, LIMIT)
        self.seen |= valid
        return output


def synthetic(n, seed):
    """Lateral-only simulator. Hidden actions never drive the simulated plant."""
    rng = np.random.default_rng(seed)
    target = rng.choice([-1., 1.], n) * rng.uniform(.4, 3.3, n)
    start = rng.integers(1, 32, n)
    stop = start + rng.integers(1, 25, n)
    missing = rng.uniform(0., .2, n)
    scale = rng.uniform(.84, 1.16, n)
    bias = rng.normal(0., .055, n)
    gain = rng.uniform(3.5, 6.5, n)
    lag = rng.uniform(.45, 1., n)
    # Missing-frame behaviour varies independently of the hidden task label.
    correction = rng.choice([0., 1., 1., 1.], n) * rng.uniform(1., 2.6, n)
    momentum = rng.choice([0., 1., 1., 1.], n)
    x, v, acc, last, prev_x = np.zeros((5, n))
    inputs = np.zeros((n, STEPS, 3), np.float32)
    labels = np.empty((n, STEPS), np.float32)
    for t in range(STEPS):
        visible = ((t < start) | (t >= stop)) & (rng.random(n) >= missing)
        if t == 0:
            visible[:] = True
        teacher = np.clip((target - x) * 1.85, -LIMIT, LIMIT)
        raw = np.clip(scale * teacher + bias + rng.normal(0., .09, n), -LIMIT, LIMIT)
        inputs[visible, t, 0] = raw[visible] / LIMIT
        inputs[:, t, 1] = visible
        inputs[:, t, 2] = v / LIMIT
        labels[:, t] = teacher / LIMIT
        last[visible] = raw[visible]
        prev_x[visible] = x[visible]
        fallback = momentum * last - correction * (x - prev_x)
        command = np.clip(np.where(visible, last, fallback), -LIMIT, LIMIT)
        acc += lag * (np.clip(gain * (command - v), -4., 4.) - acc)
        x += .1 * v + .005 * acc
        v += .1 * acc
    return torch.from_numpy(inputs), torch.from_numpy(labels)


def train():
    output = Path(__file__).resolve().parents[1] / 'runs/recurrent'
    torch.set_num_threads(2)
    torch.manual_seed(407)
    started = time.perf_counter()
    model = Estimator()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    x, y = synthetic(24576, 823770)
    history = []
    for epoch in range(4):
        losses = []
        for ids in torch.randperm(len(x)).split(128):
            inputs = x[ids]
            pred, _ = model(inputs)
            weight = 1. - .9 * inputs[:, :, 1]
            loss = ((pred - y[ids]).square() * weight).sum() / weight.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print(epoch + 1, history[-1], flush=True)
    elapsed = time.perf_counter() - started
    model.eval()
    with torch.inference_mode():
        dev, labels = synthetic(2048, 823771)
        pred, _ = model(dev)
        hidden = dev[:, :, 1] == 0
        hold = torch.zeros_like(labels)
        for i in range(STEPS):
            hold[:, i] = torch.where(hidden[:, i], hold[:, i-1], dev[:, i, 0])
        def error(u):
            return ((u[hidden] - labels[hidden]).abs() * LIMIT).mean().item()
        mae = dict(zero=error(torch.zeros_like(labels)), hold=error(hold), gru=error(pred.clamp(-1, 1)))
    info = dict(torch=str(torch.__version__), numpy=np.__version__, seed=407, training_seed=823770,
                diagnostic_seed=823771, parameters=sum(p.numel() for p in model.parameters()),
                trajectories=len(x), steps=STEPS, batch=128, epochs=len(history), weighted_mse=history,
                training_seconds=elapsed, diagnostic_trajectories=len(dev), diagnostic_hidden_ticks=int(hidden.sum()),
                diagnostic_hidden_mae_mps=mae)
    output.mkdir(exist_ok=True, parents=True)
    np.savez(output / 'gru.npz', **{key: value.detach().numpy() for key, value in model.state_dict().items()})
    (output / 'training.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n',
                                          encoding='utf8', newline='\n')
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', required=True)
    parser.parse_args()
    train()
