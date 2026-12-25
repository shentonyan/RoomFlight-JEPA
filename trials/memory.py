"""Two causal, training-free loss-of-vision controls for the RoomFlight simulator.

Instantiate per batch of independent episodes. Row identities, chosen goal and
door position stay fixed. A valid camera packet always bypasses the fallback.
The validity flag must be supplied by the simulator; this does not detect
corrupted frames. Velocity is measured in the common world lateral axis.
"""
import numpy as np


class Memory:
    """Use the last command or dead-reckon a static target during packet loss."""

    DT = 0.1
    GAIN = 1.85  # command gain from scene.dataset, units 1/s
    LIMIT = 1.8
    SAT = 0.95 * LIMIT  # allow the visual regressor to undershoot saturation
    ALPHA = 0.5

    def __init__(self, kind: str, n: int):
        if kind not in ('hold', 'track') or n < 1:
            raise ValueError("Expected kind='hold' or 'track' and n >= 1.")
        self.kind = kind
        self.last = np.zeros(n)
        self.seen = np.zeros(n, dtype=bool)
        self.position = np.zeros(n)
        self.center = np.zeros(n)
        self.precise = np.zeros(n, dtype=bool)
        self.prev_vx = None

    def step(self, raw: np.ndarray, valid: np.ndarray, vx: np.ndarray) -> np.ndarray:
        """Return m/s for this tick before the simulator's common cutoff.

        raw contains lateral policy outputs. Only rows marked valid are read.
        vx is the current measured velocity, never a desired or future velocity.
        """
        valid = np.asarray(valid, dtype=bool)
        vx = np.asarray(vx, dtype=float)
        if not (raw.shape == valid.shape == vx.shape == self.last.shape):
            raise ValueError('Expected three vectors with one element per episode.')
        observed = raw[valid]
        if not np.isfinite(observed).all() or not np.isfinite(vx).all():
            raise ValueError('Received a non-finite observation or velocity.')
        self.last[valid] = observed
        if self.kind == 'hold':
            return self.last.copy()

        # No absolute position or door geometry enters this estimate.
        if self.prev_vx is not None:
            self.position += (self.DT / 2) * (self.prev_vx + vx)
        self.prev_vx = vx.copy()
        estimate = self.position + self.last / self.GAIN
        unsat = valid & (np.abs(self.last) < self.SAT)
        first = unsat & ~self.precise
        smooth = unsat & self.precise
        self.center[first] = estimate[first]
        self.center[smooth] += self.ALPHA * (estimate[smooth] - self.center[smooth])
        self.precise[unsat] = True

        # Near clipping the command gives only a one-sided distance bound.
        # Keep a compatible previous estimate; otherwise use the nearest bound.
        saturated = valid & ~unsat
        update = saturated & (~self.seen | ((estimate - self.center) * self.last > 0))
        self.center[update] = estimate[update]
        self.precise[saturated] = False
        self.seen[valid] = True

        output = self.last.copy()
        missing = ~valid & self.seen
        predicted = self.GAIN * (self.center[missing] - self.position[missing])
        output[missing] = np.clip(predicted, -self.LIMIT, self.LIMIT)
        return output
