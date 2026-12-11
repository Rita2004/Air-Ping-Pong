"""One-Euro filter (Casiez, Roussel, Vogel, CHI 2012) for positions and orientations.

The idea in one sentence: a low-pass filter whose cutoff frequency rises with
speed. When the hand is still, the cutoff is low (min_cutoff) and tremor is
smoothed away; during a fast swing, the cutoff goes up (beta * speed) so the
paddle does not lag behind.

    f = OneEuroVec(min_cutoff=1.0, beta=8.0)
    smooth = f(t, (x, y, z))          # t in seconds, any (irregular) frame rate

Tuning, in this order:
  1. beta = 0, hold the hand still, lower min_cutoff until the jitter is gone.
  2. swing fast, raise beta until the lag is gone.
tools.jitter measures both (jitter in mm when still, lag in ms when moving).

Pure Python on purpose: no numpy needed, so the tests run anywhere.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroVec:
    """One-Euro filter on an n-dimensional vector.

    The speed that drives the cutoff is the norm of the (smoothed) derivative
    vector, so all components share one cutoff and the direction of motion is
    not distorted.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, beta >= 0")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._t: Optional[float] = None
        self._x: Optional[Tuple[float, ...]] = None
        self._dx: Optional[Tuple[float, ...]] = None
        self.cutoff = self.min_cutoff  # last cutoff used, handy for debugging

    def __call__(self, t: float, x: Sequence[float]) -> Tuple[float, ...]:
        x = tuple(float(c) for c in x)
        if self._t is None or self._x is None:
            self._t, self._x, self._dx = t, x, tuple(0.0 for _ in x)
            return x
        dt = t - self._t
        if dt <= 0:  # duplicate or out-of-order timestamp: keep the last output
            return self._x
        # derivative of the raw signal, low-passed at d_cutoff
        a_d = _alpha(self.d_cutoff, dt)
        dx = tuple(a_d * (xi - pi) / dt + (1 - a_d) * di for xi, pi, di in zip(x, self._x, self._dx))
        speed = math.sqrt(sum(d * d for d in dx))
        self.cutoff = self.min_cutoff + self.beta * speed
        a = _alpha(self.cutoff, dt)
        out = tuple(a * xi + (1 - a) * pi for xi, pi in zip(x, self._x))
        self._t, self._x, self._dx = t, out, dx
        return out


class OneEuro:
    """Scalar version."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self._f = OneEuroVec(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self._f.reset()

    def __call__(self, t: float, x: float) -> float:
        return self._f(t, (x,))[0]


class OneEuroQuat:
    """One-Euro filter on a unit quaternion (w, x, y, z).

    q and -q are the same rotation, so each input is first flipped onto the
    same hemisphere as the previous output; then the 4 components are filtered
    like a vector and renormalized. For the small per-frame steps of a 30 Hz
    tracker this is a very good approximation of filtering on the sphere.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self._f = OneEuroVec(min_cutoff, beta, d_cutoff)
        self._last: Optional[Tuple[float, ...]] = None

    @property
    def cutoff(self) -> float:
        return self._f.cutoff

    def reset(self) -> None:
        self._f.reset()
        self._last = None

    def __call__(self, t: float, q: Sequence[float]) -> Tuple[float, float, float, float]:
        q = tuple(float(c) for c in q)
        if self._last is not None and sum(a * b for a, b in zip(q, self._last)) < 0.0:
            q = tuple(-c for c in q)
        out = self._f(t, q)
        n = math.sqrt(sum(c * c for c in out)) or 1.0
        out = tuple(c / n for c in out)
        self._last = out
        if out[0] < 0.0:  # protocol convention: w >= 0 (same rotation)
            out = tuple(-c for c in out)
        return out  # type: ignore[return-value]


class LowPassVec:
    """Plain first-order low-pass with a fixed cutoff (used for velocity)."""

    def __init__(self, cutoff: float):
        self.cutoff = cutoff
        self.reset()

    def reset(self) -> None:
        self._t: Optional[float] = None
        self._x: Optional[Tuple[float, ...]] = None

    def __call__(self, t: float, x: Sequence[float]) -> Tuple[float, ...]:
        x = tuple(float(c) for c in x)
        if self._t is None or self._x is None or t <= self._t:
            self._t, self._x = t, x
            return x
        a = _alpha(self.cutoff, t - self._t)
        self._x = tuple(a * xi + (1 - a) * pi for xi, pi in zip(x, self._x))
        self._t = t
        return self._x
