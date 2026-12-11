"""Smooth avatar motion from a 30 Hz tracker, and the measure of how smooth it is.

The tracker sends one body pose per camera frame (about 30 per second); the game draws
60 or more frames per second. Drawing the newest pose shows each one for two frames, so
the avatar moves in steps. MotionPredictor draws every joint where it should be *now*:
it continues along the joint's last measured velocity until the next pose arrives.

Two measures, on any recording of drawn positions, with no ground truth:
  stepping()      the steps themselves: how fast the hand moves on frames that got no new
                  camera frame, compared with frames that did (1 = no steps, ~0.4 before)
  irregularity()  how much the drawn speed jumps from frame to frame (0 = smooth). It also
                  counts tracker noise and real changes of speed, so compare it before/after
                  on the same recording rather than against a fixed number.

    python -m game3d.motion recordings/motion_XXXX.csv     # a log from: python -m game3d.game --motion-log ...
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from typing import Dict, Mapping, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]


# ------------------------------------------------------------------ measure

def irregularity(samples: Sequence[Tuple[float, Sequence[float]]], min_speed: float = 0.2) -> Optional[float]:
    """How much the drawn speed jumps from one frame to the next, 0 (smooth) .. ~1 (stepped).

    samples: (t, position) per drawn frame, oldest first. Each step is divided by its frame
    time, so uneven frame times alone do not count as steps. Only frames faster than
    `min_speed` (m/s) count, so holding still does not dilute the score. None if the point
    never moved.
    """
    speeds = []
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        speeds.append(math.dist(p0, p1) / (t1 - t0) if t1 > t0 else None)
    num = den = 0.0
    for v0, v1 in zip(speeds, speeds[1:]):
        if v0 is not None and v1 is not None and v1 >= min_speed:
            num += abs(v1 - v0)
            den += v1
    return num / den if den > 0 else None


def stepping(samples: Sequence[Tuple[float, Sequence[float], object]]) -> Optional[float]:
    """Mean drawn speed on frames that got no new tracker frame / on frames that got one.

    samples: (t, position, frame id) per drawn frame, oldest first; the frame id is the
    tracker frame drawn (PlayerState.seq). 1 = the hand moves as much between camera frames
    as when one arrives (no steps); near 0 = it only moves when a camera frame arrives.
    None if one of the two kinds of frame is missing or nothing moved.
    """
    new, old = [], []
    for (t0, p0, f0), (t1, p1, f1) in zip(samples, samples[1:]):
        if t1 > t0:
            (new if f1 != f0 else old).append(math.dist(p0, p1) / (t1 - t0))
    if not new or not old or sum(new) <= 0:
        return None
    return (sum(old) / len(old)) / (sum(new) / len(new))


# ---------------------------------------------------------------- predictor

class MotionPredictor:
    """Draws tracked points (body joints) at the render rate, between tracker frames.

    push(t, points, now) for every new tracker frame: `t` in the tracker's clock (it gives
    the velocities), `now` the game's clock when the packet arrived. predict(now, dt)
    once per drawn frame: each point moves on along its last velocity for at most `horizon`
    seconds after its packet arrived, then waits for the next one. When the point slows down,
    the horizon shrinks with the speed ratio.

    The horizon counts from when a packet *arrives*, not from when its frame was filmed:
    packets reach the game 0 to 15 ms late, irregularly, and a late frame must still be
    followed for a full horizon, or the hand stops for a moment. An exponential smoothing
    hides the small correction when a new frame lands; its time constant is `smoothing` times
    the measured tracker frame interval (20 ms at 30 Hz), so a slower tracker gets more
    smoothing. After `stale` seconds without a new frame, points go back to their last
    measured position.

    Tuned by tests/test_motion.py (objective 1). A longer horizon or less smoothing lowers the
    lag, but makes a swing that stops dead overshoot; a shorter horizon or less smoothing
    makes the motion stepped again when packets arrive irregularly.
    """

    def __init__(self, horizon: float = 0.035, smoothing: float = 0.6, stale: float = 0.25):
        self.horizon, self.smoothing, self.stale = horizon, smoothing, stale
        self.reset()

    @property
    def tau(self) -> float:
        """Smoothing time constant (s) for the current tracker rate."""
        return self.smoothing * self._period

    def reset(self) -> None:
        self._period = 1 / 30                         # measured tracker frame interval, s
        self._t: Optional[float] = None               # newest frame, tracker clock
        self._seen = 0.0                              # when its packet arrived, game clock
        self._pts: Dict[str, Vec3] = {}
        self._vel: Dict[str, Vec3] = {}
        self._speed_ratio: Dict[str, float] = {}
        self._out: Dict[str, Vec3] = {}

    def push(self, t: float, points: Mapping[str, Sequence[float]], now: float) -> None:
        if self._t is not None and t <= self._t:          # duplicate or older frame
            return
        dt = t - self._t if self._t is not None else None
        if dt is not None and dt > self.stale:             # long gap: start again
            self.reset()
            dt = None
        if dt is not None:
            self._period += 0.2 * (dt - self._period)
        pts = {k: (float(p[0]), float(p[1]), float(p[2])) for k, p in points.items()}
        vel, ratio = {}, {}
        for k, p in pts.items():
            q = self._pts.get(k)
            if dt is not None and q is not None:
                v = ((p[0] - q[0]) / dt, (p[1] - q[1]) / dt, (p[2] - q[2]) / dt)
                old = self._vel.get(k)
                s, s_old = math.sqrt(sum(c * c for c in v)), math.sqrt(sum(c * c for c in old)) if old else 0.0
                ratio[k] = min(1.0, s / s_old) if s_old > 1e-6 else 1.0
                vel[k] = v
            else:
                vel[k], ratio[k] = (0.0, 0.0, 0.0), 1.0
        self._t, self._seen, self._pts = t, now, pts
        self._vel, self._speed_ratio = vel, ratio

    def predict(self, now: float, dt: float) -> Dict[str, Vec3]:
        if self._t is None:
            return {}
        h = max(0.0, now - self._seen)
        stale = h > self.stale
        out = {}
        k_s = 1.0 - math.exp(-dt / self.tau) if dt > 0 else 1.0
        for k, p in self._pts.items():
            if stale:
                target = p
            else:
                v = self._vel[k]
                hk = min(h, self.horizon * self._speed_ratio[k])
                target = (p[0] + v[0] * hk, p[1] + v[1] * hk, p[2] + v[2] * hk)
            cur = self._out.get(k)
            out[k] = target if cur is None else tuple(c + (g - c) * k_s for c, g in zip(cur, target))
        self._out = out
        return dict(out)


# ---------------------------------------------------------------- log check

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="CSV written by python -m game3d.game --motion-log")
    ap.add_argument("--min-speed", type=float, default=0.2, help="m/s: slower steps are ignored")
    a = ap.parse_args(argv)
    rows = []
    with open(a.log, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["t"]), (float(r["x"]), float(r["y"]), float(r["z"])), r.get("seq")))
    if len(rows) < 3:
        print("not enough frames in the log")
        return 1
    span = rows[-1][0] - rows[0][0]
    print(f"{len(rows)} drawn frames in {span:.1f} s ({len(rows) / span:.0f} fps), "
          f"{len({r[2] for r in rows})} tracker frames")
    st = stepping(rows) if all(r[2] for r in rows) else None
    print("stepping:     " + ("not measurable (no seq column, or no movement)" if st is None else
                              f"{st:.2f}  (1 = no steps, ~0.4 = stepped; target >= 0.8)"))
    irr = irregularity([(t, p) for t, p, _ in rows], a.min_speed)
    print("irregularity: " + ("no movement faster than the threshold" if irr is None else
                              f"{irr:.2f}  (0 = smooth; includes tracker noise, compare before/after)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
