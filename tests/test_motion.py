"""Objective 1: the avatar moves smoothly between tracker frames, with no more lag (game3d.motion).

A known movement is filmed by a simulated 30 Hz (or 20 Hz) tracker: 4 mm of landmark noise,
then the same One-Euro filter as perception.body.BodyFilter. The game draws at 60 fps.
Two conditions: "clean" (frames arrive on time, the game draws at exact intervals) and
"real" (frames arrive 0 to 15 ms late, drawn frames last 16.7 ms +- 2 ms, as measured
with the tracker replaying a session into the game). Each way of drawing is scored
against the true movement:

  lag          ms between the true movement and the drawn one (best time shift)
  roughness    RMS of the drawn frame-to-frame acceleration, as a multiple of the true one
  stepping     game3d.motion.stepping: 1 no steps, ~0.4 stepped (also measured live)
  irregularity game3d.motion.irregularity: 0 smooth, ~1 stepped (also measured live)
  overshoot    mm past the end of a 2 m/s movement that stops dead

`HoldLatest` reproduces the game before objective 1 (newest pose + 20 ms smoothing).
"""
import math
import random
import unittest

from game3d.motion import MotionPredictor, irregularity, stepping
from perception.filters import OneEuroVec

RENDER_DT = 1 / 60


# The periods are not multiples of a frame period, so over 10 s the frames fall at every
# phase of the movement (the stop sometimes just before a frame, sometimes just after).

def swing(t: float) -> float:
    """A forehand-like path (m): 55 cm in 0.35 s, a slow return, every 1.2 s (+ 13 ms)."""
    ph = t % 1.213
    if ph < 0.35:
        return -0.25 + 0.55 * (0.5 - 0.5 * math.cos(math.pi * ph / 0.35))
    return 0.30 - 0.55 * (0.5 - 0.5 * math.cos(math.pi * (ph - 0.35) / 0.863))


def dead_stop(t: float) -> float:
    """2 m/s for 0.25 s, then perfectly still (worst case for a predictor), every 1 s (+ 7 ms)."""
    return 2.0 * min(t % 1.007, 0.25)


class HoldLatest:
    """The game before objective 1: the newest pose, smoothed with a 20 ms time constant."""

    def __init__(self, tau: float = 0.02):
        self.tau, self.p, self.out = tau, None, None

    def push(self, t, points, now):
        self.p = points

    def predict(self, now, dt):
        if self.p is None:
            return {}
        k = 1 - math.exp(-dt / self.tau)
        self.out = dict(self.p) if self.out is None else \
            {n: tuple(c + (g - c) * k for c, g in zip(self.out[n], v)) for n, v in self.p.items()}
        return self.out


def simulate(truth, renderer, cam_hz: float = 30.0, real: bool = False, seconds: float = 10.0,
             seed: int = 0) -> dict:
    rng = random.Random(seed)
    filt = OneEuroVec(1.2, 5.0, 2.5)                 # perception.body.BodyFilter, x and y
    frames = [i / cam_hz for i in range(int(seconds * cam_hz))]
    sent = [(t, t + (rng.uniform(0.0, 0.015) if real else 0.0),          # (filmed, arrives)
             filt(t, (truth(t) + rng.gauss(0, 0.004), 0.0))[0]) for t in frames]
    drawn, i, now, k = [], -1, 0.0, 0
    while now < seconds:
        if real:
            dt = max(0.008, rng.gauss(RENDER_DT, 0.002))
            now += dt
        else:                                        # exact times: a frame lands as it is drawn
            k += 1
            dt, now = RENDER_DT, k * RENDER_DT
        while i + 1 < len(sent) and sent[i + 1][1] <= now:
            i += 1                                   # the game knows when the packet arrived
            renderer.push(sent[i][0], {"w": (sent[i][2], 0.0, 0.0)}, sent[i][1])
        p = renderer.predict(now, dt)
        if "w" in p and now > 1.0:                   # skip the first second (filters settling)
            drawn.append((now, p["w"][0], i))

    def err(lag_ms):
        return sum((d - truth(t - lag_ms / 1000)) ** 2 for t, d, _ in drawn)
    lag = min(range(0, 300, 2), key=err)

    def rms_accel(xs):
        return math.sqrt(sum((xs[k + 1] - 2 * xs[k] + xs[k - 1]) ** 2 for k in range(1, len(xs) - 1)) / (len(xs) - 2))
    xs = [d for _, d, _ in drawn]
    true_xs = [truth(t - lag / 1000) for t, _, _ in drawn]
    return {"lag_ms": lag, "roughness": rms_accel(xs) / rms_accel(true_xs),
            "stepping": stepping([(t, (d, 0.0, 0.0), f) for t, d, f in drawn]),
            "irregularity": irregularity([(t, (d, 0.0, 0.0)) for t, d, _ in drawn]),
            "overshoot_mm": 1000 * max(0.0, max(xs) - max(true_xs))}


def score(make, cam_hz, real=False):
    s = simulate(swing, make(), cam_hz, real)
    s["overshoot_mm"] = simulate(dead_stop, make(), cam_hz, real)["overshoot_mm"]
    return s


CASES = {"30 Hz clean": (30, False), "20 Hz clean": (20, False), "30 Hz real": (30, True), "20 Hz real": (20, True)}


class TestSmoothAvatar(unittest.TestCase):
    """Targets of objective 1 (docs/ARCHITECTURE.md, section 9)."""

    @classmethod
    def setUpClass(cls):
        cls.before = {c: score(HoldLatest, *a) for c, a in CASES.items()}
        cls.after = {c: score(MotionPredictor, *a) for c, a in CASES.items()}

    def test_before_objective_1_the_motion_is_stepped(self):
        for case in ("30 Hz clean", "30 Hz real"):
            b = self.before[case]
            self.assertLess(b["stepping"], 0.5, (case, b))
            self.assertGreater(b["irregularity"], 0.5, (case, b))

    def test_30hz_clean_targets(self):
        a, b = self.after["30 Hz clean"], self.before["30 Hz clean"]
        self.assertLessEqual(a["lag_ms"], 30, a)
        self.assertLessEqual(a["lag_ms"], b["lag_ms"], (a, b))
        self.assertLessEqual(a["roughness"], 2.5, a)
        self.assertGreaterEqual(a["stepping"], 0.8, a)
        self.assertLessEqual(a["irregularity"], 0.25, a)
        self.assertLessEqual(a["overshoot_mm"], 15, a)

    def test_30hz_real_targets(self):
        a, b = self.after["30 Hz real"], self.before["30 Hz real"]
        self.assertLess(a["lag_ms"], b["lag_ms"], (a, b))
        self.assertGreaterEqual(a["stepping"], 0.8, a)
        self.assertLessEqual(a["irregularity"], 0.25, a)
        self.assertLessEqual(a["overshoot_mm"], 15, a)

    def test_20hz_slow_tracker_is_better_and_does_not_overshoot(self):
        for case in ("20 Hz clean", "20 Hz real"):
            a, b = self.after[case], self.before[case]
            self.assertLessEqual(a["overshoot_mm"], 15, (case, a))
            self.assertGreater(a["stepping"], b["stepping"], (case, a, b))
            for k in ("lag_ms", "roughness", "irregularity"):
                self.assertLess(a[k], b[k], (case, k, a, b))


class TestPredictorEdgeCases(unittest.TestCase):
    def test_holds_still_when_the_tracker_stops(self):
        p = MotionPredictor()
        p.push(0.0, {"w": (0.0, 1.0, 0.0)}, 0.0)
        p.push(1 / 30, {"w": (0.05, 1.0, 0.0)}, 1 / 30)  # moving at 1.5 m/s, then nothing
        far = [p.predict(1 / 30 + k * RENDER_DT, RENDER_DT)["w"][0] for k in range(1, 120)]
        self.assertLess(max(far), 0.05 + 1.5 * p.horizon + 1e-6)   # at most one horizon ahead
        self.assertAlmostEqual(far[-1], 0.05, places=6)            # then back on the last pose

    def test_ignores_repeated_and_old_frames(self):
        p = MotionPredictor()
        p.push(0.0, {"w": (0.0, 0.0, 0.0)}, 0.0)
        p.push(0.1, {"w": (0.1, 0.0, 0.0)}, 0.1)
        p.push(0.1, {"w": (9.0, 0.0, 0.0)}, 0.12)        # same time stamp
        p.push(0.05, {"w": (9.0, 0.0, 0.0)}, 0.13)       # older
        self.assertAlmostEqual(p.predict(0.1, 1.0)["w"][0], 0.1, places=6)

    def test_joints_come_and_go(self):
        p = MotionPredictor()
        p.push(0.0, {"ls": (0.0, 0.0, 0.0), "lw": (0.0, 0.0, 0.0)}, 0.0)
        p.push(1 / 30, {"ls": (0.0, 0.0, 0.0)}, 1 / 30)                   # Pose lost the left wrist
        self.assertEqual(set(p.predict(1 / 30, RENDER_DT)), {"ls"})
        p.push(2 / 30, {"ls": (0.0, 0.0, 0.0), "lw": (0.3, 0.0, 0.0)}, 2 / 30)   # back: no velocity yet
        self.assertAlmostEqual(p.predict(2 / 30 + 0.02, 1.0)["lw"][0], 0.3, places=6)

    def test_a_late_frame_is_still_followed(self):
        p = MotionPredictor()
        p.push(0.0, {"w": (0.0, 0.0, 0.0)}, 0.0)
        p.push(1 / 30, {"w": (0.05, 0.0, 0.0)}, 1 / 30 + 0.015)   # filmed at 33 ms, seen 15 ms late
        x0 = p.predict(1 / 30 + 0.015, 1.0)["w"][0]
        x1 = p.predict(1 / 30 + 0.030, 1.0)["w"][0]
        self.assertAlmostEqual(x1 - x0, 1.5 * 0.015, places=6)    # keeps moving at 1.5 m/s

    def test_irregularity_ignores_uneven_frame_times(self):
        t, pts = 0.0, []
        for k in range(60):
            t += 0.012 if k % 2 else 0.022                         # frames of 12 and 22 ms
            pts.append((t, (1.0 * t, 0.0, 0.0)))                   # a constant 1 m/s
        self.assertAlmostEqual(irregularity(pts), 0.0, places=6)

    def test_stepping_scores(self):
        even = [(k / 60, (k / 60, 0.0, 0.0), k // 2) for k in range(60)]        # moves on every frame
        held = [(k / 60, ((k // 2) / 30, 0.0, 0.0), k // 2) for k in range(60)]  # moves every other frame
        self.assertAlmostEqual(stepping(even), 1.0, places=6)
        self.assertAlmostEqual(stepping(held), 0.0, places=6)
        self.assertIsNone(stepping([(k / 60, (0.0, 0.0, 0.0), k) for k in range(10)]))   # never held

    def test_irregularity_scores(self):
        even = [(k / 60, (k * 0.02, 0.0, 0.0)) for k in range(60)]
        stepped = [(k / 60, ((k // 2) * 0.04, 0.0, 0.0)) for k in range(60)]
        self.assertAlmostEqual(irregularity(even), 0.0, places=6)
        self.assertGreater(irregularity(stepped), 0.9)
        self.assertIsNone(irregularity([(k / 60, (0.0, 0.0, 0.0)) for k in range(10)]))


if __name__ == "__main__":
    unittest.main()
