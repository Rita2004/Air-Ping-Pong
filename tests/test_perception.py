"""Dev A week 2: filter, calibration, arm, pipeline, raw files, gesture dataset tools.

Runs without a webcam and without MediaPipe: inputs come from perception.synth.
    python -m unittest discover -s tests -t .
"""
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from perception.filters import OneEuro, OneEuroQuat, OneEuroVec
from perception.gesture_features import N_FEATURES, detect_stroke, frame_features, motion_point
from perception.mapping import (POSES, Calibration, CalibrationError, default_calibration, fit_calibration,
                                hand_features, select_hand)
from perception.pipeline import Pipeline
from perception.raw import Pt, RawFrame, RawHand, load_raw, save_raw
from perception.synth import (CALIB_REAL, calibration_frames, make_hand, make_pose, still_frames,
                              synthetic_session)
from pong3d.protocol import MAX_DATAGRAM, PlayerState, q_axes, q_look, v_dot, v_len, v_sub

ROT = q_look((-0.1, 0.15, 1.0), (0.35, 0.90, 0.05))


def frame_at(pos, rng=None, noise=0.0, t=0.0, pose=None):
    rng = rng or random.Random(0)
    return RawFrame(t=t, img_w=640, img_h=480, hands=[make_hand(pos, ROT, rng, noise, noise_world=0.0)], pose=pose)


class TestOneEuro(unittest.TestCase):
    def test_reduces_noise_when_still(self):
        rng = random.Random(1)
        f = OneEuro(min_cutoff=1.0, beta=0.0)
        raw = [rng.gauss(0, 1) for _ in range(600)]
        out = [f(i / 30, x) for i, x in enumerate(raw)]
        std = lambda xs: math.sqrt(sum(x * x for x in xs) / len(xs))
        self.assertLess(std(out[30:]), 0.5 * std(raw[30:]))

    def test_beta_removes_lag_on_fast_moves(self):
        slow, fast = OneEuroVec(1.0, 0.0), OneEuroVec(1.0, 10.0)
        for i in range(60):   # ramp at 3 m/s
            t, x = i / 30, (3 * i / 30, 0, 0)
            a, b = slow(t, x), fast(t, x)
        self.assertGreater(x[0] - a[0], 0.3)     # no beta: lags by tens of cm
        self.assertLess(x[0] - b[0], 0.05)       # with beta: a few cm

    def test_ignores_repeated_timestamps(self):
        f = OneEuroVec(1.0, 1.0)
        f(0.0, (0, 0, 0))
        f(0.1, (1, 1, 1))
        self.assertEqual(f(0.1, (9, 9, 9)), f(0.1, (5, 5, 5)))

    def test_quaternion_stays_unit_and_handles_sign_flip(self):
        f = OneEuroQuat(1.0, 1.0)
        q = ROT
        for i in range(20):
            out = f(i / 30, q if i % 2 == 0 else tuple(-c for c in q))   # same rotation, flipped sign
            self.assertAlmostEqual(math.sqrt(sum(c * c for c in out)), 1.0, places=6)
            self.assertGreaterEqual(out[0], 0.0)
            self.assertGreater(abs(sum(a * b for a, b in zip(out, q))), 0.9999)


class TestRawFiles(unittest.TestCase):
    def test_roundtrip_gz(self):
        rng = random.Random(0)
        fr = frame_at((0.2, 1.0, -1.55), rng)
        fr.pose = make_pose((0.2, 1.36, -1.78), (0.3, 1.1, -1.65), (0.15, 0.86, -1.55), False, rng)
        fr.tag = "still"
        with tempfile.TemporaryDirectory() as d:
            save_raw([fr, fr], Path(d) / "x.jsonl.gz")
            back = load_raw(Path(d) / "x.jsonl.gz")
        self.assertEqual(len(back), 2)
        self.assertEqual(back[0].tag, "still")
        self.assertAlmostEqual(back[0].hands[0].img[5].x, fr.hands[0].img[5].x, places=4)
        self.assertAlmostEqual(back[0].pose.world[16].z, fr.pose.world[16].z, places=4)


class TestMapping(unittest.TestCase):
    def test_features_are_perspective_corrected(self):
        """A 30 cm move to the side gives ~30 cm of X, near or far from the camera."""
        for z in (-1.45, -1.90):
            a = hand_features(frame_at((0.2, 1.0, z)).hands[0], 640 / 480)
            b = hand_features(frame_at((0.5, 1.0, z)).hands[0], 640 / 480)
            self.assertAlmostEqual(b.X - a.X, 0.30, delta=0.02)
            self.assertAlmostEqual(b.Y - a.Y, 0.0, delta=0.01)

    def test_depth_feature_follows_distance(self):
        near = hand_features(frame_at((0.2, 1.0, -1.40)).hands[0], 640 / 480)
        far = hand_features(frame_at((0.2, 1.0, -1.90)).hands[0], 640 / 480)
        self.assertGreater(near.D, far.D)   # + = toward the table

    def test_fit_maps_poses_to_targets(self):
        samples = {"ready": (0.1, 0.0, -1.0), "left": (-0.3, 0.0, -1.0), "right": (0.4, 0.0, -1.0),
                   "low": (0.1, -0.2, -1.0), "high": (0.1, 0.3, -1.0), "back": (0.1, 0.0, -1.2),
                   "forward": (0.1, 0.0, -0.8)}
        c = fit_calibration(samples)
        self.assertAlmostEqual(c.x(-0.3), -0.75)
        self.assertAlmostEqual(c.x(0.1), 0.20)
        self.assertAlmostEqual(c.x(0.4), 0.85)
        self.assertAlmostEqual(c.y(0.3), 1.70)
        self.assertAlmostEqual(c.z(-1.2), -1.95)
        self.assertAlmostEqual(c.x(0.7), 0.85 + 0.3 * (0.65 / 0.3))   # extrapolates with the outer slope

    def test_bad_poses_are_rejected(self):
        samples = dict(default_calibration().samples)
        samples["left"] = samples["ready"]          # did not move
        with self.assertRaises(CalibrationError):
            fit_calibration(samples)
        with self.assertRaises(CalibrationError):
            fit_calibration({"ready": (0, 0, 0)})

    def test_defaults_and_file_roundtrip(self):
        for hand in ("right", "left"):
            c = default_calibration(hand)
            self.assertEqual(c.handedness, hand)
            with tempfile.TemporaryDirectory() as d:
                c.save(Path(d) / "c.json")
                c2 = Calibration.load(Path(d) / "c.json")
            self.assertEqual(c2.x, c.x)
        right, left = default_calibration("right"), default_calibration("left")
        self.assertAlmostEqual(right.x.t_mid, -left.x.t_mid)

    def test_calibrate_tool_on_synthetic_poses(self):
        from tools.calibrate import build_calibration
        by = {}
        for fr in calibration_frames(seed=3):
            by.setdefault(fr.tag, []).append(fr)
        self.assertEqual(set(by), {n for n, _ in POSES})
        c, _ = build_calibration(by)
        pipe = Pipeline(c, use_filter=False)
        out = pipe.step(frame_at(CALIB_REAL["ready"]))
        self.assertLess(math.dist(out.pos, (0.20, 1.00, -1.55)), 0.10)
        out = pipe.step(frame_at(CALIB_REAL["right"], t=0.1))
        self.assertAlmostEqual(out.pos[0], 0.85, delta=0.06)
        self.assertLess(math.dist(c.shoulder_rest, (0.20, 1.36, -1.78)), 0.1)


class TestHandChoiceAndArm(unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        self.pose = make_pose((0.2, 1.36, -1.78), (0.3, 1.1, -1.65), (0.15, 0.86, -1.55), False, rng)
        self.paddle = make_hand((0.2, 1.0, -1.55), ROT, rng, 0)
        self.free = make_hand((-0.3, 0.9, -1.6), ROT, rng, 0, left_handed=True)

    def test_picks_paddle_hand_with_pose(self):
        fr = RawFrame(0, 640, 480, [self.free, self.paddle], self.pose)
        self.assertEqual(select_hand(fr, False), 1)
        fr = RawFrame(0, 640, 480, [self.free], self.pose)
        self.assertIsNone(select_hand(fr, False))   # only the free hand is visible

    def test_picks_by_label_without_pose(self):
        fr = RawFrame(0, 640, 480, [self.free, self.paddle])
        self.assertEqual(select_hand(fr, False), 1)   # right hand reads "Left" in a non-mirrored image

    def test_arm_holds_the_paddle(self):
        fr = RawFrame(0, 640, 480, [self.paddle], self.pose)
        out = Pipeline(default_calibration(), use_filter=False).step(fr)
        arm = out.arm
        self.assertIsNotNone(arm)
        self.assertAlmostEqual(v_len(v_sub(arm.elbow, arm.shoulder)), 0.30, places=3)
        self.assertAlmostEqual(v_len(v_sub(arm.wrist, arm.elbow)), 0.27, places=3)
        _, up, _ = q_axes(out.rot)
        self.assertAlmostEqual(math.dist(arm.wrist, out.pos), 0.15, places=3)
        self.assertGreater(v_dot(v_sub(out.pos, arm.wrist), up), 0.149)
        # the elbow bends to the same side as the real one (outward, +x, for this pose)
        mid = tuple((a + b) / 2 for a, b in zip(arm.shoulder, arm.wrist))
        self.assertGreater(arm.elbow[0], mid[0])

    def test_no_arm_without_pose(self):
        out = Pipeline(default_calibration()).step(RawFrame(0, 640, 480, [self.paddle]))
        self.assertIsNone(out.arm)


class TestPipeline(unittest.TestCase):
    def test_freezes_when_hand_lost(self):
        pipe = Pipeline(default_calibration())
        a = pipe.step(frame_at((0.2, 1.0, -1.55), t=0.0))
        b = pipe.step(RawFrame(0.033, 640, 480, []))
        self.assertTrue(a.tracking)
        self.assertFalse(b.tracking)
        self.assertEqual(a.pos, b.pos)
        self.assertEqual(a.rot, b.rot)
        PlayerState.from_json(b.to_state(seq=1).to_json())   # still a valid message

    def test_messages_are_valid_and_small(self):
        frames, _ = synthetic_session(duration=6.0, seed=4)
        pipe = Pipeline(default_calibration())
        for i, fr in enumerate(frames):
            s = pipe.step(fr).to_state(seq=i)
            data = s.to_bytes()
            self.assertLess(len(data), MAX_DATAGRAM)
            PlayerState.from_bytes(data)

    def test_filter_reduces_tremor(self):
        from tools.jitter import evaluate
        frames = still_frames(5.0, seed=2, noise_px=1.0)
        res = evaluate(frames, default_calibration())
        off, on = res["off"]["still"], res["on"]["still"]
        self.assertLess(on["tremor_mm"], 0.7 * off["tremor_mm"])
        self.assertLess(on["jitter_mm"], 0.5 * off["jitter_mm"])


class TestGestureData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.strokes = synthetic_session(duration=40.0, seed=6)

    def test_detects_every_synthetic_swing(self):
        self.assertGreater(len(self.strokes), 10)
        for s in self.strokes:
            self.assertTrue(s["ok"], s)
            # the segment covers the forward swing (it may include the backswing before it)
            self.assertLessEqual(s["t_start"], s["true_t_stroke"] + 0.1)
            self.assertGreater(s["t_start"], s["true_t_stroke"] - 0.5)
            self.assertGreaterEqual(s["t_end"], s["true_t_stroke"] + 0.15)
            self.assertLess(s["t_start"], s["t_peak"])
            self.assertLess(s["t_peak"], s["t_end"])

    def test_no_swing_when_idle(self):
        samples = [(i / 30, (0.001 * math.sin(i), 0.0, 0.0)) for i in range(60)]
        self.assertFalse(detect_stroke(samples, 0.0, 2.0)["ok"])
        self.assertFalse(detect_stroke([], 0.0, 2.0)["ok"])

    def test_features_shape_and_left_hand_mirror(self):
        rng = random.Random(0)
        pose = make_pose((0.2, 1.36, -1.78), (0.3, 1.1, -1.65), (0.15, 0.86, -1.55), False, rng)
        mpose = make_pose((-0.2, 1.36, -1.78), (-0.3, 1.1, -1.65), (-0.15, 0.86, -1.55), True, rng)
        from perception.synth import make_hand as mh
        mrot = q_look((0.1, 0.15, 1.0), (-0.35, 0.90, 0.05))
        r = frame_features(RawFrame(0, 640, 480, [mh((0.2, 1.0, -1.55), ROT, rng, 0, 0)], pose), False)
        l = frame_features(RawFrame(0, 640, 480, [mh((-0.2, 1.0, -1.55), mrot, rng, 0, 0, True)], mpose), True)
        self.assertEqual(len(r), N_FEATURES)
        self.assertEqual(len(l), N_FEATURES)
        # the same stroke by a lefty looks like the righty's: pose part nearly equal
        self.assertLess(max(abs(a - b) for a, b in zip(r[:24], l[:24])), 0.05)
        empty = frame_features(RawFrame(0, 640, 480), False)
        self.assertEqual(len(empty), N_FEATURES)
        self.assertEqual(empty[-1], 0.0)

    def test_session_tools(self):
        import tools.gesture_data as gd
        from tools.synth_raw import main as synth_main
        with tempfile.TemporaryDirectory() as d:
            synth_main(["--out", f"{d}/syn", "--duration", "30", "--seed", "1"])
            s = gd.load_session(f"{d}/syn")
            labs = set(s.labels)
            self.assertTrue({"none", "forehand"} <= labs)
            self.assertIn(None, labs)
            self.assertEqual(gd.find_sessions(d), [])                  # synthetic skipped by default
            self.assertEqual(len(gd.find_sessions(d, True)), 1)
            try:
                import numpy  # noqa: F401
            except ImportError:
                self.skipTest("numpy not installed")
            gd.main(["export", f"{d}/syn", "--out", f"{d}/ds.npz"])
            import numpy as np
            with np.load(f"{d}/ds.npz") as ds:   # 'with' closes the file (Windows can't delete open files)
                self.assertEqual(ds["X"].shape[1], N_FEATURES)
                self.assertEqual(ds["W_X"].shape[1:], (12, N_FEATURES))
                self.assertEqual(len(ds["W_y"]), len(ds["W_X"]))

    def test_record_plan(self):
        from tools.record_gestures import expand_plan, parse_plan
        items = parse_plan("forehand:3, backhand:2, none:30s")
        self.assertEqual(items, [("forehand", 3.0), ("backhand", 2.0), ("none", 30.0)])
        trials = expand_plan(items, shuffle=True, rng=random.Random(0))
        self.assertEqual(sum(1 for t, _ in trials if t == "forehand"), 3)
        self.assertEqual(len(trials), 6)
        for bad in ("lob:3", "forehand", "smash:0", ""):
            with self.assertRaises(ValueError):
                parse_plan(bad)


class TestQuickSetup(unittest.TestCase):
    def test_still_hand_becomes_ready_position(self):
        from perception.mapping import StillDetector, recentered
        calib = default_calibration()
        hand_at = (0.45, 1.20, -1.70)               # somewhere that is not the default ready spot
        det, ready, t = StillDetector(), None, 0.0
        rng = random.Random(0)
        while ready is None and t < 3.0:
            f = hand_features(frame_at(hand_at, rng, noise=0.5).hands[0], 640 / 480).as_tuple()
            ready = det.update(t, f)
            t += 1 / 30
        self.assertIsNotNone(ready)
        self.assertLess(t, 1.5)
        c2 = recentered(calib, ready)
        out = Pipeline(c2, use_filter=False).step(frame_at(hand_at))
        self.assertLess(math.dist(out.pos, (0.20, 1.00, -1.55)), 0.05)
        self.assertEqual(c2.x.gains, calib.x.gains)     # amplitude unchanged

    def test_moving_hand_does_not_trigger(self):
        from perception.mapping import StillDetector
        det = StillDetector()
        for i in range(90):
            self.assertIsNone(det.update(i / 30, (0.1 * math.sin(i / 5), 0.0, -1.3)))
        self.assertIsNone(det.update(4.0, None))


class TestWristFallback(unittest.TestCase):
    def test_follows_the_wrist_when_the_hand_is_lost(self):
        """Fast swings blur the hand: the paddle keeps moving with the Pose wrist instead of freezing."""
        frames, _ = synthetic_session(duration=20.0, seed=8)
        for fr in frames[200:260]:           # 2 s without the hand
            fr.hands = []
        pipe = Pipeline(default_calibration())
        outs = [pipe.step(fr) for fr in frames]
        lost = outs[200:260]
        self.assertTrue(all(o.tracking for o in lost))
        self.assertTrue(all(o.extra.get("source") == "pose" for o in lost))
        moved = max(math.dist(a.pos, b.pos) for a, b in zip(lost, lost[1:]))
        self.assertGreater(moved, 0.0)       # not frozen
        jump = math.dist(outs[199].pos, outs[200].pos)
        self.assertLess(jump, 0.15)          # no jump when switching to the wrist

    def test_no_pose_still_freezes(self):
        pipe = Pipeline(default_calibration())
        pipe.step(frame_at((0.2, 1.0, -1.55), t=0.0))
        out = pipe.step(RawFrame(0.033, 640, 480, []))
        self.assertFalse(out.tracking)


class TestBodyForAvatar(unittest.TestCase):
    def test_body_from_pose(self):
        from perception.body import body_from_pose
        rng = random.Random(0)
        pose = make_pose((0.2, 1.36, -1.78), (0.5, 1.36, -1.76), (0.77, 1.36, -1.74), False, rng)
        b = body_from_pose(RawFrame(0, 640, 480, [], pose))
        self.assertIsNotNone(b)
        for k in ("ls", "rs", "re", "rw", "lh", "rh"):
            self.assertIn(k, b.joints)
        self.assertGreater(b.joints["rw"][0], b.joints["rs"][0] + 0.4)    # right arm stretched to the right
        self.assertAlmostEqual(b.x, 0.01, delta=0.08)                      # body in front of the camera
        self.assertIsNone(body_from_pose(RawFrame(0, 640, 480, [], None)))

    def test_side_step_moves_x(self):
        from perception.body import body_from_pose
        rng = random.Random(1)
        xs = []
        for dx in (0.0, 0.3):
            pose = make_pose((0.2 + dx, 1.36, -1.78), (0.3 + dx, 1.1, -1.65), (0.15 + dx, 0.86, -1.55), False, rng)
            xs.append(body_from_pose(RawFrame(0, 640, 480, [], pose)).x)
        self.assertAlmostEqual(xs[1] - xs[0], 0.3, delta=0.06)


class TestBodyFilter(unittest.TestCase):
    def _frames(self, wrist_x, seed=0):
        from perception.body import body_from_pose
        rng = random.Random(seed)
        out = []
        for i, wx in enumerate(wrist_x):
            pose = make_pose((0.2, 1.36, -1.78), (0.5, 1.36, -1.76), (wx, 1.36, -1.74), False, rng)
            out.append((i / 30, body_from_pose(RawFrame(i / 30, 640, 480, [], pose))))
        return out

    def test_still_arm_is_steady(self):
        from perception.body import BodyFilter
        f = BodyFilter()
        raw, filt = [], []
        for t, b in self._frames([0.77] * 120):
            raw.append(b.joints["rw"])
            filt.append(f(t, b).joints["rw"])
        step = lambda seq: sum(math.dist(a, b) for a, b in zip(seq[30:], seq[31:])) / len(seq[31:])
        self.assertLess(step(filt), 0.3 * step(raw))

    def test_fast_swing_is_followed(self):
        from perception.body import BodyFilter
        f = BodyFilter()
        xs = [0.5] * 30 + [0.5 + 0.1 * i for i in range(1, 6)] + [1.0] * 20   # 3 m/s swing
        out = [f(t, b).joints["rw"][0] for t, b in self._frames(xs, seed=2)]
        raw = [b.joints["rw"][0] for _, b in self._frames(xs, seed=2)]
        self.assertLess(abs(out[36] - raw[36]), 0.06)   # within 6 cm one frame after the swing ends


if __name__ == "__main__":
    unittest.main()
