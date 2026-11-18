"""Run from the repo root:  python -m unittest discover -s tests -v"""
import random
import time
import unittest

from pong3d.mock import generate_session, swing_schedule
from pong3d.protocol import (FACE_INDEX, MAX_DATAGRAM, N_FACE, ArmPose, Gesture, PlayerState,
                             face_from_named, interpolate, q_axes, q_look,
                             to_opponent_frame, v_len, v_norm, v_sub)
from pong3d.transport import FileReplaySource, UdpReceiver, UdpSender, load_jsonl, save_jsonl


def full_state(**kw):
    s = PlayerState(t=1.25, paddle_pos=(0.2, 1.0, -1.5), paddle_rot=q_look((0, 0, 1), (0, 1, 0)),
                    gesture=Gesture.FOREHAND, gesture_conf=0.9, gesture_id=3,
                    face_params=[0.5] * N_FACE, paddle_vel=(1.0, 0.0, 2.0),
                    arm=ArmPose((0.2, 1.36, -1.78), (0.35, 1.1, -1.7), (0.2, 0.9, -1.55)), seq=7)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


class TestProtocol(unittest.TestCase):
    def test_roundtrip(self):
        s = full_state()
        r = PlayerState.from_bytes(s.to_bytes())
        self.assertEqual(r.gesture, Gesture.FOREHAND)
        self.assertEqual(r.gesture_id, 3)
        self.assertEqual(r.seq, 7)
        for a, b in zip(r.paddle_pos, s.paddle_pos):
            self.assertAlmostEqual(a, b, places=4)
        self.assertEqual(len(r.face_params), N_FACE)
        self.assertAlmostEqual(r.arm.elbow[0], 0.35, places=4)

    def test_minimal_message(self):
        r = PlayerState.from_json('{"t": 0, "paddle_pos": [0, 1, -1.5]}')
        self.assertIsNone(r.arm)
        self.assertIsNone(r.face_params)
        self.assertEqual(r.gesture, Gesture.NONE)

    def test_unknown_keys_ignored(self):
        r = PlayerState.from_json('{"t": 0, "paddle_pos": [0, 1, -1.5], "future_field": 42}')
        self.assertEqual(r.paddle_pos, (0.0, 1.0, -1.5))

    def test_rejects_bad_input(self):
        bad = ['{"t": 0}', '{"t": 0, "paddle_pos": [0, 1]}', '{"t": 0, "paddle_pos": [0,1,2], "gesture": "lob"}',
               '{"t": 0, "paddle_pos": [0,1,2], "gesture_conf": 2}', '{"t": 0, "paddle_pos": [0,1,2], "face_params": [0.1]}',
               '{"t": 0, "paddle_pos": [0,1,2], "v": 99}']
        for text in bad:
            with self.assertRaises((ValueError, KeyError), msg=text):
                PlayerState.from_json(text)

    def test_size_fits_one_datagram(self):
        self.assertLess(len(full_state().to_bytes()), MAX_DATAGRAM)

    def test_face_by_name(self):
        f = face_from_named({"jawOpen": 0.8, "notABlendshape": 1.0})
        self.assertEqual(f[FACE_INDEX["jawOpen"]], 0.8)
        self.assertEqual(sum(f), 0.8)

    def test_quaternion_axes(self):
        rng = random.Random(1)
        for _ in range(200):
            f = v_norm([rng.uniform(-1, 1) for _ in range(3)])
            u = v_norm([rng.uniform(-1, 1) for _ in range(3)])
            r, up, fw = q_axes(q_look(f, u))
            for a, b in zip(fw, f):
                self.assertAlmostEqual(a, b, places=6)
            self.assertGreater(sum(x * y for x, y in zip(up, u)), -1e-9)  # up stays on the asked side

    def test_opponent_frame_is_a_half_turn(self):
        s = full_state()
        o = to_opponent_frame(s)
        self.assertEqual(o.paddle_pos, (-0.2, 1.0, 1.5))
        _, _, fw = q_axes(o.paddle_rot)
        self.assertAlmostEqual(fw[2], -1.0, places=6)  # forehand face now points to -z
        back = to_opponent_frame(o)
        for a, b in zip(back.paddle_pos, s.paddle_pos):
            self.assertAlmostEqual(a, b)

    def test_interpolate(self):
        a = full_state(t=0.0, paddle_pos=(0.0, 1.0, -1.5), gesture_id=1)
        b = full_state(t=0.1, paddle_pos=(0.2, 1.0, -1.5), gesture_id=2)
        m = interpolate(a, b, 0.5)
        self.assertAlmostEqual(m.paddle_pos[0], 0.1)
        self.assertAlmostEqual(m.t, 0.05)
        self.assertEqual(m.gesture_id, 2)


class TestMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = generate_session(duration=30, seed=3)

    def test_valid_and_monotonic(self):
        for s in self.states:
            s.validate()
        ts = [s.t for s in self.states]
        self.assertTrue(all(b > a for a, b in zip(ts, ts[1:])))

    def test_has_every_gesture(self):
        kinds = {g for _, g in swing_schedule(self.states)}
        self.assertEqual(kinds, {"forehand", "backhand", "smash"})

    def test_speeds_are_plausible(self):
        peak = max(v_len(s.paddle_vel) for s in self.states)
        self.assertTrue(3.0 < peak < 12.0, peak)

    def test_arm_lengths(self):
        for s in self.states:
            if s.arm:
                self.assertAlmostEqual(v_len(v_sub(s.arm.elbow, s.arm.shoulder)), 0.30, places=3)
                self.assertAlmostEqual(v_len(v_sub(s.arm.wrist, s.arm.elbow)), 0.27, places=3)

    def test_left_handed_mirrors(self):
        left = generate_session(duration=10, seed=3, left_handed=True, noise=0.0, dropout_rate=0.0)
        mean_x = sum(s.paddle_pos[0] for s in left) / len(left)
        self.assertLess(mean_x, 0.0)


class TestTransport(unittest.TestCase):
    def test_file_roundtrip_and_replay(self):
        import tempfile, os
        states = generate_session(duration=3, seed=5)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.jsonl")
            save_jsonl(states, p)
            self.assertEqual(len(load_jsonl(p)), len(states))
            src = FileReplaySource(p, loop=True)
            self.assertIsNotNone(src.sample())

    def test_udp_loopback(self):
        import socket
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        rx = UdpReceiver(port=port, host="127.0.0.1")
        tx = UdpSender("127.0.0.1", port)
        try:
            for i in range(10):
                tx.send(full_state(seq=i, t=i / 30))
            tx.send(full_state(seq=3, t=0.1))  # stale, must be dropped
            deadline = time.time() + 2.0
            while rx.received < 10 and time.time() < deadline:
                time.sleep(0.01)
            time.sleep(0.05)
            self.assertEqual(rx.received, 10)
            self.assertEqual(rx.dropped_stale, 1)
            self.assertEqual(rx.latest().seq, 9)
            self.assertIsNotNone(rx.sample(delay=0.05))
        finally:
            tx.close()
            rx.close()


class TestPerceptionMapping(unittest.TestCase):
    """Geometry of the hand_sender skeleton, with fake landmarks (no camera, no model)."""

    @staticmethod
    def lm(x, y, z=0.0):
        from types import SimpleNamespace
        return SimpleNamespace(x=x, y=y, z=z)

    def test_centered_hand_maps_to_ready(self):
        from perception.hand_sender import READY, REF_HAND, paddle_position
        pts = [self.lm(0.5, 0.5)] * 21
        pts = list(pts)
        pts[0] = self.lm(0.5, 0.5 + REF_HAND / 2)   # wrist
        pts[9] = self.lm(0.5, 0.5 - REF_HAND / 2)   # middle MCP
        pos = paddle_position(pts, 640, 480)
        for a, b in zip(pos, READY):
            self.assertAlmostEqual(a, b, places=6)

    def test_palm_toward_camera_is_forehand_forward(self):
        from perception.hand_sender import paddle_orientation
        w = [self.lm(0, 0)] * 21
        w = list(w)
        # right hand, palm facing the camera (the opponent side), fingers up, MediaPipe axes
        w[0], w[9] = self.lm(0.0, 0.04), self.lm(0.0, -0.04)
        w[5], w[17] = self.lm(0.02, -0.035), self.lm(-0.02, -0.03)
        q, up = paddle_orientation(w)
        _, u, f = q_axes(q)
        self.assertGreater(f[2], 0.99)   # forehand rubber faces +z
        self.assertGreater(u[1], 0.99)   # blade tip up


if __name__ == "__main__":
    unittest.main()
