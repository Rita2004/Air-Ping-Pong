"""Ball physics and game rules (game3d.physics, game3d.rally). No window needed."""
import math
import unittest

from game3d.physics import (BALL_R, E_TABLE, G, NET_TOP, Paddle, World, length, predict, solve_shot)
from game3d.rally import WIN_SCORE, BallMachine, BotPaddle, Rally
from pong3d.protocol import TABLE_HEIGHT


def run(world, seconds, paddle=None, dt=1 / 60):
    events = []
    for _ in range(int(seconds / dt)):
        events += world.step(dt, paddle)
        if world.ball is None or not world.ball.alive:
            break
    return events


class TestFlight(unittest.TestCase):
    def test_free_fall(self):
        w = World()
        w.launch((0.0, 2.0, -2.0), (0.0, 0.0, 0.0))   # off the table, slow: drag is negligible
        run(w, 0.3)
        self.assertAlmostEqual(w.ball.pos[1], 2.0 - 0.5 * G * 0.3 ** 2, delta=0.01)

    def test_drag_slows_the_ball(self):
        w = World()
        w.launch((0.0, 3.0, -3.0), (0.0, 0.0, 8.0))
        run(w, 0.4)
        self.assertLess(w.ball.vel[2], 8.0 * 0.85)

    def test_table_bounce_height(self):
        w = World()
        h0 = 0.30
        w.launch((0.3, TABLE_HEIGHT + BALL_R + h0, -0.5), (0.0, 0.0, 0.0))
        ev = run(w, 0.5)
        self.assertEqual(ev[0].kind, "table")
        top = max(p[1] for _, p, _, _ in predict(w.ball.pos, w.ball.vel, 1.0, stop_at_table=True))
        self.assertAlmostEqual(top - TABLE_HEIGHT - BALL_R, h0 * E_TABLE ** 2, delta=0.03)

    def test_net_stops_a_low_ball(self):
        w = World()
        w.launch((0.0, NET_TOP - 0.05, -0.4), (0.0, 0.0, 4.0))
        ev = run(w, 1.0)
        self.assertEqual(ev[0].kind, "net")
        self.assertLess(w.ball.pos[2], 0.05)   # stays on its side

    def test_ball_goes_over_a_high_net_pass(self):
        w = World()
        w.launch((0.0, NET_TOP + 0.10, -0.6), (0.0, 0.5, 5.0))
        ev = run(w, 1.0)
        self.assertNotIn("net", [e.kind for e in ev])
        self.assertGreater(next(e for e in ev if e.kind == "table").pos[2], 0)

    def test_serves_land_on_target(self):
        m = BallMachine(seed=4)
        for _ in range(10):
            start, vel, target = m.next_ball()
            land = next(p for _, p, _, ev in predict(start, vel, 3.0) if ev == "table")
            self.assertLess(math.hypot(land[0] - target[0], land[2] - target[2]), 0.03)
            self.assertLess(land[2], 0)

    def test_solve_shot_clears_the_net(self):
        v = solve_shot((0.0, 1.0, -1.6), (0.2, TABLE_HEIGHT, 0.9), 0.6)
        traj = predict((0.0, 1.0, -1.6), v, 3.0)
        self.assertNotIn("net", [ev for *_, ev in traj])
        self.assertGreater(traj[-1][1][2], 0.7)


class TestPaddle(unittest.TestCase):
    def test_still_paddle_reflects(self):
        w = World()
        w.launch((0.0, 1.2, -1.2), (0.0, 0.0, -4.0))
        pad = Paddle((0.0, 1.2, -1.6), (0.0, 0.0, 1.0))
        ev = run(w, 0.2, pad, dt=1 / 120)
        self.assertEqual(ev[0].kind, "hit")
        self.assertGreater(w.ball.vel[2], 0)
        self.assertAlmostEqual(w.ball.vel[2], 0.8 * 4.0, delta=0.3)   # restitution, minus a bit of drag

    def test_moving_paddle_adds_speed(self):
        w = World()
        w.launch((0.0, 1.2, -1.2), (0.0, 0.0, -4.0))
        ev = run(w, 0.2, Paddle((0.0, 1.2, -1.6), (0.0, 0.0, 1.0), (0.0, 0.0, 3.0)), dt=1 / 120)
        self.assertEqual(ev[0].kind, "hit")
        self.assertGreater(w.ball.vel[2], 0.8 * 4.0 + 3.0)

    def test_fast_paddle_does_not_tunnel(self):
        """The paddle jumps 25 cm in one 1/30 s frame (7.5 m/s): the swept test still finds the ball."""
        w = World()
        w.launch((0.0, 1.2, -1.5), (0.0, 0.0, 0.0))
        w.step(1 / 30, Paddle((0.0, 1.2, -1.7), (0.0, 0.0, 1.0)))
        ev = w.step(1 / 30, Paddle((0.0, 1.2, -1.45), (0.0, 0.0, 1.0), (0.0, 0.0, 7.5)))
        self.assertIn("hit", [e.kind for e in ev])
        self.assertGreater(w.ball.vel[2], 5.0)

    def test_miss_outside_the_blade(self):
        w = World(assist=0.0)
        w.launch((0.0, 1.2, -1.2), (0.0, 0.0, -4.0))
        ev = run(w, 0.3, Paddle((0.3, 1.2, -1.6), (0.0, 0.0, 1.0)), dt=1 / 120)
        self.assertNotIn("hit", [e.kind for e in ev])

    def test_assist_widens_the_zone_and_aims(self):
        w = World(assist=1.0)
        w.launch((0.0, 1.2, -1.2), (0.0, 0.0, -4.0))
        ev = run(w, 3.0, Paddle((0.2, 1.2, -1.6), (0.0, 0.0, 1.0)), dt=1 / 120)   # 20 cm off
        kinds = [e.kind for e in ev]
        self.assertEqual(kinds[0], "hit")
        landing = next(e for e in ev if e.kind == "table")
        self.assertGreater(landing.pos[2], 0)      # lands on the opponent's half


class TestRally(unittest.TestCase):
    def play(self, assist, paddle_fn, seed=0, limit=900.0, opponent="machine"):
        r = Rally(assist=assist, seed=seed, opponent=opponent)
        t = 0.0
        while r.phase != "game_over" and t < limit:
            r.update(1 / 60, paddle_fn(r))
            t += 1 / 60
        return r

    def test_no_player_machine_wins(self):
        r = self.play(0.0, lambda r: None)
        self.assertEqual(r.score, [0, WIN_SCORE])
        self.assertIn("MACHINE WINS", r.message)

    def test_bot_wins_with_pure_physics(self):
        bot = BotPaddle()
        r = self.play(0.0, lambda r: bot.update(1 / 60, r), seed=1)
        self.assertEqual(r.score[0], WIN_SCORE)
        self.assertGreater(r.best_streak, 5)

    def test_cpu_opponent_rallies(self):
        """Against the computer the ball goes back and forth, and both sides win points."""
        bot = BotPaddle()
        r = self.play(0.6, lambda r: bot.update(1 / 60, r), seed=3, opponent="cpu")
        self.assertEqual(max(r.score), WIN_SCORE)
        self.assertGreater(r.best_rally, 3)            # several hits each way in one rally
        self.assertGreater(r.returns, r.score[0])     # returns that the cpu sent back

    def test_cpu_wins_when_nobody_plays(self):
        r = self.play(0.6, lambda r: None, opponent="cpu")
        self.assertEqual(r.score, [0, WIN_SCORE])
        self.assertIn("OPPONENT WINS", r.message)

    def test_cpu_serves_land_on_your_half(self):
        from game3d.opponent import CpuOpponent
        cpu = CpuOpponent(seed=1)
        for _ in range(10):
            start, vel, target = cpu.serve()
            land = next(p for _, p, _, ev in predict(start, vel, 3.0) if ev == "table")
            self.assertLess(land[2], 0)

    def test_cpu_hits_the_ball_back(self):
        from game3d.opponent import PLANE_Z, CpuOpponent
        w = World()
        cpu = CpuOpponent(level="hard", seed=0)
        w.opponent_shot = cpu.shot
        w.launch((0.0, 1.0, -1.5), solve_shot((0.0, 1.0, -1.5), (0.1, TABLE_HEIGHT, 0.8), 0.7))
        hit = None
        for _ in range(240):
            for e in w.step(1 / 60, None, opponent=cpu.update(1 / 60, w, ball_coming=True)):
                if e.kind == "hit":
                    hit = e
            if hit:
                break
        self.assertIsNotNone(hit)
        self.assertEqual(hit.who, "opponent")
        self.assertLess(w.ball.vel[2], 0)              # going back to the player
        self.assertGreater(hit.pos[2], PLANE_Z - 0.4)

    def test_restart(self):
        r = self.play(0.0, lambda r: None)
        r.restart()
        self.assertEqual(r.score, [0, 0])
        self.assertEqual(r.phase, "wait")

    def test_landing_marker(self):
        r = Rally(seed=2, opponent="machine")
        for _ in range(90):
            r.update(1 / 60, None)
            if r.phase == "incoming":
                break
        m = r.landing_marker()
        self.assertIsNotNone(m)
        self.assertLess(length((m[0] - r.last_target[0], 0, m[2] - r.last_target[2])), 0.05)


class TestEasyControl(unittest.TestCase):
    def test_aiming_at_the_ring_returns_the_ball(self):
        """Easy mode: put the paddle on the yellow ring (crossing point) and the ball goes back,
        even with pure physics (assist 0) and a still hand."""
        from game3d.control import EASY_NORMAL, HIT_PLANE_Z, easy_forward_speed
        from game3d.physics import Paddle
        from game3d.rally import crossing_point
        aim = {"p": (0.2, 1.0, HIT_PLANE_Z)}

        def player(r):
            cp = crossing_point(r, HIT_PLANE_Z)
            if cp is not None:
                aim["p"] = (cp[0] + 0.03, cp[1] - 0.03, HIT_PLANE_Z)   # 3 cm off, like a real hand
            return Paddle(aim["p"], EASY_NORMAL, (0.0, 0.0, easy_forward_speed(0.0)))
        r = Rally(assist=0.0, seed=5, opponent="machine")
        t = 0.0
        while r.phase != "game_over" and t < 900:
            r.update(1 / 60, player(r))
            t += 1 / 60
        self.assertEqual(r.score[0], WIN_SCORE)

    def test_easy_position_and_sensitivity(self):
        from game3d.control import HIT_PLANE_Z, READY_XY, clamp_sensitivity, easy_position
        self.assertEqual(easy_position((0.2, 1.0, -1.9)), (0.2, 1.0, HIT_PLANE_Z))
        x, y, _ = easy_position((0.4, 1.1, -1.5), sensitivity=2.0)
        self.assertAlmostEqual(x, READY_XY[0] + 0.4)
        self.assertAlmostEqual(y, READY_XY[1] + 0.2)
        self.assertEqual(clamp_sensitivity(9), 2.5)


class TestNaturalPaddle(unittest.TestCase):
    def face(self, *args, **kw):
        from game3d.control import natural_paddle_rot
        from pong3d.protocol import q_axes
        return q_axes(natural_paddle_rot(*args, **kw))[2]      # red (forehand) face normal

    def test_forehand_and_backhand(self):
        self.assertGreater(self.face((0.5, 1.0, -1.6), 0.0, (0, 0, 0))[2], 0.9)     # right side: red to the opponent
        self.assertLess(self.face((-0.4, 1.0, -1.6), 0.0, (0, 0, 0))[2], -0.9)      # across the body: black
        self.assertGreater(self.face((-0.5, 1.0, -1.6), 0.0, (0, 0, 0), hand=-1)[2], 0.9)  # lefty: forehand on the left

    def test_opponent_is_mirrored(self):
        self.assertLess(self.face((-0.5, 1.0, 1.65), 0.0, (0, 0, 0), 1, -1)[2], -0.9)

    def test_swing_closes_the_face_and_moves_forward(self):
        from game3d.control import follow_through_offset
        still = self.face((0.5, 1.0, -1.6), 0.0, (0, 0, 0))
        mid = self.face((0.5, 1.0, -1.6), 0.0, (0, 0, 0), swing=0.5)
        self.assertNotAlmostEqual(still[1], mid[1], places=2)
        self.assertGreater(follow_through_offset(0.5)[2], 0.15)
        self.assertEqual(follow_through_offset(0.0), (0.0, 0.0, 0.0))


class TestMirror(unittest.TestCase):
    J = {"ls": (-0.18, 0.5, 0.0), "rs": (0.18, 0.5, 0.0), "le": (-0.22, 0.25, 0.05), "re": (0.46, 0.5, 0.0),
         "lw": (-0.2, 0.05, 0.15), "rw": (0.72, 0.5, 0.0), "ri": (0.8, 0.5, 0.0), "lh": (-0.1, 0.0, 0.0),
         "rh": (0.1, 0.0, 0.0)}

    def test_stretched_arm_is_copied(self):
        from game3d.control import FORE, UPPER, mirror_joints
        o = mirror_joints(self.J, 0.0)
        self.assertAlmostEqual(o["rw"][0] - o["rs"][0], UPPER + FORE, places=3)   # straight, to the right
        self.assertAlmostEqual(o["rw"][1], o["rs"][1], places=3)                   # at shoulder height
        self.assertGreater(o["paddle_pos"][0], o["rw"][0] + 0.1)                   # paddle continues the arm
        self.assertLess(o["lw"][1], o["ls"][1])                                    # the other arm hangs

    def test_body_moves_sideways(self):
        from game3d.control import mirror_joints
        self.assertAlmostEqual(mirror_joints(self.J, 0.5)["pelvis"][0], 0.5)

    def test_paddle_handle_follows_the_hand(self):
        from game3d.control import mirror_joints, paddle_rot_from_hand
        from pong3d.protocol import q_axes
        o = mirror_joints(self.J, 0.0)
        _, up, normal = q_axes(paddle_rot_from_hand(o["paddle_pos"], o["paddle_up"], 0.0))
        for a, b in zip(up, o["paddle_up"]):
            self.assertAlmostEqual(a, b, places=5)
        self.assertGreater(normal[2], 0.9)       # forehand side: red face to the opponent


def _turn(p, deg):
    """Turn a point about the vertical axis; positive = the right side goes back (away from the table)."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return (p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c)


def _yaw_deg(q):
    """How far a body part is turned, from its right axis (same sign as _turn)."""
    from pong3d.protocol import q_axes
    r = q_axes(q)[0]
    return math.degrees(math.atan2(-r[2], r[0]))


class TestTorsoTwist(unittest.TestCase):
    """Objective 2: hips and shoulders turn separately, the waist twists between them."""

    def pose(self, shoulders_deg, hips_deg, hips=True, swap=False):
        J = dict(TestMirror.J)
        for k in ("ls", "rs", "le", "re", "lw", "rw", "ri"):
            J[k] = _turn(J[k], shoulders_deg)
        J["lh"], J["rh"] = _turn(J["lh"], hips_deg), _turn(J["rh"], hips_deg)
        if swap:
            J["lh"], J["rh"] = J["rh"], J["lh"]
        if not hips:
            del J["lh"], J["rh"]
        from game3d.control import mirror_joints
        return mirror_joints(J, 0.0)

    def test_hips_and_shoulders_turn_separately(self):
        o = self.pose(40, 15)
        self.assertAlmostEqual(_yaw_deg(o["q_chest"]), 40, delta=1)
        self.assertAlmostEqual(_yaw_deg(o["q_pelvis"]), 15, delta=1)
        self.assertAlmostEqual(_yaw_deg(o["q_waist"]), 27.5, delta=1.5)    # halfway: the twist

    def test_facing_the_camera_nothing_changes(self):
        from pong3d.protocol import q_axes
        o = self.pose(0, 0)
        for part in ("q_pelvis", "q_waist", "q_chest"):
            for a, b in zip(q_axes(o[part])[0], (1.0, 0.0, 0.0)):
                self.assertAlmostEqual(a, b, places=4)

    def test_chest_still_copies_the_shoulders(self):
        from pong3d.protocol import q_axes
        o = self.pose(35, 10)
        right, up, _ = q_axes(o["q_chest"])
        for a, b in zip(right, o["right"]):
            self.assertAlmostEqual(a, b, places=4)
        for a, b in zip(up, o["up"]):
            self.assertAlmostEqual(a, b, places=4)

    def test_pelvis_stays_upright_when_leaning(self):
        from game3d.control import mirror_joints
        from pong3d.protocol import q_axes
        J = {k: (v[0], v[1], v[2] + (0.2 if k[1] in "sewi" else 0.0)) for k, v in TestMirror.J.items()}
        o = mirror_joints(J, 0.0)                          # shoulders 20 cm forward of the hips
        self.assertGreater(q_axes(o["q_chest"])[1][2], 0.3)               # the chest leans forward
        for a, b in zip(q_axes(o["q_pelvis"])[1], (0.0, 1.0, 0.0)):
            self.assertAlmostEqual(a, b, places=6)

    def test_hips_out_of_the_picture_turn_half_as_much(self):
        o = self.pose(40, 0, hips=False)
        self.assertAlmostEqual(_yaw_deg(o["q_pelvis"]), 20, delta=1)

    def test_swapped_hips_are_recognised(self):
        o = self.pose(40, 15, swap=True)                   # Pose mixed up left and right hip
        self.assertAlmostEqual(_yaw_deg(o["q_pelvis"]), 15, delta=1)

    def test_twist_is_limited(self):
        o = self.pose(70, -10)                             # 80 degrees: no human waist does that
        self.assertAlmostEqual(_yaw_deg(o["q_chest"]) - _yaw_deg(o["q_pelvis"]), 60, delta=1)


class TestRaiseHandSwitch(unittest.TestCase):
    def joints(self, up):
        return {"ls": (-0.18, 0.5, 0.0), "lw": (-0.2, 0.75 if up else 0.05, 0.1)}

    def test_switches_after_one_second_once(self):
        from game3d.control import RaiseHandSwitch
        sw = RaiseHandSwitch(hand=1)            # right-handed: the free hand is the left one
        fired = [sw.update(1 / 30, self.joints(True)) for _ in range(90)]
        self.assertEqual(sum(fired), 1)          # held 3 s: only one switch
        self.assertTrue(any(fired[25:35]))       # after about 1 s
        sw.update(1 / 30, self.joints(False))    # hand down re-arms it
        self.assertEqual(sum(sw.update(1 / 30, self.joints(True)) for _ in range(40)), 1)

    def test_paddle_hand_does_not_switch(self):
        from game3d.control import RaiseHandSwitch
        sw = RaiseHandSwitch(hand=1)
        j = {"rs": (0.18, 0.5, 0.0), "rw": (0.2, 0.8, 0.1), "ls": (-0.18, 0.5, 0.0), "lw": (-0.2, 0.05, 0.1)}
        self.assertFalse(any(sw.update(1 / 30, j) for _ in range(60)))
        self.assertFalse(any(sw.update(1 / 30, None) for _ in range(5)))


if __name__ == "__main__":
    unittest.main()
