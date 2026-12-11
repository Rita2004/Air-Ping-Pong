"""Game logic tests (no graphics). Run from the repo root:  python -m unittest discover -s tests -t ."""
import random
import unittest

from pong3d.protocol import TABLE_HEIGHT, q_look
from game3d.match import Match
from game3d.physics import (BALL_RADIUS, Ball, BallPhysics, Event, PaddlePose, simulate)
from game3d.rules import Referee
from game3d.shots import SURFACE_Y, assist_return, first_landing, solve_serve, solve_shot


def ev(kind, side=0, player=-1):
    return Event(kind, 0.0, (0.0, 0.0, 0.0), side=side, player=player)


class TestPhysics(unittest.TestCase):
    def test_ittf_drop_bounce(self):
        b = Ball((0.3, TABLE_HEIGHT + BALL_RADIUS + 0.30, -0.5))
        path, _ = simulate(b, 1.2, stop_at=())
        first_up = next(i for i, (_, s) in enumerate(path) if s.vel[1] > 0)
        peak = max(s.pos[1] for _, s in path[first_up:first_up + 200]) - TABLE_HEIGHT - BALL_RADIUS
        self.assertAlmostEqual(peak, 0.23, delta=0.015)   # ITTF: about 23 cm from 30 cm

    def test_terminal_speed(self):
        b = Ball((0.0, 500.0, 0.0))
        ph = BallPhysics()
        for _ in range(1000):
            ph.step(b, 1 / 200)
        self.assertTrue(8.0 < -b.vel[1] < 9.5, b.vel)

    def test_spin_bends_the_flight(self):
        def landing(spin):
            _, events = simulate(Ball((0, 1.0, -1.5), (0, 1.5, 7.0), spin), 2.0, stop_at=("table", "floor", "net"))
            return events[0].pos[2]
        self.assertLess(landing((150, 0, 0)), landing((0, 0, 0)))    # topspin dips
        self.assertGreater(landing((-150, 0, 0)), landing((0, 0, 0)))  # backspin floats

    def test_low_ball_stopped_by_net(self):
        _, events = simulate(Ball((0, TABLE_HEIGHT + 0.08, -0.5), (0, 0, 6)), 1.0)
        self.assertEqual(events[0].kind, "net")
        self.assertLess(events[1].pos[2], 0.0)

    def test_paddle_returns_ball(self):
        ph = BallPhysics()
        b = Ball((0, 1.0, -1.40), (0, 0, -5))
        q = q_look((0, 0, 1), (0, 1, 0))
        a, c = PaddlePose((0, 1.0, -1.50), q), PaddlePose((0, 1.0, -1.4333), q)
        hits = []
        for _ in range(6):
            hits += [e for e in ph.step(b, 1 / 60, {0: (a, c)}) if e.kind == "paddle"]
            a, c = c, PaddlePose((0, 1.0, c.pos[2] + 4 / 60), q)
        self.assertEqual(len(hits), 1)
        self.assertGreater(b.vel[2], 7.0)

    def test_paddle_cannot_tunnel(self):
        # paddle at 10 m/s crosses the ball between two frames
        ph = BallPhysics()
        b = Ball((0, 1.0, -1.40), (0, 0, 0))
        q = q_look((0, 0, 1), (0, 1, 0))
        events = ph.step(b, 1 / 30, {0: (PaddlePose((0, 1.0, -1.55), q), PaddlePose((0, 1.0, -1.2167), q))})
        self.assertEqual([e.kind for e in events], ["paddle"])


class TestReferee(unittest.TestCase):
    def test_good_serve_then_no_return(self):
        r = Referee(first_server=0)
        self.assertIsNone(r.on_event(ev("paddle", player=0)))
        self.assertIsNone(r.on_event(ev("table", side=-1)))
        self.assertIsNone(r.on_event(ev("table", side=1)))
        out = r.on_event(ev("table", side=1))
        self.assertEqual(out.winner, 0)
        self.assertEqual(r.score, [1, 0])

    def test_serve_faults(self):
        cases = [[("table", 1)], [("table", -1), ("table", -1)], [("floor", 0)]]
        for seq in cases:
            r = Referee(first_server=0)
            r.on_event(ev("paddle", player=0))
            out = None
            for kind, side in seq:
                out = out or r.on_event(ev(kind, side=side))
            self.assertEqual(out.winner, 1, seq)

    def test_missed_toss(self):
        r = Referee(first_server=1)
        self.assertEqual(r.on_event(ev("floor")).winner, 0)

    def test_net_let(self):
        r = Referee(first_server=0)
        r.on_event(ev("paddle", player=0))
        r.on_event(ev("table", side=-1))
        r.on_event(ev("net"))
        out = r.on_event(ev("table", side=1))
        self.assertTrue(out.let)
        self.assertEqual(r.score, [0, 0])

    def rally(self):
        r = Referee(first_server=0)
        for e in (ev("paddle", player=0), ev("table", side=-1), ev("table", side=1)):
            r.on_event(e)
        return r

    def test_rally_rules(self):
        r = self.rally()
        self.assertIsNone(r.on_event(ev("paddle", player=1)))       # good return
        self.assertIsNone(r.on_event(ev("table", side=-1)))
        self.assertEqual(r.on_event(ev("floor")).winner, 1)         # player 0 never hit it

        r = self.rally()
        r.on_event(ev("paddle", player=1))
        self.assertEqual(r.on_event(ev("table", side=1)).winner, 0)   # own half

        r = self.rally()
        r.on_event(ev("paddle", player=1))
        self.assertEqual(r.on_event(ev("paddle", player=0)).winner, 1)  # volley

        r = self.rally()
        r.on_event(ev("paddle", player=1))
        self.assertEqual(r.on_event(ev("paddle", player=1)).winner, 0)  # double hit

        r = self.rally()
        r.on_event(ev("paddle", player=1))
        self.assertEqual(r.on_event(ev("floor")).winner, 0)          # out without bouncing

    def test_service_rotation_and_deuce(self):
        r = Referee(first_server=0)
        servers = []
        for i in range(24):
            servers.append(r.server)
            r.score[i % 2] += 1
        self.assertEqual(servers[:6], [0, 0, 1, 1, 0, 0])
        self.assertEqual(servers[20:24], [0, 1, 0, 1])    # every point from 10-10

    def test_game_over(self):
        r = Referee()
        r.score = [11, 9]
        self.assertTrue(r.game_over)
        r.score = [11, 10]
        self.assertFalse(r.game_over)
        r.score = [13, 11]
        self.assertEqual(r.winner, 0)


class TestShots(unittest.TestCase):
    def test_solve_shot_hits_target(self):
        rng = random.Random(0)
        for _ in range(10):
            start = (rng.uniform(-0.5, 0.5), rng.uniform(0.9, 1.3), 1.6)
            target = (rng.uniform(-0.6, 0.6), SURFACE_Y, -rng.uniform(0.3, 1.2))
            v = solve_shot(start, target, rng.uniform(0.5, 0.9), (-100.0, 0.0, 0.0))
            land, _, net = first_landing(Ball(start, v, (-100.0, 0.0, 0.0)))
            self.assertFalse(net)
            self.assertLess(abs(land[0] - target[0]) + abs(land[2] - target[2]), 0.04)

    def test_serves_are_legal(self):
        for seed in range(8):
            for start, server in (((0.0, 1.0, -1.52), 0), ((0.2, 1.0, 1.55), 1)):
                v, spin = solve_serve(start, server, random.Random(seed))
                _, events = simulate(Ball(start, v, spin), 2.0, stop_at=("floor",), max_events=3)
                s = -1 if server == 0 else 1
                self.assertEqual([(e.kind, e.side) for e in events[:2]], [("table", s), ("table", -s)])

    def test_assist_forgives_small_errors_only(self):
        long_ball = Ball((0.0, 1.0, -1.5), (0.0, 2.0, 8.0))       # lands about 20 cm past the far end
        land, _, _ = first_landing(long_ball)
        self.assertGreater(land[2], 1.37)
        v = assist_return(long_ball, 0, 0.7)
        land2, _, _ = first_landing(Ball(long_ball.pos, v, long_ball.spin))
        self.assertTrue(0.3 < land2[2] < 1.37)
        self.assertEqual(assist_return(long_ball, 0, 0.0), long_ball.vel)
        way_out = Ball((0.0, 1.0, -1.5), (0.0, 3.0, 14.0))
        self.assertEqual(assist_return(way_out, 0, 0.3), way_out.vel)


class TestMatch(unittest.TestCase):
    def test_bot_match_has_rallies(self):
        m = Match({0: "bot", 1: "bot"}, bot_level="normal", points_to_win=3, seed=1)
        hits, frames = [], 0
        while m.state != "game_over" and frames < 60 * 60 * 5:
            prev = m.state
            m.update(1 / 60)
            frames += 1
            if m.state == "point" and prev != "point":
                hits.append(m.hits_in_rally)
        self.assertEqual(m.state, "game_over")
        self.assertGreater(sum(hits) / len(hits), 3.0)


if __name__ == "__main__":
    unittest.main()
