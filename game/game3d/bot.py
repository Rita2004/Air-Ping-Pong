"""A computer opponent, so the game is playable on one PC until online play exists.

The bot predicts where the ball will be after it bounces on its half, moves
its paddle there at a limited speed, and returns the ball with a solved shot
toward a random point of the other half. Difficulty sets how often it misses
and how precisely it aims. Later the remote player replaces it: same paddle,
same events, but the poses come from the network.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Tuple

from pong3d.protocol import q_look, v_add, v_len, v_scale, v_sub

from .physics import HALF_L, HALF_W, Ball, Event, player_side
from .shots import SURFACE_Y, clamp, predict_hit_point, solve_serve, solve_shot

Vec3 = Tuple[float, float, float]


@dataclass
class BotLevel:
    miss_rate: float
    aim_error: float     # m, std of the landing error
    max_speed: float     # m/s of the paddle
    flight: Tuple[float, float]
    topspin: float       # rad/s


LEVELS = {
    "easy": BotLevel(0.15, 0.12, 2.5, (0.75, 1.0), 60.0),
    "normal": BotLevel(0.07, 0.08, 3.5, (0.6, 0.85), 110.0),
    "hard": BotLevel(0.02, 0.04, 5.0, (0.45, 0.7), 160.0),
}


class Bot:
    def __init__(self, player: int = 1, level: str = "normal", seed: Optional[int] = None):
        self.player = player
        self.side = player_side(player)
        self.level = LEVELS[level]
        self.rng = random.Random(seed)
        self.home: Vec3 = (0.0, 1.0, self.side * (HALF_L + 0.30))
        self.paddle_pos: Vec3 = self.home
        self.paddle_vel: Vec3 = (0.0, 0.0, 0.0)
        # forehand face toward the other player
        self.paddle_rot = q_look((0.0, 0.15, -float(self.side)), (0.3 * self.side, 1.0, 0.0))
        self.plan: Optional[Tuple[float, Vec3]] = None
        self.planned = False
        self.will_miss = False

    def toss_position(self) -> Vec3:
        return (self.rng.uniform(-0.3, 0.3), 1.0, self.side * (HALF_L + 0.18))

    def forget(self) -> None:
        """Call after every paddle contact: the ball's future changed."""
        self.plan = None
        self.planned = False

    def wants_ball(self, referee) -> bool:
        return referee.last_hitter is not None and referee.last_hitter != self.player and not referee.over

    def update(self, t: float, dt: float, ball: Ball, referee) -> Optional[Event]:
        coming = ball.vel[2] * self.side > 0.0
        if self.wants_ball(referee) and coming and not self.planned:
            self.planned = True
            hit = predict_hit_point(ball, self.player)
            self.plan = (t + hit[0], hit[1]) if hit else None
            self.will_miss = self.rng.random() < self.level.miss_rate

        target = self.home
        if self.plan is not None:
            hp = self.plan[1]
            target = (hp[0], hp[1], hp[2] + self.side * 0.03)
        self._move_toward(target, dt)

        if self.plan is not None and t >= self.plan[0] - 0.5 * dt:
            self.plan = None
            close = v_len(v_sub(ball.pos, self.paddle_pos)) < 0.25
            if self.will_miss or not close:
                return None
            return self._strike(t, ball)
        return None

    def serve(self, t: float, ball: Ball) -> Event:
        v, spin = solve_serve(ball.pos, self.player, self.rng)
        ball.vel, ball.spin = v, spin
        self.paddle_pos = v_add(ball.pos, (0.0, 0.0, self.side * 0.03))
        return Event("paddle", t, ball.pos, player=self.player, speed=v_len(v))

    def _strike(self, t: float, ball: Ball) -> Event:
        lv = self.level
        tx = clamp(self.rng.uniform(-0.55, 0.55) + self.rng.gauss(0.0, lv.aim_error), -HALF_W + 0.05, HALF_W - 0.05)
        tz = -self.side * clamp(self.rng.uniform(0.45, 1.15) + self.rng.gauss(0.0, lv.aim_error), 0.1, HALF_L - 0.03)
        spin = (-self.side * lv.topspin, 0.0, 0.0)  # topspin toward the other player
        v = solve_shot(ball.pos, (tx, SURFACE_Y, tz), self.rng.uniform(*lv.flight), spin)
        ball.vel, ball.spin = v, spin
        self.paddle_vel = v_scale(v, 0.3)
        return Event("paddle", t, ball.pos, player=self.player, speed=v_len(v))

    def _move_toward(self, target: Vec3, dt: float) -> None:
        d = v_sub(target, self.paddle_pos)
        dist = v_len(d)
        step = self.level.max_speed * dt
        if dist <= step or dist < 1e-6:
            new = target
        else:
            new = v_add(self.paddle_pos, v_scale(d, step / dist))
        self.paddle_vel = v_scale(v_sub(new, self.paddle_pos), 1.0 / dt) if dt > 0 else (0.0, 0.0, 0.0)
        self.paddle_pos = new
