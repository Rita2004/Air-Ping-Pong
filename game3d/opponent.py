"""The computer opponent at the far end of the table: serves, moves to the ball, hits it back.

It plays like a decent club player who makes mistakes on purpose, so you can win:
  * it reacts after a short delay and moves at a limited speed (a wide ball beats it);
  * on some balls it misjudges the position and misses (miss chance by level);
  * its returns aim at a random spot on your half, with an aim error that sometimes
    sends the ball out or into the net.
Its hits go through the same physics contact as yours; only the outgoing
direction is chosen by its aim (that is its "technique").
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional, Tuple

from pong3d.protocol import TABLE_HEIGHT

from .physics import Paddle, World, length, predict, solve_shot

Vec3 = Tuple[float, float, float]

PLANE_Z = 1.65                          # where the opponent stands to hit, behind its table end
READY: Vec3 = (0.0, 1.0, PLANE_Z)
NORMAL = (0.0, 0.3, -0.9539392)         # face toward the player, opened 17 degrees

LEVELS = {   # reaction s, max speed m/s, miss chance, aim error m, flight time of its shots s
    "easy": dict(reaction=0.28, max_speed=2.2, miss=0.25, aim_error=0.13, flight=0.95),
    "normal": dict(reaction=0.20, max_speed=3.0, miss=0.14, aim_error=0.10, flight=0.80),
    "hard": dict(reaction=0.13, max_speed=4.2, miss=0.06, aim_error=0.06, flight=0.66),
}


@dataclass
class CpuOpponent:
    level: str = "normal"
    seed: Optional[int] = None
    pos: Vec3 = READY
    vel: Vec3 = (0.0, 0.0, 0.0)
    rng: random.Random = field(init=False)
    _seen: float = 0.0
    _following: bool = False
    _offset: float = 0.0              # where it goes wrong when it decided to miss this ball

    def __post_init__(self):
        self.rng = random.Random(None if self.seed is None else self.seed + 1000)

    @property
    def p(self) -> dict:
        return LEVELS[self.level]

    def update(self, dt: float, world: World, ball_coming: bool) -> Paddle:
        """Move for one frame. `ball_coming`: the ball was hit by the player and is on its way."""
        target, swing = (READY[0] * 0.5 + self.pos[0] * 0.5, READY[1], PLANE_Z), False
        b = world.ball
        if ball_coming and b is not None and b.alive and b.vel[2] > 0:
            if not self._following:              # a new ball: decide now whether it will misjudge it
                self._following, self._seen = True, 0.0
                miss = self.rng.random() < self.p["miss"]
                self._offset = self.rng.choice((-1, 1)) * self.rng.uniform(0.28, 0.45) if miss else 0.0
            self._seen += dt
            if self._seen >= self.p["reaction"]:
                traj = predict(b.pos, b.vel, t_max=2.0, stop_at_table=False)
                cross = next((q for _, q, _, ev in traj if q[2] >= PLANE_Z or ev == "floor"), None)
                if cross is not None and cross[1] > 0.3:
                    target = (cross[0] + self._offset, min(1.8, max(0.8, cross[1])), PLANE_Z)
                    swing = length((b.pos[0] - self.pos[0], 0.0, b.pos[2] - self.pos[2])) < 0.6
        else:
            self._following = False
        step = tuple(t - q for t, q in zip(target, self.pos))
        dist = length(step)
        move = min(dist, self.p["max_speed"] * dt)
        new = self.pos if dist < 1e-9 else tuple(q + s / dist * move for q, s in zip(self.pos, step))
        vel = tuple((a - b_) / dt for a, b_ in zip(new, self.pos)) if dt > 0 else (0.0, 0.0, 0.0)
        if swing:
            vel = (vel[0], vel[1], vel[2] - 2.0)   # stroke toward the player
        self.pos, self.vel = new, vel              # type: ignore[assignment]
        return Paddle(self.pos, NORMAL, self.vel)

    def _target(self) -> Vec3:
        e = self.p["aim_error"]
        return (self.rng.uniform(-0.5, 0.5) + self.rng.gauss(0, e), TABLE_HEIGHT,
                self.rng.uniform(-1.1, -0.5) + self.rng.gauss(0, e))

    def shot(self, pos: Vec3, v_phys: Vec3) -> Vec3:
        """Outgoing velocity of its return (World.opponent_shot)."""
        T = self.p["flight"] * self.rng.uniform(0.9, 1.1)
        return solve_shot(pos, self._target(), T)

    def serve(self) -> Tuple[Vec3, Vec3, Vec3]:
        """(start, velocity, target) of a serve from where it stands."""
        start = (self.pos[0], TABLE_HEIGHT + 0.22, PLANE_Z - 0.1)
        target = (self.rng.uniform(-0.45, 0.45), TABLE_HEIGHT, self.rng.uniform(-1.0, -0.65))
        return start, solve_shot(start, target, self.p["flight"] * 1.05), target
