"""Ball physics, independent of Ursina so it can be unit-tested.

World frame = player 0's frame (see docs/PROTOCOL.md): meters, origin on the
floor under the table center, +x right, +y up, +z toward player 1.

Model: gravity, quadratic air drag, Magnus force from spin, and impulse-based
collisions (restitution along the normal, Coulomb friction along the surface,
capped at rolling) with the table, the net, the floor and the paddles. The ball
is integrated with small fixed substeps so a paddle moving at 8 m/s cannot
tunnel through it.

Ball size and mass are the ITTF values. Drag, lift, friction and paddle
restitution are reasonable approximations, meant to be tuned by feel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from pong3d.protocol import (NET_HEIGHT, NET_OVERHANG, QUAT_IDENTITY, TABLE_HEIGHT, TABLE_LENGTH,
                             TABLE_WIDTH, q_rotate, q_slerp, v_add, v_cross, v_dot, v_len,
                             v_lerp, v_scale, v_sub)

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]

BALL_RADIUS = 0.020          # ITTF: 40 mm diameter
BALL_MASS = 0.0027           # ITTF: 2.7 g
SHELL_K = 2.0 / 3.0          # I = k m r^2 for a thin hollow sphere
GRAVITY = 9.81
AIR_DENSITY = 1.2
DRAG_COEF = 0.47             # smooth sphere around Re 3e4
LIFT_COEF = 0.30             # Magnus, approximate
_AREA = math.pi * BALL_RADIUS ** 2
K_DRAG = 0.5 * AIR_DENSITY * DRAG_COEF * _AREA / BALL_MASS              # a = -K_DRAG |v| v
K_MAGNUS = 0.5 * AIR_DENSITY * LIFT_COEF * _AREA * BALL_RADIUS / BALL_MASS  # a = K_MAGNUS (w x v)
SPIN_DECAY = 0.15            # 1/s, slow loss of spin in the air

TABLE_RESTITUTION = 0.91     # gives the ITTF bounce (about 23 cm from a 30 cm drop) once air drag is included
TABLE_FRICTION = 0.25
NET_RESTITUTION = 0.15
NET_CORD_RESTITUTION = 0.35
FLOOR_RESTITUTION = 0.6
FLOOR_FRICTION = 0.4
PADDLE_RESTITUTION = 0.80
PADDLE_FRICTION = 0.60       # rubber grips the ball: this is where spin comes from
BLADE_RADIUS = 0.078         # blade treated as a disc (real blades are about 150 x 158 mm)
PADDLE_COOLDOWN = 0.08       # s, one hit per contact

NET_TOP = TABLE_HEIGHT + NET_HEIGHT
HALF_W = TABLE_WIDTH / 2.0
HALF_L = TABLE_LENGTH / 2.0


@dataclass
class Ball:
    pos: Vec3
    vel: Vec3 = (0.0, 0.0, 0.0)
    spin: Vec3 = (0.0, 0.0, 0.0)  # angular velocity, rad/s

    def copy(self) -> "Ball":
        return replace(self)


@dataclass
class PaddlePose:
    """Blade center, orientation (protocol convention) and velocity, in the world frame."""
    pos: Vec3
    rot: Quat = QUAT_IDENTITY
    vel: Optional[Vec3] = None

    @property
    def normal(self) -> Vec3:
        return q_rotate(self.rot, (0.0, 0.0, 1.0))


@dataclass
class Event:
    kind: str                 # "table", "net", "floor", "paddle"
    t: float
    pos: Vec3
    side: int = 0             # table: -1 on player 0's half (z<0), +1 on player 1's half
    player: int = -1          # paddle: who hit
    speed: float = 0.0        # impact speed, for sounds and effects


def side_of_z(z: float) -> int:
    return -1 if z < 0.0 else 1


def player_side(player: int) -> int:
    return -1 if player == 0 else 1


def acceleration(vel: Vec3, spin: Vec3) -> Vec3:
    speed = v_len(vel)
    drag = v_scale(vel, -K_DRAG * speed)
    magnus = v_scale(v_cross(spin, vel), K_MAGNUS)
    return (drag[0] + magnus[0], -GRAVITY + drag[1] + magnus[1], drag[2] + magnus[2])


def bounce(ball: Ball, n: Vec3, e: float, mu: float, surface_vel: Vec3 = (0.0, 0.0, 0.0)) -> float:
    """Impulse response of the ball on a surface with unit normal n (pointing toward the ball).

    Returns the normal impact speed (0 if the ball was not approaching).
    """
    v_rel = v_sub(ball.vel, surface_vel)
    vn = v_dot(v_rel, n)
    if vn >= 0.0:
        return 0.0
    jn = -(1.0 + e) * vn
    r_vec = v_scale(n, -BALL_RADIUS)
    v_ct = v_add(v_sub(v_rel, v_scale(n, vn)), v_cross(ball.spin, r_vec))
    slip = v_len(v_ct)
    dv = v_scale(n, jn)
    dw = (0.0, 0.0, 0.0)
    if slip > 1e-9:
        t_hat = v_scale(v_ct, -1.0 / slip)
        jt = min(mu * jn, slip / (1.0 + 1.0 / SHELL_K))
        dv = v_add(dv, v_scale(t_hat, jt))
        dw = v_scale(v_cross(r_vec, t_hat), jt / (SHELL_K * BALL_RADIUS ** 2))
    ball.vel = v_add(ball.vel, dv)
    ball.spin = v_add(ball.spin, dw)
    return -vn


def _pose_at(a: PaddlePose, b: PaddlePose, s: float) -> PaddlePose:
    return PaddlePose(v_lerp(a.pos, b.pos, s), q_slerp(a.rot, b.rot, s))


class BallPhysics:
    """Steps one ball. Paddles are given per frame as (pose at frame start, pose at frame end)."""

    def __init__(self, substep: float = 1.0 / 600.0):
        self.substep = substep
        self.t = 0.0
        self._last_paddle_hit: Dict[int, float] = {}
        self._last_net = -1.0
        self._on_floor = False

    def reset(self) -> None:
        self._last_paddle_hit.clear()
        self._last_net = -1.0
        self._on_floor = False

    def step(self, ball: Ball, dt: float,
             paddles: Optional[Dict[int, Tuple[PaddlePose, PaddlePose]]] = None) -> List[Event]:
        events: List[Event] = []
        paddles = paddles or {}
        n = max(1, int(math.ceil(dt / self.substep)))
        h = dt / n
        vels = {}
        for pid, (a, b) in paddles.items():
            vels[pid] = b.vel if b.vel is not None else (
                v_scale(v_sub(b.pos, a.pos), 1.0 / dt) if dt > 1e-6 else (0.0, 0.0, 0.0))
        for i in range(n):
            prev = ball.pos
            acc = acceleration(ball.vel, ball.spin)
            ball.vel = v_add(ball.vel, v_scale(acc, h))
            ball.pos = v_add(ball.pos, v_scale(ball.vel, h))
            ball.spin = v_scale(ball.spin, math.exp(-SPIN_DECAY * h))
            self.t += h
            self._collide_table(ball, prev, events)
            self._collide_net(ball, prev, events)
            self._collide_floor(ball, events)
            for pid, (a, b) in paddles.items():
                self._collide_paddle(ball, prev, pid, _pose_at(a, b, i / n), _pose_at(a, b, (i + 1) / n),
                                     vels[pid], events)
        return events

    # -- surfaces -----------------------------------------------------------
    def _collide_table(self, ball: Ball, prev: Vec3, events: List[Event]) -> None:
        x, y, z = ball.pos
        if abs(x) > HALF_W or abs(z) > HALF_L:
            return
        surface = TABLE_HEIGHT + BALL_RADIUS
        if y < surface and prev[1] >= surface - 0.02 and ball.vel[1] < 0.0:
            ball.pos = (x, surface, z)
            speed = bounce(ball, (0.0, 1.0, 0.0), TABLE_RESTITUTION, TABLE_FRICTION)
            if speed > 0.0:
                events.append(Event("table", self.t, ball.pos, side=side_of_z(z), speed=speed))

    def _collide_net(self, ball: Ball, prev: Vec3, events: List[Event]) -> None:
        x, y, z = ball.pos
        if abs(x) > HALF_W + NET_OVERHANG + BALL_RADIUS or y - BALL_RADIUS > NET_TOP or y < TABLE_HEIGHT:
            return
        crossed = (prev[2] < 0.0) != (z < 0.0)
        if not crossed and abs(z) >= BALL_RADIUS:
            return
        came_from = side_of_z(prev[2]) if prev[2] != 0.0 else -side_of_z(ball.vel[2])
        if y <= NET_TOP:      # body of the net: soft, kills most of the speed
            ball.pos = (x, y, came_from * (BALL_RADIUS + 1e-3))
            speed = bounce(ball, (0.0, 0.0, float(came_from)), NET_RESTITUTION, 0.5)
            ball.vel = (ball.vel[0] * 0.5, ball.vel[1] * 0.5, ball.vel[2])
        else:                 # clips the cord along the top
            dz = z if abs(z) > 1e-4 else came_from * 1e-4
            d = math.hypot(y - NET_TOP, dz)
            nrm = (0.0, (y - NET_TOP) / d, dz / d)
            ball.pos = (x, NET_TOP + nrm[1] * (BALL_RADIUS + 1e-3), nrm[2] * (BALL_RADIUS + 1e-3))
            speed = bounce(ball, nrm, NET_CORD_RESTITUTION, 0.1)
        if speed > 0.0 and self.t - self._last_net > 0.05:
            events.append(Event("net", self.t, ball.pos, speed=speed))
            self._last_net = self.t

    def _collide_floor(self, ball: Ball, events: List[Event]) -> None:
        if ball.pos[1] >= BALL_RADIUS:
            return
        ball.pos = (ball.pos[0], BALL_RADIUS, ball.pos[2])
        speed = bounce(ball, (0.0, 1.0, 0.0), FLOOR_RESTITUTION, FLOOR_FRICTION)
        if not self._on_floor:
            events.append(Event("floor", self.t, ball.pos, speed=speed))
            self._on_floor = True

    def _collide_paddle(self, ball: Ball, prev: Vec3, pid: int, pa: PaddlePose, pb: PaddlePose,
                        pvel: Vec3, events: List[Event]) -> None:
        if self.t - self._last_paddle_hit.get(pid, -1.0) < PADDLE_COOLDOWN:
            return
        na, nb = pa.normal, pb.normal
        d0 = v_dot(v_sub(prev, pa.pos), na)
        d1 = v_dot(v_sub(ball.pos, pb.pos), nb)
        if not ((d0 > 0.0) != (d1 > 0.0) or abs(d1) < BALL_RADIUS):
            return
        rel = v_sub(ball.pos, pb.pos)
        in_plane = v_sub(rel, v_scale(nb, d1))
        if v_len(in_plane) > BLADE_RADIUS + 0.5 * BALL_RADIUS:
            return
        side = 1.0 if d0 > 0.0 else -1.0          # the face the ball came from
        n = v_scale(nb, side)
        speed = bounce(ball, n, PADDLE_RESTITUTION, PADDLE_FRICTION, surface_vel=pvel)
        if speed <= 0.0:
            return
        ball.pos = v_add(v_add(pb.pos, in_plane), v_scale(n, BALL_RADIUS + 1e-3))
        self._last_paddle_hit[pid] = self.t
        self._on_floor = False
        events.append(Event("paddle", self.t, ball.pos, player=pid, speed=speed))


def simulate(ball: Ball, duration: float, dt: float = 1.0 / 240.0, stop_at=("floor",),
             max_events: int = 10) -> Tuple[List[Tuple[float, Ball]], List[Event]]:
    """Free flight from a copy of `ball`. Returns the sampled path and the events, stopping at `stop_at`."""
    b = ball.copy()
    ph = BallPhysics(substep=dt)
    path = [(0.0, b.copy())]
    events: List[Event] = []
    t = 0.0
    while t < duration:
        ev = ph.step(b, dt)
        t += dt
        path.append((t, b.copy()))
        if ev:
            events.extend(ev)
            if any(e.kind in stop_at for e in ev) or len(events) >= max_events:
                break
    return path, events
