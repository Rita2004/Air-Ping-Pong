"""Trajectory tools built on the physics: aim a shot, plan a legal serve, assist a player's hit.

All solvers simulate the real physics (drag and spin included) and correct the
launch velocity by shooting: aim, see where it lands, fix the error, repeat.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

from pong3d.protocol import TABLE_HEIGHT, v_lerp

from .physics import (BALL_RADIUS, GRAVITY, HALF_L, HALF_W, Ball, Event, player_side,
                      simulate)

Vec3 = Tuple[float, float, float]
SURFACE_Y = TABLE_HEIGHT + BALL_RADIUS


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def first_landing(ball: Ball, max_t: float = 2.5) -> Tuple[Optional[Vec3], float, bool]:
    """Where the ball first comes down to table height: (point, time, touched the net first)."""
    path, events = simulate(ball, max_t, stop_at=("table", "net", "floor"), max_events=1)
    for e in events:
        if e.kind == "table":
            return e.pos, e.t, False
        if e.kind == "net":
            return e.pos, e.t, True
    # passed the table: interpolate where it crossed the table plane on the way down
    for (t0, a), (t1, b) in zip(path, path[1:]):
        if a.pos[1] >= SURFACE_Y > b.pos[1] and b.vel[1] < 0.0:
            s = (a.pos[1] - SURFACE_Y) / (a.pos[1] - b.pos[1])
            p = v_lerp(a.pos, b.pos, s)
            return (p[0], SURFACE_Y, p[2]), t0 + s * (t1 - t0), False
    return None, max_t, False


def solve_shot(start: Vec3, target: Vec3, flight_time: float, spin: Vec3 = (0.0, 0.0, 0.0),
               iterations: int = 8, tol: float = 0.01) -> Vec3:
    """Launch velocity so the ball first lands on `target` (on the table) after about `flight_time` s."""
    t = flight_time
    vx = (target[0] - start[0]) / t
    vz = (target[2] - start[2]) / t
    vy = (target[1] - start[1]) / t + 0.5 * GRAVITY * t
    for _ in range(iterations):
        land, t_land, net = first_landing(Ball(start, (vx, vy, vz), spin), max_t=2.0 * t + 1.0)
        if net:
            vy += 0.5
            continue
        if land is None:
            break
        ex, ez = target[0] - land[0], target[2] - land[2]
        if abs(ex) < tol and abs(ez) < tol:
            break
        tl = max(t_land, 0.1)
        vx += ex / tl
        vz += ez / tl
    return (vx, vy, vz)


def solve_serve(start: Vec3, server: int, rng: random.Random, aim_x: Optional[float] = None,
                spin: Optional[Vec3] = None) -> Tuple[Vec3, Vec3]:
    """(velocity, spin) of a legal serve: own half first, then the receiver's half, no net."""
    s = player_side(server)
    if spin is None:
        spin = (rng.uniform(-60.0, 60.0), rng.uniform(-40.0, 40.0), 0.0)
    # low contact points need a steep, short first leg (small t, first bounce near the end line)
    candidates = [(z1, t) for z1 in (0.5, 0.7, 0.9, 1.05, 1.2) for t in (0.06, 0.09, 0.12, 0.16, 0.2, 0.25, 0.3)]
    rng.shuffle(candidates)
    best = None
    for z1, t in candidates:
        x1 = clamp((aim_x if aim_x is not None else rng.uniform(-0.4, 0.4)) * 0.5 + start[0] * 0.5,
                   -HALF_W + 0.15, HALF_W - 0.15)
        target = (x1, SURFACE_Y, s * z1)
        v = solve_shot(start, target, t, spin, iterations=5)
        _, events = simulate(Ball(start, v, spin), 2.0, stop_at=("floor",), max_events=3)
        kinds = [(e.kind, e.side) for e in events]
        if len(kinds) >= 2 and kinds[0] == ("table", s) and kinds[1] == ("table", -s):
            return v, spin
        if best is None:
            best = (v, spin)
    return best


def assist_return(ball: Ball, hitter: int, assist: float, max_forgive: float = 1.5) -> Vec3:
    """Forgive small mistakes: if a hit would land at most assist * max_forgive meters
    outside the opponent's half (or clip the net), re-aim it to the nearest good spot.
    Bigger mistakes stand. assist 0 = pure physics.

    The corrected shot keeps the hit's intent: same side of the table as the
    physical landing point, reached in a time that matches the hit speed.
    """
    if assist <= 0.0:
        return ball.vel
    s = -player_side(hitter)
    land, _, net = first_landing(ball)
    if land is None:
        return ball.vel
    lx, lz = land[0], land[2] * s           # lz > 0 means the opponent's half
    tx = clamp(lx, -HALF_W + 0.12, HALF_W - 0.12)
    tz = clamp(lz, 0.35, HALF_L - 0.12)
    err = math.hypot(lx - tx, lz - tz) + (0.3 if net else 0.0)
    if err < 1e-6 or err > assist * max_forgive:
        return ball.vel
    target = (tx, SURFACE_Y, s * tz)
    dist = math.hypot(target[0] - ball.pos[0], target[2] - ball.pos[2])
    hspeed = max(math.hypot(ball.vel[0], ball.vel[2]), 1.0)
    t = clamp(dist / hspeed * 1.15, 0.35, 1.1)
    return solve_shot(ball.pos, target, t, ball.spin, iterations=6)


def predict_hit_point(ball: Ball, player: int, max_t: float = 1.6) -> Optional[Tuple[float, Vec3]]:
    """When and where `player` should strike: after the ball bounced on their half,
    at the top of the bounce or when it passes behind the end line, whichever comes first."""
    s = player_side(player)
    path, events = simulate(ball, max_t, stop_at=("floor",), max_events=4)
    # first bounce on this player's half (a serve bounces on the server's half before)
    bounce: Optional[Event] = next((e for e in events if e.kind == "table" and e.side == s), None)
    if bounce is None:
        return None
    best = None
    for t, b in path:
        if t <= bounce.t:
            continue
        x, y, z = b.pos
        if y < TABLE_HEIGHT + 0.06 or y > 1.9 or abs(x) > 1.4:
            continue
        behind = z * s >= HALF_L + 0.10
        falling = b.vel[1] < 0.0
        if behind or falling:
            best = (t, b.pos)
            break
    return best


def ball_path(ball: Ball, max_t: float = 1.5) -> List[Vec3]:
    path, _ = simulate(ball, max_t, stop_at=("floor",), max_events=6)
    return [b.pos for _, b in path]
