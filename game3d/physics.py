"""Ball physics for table tennis, in the player frame (meters, seconds). No graphics.

Kept simple on purpose (a CV project, not a physics one) but physically sane:
  * flight: gravity + quadratic air drag (a ping-pong ball slows down a lot);
  * table: bounce with restitution and some loss of horizontal speed;
  * net: a thin wall at z = 0 that stops the ball (it drops on its side);
  * floor: the ball is dead;
  * paddle: a disk (blade) that can move. Swept test against the blade plane, so
    a fast paddle cannot tunnel through the ball between two frames. The
    response uses the paddle velocity: the ball bounces off the blade in the
    paddle's moving frame (restitution on the normal part, grip on the rest).

Aim assist (0 = pure physics, 1 = always lands): with a webcam, latency and
depth noise make a pure-physics return hard for beginners. The assist widens
the hit zone and blends the outgoing velocity toward one that lands on the
opponent's half, keeping the side and the speed the player gave. Report the
setting you play with.

World.step() is deterministic and does not need Ursina, so it is unit-tested.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from pong3d.protocol import NET_HEIGHT, NET_OVERHANG, TABLE_HEIGHT, TABLE_LENGTH, TABLE_WIDTH

Vec3 = Tuple[float, float, float]

G = 9.81
BALL_R = 0.02
DRAG = 0.12            # 1/m: a = -DRAG * |v| * v  (0.5 * rho * Cd * area / mass for a 2.7 g, 40 mm ball)
E_TABLE = 0.88         # vertical restitution on the table
TABLE_KEEP = 0.92      # horizontal speed kept on a table bounce
E_PADDLE = 0.80        # normal restitution of the rubber
PADDLE_GRIP = 0.55     # tangential speed kept on the paddle (rubber grips the ball)
BLADE_R = 0.085        # blade as a disk, meters
NET_TOP = TABLE_HEIGHT + NET_HEIGHT
NET_HALF_WIDTH = TABLE_WIDTH / 2 + NET_OVERHANG
HALF_L, HALF_W = TABLE_LENGTH / 2, TABLE_WIDTH / 2
SUBSTEP = 1.0 / 240.0
HIT_COOLDOWN = 0.15    # s, no second contact right after a hit


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def length(a):
    return math.sqrt(dot(a, a))


def lerp(a, b, s):
    return (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s)


def on_table(x: float, z: float) -> bool:
    return abs(x) <= HALF_W + BALL_R and abs(z) <= HALF_L + BALL_R


@dataclass
class Paddle:
    pos: Vec3
    normal: Vec3                    # unit normal of the forehand face
    vel: Vec3 = (0.0, 0.0, 0.0)     # m/s


@dataclass
class Event:
    kind: str                       # "table", "net", "floor", "hit"
    t: float
    pos: Vec3
    speed: float = 0.0              # ball speed right after the event
    who: str = ""                   # for "hit": "player" or "opponent"

    @property
    def side(self) -> int:
        """-1 on the player's half (z < 0), +1 on the opponent's half."""
        return -1 if self.pos[2] < 0 else 1


@dataclass
class Ball:
    pos: Vec3
    vel: Vec3
    alive: bool = True


def _integrate(pos: Vec3, vel: Vec3, dt: float) -> Tuple[Vec3, Vec3]:
    """Semi-implicit Euler with drag. Small dt (1/240 s) keeps it accurate enough."""
    sp = length(vel)
    acc = (-DRAG * sp * vel[0], -G - DRAG * sp * vel[1], -DRAG * sp * vel[2])
    vel = add(vel, mul(acc, dt))
    return add(pos, mul(vel, dt)), vel


def _contacts(p0: Vec3, p1: Vec3, v: Vec3) -> Tuple[Vec3, Vec3, Optional[str]]:
    """Table, net and floor contacts on one substep. Returns (pos, vel, event kind or None)."""
    # net: crossing z = 0 below the net top, within its width
    if (p0[2] < 0) != (p1[2] < 0) and abs(p1[0]) <= NET_HALF_WIDTH:
        s = p0[2] / (p0[2] - p1[2])
        y = p0[1] + (p1[1] - p0[1]) * s
        if TABLE_HEIGHT - BALL_R < y < NET_TOP + BALL_R:
            back = -1.0 if p0[2] < 0 else 1.0
            pos = (p1[0], p1[1], back * (BALL_R + 1e-3))
            return pos, (v[0] * 0.3, v[1] * 0.3, -v[2] * 0.15), "net"
    # table top
    top = TABLE_HEIGHT + BALL_R
    if p1[1] < top <= p0[1] + 1e-9 and v[1] < 0 and on_table(p1[0], p1[2]):
        pos = (p1[0], top + (top - p1[1]), p1[2])
        return pos, (v[0] * TABLE_KEEP, -v[1] * E_TABLE, v[2] * TABLE_KEEP), "table"
    # floor
    if p1[1] <= BALL_R:
        return (p1[0], BALL_R, p1[2]), (0.0, 0.0, 0.0), "floor"
    return p1, v, None


def predict(pos: Vec3, vel: Vec3, t_max: float = 3.0, dt: float = 1 / 120,
            stop_at_table: bool = True) -> List[Tuple[float, Vec3, Vec3, Optional[str]]]:
    """Trajectory without paddle: [(t, pos, vel, event)], until the first table/floor contact
    (or until the floor if stop_at_table is False, bouncing on the table)."""
    out, t = [], 0.0
    while t < t_max:
        p1, v1 = _integrate(pos, vel, dt)
        p1, v1, ev = _contacts(pos, p1, v1)
        t += dt
        out.append((t, p1, v1, ev))
        pos, vel = p1, v1
        if ev == "floor" or (ev == "table" and stop_at_table):
            break
    return out


def solve_shot(start: Vec3, target: Vec3, flight_time: float, iters: int = 8) -> Vec3:
    """Velocity that makes the ball land (first table contact) near `target` (x, z used), with drag.

    Shooting method: start from the drag-free solution for `flight_time`, then
    correct the aim point by the miss distance a few times.
    """
    aim = (target[0], TABLE_HEIGHT + BALL_R, target[2])
    best, best_err = None, float("inf")
    T = flight_time
    for _ in range(iters):
        v = ((aim[0] - start[0]) / T, (aim[1] - start[1] + 0.5 * G * T * T) / T, (aim[2] - start[2]) / T)
        traj = predict(start, v, t_max=3 * T + 1)
        land = next((p for _, p, _, ev in traj if ev in ("table", "floor")), traj[-1][1])
        net_hit = any(ev == "net" for *_, ev in traj)
        err = math.hypot(land[0] - target[0], land[2] - target[2]) + (1.0 if net_hit else 0.0)
        if err < best_err:
            best, best_err = v, err
        if err < 0.01:
            break
        if net_hit:
            T *= 1.15                       # higher, slower arc clears the net
        else:
            aim = (aim[0] + (target[0] - land[0]), aim[1], aim[2] + (target[2] - land[2]))
    return best  # type: ignore[return-value]


@dataclass
class World:
    """One ball, one paddle. Call step() every frame with the paddle pose of this frame."""
    assist: float = 0.0
    t: float = 0.0
    ball: Optional[Ball] = None
    last_hit_t: float = -1.0
    events: List[Event] = field(default_factory=list)
    opponent_reach: float = 0.14          # the computer opponent's hit zone radius, meters
    # called when the opponent hits: (contact position, physical velocity) -> outgoing velocity
    opponent_shot: Optional[Callable[[Vec3, Vec3], Vec3]] = None
    last_opp_hit_t: float = -1.0
    _paddle_prev: Optional[Paddle] = None
    _opp_prev: Optional[Paddle] = None

    def launch(self, pos: Vec3, vel: Vec3) -> None:
        self.ball = Ball(pos, vel)
        self.last_hit_t = self.last_opp_hit_t = -1.0

    @property
    def hit_radius(self) -> float:
        return BLADE_R + BALL_R + 0.17 * max(0.0, min(1.0, self.assist))

    def step(self, dt: float, paddle: Optional[Paddle], power: float = 1.0,
             opponent: Optional[Paddle] = None) -> List[Event]:
        """Advance dt seconds. Each paddle moves linearly from its previous pose to the given one.
        `power` scales the outgoing speed of the player's hit (e.g. 1.15 for a recognized smash).
        `opponent` is the computer player's paddle at the far end (None: nobody there)."""
        events: List[Event] = []
        prev = self._paddle_prev or paddle
        self._paddle_prev = paddle
        oprev = self._opp_prev or opponent
        self._opp_prev = opponent
        n = max(1, int(math.ceil(dt / SUBSTEP)))
        h = dt / n
        for k in range(n):
            self.t += h
            b = self.ball
            if b is None or not b.alive:
                continue
            p0 = b.pos
            p1, v1 = _integrate(b.pos, b.vel, h)
            hit, who = None, ""
            if paddle is not None and prev is not None and self.t - self.last_hit_t > HIT_COOLDOWN:
                c0 = lerp(prev.pos, paddle.pos, k / n)
                c1 = lerp(prev.pos, paddle.pos, (k + 1) / n)
                hit = self._paddle_contact(p0, p1, v1, c0, c1, paddle, self.assist, self.hit_radius)
                if hit is not None:
                    pos, v = hit
                    v = mul(v, power)
                    if self.assist > 0:
                        v = self._assisted(pos, v, paddle.vel)
                    hit, who = (pos, v), "player"
                    self.last_hit_t = self.t
            if hit is None and opponent is not None and oprev is not None \
                    and self.t - self.last_opp_hit_t > HIT_COOLDOWN:
                c0 = lerp(oprev.pos, opponent.pos, k / n)
                c1 = lerp(oprev.pos, opponent.pos, (k + 1) / n)
                hit = self._paddle_contact(p0, p1, v1, c0, c1, opponent, 1.0, self.opponent_reach)
                if hit is not None:
                    pos, v = hit
                    if self.opponent_shot is not None:
                        v = self.opponent_shot(pos, v)
                    hit, who = (pos, v), "opponent"
                    self.last_opp_hit_t = self.t
            if hit is not None:
                b.pos, b.vel = hit
                events.append(Event("hit", self.t, b.pos, length(b.vel), who))
                continue
            p1, v1, ev = _contacts(p0, p1, v1)
            b.pos, b.vel = p1, v1
            if ev:
                events.append(Event(ev, self.t, p1, length(v1)))
                if ev == "floor":
                    b.alive = False
        self.events += events
        return events

    # -- paddle ----------------------------------------------------------------
    def _paddle_contact(self, p0, p1, v_ball, c0, c1, paddle: Paddle, assist: float, radius: float):
        """(position, physical outgoing velocity) if the ball touches this paddle in this substep."""
        n = paddle.normal
        r0, r1 = sub(p0, c0), sub(p1, c1)
        d0, d1 = dot(r0, n), dot(r1, n)
        touched = False
        # 1) blade disk: the ball crosses (or touches) the blade plane inside the disk
        if d0 * d1 <= 0 or min(abs(d0), abs(d1)) <= BALL_R:
            s = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.0
            s = min(1.0, max(0.0, s))
            r = lerp(r0, r1, s)
            lateral = length(sub(r, mul(n, dot(r, n))))
            touched = lateral <= BLADE_R + BALL_R
        # 2) assist: anywhere in a sphere around the blade center
        if not touched and assist > 0:
            seg = sub(r1, r0)
            ll = dot(seg, seg)
            s = 0.0 if ll < 1e-12 else min(1.0, max(0.0, -dot(r0, seg) / ll))
            touched = length(add(r0, mul(seg, s))) <= radius
        if not touched:
            return None
        face = n if d0 >= 0 else mul(n, -1.0)          # the face on the ball's side
        v_rel = sub(v_ball, paddle.vel)
        vn = dot(v_rel, face)
        v_t = sub(v_rel, mul(face, vn))
        vn_out = -E_PADDLE * vn if vn < 0 else vn
        v_out = add(paddle.vel, add(mul(v_t, PADDLE_GRIP), mul(face, vn_out)))
        pos = add(c1, add(sub(r1, mul(face, dot(r1, face))), mul(face, BALL_R + 1e-3)))
        return pos, v_out

    def _assisted(self, pos: Vec3, v_phys: Vec3, paddle_vel: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
        """Aim help: the return lands on the opponent's half, placed by the player's swing.

        Direction: swing toward the left or right and the ball goes there.
        Depth and pace: a soft touch drops it short and slow, a hard swing sends it deep and fast.
        assist >= 0.5: the shot always lands (webcam noise cannot send it out); below that the
        physical result is only partly corrected (0 = pure physics).
        """
        a = max(0.0, min(1.0, self.assist))
        swing = length(paddle_vel)
        power = max(0.0, min(1.0, (swing - 1.0) / 4.0))           # 0 soft ... 1 hard
        side = max(-1.0, min(1.0, paddle_vel[0] / 2.5))            # -1 left ... +1 right
        tx = side * (HALF_W - 0.15) + 0.25 * pos[0]
        tx = max(-HALF_W + 0.15, min(HALF_W - 0.15, tx))
        target = (tx, TABLE_HEIGHT, 0.45 + 0.65 * power)
        speed = 4.0 + 4.0 * power
        dist = math.hypot(target[0] - pos[0], target[2] - pos[2])
        v_aim = solve_shot(pos, target, flight_time=max(0.35, dist / (0.85 * speed)))
        return v_aim if a >= 0.5 else lerp(v_phys, v_aim, 2 * a)
