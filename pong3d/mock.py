"""Synthetic PlayerState streams so the game side never waits on the tracker.

The generator mimics what Dev A's pipeline will output: a paddle idling near a
ready position, then forehand / backhand / smash swings with realistic speeds
(about 4 m/s at contact), tracking jitter, short tracking dropouts, a
two-bone arm, blinking and smiling face blendshapes, and gesture labels that
arrive a little after the swing starts (a classifier needs a window of frames).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .protocol import (FACE_INDEX, N_FACE, ArmPose, Gesture, PlayerState, q_from_axis_angle,
                       q_look, q_mul, q_slerp, v_add, v_cross, v_dot, v_len, v_norm,
                       v_scale, v_sub, q_rotate)

Vec3 = Tuple[float, float, float]

UPPER_ARM = 0.30
FOREARM = 0.27
WRIST_TO_BLADE = 0.15  # wrist to blade center, along the handle axis


@dataclass
class Key:
    pos: Vec3
    forward: Vec3  # forehand-rubber normal
    up: Vec3       # handle -> tip


# Keyframes for a right-handed player standing at the -z end (player frame).
READY = Key((0.20, 1.00, -1.55), (-0.1, 0.15, 1.0), (0.35, 0.90, 0.05))

SWINGS = {
    Gesture.FOREHAND: [
        Key((0.60, 0.90, -1.80), (-0.30, 0.10, 1.0), (0.60, 0.80, 0.0)),     # backswing
        Key((0.25, 1.05, -1.45), (-0.20, -0.20, 1.0), (0.70, 0.70, 0.0)),    # contact
        Key((-0.10, 1.35, -1.30), (-0.60, -0.30, 0.70), (0.30, 0.90, 0.20)),  # follow-through
    ],
    Gesture.BACKHAND: [
        Key((-0.05, 0.92, -1.70), (0.20, 0.10, -1.0), (-0.80, 0.50, 0.0)),
        Key((0.15, 1.02, -1.42), (0.10, 0.25, -1.0), (-0.60, 0.80, 0.0)),
        Key((0.45, 1.20, -1.30), (0.50, 0.30, -0.80), (-0.20, 0.95, 0.10)),
    ],
    Gesture.SMASH: [
        Key((0.45, 1.75, -1.85), (-0.10, 0.50, 1.0), (0.30, 0.90, -0.30)),
        Key((0.25, 1.40, -1.40), (-0.10, -0.40, 1.0), (0.20, 0.90, 0.40)),
        Key((-0.05, 0.90, -1.25), (-0.30, -0.80, 0.50), (0.00, 0.50, 0.90)),
    ],
}
# seconds: ready->backswing, backswing->contact, contact->follow, hold, follow->ready
TIMING = {
    Gesture.FOREHAND: (0.35, 0.12, 0.12, 0.05, 0.45),
    Gesture.BACKHAND: (0.30, 0.11, 0.11, 0.05, 0.40),
    Gesture.SMASH: (0.45, 0.10, 0.10, 0.08, 0.55),
}
WEIGHTS = {Gesture.FOREHAND: 0.45, Gesture.BACKHAND: 0.35, Gesture.SMASH: 0.20}


def _hermite(p0, p1, m0, m1, dt, u):
    u2, u3 = u * u, u * u * u
    h00, h10, h01, h11 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2
    return tuple(h00 * a + h10 * dt * c + h01 * b + h11 * dt * d for a, b, c, d in zip(p0, p1, m0, m1))


def _key_quat(k: Key):
    return q_look(k.forward, k.up)


class _Swing:
    """One swing as a timed spline through ready -> backswing -> contact -> follow -> hold -> ready."""

    def __init__(self, kind: Gesture, t_start: float, offset: Vec3, mirror: bool, idle):
        self.kind = kind
        self.counted = False
        keys = SWINGS[kind] + [SWINGS[kind][-1]]
        if mirror:
            keys = [Key((-k.pos[0], k.pos[1], k.pos[2]), (-k.forward[0], k.forward[1], k.forward[2]),
                        (-k.up[0], k.up[1], k.up[2])) for k in keys]
        d = TIMING[kind]
        self.times = [t_start]
        for x in d:
            self.times.append(self.times[-1] + x)
        # start and end on the idle trajectory so there is no jump in or out of a swing
        p0, q0 = idle(self.times[0])
        p5, q5 = idle(self.times[-1])
        self.pos = [p0] + [v_add(k.pos, offset) for k in keys] + [p5]
        self.rot = [q0] + [_key_quat(k) for k in keys] + [q5]
        zero = (0.0, 0.0, 0.0)
        # velocity is zero at turnarounds and peaks through contact
        m_contact = v_scale(v_sub(self.pos[3], self.pos[1]), 1.0 / (self.times[3] - self.times[1]))
        self.tangents = [zero, zero, m_contact, zero, zero, zero]
        self.t_stroke = self.times[1]   # forward swing starts
        self.t_end = self.times[-1]

    def at(self, t: float):
        i = max(0, min(len(self.times) - 2, next((j for j in range(len(self.times) - 1)
                                                   if t < self.times[j + 1]), len(self.times) - 2)))
        dt = self.times[i + 1] - self.times[i]
        u = max(0.0, min(1.0, (t - self.times[i]) / dt))
        p = _hermite(self.pos[i], self.pos[i + 1], self.tangents[i], self.tangents[i + 1], dt, u)
        s = u * u * (3 - 2 * u)
        q = q_slerp(self.rot[i], self.rot[i + 1], s)
        return p, q


def solve_elbow(shoulder: Vec3, wrist: Vec3, pole: Vec3, l1: float = UPPER_ARM,
                l2: float = FOREARM) -> Tuple[Vec3, Vec3]:
    """Two-bone IK. Returns (shoulder, elbow); the shoulder leans toward the wrist if out of reach."""
    d_vec = v_sub(wrist, shoulder)
    d = v_len(d_vec)
    reach = l1 + l2 - 1e-3
    direction = v_norm(d_vec)
    if d > reach:
        shoulder = v_sub(wrist, v_scale(direction, reach))
        d = reach
    d = max(d, abs(l1 - l2) + 1e-3)
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))
    perp = v_sub(pole, v_scale(direction, v_dot(pole, direction)))
    perp = v_norm(perp) if v_len(perp) > 1e-6 else v_norm(v_cross(direction, (0, 0, 1)))
    elbow = v_add(v_add(shoulder, v_scale(direction, a)), v_scale(perp, h))
    return shoulder, elbow


def generate_session(duration: float = 60.0, fps: float = 30.0, seed: int = 0,
                     left_handed: bool = False, noise: float = 0.003, dropout_rate: float = 0.01,
                     gesture_delay: float = 0.066, player_id: int = 0,
                     with_face: bool = True) -> List[PlayerState]:
    rng = random.Random(seed)
    side = -1.0 if left_handed else 1.0
    n = int(duration * fps)
    states: List[PlayerState] = []

    def idle(t: float):
        k = READY
        sway = (side * 0.12 * math.sin(0.37 * t) + 0.01 * math.sin(2.1 * t),
                0.012 * math.sin(3.1 * t), 0.01 * math.sin(1.7 * t))
        pos = v_add((side * k.pos[0], k.pos[1], k.pos[2]), sway)
        rot = q_look((side * k.forward[0], k.forward[1], k.forward[2]), (side * k.up[0], k.up[1], k.up[2]))
        return pos, rot

    swings: List[_Swing] = []
    t = rng.uniform(0.8, 1.5)
    kinds, weights = list(WEIGHTS), list(WEIGHTS.values())
    while t < duration - 2.0:
        offset = (side * 0.12 * math.sin(0.37 * t) + rng.uniform(-0.04, 0.04), 0.0, rng.uniform(-0.04, 0.04))
        sw = _Swing(rng.choices(kinds, weights)[0], t, offset, left_handed, idle)
        swings.append(sw)
        t = sw.t_end + rng.uniform(0.6, 1.8)

    next_blink = rng.uniform(1.0, 3.0)
    smile_until = -1.0
    next_smile = rng.uniform(4.0, 9.0)
    drop_left = 0
    last_good: Optional[PlayerState] = None
    prev_clean: Optional[Vec3] = None
    gesture_id = 0
    swing_i = 0

    for f in range(n):
        t = f / fps
        while swing_i < len(swings) and t > swings[swing_i].t_end:
            swing_i += 1
        active = swings[swing_i] if swing_i < len(swings) and t >= swings[swing_i].times[0] else None

        pos, rot = active.at(t) if active else idle(t)

        vel = v_scale(v_sub(pos, prev_clean), fps) if prev_clean is not None else (0.0, 0.0, 0.0)
        prev_clean = pos

        # gesture label: on from (stroke start + classifier delay) for ~0.25 s
        gesture, conf = Gesture.NONE, 0.0
        if active and active.t_stroke + gesture_delay <= t <= active.t_stroke + gesture_delay + 0.25:
            if not active.counted:
                gesture_id += 1
                active.counted = True
            gesture = active.kind
            ramp = (t - active.t_stroke - gesture_delay) / 0.1
            conf = min(0.97, 0.6 + 0.37 * min(1.0, ramp)) + rng.uniform(-0.02, 0.0)

        # tracking noise and dropouts
        tracking = True
        if drop_left == 0 and rng.random() < dropout_rate:
            drop_left = rng.randint(3, 8)
        if drop_left > 0 and last_good is not None:
            drop_left -= 1
            tracking = False
            npos, nrot, arm = last_good.paddle_pos, last_good.paddle_rot, last_good.arm
        else:
            drop_left = max(0, drop_left - 1)
            npos = tuple(c + rng.gauss(0.0, noise) for c in pos)
            jitter = q_from_axis_angle((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1) + 1e-9),
                                       math.radians(rng.gauss(0.0, 1.0)))
            nrot = q_mul(jitter, rot)
            up = q_rotate(rot, (0.0, 1.0, 0.0))
            wrist = v_sub(pos, v_scale(up, WRIST_TO_BLADE))
            shoulder0 = (side * 0.20 + 0.12 * (pos[0] - side * READY.pos[0]), 1.36, -1.78)
            shoulder, elbow = solve_elbow(shoulder0, wrist, pole=(side * 0.6, -0.8, -0.2))
            arm = ArmPose(shoulder, elbow, wrist)

        face = None
        if with_face:
            face = [0.0] * N_FACE
            if t >= next_blink:
                ph = (t - next_blink) / 0.15
                b = 1.0 - abs(2 * ph - 1.0) if ph <= 1.0 else 0.0
                face[FACE_INDEX["eyeBlinkLeft"]] = face[FACE_INDEX["eyeBlinkRight"]] = max(0.0, b)
                if ph > 1.0:
                    next_blink = t + rng.uniform(2.0, 5.0)
            if t >= next_smile:
                smile_until = t + rng.uniform(0.8, 1.6)
                next_smile = t + rng.uniform(6.0, 12.0)
            if t < smile_until:
                face[FACE_INDEX["mouthSmileLeft"]] = face[FACE_INDEX["mouthSmileRight"]] = 0.7
            if active and active.kind == Gesture.SMASH and active.t_stroke <= t <= active.t_end:
                face[FACE_INDEX["jawOpen"]] = 0.35
                face[FACE_INDEX["browDownLeft"]] = face[FACE_INDEX["browDownRight"]] = 0.5
            face[FACE_INDEX["browInnerUp"]] = max(0.0, 0.1 + rng.gauss(0, 0.02))

        s = PlayerState(t=t, paddle_pos=npos, paddle_rot=nrot, gesture=gesture,
                        gesture_conf=max(0.0, min(1.0, conf)), gesture_id=gesture_id,
                        face_params=face, paddle_vel=vel, arm=arm, tracking=tracking,
                        player_id=player_id, seq=f)
        if tracking:
            last_good = s
        states.append(s)
    return states


def swing_schedule(states: Sequence[PlayerState]) -> List[Tuple[float, str]]:
    """(time, gesture) of every gesture event in a stream, i.e. where gesture_id increases."""
    out, last = [], None
    for s in states:
        if last is not None and s.gesture_id > last:
            out.append((round(s.t, 3), s.gesture.value))
        last = s.gesture_id
    return out
