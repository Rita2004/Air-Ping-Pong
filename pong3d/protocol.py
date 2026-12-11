"""PlayerState: the one message shared by perception (Dev A) and the game (Dev B).

Wire format: one compact UTF-8 JSON object per UDP datagram, and one object per
line in .jsonl recordings. The full spec, with units and frames, is in
docs/PROTOCOL.md. Keep that file and this module in sync.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

PROTOCOL_VERSION = 1
MAX_DATAGRAM = 1400  # bytes, stays under a typical 1500 MTU

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # (w, x, y, z), Hamilton convention

# ITTF table geometry, meters. Player frame origin is on the floor under the
# table center: +x to the player's right, +y up, +z toward the opponent.
TABLE_LENGTH = 2.74
TABLE_WIDTH = 1.525
TABLE_HEIGHT = 0.76
NET_HEIGHT = 0.1525
NET_OVERHANG = 0.1525


class Gesture(str, Enum):
    NONE = "none"
    FOREHAND = "forehand"
    BACKHAND = "backhand"
    SMASH = "smash"


# ---------------------------------------------------------------- vector math

def v_add(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Sequence[float], s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def v_len(a: Sequence[float]) -> float:
    return math.sqrt(v_dot(a, a))


def v_norm(a: Sequence[float]) -> Vec3:
    n = v_len(a)
    if n < 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def v_lerp(a: Sequence[float], b: Sequence[float], s: float) -> Vec3:
    return (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s)


# ------------------------------------------------------------ quaternion math
# Convention: q = (w, x, y, z) rotates paddle-local vectors into the player
# frame: v_frame = q * v_local * conj(q). Paddle-local axes:
#   +y  handle -> blade tip
#   +z  normal of the FOREHAND rubber (red side)
#   +x  = y cross z

QUAT_IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)


def q_mul(a: Sequence[float], b: Sequence[float]) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def q_conj(q: Sequence[float]) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def q_norm(q: Sequence[float]) -> Quat:
    n = math.sqrt(sum(c * c for c in q))
    if n < 1e-12:
        raise ValueError("zero quaternion")
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def q_rotate(q: Sequence[float], v: Sequence[float]) -> Vec3:
    p = q_mul(q_mul(q, (0.0, v[0], v[1], v[2])), q_conj(q))
    return (p[1], p[2], p[3])


def q_from_axis_angle(axis: Sequence[float], angle_rad: float) -> Quat:
    ax = v_norm(axis)
    s = math.sin(angle_rad / 2.0)
    return (math.cos(angle_rad / 2.0), ax[0] * s, ax[1] * s, ax[2] * s)


def q_from_axes(right: Sequence[float], up: Sequence[float], forward: Sequence[float]) -> Quat:
    """Quaternion whose rotation matrix has columns (right, up, forward). Inputs must be orthonormal."""
    m00, m10, m20 = right
    m01, m11, m21 = up
    m02, m12, m22 = forward
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    q = q_norm(q)
    return q if q[0] >= 0.0 else (-q[0], -q[1], -q[2], -q[3])


def q_look(forward: Sequence[float], up: Sequence[float]) -> Quat:
    """Orientation whose local +z points along `forward` and local +y is as close to `up` as possible."""
    f = v_norm(forward)
    r = v_norm(v_cross(up, f))
    u = v_cross(f, r)
    return q_from_axes(r, u, f)


def q_axes(q: Sequence[float]) -> Tuple[Vec3, Vec3, Vec3]:
    """(right, up, forward) of the paddle in the player frame."""
    return q_rotate(q, (1, 0, 0)), q_rotate(q, (0, 1, 0)), q_rotate(q, (0, 0, 1))


def q_slerp(a: Sequence[float], b: Sequence[float], s: float) -> Quat:
    d = sum(x * y for x, y in zip(a, b))
    if d < 0.0:
        b = tuple(-c for c in b)
        d = -d
    if d > 0.9995:
        return q_norm(tuple(x + (y - x) * s for x, y in zip(a, b)))
    th = math.acos(max(-1.0, min(1.0, d)))
    sa = math.sin((1.0 - s) * th) / math.sin(th)
    sb = math.sin(s * th) / math.sin(th)
    return q_norm(tuple(sa * x + sb * y for x, y in zip(a, b)))


# ------------------------------------------------------------------ messages

@dataclass
class ArmPose:
    """Right or left arm joints in the player frame, meters."""
    shoulder: Vec3
    elbow: Vec3
    wrist: Vec3


BODY_JOINTS = ("ls", "rs", "le", "re", "lw", "rw", "li", "ri", "lh", "rh")
# l/r = the person's left/right; s shoulder, e elbow, w wrist, i hand tip (index/pinky middle), h hip


@dataclass
class BodyPose:
    """The real body, for the avatar to copy: joints in meters, player axes, origin between the hips
    (MediaPipe Pose world landmarks), and x = sideways position of the body in front of the camera,
    meters, + = to the player's right. Joints Pose cannot see are left out."""
    x: float
    joints: Dict[str, Vec3]


@dataclass
class PlayerState:
    t: float                                   # sender clock, seconds (monotonic)
    paddle_pos: Vec3                           # blade center, meters, player frame
    paddle_rot: Quat = QUAT_IDENTITY           # (w, x, y, z), paddle-local -> player frame
    gesture: Gesture = Gesture.NONE
    gesture_conf: float = 0.0                  # 0..1
    gesture_id: int = 0                        # +1 on every newly detected swing
    paddle_vel: Optional[Vec3] = None          # m/s, filtered; None = receiver differentiates
    arm: Optional[ArmPose] = None              # None when pose is not tracked
    body: Optional[BodyPose] = None            # real joints for the avatar (mirror mode), or None
    tracking: bool = True                      # False: hand lost, pose is the last good one
    player_id: int = 0                         # 0 (one player per game for now)
    seq: int = 0                               # +1 per message from this sender
    v: int = PROTOCOL_VERSION

    # -- encoding ---------------------------------------------------------
    def to_dict(self) -> dict:
        r4 = lambda xs: [round(float(x), 4) for x in xs]
        d = {
            "v": self.v,
            "pid": self.player_id,
            "seq": self.seq,
            "t": round(float(self.t), 4),
            "paddle_pos": r4(self.paddle_pos),
            "paddle_rot": [round(float(x), 5) for x in self.paddle_rot],
            "gesture": Gesture(self.gesture).value,
            "gesture_conf": round(float(self.gesture_conf), 3),
            "gesture_id": int(self.gesture_id),
            "tracking": bool(self.tracking),
        }
        if self.paddle_vel is not None:
            d["paddle_vel"] = [round(float(x), 3) for x in self.paddle_vel]
        if self.arm is not None:
            d["arm"] = {"shoulder": r4(self.arm.shoulder), "elbow": r4(self.arm.elbow),
                        "wrist": r4(self.arm.wrist)}
        if self.body is not None:
            d["body"] = {"x": round(float(self.body.x), 4),
                         "j": {k: r4(v) for k, v in self.body.joints.items()}}
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    def to_bytes(self) -> bytes:
        return self.to_json().encode("utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "PlayerState":
        """Decode and validate. Unknown keys are ignored (forward compatible)."""
        v = int(d.get("v", PROTOCOL_VERSION))
        if v > PROTOCOL_VERSION:
            raise ValueError(f"message has protocol v{v}, this code speaks v{PROTOCOL_VERSION}")
        arm = d.get("arm")
        vel = d.get("paddle_vel")
        body = d.get("body")
        s = cls(
            t=float(d["t"]),
            paddle_pos=tuple(float(x) for x in d["paddle_pos"]),
            paddle_rot=q_norm(tuple(float(x) for x in d.get("paddle_rot", QUAT_IDENTITY))),
            gesture=Gesture(d.get("gesture", "none")),
            gesture_conf=float(d.get("gesture_conf", 0.0)),
            gesture_id=int(d.get("gesture_id", 0)),
            paddle_vel=tuple(float(x) for x in vel) if vel is not None else None,
            arm=ArmPose(*(tuple(float(x) for x in arm[k]) for k in ("shoulder", "elbow", "wrist")))
            if arm is not None else None,
            body=BodyPose(float(body["x"]), {k: tuple(float(x) for x in v) for k, v in body.get("j", {}).items()
                                             if k in BODY_JOINTS})
            if body is not None else None,
            tracking=bool(d.get("tracking", True)),
            player_id=int(d.get("pid", 0)),
            seq=int(d.get("seq", 0)),
            v=v,
        )
        s.validate()
        return s

    @classmethod
    def from_json(cls, text: str) -> "PlayerState":
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_bytes(cls, data: bytes) -> "PlayerState":
        return cls.from_json(data.decode("utf-8"))

    # -- checks -----------------------------------------------------------
    def validate(self) -> None:
        def finite(name, xs, n):
            if len(xs) != n or not all(math.isfinite(x) for x in xs):
                raise ValueError(f"{name} must be {n} finite numbers, got {xs!r}")
        if not math.isfinite(self.t):
            raise ValueError("t must be finite")
        finite("paddle_pos", self.paddle_pos, 3)
        finite("paddle_rot", self.paddle_rot, 4)
        if abs(math.sqrt(sum(c * c for c in self.paddle_rot)) - 1.0) > 1e-3:
            raise ValueError("paddle_rot must be a unit quaternion")
        if not 0.0 <= self.gesture_conf <= 1.0:
            raise ValueError("gesture_conf must be in [0, 1]")
        if self.paddle_vel is not None:
            finite("paddle_vel", self.paddle_vel, 3)
        if self.arm is not None:
            for k in ("shoulder", "elbow", "wrist"):
                finite(f"arm.{k}", getattr(self.arm, k), 3)
        if self.body is not None:
            if not math.isfinite(self.body.x):
                raise ValueError("body.x must be finite")
            for k, v in self.body.joints.items():
                finite(f"body.{k}", v, 3)
        if self.player_id not in (0, 1):
            raise ValueError("player_id must be 0 or 1")


# ------------------------------------------------------------- frame helpers

def interpolate(a: PlayerState, b: PlayerState, s: float) -> PlayerState:
    """Blend two states, s=0 gives a and s=1 gives b. Discrete fields come from b."""
    s = max(0.0, min(1.0, s))
    if a.arm is not None and b.arm is not None:
        arm = ArmPose(v_lerp(a.arm.shoulder, b.arm.shoulder, s), v_lerp(a.arm.elbow, b.arm.elbow, s),
                      v_lerp(a.arm.wrist, b.arm.wrist, s))
    else:
        arm = b.arm
    vel = v_lerp(a.paddle_vel, b.paddle_vel, s) if a.paddle_vel and b.paddle_vel else b.paddle_vel
    body = b.body
    if a.body is not None and b.body is not None:
        body = BodyPose(a.body.x + (b.body.x - a.body.x) * s,
                        {k: v_lerp(a.body.joints[k], v, s) if k in a.body.joints else v
                         for k, v in b.body.joints.items()})
    return PlayerState(
        t=a.t + (b.t - a.t) * s, paddle_pos=v_lerp(a.paddle_pos, b.paddle_pos, s),
        paddle_rot=q_slerp(a.paddle_rot, b.paddle_rot, s), gesture=b.gesture,
        gesture_conf=b.gesture_conf, gesture_id=b.gesture_id, paddle_vel=vel,
        arm=arm, body=body, tracking=b.tracking, player_id=b.player_id, seq=b.seq, v=b.v,
    )
