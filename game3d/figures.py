"""3D people for the game: you (see-through, from behind) and the opponent.

Built from rounded parts (stretched spheres) whose joints overlap, so limbs read
as one connected body. Each frame the body is posed around the paddle:
  * the hand grips the paddle handle; shoulder, elbow by two-bone IK (pong3d.mock.solve_elbow);
  * the torso turns with the stroke (playing shoulder back on the forehand side,
    forward on the backhand side) and leans forward in a ready stance;
  * knees bend, feet stay planted and take a quick step when the body moves far;
  * everything is smoothed over ~0.1 s, so tracker noise does not make it twitch.

The paddle's orientation comes from game3d.control.natural_paddle_rot().
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

from ursina import Entity, Vec3, color

from pong3d.mock import FOREARM, UPPER_ARM, solve_elbow
from pong3d.protocol import q_axes

from .control import follow_through_offset, natural_paddle_rot  # noqa: F401  (used by game.py)

Vec3T = Tuple[float, float, float]

SKIN = color.rgb(0.87, 0.70, 0.56)
SHORTS = color.rgb(0.12, 0.12, 0.16)
HAIR = color.rgb(0.20, 0.13, 0.08)
HANDLE_FROM_CENTER = 0.125        # paddle handle center below the blade center (game3d.viewer.build_paddle)
GRIP_FROM_CENTER = 0.15           # wrist, as in the tracker (perception.mapping.WRIST_TO_BLADE)
THIGH = SHIN = 0.43


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _smooth(cur, target, dt: float, tau: float):
    k = 1.0 - math.exp(-dt / tau) if dt > 0 else 1.0
    if isinstance(cur, tuple):
        return tuple(c + (t - c) * k for c, t in zip(cur, target))
    return cur + (target - cur) * k


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


# -------------------------------------------------------------- body parts

class Bone(Entity):
    """A rounded segment between two points (a stretched sphere)."""

    def __init__(self, thickness: float, **kw):
        super().__init__(model="sphere", **kw)
        self.thickness = thickness

    def between(self, a, b):
        a, b = Vec3(*a), Vec3(*b)
        self.position = (a + b) / 2
        if (b - a).length() > 1e-5:
            self.look_at(b)
        self.scale = (self.thickness, self.thickness, max((b - a).length() + self.thickness * 0.6, 1e-3))


def grip_points(paddle_pos: Vec3T, paddle_rot) -> Tuple[Vec3T, Vec3T]:
    """(wrist, hand) positions for a hand holding the paddle handle."""
    _, up, _ = q_axes(paddle_rot)
    return _add(paddle_pos, _mul(up, -GRIP_FROM_CENTER)), _add(paddle_pos, _mul(up, -HANDLE_FROM_CENTER))


class Avatar:
    """A whole person holding a paddle.

    facing=+1: you, seen from behind, looking toward +z. facing=-1: the opponent.
    hand=+1 right-handed, -1 left-handed. ghost_alpha < 1: drawn as one uniform see-through
    shape (no darker spots where parts overlap).
    """

    def __init__(self, z: float, facing: int = 1, hand: int = 1, shirt=None, ghost_alpha: float = 1.0):
        self.z0, self.f, self.h = z, facing, hand
        shirt = shirt or color.rgb(0.80, 0.22, 0.22)
        self.root = Entity()
        R = self.root

        def part(model_cls, col, **kw):
            return model_cls(parent=R, color=col, **kw) if model_cls is not Entity else \
                Entity(parent=R, model="sphere", color=col, **kw)
        self.pelvis = part(Entity, SHORTS, scale=(0.33, 0.22, 0.21))
        self.waist = part(Entity, shirt, scale=(0.30, 0.30, 0.19))
        self.torso = part(Entity, shirt, scale=(0.40, 0.36, 0.22))       # chest
        self.neck = part(Bone, SKIN, thickness=0.085)
        self.head = part(Entity, SKIN, scale=(0.20, 0.235, 0.21))
        self.hair = part(Entity, HAIR, scale=(0.21, 0.15, 0.22))
        # arms: [upper, fore, shoulder joint, elbow joint, hand]
        self.arm_p = [part(Bone, shirt, thickness=0.085), part(Bone, SKIN, thickness=0.07),
                      part(Entity, shirt, scale=0.09), part(Entity, SKIN, scale=0.072),
                      part(Entity, SKIN, scale=(0.072, 0.09, 0.065))]
        self.arm_f = [part(Bone, shirt, thickness=0.085), part(Bone, SKIN, thickness=0.07),
                      part(Entity, shirt, scale=0.09), part(Entity, SKIN, scale=0.072),
                      part(Entity, SKIN, scale=0.07)]
        self.thighs = [part(Bone, SHORTS, thickness=0.14) for _ in range(2)]
        self.shins = [part(Bone, SKIN, thickness=0.105) for _ in range(2)]
        self.knees = [part(Entity, SKIN, scale=0.11) for _ in range(2)]
        self.shoes = [part(Entity, color.white, scale=(0.11, 0.075, 0.26)) for _ in range(2)]
        # pose state (smoothed)
        self.bx, self.z, self.yaw = 0.0, z, 0.0
        self.feet = None
        self.step_t = [0.0, 0.0]
        self.ghost = None
        if ghost_alpha < 1.0:
            self._make_ghost(ghost_alpha)

    # -- rendering -------------------------------------------------------------
    def _make_ghost(self, alpha: float) -> None:
        """Uniform see-through: draw the body's depth first, then its color only where it is nearest,
        so overlapping parts do not add up into darker blobs."""
        from panda3d.core import ColorWriteAttrib, DepthTestAttrib, TransparencyAttrib
        for e in self.root.children:          # each part keeps its own color, made see-through
            e.color = color.rgba(e.color.r, e.color.g, e.color.b, alpha)
        depth = Entity()
        colour = Entity()
        self.root.parent = colour
        self.root.instance_to(depth)
        depth.setAttrib(ColorWriteAttrib.make(ColorWriteAttrib.COff), 100)
        depth.setDepthWrite(True, 100)
        depth.setBin("fixed", 10, 100)
        colour.setTransparency(TransparencyAttrib.MAlpha, 100)
        colour.setDepthWrite(False, 100)
        colour.setAttrib(DepthTestAttrib.make(DepthTestAttrib.MLessEqual), 100)
        colour.setBin("fixed", 11, 100)
        self.ghost = (depth, colour)

    def show(self, on: bool) -> None:
        if self.ghost:
            for g in self.ghost:
                g.enabled = on
        self.root.enabled = on

    # -- posing ----------------------------------------------------------------
    def _w(self, lx: float, ly: float, lz: float, yaw: float = 0.0) -> Vec3T:
        """Body-local point (x = the person's right, z = forward), turned by yaw, to world."""
        c, s = math.cos(yaw), math.sin(yaw)
        x, z = lx * c + lz * s, -lx * s + lz * c
        return (self.bx + self.f * x, ly, self.z + self.f * z)

    @property
    def body_x(self) -> float:
        return self.bx

    def update(self, dt: float, paddle_pos: Vec3T, paddle_rot, shoulder: Optional[Vec3T] = None,
               pole: Optional[Sequence[float]] = None) -> None:
        f, h = self.f, self.h
        # where the body goes: follow the paddle sideways (or the real shoulder in full control)
        if shoulder is not None:
            tx, tz = shoulder[0] - f * h * 0.2, shoulder[2]
        else:
            tx, tz = 0.6 * paddle_pos[0] - f * h * 0.18, self.z0
        tx = max(-1.0, min(1.0, tx))
        self.bx = _smooth(self.bx, tx, dt, 0.12)
        self.z = _smooth(self.z, tz, dt, 0.15)
        # torso turn: playing shoulder back on the forehand side, forward on the backhand side
        d = h * f * (paddle_pos[0] - self.bx)
        self.yaw = _smooth(self.yaw, h * max(-0.55, min(0.6, 1.3 * (d - 0.15))), dt, 0.10)
        yaw, lean = self.yaw, 0.07

        pelvis = self._w(0.0, 0.90, 0.0)
        chest = self._w(0.0, 1.25, lean * 0.8, yaw)
        sh_c = self._w(0.0, 1.38, lean, yaw)
        self.pelvis.position = pelvis
        self.waist.position = self._w(0.0, 1.06, lean * 0.4, yaw * 0.5)
        self.torso.position = chest
        self.torso.look_at(Vec3(*_add(chest, _sub(self._w(0, 1.17, 1.0, yaw), self._w(0, 1.17, 0, yaw))))
                           + Vec3(0, -0.15, 0))
        head = _add(sh_c, (0.0, 0.21, 0.0))
        head = _add(head, _sub(self._w(0, 0, 0.03, yaw), self._w(0, 0, 0, yaw)))
        self.neck.between(_add(sh_c, (0, 0.02, 0)), head)
        self.head.position = head
        self.hair.position = _add(head, _add((0, 0.05, 0), _sub(self._w(0, 0, -0.015, yaw), self._w(0, 0, 0, yaw))))

        # playing arm: the hand grips the paddle
        sh_p = self._w(h * 0.19, 1.36, lean, yaw) if shoulder is None else shoulder
        wrist, hand = grip_points(paddle_pos, paddle_rot)
        pole = pole or _sub(self._w(h * 0.7, 0.4, -0.3, yaw), self._w(0, 1.0, 0, yaw))
        sh_p, elbow = solve_elbow(sh_p, wrist, pole, UPPER_ARM, FOREARM)
        up, fo, js, je, hd = self.arm_p
        up.between(sh_p, elbow)
        fo.between(elbow, wrist)
        js.position, je.position, hd.position = sh_p, elbow, hand
        # free arm: bent in front of the body, for balance
        sh_f = self._w(-h * 0.19, 1.36, lean, yaw)
        el_f = self._w(-h * 0.26, 1.10, lean - 0.02, yaw)
        wr_f = self._w(-h * 0.16, 1.00, lean + 0.24, yaw)
        up, fo, js, je, hd = self.arm_f
        up.between(sh_f, el_f)
        fo.between(el_f, wr_f)
        js.position, je.position, hd.position = sh_f, el_f, wr_f

        self._legs(dt)

    def _legs(self, dt: float, hip_yaw: float = 0.0) -> None:
        # legs: athletic stance, feet planted, a quick step when the body moved too far.
        # hip_yaw turns the hips (mirror mode: the real hip line); the feet stay planted.
        targets = [self._w(sx * 0.24, 0.08, 0.02) for sx in (-1, 1)]
        if self.feet is None:
            self.feet = list(targets)
        for i in range(2):
            gap = math.hypot(targets[i][0] - self.feet[i][0], targets[i][2] - self.feet[i][2])
            if gap > 0.20 or self.step_t[i] > 0:
                self.step_t[i] = 0.0 if gap < 0.01 else self.step_t[i] + dt
                self.feet[i] = _smooth(self.feet[i], targets[i], dt, 0.06)
            lift = 0.05 if 0 < self.step_t[i] < 0.15 else 0.0
            foot = (self.feet[i][0], 0.08 + lift, self.feet[i][2])
            hip = self._w((-1, 1)[i] * 0.10, 0.88, 0.0, hip_yaw)
            hip, knee = solve_elbow(hip, foot, _sub(self._w(0, 0, 1.0), self._w(0, 0, 0)), THIGH, SHIN)
            self.thighs[i].between(hip, knee)
            self.shins[i].between(knee, foot)
            self.knees[i].position = knee
            self.shoes[i].position = (foot[0], 0.04 + lift, foot[2] + self.f * 0.05)

    # -- mirror mode: copy the real body ------------------------------------------
    def update_mirror(self, dt: float, J: dict, paddle_rot) -> None:
        """Pose from game3d.control.mirror_joints() (world joint positions copied from the real body).

        The pelvis turns with the real hips and the chest with the shoulders; the waist twists
        between them (game3d.control.torso_rotations).
        No smoothing here: the joints are already drawn between camera frames (game3d.motion);
        smoothing them again would only add lag."""
        from ursina import Quat
        sm = {k: v for k, v in J.items() if isinstance(v, tuple) and len(v) == 3}
        up = _norm(sm["up"])
        fwd = _norm(_cross(sm["right"], up))
        pelvis = sm["pelvis"]
        self.bx, self.z = pelvis[0], pelvis[2]
        waist_up = q_axes(J["q_waist"])[1]
        self.pelvis.position, self.pelvis.quaternion = pelvis, Quat(*J["q_pelvis"])
        self.waist.position, self.waist.quaternion = _add(pelvis, _mul(waist_up, 0.15)), Quat(*J["q_waist"])
        self.torso.position = _add(_add(pelvis, _mul(up, 0.33)), _mul(fwd, 0.02))
        self.torso.quaternion = Quat(*J["q_chest"])
        sh_c = sm["sh_c"]
        head = _add(_add(sh_c, _mul(up, 0.21)), _mul(fwd, 0.03))
        self.neck.between(_add(sh_c, _mul(up, 0.02)), head)
        self.head.position = head
        self.hair.position = _add(_add(head, _mul(up, 0.05)), _mul(fwd, -0.015))
        play = "r" if self.h > 0 else "l"
        for side in ("l", "r"):
            parts = self.arm_p if side == play else self.arm_f
            up_b, fo, js, je, hd = parts
            s_ = sm[side + "s"]
            if side + "e" in sm and side + "w" in sm:
                e, w = sm[side + "e"], sm[side + "w"]
                tip = sm.get(side + "tip", w)
            else:                                    # Pose does not see this arm: let it hang
                e = _add(_add(s_, _mul(up, -0.28)), _mul(fwd, 0.05))
                w = _add(e, _mul(fwd, 0.22))
                tip = w
            up_b.between(s_, e)
            fo.between(e, w)
            js.position, je.position, hd.position = s_, e, tip
        self._legs(dt, J["pelvis_yaw"])


def _norm(a):
    n = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2) or 1.0
    return (a[0] / n, a[1] / n, a[2] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
