"""How the tracked hand drives the paddle: "easy" (default) or "full" control.

easy  The paddle moves only left/right and up/down, in the plane where the ball
      arrives (z = HIT_PLANE_Z). Depth from a webcam is the noisiest and least
      intuitive axis, so the game handles it: the racket face is held open and
      pushed forward like a proper stroke, so the ball goes back when you are in
      the right place. A faster hand gives a harder hit. You only aim.
full  The paddle copies the tracked 3D position and orientation (needs the
      calibration and real technique: open the face, swing through the ball).

`sensitivity` scales your hand's movement around the ready position (keys [ and ]).
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

from pong3d.protocol import q_axes, q_from_axes, q_from_axis_angle, q_look, q_mul, q_norm, q_slerp

from .rally import BOT_NORMAL

Vec3 = Tuple[float, float, float]

HIT_PLANE_Z = -1.6            # where the machine's balls cross at chest height (see tests)
READY_XY = (0.20, 1.00)       # the calibration's ready position (perception.mapping.GAME_READY)
SENSITIVITY_RANGE = (0.5, 2.5)


def easy_position(pos: Vec3, sensitivity: float = 1.0, left_handed: bool = False) -> Vec3:
    """Tracked paddle position -> position in the hitting plane."""
    rx = -READY_XY[0] if left_handed else READY_XY[0]
    x = rx + (pos[0] - rx) * sensitivity
    y = READY_XY[1] + (pos[1] - READY_XY[1]) * sensitivity
    return (max(-1.3, min(1.3, x)), max(0.78, min(2.0, y)), HIT_PLANE_Z)


def easy_forward_speed(hand_speed: float) -> float:
    """Forward speed of the racket in easy mode, m/s: a stroke even when the hand barely moves,
    a little harder when it moves fast (2 m/s is the speed that returns a ball, see tests)."""
    return min(4.0, 2.0 + 0.3 * max(0.0, hand_speed))


EASY_NORMAL = BOT_NORMAL       # face opened ~17 degrees upward


def clamp_sensitivity(s: float) -> float:
    return max(SENSITIVITY_RANGE[0], min(SENSITIVITY_RANGE[1], round(s, 2)))


def speed(v) -> float:
    return math.sqrt(sum(c * c for c in v)) if v else 0.0


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------ paddle angle

def natural_paddle_rot(pos: Vec3, body_x: float, vel: Sequence[float], hand: int = 1, facing: int = 1,
                       swing: float = 0.0):
    """Orientation (w, x, y, z) of a paddle held at `pos` by a player whose body is at `body_x`.

    hand +1 right-handed / -1 left-handed; facing +1 looks toward +z (you), -1 toward -z (opponent);
    swing 0..1 = phase of a follow-through after a hit (0 = none).
    """
    f, h = facing, hand
    d = h * f * (pos[0] - body_x)                   # > 0: on the playing-hand side (forehand)
    s = _smoothstep((0.05 - d) / 0.25)              # 0 forehand ... 1 backhand
    fore = q_look((0.0, 0.30, 0.954 * f), (-0.35 * h * f, 0.80, 0.45 * f))   # red face forward, open
    back = q_look((0.0, -0.30, -0.954 * f), (-0.60 * h * f, 0.72, 0.20 * f))  # black face forward, open
    q = q_slerp(fore, back, s)
    # follow the hand: moving sideways tips the blade, moving up closes the face a little
    vx, vy = (vel[0], vel[1]) if vel else (0.0, 0.0)
    roll = max(-0.35, min(0.35, -0.06 * vx * f))
    pitch = max(-0.30, min(0.30, 0.05 * vy))
    if swing > 0:                                   # follow-through: close the face, turn across the body
        arc = math.sin(math.pi * min(1.0, swing))
        pitch += 0.45 * arc
        roll -= 0.35 * h * arc
    q = q_mul(q_from_axis_angle((0.0, 0.0, 1.0), roll), q)
    q = q_mul(q_from_axis_angle((1.0, 0.0, 0.0), pitch * f), q)
    return q


def follow_through_offset(swing: float, facing: int = 1, hand: int = 1) -> Vec3:
    """Extra paddle displacement during a follow-through (swing phase 0..1): forward, up, across."""
    if swing <= 0:
        return (0.0, 0.0, 0.0)
    arc = math.sin(math.pi * min(1.0, swing))
    return (-0.10 * hand * facing * arc, 0.14 * arc, 0.22 * facing * arc)




# ------------------------------------------------------------- mirror mode
# The avatar copies the real body: each bone of the avatar points the same way as the
# player's real bone (MediaPipe Pose), with the avatar's own bone lengths. The paddle sits
# in the avatar's hand. Only the body's sideways position is amplified (BODY_GAIN), so a
# step to the side covers more of the table.

AVATAR_Z = -1.95              # where your avatar stands
PELVIS_Y = 0.92
TORSO_LEN = 0.46              # pelvis -> shoulder line
SHOULDER_HALF = 0.19
UPPER, FORE, HAND_LEN = 0.30, 0.27, 0.06
PADDLE_FROM_WRIST = 0.15      # blade center beyond the wrist (perception.mapping.WRIST_TO_BLADE)
BODY_GAIN = 1.6


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vmul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _vnorm(a, fallback=(0.0, 1.0, 0.0)):
    n = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-6 else fallback


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)


TWIST_MAX = math.radians(60)  # shoulders turned against the hips: more than a human waist allows
HIPS_FOLLOW = 0.5             # hips out of the picture: they turn half as much as the shoulders


def _yaw(right) -> float:
    """How far a body part is turned about the vertical, from its right axis (+ = right side back)."""
    return math.atan2(-right[2], right[0])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def pelvis_yaw(joints: dict, chest_yaw: float) -> float:
    """The pelvis turns with the real hip line, within TWIST_MAX of the chest.

    Hips swapped by Pose (the line points backward) are turned back; hips out of the
    picture follow the shoulders by HIPS_FOLLOW."""
    if "lh" in joints and "rh" in joints:
        dx, dz = joints["rh"][0] - joints["lh"][0], joints["rh"][2] - joints["lh"][2]
        if math.hypot(dx, dz) > 0.05:
            twist = _wrap(math.atan2(-dz, dx) - chest_yaw)
            if abs(twist) > math.pi / 2:
                twist = _wrap(twist + math.pi)
            return chest_yaw + max(-TWIST_MAX, min(TWIST_MAX, twist))
    return HIPS_FOLLOW * chest_yaw


def torso_rotations(right: Vec3, up: Vec3, joints: dict) -> dict:
    """Orientations of the pelvis, waist and chest (quaternions) for the mirror avatar.

    The chest copies the shoulder line and the spine (right, up); the pelvis stays upright
    and turns with the hip line; the waist is halfway between, so the body twists."""
    chest = q_norm(q_from_axes(right, up, _cross(right, up)))
    chest_yaw = _yaw(right)
    yaw = pelvis_yaw(joints, chest_yaw)
    pr, pu = (math.cos(yaw), 0.0, -math.sin(yaw)), (0.0, 1.0, 0.0)
    pelvis = q_norm(q_from_axes(pr, pu, _cross(pr, pu)))
    return {"q_pelvis": pelvis, "q_waist": q_slerp(pelvis, chest, 0.5), "q_chest": chest,
            "pelvis_yaw": yaw, "chest_yaw": chest_yaw}


def mirror_joints(joints: dict, root_x: float, hand: int = 1, z: float = AVATAR_Z) -> dict:
    """Avatar joint positions (world) that copy the real joints' directions.

    joints: PlayerState.body.joints (real, player axes, hips at the origin).
    Returns pelvis, sh_c (shoulder center), up (torso direction), right (shoulder line),
    the torso rotations (torso_rotations: q_pelvis, q_waist, q_chest, pelvis_yaw, chest_yaw),
    and for each side 'l'/'r' (when Pose sees that arm) s, e, w, tip; plus 'paddle_pos' and
    'paddle_up' for the playing hand (or None).
    """
    J = joints
    out = {}
    pelvis = (root_x, PELVIS_Y, z)
    hips = _mid(J["lh"], J["rh"]) if "lh" in J and "rh" in J else (0.0, 0.0, 0.0)
    shc_real = _mid(J["ls"], J["rs"])
    up = _vnorm(_vsub(shc_real, hips))
    if up[1] < 0.5:                                   # never upside down or lying flat
        up = _vnorm((up[0], 0.5, up[2]))
    right = _vnorm(_vsub(J["rs"], J["ls"]), (1.0, 0.0, 0.0))
    right = _vnorm(_vsub(right, _vmul(up, sum(r * u for r, u in zip(right, up)))), (1.0, 0.0, 0.0))
    sh_c = _vadd(pelvis, _vmul(up, TORSO_LEN))
    out.update(pelvis=pelvis, sh_c=sh_c, up=up, right=right)
    out.update(torso_rotations(right, up, J))
    for side, sign in (("l", -1.0), ("r", 1.0)):
        s_av = _vadd(sh_c, _vmul(right, sign * SHOULDER_HALF))
        out[side + "s"] = s_av
        if all(k in J for k in (side + "s", side + "e", side + "w")):
            upper = _vnorm(_vsub(J[side + "e"], J[side + "s"]), (0.0, -1.0, 0.0))
            fore = _vnorm(_vsub(J[side + "w"], J[side + "e"]), (0.0, -1.0, 0.0))
            e = _vadd(s_av, _vmul(upper, UPPER))
            w = _vadd(e, _vmul(fore, FORE))
            # the hand points mostly along the forearm; the finger points (noisy) only bend it a little
            fingers = _vnorm(_vsub(J[side + "i"], J[side + "w"]), fore) if side + "i" in J else fore
            hand_dir = _vnorm(_vadd(_vmul(fore, 0.65), _vmul(fingers, 0.35)), fore)
            out[side + "e"], out[side + "w"], out[side + "dir"] = e, w, hand_dir
            out[side + "tip"] = _vadd(w, _vmul(hand_dir, HAND_LEN))
    play = "r" if hand > 0 else "l"
    if play + "w" in out:
        out["paddle_up"] = out[play + "dir"]
        out["paddle_pos"] = _vadd(out[play + "w"], _vmul(out[play + "dir"], PADDLE_FROM_WRIST))
    else:
        out["paddle_up"] = out["paddle_pos"] = None
    return out


def paddle_rot_from_hand(pos: Vec3, up: Vec3, body_x: float, hand: int = 1, facing: int = 1):
    """Paddle orientation with its handle along the hand (exact), face chosen like a real player:
    forehand (red face forward) on the playing side, backhand across the body, face opened a bit."""
    from pong3d.protocol import q_from_axes
    d = hand * facing * (pos[0] - body_x)
    s = _smoothstep((0.05 - d) / 0.25)
    hint = _vnorm((0.0, 0.30 * (1 - 2 * s), 0.954 * facing * (1 - 2 * s)), (0.0, 0.0, facing))
    u = _vnorm(up)
    r = _vnorm(_cross(u, hint), (1.0, 0.0, 0.0))      # exact handle direction, face as close to the hint
    return q_from_axes(r, u, _cross(r, u))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


# ------------------------------------------------- camera gesture: aim help on/off

class RaiseHandSwitch:
    """Raise your free hand (not the paddle hand) above your shoulder and hold it 1 s: switch.

    Uses the real body joints (PlayerState.body). After a switch, the hand has to come down
    before it can switch again, so holding it up does not flip it back and forth.
    """
    HOLD_S = 1.0
    ABOVE = 0.12              # meters above the shoulder

    def __init__(self, hand: int = 1):
        self.free = "l" if hand > 0 else "r"
        self.held = 0.0
        self.armed = True

    @property
    def progress(self) -> float:
        return min(1.0, self.held / self.HOLD_S)

    def update(self, dt: float, joints) -> bool:
        """True on the frame the switch fires."""
        up = False
        if joints:
            w, s = joints.get(self.free + "w"), joints.get(self.free + "s")
            up = w is not None and s is not None and w[1] > s[1] + self.ABOVE
        if not up:
            self.held, self.armed = 0.0, True
            return False
        if not self.armed:
            return False
        self.held += dt
        if self.held >= self.HOLD_S:
            self.held, self.armed = 0.0, False
            return True
        return False
