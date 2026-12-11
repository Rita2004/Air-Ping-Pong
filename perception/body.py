"""The real body for the game's avatar (PlayerState.body): joints from MediaPipe Pose.

Joints: Pose world landmarks (meters, origin between the hips), turned into player axes
(x = the player's right, y = up, z = toward the camera / the table).
x: how far the body stands to the side of the camera's center line, in meters. It is
measured in the image and scaled with the torso length (shoulders to hips), which does
not change when the player turns, so it does not depend on the distance to the camera.
"""
from __future__ import annotations

import math
from typing import Optional

from pong3d.protocol import BodyPose

from .mapping import to_player
from .raw import Pt, RawFrame

POSE_INDEX = {"ls": 11, "rs": 12, "le": 13, "re": 14, "lw": 15, "rw": 16, "lh": 23, "rh": 24}
HAND_TIP = {"li": (15, 17, 19), "ri": (16, 18, 20)}     # wrist, pinky, index
MIN_VIS = 0.5


def body_from_pose(frame: RawFrame) -> Optional[BodyPose]:
    p = frame.pose
    if p is None or p.world is None:
        return None
    w, img = p.world, p.img
    if min(w[11].visibility, w[12].visibility) < MIN_VIS:
        return None
    joints = {}
    for name, i in POSE_INDEX.items():
        if w[i].visibility >= MIN_VIS:
            joints[name] = tuple(round(c, 4) for c in to_player(w[i]))
    for name, (wi, pi, ii) in HAND_TIP.items():
        if w[wi].visibility >= MIN_VIS:
            tip = Pt((w[pi].x + w[ii].x) / 2, (w[pi].y + w[ii].y) / 2, (w[pi].z + w[ii].z) / 2)
            joints[name] = tuple(round(c, 4) for c in to_player(tip))

    a = frame.aspect
    sh_img = ((img[11].x + img[12].x) / 2, (img[11].y + img[12].y) / 2)
    sh_w = ((w[11].x + w[12].x) / 2, (w[11].y + w[12].y) / 2, (w[11].z + w[12].z) / 2)
    if min(w[23].visibility, w[24].visibility) >= MIN_VIS:
        hp_img = ((img[23].x + img[24].x) / 2, (img[23].y + img[24].y) / 2)
        ruler_img = math.hypot((sh_img[0] - hp_img[0]) * a, sh_img[1] - hp_img[1])
        ruler_real = math.dist(sh_w, ((w[23].x + w[24].x) / 2, (w[23].y + w[24].y) / 2, (w[23].z + w[24].z) / 2))
        cx = (sh_img[0] + hp_img[0]) / 2
    else:                                   # hips out of the picture: use the shoulder width
        ruler_img = math.hypot((img[11].x - img[12].x) * a, img[11].y - img[12].y)
        ruler_real = math.dist((w[11].x, w[11].y, w[11].z), (w[12].x, w[12].y, w[12].z))
        cx = sh_img[0]
    if ruler_img < 1e-3:
        return None
    x = -(cx - 0.5) * a * ruler_real / ruler_img   # image right is the player's left
    return BodyPose(round(x, 4), joints)


class BodyFilter:
    """One-Euro filter on every body joint (and on x): steady when you hold still, no lag when you swing.

    Pose joints jitter by a few millimeters from frame to frame, and the paddle sits at the end
    of the forearm, which multiplies that jitter. Depth (z) from a single camera is the noisiest,
    so it gets a lower cutoff. Speeds are in m/s, cutoffs in Hz (perception.filters).
    """

    def __init__(self, min_cutoff: float = 1.2, beta: float = 5.0, z_min_cutoff: float = 0.6,
                 d_cutoff: float = 2.5, reset_after: float = 0.5):
        from .filters import OneEuro, OneEuroVec
        # d_cutoff 2.5 Hz (instead of 1): the filter notices a movement starting sooner -> less lag
        self._mk_xy = lambda: OneEuroVec(min_cutoff, beta, d_cutoff)
        self._mk_z = lambda: OneEuro(z_min_cutoff, beta, d_cutoff)
        self._mk_x = lambda: OneEuro(min_cutoff * 0.8, 1.5, d_cutoff)
        self.reset_after = reset_after
        self.reset()

    def reset(self) -> None:
        self.f = {}
        self.fx = None
        self.last_t = None

    def __call__(self, t: float, body: Optional[BodyPose]) -> Optional[BodyPose]:
        if body is None:
            return None
        if self.last_t is not None and t - self.last_t > self.reset_after:
            self.reset()
        self.last_t = t
        if self.fx is None:
            self.fx = self._mk_x()
        out = {}
        for k, v in body.joints.items():
            if k not in self.f:
                self.f[k] = (self._mk_xy(), self._mk_z())
            fxy, fz = self.f[k]
            x, y = fxy(t, (v[0], v[1]))
            out[k] = (round(x, 4), round(y, 4), round(fz(t, v[2]), 4))
        return BodyPose(round(self.fx(t, body.x), 4), out)
