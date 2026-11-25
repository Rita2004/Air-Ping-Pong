"""From MediaPipe landmarks to the player frame: hand features, calibration, paddle, arm.

Step 1 of the old hand_sender guessed the paddle position with constants
(READY, SPAN_X, SPAN_Y, REF_HAND, DEPTH_GAIN). This module replaces them with:

1. Camera-space hand features (hand_features), roughly in meters and
   independent of how the hand is turned:
     s = palm size in the image / palm size in the world landmarks
       = focal / distance            (image heights per meter)
     X = -(cx - 0.5) * aspect / s     lateral offset from the camera axis, + = player's right
     Y = -(cy - 0.5) / s              height offset from the camera axis, + = up
     D = -1 / s                       minus the distance to the camera, + = toward the table
   Dividing by s is what makes the mapping perspective-correct: the same
   20 cm move to the side gives the same X whether the hand is near or far.

2. A per-player calibration (Calibration, tools.calibrate) that maps
   (X, Y, D) to the paddle position in the game. The player shows 7 poses:
   ready, far left, far right, low, high, back, forward. Each axis gets a
   piecewise-linear map through (extreme, ready, extreme) -> (game target):
     - rest position:  the ready pose lands on GAME_READY
     - amplitude:      the player's own comfortable reach covers the table
     - depth:          the back/forward reach covers GAME z range
   Two slopes per axis, because the reach is rarely symmetric (a right-handed
   backhand reaches less far than a forehand).

3. The arm (arm_from_pose): MediaPipe Pose gives shoulder, elbow and wrist.
   The game arm is anchored so that its wrist holds the paddle we send, its
   shoulder sits at the calibrated rest point (plus the real torso lean), and
   its elbow bends on the same side as the real elbow (two-bone IK with the
   real elbow as pole). The real bones are not copied as-is because the paddle
   is amplified by the calibration: a real arm stuck onto an amplified paddle
   would stretch or detach.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pong3d.mock import FOREARM, UPPER_ARM, solve_elbow
from pong3d.protocol import (ArmPose, q_axes, q_look, v_add, v_cross, v_len, v_norm, v_scale,
                             v_sub)

from .raw import (L_ELBOW, L_SHOULDER, L_WRIST, R_ELBOW, R_SHOULDER, R_WRIST, RawFrame,
                  RawHand)

Vec3 = Tuple[float, float, float]

# hand landmark indices
WRIST, THUMB_CMC, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 1, 5, 9, 13, 17
PALM = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
# palm bones: nearly rigid, so their length is a good ruler for the distance
PALM_SEGMENTS = ((0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17), (5, 17))
PALM_SUM_M = 0.50            # typical sum of PALM_SEGMENTS lengths (adult hand), fallback only
MIN_XY_RATIO = 0.35          # below this the palm is edge-on and s is unreliable

WRIST_TO_BLADE = 0.15        # meters, wrist to blade center along the handle (same as pong3d.mock)
CALIB_VERSION = 1
DEFAULT_CALIB_PATH = "calib/calibration.json"

# ---- where the calibration poses land in the game (right-handed; mirrored in x for lefties)
GAME_READY: Vec3 = (0.20, 1.00, -1.55)   # same ready position as the mock stream
GAME_X = (-0.75, 0.85)                   # far left .. far right: covers the 1.525 m table width
GAME_Y = (0.82, 1.70)                    # low (just above the 0.76 m table) .. high (smash)
GAME_Z = (-1.95, -1.30)                  # back .. forward (table end is z = -1.37)
GAME_LIMITS = ((-1.4, 1.4), (0.3, 2.3), (-2.8, -0.9))   # hard clamp after extrapolation
DEFAULT_SHOULDER: Vec3 = (0.20, 1.36, -1.78)            # game shoulder at rest (as in the mock)

POSES = (  # name, instruction shown on screen
    ("ready", "READY: paddle hand in front of you, at waist height, as if waiting for the ball"),
    ("left", "FAR LEFT: reach as far to YOUR left as you would for a ball"),
    ("right", "FAR RIGHT: reach as far to YOUR right as you would for a ball"),
    ("low", "LOW: hand as low as a ball just above the table"),
    ("high", "HIGH: hand up where you would smash"),
    ("back", "BACK: pull the hand back toward your body"),
    ("forward", "FORWARD: reach forward, toward the camera/table"),
)


class CalibrationError(ValueError):
    pass


# ------------------------------------------------------------------ features

@dataclass
class HandFeatures:
    X: float            # ~meters, + = player's right
    Y: float            # ~meters, + = up
    D: float            # -distance to camera / focal, + = toward the table
    s: float            # image heights per meter (focal / distance)
    ok: bool = True     # False: s came from a fallback (no world landmarks or palm edge-on)
    cx: float = 0.5     # palm center, normalized image coords
    cy: float = 0.5

    def as_tuple(self) -> Vec3:
        return (self.X, self.Y, self.D)


def palm_scale(hand: RawHand, aspect: float) -> Tuple[float, bool]:
    """s = image length / world length of the palm bones (image heights per meter)."""
    img = hand.img
    img_sum = sum(math.hypot((img[a].x - img[b].x) * aspect, img[a].y - img[b].y) for a, b in PALM_SEGMENTS)
    if hand.world is not None:
        w = hand.world
        xy = sum(math.hypot(w[a].x - w[b].x, w[a].y - w[b].y) for a, b in PALM_SEGMENTS)
        full = sum(math.dist((w[a].x, w[a].y, w[a].z), (w[b].x, w[b].y, w[b].z)) for a, b in PALM_SEGMENTS)
        if full > 1e-4 and xy / full >= MIN_XY_RATIO:
            return img_sum / xy, True
    return img_sum / PALM_SUM_M, False


def palm_center(hand: RawHand) -> Tuple[float, float]:
    return (sum(hand.img[i].x for i in PALM) / len(PALM), sum(hand.img[i].y for i in PALM) / len(PALM))


def hand_features(hand: RawHand, aspect: float, s_override: Optional[float] = None) -> HandFeatures:
    cx, cy = palm_center(hand)
    if s_override is not None:
        s, ok = s_override, True
    else:
        s, ok = palm_scale(hand, aspect)
    s = max(s, 1e-3)
    return HandFeatures(X=-(cx - 0.5) * aspect / s, Y=-(cy - 0.5) / s, D=-1.0 / s, s=s, ok=ok, cx=cx, cy=cy)


def to_player(p) -> Vec3:
    """MediaPipe world axes (x image-right, y down, z away from camera) -> player frame axes.

    The camera faces the player, so image-right is the player's left, and
    'away from the camera' points from the opponent's side toward the player.
    """
    return (-p.x, -p.y, -p.z)


def paddle_orientation(world_lm, left_handed: bool = False):
    """Quaternion from the palm: blade tip along wrist -> middle MCP, forehand rubber on the palm side."""
    wrist = to_player(world_lm[WRIST])
    up = v_sub(to_player(world_lm[MIDDLE_MCP]), wrist)
    across = v_sub(to_player(world_lm[INDEX_MCP]), to_player(world_lm[PINKY_MCP]))
    normal = v_cross(across, up) if left_handed else v_cross(up, across)
    if v_len(up) < 1e-6 or v_len(normal) < 1e-9:
        return None, None
    return q_look(normal, up), v_norm(up)


# --------------------------------------------------------------- calibration

@dataclass
class AxisMap:
    """Piecewise-linear map through (lo, mid, hi) feature values -> (t_lo, t_mid, t_hi)."""
    lo: float
    mid: float
    hi: float
    t_lo: float
    t_mid: float
    t_hi: float

    def __call__(self, f: float) -> float:
        if f >= self.mid:
            return self.t_mid + (f - self.mid) * (self.t_hi - self.t_mid) / (self.hi - self.mid)
        return self.t_mid + (f - self.mid) * (self.t_mid - self.t_lo) / (self.mid - self.lo)

    @property
    def gains(self) -> Tuple[float, float]:
        """Game meters per feature unit below and above the ready point (the 'amplitude')."""
        return ((self.t_mid - self.t_lo) / (self.mid - self.lo), (self.t_hi - self.t_mid) / (self.hi - self.mid))


@dataclass
class Calibration:
    x: AxisMap
    y: AxisMap
    z: AxisMap
    handedness: str = "right"                     # "right" or "left"
    shoulder_rest: Vec3 = DEFAULT_SHOULDER         # game shoulder when the hand is at ready
    shoulder_world_ready: Optional[Vec3] = None    # real shoulder (pose world, player axes) at ready
    samples: Dict[str, List[float]] = field(default_factory=dict)  # pose name -> [X, Y, D]
    source: str = "default"                       # "default" or "tools.calibrate"
    created: str = ""
    camera: Dict[str, int] = field(default_factory=dict)
    version: int = CALIB_VERSION

    @property
    def left_handed(self) -> bool:
        return self.handedness == "left"

    def paddle_position(self, f: HandFeatures) -> Vec3:
        p = (self.x(f.X), self.y(f.Y), self.z(f.D))
        return tuple(min(hi, max(lo, c)) for c, (lo, hi) in zip(p, GAME_LIMITS))  # type: ignore[return-value]

    # -- io ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        if int(d.get("version", 1)) > CALIB_VERSION:
            raise CalibrationError(f"calibration file version {d['version']} is newer than this code")
        swr = d.get("shoulder_world_ready")
        return cls(x=AxisMap(**d["x"]), y=AxisMap(**d["y"]), z=AxisMap(**d["z"]),
                   handedness=d.get("handedness", "right"),
                   shoulder_rest=tuple(d.get("shoulder_rest", DEFAULT_SHOULDER)),
                   shoulder_world_ready=tuple(swr) if swr else None,
                   samples=d.get("samples", {}), source=d.get("source", "file"),
                   created=d.get("created", ""), camera=d.get("camera", {}),
                   version=int(d.get("version", 1)))

    def save(self, path=DEFAULT_CALIB_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path=DEFAULT_CALIB_PATH) -> "Calibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def describe(self) -> str:
        lines = [f"calibration ({self.source}, {self.handedness}-handed{', ' + self.created if self.created else ''})"]
        for name, m in (("x", self.x), ("y", self.y), ("z", self.z)):
            g1, g2 = m.gains
            lines.append(f"  {name}: features {m.lo:+.3f} | {m.mid:+.3f} | {m.hi:+.3f}  ->  "
                         f"game {m.t_lo:+.2f} | {m.t_mid:+.2f} | {m.t_hi:+.2f}   gain {g1:.2f} / {g2:.2f}")
        return "\n".join(lines)


def game_targets(handedness: str = "right") -> Dict[str, Tuple[Vec3, Vec3, Vec3]]:
    """((x_lo, x_mid, x_hi), (y...), (z...)) game targets, mirrored for lefties."""
    side = -1.0 if handedness == "left" else 1.0
    gx = sorted((side * GAME_X[0], side * GAME_X[1]))
    return {"x": (gx[0], side * GAME_READY[0], gx[1]), "y": (GAME_Y[0], GAME_READY[1], GAME_Y[1]),
            "z": (GAME_Z[0], GAME_READY[2], GAME_Z[1])}


MIN_SEPARATION = 0.04   # feature units (~meters) between an extreme and the ready pose


def fit_calibration(samples: Dict[str, Sequence[float]], handedness: str = "right",
                    shoulder_rest: Optional[Vec3] = None, shoulder_world_ready: Optional[Vec3] = None,
                    camera: Optional[dict] = None) -> Calibration:
    """Build a Calibration from the median features of the 7 poses (see POSES)."""
    missing = [n for n, _ in POSES if n not in samples]
    if missing:
        raise CalibrationError(f"missing poses: {', '.join(missing)}")
    tg = game_targets(handedness)
    maps = {}
    for axis, k, lo_name, hi_name in (("x", 0, "left", "right"), ("y", 1, "low", "high"),
                                      ("z", 2, "back", "forward")):
        lo, mid, hi = samples[lo_name][k], samples["ready"][k], samples[hi_name][k]
        if mid - lo < MIN_SEPARATION or hi - mid < MIN_SEPARATION:
            raise CalibrationError(
                f"{axis} axis: '{lo_name}' ({lo:+.3f}), 'ready' ({mid:+.3f}), '{hi_name}' ({hi:+.3f}) "
                f"must increase by at least {MIN_SEPARATION}. Redo those poses with bigger moves, "
                f"and check that the preview is not mirrored by the camera driver.")
        maps[axis] = AxisMap(lo, mid, hi, *tg[axis])
    side = -1.0 if handedness == "left" else 1.0
    return Calibration(
        x=maps["x"], y=maps["y"], z=maps["z"], handedness=handedness,
        shoulder_rest=shoulder_rest or (side * DEFAULT_SHOULDER[0], DEFAULT_SHOULDER[1], DEFAULT_SHOULDER[2]),
        shoulder_world_ready=shoulder_world_ready,
        samples={k: [round(float(c), 5) for c in v] for k, v in samples.items()},
        source="tools.calibrate", created=time.strftime("%Y-%m-%d %H:%M:%S"), camera=camera or {})


# Typical features for a player about 1.3 m from a 60-degree webcam. Only used
# when there is no calibration file; run tools.calibrate for real use.
DEFAULT_SAMPLES = {
    "ready": (0.15, -0.05, -1.30), "left": (-0.30, -0.05, -1.30), "right": (0.55, -0.05, -1.30),
    "low": (0.15, -0.30, -1.30), "high": (0.15, 0.35, -1.30), "back": (0.15, -0.05, -1.55),
    "forward": (0.15, -0.05, -1.00),
}


def default_calibration(handedness: str = "right") -> Calibration:
    side = -1.0 if handedness == "left" else 1.0
    samples = {k: (side * v[0], v[1], v[2]) for k, v in DEFAULT_SAMPLES.items()}
    if handedness == "left":
        samples["left"], samples["right"] = samples["right"], samples["left"]
    c = fit_calibration(samples, handedness)
    c.source, c.created = "default", ""
    return c


def load_or_default(path: Optional[str], handedness: Optional[str] = None) -> Calibration:
    """Calibration from `path` if it exists, else the default one (with a warning)."""
    if path and Path(path).exists():
        c = Calibration.load(path)
        if handedness and handedness != c.handedness:
            print(f"warning: {path} was made {c.handedness}-handed, you asked {handedness}-handed; "
                  f"recalibrate with tools.calibrate")
        return c
    if path:
        print(f"no calibration at {path}: using rough defaults. Run:  python -m tools.calibrate")
    return default_calibration(handedness or "right")


# ------------------------------------------------------------- hand choice

def pose_arm_indices(left_handed: bool) -> Tuple[int, int, int]:
    """(shoulder, elbow, wrist) Pose indices of the paddle arm. Pose uses the person's own left/right."""
    return (L_SHOULDER, L_ELBOW, L_WRIST) if left_handed else (R_SHOULDER, R_ELBOW, R_WRIST)


def select_hand(frame: RawFrame, left_handed: bool, min_vis: float = 0.5) -> Optional[int]:
    """Index of the paddle hand in frame.hands, or None.

    With Pose: the hand whose wrist is closest (in the image) to the paddle-side
    Pose wrist, and only if it is closer to it than to the other wrist.
    Without Pose: MediaPipe's handedness label. That label assumes a mirrored
    selfie image; our image is not mirrored, so a right hand is labelled "Left".
    """
    if not frame.hands:
        return None
    a = frame.aspect
    if frame.pose is not None:
        _, _, wi = pose_arm_indices(left_handed)
        _, _, oi = pose_arm_indices(not left_handed)
        pw, ow = frame.pose.img[wi], frame.pose.img[oi]
        if pw.visibility >= min_vis:
            def d(h, p):
                return math.hypot((h.img[WRIST].x - p.x) * a, h.img[WRIST].y - p.y)
            best = min(range(len(frame.hands)), key=lambda k: d(frame.hands[k], pw))
            if ow.visibility >= min_vis and d(frame.hands[best], ow) < d(frame.hands[best], pw):
                return None   # the only hand we see is the free hand
            return best
    expected = "Right" if left_handed else "Left"
    for k, h in enumerate(frame.hands):
        if h.label == expected:
            return k
    if len(frame.hands) == 1:
        return 0
    return max(range(len(frame.hands)), key=lambda k: frame.hands[k].score)


# ------------------------------------------------------------------- arm

MAX_LEAN = 0.4   # meters, clamp on the torso lean added to the game shoulder


def pose_arm_world(frame: RawFrame, left_handed: bool, min_vis: float = 0.5) -> Optional[Tuple[Vec3, Vec3, Vec3]]:
    """Real (shoulder, elbow, wrist) from Pose world landmarks, player axes, hips at origin."""
    if frame.pose is None or frame.pose.world is None:
        return None
    si, ei, wi = pose_arm_indices(left_handed)
    w = frame.pose.world
    if min(w[si].visibility, w[ei].visibility, w[wi].visibility) < min_vis:
        return None
    return to_player(w[si]), to_player(w[ei]), to_player(w[wi])


def arm_from_pose(real_arm: Tuple[Vec3, Vec3, Vec3], paddle_pos: Vec3, paddle_rot, calib: Calibration,
                  upper: float = UPPER_ARM, fore: float = FOREARM) -> ArmPose:
    """Game arm that holds the game paddle, bent like the real arm.

    wrist    = paddle_pos - WRIST_TO_BLADE * handle axis   (the hand holds the paddle)
    shoulder = calibrated rest shoulder + real torso lean (Pose world, relative to the hips)
    elbow    = two-bone IK (game bone lengths), bending toward the real elbow
    If the wrist is out of reach, solve_elbow moves the shoulder toward it (a lean).
    """
    sh_w, el_w, _ = real_arm
    _, up, _ = q_axes(paddle_rot)
    wrist = v_sub(paddle_pos, v_scale(up, WRIST_TO_BLADE))
    lean = (0.0, 0.0, 0.0)
    if calib.shoulder_world_ready is not None:
        lean = v_sub(sh_w, calib.shoulder_world_ready)
        n = v_len(lean)
        if n > MAX_LEAN:
            lean = v_scale(lean, MAX_LEAN / n)
    shoulder = v_add(calib.shoulder_rest, lean)
    pole = v_sub(el_w, sh_w)   # where the real elbow points, from the shoulder
    shoulder, elbow = solve_elbow(shoulder, wrist, pole, upper, fore)
    return ArmPose(shoulder, elbow, wrist)


# ------------------------------------------------------------ quick setup

def recentered(calib: Calibration, ready_features: Sequence[float]) -> Calibration:
    """Same calibration, shifted so that `ready_features` (X, Y, D) maps to the ready position.

    Keeps the amplitudes. This is the 'no calibration' quick setup: hold the
    hand still once, and the paddle starts in the right place.
    """
    from dataclasses import replace

    def shift(m: AxisMap, f: float) -> AxisMap:
        d = f - m.mid
        return AxisMap(m.lo + d, m.mid + d, m.hi + d, m.t_lo, m.t_mid, m.t_hi)
    X, Y, D = ready_features
    src = calib.source if calib.source.endswith("+recentered") else calib.source + "+recentered"
    return replace(calib, x=shift(calib.x, X), y=shift(calib.y, Y), z=shift(calib.z, D), source=src)


class StillDetector:
    """Says when the hand has been held still for `hold_s` seconds; returns its mean features."""

    # allowed wobble per feature (X, Y, D): depth from a webcam is much noisier than x/y
    def __init__(self, hold_s: float = 1.0, max_spread: Sequence[float] = (0.04, 0.04, 0.15)):
        self.hold_s, self.max_spread = hold_s, tuple(max_spread)
        self.buf: List[Tuple[float, Vec3]] = []

    def reset(self) -> None:
        self.buf = []

    def progress(self) -> float:
        return 0.0 if len(self.buf) < 2 else min(1.0, (self.buf[-1][0] - self.buf[0][0]) / self.hold_s)

    def update(self, t: float, feat: Optional[Vec3]) -> Optional[Vec3]:
        if feat is None:
            self.buf = []
            return None
        self.buf.append((t, feat))
        # drop old samples, then restart if the hand moved
        self.buf = [b for b in self.buf if t - b[0] <= self.hold_s]
        for i in range(3):
            vals = [b[1][i] for b in self.buf]
            if max(vals) - min(vals) > self.max_spread[i]:
                self.buf = [self.buf[-1]]
                return None
        if self.progress() >= 0.95 and len(self.buf) >= 10:
            import statistics
            med = tuple(statistics.median(b[1][i] for b in self.buf) for i in range(3))
            self.buf = []
            return med  # type: ignore[return-value]
        return None
