"""Synthetic RawFrames: what MediaPipe *would* see when filming the mock player.

Takes the mock PlayerState stream (pong3d.mock), puts a hand and a body on
it, and projects them into a pinhole webcam. Used by the tests and by
tools.synth_raw, so hand_sender, tools.jitter and tools.gesture_data can be
tried end to end without a webcam. The numbers it produces are NOT
measurements of the real tracker: noise levels here are made up.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from pong3d.mock import WRIST_TO_BLADE, generate_session
from pong3d.protocol import Gesture, PlayerState, q_rotate, v_add, v_scale, v_sub

from .raw import N_POSE, Pt, RawFrame, RawHand, RawPose

Vec3 = Tuple[float, float, float]

CAMERA: Vec3 = (0.0, 1.15, -0.30)   # webcam on the table, in front of the player, looking at -z
FOCAL = 1.2                         # image heights (about a 45 degree vertical field of view)
IMG_W, IMG_H = 640, 480

# Right hand in paddle-local axes (+y wrist -> fingers, +z palm normal, index toward -x), meters.
_HAND_LOCAL = [
    (0.000, 0.000, 0.000),                                                       # 0 wrist
    (-0.025, 0.025, 0.010), (-0.040, 0.045, 0.020), (-0.050, 0.065, 0.030), (-0.055, 0.085, 0.035),  # thumb
    (-0.030, 0.090, 0.000), (-0.032, 0.125, 0.010), (-0.032, 0.148, 0.020), (-0.032, 0.168, 0.025),  # index
    (-0.008, 0.095, 0.000), (-0.008, 0.135, 0.010), (-0.008, 0.160, 0.020), (-0.008, 0.182, 0.025),  # middle
    (0.014, 0.090, 0.000), (0.015, 0.126, 0.010), (0.016, 0.150, 0.020), (0.016, 0.170, 0.025),       # ring
    (0.032, 0.080, 0.000), (0.034, 0.105, 0.010), (0.035, 0.122, 0.018), (0.036, 0.138, 0.022),       # pinky
]


def to_cam(p: Vec3, cam: Vec3 = CAMERA) -> Vec3:
    """Player-frame point -> camera axes (x image-right, y down, z away from the camera)."""
    return (-(p[0] - cam[0]), -(p[1] - cam[1]), cam[2] - p[2])


def dir_to_cam(v: Vec3) -> Vec3:
    return (-v[0], -v[1], -v[2])


def project(p: Vec3, cam: Vec3 = CAMERA, focal: float = FOCAL, w: int = IMG_W, h: int = IMG_H) -> Tuple[float, float]:
    c = to_cam(p, cam)
    z = max(c[2], 0.05)
    return 0.5 + focal * c[0] / z * h / w, 0.5 + focal * c[1] / z


def make_hand(paddle_pos: Vec3, paddle_rot, rng: random.Random, noise_px: float = 0.8,
              noise_world: float = 0.002, left_handed: bool = False) -> RawHand:
    up = q_rotate(paddle_rot, (0, 1, 0))
    wrist = v_sub(paddle_pos, v_scale(up, WRIST_TO_BLADE))
    pts = []
    for lx, ly, lz in _HAND_LOCAL:
        pts.append(v_add(wrist, q_rotate(paddle_rot, (-lx if left_handed else lx, ly, lz))))
    center = tuple(sum(p[i] for p in pts) / len(pts) for i in range(3))
    world, img = [], []
    for p in pts:
        d = dir_to_cam(v_sub(p, center))
        world.append(Pt(*(c + rng.gauss(0, noise_world) for c in d)))
        u, v = project(p)
        depth = to_cam(p)[2] - to_cam(wrist)[2]
        img.append(Pt(u + rng.gauss(0, noise_px / IMG_W), v + rng.gauss(0, noise_px / IMG_H), depth))
    # MediaPipe labels assume a mirrored selfie: a right hand in a non-mirrored image reads "Left"
    return RawHand(img, world, "Right" if left_handed else "Left", 0.97)


def make_pose(shoulder: Vec3, elbow: Vec3, wrist: Vec3, left_handed: bool, rng: random.Random,
              noise_world: float = 0.01) -> RawPose:
    side = -1.0 if left_handed else 1.0
    other_sh = (shoulder[0] - side * 0.38, shoulder[1], shoulder[2] + 0.02)
    other_el = (other_sh[0] - side * 0.05, other_sh[1] - 0.28, other_sh[2] + 0.05)
    other_wr = (other_el[0] + side * 0.05, other_el[1] - 0.22, other_el[2] + 0.15)
    mid_sh = tuple((a + b) / 2 for a, b in zip(shoulder, other_sh))
    hip_r = (mid_sh[0] + side * 0.14, mid_sh[1] - 0.50, mid_sh[2] - 0.03)
    hip_l = (mid_sh[0] - side * 0.14, mid_sh[1] - 0.50, mid_sh[2] - 0.03)
    head = (mid_sh[0], mid_sh[1] + 0.25, mid_sh[2] + 0.05)
    P: Dict[int, Vec3] = {}
    for i in range(11):
        P[i] = v_add(head, (0.02 * ((i % 5) - 2), 0.02 * (i // 5), 0.0))
    # paddle arm on the person's right (12/14/16) for a right-hander
    pa, oa = ((12, 14, 16), (11, 13, 15)) if not left_handed else ((11, 13, 15), (12, 14, 16))
    for idx, p in zip(pa, (shoulder, elbow, wrist)):
        P[idx] = p
    for idx, p in zip(oa, (other_sh, other_el, other_wr)):
        P[idx] = p
    for i, base in ((17, P[15]), (19, P[15]), (21, P[15]), (18, P[16]), (20, P[16]), (22, P[16])):
        P[i] = v_add(base, (0.0, -0.05, 0.02))
    P[24 if not left_handed else 23] = hip_r
    P[23 if not left_handed else 24] = hip_l
    for i in range(25, N_POSE):
        hip = P[23] if i % 2 else P[24]
        P[i] = (hip[0], hip[1] - 0.25 * ((i - 23) // 2), hip[2])
    hips = tuple((a + b) / 2 for a, b in zip(P[23], P[24]))
    img, world = [], []
    for i in range(N_POSE):
        u, v = project(P[i])
        img.append(Pt(u, v, 0.0, 0.99))
        d = dir_to_cam(v_sub(P[i], hips))
        world.append(Pt(*(c + rng.gauss(0, noise_world) for c in d), 0.99))
    return RawPose(img, world)


def frames_from_states(states: Sequence[PlayerState], seed: int = 0, noise_px: float = 0.8,
                       left_handed: bool = False, blur_drop: float = 0.15) -> List[RawFrame]:
    """One RawFrame per mock state. Hand missing when the mock lost tracking, and sometimes when fast (blur)."""
    rng = random.Random(seed)
    out = []
    for i, s in enumerate(states):
        hands = []
        speed = math.sqrt(sum(c * c for c in s.paddle_vel)) if s.paddle_vel else 0.0
        if s.tracking and not (speed > 4.0 and rng.random() < blur_drop):
            hands.append(make_hand(s.paddle_pos, s.paddle_rot, rng, noise_px, left_handed=left_handed))
        pose = make_pose(s.arm.shoulder, s.arm.elbow, s.arm.wrist, left_handed, rng) if s.arm else None
        out.append(RawFrame(t=s.t, img_w=IMG_W, img_h=IMG_H, hands=hands, pose=pose, i=i))
    return out


def still_frames(duration: float = 6.0, fps: float = 30.0, seed: int = 0, noise_px: float = 0.8,
                 pos: Vec3 = (0.20, 1.00, -1.55), tag: str = "still") -> List[RawFrame]:
    """A hand held still at `pos` (only the landmark noise moves), for jitter tests."""
    from pong3d.protocol import q_look
    rng = random.Random(seed)
    rot = q_look((-0.1, 0.15, 1.0), (0.35, 0.90, 0.05))
    out = []
    for i in range(int(duration * fps)):
        out.append(RawFrame(t=i / fps, img_w=IMG_W, img_h=IMG_H, hands=[make_hand(pos, rot, rng, noise_px)],
                            i=i, tag=tag))
    return out


def synthetic_session(duration: float = 60.0, seed: int = 0, left_handed: bool = False,
                      noise_px: float = 0.8) -> Tuple[List[RawFrame], List[dict]]:
    """Raw frames of mock swings plus stroke labels in the record_gestures format."""
    states = generate_session(duration=duration, seed=seed, left_handed=left_handed, noise=0.0,
                              dropout_rate=0.0, with_face=False)
    frames = frames_from_states(states, seed=seed, noise_px=noise_px, left_handed=left_handed)
    from .gesture_features import detect_stroke, motion_point
    samples = [(fr.t, motion_point(fr, left_handed)) for fr in frames]
    strokes, last_gid = [], 0
    for s in states:
        if s.gesture_id > last_gid and s.gesture != Gesture.NONE:
            t_on = s.t - 0.066   # the mock turns the label on 66 ms after the forward swing starts
            t_cue, t_win = t_on - 0.5, t_on + 0.8   # like a record_gestures prompt window
            det = detect_stroke(samples, t_cue - 0.2, t_win)
            strokes.append({"id": len(strokes), "label": s.gesture.value, "t_cue": round(t_cue, 3),
                            "t_window_end": round(t_win, 3), **det, "true_t_stroke": round(t_on, 3),
                            "source": "synthetic"})
        last_gid = s.gesture_id
    return frames, strokes


# real hand positions of a synthetic player's 7 calibration poses (their own comfortable reach)
CALIB_REAL = {"ready": (0.20, 1.00, -1.55), "left": (-0.20, 1.00, -1.55), "right": (0.55, 1.00, -1.55),
              "low": (0.20, 0.85, -1.55), "high": (0.20, 1.45, -1.55), "back": (0.20, 1.00, -1.80),
              "forward": (0.20, 1.00, -1.35)}


def calibration_frames(seed: int = 0, noise_px: float = 0.8, hold_s: float = 1.5,
                       fps: float = 30.0) -> List[RawFrame]:
    """Tagged frames of the 7 calibration poses (as tools.calibrate saves them), with a body."""
    from pong3d.mock import solve_elbow
    from pong3d.protocol import q_look
    rng = random.Random(seed)
    rot = q_look((-0.1, 0.15, 1.0), (0.35, 0.90, 0.05))
    out, t = [], 0.0
    for name, pos in CALIB_REAL.items():
        up = q_rotate(rot, (0, 1, 0))
        wrist = v_sub(pos, v_scale(up, WRIST_TO_BLADE))
        sh, el = solve_elbow((0.20, 1.36, -1.78), wrist, (0.6, -0.8, -0.2))
        for _ in range(int(hold_s * fps)):
            out.append(RawFrame(t=t, img_w=IMG_W, img_h=IMG_H, hands=[make_hand(pos, rot, rng, noise_px)],
                                pose=make_pose(sh, el, wrist, False, rng), i=len(out), tag=name))
            t += 1 / fps
        t += 1.0
    return out
