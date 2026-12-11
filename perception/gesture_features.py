"""Per-frame features for the gesture classifier, and swing detection for labelling.

Lives in perception/ (not tools/) on purpose: the classifier must see exactly
the same features at training time (tools.gesture_data export) and live in
hand_sender (step 3). Change them here only, then re-export the dataset.

frame_features(frame, left_handed) -> FEATURE_NAMES floats:
  * 8 upper-body Pose world landmarks (shoulders, elbows, wrists, hips),
    meters, origin between the hips, player axes, + their visibility
  * the paddle hand's 21 world landmarks (meters, origin at the hand center,
    player axes), its camera-space features X, Y, D, and a presence flag
Left-handed players are mirrored (x -> -x, left/right landmarks swapped), so
one classifier serves both. Missing parts are zeros with a 0 flag.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .mapping import hand_features, select_hand, to_player
from .raw import RawFrame

Vec3 = Tuple[float, float, float]

# (right-side index, left-side index): the paddle side comes first after mirroring
BODY_PAIRS = ((12, 11), (14, 13), (16, 15), (24, 23))
BODY_NAMES = ("sh", "el", "wr", "hip")


def _names() -> List[str]:
    n = []
    for nm in BODY_NAMES:
        for side in ("p", "o"):   # paddle side, other side
            n += [f"pose_{nm}_{side}_{c}" for c in "xyz"]
    for nm in BODY_NAMES:
        for side in ("p", "o"):
            n.append(f"pose_{nm}_{side}_vis")
    n += [f"hand_{i}_{c}" for i in range(21) for c in "xyz"]
    n += ["hand_X", "hand_Y", "hand_D", "hand_present"]
    return n


FEATURE_NAMES = tuple(_names())
N_FEATURES = len(FEATURE_NAMES)


def _mirror(v: Vec3, left: bool) -> Vec3:
    return (-v[0], v[1], v[2]) if left else v


def frame_features(frame: RawFrame, left_handed: bool = False) -> List[float]:
    out: List[float] = []
    # body
    pts, vis = [], []
    if frame.pose is not None and frame.pose.world is not None:
        w = frame.pose.world
        for r, l in BODY_PAIRS:
            paddle_i, other_i = (l, r) if left_handed else (r, l)
            for i in (paddle_i, other_i):
                pts.append(_mirror(to_player(w[i]), left_handed))
                vis.append(float(w[i].visibility))
    else:
        pts = [(0.0, 0.0, 0.0)] * 8
        vis = [0.0] * 8
    for p in pts:
        out += list(p)
    out += vis
    # paddle hand
    k = select_hand(frame, left_handed)
    if k is not None and frame.hands[k].world is not None:
        hand = frame.hands[k]
        for p in hand.world:
            out += list(_mirror(to_player(p), left_handed))
        f = hand_features(hand, frame.aspect)
        out += [(-f.X if left_handed else f.X), f.Y, f.D, 1.0]
    else:
        out += [0.0] * (21 * 3 + 3) + [0.0]
    return out


def motion_point(frame: RawFrame, left_handed: bool = False) -> Optional[Vec3]:
    """A point that follows the swing, in ~meters: the Pose wrist (hips-relative) if visible,
    else the hand's camera-space x and y. Pose first because fast swings blur the hand."""
    if frame.pose is not None and frame.pose.world is not None:
        i = 15 if left_handed else 16
        p = frame.pose.world[i]
        if p.visibility >= 0.5:
            return to_player(p)
    k = select_hand(frame, left_handed)
    if k is not None:
        # x and y only: depth from the palm size is too noisy frame to frame (it looks like motion)
        f = hand_features(frame.hands[k], frame.aspect)
        return (f.X, f.Y, 0.0)
    return None


MIN_PEAK_SPEED = 0.8   # m/s: below this in the prompt window, there was no real swing
EDGE_FRACTION = 0.3    # the stroke spans the frames faster than this fraction of the peak
PAD_S = 0.08           # added before and after the detected stroke


def speeds(samples: Sequence[Tuple[float, Optional[Vec3]]]) -> List[Tuple[float, float]]:
    """(t, speed) between consecutive valid samples, smoothed over 3 values."""
    raw = []
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        if p0 is not None and p1 is not None and 0 < t1 - t0 < 0.15:
            raw.append(((t0 + t1) / 2, math.dist(p0, p1) / (t1 - t0)))
    out = []
    for i, (t, _) in enumerate(raw):
        lo, hi = max(0, i - 1), min(len(raw), i + 2)
        out.append((t, sum(v for _, v in raw[lo:hi]) / (hi - lo)))
    return out


def detect_stroke(samples: Sequence[Tuple[float, Optional[Vec3]]], t_from: float, t_to: float,
                  min_peak: float = MIN_PEAK_SPEED) -> dict:
    """Find the swing inside [t_from, t_to]. Returns {ok, t_start, t_peak, t_end, peak_speed, reason}."""
    sp = [(t, v) for t, v in speeds(samples) if t_from <= t <= t_to]
    if len(sp) < 4:
        return {"ok": False, "reason": "hand and arm not tracked during the swing"}
    k = max(range(len(sp)), key=lambda i: sp[i][1])
    t_peak, peak = sp[k]
    if peak < min_peak:
        return {"ok": False, "reason": f"no swing detected (peak {peak:.2f} m/s < {min_peak})",
                "peak_speed": round(peak, 3)}
    thr = EDGE_FRACTION * peak
    a = k
    while a > 0 and sp[a - 1][1] >= thr:
        a -= 1
    b = k
    while b < len(sp) - 1 and sp[b + 1][1] >= thr:
        b += 1
    return {"ok": True, "t_start": round(sp[a][0] - PAD_S, 3), "t_peak": round(t_peak, 3),
            "t_end": round(sp[b][0] + PAD_S, 3), "peak_speed": round(peak, 3), "reason": ""}
