"""Stroke recognition: window features, the trained model, and the live recognizer.

Pipeline (classic and explainable, sized for the dataset we can record):
  1. per frame:   perception.gesture_features.frame_features (body + hand landmarks)
  2. per window:  the last WINDOW frames (~0.4 s) -> window_features(): positions of
                  the wrist and elbow relative to the shoulder, shoulder line (torso
                  turn), hand position; for each: last/mean/min/max, change over the
                  window, mean velocity, peak speed and when it happened
  3. classifier:  scikit-learn (random forest or logistic regression), trained and
                  evaluated by tools.train_gestures (leave-one-session-out)
  4. live:        GestureRecognizer turns per-frame probabilities into discrete
                  events (gesture_id + 1), with a motion gate, a confidence threshold
                  held for 2 frames, and a refractory period

The same code runs at training time and live, so features cannot drift apart.
numpy is needed (installed with MediaPipe); scikit-learn and joblib to train and load.
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from pong3d.protocol import Gesture

from .gesture_features import FEATURE_NAMES, frame_features, motion_point
from .raw import RawFrame

LABELS = ("none", "forehand", "backhand", "smash")
WINDOW = 12                 # frames, ~0.4 s at 30 fps
FPS = 30.0
FEATURE_VERSION = 1         # bump when window_features or frame_features change (old models refuse to load)
DEFAULT_MODEL = "models/gesture_model.joblib"

_I = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _cols(*names: str) -> List[int]:
    return [_I[n] for n in names]


_SH_P = _cols("pose_sh_p_x", "pose_sh_p_y", "pose_sh_p_z")
_SH_O = _cols("pose_sh_o_x", "pose_sh_o_y", "pose_sh_o_z")
_EL_P = _cols("pose_el_p_x", "pose_el_p_y", "pose_el_p_z")
_WR_P = _cols("pose_wr_p_x", "pose_wr_p_y", "pose_wr_p_z")
_HAND = _cols("hand_X", "hand_Y", "hand_D")
_HAND_PRESENT = _I["hand_present"]
_WR_VIS = _I["pose_wr_p_vis"]


def _group_stats(g, np) -> List[float]:
    """g: (W, 3). 20 numbers describing a 3D trajectory over the window."""
    vel = np.diff(g, axis=0) * FPS
    speed = np.linalg.norm(vel, axis=1)
    k = int(np.argmax(speed)) if len(speed) else 0
    return [*g[-1], *g.mean(0), *g.min(0), *g.max(0), *(g[-1] - g[0]), *vel.mean(0),
            float(speed.max() if len(speed) else 0.0), k / max(1, len(speed) - 1)]


def window_features(win) -> List[float]:
    """win: (W, len(FEATURE_NAMES)) array of frame features, oldest first."""
    import numpy as np
    win = np.asarray(win, dtype=float)
    present = win[:, _HAND_PRESENT] > 0.5
    hand = win[:, _HAND].copy()
    if present.any():                    # fill frames without a hand with the last seen value
        last = hand[np.argmax(present)]
        for i in range(len(hand)):
            if present[i]:
                last = hand[i]
            else:
                hand[i] = last
    sh = win[:, _SH_P]
    out: List[float] = []
    for g in (win[:, _WR_P] - sh, win[:, _EL_P] - sh, sh - win[:, _SH_O], hand):
        out += _group_stats(g, np)
    out += [float(present.mean()), float(win[:, _WR_VIS].mean())]
    return out


N_WINDOW_FEATURES = 4 * 20 + 2


# ------------------------------------------------------------- model file

def save_model(path, model, kind: str, metrics: dict, window: int = WINDOW) -> None:
    import joblib
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "kind": kind, "labels": LABELS, "window": window,
                 "feature_version": FEATURE_VERSION, "metrics": metrics}, path)


def load_model(path=DEFAULT_MODEL) -> dict:
    import joblib
    d = joblib.load(path)
    if d.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"{path} was trained with feature version {d.get('feature_version')}, "
                         f"this code uses {FEATURE_VERSION}: retrain with python -m tools.train_gestures")
    return d


# ------------------------------------------------------------ live use

class GestureRecognizer:
    """Per-frame classifier -> discrete stroke events, as the protocol expects.

    gesture switches to the stroke label when the classifier is confident for
    `consecutive` frames, stays on for `hold` s, and gesture_id increases once per
    event. A motion gate (wrist faster than `min_speed` in the window) skips the
    classifier when the player is still, which removes most false alarms for free.
    """

    def __init__(self, model: dict, left_handed: bool = False, threshold: float = 0.6,
                 consecutive: int = 2, refractory: float = 0.8, hold: float = 0.25,
                 min_speed: float = 0.8):
        self.clf = model["model"]
        self.window = int(model.get("window", WINDOW))
        self.classes = [LABELS[int(c)] for c in self.clf.classes_]
        self.left = left_handed
        self.threshold, self.consecutive = threshold, consecutive
        self.refractory, self.hold, self.min_speed = refractory, hold, min_speed
        self.buf: Deque[List[float]] = deque(maxlen=self.window)
        self.motion: Deque[Tuple[float, Optional[Tuple[float, float, float]]]] = deque(maxlen=self.window)
        self.gesture, self.conf, self.gesture_id = Gesture.NONE, 0.0, 0
        self.last_event_t = -1e9
        self._streak_label, self._streak = "none", 0
        self.last_proba: Dict[str, float] = {}

    def _peak_speed(self, span: int = 3) -> float:
        """Fastest motion in the window, measured over `span` frames (~0.1 s): landmark
        jitter, especially the hand's depth, would look like motion frame to frame."""
        best = 0.0
        pts = list(self.motion)
        for (t0, p0), (t1, p1) in zip(pts, pts[span:]):
            if p0 is not None and p1 is not None and 0 < t1 - t0 < 0.3:
                best = max(best, math.dist(p0, p1) / (t1 - t0))
        return best

    def update(self, frame: RawFrame) -> Tuple[Gesture, float, int]:
        t = frame.t
        self.buf.append(frame_features(frame, self.left))
        self.motion.append((t, motion_point(frame, self.left)))
        label, p = "none", 0.0
        if len(self.buf) == self.window and self._peak_speed() >= self.min_speed:
            proba = self.clf.predict_proba([window_features(list(self.buf))])[0]
            self.last_proba = dict(zip(self.classes, (float(x) for x in proba)))
            k = max(range(len(proba)), key=lambda i: proba[i])
            label, p = self.classes[k], float(proba[k])
        else:
            self.last_proba = {}
        if label != "none" and p >= self.threshold:
            self._streak = self._streak + 1 if label == self._streak_label else 1
        else:
            self._streak = 0
        self._streak_label = label
        if self._streak >= self.consecutive and t - self.last_event_t >= self.refractory:
            self.gesture_id += 1
            self.gesture, self.conf, self.last_event_t = Gesture(label), p, t
        if self.gesture != Gesture.NONE and t - self.last_event_t > self.hold:
            self.gesture, self.conf = Gesture.NONE, 0.0
        return self.gesture, self.conf, self.gesture_id


def evaluate_events(model: dict, frames: Sequence[RawFrame], strokes: Sequence[dict], left_handed: bool = False,
                    **recognizer_kw) -> dict:
    """Run the live recognizer over a recorded session and score its events against the labels.

    An event matches a stroke if it fires between t_start - 0.1 s and t_end + 0.3 s.
    Returns counts, recall, label accuracy among matches, false alarms per minute
    and the latency from stroke start to event (what the game feels).
    """
    rec = GestureRecognizer(model, left_handed, **recognizer_kw)
    events, last_id = [], 0
    for fr in frames:
        g, conf, gid = rec.update(fr)
        if gid != last_id:
            events.append((fr.t, g.value))
            last_id = gid
    good = [s for s in strokes if s.get("ok")]
    used, matched, correct, lat = set(), 0, 0, []
    for s in good:
        cand = [i for i, (t, _) in enumerate(events) if i not in used and s["t_start"] - 0.1 <= t <= s["t_end"] + 0.3]
        if cand:
            i = cand[0]
            used.add(i)
            matched += 1
            correct += events[i][1] == s["label"]
            lat.append(events[i][0] - s["t_start"])
    duration = (frames[-1].t - frames[0].t) if frames else 0.0
    false_alarms = len(events) - len(used)
    lat.sort()
    return {"strokes": len(good), "events": len(events), "detected": matched, "correct_label": correct,
            "false_alarms": false_alarms, "minutes": duration / 60.0,
            "recall": matched / len(good) if good else 0.0,
            "label_accuracy": correct / matched if matched else 0.0,
            "false_alarms_per_min": false_alarms / (duration / 60.0) if duration > 0 else 0.0,
            "median_latency_s": lat[len(lat) // 2] if lat else float("nan")}
