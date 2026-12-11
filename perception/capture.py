"""Webcam + MediaPipe Hand and Pose Landmarkers -> RawFrame, plus preview drawing.

    with Capture(camera=0) as cap:
        while True:
            bgr, frame = cap.read()      # frame is a perception.raw.RawFrame
            if bgr is None: break

Also RawFileCapture: the same interface, fed by a raw recording instead of the
webcam (no MediaPipe needed), paced in real time or as fast as possible.

MediaPipe and OpenCV are imported inside the classes, so the rest of the
package (and the unit tests) work without them.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from .raw import RawFrame, from_mediapipe, iter_raw

HAND_MODEL = "models/hand_landmarker.task"
POSE_MODEL = "models/pose_landmarker_lite.task"

HAND_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
                    (17, 18), (18, 19), (19, 20))
BODY_CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))


def check_models(hand_model: str, pose_model: Optional[str]) -> Optional[str]:
    """Error message if a model file is missing, else None."""
    for m in (hand_model, pose_model):
        if m and not Path(m).exists():
            return f"model not found: {m}\nrun:  python -m tools.download_models"
    return None


class Capture:
    """Webcam frames through Hand Landmarker (2 hands) and optionally Pose Landmarker."""

    def __init__(self, camera: int = 0, hand_model: str = HAND_MODEL, pose_model: Optional[str] = POSE_MODEL,
                 width: int = 640, height: int = 480, fps: int = 30, num_hands: int = 2,
                 pose_every: int = 1, hand_every: int = 1):
        import cv2
        import mediapipe as mp

        self.cv2, self.mp = cv2, mp
        vision = mp.tasks.vision
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=hand_model),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands))
        self.pose = None
        if pose_model:
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=pose_model),
                running_mode=vision.RunningMode.VIDEO, num_poses=1))
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(camera, backend)
        if not self.cap.isOpened():
            self.close()
            raise RuntimeError(f"cannot open camera {camera}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.camera = camera
        self.t0 = time.perf_counter()
        self.last_ms = -1
        self.timing = {}
        self.pose_every = max(1, pose_every)   # run Pose on 1 frame in N
        self.hand_every = max(1, hand_every)   # run the hand model on 1 frame in N
        self._pose_res = None
        self._hand_res = None
        self.i = 0

    def read(self) -> Tuple[Optional[object], Optional[RawFrame]]:
        t_cam = time.perf_counter()
        ok, bgr = self.cap.read()
        if not ok:
            return None, None
        t = time.perf_counter() - self.t0
        ts_ms = max(int(t * 1000), self.last_ms + 1)  # MediaPipe needs strictly increasing timestamps
        self.last_ms = ts_ms
        t1 = time.perf_counter()
        rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        if self._hand_res is None or self.i % self.hand_every == 0:
            self._hand_res = self.hands.detect_for_video(img, ts_ms)
        hand_res = self._hand_res
        t2 = time.perf_counter()
        if self.pose is not None and self.i % self.pose_every == 0:
            self._pose_res = self.pose.detect_for_video(img, ts_ms)
        pose_res = self._pose_res
        t3 = time.perf_counter()
        # ms per stage, for tools/report numbers (camera wait = time blocked in cap.read)
        self.timing = {"camera_read": 1000 * (t1 - t_cam), "hand_model": 1000 * (t2 - t1),
                       "pose_model": 1000 * (t3 - t2)}
        h, w = bgr.shape[:2]
        frame = from_mediapipe(t, w, h, hand_res, pose_res, i=self.i)
        self.i += 1
        return bgr, frame

    def info(self) -> dict:
        cv2 = self.cv2
        return {"index": self.camera, "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": int(self.cap.get(cv2.CAP_PROP_FPS) or 0)}

    def close(self) -> None:
        for x in ("hands", "pose"):
            obj = getattr(self, x, None)
            if obj is not None:
                obj.close()
                setattr(self, x, None)
        cap = getattr(self, "cap", None)
        if cap is not None:
            cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RawFileCapture:
    """Replays a raw recording with the Capture interface. read() returns (None image, frame)."""

    def __init__(self, path, realtime: bool = True, loop: bool = False):
        self.frames: List[RawFrame] = list(iter_raw(path))
        if not self.frames:
            raise ValueError(f"{path} has no frames")
        self.realtime, self.loop = realtime, loop
        self._it: Iterator[RawFrame] = iter(self.frames)
        self._start = time.perf_counter()
        self._t_base = 0.0
        self._t0 = self.frames[0].t
        self.camera = str(path)

    def read(self):
        fr = next(self._it, None)
        if fr is None:
            if not self.loop:
                return None, None
            self._t_base += self.frames[-1].t - self._t0 + 1 / 30
            self._it = iter(self.frames)
            fr = next(self._it)
        t = self._t_base + fr.t - self._t0
        if self.realtime:
            wait = self._start + t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        out = RawFrame(t=t, img_w=fr.img_w, img_h=fr.img_h, hands=fr.hands, pose=fr.pose, i=fr.i, tag=fr.tag)
        return None, out

    def info(self) -> dict:
        f = self.frames[0]
        return {"index": self.camera, "width": f.img_w, "height": f.img_h}

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------- drawing

def blank_image(w: int = 640, h: int = 480):
    import numpy as np
    return np.full((h, w, 3), 40, dtype=np.uint8)


def draw_landmarks(img, frame: RawFrame, paddle_hand: Optional[int] = None, left_handed: bool = False):
    """Hands (paddle hand in green, others grey) and the upper body, drawn on a BGR image (not mirrored)."""
    import cv2
    h, w = img.shape[:2]

    def px(p):
        return int(p.x * w), int(p.y * h)
    if frame.pose is not None:
        arm = (12, 14, 16) if not left_handed else (11, 13, 15)
        for a, b in BODY_CONNECTIONS:
            pa, pb = frame.pose.img[a], frame.pose.img[b]
            if min(pa.visibility, pb.visibility) < 0.5:
                continue
            col = (255, 160, 40) if a in arm and b in arm else (150, 150, 150)
            cv2.line(img, px(pa), px(pb), col, 3 if col != (150, 150, 150) else 1)
    for k, hand in enumerate(frame.hands):
        col = (60, 220, 60) if k == paddle_hand else (140, 140, 140)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, px(hand.img[a]), px(hand.img[b]), col, 1)
        for p in hand.img:
            cv2.circle(img, px(p), 2, col, -1)
    return img


def put_lines(img, lines, org=(10, 24), scale: float = 0.55, color=(255, 255, 255), step: int = 0):
    """Text on a dark box so it reads on any background."""
    import cv2
    x, y = org
    step = step or int(40 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for line in lines:
        if line:
            (tw, th), base = cv2.getTextSize(line, font, scale, 1)
            x0, y0, x1, y1 = max(0, x - 3), max(0, y - th - 4), min(img.shape[1], x + tw + 3), min(img.shape[0], y + base + 2)
            roi = img[y0:y1, x0:x1]
            roi[:] = (roi * 0.35).astype(roi.dtype)
            cv2.putText(img, line, (x, y), font, scale, color, 1, cv2.LINE_AA)
        y += step
    return img


def draw_minimap(img, pos, origin=None, size: int = 150, trail=None):
    """Top view (x, z) and front view (x, y) of the table with the paddle, for checking a calibration."""
    import cv2
    from pong3d.protocol import TABLE_HEIGHT, TABLE_LENGTH, TABLE_WIDTH
    h, w = img.shape[:2]
    ox, oy = origin or (w - 2 * size - 20, h - size - 10)
    # top view: x in [-1.4, 1.4], z in [-2.8, 0.2]
    def top(p):
        return (int(ox + (p[0] + 1.4) / 2.8 * size), int(oy + size - (p[2] + 2.8) / 3.0 * size))
    # front view: x in [-1.4, 1.4], y in [0.2, 2.4]
    fx = ox + size + 10
    def front(p):
        return (int(fx + (p[0] + 1.4) / 2.8 * size), int(oy + size - (p[1] - 0.2) / 2.2 * size))
    for x0, y0 in ((ox, oy), (fx, oy)):
        cv2.rectangle(img, (x0, oy), (x0 + size, oy + size), (30, 30, 30), -1)
    hw, hl = TABLE_WIDTH / 2, TABLE_LENGTH / 2
    cv2.rectangle(img, top((-hw, 0, -hl)), top((hw, 0, 0.2)), (120, 70, 20), -1)
    cv2.line(img, front((-hw, TABLE_HEIGHT, 0)), front((hw, TABLE_HEIGHT, 0)), (200, 120, 40), 3)
    for p in (trail or []):
        cv2.circle(img, top(p), 1, (180, 180, 180), -1)
        cv2.circle(img, front(p), 1, (180, 180, 180), -1)
    if pos is not None:
        cv2.circle(img, top(pos), 5, (60, 60, 230), -1)
        cv2.circle(img, front(pos), 5, (60, 60, 230), -1)
    put_lines(img, ["top"], (ox + 4, oy + 14), 0.4)
    put_lines(img, ["front"], (fx + 4, oy + 14), 0.4)
    return img
