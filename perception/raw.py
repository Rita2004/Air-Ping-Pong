"""Raw perception frames: what MediaPipe saw, before any mapping or filtering.

PlayerState (pong3d.protocol) is the *processed* output sent to the game.
RawFrame is the *input* of that processing: the 21 hand landmarks and the 33
body landmarks, exactly as MediaPipe returned them. We save RawFrames because:

  * the gesture classifier must be trained on raw landmarks (tools.record_gestures);
  * the whole pipeline can be replayed offline from a raw file, without a webcam
    (hand_sender --raw, tools.jitter), so filters and calibration can be
    compared on exactly the same input.

File format: .jsonl or .jsonl.gz, one RawFrame per line (to_dict below).
Landmark lists are flat arrays to keep lines short:
  hand.img   21 x (x, y, z)   normalized image coords (x by width, y by height)
  hand.world 21 x (x, y, z)   meters, origin at the hand center, camera axes
  pose.img   33 x (x, y, z, visibility)
  pose.world 33 x (x, y, z, visibility)   meters, origin between the hips
Camera axes (MediaPipe): x to the image right, y down, z away from the camera.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

N_HAND = 21
N_POSE = 33

# Pose landmark indices (MediaPipe PoseLandmark). The person's left/right.
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP = 23, 24


class Pt:
    """A landmark with attribute access, like MediaPipe's, cheap to build."""
    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 1.0):
        self.x, self.y, self.z, self.visibility = x, y, z, visibility

    def __repr__(self) -> str:
        return f"Pt({self.x:.4f}, {self.y:.4f}, {self.z:.4f}, v={self.visibility:.2f})"


def _flat(pts, n: int, vis: bool) -> List[float]:
    out: List[float] = []
    for p in pts:
        out += [round(float(p.x), 5), round(float(p.y), 5), round(float(p.z), 5)]
        if vis:
            v = getattr(p, "visibility", None)
            out.append(round(float(v if v is not None else 1.0), 3))
    if len(out) != n * (4 if vis else 3):
        raise ValueError(f"expected {n} landmarks, got {len(out) // (4 if vis else 3)}")
    return out


def _unflat(xs: Sequence[float], vis: bool) -> List[Pt]:
    k = 4 if vis else 3
    return [Pt(xs[i], xs[i + 1], xs[i + 2], xs[i + 3] if vis else 1.0) for i in range(0, len(xs), k)]


@dataclass
class RawHand:
    img: List[Pt]                 # 21 normalized landmarks
    world: Optional[List[Pt]]     # 21 metric landmarks, or None
    label: str = ""               # MediaPipe handedness label ("Left"/"Right", see capture.py)
    score: float = 0.0

    def to_dict(self) -> dict:
        d = {"img": _flat(self.img, N_HAND, False), "label": self.label, "score": round(self.score, 3)}
        if self.world is not None:
            d["world"] = _flat(self.world, N_HAND, False)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RawHand":
        return cls(_unflat(d["img"], False), _unflat(d["world"], False) if "world" in d else None,
                   d.get("label", ""), float(d.get("score", 0.0)))


@dataclass
class RawPose:
    img: List[Pt]                 # 33 normalized landmarks with visibility
    world: Optional[List[Pt]]     # 33 metric landmarks with visibility

    def to_dict(self) -> dict:
        d = {"img": _flat(self.img, N_POSE, True)}
        if self.world is not None:
            d["world"] = _flat(self.world, N_POSE, True)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RawPose":
        return cls(_unflat(d["img"], True), _unflat(d["world"], True) if "world" in d else None)


@dataclass
class RawFrame:
    t: float                      # seconds since capture start (monotonic)
    img_w: int
    img_h: int
    hands: List[RawHand] = field(default_factory=list)
    pose: Optional[RawPose] = None
    i: int = 0                    # frame index
    tag: str = ""                 # free text (tools.jitter phase, recording phase...)

    @property
    def aspect(self) -> float:
        return self.img_w / float(self.img_h)

    def to_dict(self) -> dict:
        d = {"i": self.i, "t": round(self.t, 4), "w": self.img_w, "h": self.img_h,
             "hands": [h.to_dict() for h in self.hands]}
        if self.pose is not None:
            d["pose"] = self.pose.to_dict()
        if self.tag:
            d["tag"] = self.tag
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict) -> "RawFrame":
        return cls(t=float(d["t"]), img_w=int(d["w"]), img_h=int(d["h"]),
                   hands=[RawHand.from_dict(h) for h in d.get("hands", [])],
                   pose=RawPose.from_dict(d["pose"]) if d.get("pose") else None,
                   i=int(d.get("i", 0)), tag=d.get("tag", ""))


# ------------------------------------------------------------------- files

def _open(path, mode: str):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8", newline="\n")
    return open(path, mode, encoding="utf-8", newline="\n")


class RawWriter:
    """Append RawFrames to a .jsonl or .jsonl.gz file."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self._f = _open(path, "w")
        self.n = 0

    def write(self, frame: RawFrame) -> None:
        self._f.write(frame.to_json() + "\n")
        self.n += 1

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_raw(path) -> Iterator[RawFrame]:
    """Read a raw file. A directory means <dir>/frames.jsonl.gz (a record_gestures session)."""
    p = Path(path)
    if p.is_dir():
        p = next((p / n for n in ("frames.jsonl.gz", "frames.jsonl") if (p / n).exists()), p / "frames.jsonl.gz")
    with _open(p, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                yield RawFrame.from_dict(json.loads(line))


def load_raw(path) -> List[RawFrame]:
    return list(iter_raw(path))


def save_raw(frames: Iterable[RawFrame], path) -> int:
    with RawWriter(path) as w:
        for fr in frames:
            w.write(fr)
        return w.n


def from_mediapipe(t: float, img_w: int, img_h: int, hand_result, pose_result, i: int = 0) -> RawFrame:
    """Build a RawFrame from MediaPipe HandLandmarkerResult / PoseLandmarkerResult (either may be None)."""
    hands: List[RawHand] = []
    if hand_result is not None:
        for k, lms in enumerate(hand_result.hand_landmarks or []):
            world = None
            if hand_result.hand_world_landmarks and k < len(hand_result.hand_world_landmarks):
                world = [Pt(p.x, p.y, p.z) for p in hand_result.hand_world_landmarks[k]]
            label, score = "", 0.0
            if hand_result.handedness and k < len(hand_result.handedness) and hand_result.handedness[k]:
                c = hand_result.handedness[k][0]
                label, score = c.category_name or "", float(c.score or 0.0)
            hands.append(RawHand([Pt(p.x, p.y, p.z) for p in lms], world, label, score))
    pose = None
    if pose_result is not None and pose_result.pose_landmarks:
        def pts(lms):
            return [Pt(p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0) for p in lms]
        world = pose_result.pose_world_landmarks[0] if pose_result.pose_world_landmarks else None
        pose = RawPose(pts(pose_result.pose_landmarks[0]), pts(world) if world else None)
    return RawFrame(t=t, img_w=img_w, img_h=img_h, hands=hands, pose=pose, i=i)


def as_tuple(p) -> Tuple[float, float, float]:
    return (p.x, p.y, p.z)
