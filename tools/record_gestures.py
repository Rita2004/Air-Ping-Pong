"""Record the gesture dataset: raw hand + body landmarks, with one label per stroke.

    python -m tools.record_gestures --player alice
    python -m tools.record_gestures --player alice --plan "forehand:10,backhand:10,smash:10,none:30" --shuffle
    python -m tools.record_gestures --player bob --left-handed --no-video

Why a new tool: tools.record saves PlayerState (already mapped, filtered,
no hand landmarks). The classifier needs what MediaPipe saw, so this tool
saves RawFrames (perception.raw) plus labels.

How a session goes. The screen prompts one stroke at a time:
  1. "FOREHAND 3/10 - get ready"   stand in the ready position (1.2 to 2 s, random)
  2. "FOREHAND!"                    swing once, naturally (1.6 s window)
  3. "back to ready"                (0.6 s)
After each prompt the tool finds the swing in the window (speed peak of the
wrist) and stores its start, peak and end. No swing found -> the prompt is
repeated. "none" items are free-movement passages: move around, wave,
scratch your head, step, fake small moves, but do NOT swing.

Aim: about 50 of each stroke and several minutes of "none" in total, spread
over several sessions (and, ideally, several people and lighting conditions).
The default plan (10 of each + 30 s none, about 3 minutes) is one session;
run it 5 times.

Keys: SPACE pause/resume, X discard the last stroke (it is asked again),
Q / Esc stop and save.

Output: data/gestures/<player>_<date>_<time>/
  frames.jsonl.gz   every frame (perception.raw.RawFrame), tag = phase
  labels.json       {"strokes": [...], "none": [...]}  (rewritten after each prompt)
  meta.json         player, handedness, camera, plan, calibration copy
  video.mp4         the camera image (frame k of the video = frame i=k), for review
Check and export with tools.gesture_data.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

from perception.gesture_features import detect_stroke, motion_point
from perception.raw import RawWriter

STROKES = ("forehand", "backhand", "smash")
READY_S = (1.2, 2.0)
GO_S = 1.6
BACK_S = 0.6
COLORS = {"forehand": (40, 160, 255), "backhand": (255, 180, 40), "smash": (60, 60, 255), "none": (200, 200, 200)}


def parse_plan(text: str) -> List[Tuple[str, float]]:
    """'forehand:10,backhand:10,smash:10,none:30' -> [(label, count or seconds), ...]."""
    items = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"plan item '{part}' must look like label:count (or none:seconds)")
        label, n = part.split(":", 1)
        label = label.strip().lower()
        if label not in STROKES + ("none",):
            raise ValueError(f"unknown label '{label}', use {', '.join(STROKES)} or none")
        value = float(n.strip().rstrip("s"))
        if value <= 0:
            raise ValueError(f"'{part}': count must be positive")
        items.append((label, value))
    if not items:
        raise ValueError("empty plan")
    return items


def expand_plan(items: List[Tuple[str, float]], shuffle: bool, rng: random.Random) -> List[Tuple[str, float]]:
    """One entry per prompt: (stroke, 0) or ('none', seconds)."""
    trials: List[Tuple[str, float]] = []
    for label, n in items:
        trials += [(label, n)] if label == "none" else [(label, 0.0)] * int(n)
    if shuffle:
        rng.shuffle(trials)
    return trials


class Session:
    def __init__(self, root: Path, meta: dict):
        self.dir = root
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = meta
        self.strokes: List[dict] = []
        self.none: List[dict] = []
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def save_labels(self) -> None:
        tmp = self.dir / "labels.json.tmp"
        tmp.write_text(json.dumps({"strokes": self.strokes, "none": self.none}, indent=1), encoding="utf-8")
        tmp.replace(self.dir / "labels.json")

    def counts(self) -> dict:
        c = {s: 0 for s in STROKES}
        for s in self.strokes:
            if s["ok"]:
                c[s["label"]] += 1
        c["none_s"] = round(sum(n["t_end"] - n["t_start"] for n in self.none), 1)
        return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", required=True, help="name or id of the person recorded")
    ap.add_argument("--plan", default="forehand:10,backhand:10,smash:10,none:30")
    ap.add_argument("--shuffle", action="store_true", help="random prompt order (better data, harder)")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--out-dir", default="data/gestures")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--hand-model", default="models/hand_landmarker.task")
    ap.add_argument("--pose-model", default="models/pose_landmarker_lite.task")
    ap.add_argument("--calib", default="calib/calibration.json", help="copied into meta.json if present")
    ap.add_argument("--note", default="", help="free text stored in meta.json (lighting, clothes...)")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    try:
        trials = expand_plan(parse_plan(a.plan), a.shuffle, random.Random(a.seed))
    except ValueError as e:
        ap.error(str(e))

    from perception.capture import Capture, check_models, draw_landmarks, put_lines
    from perception.mapping import select_hand
    import cv2

    err = check_models(a.hand_model, a.pose_model)
    if err:
        print(err)
        return 1
    try:
        cap = Capture(a.camera, a.hand_model, a.pose_model, a.width, a.height)
    except RuntimeError as e:
        print(e)
        return 1
    left = a.left_handed
    name = f"{a.player}_{time.strftime('%Y%m%d_%H%M%S')}"
    calib = None
    if a.calib and Path(a.calib).exists():
        calib = json.loads(Path(a.calib).read_text(encoding="utf-8"))
    sess = Session(Path(a.out_dir) / name, {
        "player": a.player, "handedness": "left" if left else "right", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera": cap.info(), "plan": a.plan, "shuffle": a.shuffle, "models": [a.hand_model, a.pose_model],
        "timing_s": {"ready": READY_S, "go": GO_S, "back": BACK_S}, "note": a.note, "calibration": calib,
        "format": 1})
    writer = RawWriter(sess.dir / "frames.jsonl.gz")
    video = None
    rng = random.Random(a.seed)
    print(f"recording session {sess.dir}  ({len(trials)} prompts). Q to stop.")

    queue = list(trials)
    totals = {s: sum(1 for t, _ in trials if t == s) for s in STROKES}
    phase, phase_t, phase_len = "ready", None, rng.uniform(*READY_S)
    paused = False
    recent: List[Tuple[float, Optional[tuple]]] = []   # (t, motion point) for stroke detection
    go_t = 0.0
    message = ""
    try:
        while queue:
            bgr, fr = cap.read()
            if bgr is None:
                print("camera read failed")
                break
            now = fr.t
            if phase_t is None:
                phase_t = now
            label, dur = queue[0]
            if video is None and not a.no_video:
                h, w = bgr.shape[:2]
                video = cv2.VideoWriter(str(sess.dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))

            if not paused:
                fr.tag = phase if label != "none" else ("none" if phase == "go" else phase)
                fr.i = writer.n
                writer.write(fr)
                if video is not None:
                    video.write(bgr)
                recent.append((now, motion_point(fr, left)))
                recent = [x for x in recent if now - x[0] < 6.0]

                if now - phase_t >= phase_len:
                    if phase == "ready":
                        phase, phase_t = "go", now
                        phase_len = dur if label == "none" else GO_S
                        go_t = now
                    elif phase == "go" and label == "none":
                        sess.none.append({"id": len(sess.none), "t_start": round(go_t, 3), "t_end": round(now, 3)})
                        sess.save_labels()
                        queue.pop(0)
                        message = f"none: {dur:.0f} s recorded"
                        phase, phase_t, phase_len = "ready", now, rng.uniform(*READY_S)
                    elif phase == "go":
                        phase, phase_t, phase_len = "back", now, BACK_S
                    elif phase == "back":
                        det = detect_stroke(recent, go_t - 0.2, now)
                        n_done = sess.counts()[label]
                        stroke = {"id": len(sess.strokes), "label": label, "t_cue": round(go_t, 3),
                                  "t_window_end": round(now, 3), **det}
                        sess.strokes.append(stroke)
                        sess.save_labels()
                        if det["ok"]:
                            queue.pop(0)
                            message = f"{label} {n_done + 1} ok (peak {det['peak_speed']:.1f} m/s)"
                        else:
                            message = f"{label}: {det['reason']} -> again"
                        phase, phase_t, phase_len = "ready", now, rng.uniform(*READY_S)

            # ---- screen
            k = select_hand(fr, left)
            view = cv2.flip(draw_landmarks(bgr.copy(), fr, k, left), 1)
            c = sess.counts()
            put_lines(view, ["  ".join(f"{s} {c[s]}/{totals[s]}" for s in STROKES) + f"  none {c['none_s']:.0f}s",
                             f"session {name}"], scale=0.5)
            h, w = view.shape[:2]
            if paused:
                big, col = "PAUSED (SPACE)", (200, 200, 200)
            elif phase == "ready":
                big, col = (f"{label.upper()} - get ready" if label != "none" else "NONE - get ready"), (220, 220, 220)
            elif phase == "go" and label == "none":
                big, col = f"NO STROKE: move freely {dur - (now - phase_t):3.0f}s", COLORS["none"]
            elif phase == "go":
                big, col = f"{label.upper()}!", COLORS[label]
            else:
                big, col = "back to ready", (180, 180, 180)
            put_lines(view, [big], (20, h // 2), 1.1, col)
            if k is None:
                put_lines(view, ["paddle hand not seen"], (20, h // 2 + 40), 0.6, (80, 80, 255))
            if message:
                put_lines(view, [message, "SPACE pause   X discard last stroke   Q stop"], (10, h - 34), 0.5,
                          (120, 230, 255))
            cv2.imshow("record_gestures", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                # the current prompt restarts after a pause (a cut "none" passage is not labelled)
                phase, phase_t, phase_len = "ready", now, rng.uniform(*READY_S)
            if key == ord("x"):
                last = next((s for s in reversed(sess.strokes) if s["ok"]), None)
                if last is not None:
                    last["ok"], last["reason"] = False, "discarded by user"
                    sess.save_labels()
                    queue.insert(0 if phase == "ready" else 1, (last["label"], 0.0))
                    message = f"discarded {last['label']} #{last['id']}, it will be asked again"
    except KeyboardInterrupt:
        pass
    finally:
        cap.close()
        writer.close()
        if video is not None:
            video.release()
        cv2.destroyAllWindows()
        sess.save_labels()
    c = sess.counts()
    print(f"saved {writer.n} frames to {sess.dir}")
    print("  " + "  ".join(f"{s}: {c[s]}" for s in STROKES) + f"  none: {c['none_s']} s")
    print("check it:  python -m tools.gesture_data summary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
