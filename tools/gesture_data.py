"""Check, review and export the gesture dataset recorded by tools.record_gestures.

    python -m tools.gesture_data summary                       # all sessions in data/gestures
    python -m tools.gesture_data summary data/gestures/alice_20261124_150000
    python -m tools.gesture_data review data/gestures/alice_20261124_150000   # video + labels
    python -m tools.gesture_data export --out data/gestures/dataset.npz

Per-frame labels (frame_labels):
  forehand / backhand / smash   inside a detected stroke [t_start, t_end]
  none                          inside a "none" passage, or in a "ready" phase
                                at least MARGIN_S away from any stroke
  ignored (-1)                  everything else: the rest of a prompt window,
                                discarded strokes, pauses, the edges around strokes

export writes a .npz with:
  X        (n_frames, n_features) float32, perception.gesture_features.frame_features
  y        (n_frames,) int8, index into LABELS, -1 = ignore
  t        (n_frames,) frame times;   session (n_frames,) session index
  stroke   (n_frames,) stroke id inside the session, -1 outside strokes
  W_X, W_y windows of --window frames ending --after frames past each stroke's
           start (what an online classifier sees when it must fire), plus as
           many "none" windows sampled from none frames
  feature_names, labels, sessions
Requires numpy (installed with mediapipe).
"""
import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from perception.gesture_features import FEATURE_NAMES, frame_features
from perception.mapping import select_hand
from perception.raw import RawFrame, load_raw

LABELS = ("none", "forehand", "backhand", "smash")
LABEL_INDEX = {n: i for i, n in enumerate(LABELS)}
MARGIN_S = 0.3
DEFAULT_ROOT = "data/gestures"


@dataclass
class GestureSession:
    path: Path
    meta: dict
    frames: List[RawFrame]
    strokes: List[dict]
    none: List[dict]
    labels: List[Optional[str]] = field(default_factory=list)

    @property
    def left_handed(self) -> bool:
        return self.meta.get("handedness") == "left"

    @property
    def name(self) -> str:
        return self.path.name


def load_session(path) -> GestureSession:
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8")) if (p / "meta.json").exists() else {}
    lab = json.loads((p / "labels.json").read_text(encoding="utf-8")) if (p / "labels.json").exists() else {}
    s = GestureSession(p, meta, load_raw(p), lab.get("strokes", []), lab.get("none", []))
    s.labels = frame_labels(s)
    return s


def _is_synthetic(d: Path) -> bool:
    try:
        return bool(json.loads((d / "meta.json").read_text(encoding="utf-8")).get("synthetic"))
    except (OSError, ValueError):
        return False


def find_sessions(root, include_synthetic: bool = False) -> List[Path]:
    """A session folder, or every session folder under root (synthetic ones skipped by default)."""
    root = Path(root)
    if (root / "labels.json").exists():
        return [root]
    if not root.exists():
        return []
    return sorted(d for d in root.iterdir() if d.is_dir() and (d / "labels.json").exists()
                  and (include_synthetic or not _is_synthetic(d)))


def frame_labels(s: GestureSession, margin: float = MARGIN_S) -> List[Optional[str]]:
    good = [st for st in s.strokes if st.get("ok")]
    # windows to keep out of "none": every prompt window (good or not) plus margins
    blocked = [(st.get("t_cue", st.get("t_start", 0)) - 0.2 - margin,
                max(st.get("t_window_end", 0), st.get("t_end", 0)) + margin) for st in s.strokes]
    out: List[Optional[str]] = []
    for fr in s.frames:
        t = fr.t
        lab = None
        for st in good:
            if st["t_start"] <= t <= st["t_end"]:
                lab = st["label"]
                break
        if lab is None:
            if any(n["t_start"] <= t <= n["t_end"] for n in s.none):
                lab = "none"
            elif fr.tag == "ready" and not any(a <= t <= b for a, b in blocked):
                lab = "none"
        out.append(lab)
    return out


def session_stats(s: GestureSession) -> dict:
    left = s.left_handed
    st: Dict[str, object] = {}
    for lab in LABELS[1:]:
        ok = [x for x in s.strokes if x["label"] == lab and x.get("ok")]
        st[lab] = len(ok)
        st[lab + "_speed"] = sum(x["peak_speed"] for x in ok) / len(ok) if ok else 0.0
        st[lab + "_dur"] = sum(x["t_end"] - x["t_start"] for x in ok) / len(ok) if ok else 0.0
    st["rejected"] = sum(1 for x in s.strokes if not x.get("ok"))
    st["none_s"] = sum(n["t_end"] - n["t_start"] for n in s.none)
    in_stroke = [fr for fr, lab in zip(s.frames, s.labels) if lab in LABELS[1:]]
    st["hand_in_strokes"] = (sum(1 for fr in in_stroke if select_hand(fr, left) is not None) / len(in_stroke)
                             if in_stroke else 0.0)
    st["pose_in_strokes"] = (sum(1 for fr in in_stroke if fr.pose is not None) / len(in_stroke)
                             if in_stroke else 0.0)
    st["frames"] = len(s.frames)
    st["duration_s"] = s.frames[-1].t - s.frames[0].t if s.frames else 0.0
    st["frames_by_label"] = {lab: sum(1 for x in s.labels if x == lab) for lab in LABELS}
    st["frames_ignored"] = sum(1 for x in s.labels if x is None)
    return st


def cmd_summary(a) -> int:
    paths = find_sessions(a.root, a.include_synthetic)
    if not paths:
        print(f"no sessions under {a.root} (record with: python -m tools.record_gestures --player NAME)")
        return 1
    tot = {lab: 0 for lab in LABELS[1:]}
    tot_none, tot_rej = 0.0, 0
    print(f"{'session':36s} {'hand':5s} {'fore':>5s} {'back':>5s} {'smash':>5s} {'none s':>7s} {'rej':>4s} "
          f"{'hand%':>6s} {'pose%':>6s}")
    for p in paths:
        s = load_session(p)
        st = session_stats(s)
        print(f"{s.name:36s} {s.meta.get('handedness', '?')[:5]:5s} {st['forehand']:5d} {st['backhand']:5d} "
              f"{st['smash']:5d} {st['none_s']:7.0f} {st['rejected']:4d} {100 * st['hand_in_strokes']:5.0f}% "
              f"{100 * st['pose_in_strokes']:5.0f}%")
        for lab in tot:
            tot[lab] += st[lab]
        tot_none += st["none_s"]
        tot_rej += st["rejected"]
        if a.verbose:
            print(f"    frames {st['frames']} ({st['duration_s']:.0f} s), per label {st['frames_by_label']}, "
                  f"ignored {st['frames_ignored']}")
            for lab in LABELS[1:]:
                if st[lab]:
                    print(f"    {lab:9s} mean peak {st[lab + '_speed']:.2f} m/s, mean length {st[lab + '_dur']:.2f} s")
    print(f"{'TOTAL':36s} {'':5s} {tot['forehand']:5d} {tot['backhand']:5d} {tot['smash']:5d} {tot_none:7.0f} {tot_rej:4d}")
    goal = 50
    todo = [f"{goal - n} more {lab}" for lab, n in tot.items() if n < goal]
    if tot_none < 180:
        todo.append(f"{180 - tot_none:.0f} s more none")
    print("goal reached (50 per stroke, 3 min none)" if not todo else "still to record: " + ", ".join(todo))
    return 0


def cmd_export(a) -> int:
    import numpy as np
    paths = find_sessions(a.root, a.include_synthetic)
    if not paths:
        print(f"no sessions under {a.root}")
        return 1
    rng = random.Random(a.seed)
    Xs, ys, ts, ss, sk = [], [], [], [], []
    WX, Wy, Wsess = [], [], []
    W, after = a.window, a.after
    for si, p in enumerate(paths):
        s = load_session(p)
        feats = [frame_features(fr, s.left_handed) for fr in s.frames]
        labs = [LABEL_INDEX[x] if x is not None else -1 for x in s.labels]
        times = [fr.t for fr in s.frames]
        stroke_ids = [-1] * len(s.frames)
        n_windows = 0
        for st in s.strokes:
            if not st.get("ok"):
                continue
            idx = [i for i, t in enumerate(times) if st["t_start"] <= t <= st["t_end"]]
            for i in idx:
                stroke_ids[i] = st["id"]
            if not idx:
                continue
            end = idx[0] + after
            if end - W + 1 < 0 or end >= len(feats):
                continue
            WX.append(feats[end - W + 1:end + 1])
            Wy.append(LABEL_INDEX[st["label"]])
            Wsess.append(si)
            n_windows += 1
        # as many none windows, made only of none frames
        cand = [i for i in range(W - 1, len(feats)) if all(labs[j] == 0 for j in range(i - W + 1, i + 1))]
        for i in rng.sample(cand, min(len(cand), max(n_windows, 1) * a.none_ratio)):
            WX.append(feats[i - W + 1:i + 1])
            Wy.append(0)
            Wsess.append(si)
        Xs += feats
        ys += labs
        ts += times
        ss += [si] * len(feats)
        sk += stroke_ids
        print(f"  {s.name}: {len(feats)} frames, {n_windows} stroke windows")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, X=np.asarray(Xs, np.float32), y=np.asarray(ys, np.int8), t=np.asarray(ts, np.float32),
        session=np.asarray(ss, np.int16), stroke=np.asarray(sk, np.int32),
        W_X=np.asarray(WX, np.float32).reshape(len(WX), W, len(FEATURE_NAMES)), W_y=np.asarray(Wy, np.int8),
        W_session=np.asarray(Wsess, np.int16), feature_names=np.asarray(FEATURE_NAMES),
        labels=np.asarray(LABELS), sessions=np.asarray([p.name for p in paths]))
    counts = {lab: int(sum(1 for y in Wy if y == i)) for i, lab in enumerate(LABELS)}
    print(f"wrote {out}: {len(Xs)} frames x {len(FEATURE_NAMES)} features, {len(WX)} windows of {W} frames {counts}")
    return 0


def cmd_review(a) -> int:
    import cv2
    from perception.capture import blank_image, draw_landmarks, put_lines
    s = load_session(a.session)
    video = cv2.VideoCapture(str(s.path / "video.mp4")) if (s.path / "video.mp4").exists() else None
    print("SPACE pause, X discard/restore the stroke on screen, Q quit")
    i, paused = 0, False
    delay = int(1000 / 30 / a.speed)
    img = None
    while 0 <= i < len(s.frames):
        fr = s.frames[i]
        if not paused or img is None:
            ok = False
            if video is not None:
                ok, img = video.read()
            if not ok:
                img = blank_image(fr.img_w, fr.img_h)
        view = cv2.flip(draw_landmarks(img.copy(), fr, select_hand(fr, s.left_handed), s.left_handed), 1)
        lab = s.labels[i]
        current = next((st for st in s.strokes if st.get("t_cue", 0) - 0.2 <= fr.t <= st.get("t_window_end", -1)), None)
        lines = [f"{s.name}  t={fr.t:6.2f}  frame {i}  phase {fr.tag}",
                 f"label: {lab if lab else '(ignored)'}"]
        if current:
            lines.append(f"prompt {current['label']} #{current['id']}: "
                         + ("ok" if current.get("ok") else current.get("reason", "rejected")))
        put_lines(view, lines, scale=0.6)
        cv2.imshow("review", view)
        key = cv2.waitKey(delay) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        if key == ord("x") and current is not None and "t_start" in current:
            current["ok"] = not current.get("ok")
            current["reason"] = "" if current["ok"] else "discarded in review"
            (s.path / "labels.json").write_text(json.dumps({"strokes": s.strokes, "none": s.none}, indent=1),
                                                encoding="utf-8")
            s.labels = frame_labels(s)
            print(f"stroke {current['id']} -> {'ok' if current['ok'] else 'discarded'}")
        if not paused:
            i += 1
    if video is not None:
        video.release()
    cv2.destroyAllWindows()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("summary", help="counts per session and in total")
    p.add_argument("root", nargs="?", default=DEFAULT_ROOT)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--include-synthetic", action="store_true")
    p = sub.add_parser("export", help="features + labels to a .npz for training")
    p.add_argument("root", nargs="?", default=DEFAULT_ROOT)
    p.add_argument("--out", default="data/gestures/dataset.npz")
    p.add_argument("--window", type=int, default=12, help="frames per training window")
    p.add_argument("--after", type=int, default=4, help="window ends this many frames after the stroke start")
    p.add_argument("--none-ratio", type=int, default=2, help="none windows per stroke window")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--include-synthetic", action="store_true")
    p = sub.add_parser("review", help="play a session with its labels")
    p.add_argument("session")
    p.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args(argv)
    return {"summary": cmd_summary, "export": cmd_export, "review": cmd_review}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
