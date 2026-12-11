"""Calibrate the hand -> paddle mapping for one player and one camera placement.

    python -m tools.calibrate                      # right-handed, camera 0
    python -m tools.calibrate --left-handed --camera 1
    python -m tools.calibrate --auto               # countdown instead of pressing SPACE
    python -m tools.calibrate --from-raw calib/calib_raw.jsonl.gz   # recompute offline

You show 7 poses (ready, far left, far right, low, high, back, forward) with
the paddle hand; each is held for about 1.5 s. The tool takes the median hand
position of each pose, fits the mapping (perception.mapping) and shows a live
check: the paddle dot on a top view and a front view of the table. Press S
to save to calib/calibration.json (hand_sender loads it automatically).

Redo it whenever the camera moves or another person plays.

Keys: SPACE capture the pose, BACKSPACE redo the previous pose, S save,
R restart, Q / Esc quit.
"""
import argparse
import statistics
import sys
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

from perception.mapping import (DEFAULT_CALIB_PATH, GAME_READY, POSES, WRIST_TO_BLADE, Calibration,
                                CalibrationError, fit_calibration, hand_features, paddle_orientation,
                                pose_arm_world, select_hand)
from perception.raw import RawFrame, RawWriter, iter_raw
from pong3d.protocol import v_add, v_len, v_scale, v_sub

SETTLE_S = 0.4     # ignore the first frames after SPACE (the hand is still moving)
HOLD_S = 1.5       # then collect this long
MIN_FRAMES = 15
MAX_SHOULDER_OFFSET = 0.55   # meters, wrist -> shoulder distance is at most an arm length


def _median3(vs) -> Tuple[float, float, float]:
    return tuple(statistics.median(v[i] for v in vs) for i in range(3))  # type: ignore[return-value]


def summarize_pose(frames: List[RawFrame], left_handed: bool) -> dict:
    """Median features of one held pose. Raises CalibrationError if the hand was not seen enough."""
    feats, ups, shoulders, wrists = [], [], [], []
    for fr in frames:
        k = select_hand(fr, left_handed)
        if k is None:
            continue
        hand = fr.hands[k]
        f = hand_features(hand, fr.aspect)
        if not f.ok:
            continue
        feats.append(f.as_tuple())
        if hand.world is not None:
            _, up = paddle_orientation(hand.world, left_handed)
            if up is not None:
                ups.append(up)
        arm = pose_arm_world(fr, left_handed)
        if arm is not None:
            shoulders.append(arm[0])
            wrists.append(arm[2])
    if len(feats) < MIN_FRAMES:
        raise CalibrationError(f"hand seen in only {len(feats)} of {len(frames)} frames "
                               f"(need {MIN_FRAMES}); keep the palm toward the camera and retry")
    spread = max(statistics.pstdev(f[i] for f in feats) for i in range(3))
    return {"features": _median3(feats), "spread": spread, "n": len(feats),
            "up": _median3(ups) if ups else None,
            "shoulder": _median3(shoulders) if shoulders else None,
            "wrist": _median3(wrists) if wrists else None}


def build_calibration(pose_frames: Dict[str, List[RawFrame]], handedness: str = "right",
                      camera: Optional[dict] = None) -> Tuple[Calibration, Dict[str, dict]]:
    left = handedness == "left"
    summaries = {name: summarize_pose(pose_frames[name], left) for name, _ in POSES if name in pose_frames}
    samples = {k: v["features"] for k, v in summaries.items()}
    ready = summaries.get("ready", {})
    shoulder_rest = None
    if ready.get("shoulder") and ready.get("wrist"):
        # same wrist -> shoulder offset as the real body, from the game's ready wrist
        side = -1.0 if left else 1.0
        up = ready.get("up") or (0.35 * side, 0.9, 0.05)
        ready_game = (side * GAME_READY[0], GAME_READY[1], GAME_READY[2])
        wrist_game = v_sub(ready_game, v_scale(up, WRIST_TO_BLADE))
        off = v_sub(ready["shoulder"], ready["wrist"])
        if v_len(off) > MAX_SHOULDER_OFFSET:
            off = v_scale(off, MAX_SHOULDER_OFFSET / v_len(off))
        shoulder_rest = tuple(round(c, 4) for c in v_add(wrist_game, off))
    calib = fit_calibration(samples, handedness, shoulder_rest=shoulder_rest,
                            shoulder_world_ready=ready.get("shoulder"), camera=camera)
    return calib, summaries


def from_raw(path: str, handedness: str, out: str) -> int:
    """Recompute a calibration from a raw file whose frames are tagged with pose names."""
    by_pose: Dict[str, List[RawFrame]] = {}
    for fr in iter_raw(path):
        if fr.tag:
            by_pose.setdefault(fr.tag, []).append(fr)
    try:
        calib, summ = build_calibration(by_pose, handedness)
    except CalibrationError as e:
        print(f"calibration failed: {e}")
        return 1
    for name, s in summ.items():
        print(f"  {name:8s} n={s['n']:3d}  X={s['features'][0]:+.3f} Y={s['features'][1]:+.3f} "
              f"D={s['features'][2]:+.3f}  spread={s['spread'] * 1000:.0f} mm")
    print(calib.describe())
    calib.save(out)
    print(f"saved {out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--out", default=DEFAULT_CALIB_PATH)
    ap.add_argument("--auto", action="store_true", help="4 s countdown per pose instead of SPACE")
    ap.add_argument("--hand-model", default="models/hand_landmarker.task")
    ap.add_argument("--pose-model", default="models/pose_landmarker_lite.task")
    ap.add_argument("--save-raw", default="calib/calib_raw.jsonl.gz",
                    help="also save the tagged raw frames here ('' to skip), for --from-raw")
    ap.add_argument("--from-raw", help="recompute from a saved raw file, no camera")
    a = ap.parse_args(argv)
    handedness = "left" if a.left_handed else "right"
    if a.from_raw:
        return from_raw(a.from_raw, handedness, a.out)

    from perception.capture import (Capture, check_models, draw_landmarks, draw_minimap, put_lines)
    from perception.pipeline import Pipeline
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
    writer = RawWriter(a.save_raw) if a.save_raw else None
    pose_frames: Dict[str, List[RawFrame]] = {}
    idx = 0                    # current pose
    phase = "wait"             # wait -> settle -> hold -> (next pose) ... -> check
    phase_t = time.perf_counter()
    message, calib, pipe = "", None, None
    trail: deque = deque(maxlen=60)
    print(__doc__.split("\n\n")[2])
    try:
        while True:
            bgr, fr = cap.read()
            if bgr is None:
                print("camera read failed")
                return 1
            now = time.perf_counter()
            left = a.left_handed
            k = select_hand(fr, left)
            view = draw_landmarks(bgr.copy(), fr, k, left)
            view = cv2.flip(view, 1)   # mirrored for the player's comfort only
            lines: List[str] = []

            if phase in ("wait", "settle", "hold"):
                name, text = POSES[idx]
                lines = [f"pose {idx + 1}/{len(POSES)}", text]
                if phase == "wait":
                    if a.auto:
                        left_s = 4.0 - (now - phase_t)
                        lines.append(f"hold it... capture in {left_s:.0f}")
                        if left_s <= 0:
                            phase, phase_t = "settle", now
                    else:
                        lines.append("SPACE when in position" + ("" if k is not None else "   (no hand seen!)"))
                elif phase == "settle" and now - phase_t >= SETTLE_S:
                    phase, phase_t = "hold", now
                    pose_frames[name] = []
                elif phase == "hold":
                    fr.tag = name
                    pose_frames[name].append(fr)
                    if writer:
                        writer.write(fr)
                    frac = (now - phase_t) / HOLD_S
                    lines.append("HOLD STILL " + "#" * int(20 * frac))
                    if frac >= 1.0:
                        try:
                            s = summarize_pose(pose_frames[name], left)
                            message = (f"{name}: ok ({s['n']} frames, spread {s['spread'] * 1000:.0f} mm)")
                            print("  " + message)
                            idx += 1
                        except CalibrationError as e:
                            message = f"{name}: {e}"
                        phase, phase_t = "wait", now
                        if idx == len(POSES):
                            try:
                                calib, _ = build_calibration(pose_frames, handedness, cap.info())
                                print(calib.describe())
                                pipe = Pipeline(calib)
                                phase, message = "check", "calibrated: move around and check the dots"
                            except CalibrationError as e:
                                message = str(e)
                                print(f"calibration failed: {e}")
                                idx = 0   # redo all poses; the error says which axis was wrong
            elif phase == "check" and pipe is not None:
                out = pipe.step(fr)
                if out.tracking:
                    trail.append(out.pos)
                draw_minimap(view, out.pos if out.tracking else None, trail=list(trail))
                p = out.pos
                lines = ["CHECK: the red dot should follow your hand over the table",
                         f"paddle ({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f})  {'' if out.tracking else 'LOST'}",
                         "S save   R restart   Q quit"]
            put_lines(view, lines)
            if message:
                put_lines(view, [message], (10, view.shape[0] - 12), 0.5, (120, 230, 255))
            cv2.imshow("calibrate", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("quit without saving")
                return 0
            if key == ord(" ") and phase == "wait":
                phase, phase_t, message = "settle", now, ""
            elif key == 8 and phase == "wait" and idx > 0:   # backspace
                idx -= 1
                message = f"redo {POSES[idx][0]}"
            elif key == ord("r"):
                idx, phase, phase_t, calib, pipe, message = 0, "wait", now, None, None, "restarted"
                pose_frames.clear()
                trail.clear()
            elif key == ord("s") and phase == "check" and calib is not None:
                calib.save(a.out)
                print(f"saved {a.out}")
                return 0
    finally:
        cap.close()
        if writer:
            writer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
