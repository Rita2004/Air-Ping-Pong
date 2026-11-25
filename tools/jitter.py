"""Measure paddle tremor before and after the One-Euro filter, and the lag it adds.

    python -m tools.jitter --live                          # record ~20 s with the webcam, then measure
    python -m tools.jitter recordings/jitter_01.jsonl.gz   # measure again on a saved recording
    python -m tools.jitter recordings/jitter_01.jsonl.gz --sweep    # try several filter settings
    python -m tools.jitter --synthetic                     # demo on synthetic data (not a measurement)

The live recording has two phases, written into the raw file as frame tags:
  still  hold the paddle hand still at the ready position (8 s)
  move   swing the hand left and right, slowly then fast (8 s)

Both runs (filter off / on) replay exactly the same raw frames through
perception.pipeline, so the comparison is fair. Reported numbers:
  tremor   RMS distance to the mean position while still, mm      (lower is better)
  jitter   RMS frame-to-frame step while still, mm                 (lower is better)
  rot      mean frame-to-frame paddle rotation while still, degrees
  lag      delay of the filtered path behind the (smoothed, zero-lag) raw path while moving, ms
  peak     fastest paddle speed while moving, m/s (a filter that is too strong cuts it)
Positions are in game meters, i.e. after the calibration's amplification.
A per-frame CSV is written next to the input for plots in the report.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from perception.mapping import DEFAULT_CALIB_PATH, Calibration, load_or_default
from perception.pipeline import FilterParams, Pipeline, StepOutput
from perception.raw import RawFrame, RawWriter, load_raw, save_raw

PHASES = (("settle", 2.0, "Get into the READY position..."),
          ("still", 8.0, "STILL: hold the paddle hand as still as you can"),
          ("move", 8.0, "MOVE: swing left-right, slowly then fast"))


def _angle_deg(q1, q2) -> float:
    d = abs(sum(a * b for a, b in zip(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def run(frames: List[RawFrame], calib: Calibration, use_filter: bool,
        params: Optional[FilterParams] = None) -> List[StepOutput]:
    pipe = Pipeline(calib, use_filter=use_filter, params=params, use_arm=False)
    return [pipe.step(fr) for fr in frames]


def still_metrics(frames: List[RawFrame], outs: List[StepOutput]) -> Dict[str, float]:
    pts = [(fr.t, o.pos, o.rot) for fr, o in zip(frames, outs) if fr.tag == "still" and o.tracking]
    if len(pts) < 10:
        return {}
    n = len(pts)
    mean = tuple(sum(p[1][i] for p in pts) / n for i in range(3))
    tremor = math.sqrt(sum(sum((p[1][i] - mean[i]) ** 2 for i in range(3)) for p in pts) / n)
    axis = [math.sqrt(sum((p[1][i] - mean[i]) ** 2 for p in pts) / n) for i in range(3)]
    steps, rots = [], []
    for (t0, p0, q0), (t1, p1, q1) in zip(pts, pts[1:]):
        if t1 - t0 < 0.1:   # consecutive tracked frames only
            steps.append(sum((a - b) ** 2 for a, b in zip(p0, p1)))
            rots.append(_angle_deg(q0, q1))
    return {"frames": n, "tremor_mm": 1000 * tremor, "tremor_x_mm": 1000 * axis[0],
            "tremor_y_mm": 1000 * axis[1], "tremor_z_mm": 1000 * axis[2],
            "jitter_mm": 1000 * math.sqrt(sum(steps) / max(1, len(steps))),
            "rot_jitter_deg": sum(rots) / max(1, len(rots))}


def move_metrics(frames: List[RawFrame], outs: List[StepOutput], max_shift: int = 12) -> Dict[str, float]:
    """Lag = the frame shift that best aligns the filtered path onto the raw path."""
    seg = [(fr.t, o.raw_pos, o.pos) for fr, o in zip(frames, outs)
           if fr.tag == "move" and o.tracking and o.raw_pos is not None]
    if len(seg) < 3 * max_shift:
        return {}
    dt = (seg[-1][0] - seg[0][0]) / (len(seg) - 1)
    # reference without noise and without lag: centered 5-frame average of the raw path
    h = 2
    ref = [tuple(sum(seg[j][1][c] for j in range(i - h, i + h + 1)) / (2 * h + 1) for c in range(3))
           if h <= i < len(seg) - h else None for i in range(len(seg))]
    errs = []
    for k in range(max_shift + 1):
        e = [sum((seg[i][2][c] - ref[i - k][c]) ** 2 for c in range(3))
             for i in range(max_shift + h, len(seg) - h) if ref[i - k] is not None]
        errs.append(sum(e) / len(e))
    k = min(range(len(errs)), key=errs.__getitem__)
    frac = float(k)
    if 0 < k < max_shift:   # parabola through the 3 points around the minimum
        a, b, c = errs[k - 1], errs[k], errs[k + 1]
        den = a - 2 * b + c
        if den > 1e-12:
            frac = k + 0.5 * (a - c) / den

    def peak(idx):
        best = 0.0
        for (t0, *p0), (t1, *p1) in zip(seg, seg[1:]):
            if 0 < t1 - t0 < 0.1:
                best = max(best, math.dist(p0[idx], p1[idx]) / (t1 - t0))
        return best
    dev = math.sqrt(sum(sum((r[c] - f[c]) ** 2 for c in range(3)) for _, r, f in seg) / len(seg))
    return {"frames": len(seg), "lag_ms": 1000 * frac * dt, "raw_peak_ms": peak(0),
            "filtered_peak_ms": peak(1), "rms_dev_mm": 1000 * dev}


def evaluate(frames: List[RawFrame], calib: Calibration, params: Optional[FilterParams] = None) -> dict:
    off = run(frames, calib, False, params)
    on = run(frames, calib, True, params)
    return {"off": {"still": still_metrics(frames, off), "move": move_metrics(frames, off)},
            "on": {"still": still_metrics(frames, on), "move": move_metrics(frames, on)},
            "outs": (off, on)}


def report(res: dict, params: FilterParams) -> str:
    s0, s1 = res["off"]["still"], res["on"]["still"]
    m1 = res["on"]["move"]
    lines = [f"One-Euro position: min_cutoff={params.pos_min_cutoff} Hz, beta={params.pos_beta}; "
             f"rotation: min_cutoff={params.rot_min_cutoff} Hz, beta={params.rot_beta}", ""]
    if s0 and s1:
        def row(name, key, unit):
            a, b = s0[key], s1[key]
            gain = f"{100 * (1 - b / a):5.0f} %" if a > 1e-9 else "   -"
            return f"| {name:24s} | {a:8.2f} {unit:3s} | {b:8.2f} {unit:3s} | {gain} |"
        lines += [f"Still phase ({s1['frames']} frames)", "",
                  "| metric                   | filter OFF   | filter ON    | reduction |",
                  "|--------------------------|--------------|--------------|-----------|",
                  row("tremor (RMS to mean)", "tremor_mm", "mm"),
                  row("  x (left/right)", "tremor_x_mm", "mm"),
                  row("  y (up/down)", "tremor_y_mm", "mm"),
                  row("  z (depth)", "tremor_z_mm", "mm"),
                  row("jitter (frame to frame)", "jitter_mm", "mm"),
                  row("rotation jitter", "rot_jitter_deg", "deg"), ""]
    else:
        lines.append("no 'still' frames with a tracked hand: nothing to measure for tremor")
    if m1:
        lines += [f"Move phase ({m1['frames']} frames)",
                  f"  lag of the filtered path: {m1['lag_ms']:.0f} ms",
                  f"  peak speed: raw {m1['raw_peak_ms']:.2f} m/s, filtered {m1['filtered_peak_ms']:.2f} m/s",
                  f"  RMS gap filtered vs raw: {m1['rms_dev_mm']:.1f} mm"]
    else:
        lines.append("no 'move' frames: lag not measured")
    return "\n".join(lines)


def write_csv(path: Path, frames: List[RawFrame], off: List[StepOutput], on: List[StepOutput]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "tag", "tracking", "raw_x", "raw_y", "raw_z", "filt_x", "filt_y", "filt_z", "cutoff_hz"])
        for fr, a, b in zip(frames, off, on):
            r = a.pos if a.tracking else ("", "", "")
            p = b.pos if b.tracking else ("", "", "")
            w.writerow([f"{fr.t:.4f}", fr.tag, int(b.tracking), *r, *p, f"{b.pos_cutoff:.2f}"])


def sweep(frames: List[RawFrame], calib: Calibration) -> None:
    print("| min_cutoff | beta | tremor mm | jitter mm | lag ms | peak m/s |")
    print("|-----------:|-----:|----------:|----------:|-------:|---------:|")
    for mc in (0.3, 0.6, 1.0, 1.5, 2.5):
        for beta in (0.0, 2.0, 8.0, 20.0):
            p = FilterParams(pos_min_cutoff=mc, pos_beta=beta)
            on = run(frames, calib, True, p)
            s, m = still_metrics(frames, on), move_metrics(frames, on)
            print(f"| {mc:10.1f} | {beta:4.0f} | {s.get('tremor_mm', float('nan')):9.2f} | "
                  f"{s.get('jitter_mm', float('nan')):9.2f} | {m.get('lag_ms', float('nan')):6.0f} | "
                  f"{m.get('filtered_peak_ms', float('nan')):8.2f} |")


def record_live(a) -> Optional[str]:
    from perception.capture import Capture, check_models, draw_landmarks, put_lines
    from perception.mapping import select_hand
    import cv2
    err = check_models(a.hand_model, None if a.no_pose else a.pose_model)
    if err:
        print(err)
        return None
    out = a.out or f"recordings/jitter_{time.strftime('%Y%m%d_%H%M%S')}.jsonl.gz"
    try:
        cap = Capture(a.camera, a.hand_model, None if a.no_pose else a.pose_model)
    except RuntimeError as e:
        print(e)
        return None
    left = a.left_handed
    with RawWriter(out) as w:
        try:
            for tag, dur, text in PHASES:
                t_end = time.perf_counter() + dur
                while time.perf_counter() < t_end:
                    bgr, fr = cap.read()
                    if bgr is None:
                        print("camera read failed")
                        return None
                    if tag != "settle":
                        fr.tag = tag
                        w.write(fr)
                    view = cv2.flip(draw_landmarks(bgr.copy(), fr, select_hand(fr, left), left), 1)
                    put_lines(view, [text, f"{t_end - time.perf_counter():4.1f} s"], scale=0.65)
                    cv2.imshow("jitter", view)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        return None
        finally:
            cap.close()
            cv2.destroyAllWindows()
    print(f"recorded {w.n} frames to {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", nargs="?", help="raw recording with 'still' / 'move' tags")
    ap.add_argument("--live", action="store_true", help="record with the webcam first")
    ap.add_argument("--synthetic", action="store_true", help="demo on synthetic frames")
    ap.add_argument("--out", help="with --live: where to save the raw recording")
    ap.add_argument("--calib", default=DEFAULT_CALIB_PATH)
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--hand-model", default="models/hand_landmarker.task")
    ap.add_argument("--pose-model", default="models/pose_landmarker_lite.task")
    ap.add_argument("--no-pose", action="store_true")
    d = FilterParams()
    ap.add_argument("--min-cutoff", type=float, default=d.pos_min_cutoff)
    ap.add_argument("--beta", type=float, default=d.pos_beta)
    ap.add_argument("--sweep", action="store_true", help="table over several min_cutoff / beta values")
    a = ap.parse_args(argv)

    calib = load_or_default(a.calib, "left" if a.left_handed else None)
    if a.synthetic:
        from perception.synth import frames_from_states, still_frames
        from pong3d.mock import generate_session
        frames = still_frames(8.0, seed=1)
        moving = frames_from_states(generate_session(10.0, seed=2, noise=0.0, dropout_rate=0.0,
                                                     with_face=False), seed=2, blur_drop=0.0)
        for fr in moving:
            fr.t += 8.0 + 1 / 30
            fr.tag = "move"
        frames += moving
        path = Path("recordings/jitter_synthetic.jsonl.gz")
        save_raw(frames, path)
        print("SYNTHETIC data: these numbers only check the tool, they are not a measurement.\n")
    else:
        path_s = record_live(a) if a.live else a.raw
        if not path_s:
            if not a.live:
                ap.error("give a raw recording, --live or --synthetic")
            return 1
        path = Path(path_s)
        frames = load_raw(path)

    if a.sweep:
        sweep(frames, calib)
        return 0
    params = FilterParams(pos_min_cutoff=a.min_cutoff, pos_beta=a.beta)
    res = evaluate(frames, calib, params)
    text = report(res, params)
    print(text)
    stem = path.name.split(".")[0]
    csv_path = path.with_name(stem + "_jitter.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(csv_path, frames, *res["outs"])
    summary = {k: res[k] for k in ("off", "on")}
    summary["params"] = vars(params)
    summary["calibration"] = calib.source
    path.with_name(stem + "_jitter.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nper-frame CSV: {csv_path}\nsummary: {path.with_name(stem + '_jitter.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
