"""Write a synthetic raw session (record_gestures format) from the mock swings.

    python -m tools.synth_raw                                   # data/gestures/synthetic_demo
    python -m tools.synth_raw --duration 120 --seed 3 --out data/gestures/synthetic_2

Lets you try every Dev A tool without a webcam:
    python -m perception.hand_sender --raw data/gestures/synthetic_demo --show
    python -m tools.gesture_data summary data/gestures
    python -m tools.gesture_data export
The landmarks are generated, not filmed: never mix them into the real
training set (gesture_data skips sessions whose meta says "synthetic"
unless you pass their folder explicitly).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from perception.raw import save_raw
from perception.synth import synthetic_session


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/gestures/synthetic_demo")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--noise-px", type=float, default=0.8)
    a = ap.parse_args(argv)
    frames, strokes = synthetic_session(a.duration, a.seed, a.left_handed, a.noise_px)
    blocked = [(s["t_start"] - 0.5, s["t_end"] + 0.5) for s in strokes]
    for fr in frames:   # idle frames play the role of the "ready" phases of a real session
        fr.tag = "go" if any(lo <= fr.t <= hi for lo, hi in blocked) else "ready"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = save_raw(frames, out / "frames.jsonl.gz")
    (out / "labels.json").write_text(json.dumps({"strokes": strokes, "none": []}, indent=1), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "player": "synthetic", "handedness": "left" if a.left_handed else "right", "synthetic": True,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": a.seed, "format": 1}, indent=2), encoding="utf-8")
    counts = {}
    for s in strokes:
        counts[s["label"]] = counts.get(s["label"], 0) + 1
    print(f"wrote {n} frames and {len(strokes)} strokes {counts} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
