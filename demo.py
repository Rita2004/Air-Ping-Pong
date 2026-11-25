"""One-command demo: opens the 3D view and drives it with your webcam (or with recorded swings).

    python demo.py               # webcam: hold your hand still 1 s, then move it
    python demo.py --no-camera   # no webcam: the 3D view plays recorded forehands, backhands and smashes

With the webcam, two windows open:
  * "hand_sender": the camera picture with your hand and arm drawn on it
  * the 3D view: the table, and the paddle and arm following your hand
At the start, hold your paddle hand still in front of you at waist height for
1 second: that spot becomes the ready position. Press R in the camera window
to set it again, F to switch the smoothing filter on and off, Q to quit.

No calibration is needed. If calib/calibration.json exists (from
tools.calibrate) it is used instead, which is more accurate.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PORT = 5005


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-camera", action="store_true", help="play the recorded mock swings instead")
    ap.add_argument("--camera", type=int, default=0, help="webcam number (try 1 if 0 is the wrong one)")
    ap.add_argument("--left-handed", action="store_true")
    a = ap.parse_args(argv)

    if a.no_camera:
        print("playing recorded swings in the 3D view (close the window to quit)")
        return subprocess.call([sys.executable, "-m", "game3d.viewer", "--source", "recordings/mock_swings.jsonl"])

    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
    except ImportError as e:
        print(f"missing package ({e.name}). Run:  python -m pip install -r requirements.txt")
        print("or try without a webcam:  python demo.py --no-camera")
        return 1

    models = [Path("models/hand_landmarker.task"), Path("models/pose_landmarker_lite.task")]
    if not all(m.exists() for m in models):
        print("downloading the MediaPipe models (once)...")
        from tools.download_models import main as download
        download([])

    viewer = subprocess.Popen([sys.executable, "-m", "game3d.viewer", "--source", f"udp:{PORT}"])
    time.sleep(1.0)
    try:
        from perception.hand_sender import main as sender
        args = ["--show", "--camera", str(a.camera), "--to", f"127.0.0.1:{PORT}"]
        if a.left_handed:
            args.append("--left-handed")
        rc = sender(args)
        if rc:
            print("could not start the webcam. Try another one with --camera 1, "
                  "or run without a webcam:  python demo.py --no-camera")
        return rc
    finally:
        viewer.terminate()


if __name__ == "__main__":
    sys.exit(main())
