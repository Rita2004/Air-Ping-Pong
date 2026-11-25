"""Download the MediaPipe Tasks models into models/.

    python -m tools.download_models            # hand, pose (lite) and face
    python -m tools.download_models --pose full

MediaPipe 1.x only ships the Tasks API (mp.solutions is gone), and every task
needs its .task model file. URLs come from the MediaPipe model pages.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "hand_landmarker.task": f"{BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": f"{BASE}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
POSE = {v: f"{BASE}/pose_landmarker/pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
        for v in ("lite", "full", "heavy")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="models")
    ap.add_argument("--pose", choices=sorted(POSE), default="lite")
    ap.add_argument("--force", action="store_true", help="download even if the file exists")
    a = ap.parse_args(argv)

    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = dict(MODELS)
    todo[f"pose_landmarker_{a.pose}.task"] = POSE[a.pose]
    for name, url in todo.items():
        dest = out / name
        if dest.exists() and not a.force:
            print(f"ok   {dest} (exists)")
            continue
        print(f"get  {url}")
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
        print(f"ok   {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
