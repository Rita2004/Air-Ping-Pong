"""Start the game with one command.

    python play.py              # webcam: your avatar copies your body
    python play.py --mouse      # no webcam: play with the mouse (hold the left button to swing)
    python play.py --bot        # no webcam: watch the automatic player

With the webcam, one window opens: the 3D game, with your camera picture in the corner.
Stand so the camera sees your upper body, keep still a moment, then play: the paddle is in
your avatar's hand. Put it on the yellow ring when the ball comes.

Keys: B body on/off, T target circle on/off, SPACE re-center, R restart, Esc quit.
Camera gesture: raise your free hand above your shoulder for 1 s to switch the aim help on/off.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PORT = 5005


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mouse", action="store_true", help="mouse paddle, no webcam")
    mode.add_argument("--bot", action="store_true", help="automatic player, no webcam")
    ap.add_argument("--camera", type=int, default=0, help="webcam number (try 1 if 0 is the wrong one)")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--motion-log", metavar="CSV",
                    help="write where the paddle hand is drawn on every frame (python -m game3d.motion CSV)")
    hidden = argparse.SUPPRESS            # developer options, passed to the game as they are
    ap.add_argument("--assist", help=hidden)
    ap.add_argument("--control", help=hidden)
    ap.add_argument("--camera-window", action="store_true", help=hidden)
    ap.add_argument("--lighting", action="store_true", help=hidden)
    a = ap.parse_args(argv)

    game = [sys.executable, "-m", "game3d.game"]
    for flag, value in (("--assist", a.assist), ("--control", a.control), ("--motion-log", a.motion_log)):
        if value is not None:
            game += [flag, value]
    if a.lighting:
        game.append("--lighting")
    if a.left_handed:
        game.append("--left-handed")
    if a.mouse or a.bot:
        return subprocess.call(game + ["--paddle", "mouse" if a.mouse else "bot"])

    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
    except ImportError as e:
        print(f"missing package ({e.name}). Run:  python -m pip install -r requirements.txt")
        print("or play without a webcam:  python play.py --mouse")
        return 1
    if not all(Path(m).exists() for m in ("models/hand_landmarker.task", "models/pose_landmarker_lite.task")):
        print("downloading the MediaPipe models (once)...")
        from tools.download_models import main as download
        download([])

    viewer = subprocess.Popen(game + ["--paddle", f"udp:{PORT}", "--camera-port", "5006"])
    time.sleep(1.0)
    try:
        from perception.hand_sender import main as tracker
        args = ["--camera", str(a.camera), "--to", f"127.0.0.1:{PORT}", "--preview-to", "127.0.0.1:5006",
                "--pose-every", "1", "--hand-every", "2"]   # the body model drives the avatar: every frame
        if a.left_handed:
            args.append("--left-handed")
        if a.camera_window:
            args.append("--show")
        print("close the game window (or press Esc in it) to stop")
        rc = run_until_game_closes(tracker, args, viewer)
        if rc:
            print("could not start the webcam. Try --camera 1, or play with the mouse: python play.py --mouse")
        return rc
    finally:
        viewer.terminate()


def run_until_game_closes(tracker, args, viewer) -> int:
    """Run the tracker in this process and stop it when the game window is closed."""
    import threading
    from game3d.camera_feed import send_command

    def watch():
        viewer.wait()
        send_command("quit")          # the tracker listens for this on its control port
    threading.Thread(target=watch, daemon=True).start()
    return tracker(args)


if __name__ == "__main__":
    sys.exit(main())
