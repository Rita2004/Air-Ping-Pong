"""Dev A tracker: webcam -> MediaPipe Hand + Pose -> calibrated, filtered PlayerState over UDP.

    python -m tools.download_models                 # once
    python -m tools.calibrate                       # once per player / camera placement
    python -m perception.hand_sender --show         # sends to 127.0.0.1:5005
    python -m game3d.viewer --source udp:5005       # in a second terminal

    python -m perception.hand_sender --raw data/gestures/<session>   # replay raw frames, no webcam
    python -m perception.hand_sender --show --no-filter              # compare without the filter

What it does:
  * paddle position: perspective-corrected hand features mapped by the player's
    calibration (calib/calibration.json, see perception.mapping);
  * paddle orientation: from the palm (3D world landmarks);
  * One-Euro filter on position and orientation, filtered velocity;
  * arm: MediaPipe Pose shoulder/elbow/wrist -> the protocol's `arm` field;
  * picks the paddle hand with Pose when both hands are visible.
  * stroke events (forehand / backhand / smash) from the classifier trained by
    tools.train_gestures, if models/gesture_model.joblib exists;
  * prints the time spent per stage at exit (--stats-out saves it as JSON).

Assumes the webcam sits in front of the player (on the opponent's side) and
the image is NOT mirrored. The preview window is mirrored for comfort only.
Preview keys: F toggles the filter, M the table minimap, R sets the ready position
again, Q / Esc quits.

No calibration file? Quick setup: hold the paddle hand still in the ready
position for 1 second when it starts, and that spot becomes the ready
position (the amplitudes are typical values). Good enough for a demo;
tools.calibrate is more accurate.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from collections import deque

from perception.body import BodyFilter, body_from_pose
from perception.capture import HAND_MODEL, POSE_MODEL, check_models
from perception.mapping import DEFAULT_CALIB_PATH, StillDetector, load_or_default, recentered
from perception.pipeline import FilterParams, Pipeline
from pong3d.protocol import Gesture
from pong3d.transport import UdpSender, parse_addr


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", default="127.0.0.1:5005", metavar="HOST:PORT")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--hand-model", "--model", dest="hand_model", default=HAND_MODEL)
    ap.add_argument("--pose-model", default=POSE_MODEL)
    ap.add_argument("--no-pose", action="store_true", help="no Pose model: faster, but no arm")
    ap.add_argument("--calib", default=DEFAULT_CALIB_PATH, help="calibration file from tools.calibrate")
    ap.add_argument("--left-handed", action="store_true",
                    help="default: taken from the calibration file")
    ap.add_argument("--player-id", type=int, default=0, choices=(0, 1))
    ap.add_argument("--no-filter", action="store_true", help="send raw positions (for comparison)")
    d = FilterParams()
    ap.add_argument("--min-cutoff", type=float, default=d.pos_min_cutoff, help="position One-Euro, Hz")
    ap.add_argument("--beta", type=float, default=d.pos_beta, help="position One-Euro speed coefficient")
    ap.add_argument("--rot-min-cutoff", type=float, default=d.rot_min_cutoff)
    ap.add_argument("--rot-beta", type=float, default=d.rot_beta)
    ap.add_argument("--raw", help="replay a raw recording (file or record_gestures session) instead of the webcam")
    ap.add_argument("--loop", action="store_true", help="with --raw: loop forever")
    ap.add_argument("--show", action="store_true", help="preview window")
    ap.add_argument("--gesture-model", default="models/gesture_model.joblib",
                    help="stroke classifier from tools.train_gestures (skipped if missing)")
    ap.add_argument("--no-gestures", action="store_true")
    ap.add_argument("--stats-out", help="write per-stage timings (ms) and tracking rate to this JSON file at exit")
    ap.add_argument("--preview-to", metavar="HOST:PORT",
                    help="send a small camera picture (JPEG, UDP) to the game, e.g. 127.0.0.1:5006")
    ap.add_argument("--control-port", type=int, default=5008,
                    help="listen here for commands from the game (recenter, quit); 0 = off")
    ap.add_argument("--pose-every", type=int, default=2,
                    help="run the Pose model on 1 frame in N (2 = faster; 1 = every frame)")
    ap.add_argument("--hand-every", type=int, default=1,
                    help="run the hand model on 1 frame in N (the avatar follows the body model)")
    ap.add_argument("--quick", action="store_true",
                    help="quick setup: hold the hand still once to set the ready position "
                         "(automatic when there is no calibration file)")
    return ap


def filter_params(a) -> FilterParams:
    return FilterParams(pos_min_cutoff=a.min_cutoff, pos_beta=a.beta,
                        rot_min_cutoff=a.rot_min_cutoff, rot_beta=a.rot_beta)


def main(argv=None):
    a = build_arg_parser().parse_args(argv)
    calib = load_or_default(a.calib, "left" if a.left_handed else None)
    print(calib.describe())
    pipe = Pipeline(calib, use_filter=not a.no_filter, params=filter_params(a), use_arm=not a.no_pose)
    # quick setup: no 7-pose calibration, the first still hand becomes the ready position
    centering = not a.raw and (a.quick or calib.source == "default")
    still = StillDetector()
    if centering:
        print("quick setup: hold your paddle hand still in front of you (ready position) for 1 second")

    recognizer = None
    if not a.no_gestures and Path(a.gesture_model).exists():
        try:
            from perception.gestures import GestureRecognizer, load_model
            recognizer = GestureRecognizer(load_model(a.gesture_model), calib.left_handed)
            print(f"stroke classifier: {a.gesture_model}")
        except (ImportError, ValueError) as e:
            print(f"stroke classifier not loaded ({e}); gestures stay 'none'")
    elif not a.no_gestures:
        print("no stroke classifier yet (python -m tools.train_gestures); gestures stay 'none'")
    stats = Stats()
    body_filter = BodyFilter()

    if a.raw:
        from perception.capture import RawFileCapture
        cap = RawFileCapture(a.raw, realtime=True, loop=a.loop)
    else:
        err = check_models(a.hand_model, None if a.no_pose else a.pose_model)
        if err:
            print(err)
            return 1
        from perception.capture import Capture
        try:
            cap = Capture(a.camera, a.hand_model, None if a.no_pose else a.pose_model, a.width, a.height,
                          pose_every=a.pose_every, hand_every=a.hand_every)
        except RuntimeError as e:
            print(e)
            return 1

    if a.show or a.preview_to:
        import cv2
        from perception.capture import blank_image, draw_landmarks, draw_minimap, put_lines
    preview = PreviewSender(a.preview_to) if a.preview_to else None
    control = ControlListener(a.control_port) if a.control_port else None

    host, port = parse_addr(a.to)
    tx = UdpSender(host, port)
    print(f"sending PlayerState to {host}:{port}, Ctrl+C to stop")
    seq = 0
    n_frames, rate_t, hz = 0, time.perf_counter(), 0.0
    show_map = True
    trail = deque(maxlen=45)
    try:
        while True:
            bgr, frame = cap.read()
            if frame is None:
                print("end of input" if a.raw else "camera read failed")
                break
            t0 = time.perf_counter()
            out = pipe.step(frame)
            t1 = time.perf_counter()
            gesture = (Gesture.NONE, 0.0, 0)
            if recognizer is not None:
                gesture = recognizer.update(frame)
            t2 = time.perf_counter()
            stats.add(getattr(cap, "timing", {}), 1000 * (t1 - t0), 1000 * (t2 - t1), out.tracking, out.arm)
            if centering:
                ready = still.update(frame.t, out.features.as_tuple() if out.tracking and out.features else None)
                if ready is not None:
                    calib = recentered(calib, ready)
                    pipe = Pipeline(calib, use_filter=pipe.use_filter, params=pipe.params, use_arm=pipe.use_arm)
                    centering = False
                    trail.clear()
                    print("ready position set (press R in the preview to set it again)")
            state = out.to_state(seq=seq, player_id=a.player_id)
            state.gesture, state.gesture_conf, state.gesture_id = gesture
            state.body = body_filter(frame.t, body_from_pose(frame))   # the real body, filtered, for the avatar
            tx.send(state)
            seq += 1

            n_frames += 1
            if time.perf_counter() - rate_t >= 2.0:
                hz = n_frames / (time.perf_counter() - rate_t)
                p = out.pos
                print(f"{hz:5.1f} Hz  tracking={out.tracking}  arm={'y' if out.arm else 'n'}  "
                      f"paddle=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})  filter={'on' if pipe.use_filter else 'off'}")
                n_frames, rate_t = 0, time.perf_counter()

            if control is not None:
                cmd = control.poll()
                if cmd == "recenter":
                    centering = True
                    still.reset()
                    print("set the ready position again: hold your hand still")
                elif cmd == "quit":
                    break
            if preview is not None:
                img = bgr.copy() if bgr is not None else blank_image(frame.img_w, frame.img_h)
                draw_landmarks(img, frame, out.hand_index, calib.left_handed)
                preview.send(cv2.flip(img, 1), out, centering, still.progress())
            if a.show:
                view = bgr.copy() if bgr is not None else blank_image(frame.img_w, frame.img_h)
                draw_landmarks(view, frame, out.hand_index, calib.left_handed)
                view = cv2.flip(view, 1)
                if out.tracking:
                    trail.append(out.pos)
                if show_map:
                    draw_minimap(view, out.pos, trail=list(trail))
                p = out.pos
                put_lines(view, [
                    f"paddle {p[0]:+.2f} {p[1]:+.2f} {p[2]:+.2f}   {'' if out.tracking else 'HAND LOST'}",
                    f"{hz:4.1f} Hz   filter {'ON' if pipe.use_filter else 'OFF'} (F)   "
                    f"cutoff {out.pos_cutoff:4.1f} Hz   arm {'yes' if out.arm else 'no'}",
                    f"calibration: {calib.source}   R: set ready position again",
                    f"stroke: {gesture[0].value.upper()}" if gesture[0] != Gesture.NONE else
                    ("stroke classifier ready" if recognizer else "no stroke classifier"),
                ])
                if centering:
                    h = view.shape[0]
                    put_lines(view, ["Hold your hand still in the READY position",
                                     "progress " + "#" * int(20 * still.progress())],
                              (20, h // 2), 0.8, (120, 230, 255))
                cv2.imshow("hand_sender", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("f"):
                    pipe.set_filter(not pipe.use_filter)
                if key == ord("m"):
                    show_map = not show_map
                if key == ord("r"):
                    centering = True
                    still.reset()
    except KeyboardInterrupt:
        pass
    finally:
        cap.close()
        tx.close()
        if preview is not None:
            preview.close()
        if control is not None:
            control.close()
        if a.show:
            cv2.destroyAllWindows()
    print(stats.summary())
    if a.stats_out:
        Path(a.stats_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.stats_out).write_text(json.dumps(stats.as_dict(), indent=2), encoding="utf-8")
        print(f"timings saved to {a.stats_out}")
    return 0


class PreviewSender:
    """Small mirrored camera picture for the game window: JPEG over local UDP (one datagram per frame).

    Local only (127.0.0.1): a 320x240 JPEG is ~10-20 KB, far over the internet MTU but fine on loopback.
    The overlay is drawn big and simple because the game shows it small.
    """

    def __init__(self, addr: str, width: int = 320, quality: int = 70):
        import socket
        self.host, self.port = parse_addr(addr)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.width, self.quality = width, quality

    def send(self, img, out, centering: bool, progress: float) -> None:
        import cv2
        h, w = img.shape[:2]
        small = cv2.resize(img, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
        H, W = small.shape[:2]
        if centering:
            cv2.rectangle(small, (0, H - 46), (W, H), (0, 0, 0), -1)
            cv2.putText(small, "HOLD YOUR HAND STILL", (8, H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (120, 230, 255), 1, cv2.LINE_AA)
            cv2.rectangle(small, (8, H - 16), (8 + int((W - 16) * progress), H - 8), (120, 230, 255), -1)
        elif not out.tracking:
            cv2.rectangle(small, (0, H - 28), (W, H), (0, 0, 80), -1)
            cv2.putText(small, "HAND NOT SEEN", (8, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255),
                        1, cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok and len(jpg) < 60000:
            try:
                self.sock.sendto(jpg.tobytes(), (self.host, self.port))
            except OSError:
                pass

    def close(self) -> None:
        self.sock.close()


class ControlListener:
    """Tiny command channel from the game to the tracker: b'recenter' or b'quit' (local UDP)."""

    def __init__(self, port: int):
        import socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("127.0.0.1", port))
        except OSError:
            print(f"control port {port} busy: the game cannot send 'recenter' (another tracker running?)")
        self.sock.setblocking(False)

    def poll(self):
        try:
            data, _ = self.sock.recvfrom(64)
            return data.decode("ascii", "ignore").strip()
        except (BlockingIOError, OSError):
            return None

    def close(self) -> None:
        self.sock.close()


class Stats:
    """Mean / 95th percentile time per stage, and how often the hand and the arm were tracked."""

    def __init__(self):
        self.ms = {}
        self.frames = self.tracked = self.arm = 0
        self.t0 = time.perf_counter()

    def add(self, cap_timing: dict, pipeline_ms: float, gesture_ms: float, tracking: bool, arm) -> None:
        for k, v in {**cap_timing, "pipeline": pipeline_ms, "gesture_classifier": gesture_ms}.items():
            self.ms.setdefault(k, []).append(v)
        self.frames += 1
        self.tracked += bool(tracking)
        self.arm += arm is not None

    def as_dict(self) -> dict:
        def p95(v):
            v = sorted(v)
            return v[int(0.95 * (len(v) - 1))] if v else 0.0
        el = time.perf_counter() - self.t0
        return {"frames": self.frames, "seconds": round(el, 1), "fps": round(self.frames / el, 1) if el else 0,
                "hand_tracked": round(self.tracked / max(1, self.frames), 3),
                "arm_tracked": round(self.arm / max(1, self.frames), 3),
                "ms": {k: {"mean": round(sum(v) / len(v), 2), "p95": round(p95(v), 2)} for k, v in self.ms.items()}}

    def summary(self) -> str:
        d = self.as_dict()
        lines = [f"{d['frames']} frames in {d['seconds']} s ({d['fps']} fps), hand tracked "
                 f"{100 * d['hand_tracked']:.0f}%, arm {100 * d['arm_tracked']:.0f}%",
                 "stage                mean ms   p95 ms"]
        lines += [f"  {k:18s} {v['mean']:7.2f}  {v['p95']:7.2f}" for k, v in d["ms"].items()]
        return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
