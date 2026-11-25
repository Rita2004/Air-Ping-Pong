"""Dev A tracker: webcam -> MediaPipe Hand + Pose -> calibrated, filtered PlayerState over UDP.

    python -m tools.download_models                 # once
    python -m tools.calibrate                       # once per player / camera placement
    python -m perception.hand_sender --show         # sends to 127.0.0.1:5005
    python -m game3d.viewer --source udp:5005       # in a second terminal

    python -m perception.hand_sender --raw data/gestures/<session>   # replay raw frames, no webcam
    python -m perception.hand_sender --show --no-filter              # compare without the filter

What it does (week 2):
  * paddle position: perspective-corrected hand features mapped by the player's
    calibration (calib/calibration.json, see perception.mapping);
  * paddle orientation: from the palm (3D world landmarks);
  * One-Euro filter on position and orientation, filtered velocity;
  * arm: MediaPipe Pose shoulder/elbow/wrist -> the protocol's `arm` field;
  * picks the paddle hand with Pose when both hands are visible.
Still to do: gestures (step 3, classifier trained on tools.record_gestures data), face (step 4).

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
import sys
import time
from collections import deque

from perception.capture import HAND_MODEL, POSE_MODEL, check_models
from perception.mapping import DEFAULT_CALIB_PATH, StillDetector, load_or_default, recentered
from perception.pipeline import FilterParams, Pipeline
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
            cap = Capture(a.camera, a.hand_model, None if a.no_pose else a.pose_model, a.width, a.height)
        except RuntimeError as e:
            print(e)
            return 1

    if a.show:
        import cv2
        from perception.capture import blank_image, draw_landmarks, draw_minimap, put_lines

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
            out = pipe.step(frame)
            if centering:
                ready = still.update(frame.t, out.features.as_tuple() if out.tracking and out.features else None)
                if ready is not None:
                    calib = recentered(calib, ready)
                    pipe = Pipeline(calib, use_filter=pipe.use_filter, params=pipe.params, use_arm=pipe.use_arm)
                    centering = False
                    trail.clear()
                    print("ready position set (press R in the preview to set it again)")
            state = out.to_state(seq=seq, player_id=a.player_id)
            # TODO(Dev A, step 3): state.gesture / gesture_conf / gesture_id from the classifier
            # TODO(Dev A, step 4): state.face_params = face_from_named({c.category_name: c.score ...})
            tx.send(state)
            seq += 1

            n_frames += 1
            if time.perf_counter() - rate_t >= 2.0:
                hz = n_frames / (time.perf_counter() - rate_t)
                p = out.pos
                print(f"{hz:5.1f} Hz  tracking={out.tracking}  arm={'y' if out.arm else 'n'}  "
                      f"paddle=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})  filter={'on' if pipe.use_filter else 'off'}")
                n_frames, rate_t = 0, time.perf_counter()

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
        if a.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
