"""Week 1 skeleton for Dev A: webcam -> MediaPipe Hand Landmarker -> PlayerState over UDP.

    python -m tools.download_models                 # once
    python -m perception.hand_sender --show         # sends to 127.0.0.1:5005
    python -m game3d.viewer --source udp:5005       # in a second terminal

What it does now: paddle position from the 2D landmarks plus apparent hand
size (rough, uncalibrated), paddle orientation from the 3D world landmarks
(wrist, index MCP, middle MCP, pinky MCP), velocity by finite difference.
What it leaves to Dev A: filtering (One-Euro or Kalman), calibration, the arm
from Pose, gestures, face. The TODO markers show where each one plugs in.

Assumes the webcam sits in front of the player (on the opponent's side) and
the image is NOT mirrored. The preview window is mirrored for comfort only.
"""
import argparse
import math
import sys
import time
from pathlib import Path

from pong3d.protocol import (PlayerState, q_look, v_cross, v_len, v_norm, v_scale, v_sub)
from pong3d.transport import UdpSender, parse_addr

WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17

# Rough image -> player-frame mapping. Dev A step 1 replaces this with a calibration.
READY = (0.20, 1.00, -1.55)  # paddle position when the hand is centered at the reference size
SPAN_X = 1.2                 # meters covered by the full image width
SPAN_Y = 0.9                 # meters covered by the full image height
REF_HAND = 0.12              # wrist -> middle MCP length, in image heights, at the ready depth
DEPTH_GAIN = 0.5             # meters per unit of log(hand size / REF_HAND)
WRIST_TO_BLADE = 0.15        # meters from the wrist to the blade center along the hand axis


def paddle_position(lm, img_w: int, img_h: int):
    """lm: 21 normalized landmarks. Returns the blade center in the player frame."""
    w, m = lm[WRIST], lm[MIDDLE_MCP]
    cx, cy = (w.x + m.x) / 2.0, (w.y + m.y) / 2.0
    size = math.hypot((m.x - w.x) * img_w, (m.y - w.y) * img_h) / img_h
    x = READY[0] - (cx - 0.5) * SPAN_X        # image right is the player's left
    y = READY[1] - (cy - 0.5) * SPAN_Y        # image y points down
    z = READY[2] + DEPTH_GAIN * math.log(max(size, 1e-3) / REF_HAND)  # bigger hand: closer to the camera
    return (x, y, z)


def _to_player(p):
    # MediaPipe world landmarks: x right, y down, z away from a camera facing the player.
    # Player frame: x right, y up, z toward the opponent (where the camera is).
    return (-p.x, -p.y, -p.z)


def paddle_orientation(world_lm, left_handed: bool = False):
    """Quaternion from the palm: blade tip along wrist -> middle MCP, forehand rubber on the palm side."""
    wrist = _to_player(world_lm[WRIST])
    up = v_sub(_to_player(world_lm[MIDDLE_MCP]), wrist)
    across = v_sub(_to_player(world_lm[INDEX_MCP]), _to_player(world_lm[PINKY_MCP]))
    normal = v_cross(across, up) if left_handed else v_cross(up, across)
    if v_len(up) < 1e-6 or v_len(normal) < 1e-9:
        return None, None
    return q_look(normal, up), v_norm(up)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", default="127.0.0.1:5005", metavar="HOST:PORT")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default="models/hand_landmarker.task")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--player-id", type=int, default=0, choices=(0, 1))
    ap.add_argument("--show", action="store_true", help="preview window (q or Esc to quit)")
    a = ap.parse_args(argv)

    if not Path(a.model).exists():
        print(f"model not found: {a.model}\nrun:  python -m tools.download_models")
        return 1

    import cv2  # installed with mediapipe (opencv-contrib-python)
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=a.model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(a.camera, backend)
    if not cap.isOpened():
        print(f"cannot open camera {a.camera}")
        return 1

    host, port = parse_addr(a.to)
    tx = UdpSender(host, port)
    print(f"sending PlayerState to {host}:{port}, Ctrl+C to stop")
    t0 = time.perf_counter()
    last_ms = -1
    seq = 0
    prev = None   # (t, pos) of the last tracked frame
    last_good = (READY, q_look((0, 0, 1), (0, 1, 0)))
    n_frames, rate_t = 0, time.perf_counter()

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("camera read failed")
                    break
                t = time.perf_counter() - t0
                ts_ms = max(int(t * 1000), last_ms + 1)  # must strictly increase
                last_ms = ts_ms
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

                tracking = bool(result.hand_landmarks)
                vel = None
                if tracking:
                    h, w = frame.shape[:2]
                    pos = paddle_position(result.hand_landmarks[0], w, h)
                    rot = None
                    if result.hand_world_landmarks:
                        rot, _ = paddle_orientation(result.hand_world_landmarks[0], a.left_handed)
                    rot = rot or last_good[1]
                    # TODO(Dev A, step 1): One-Euro filter on pos and rot here
                    if prev is not None and t > prev[0]:
                        vel = v_scale(v_sub(pos, prev[1]), 1.0 / (t - prev[0]))
                    prev = (t, pos)
                    last_good = (pos, rot)
                else:
                    pos, rot = last_good

                state = PlayerState(t=t, paddle_pos=pos, paddle_rot=rot, paddle_vel=vel,
                                    tracking=tracking, player_id=a.player_id, seq=seq)
                # TODO(Dev A, step 2): state.arm = ArmPose(...) from Pose Landmarker
                # TODO(Dev A, step 3): state.gesture / gesture_conf / gesture_id from the classifier
                # TODO(Dev A, step 4): state.face_params = face_from_named({c.category_name: c.score ...})
                tx.send(state)
                seq += 1

                n_frames += 1
                if time.perf_counter() - rate_t >= 2.0:
                    print(f"{n_frames / (time.perf_counter() - rate_t):5.1f} Hz  tracking={tracking}  "
                          f"paddle=({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f})")
                    n_frames, rate_t = 0, time.perf_counter()

                if a.show:
                    view = frame.copy()
                    if tracking:
                        h, w = view.shape[:2]
                        for p in result.hand_landmarks[0]:
                            cv2.circle(view, (int(p.x * w), int(p.y * h)), 3, (0, 255, 0), -1)
                    view = cv2.flip(view, 1)
                    cv2.putText(view, f"paddle {pos[0]:+.2f} {pos[1]:+.2f} {pos[2]:+.2f}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.imshow("hand_sender", view)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
        except KeyboardInterrupt:
            pass
        finally:
            cap.release()
            tx.close()
            if a.show:
                cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
