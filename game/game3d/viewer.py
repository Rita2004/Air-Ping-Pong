"""Week 1 smoke test for Dev B: a 3D table, a paddle and an arm driven by PlayerState.

    python -m game3d.viewer                                       # plays the mock recording
    python -m game3d.viewer --source udp:5005                     # live from tracker or replay
    python -m game3d.viewer --source recordings/mock_swings.jsonl --speed 0.3

Keys: C toggles a free orbit camera (right drag to orbit), close the window to quit.

This is the starting point for steps 1 to 4 of the game side, not the game.
It shows how to map protocol data onto Ursina entities:
  * the protocol frame equals Ursina's world frame (x right, y up, z forward,
    meters), so positions go in unchanged;
  * paddle_rot goes straight into Entity.quaternion as Quat(w, x, y, z)
    (checked against Panda3D in tests).
"""
import argparse
import sys
from collections import deque

from ursina import Entity, EditorCamera, Quat, Text, Ursina, Vec2, Vec3, camera, color, window

from pong3d.protocol import (FACE_INDEX, NET_HEIGHT, NET_OVERHANG, TABLE_HEIGHT, TABLE_LENGTH,
                             TABLE_WIDTH, Gesture, PlayerState)
from pong3d.transport import make_source

GESTURE_COLORS = {Gesture.FOREHAND: color.orange, Gesture.BACKHAND: color.azure,
                  Gesture.SMASH: color.red, Gesture.NONE: color.white}


def build_table():
    top_y = TABLE_HEIGHT
    Entity(model="plane", scale=(12, 1, 12), color=color.rgb(0.20, 0.22, 0.25))  # floor
    Entity(model="cube", scale=(TABLE_WIDTH, 0.03, TABLE_LENGTH), position=(0, top_y - 0.015, 0),
           color=color.rgb(0.05, 0.25, 0.45))
    line = color.rgb(0.95, 0.95, 0.95)
    w = 0.02
    for x in (-TABLE_WIDTH / 2 + w / 2, TABLE_WIDTH / 2 - w / 2):        # side lines
        Entity(model="cube", scale=(w, 0.002, TABLE_LENGTH), position=(x, top_y + 0.001, 0), color=line)
    for z in (-TABLE_LENGTH / 2 + w / 2, TABLE_LENGTH / 2 - w / 2):      # end lines
        Entity(model="cube", scale=(TABLE_WIDTH, 0.002, w), position=(0, top_y + 0.001, z), color=line)
    Entity(model="cube", scale=(0.003, 0.002, TABLE_LENGTH), position=(0, top_y + 0.001, 0), color=line)
    Entity(model="cube", scale=(TABLE_WIDTH + 2 * NET_OVERHANG, NET_HEIGHT, 0.004),
           position=(0, top_y + NET_HEIGHT / 2, 0), color=color.rgba(0.9, 0.9, 0.9, 0.55))
    for sx in (-1, 1):
        for sz in (-1, 1):
            Entity(model="cube", scale=(0.05, top_y, 0.05),
                   position=(sx * (TABLE_WIDTH / 2 - 0.15), top_y / 2, sz * (TABLE_LENGTH / 2 - 0.3)),
                   color=color.rgb(0.15, 0.15, 0.15))


def build_paddle():
    """Root at blade center. Local +y = handle to tip, local +z = forehand (red) rubber."""
    root = Entity()
    Entity(parent=root, model="sphere", scale=(0.15, 0.158, 0.006), z=0.004, color=color.rgb(0.8, 0.1, 0.1))
    Entity(parent=root, model="sphere", scale=(0.15, 0.158, 0.006), z=-0.004, color=color.rgb(0.08, 0.08, 0.08))
    Entity(parent=root, model="cube", scale=(0.026, 0.10, 0.024), y=-0.125, color=color.rgb(0.75, 0.6, 0.4))
    return root


class Segment(Entity):
    """A box stretched between two points, used for the upper arm and forearm."""

    def __init__(self, thickness, **kw):
        super().__init__(model="cube", **kw)
        self.thickness = thickness

    def between(self, a, b):
        a, b = Vec3(*a), Vec3(*b)
        length = max((b - a).length(), 1e-4)
        self.position = (a + b) / 2
        self.look_at(b)
        self.scale = (self.thickness, self.thickness, length)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="recordings/mock_swings.jsonl",
                    help="udp:PORT or a .jsonl recording (default: the mock recording)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed for recordings")
    ap.add_argument("--delay", type=float, default=0.05, help="render delay for UDP interpolation, s")
    ap.add_argument("--seek", type=float, default=0.0, help="start a recording at this second")
    ap.add_argument("--screenshot", help=argparse.SUPPRESS)   # used by the headless test
    ap.add_argument("--window-type", default="onscreen", help=argparse.SUPPRESS)
    ap.add_argument("--shot-frame", type=int, default=30, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    src = make_source(a.source, speed=a.speed)
    if a.seek and hasattr(src, "start"):
        src.start -= a.seek / a.speed
    # development_mode=False alone would make Ursina go fullscreen and borderless
    app = Ursina(title="pong3d viewer", development_mode=False, fullscreen=False, borderless=False,
                 size=(1280, 720), window_type=a.window_type)
    window.color = color.rgb(0.08, 0.09, 0.11)
    build_table()
    paddle = build_paddle()
    upper = Segment(0.07, color=color.rgb(0.85, 0.7, 0.55))
    fore = Segment(0.06, color=color.rgb(0.85, 0.7, 0.55))
    joints = [Entity(model="sphere", scale=s, color=color.rgb(0.8, 0.65, 0.5)) for s in (0.09, 0.075, 0.06)]
    ghost = Entity(model="cube", scale=(0.34, 0.55, 0.18), color=color.rgba(0.35, 0.55, 0.85, 0.15))
    trail = [Entity(model="sphere", scale=0.015, color=color.rgba(1, 1, 1, 0.3)) for _ in range(12)]
    trail_pos = deque(maxlen=len(trail))

    camera.position = (-0.35, 2.05, -3.5)
    camera.look_at(Vec3(0.05, 0.85, 0.1))
    camera.fov = 60
    orbit = {"cam": None}

    hud = Text(text="", position=window.top_left + Vec2(0.02, -0.02), scale=0.9)
    banner = Text(text="", origin=(0, 0), y=0.3, scale=3)
    state = {"gid": None, "flash": 0.0, "frames": 0, "fps_t": 0.0, "fps": 0.0}

    def update():
        from ursina import time as utime
        s: PlayerState = src.sample(a.delay)
        state["frames"] += 1
        state["fps_t"] += utime.dt
        if state["fps_t"] >= 0.5:
            state["fps"], state["frames"], state["fps_t"] = state["frames"] / state["fps_t"], 0, 0.0
        if s is None:
            hud.text = f"waiting for data on {a.source} ..."
            return

        paddle.position = s.paddle_pos
        paddle.quaternion = Quat(*s.paddle_rot)
        trail_pos.append(s.paddle_pos)
        for e, p in zip(trail, trail_pos):
            e.position = p

        if s.arm:
            upper.between(s.arm.shoulder, s.arm.elbow)
            fore.between(s.arm.elbow, s.arm.wrist)
            for j, p in zip(joints, (s.arm.shoulder, s.arm.elbow, s.arm.wrist)):
                j.position = p
            sh = s.arm.shoulder
            side = 1 if sh[0] >= 0 else -1   # right- or left-handed
            ghost.position = (sh[0] - side * 0.18, sh[1] - 0.26, sh[2] - 0.04)
        for e in (upper, fore, *joints, ghost):
            e.enabled = s.arm is not None

        if state["gid"] is not None and s.gesture_id != state["gid"] and s.gesture != Gesture.NONE:
            banner.text = s.gesture.value.upper()
            banner.color = GESTURE_COLORS[s.gesture]
            state["flash"] = 0.6
        state["gid"] = s.gesture_id
        state["flash"] = max(0.0, state["flash"] - utime.dt)
        banner.alpha = min(1.0, state["flash"] / 0.3)

        face = ""
        if s.face_params:  # the local body is not drawn (only the arm), face data is shown as text
            fp = s.face_params
            face = (f"face  blink {max(fp[FACE_INDEX['eyeBlinkLeft']], fp[FACE_INDEX['eyeBlinkRight']]):.2f}"
                    f"  smile {fp[FACE_INDEX['mouthSmileLeft']]:.2f}  jaw {fp[FACE_INDEX['jawOpen']]:.2f}\n")
        v = s.paddle_vel
        speed = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5 if v else 0.0
        hud.text = (f"source {a.source}   render {state['fps']:.0f} fps\n"
                    f"seq {s.seq}  t {s.t:7.2f}  tracking {'yes' if s.tracking else 'LOST'}\n"
                    f"paddle ({s.paddle_pos[0]:+.2f}, {s.paddle_pos[1]:+.2f}, {s.paddle_pos[2]:+.2f})  "
                    f"speed {speed:4.1f} m/s\n"
                    f"gesture {s.gesture.value} ({s.gesture_conf:.2f})  id {s.gesture_id}\n{face}"
                    + "  ".join(f"{k} {v}" for k, v in src.stats().items()))

    def input(key):
        if key == "c":
            if orbit["cam"] is None:
                orbit["cam"] = EditorCamera()
            else:
                orbit["cam"].enabled = not orbit["cam"].enabled

    if a.screenshot:
        # offscreen buffers never get the resize event that sizes the UI lens
        camera.ui_lens.set_film_size(camera._ui_size * .5 * window.aspect_ratio, camera._ui_size * .5)
        frames = {"n": 0}

        def update_and_shoot():
            update()
            frames["n"] += 1
            if frames["n"] == a.shot_frame:
                app.screenshot(namePrefix=a.screenshot, defaultFilename=False)
                app.userExit()
        Entity(update=update_and_shoot)
    else:
        Entity(update=update, input=input)
    app.run()
    src.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
