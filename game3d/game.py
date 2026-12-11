"""The game: table tennis against a computer opponent, with your avatar driven by the webcam tracker.

    python -m game3d.game                      # tracker (perception.hand_sender) on UDP 5005
    python -m game3d.game --paddle mouse       # no camera: move the mouse, hold the left button to swing
    python -m game3d.game --paddle bot         # watch the automatic player

Keys: B body on/off, T target circle on/off, SPACE re-center (tracker), R restart, Esc quit.
Camera gesture: raise your free hand above your shoulder for 1 s to switch the aim help on/off.

Guides: the yellow ring shows where the incoming ball will reach your paddle (green when your
paddle is there); the white circle is your hit zone. Rules and physics: game3d.rally and
game3d.physics (no graphics, unit-tested). This file only draws and wires the inputs.
"""
import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

from ursina import (AmbientLight, Circle, DirectionalLight, EditorCamera, Entity, Quat, Text, Texture, Ursina,
                    Vec2, Vec3, application, camera, color, mouse, window)

from game3d.physics import BALL_R, Paddle, length
from game3d.camera_feed import CameraFeed, FeedTexture, send_command
from game3d.control import (BODY_GAIN, EASY_NORMAL, HIT_PLANE_Z, RaiseHandSwitch, clamp_sensitivity,
                            easy_forward_speed, easy_position, mirror_joints, paddle_rot_from_hand, speed)
from game3d.rally import BOT_NORMAL, DIFFICULTY, BotPaddle, Rally, crossing_point
from game3d.figures import Avatar, follow_through_offset, natural_paddle_rot
from game3d.motion import MotionPredictor
from game3d.viewer import build_paddle, build_table
from pong3d.protocol import TABLE_HEIGHT, TABLE_LENGTH, TABLE_WIDTH, Gesture, q_axes, q_look
from pong3d.transport import UdpReceiver, parse_addr

ASSIST_ON = 0.8           # aim help when on: returns land, bigger hit zone (raise your free hand 1 s to switch)
SMASH_POWER = 1.15        # a recognized smash hits a bit harder
STALE_S = 0.5             # tracker data older than this = no tracker


# ------------------------------------------------------------- paddle inputs

class TrackerInput:
    """Paddle from perception.hand_sender (UDP), smoothed and mapped by the control mode.

    The tracker sends ~30 poses/s but the game draws 60+ frames/s: drawing the newest
    pose makes the paddle step and look frozen. We draw the pose interpolated
    SMOOTH_DELAY seconds in the past instead (one tracker frame): smooth, little lag.
    """
    name = "tracker"
    SMOOTH_DELAY = 0.035

    MODES = ("mirror", "easy", "full")

    def __init__(self, port: int, control: str = "mirror", sensitivity: float = 1.0, hand: int = 1):
        self.rx = UdpReceiver(port=port)
        self.state = None
        self.rot = None
        self.mirror = None          # (avatar joints, paddle rotation) in mirror mode
        self.control = control
        self.sensitivity = sensitivity
        self.hand = hand
        self.x0 = None              # body position that counts as the middle (SPACE resets it)
        self._prev_pos = None
        self._prev_t = None
        self._seq = None
        self._vel = (0.0, 0.0, 0.0)
        self.motion = MotionPredictor()   # body joints between camera frames (mirror mode)

    def recenter(self) -> None:
        self.x0 = None

    def _mirror(self, joints: dict, body_x: float) -> dict:
        """Avatar joints copying these real joints, the body moved sideways (amplified) from the middle."""
        root_x = max(-0.9, min(0.9, BODY_GAIN * self.sensitivity * (body_x - self.x0)))
        return mirror_joints(joints, root_x, self.hand)

    def get(self, dt, rally):
        latest = self.rx.latest()
        s = self.rx.sample(self.SMOOTH_DELAY) if latest is not None else None
        self.state = s
        self.mirror = None
        if s is None or self.rx.age() > STALE_S:
            self._prev_pos, self.rot = None, None
            return None, 1.0
        power = SMASH_POWER if latest.gesture == Gesture.SMASH and latest.gesture_conf >= 0.6 else 1.0
        if self.control == "mirror" and latest.body is not None:
            # your avatar copies your body; the paddle is in its hand (works even when the hand blurs).
            b = latest.body
            if self.x0 is None:
                self.x0 = b.x
            if latest.seq != self._seq:                # a new camera frame
                self._seq = latest.seq
                arrived = time.perf_counter() - self.rx.age()
                self.motion.push(latest.t, {**b.joints, "_x": (b.x, 0.0, 0.0)}, arrived)
                measured = self._mirror(b.joints, b.x)["paddle_pos"]
                if measured is not None:               # paddle velocity over the frame's real time step
                    if self._prev_pos is not None and self._prev_t is not None and latest.t > self._prev_t:
                        raw = tuple((a - c) / (latest.t - self._prev_t) for a, c in zip(measured, self._prev_pos))
                        self._vel = tuple(v + (r - v) * 0.6 for v, r in zip(self._vel, raw))
                    self._prev_pos, self._prev_t = measured, latest.t
            # 30 poses/s, 60+ frames/s: draw the body where it is now, not where it was at the
            # last camera frame, so it moves on every frame (game3d.motion, objective 1)
            joints = self.motion.predict(time.perf_counter(), dt)
            x = joints.pop("_x", (b.x,))[0]
            J = self._mirror(joints, x)
            if J["paddle_pos"] is not None:
                pos = J["paddle_pos"]
                rot = paddle_rot_from_hand(pos, J["paddle_up"], J["pelvis"][0], self.hand)
                self.mirror, self.rot, self.state = (J, rot), None, latest
                vel = (self._vel[0], self._vel[1], max(self._vel[2], 1.5))   # a small push forward helps
                return Paddle(pos, q_axes(rot)[2], vel), power
        if not latest.tracking:
            self._prev_pos, self.rot = None, None
            return None, 1.0
        if self.control == "easy":
            pos = easy_position(s.paddle_pos, self.sensitivity, (s.arm.shoulder[0] < 0) if s.arm else False)
            normal = EASY_NORMAL
            self.rot = None
        else:
            pos = s.paddle_pos
            _, _, normal = q_axes(s.paddle_rot)
            self.rot = s.paddle_rot
        vel = (0.0, 0.0, 0.0)
        if self._prev_pos is not None and dt > 0:
            vel = tuple((a - b) / dt for a, b in zip(pos, self._prev_pos))
        self._prev_pos = pos
        if self.control == "easy":
            vel = (vel[0], vel[1], easy_forward_speed(speed(s.paddle_vel)))
        elif s.paddle_vel is not None:
            vel = s.paddle_vel
        return Paddle(pos, normal, vel), power

    def status(self) -> str:
        if self.state is None:
            return "waiting for the camera (start the game with: python play.py)"
        if self.rx.age() > STALE_S:
            return "camera tracker stopped"
        if self.mirror is not None:
            return "tracking your body"
        if self.control == "mirror":
            return "body not seen: step back so the camera sees your upper body"
        return "tracking your hand" if self.state.tracking else "hand not seen"

    def close(self):
        self.rx.close()


class MouseInput:
    """Debug paddle: the mouse moves it in the hitting plane, the left button swings it forward."""
    name = "mouse"
    PLANE_Z, SWING_Z = -1.62, -1.38

    def __init__(self):
        self.pos = (0.2, 1.05, self.PLANE_Z)
        self.state = None
        self.rot = None

    def get(self, dt, rally):
        try:
            mx, my = mouse.x, mouse.y
        except AttributeError:       # no pointer (offscreen window): stay put
            mx, my = (self.pos[0] / 2.2, (self.pos[1] - 1.15) / 2.0)
        x = max(-1.2, min(1.2, mx * 2.2))
        y = max(0.80, min(1.9, 1.15 + my * 2.0))
        zt = self.SWING_Z if mouse.left else self.PLANE_Z
        z = self.pos[2] + (zt - self.pos[2]) * min(1.0, dt * 12)
        new = (x, y, z)
        vel = tuple((a - b) / dt for a, b in zip(new, self.pos)) if dt > 0 else (0.0, 0.0, 0.0)
        self.pos = new
        return Paddle(new, BOT_NORMAL, vel), 1.0

    def status(self) -> str:
        return "mouse paddle: hold the left button to swing"

    def close(self):
        pass


class BotInput:
    name = "bot"

    def __init__(self):
        self.bot = BotPaddle()
        self.state = None
        self.rot = None

    def get(self, dt, rally):
        return self.bot.update(dt, rally), 1.0

    def status(self) -> str:
        return "automatic player"

    def close(self):
        pass


# ----------------------------------------------------------------- scene

def build_scene(lighting: bool = False, machine: bool = False):
    window.color = color.rgb(0.10, 0.11, 0.14)
    if lighting:
        from ursina.shaders import lit_with_shadows_shader
        Entity.default_shader = lit_with_shadows_shader   # lit; real shadow maps are left off (see below)
    build_table()
    # walls and a ball machine at the far end
    Entity(model="cube", scale=(10, 4, 0.1), position=(0, 2, 5), color=color.rgb(0.16, 0.18, 0.22))
    for sx in (-1, 1):
        Entity(model="cube", scale=(0.1, 4, 10), position=(sx * 5, 2, 0), color=color.rgb(0.14, 0.16, 0.20))
    if machine:
        Entity(model="cube", scale=(0.35, 0.25, 0.3), position=(0, TABLE_HEIGHT + 0.16, 1.72),
               color=color.rgb(0.35, 0.37, 0.40))
        Entity(model="cube", scale=(0.08, 0.08, 0.22), position=(0, TABLE_HEIGHT + 0.22, 1.56),
               color=color.rgb(0.2, 0.2, 0.2))
    if lighting:
        # Shadow maps are off: they crash some drivers and software renderers. The ball's
        # own shadow (a dark disk under it) is drawn by hand: it is the depth cue that matters.
        sun = DirectionalLight(shadows=False)
        sun.look_at(Vec3(0.3, -1, 0.5))
        AmbientLight(color=color.rgba(0.45, 0.45, 0.5, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paddle", default="udp:5005", help="udp:PORT (tracker), mouse or bot")
    ap.add_argument("--left-handed", action="store_true", help="camera and avatar for a left-handed player")
    ap.add_argument("--motion-log", metavar="CSV",
                    help="write where the paddle hand is drawn on every frame; check the smoothness "
                         "with: python -m game3d.motion CSV")
    # developer options (kept out of the way: the game itself has no settings to choose)
    hidden = argparse.SUPPRESS
    ap.add_argument("--assist", type=float, default=ASSIST_ON, help=hidden)    # 0 = pure physics
    ap.add_argument("--difficulty", choices=sorted(DIFFICULTY), default="easy", help=hidden)
    ap.add_argument("--opponent", choices=("cpu", "machine"), default="cpu", help=hidden)
    ap.add_argument("--control", choices=("mirror", "easy", "full"), default="mirror", help=hidden)
    ap.add_argument("--sensitivity", type=float, default=1.0, help=hidden)
    ap.add_argument("--camera-port", type=int, default=5006, help=hidden)
    ap.add_argument("--hide-body", action="store_true", help=hidden)
    ap.add_argument("--seed", type=int, help=hidden)
    ap.add_argument("--lighting", action="store_true", help=hidden)
    ap.add_argument("--screenshot", help=argparse.SUPPRESS)     # headless check
    ap.add_argument("--window-type", default="onscreen", help=argparse.SUPPRESS)
    ap.add_argument("--shot-frame", type=int, default=120, help=argparse.SUPPRESS)
    ap.add_argument("--debug-camera", help=argparse.SUPPRESS)   # "x,y,z,look_x,look_y,look_z"
    a = ap.parse_args(argv)

    log_file, motion_log = None, None
    if a.motion_log:                     # line-buffered: complete even if the window is closed abruptly
        Path(a.motion_log).parent.mkdir(parents=True, exist_ok=True)
        log_file = open(a.motion_log, "w", newline="", encoding="utf-8", buffering=1)
        motion_log = csv.writer(log_file)
        motion_log.writerow(["t", "x", "y", "z", "seq"])
        print(f"motion log: {a.motion_log}  (check it with: python -m game3d.motion {a.motion_log})")

    if a.paddle == "mouse":
        inp = MouseInput()
    elif a.paddle == "bot":
        inp = BotInput()
    elif a.paddle.startswith("udp:"):
        inp = TrackerInput(parse_addr(a.paddle[4:], default_host="0.0.0.0")[1], a.control,
                           clamp_sensitivity(a.sensitivity), -1 if a.left_handed else 1)
    else:
        ap.error("--paddle must be udp:PORT, mouse or bot")

    app = Ursina(title="pong3d", development_mode=False, fullscreen=False, borderless=False,
                 size=(1280, 720), window_type=a.window_type)
    build_scene(a.lighting, machine=a.opponent == "machine")
    rally = Rally(assist=a.assist, difficulty=a.difficulty, seed=a.seed, opponent=a.opponent)

    paddle_e = build_paddle()
    hand = -1 if a.left_handed else 1
    # you: one see-through person seen from behind (B hides it); the opponent, solid, facing you
    me = Avatar(z=-1.95, facing=1, hand=hand, shirt=color.rgb(0.20, 0.38, 0.80), ghost_alpha=0.38)
    opp_paddle_e, opp = None, None
    if rally.cpu is not None:
        opp_paddle_e = build_paddle()
        opp = Avatar(z=1.95, facing=-1, hand=1, shirt=color.rgb(0.80, 0.22, 0.22))
    ball = Entity(model="sphere", scale=2 * BALL_R, color=color.rgb(1.0, 0.62, 0.15))
    shadow = Entity(model="circle", rotation_x=90, scale=0.05, color=color.rgba(0, 0, 0, 0.55))
    marker = Entity(model="circle", rotation_x=90, scale=0.07, color=color.rgba(1.0, 0.85, 0.2, 0.35))
    trail = [Entity(model="sphere", scale=0.012, color=color.rgba(1, 0.7, 0.3, 0.35)) for _ in range(10)]
    trail_pos = deque(maxlen=len(trail))
    # guides: where to put the paddle, where the paddle is above the table, how big the hit zone is
    # rings lie in the x-y plane, facing the camera behind the player (billboard=True doubles their size)
    target = Entity(model=Circle(48, mode="line", thickness=4), scale=0.16,
                    color=color.rgba(0.3, 1.0, 0.4, 0.9))
    target_dot = Entity(model="sphere", scale=0.025, color=color.rgba(0.3, 1.0, 0.4, 0.9))
    zone = Entity(model=Circle(48, mode="line", thickness=2), color=color.rgba(1, 1, 1, 0.35))
    pad_shadow = Entity(model="circle", rotation_x=90, scale=(0.16, 0.16), color=color.rgba(0, 0, 0, 0.35))

    # the player's camera picture, top right
    feed, feed_tex, feed_e = None, None, None
    if isinstance(inp, TrackerInput) and a.camera_port:
        try:
            feed = CameraFeed(a.camera_port)
            feed_tex = FeedTexture()
            feed_e = Entity(parent=camera.ui, model="quad", texture=Texture(feed_tex.tex), scale=(0.44, 0.33),
                            position=(window.top_right.x - 0.235, window.top_right.y - 0.18), enabled=False)
            Entity(parent=feed_e, model="quad", scale=1.03, z=0.01, color=color.rgba(1, 1, 1, 0.5))
        except OSError as e:
            print(f"camera picture off (port {a.camera_port}: {e})")
            feed = None

    # over the shoulder of the free arm, so your paddle arm does not hide the paddle
    side = -1.0 if a.left_handed else 1.0
    camera.position = (-0.40 * side, 2.30, -4.55)     # behind and above your head (third-person view)
    camera.look_at(Vec3(0.05 * side, 0.80, 0.25))
    camera.fov = 52
    if a.debug_camera:
        v = [float(x) for x in a.debug_camera.split(",")]
        camera.position = tuple(v[:3])
        camera.rotation = (0, 0, 0)
        camera.look_at(Vec3(*v[3:]))

    score = Text(text="", position=window.top_left + Vec2(0.02, -0.02), scale=1.6)
    info = Text(text="", position=window.top_left + Vec2(0.02, -0.11), scale=0.8, color=color.light_gray)
    banner = Text(text="", origin=(0, 0), y=0.22, scale=2.2)
    gesture_t = Text(text="", origin=(0, 0), y=0.32, scale=1.6)
    keys = "B body on/off    T target on/off    R restart    Esc quit"
    if isinstance(inp, TrackerInput):
        keys = "SPACE re-center    " + keys
    aim_switch = RaiseHandSwitch(hand)
    switch_t = Text(text="", origin=(0, 0), y=-0.30, scale=1.3, color=color.azure)
    help_t = Text(text=keys,
                  position=window.bottom_left + Vec2(0.02, 0.04), scale=0.7, color=color.gray)
    ui = {"body": not a.hide_body, "swing_player": 0.0, "swing_opponent": 0.0, "marker": True, "msg": "", "msg_t": 0.0, "gid": None, "g_t": 0.0, "fps": 0.0,
          "frames": 0, "fps_t": 0.0}

    def update():
        from ursina import time as utime
        dt = min(utime.dt, 1 / 20)            # a long frame (window drag) must not teleport the ball
        ui["frames"] += 1
        ui["fps_t"] += utime.dt
        if ui["fps_t"] >= 0.5:
            ui["fps"], ui["frames"], ui["fps_t"] = ui["frames"] / ui["fps_t"], 0, 0.0

        pad, power = inp.get(dt, rally)
        for ev in rally.update(dt, pad, power):
            if ev.kind == "hit":              # start a follow-through on whoever hit
                ui["swing_" + ev.who] = 1e-6
        for who in ("player", "opponent"):
            if ui["swing_" + who] > 0:
                ui["swing_" + who] += dt / 0.35
                if ui["swing_" + who] >= 1.0:
                    ui["swing_" + who] = 0.0

        # your paddle and body. The paddle turns like a real one: forehand on your playing side,
        # backhand across the body, tilting with the hand and following through after a hit.
        s = inp.state
        paddle_e.enabled = pad is not None
        me.show(pad is not None and ui["body"])
        mir = getattr(inp, "mirror", None)
        if pad is not None and mir is not None:          # mirror: the avatar copies your body
            J, rot = mir
            paddle_e.position, paddle_e.quaternion = pad.pos, Quat(*rot)
            me.update_mirror(dt, J, rot)
        elif pad is not None:
            sw = ui["swing_player"]
            draw_pos = tuple(p + o for p, o in zip(pad.pos, follow_through_offset(sw, 1, hand)))
            if inp.rot is not None:                       # full control: the tracked orientation
                rot = inp.rot
            else:
                rot = natural_paddle_rot(draw_pos, me.body_x, pad.vel, hand, 1, sw)
            paddle_e.position = draw_pos
            paddle_e.quaternion = Quat(*rot)
            real = s.arm if s is not None else None
            full = real is not None and inp.rot is not None
            pole = tuple(e - q for e, q in zip(real.elbow, real.shoulder)) if real is not None else None
            me.update(dt, draw_pos, rot, shoulder=real.shoulder if full else None, pole=pole)
        if motion_log is not None and pad is not None:
            motion_log.writerow([f"{time.perf_counter():.4f}", *(f"{c:.4f}" for c in paddle_e.position),
                                 getattr(inp.state, "seq", "")])

        # the opponent, same rules
        if opp is not None and rally.opponent_paddle is not None:
            sw = ui["swing_opponent"]
            op = rally.opponent_paddle
            draw_pos = tuple(p + o for p, o in zip(op.pos, follow_through_offset(sw, -1, 1)))
            q = natural_paddle_rot(draw_pos, opp.body_x, op.vel, 1, -1, sw)
            opp_paddle_e.position = draw_pos
            opp_paddle_e.quaternion = Quat(*q)
            opp.update(dt, draw_pos, q)

        # ball, its shadow, trail and landing marker
        b = rally.ball
        live = b is not None and b.alive
        ball.enabled = shadow.enabled = b is not None
        if b is not None:
            ball.position = b.pos
            over = abs(b.pos[0]) <= TABLE_WIDTH / 2 and abs(b.pos[2]) <= TABLE_LENGTH / 2
            ground = TABLE_HEIGHT + 0.002 if over and b.pos[1] >= TABLE_HEIGHT else 0.002
            shadow.position = (b.pos[0], ground, b.pos[2])
            shadow.scale = max(0.02, 0.05 - 0.02 * (b.pos[1] - ground))
            if live:
                trail_pos.append(b.pos)
        for e, p in zip(trail, trail_pos):
            e.position = p
        m = rally.landing_marker() if ui["marker"] else None
        marker.enabled = m is not None
        if m is not None:
            marker.position = (m[0], TABLE_HEIGHT + 0.003, m[2])
        plane = pad.pos[2] if pad is not None and (inp.rot is not None or mir is not None) else HIT_PLANE_Z
        cp = crossing_point(rally, plane) if ui["marker"] else None
        target.enabled = target_dot.enabled = cp is not None
        if cp is not None:
            target.position = target_dot.position = cp
            near = pad is not None and length(tuple(x - y for x, y in zip(cp, pad.pos))) < rally.world.hit_radius
            target.color = color.rgba(0.3, 1.0, 0.4, 0.95) if near else color.rgba(1.0, 0.9, 0.3, 0.9)
        zone.enabled = pad is not None and ui["marker"]
        pad_shadow.enabled = pad is not None
        if pad is not None:
            zone.position = pad.pos
            zone.scale = 2 * rally.world.hit_radius
            over = abs(pad.pos[0]) <= TABLE_WIDTH / 2 and abs(pad.pos[2]) <= TABLE_LENGTH / 2
            pad_shadow.position = (pad.pos[0], TABLE_HEIGHT + 0.003 if over else 0.003, pad.pos[2])

        if feed is not None:
            img = feed.take()
            if img is not None:
                feed_tex.update(img)
            feed_e.enabled = feed.age() < 1.0

        # camera gesture: raise your free hand above the shoulder for 1 s -> aim help on/off
        joints = s.body.joints if s is not None and s.body is not None else None
        if aim_switch.update(dt, joints):
            rally.world.assist = 0.0 if rally.world.assist > 0 else ASSIST_ON
            ui["msg"], ui["msg_t"] = "aim help " + ("ON" if rally.world.assist > 0 else "OFF"), 1.6
        p = aim_switch.progress
        switch_t.text = ("aim help " + ("off " if rally.world.assist > 0 else "on ") + "#" * int(12 * p)) if p > 0 else ""

        # texts
        if rally.message and rally.message != ui["msg"]:
            ui["msg"], ui["msg_t"] = rally.message, 1.4
        ui["msg_t"] -= dt
        if rally.phase == "game_over":
            banner.text, banner.color = rally.message, color.gold
        elif ui["msg_t"] > 0:
            banner.text = ui["msg"]
            banner.color = color.lime if ("good" in ui["msg"] or "your point" in ui["msg"]) else \
                color.azure if ui["msg"].startswith("aim help") else color.salmon
        else:
            banner.text = ""
        if s is not None and ui["gid"] is not None and s.gesture_id != ui["gid"] and s.gesture != Gesture.NONE:
            gesture_t.text, ui["g_t"] = s.gesture.value.upper(), 0.8
        if s is not None:
            ui["gid"] = s.gesture_id
        ui["g_t"] -= dt
        if ui["g_t"] <= 0:
            gesture_t.text = ""
        score.text = f"YOU {rally.score[0]}  -  {rally.score[1]} {rally.opponent_name}"
        ball_speed = length(b.vel) if live else 0.0
        help_on = rally.world.assist > 0
        gesture_hint = "   (raise your free hand 1 s to switch)" if isinstance(inp, TrackerInput) else ""
        info.text = (f"rally {rally.rally_hits} hits   best rally {rally.best_rally}\n"
                     f"aim help {'ON' if help_on else 'OFF'}{gesture_hint}\n"
                     f"{inp.status()}   {ui['fps']:.0f} fps")

    def input(key):
        if isinstance(inp, TrackerInput):
            if key == "space":
                inp.recenter()
                send_command("recenter")
                ui["msg"], ui["msg_t"] = "re-centered", 1.2
        if key == "r":
            rally.restart()
            trail_pos.clear()
        elif key == "b":
            ui["body"] = not ui["body"]
        elif key == "t":
            ui["marker"] = not ui["marker"]
        elif key == "escape":
            application.quit()

    if a.screenshot:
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
    inp.close()
    if feed is not None:
        feed.close()
    if log_file is not None:
        log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
