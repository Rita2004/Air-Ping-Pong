"""The game, week 2: 3D scene, ball physics, rules, score, against a bot.

    python -m game3d.game                          # you (mouse) against the bot
    python -m game3d.game --bot hard --assist 0.4
    python -m game3d.game --input udp:5005         # your paddle from the webcam tracker
    python -m game3d.game --player0 bot            # watch bot against bot

Mouse controls: left/right moves the paddle sideways, moving the mouse UP
pushes the paddle toward the table, so a quick upward flick is a swing. The
paddle height follows the ball automatically. The paddle uses the forehand on
the right of the table and the backhand on the left.
Keys: R restart, P pause, Esc quit.

--assist (0 to 1) forgives hits that would land just off the table or clip the
net: 0 is pure physics, 1 forgives misses up to 1.5 m. Useful with the mouse
and with an approximate webcam tracker.
"""
import argparse
import sys

from ursina import Entity, Text, Ursina, Vec2, Vec3, Quat, application, camera, color, mouse, window

from pong3d.mock import solve_elbow
from pong3d.protocol import q_look, q_rotate, v_len, v_scale, v_sub
from pong3d.transport import make_source

from .match import Match
from .physics import HALF_L, HALF_W, PaddlePose
from .scene import Arm, BallView, build_paddle, build_room, build_table, enable_lighting
from .shots import clamp

MOUSE_POWER = 0.45      # a mouse flick is much faster than a controlled stroke: scale it down
MOUSE_MAX_SPEED = 3.0   # m/s, paddle speed seen by the physics
FOREHAND_ROT = q_look((-0.05, 0.06, 1.0), (0.45, 0.9, 0.0))
BACKHAND_ROT = q_look((0.05, -0.06, -1.0), (-0.45, 0.9, 0.0))


class MousePaddle:
    """Paddle for player 0 driven by the mouse (see module docstring)."""

    def __init__(self):
        self.pos = (0.2, 1.0, -1.6)
        self.y = 1.0

    def pose(self, dt: float, ball) -> PaddlePose:
        try:
            mx, my = float(mouse.x or 0.0), float(mouse.y or 0.0)
        except AttributeError:      # offscreen buffer (tests): no pointer
            mx, my = 0.0, -0.5
        x = clamp(mx * 2.0, -1.1, 1.1)
        z = -1.85 + (clamp(my, -0.5, 0.5) + 0.5) * 0.75
        target_y, follow = 1.0, dt * 12.0
        if ball.pos[2] < 0.6 and ball.vel[2] <= 0.0:          # ball coming to us, or our serve
            target_y = clamp(ball.pos[1], 0.82, 1.5)
            if abs(ball.pos[2] - z) < 0.6:                      # close: track it exactly
                follow = 1.0
        self.y += (target_y - self.y) * min(1.0, follow)
        vz = (z - self.pos[2]) / dt if dt > 0 else 0.0
        y = self.y + 0.03 * clamp(vz / 3.0, 0.0, 1.5)   # brush upward while swinging: topspin
        new = (x, y, z)
        vel = v_scale(v_sub(new, self.pos), MOUSE_POWER / dt) if dt > 0 else (0.0, 0.0, 0.0)
        speed = v_len(vel)
        if speed > MOUSE_MAX_SPEED:
            vel = v_scale(vel, MOUSE_MAX_SPEED / speed)
        self.pos = new
        return PaddlePose(new, FOREHAND_ROT if x >= -0.05 else BACKHAND_ROT, vel)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="mouse", help="mouse, udp:PORT or a .jsonl recording")
    ap.add_argument("--player0", default="human", choices=("human", "bot"))
    ap.add_argument("--bot", default="normal", choices=("easy", "normal", "hard"))
    ap.add_argument("--assist", type=float, default=0.7)
    ap.add_argument("--points", type=int, default=11)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed for a recording input")
    ap.add_argument("--no-lighting", action="store_true", help="flat colors, for weak GPUs")
    ap.add_argument("--window-type", default="onscreen", help=argparse.SUPPRESS)
    ap.add_argument("--screenshot", help=argparse.SUPPRESS)
    ap.add_argument("--shot-frame", type=int, default=60, help=argparse.SUPPRESS)
    ap.add_argument("--fixed-dt", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    players = {0: "bot" if a.player0 == "bot" else "human", 1: "bot"}
    match = Match(players, bot_level=a.bot, assist=a.assist, points_to_win=a.points, seed=a.seed)
    src = make_source(a.input, speed=a.speed) if (a.input != "mouse" and players[0] == "human") else None

    app = Ursina(title="pong3d", development_mode=False, fullscreen=False, borderless=False,
                 size=(1280, 720), window_type=a.window_type)
    window.color = color.rgb(0.1, 0.11, 0.14)
    sun = None if a.no_lighting else enable_lighting()
    build_room()
    build_table()
    if sun is not None:
        sun.update_bounds()

    paddles = {0: build_paddle(), 1: build_paddle()}
    arm0 = Arm()
    ghost0 = Entity(model="cube", scale=(0.36, 0.55, 0.2), color=color.rgba(0.35, 0.55, 0.85, 0.22))
    body1 = Entity(model="cube", scale=(0.38, 0.6, 0.22), color=color.rgb(0.75, 0.3, 0.25))
    head1 = Entity(model="sphere", scale=(0.2, 0.24, 0.22), color=Arm.SKIN)
    ball_view = BallView()

    camera.position = (0, 1.95, -3.55)
    camera.look_at(Vec3(0, 0.8, 0.45))
    camera.fov = 58

    score_text = Text(text="", origin=(0, 0), y=0.45, scale=1.6)
    msg_text = Text(text="", origin=(0, 0), y=0.33, scale=1.2)
    hint = Text(text="", origin=(0, 0), y=-0.44, scale=0.9, color=color.rgba(1, 1, 1, 0.75))
    info = Text(text="", position=window.top_left + Vec2(0.02, -0.02), scale=0.75,
                color=color.rgba(1, 1, 1, 0.6))
    mouse_paddle = MousePaddle()
    st = {"paused": False, "frames": 0}
    names = {0: "You" if players[0] == "human" else "Bot A", 1: "Bot"}

    def local_pose(dt):
        if players[0] == "bot":
            return None
        if src is None:
            return mouse_paddle.pose(dt, match.ball)
        s = src.sample(0.05)
        if s is None:
            return PaddlePose((0.2, 1.0, -1.6), FOREHAND_ROT)
        local_pose.arm = s.arm
        return PaddlePose(s.paddle_pos, s.paddle_rot, s.paddle_vel)
    local_pose.arm = None

    def draw_paddle(pid, pose):
        if pose is None:
            return
        paddles[pid].position = pose.pos
        paddles[pid].quaternion = Quat(*pose.rot)

    def update():
        from ursina import time as utime
        dt = a.fixed_dt or utime.dt
        st["frames"] += 1
        if st["paused"] or dt <= 0:
            return
        pose0 = local_pose(dt)
        match.update(dt, {0: pose0} if pose0 is not None else {})

        for pid in (0, 1):
            draw_paddle(pid, match.paddle_pose(pid) if (pid in match.bots or pose0 is None) else pose0)
        p0 = match.paddle_pose(0) if pose0 is None else pose0
        if p0 is not None:
            arm = local_pose.arm
            if arm is not None:                      # tracked arm from the webcam
                shoulder, elbow, wrist = arm.shoulder, arm.elbow, arm.wrist
            else:                                    # arm solved from the paddle (mouse, bot)
                up = q_rotate(p0.rot, (0.0, 1.0, 0.0))
                wrist = v_sub(p0.pos, v_scale(up, 0.15))
                shoulder, elbow = solve_elbow((0.15 + 0.4 * p0.pos[0], 1.36, -2.0), wrist,
                                              pole=(0.6, -0.8, -0.2))
            arm0.set(shoulder, elbow, wrist)
            ghost0.position = (shoulder[0] - 0.19, shoulder[1] - 0.27, shoulder[2] - 0.04)
        p1 = match.paddle_pose(1)
        if p1 is not None:
            bz = max(abs(p1.pos[2]) + 0.3, HALF_L + 0.5)
            body1.position = (p1.pos[0] + 0.25, 1.15, bz)
            head1.position = (p1.pos[0] + 0.25, 1.62, bz)

        ball_view.set(match.ball.pos, HALF_W, HALF_L)
        if match.state == "pre_serve":
            ball_view.clear_trail()

        sc = match.referee.score
        srv = match.server
        dot = {0: "* " if srv == 0 else "  ", 1: " *" if srv == 1 else "  "}
        score_text.text = f"{dot[0]}{names[0]}  {sc[0]}  :  {sc[1]}  {names[1]}{dot[1]}"
        msg_text.text = match.message if match.state in ("point", "game_over") else ""
        if match.state == "game_over":
            hint.text = "R to play again"
        elif players[0] == "human" and srv == 0 and match.state in ("pre_serve", "toss"):
            hint.text = "Your serve: flick the mouse up when the ball comes down" if src is None else "Your serve"
        elif players[0] == "human" and src is None:
            hint.text = "Move the mouse: paddle.  Flick up: swing.  R restart, P pause"
        else:
            hint.text = ""
        info.text = f"bot {a.bot}   assist {a.assist:.1f}   input {a.input if players[0] == 'human' else 'bot'}"

    def input(key):
        if key == "r":
            match.restart()
        elif key == "p":
            st["paused"] = not st["paused"]
        elif key == "escape":
            application.quit()

    if a.screenshot:
        camera.ui_lens.set_film_size(camera._ui_size * .5 * window.aspect_ratio, camera._ui_size * .5)

        def update_and_shoot():
            update()
            if st["frames"] == a.shot_frame:
                app.screenshot(namePrefix=a.screenshot, defaultFilename=False)
                app.userExit()
        Entity(update=update_and_shoot)
    else:
        Entity(update=update, input=input)
    app.run()
    if src is not None:
        src.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
