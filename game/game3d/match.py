"""Game logic without graphics: serve sequence, physics, referee, bots and hit assist.

The Ursina front end (game3d/game.py) only draws what a Match contains and
feeds it the human paddle poses. Keeping the logic here means a whole match,
bot against bot, runs in the unit tests.

Flow of a point: "pre_serve" (ball held at the server's toss position)
-> "toss" (ball thrown up, the server must hit it on the way down)
-> "play" -> "point" (outcome shown) -> next "pre_serve", or "game_over".
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from pong3d.protocol import TABLE_HEIGHT, v_len

from .bot import Bot
from .physics import HALF_L, Ball, BallPhysics, Event, PaddlePose, player_side
from .rules import Outcome, Referee
from .shots import assist_return, clamp, solve_serve

Vec3 = Tuple[float, float, float]

PRE_SERVE_TIME = 0.9
POINT_TIME = 1.6
TOSS_SPEED = 2.2          # m/s up, about 25 cm of toss
RALLY_TIMEOUT = 25.0
DEAD_BALL_TIME = 1.0


class Match:
    def __init__(self, players: Dict[int, str], bot_level: str = "normal", assist: float = 0.6,
                 first_server: int = 0, points_to_win: int = 11, seed: Optional[int] = None):
        """players: {0: "human" or "bot", 1: "bot" or "human"}. Humans give poses to update()."""
        self.players = players
        self.assist = assist
        self.rng = random.Random(seed)
        self.referee = Referee(first_server, points_to_win)
        self.physics = BallPhysics()
        self.bots = {p: Bot(p, bot_level, seed=None if seed is None else seed + p)
                     for p, kind in players.items() if kind == "bot"}
        self.ball = Ball((0.0, 1.0, 0.0))
        self.t = 0.0
        self.state = "pre_serve"
        self.state_t = 0.0
        self.rally_t = 0.0
        self.slow_t = 0.0
        self.message = ""
        self.last_outcome: Optional[Outcome] = None
        self.hits_in_rally = 0
        self._prev_pose: Dict[int, PaddlePose] = {}
        self._toss_pos: Optional[Vec3] = None
        self._place_for_serve()

    # -- public -----------------------------------------------------------
    @property
    def server(self) -> int:
        return self.referee.server

    def restart(self) -> None:
        self.referee = Referee(self.referee.first_server, self.referee.points_to_win)
        self._set_state("pre_serve")
        self._place_for_serve()

    def paddle_pose(self, player: int) -> Optional[PaddlePose]:
        if player in self.bots:
            b = self.bots[player]
            return PaddlePose(b.paddle_pos, b.paddle_rot, b.paddle_vel)
        return self._prev_pose.get(player)

    def update(self, dt: float, poses: Optional[Dict[int, PaddlePose]] = None) -> List[Event]:
        """Advance by dt seconds. poses: current pose of each human paddle."""
        dt = clamp(dt, 1e-4, 1.0 / 20.0)
        poses = poses or {}
        self.t += dt
        self.state_t += dt
        events: List[Event] = []

        if self.state == "pre_serve":
            self._place_for_serve(poses)
            if self.state_t >= PRE_SERVE_TIME:
                self.ball.vel = (0.0, TOSS_SPEED, 0.0)
                self._set_state("toss")
            self._remember(poses)
            self._move_bots(dt)
            return events

        if self.state == "game_over":
            self._remember(poses)
            return events

        paddles = {p: (self._prev_pose.get(p, pose), pose) for p, pose in poses.items()
                   if self.state in ("toss", "play")}
        for e in self.physics.step(self.ball, dt, paddles):
            events.append(e)
            self._handle(e)
        self._remember(poses)

        if self.state in ("toss", "play"):
            self.rally_t += dt
            srv = self.referee.server
            if (self.state == "toss" and srv in self.bots and self.ball.vel[1] < 0.0
                    and self.ball.pos[1] <= 1.0):
                e = self.bots[srv].serve(self.t, self.ball)
                events.append(e)
                self._handle(e)
            for bot in self.bots.values():
                e = bot.update(self.t, dt, self.ball, self.referee)
                if e is not None:
                    events.append(e)
                    self._handle(e)
            self._check_dead_ball(dt)
        else:
            self._move_bots(dt)

        if self.state == "point" and self.state_t >= POINT_TIME:
            if self.referee.game_over:
                w = self.referee.winner
                self.message = f"Game: player {w} wins {self.referee.score[w]}-{self.referee.score[1 - w]}"
                self._set_state("game_over")
            else:
                self.referee.start_rally()
                self.physics.reset()
                for b in self.bots.values():
                    b.forget()
                self._set_state("pre_serve")
                self._place_for_serve(poses)
        return events

    # -- internals ----------------------------------------------------------
    def _handle(self, e: Event) -> None:
        if e.kind == "paddle":
            self.hits_in_rally += 1
            if self.state == "toss":
                self._set_state("play")
            if e.player not in self.bots and self.state == "play":
                self._assist(e.player)
            for b in self.bots.values():
                b.forget()
        out = self.referee.on_event(e)
        if out is not None:
            self._point(out)

    def _assist(self, player: int) -> None:
        if self.assist <= 0.0:
            return
        if self.referee.phase == "serve" and self.referee.last_hitter is None:
            # first contact of a serve by a human: make it a legal serve in the hit's direction
            aim_x = self.ball.pos[0] + self.ball.vel[0] * 0.4
            v, spin = solve_serve(self.ball.pos, player, self.rng, aim_x=aim_x,
                                  spin=tuple(0.5 * w for w in self.ball.spin))
            if self.assist >= 0.5:
                self.ball.vel, self.ball.spin = v, spin
        else:
            self.ball.vel = assist_return(self.ball, player, self.assist)

    def _point(self, out: Outcome) -> None:
        self.last_outcome = out
        if out.let:
            self.message = f"Let: {out.reason}"
        else:
            self.message = f"Point player {out.winner}: {out.reason}"
        self._set_state("point")

    def _check_dead_ball(self, dt: float) -> None:
        x, y, z = self.ball.pos
        if abs(x) > 4.0 or abs(z) > 5.0:
            self._handle(Event("floor", self.t, self.ball.pos))
            return
        slow = v_len(self.ball.vel) < 0.3 and y < TABLE_HEIGHT + 0.1
        self.slow_t = self.slow_t + dt if slow else 0.0
        if self.state == "play" and self.slow_t > DEAD_BALL_TIME:
            self._point(self.referee.on_timeout())
        elif self.state == "play" and self.rally_t > RALLY_TIMEOUT:
            self._point(self.referee.call_let("rally too long, replay the point"))

    def _place_for_serve(self, poses: Optional[Dict[int, PaddlePose]] = None) -> None:
        srv = self.referee.server
        if srv in self.bots:
            if self._toss_pos is None:
                self._toss_pos = self.bots[srv].toss_position()
            pos = self._toss_pos
        else:
            x = 0.0
            if poses and srv in poses:
                x = clamp(poses[srv].pos[0], -0.6, 0.6)   # ball right in front of the paddle
            pos = (x, 1.0, player_side(srv) * (HALF_L + 0.15))
        self.ball = Ball(pos)

    def _move_bots(self, dt: float) -> None:
        for b in self.bots.values():
            b._move_toward(b.home, dt)

    def _remember(self, poses: Dict[int, PaddlePose]) -> None:
        self._prev_pose.update(poses)

    def _set_state(self, s: str) -> None:
        self.state = s
        self.state_t = 0.0
        if s == "pre_serve":
            self._toss_pos = None
            self.rally_t = 0.0
            self.slow_t = 0.0
            self.hits_in_rally = 0
