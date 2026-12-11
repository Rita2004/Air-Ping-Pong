"""Game rules: you against a computer opponent (or a ball machine). No graphics, unit-tested.

Rules (table tennis, simplified):
  * the opponent serves; the ball bounces once on your half;
  * every shot must bounce on the other half; the receiver hits it after one bounce
    (hitting before the bounce is allowed here, it helps with webcam latency);
  * you lose the point when the ball bounces twice on your half, when your shot lands
    on your own half or goes out; the opponent loses it the same way;
  * first to 11 wins; R restarts. The serve always comes from the opponent.
With opponent="machine" nobody returns your shots: each good return is a point (practice).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from pong3d.protocol import TABLE_HEIGHT

from .opponent import CpuOpponent
from .physics import (BALL_R, HALF_W, Event, Paddle, World, length, predict, solve_shot)

Vec3 = Tuple[float, float, float]

DIFFICULTY = {   # flight time of a serve, seconds (longer = slower, easier)
    "easy": 0.95,
    "normal": 0.78,
    "hard": 0.62,
}
WIN_SCORE = 11
SERVE_DELAY = 1.2      # s between two balls
BALL_TIMEOUT = 5.0     # s, a ball still alive after this is ended


@dataclass
class BallMachine:
    difficulty: str = "normal"
    seed: Optional[int] = None
    rng: random.Random = field(init=False)

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    def next_ball(self) -> Tuple[Vec3, Vec3, Vec3]:
        """(start, velocity, target) of the next serve; target on the player's half."""
        start = (self.rng.uniform(-0.25, 0.25), TABLE_HEIGHT + 0.22, 1.55)
        target = (self.rng.uniform(-0.45, 0.45), TABLE_HEIGHT, self.rng.uniform(-1.0, -0.65))
        T = DIFFICULTY[self.difficulty] * self.rng.uniform(0.95, 1.05)
        return start, solve_shot(start, target, T), target


@dataclass
class Rally:
    """Score and rules. opponent="cpu": a computer player returns your shots (real rallies);
    opponent="machine": a ball machine that only serves (practice: a good return scores)."""
    assist: float = 0.6
    difficulty: str = "normal"
    seed: Optional[int] = None
    opponent: str = "cpu"
    world: World = field(init=False)
    machine: BallMachine = field(init=False)
    cpu: Optional[CpuOpponent] = field(init=False)
    score: List[int] = field(default_factory=lambda: [0, 0])   # [player, opponent]
    streak: int = 0               # points won in a row
    best_streak: int = 0
    returns: int = 0              # your shots that landed on the other half
    rally_hits: int = 0           # your hits in the current rally
    best_rally: int = 0
    phase: str = "wait"           # wait -> incoming <-> returned -> wait ... -> game_over
    message: str = ""
    bounces: int = 0              # bounces on the receiving side since the last hit
    opponent_paddle: Optional[Paddle] = None
    _timer: float = 0.5
    _ball_age: float = 0.0
    last_target: Optional[Vec3] = None

    def __post_init__(self):
        self.world = World(assist=self.assist)
        self.machine = BallMachine(self.difficulty, self.seed)
        self.cpu = CpuOpponent(self.difficulty, self.seed) if self.opponent == "cpu" else None
        if self.cpu is not None:
            self.world.opponent_shot = self.cpu.shot

    @property
    def opponent_name(self) -> str:
        return "OPPONENT" if self.cpu is not None else "MACHINE"

    def set_difficulty(self, level: str) -> None:
        self.difficulty = self.machine.difficulty = level
        if self.cpu is not None:
            self.cpu.level = level

    def restart(self) -> None:
        self.score = [0, 0]
        self.streak, self.returns, self.rally_hits = 0, 0, 0
        self.phase, self.message, self._timer = "wait", "", 0.8
        self.world.ball = None

    @property
    def ball(self):
        return self.world.ball

    def _point(self, player_wins: bool, why: str) -> None:
        if player_wins:
            self.score[0] += 1
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            self.message = "your point! " + why if self.cpu is not None else why
        else:
            self.score[1] += 1
            self.streak = 0
            self.message = f"{self.opponent_name.lower()}'s point: " + why if self.cpu is not None else why
        self.best_rally = max(self.best_rally, self.rally_hits)
        if max(self.score) >= WIN_SCORE:
            self.phase = "game_over"
            self.message = ("YOU WIN" if self.score[0] > self.score[1] else f"{self.opponent_name} WINS") + \
                f"  {self.score[0]} - {self.score[1]}   (R to play again)"
        else:
            self.phase, self._timer = "wait", SERVE_DELAY

    def _serve(self) -> None:
        if self.cpu is not None:
            start, vel, target = self.cpu.serve()
        else:
            start, vel, target = self.machine.next_ball()
        self.world.launch(start, vel)
        self.last_target = target
        self.phase, self.bounces, self._ball_age, self.rally_hits = "incoming", 0, 0.0, 0

    def update(self, dt: float, paddle: Optional[Paddle], power: float = 1.0) -> List[Event]:
        """Advance the game by dt with this frame's paddle (None = hand not tracked)."""
        opp = self.cpu.update(dt, self.world, self.phase == "returned") if self.cpu is not None else None
        self.opponent_paddle = opp
        if self.phase in ("wait", "game_over"):
            self.world.step(dt, paddle, opponent=opp)
            if self.phase == "wait":
                self._timer -= dt
                if self._timer <= 0:
                    self._serve()
            return []
        events = self.world.step(dt, paddle, power, opponent=opp)
        self._ball_age += dt
        for ev in events:
            if ev.kind == "hit":
                self._ball_age = 0.0
            if self.phase == "incoming":            # the ball is coming to you
                if ev.kind == "hit" and ev.who == "player":
                    self.phase, self.bounces = "returned", 0
                    self.rally_hits += 1
                elif ev.kind == "table" and ev.side < 0:
                    self.bounces += 1
                    if self.bounces >= 2:
                        self._point(False, "missed (two bounces)")
                elif ev.kind == "table" and ev.side > 0 and self.bounces == 0:
                    self._point(True, f"{self.opponent_name.lower()} hit its own side")
                elif ev.kind == "floor":
                    if self.bounces >= 1:
                        self._point(False, "missed")
                    else:
                        self._point(True, f"{self.opponent_name.lower()} hit it out")
            elif self.phase == "returned":          # your shot is going to the other side
                if ev.kind == "hit" and ev.who == "opponent":
                    self.phase, self.bounces = "incoming", 0
                elif ev.kind == "table" and ev.side > 0:
                    self.bounces += 1
                    if self.bounces == 1:
                        self.returns += 1
                        if self.cpu is None:
                            self._point(True, "good return!")
                    elif self.bounces >= 2:
                        self._point(True, f"{self.opponent_name.lower()} missed")
                elif ev.kind == "table" and ev.side < 0 and self.bounces == 0:
                    self._point(False, "landed on your side")
                elif ev.kind == "floor":
                    if self.bounces >= 1:
                        self._point(True, f"{self.opponent_name.lower()} missed")
                    else:
                        self._point(False, "out")
            if self.phase in ("wait", "game_over"):
                break
        if self.phase in ("incoming", "returned") and self._ball_age > BALL_TIMEOUT:
            self._point(self.phase == "returned" and self.cpu is not None, "missed")
        return events

    def landing_marker(self) -> Optional[Vec3]:
        """Where the ball will next touch the table (for a small marker on screen), or None."""
        b = self.world.ball
        if b is None or not b.alive or self.phase not in ("incoming", "returned"):
            return None
        traj = predict(b.pos, b.vel, t_max=2.0)
        for _, p, _, ev in traj:
            if ev == "table":
                return p
        return None


# ------------------------------------------------------------------ bot

BOT_NORMAL = (0.0, 0.3, 0.9539392)   # face opened 17 degrees upward

@dataclass
class BotPaddle:
    """A simple automatic player: waits at ready, moves to where the ball will cross its plane
    after the bounce, and pushes forward. For tests, demos and checking the physics."""
    plane_z: float = -1.6
    max_speed: float = 4.0       # m/s
    reaction: float = 0.15       # s before it starts moving
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    pos: Vec3 = (0.2, 1.0, -1.6)
    vel: Vec3 = (0.0, 0.0, 0.0)
    _target: Optional[Vec3] = None
    _seen: float = 0.0

    def update(self, dt: float, rally: Rally) -> Paddle:
        b = rally.ball
        target = (0.2, 1.0, self.plane_z)
        swing = False
        if b is not None and b.alive and rally.phase == "incoming" and b.vel[2] < 0:
            self._seen += dt
            if self._seen >= self.reaction:
                traj = predict(b.pos, b.vel, t_max=2.0, stop_at_table=False)
                cross = next((p for _, p, _, _ in traj if p[2] <= self.plane_z), None)
                if cross is not None:
                    target = (cross[0], cross[1], self.plane_z)
                    swing = length((b.pos[0] - self.pos[0], 0, b.pos[2] - self.pos[2])) < 0.6
        else:
            self._seen = 0.0
        step = (target[0] - self.pos[0], target[1] - self.pos[1], target[2] - self.pos[2])
        dist = length(step)
        move = min(dist, self.max_speed * dt)
        new = self.pos if dist < 1e-9 else tuple(p + s / dist * move for p, s in zip(self.pos, step))
        vel = tuple((a - b_) / dt for a, b_ in zip(new, self.pos)) if dt > 0 else (0.0, 0.0, 0.0)
        if swing:   # open face + ~2 m/s forward: the technique that returns the ball (see tests)
            vel = (vel[0], vel[1], vel[2] + 2.0)
        self.pos, self.vel = new, vel  # type: ignore[assignment]
        return Paddle(self.pos, BOT_NORMAL, self.vel)


def crossing_point(rally: Rally, plane_z: float):
    """Where the incoming ball will cross the plane z = plane_z (after its bounce), or None.
    Drawn as the 'hit here' target: put your paddle on it."""
    b = rally.world.ball
    if b is None or not b.alive or rally.phase != "incoming" or b.vel[2] >= 0 or b.pos[2] <= plane_z:
        return None
    for _, p, _, ev in predict(b.pos, b.vel, t_max=2.0, stop_at_table=False):
        if ev == "floor":
            return None
        if p[2] <= plane_z:
            return p
    return None
