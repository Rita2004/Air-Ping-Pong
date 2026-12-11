"""Table tennis rules as a referee that reads physics events.

Feed every Event from BallPhysics (and every bot or assisted hit) to
Referee.on_event(). When a rally ends it returns an Outcome; the game then
shows it and calls start_rally() for the next serve.

Rules covered: serve must bounce on the server's half then the receiver's
half, net touch on an otherwise good serve is a let, in a rally the ball must
bounce exactly once on the opponent's half, volleys and double hits lose the
point, a game goes to 11 with a 2-point lead, serve changes every 2 points and
every point from 10-10. Simplified on purpose: no toss height check, no edge
balls, no doubles.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .physics import Event, player_side


@dataclass
class Outcome:
    winner: Optional[int]   # None for a let
    reason: str
    let: bool = False


def other(player: int) -> int:
    return 1 - player


class Referee:
    def __init__(self, first_server: int = 0, points_to_win: int = 11):
        self.first_server = first_server
        self.points_to_win = points_to_win
        self.score = [0, 0]
        self.history: List[Outcome] = []
        self.start_rally()

    # -- state --------------------------------------------------------------
    @property
    def server(self) -> int:
        total = sum(self.score)
        k = total // 2 if total < 2 * (self.points_to_win - 1) else (self.points_to_win - 1) + (total - 2 * (self.points_to_win - 1))
        return self.first_server if k % 2 == 0 else other(self.first_server)

    @property
    def receiver(self) -> int:
        return other(self.server)

    @property
    def game_over(self) -> bool:
        a, b = self.score
        return max(a, b) >= self.points_to_win and abs(a - b) >= 2

    @property
    def winner(self) -> Optional[int]:
        if not self.game_over:
            return None
        return 0 if self.score[0] > self.score[1] else 1

    def start_rally(self) -> None:
        self.phase = "serve"        # "serve" until the serve lands on the receiver's half, then "rally"
        self.last_hitter: Optional[int] = None
        self.bounces: List[int] = []  # table sides hit since the last paddle contact
        self.net_touched = False
        self.over = False

    # -- events -------------------------------------------------------------
    def on_event(self, e: Event) -> Optional[Outcome]:
        if self.over:
            return None
        if e.kind == "paddle":
            out = self._paddle(e.player)
        elif e.kind == "table":
            out = self._table(e.side)
        elif e.kind == "net":
            if self.phase == "serve" and self.last_hitter is not None:
                self.net_touched = True
            out = None
        elif e.kind == "floor":
            out = self._dead_ball("out")
        else:
            out = None
        if out is not None:
            self._finish(out)
        return out

    def on_timeout(self) -> Outcome:
        """Ball stuck or rally too long: the last hitter (or the server) loses the point."""
        loser = self.last_hitter if self.last_hitter is not None else self.server
        out = Outcome(other(loser), "ball dead")
        self._finish(out)
        return out

    def call_let(self, reason: str) -> Outcome:
        """Replay the point without scoring (used when a rally runs absurdly long)."""
        out = Outcome(None, reason, let=True)
        self._finish(out)
        return out

    def _paddle(self, p: int) -> Optional[Outcome]:
        if self.phase == "serve":
            if self.last_hitter is None:
                if p != self.server:
                    return Outcome(self.server, "receiver hit the ball before the serve")
                self.last_hitter = p
                self.bounces = []
                return None
            if p == self.last_hitter:
                return Outcome(other(p), "double hit")
            return Outcome(other(p), "volley on the serve")
        if p == self.last_hitter:
            return Outcome(other(p), "double hit")
        if self.bounces == [player_side(p)]:
            self.last_hitter = p
            self.bounces = []
            return None
        return Outcome(other(p), "volley")

    def _table(self, side: int) -> Optional[Outcome]:
        if self.phase == "serve":
            s = self.server
            if self.last_hitter is None:
                return Outcome(other(s), "ball touched the table before the serve")
            self.bounces.append(side)
            if len(self.bounces) == 1:
                if side != player_side(s):
                    return Outcome(other(s), "serve must bounce on the server's half first")
                return None
            if side != player_side(other(s)):
                return Outcome(other(s), "serve did not reach the receiver's half")
            if self.net_touched:
                return Outcome(None, "let, the serve touched the net", let=True)
            self.phase = "rally"
            self.bounces = [side]
            return None
        h = self.last_hitter
        if not self.bounces:
            if side == player_side(h):
                return Outcome(other(h), "ball bounced on the hitter's own half")
            self.bounces = [side]
            return None
        return Outcome(h, "no return, second bounce")

    def _dead_ball(self, reason: str) -> Outcome:
        if self.last_hitter is None:
            return Outcome(other(self.server), "missed serve")
        h = self.last_hitter
        if self.phase == "serve":
            return Outcome(other(h), "serve " + reason)
        if self.bounces:
            return Outcome(h, "no return")
        return Outcome(other(h), reason)

    def _finish(self, out: Outcome) -> None:
        self.over = True
        self.history.append(out)
        if out.winner is not None and not self.game_over:
            self.score[out.winner] += 1
