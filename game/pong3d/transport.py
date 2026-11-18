"""Moving PlayerState around: UDP sender/receiver and .jsonl recordings.

Every source (live UDP or a replayed file) has the same API, so the game code
never knows whether Dev A's tracker or a mock stream is on the other end:

    src = make_source("udp:5005")              # or "recordings/mock_swings.jsonl"
    state = src.sample(delay=0.05)             # interpolated, None until data arrives
    src.close()
"""
from __future__ import annotations

import bisect
import json
import socket
import threading
import time
from collections import deque
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from .protocol import MAX_DATAGRAM, PlayerState, interpolate

DEFAULT_PERCEPTION_PORT = 5005  # tracker -> local game, same PC
DEFAULT_GAME_PORT = 5006        # game <-> game, between the two PCs (week 4)


def parse_addr(spec: str, default_host: str = "127.0.0.1") -> Tuple[str, int]:
    """'5005' or 'host:5005' -> (host, port)."""
    if ":" in spec:
        host, port = spec.rsplit(":", 1)
        return host or default_host, int(port)
    return default_host, int(spec)


# ------------------------------------------------------------------ files

def load_jsonl(path) -> List[PlayerState]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                out.append(PlayerState.from_json(line))
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return out


def save_jsonl(states: Iterable[PlayerState], path) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for s in states:
            f.write(s.to_json() + "\n")
            n += 1
    return n


def _sample_sorted(states: List[PlayerState], times: List[float], t: float) -> Optional[PlayerState]:
    if not states:
        return None
    i = bisect.bisect_right(times, t)
    if i == 0:
        return states[0]
    if i >= len(states):
        return states[-1]
    a, b = states[i - 1], states[i]
    span = b.t - a.t
    return interpolate(a, b, (t - a.t) / span if span > 1e-9 else 1.0)


# ---------------------------------------------------------------- sources

class StateSource:
    """Common interface. latest() is the newest raw state, sample() is smoothed."""

    def latest(self) -> Optional[PlayerState]:
        raise NotImplementedError

    def sample(self, delay: float = 0.05) -> Optional[PlayerState]:
        raise NotImplementedError

    def stats(self) -> dict:
        return {}

    def close(self) -> None:
        pass


class FileReplaySource(StateSource):
    """Plays a recording in real time inside the game process (no network needed)."""

    def __init__(self, path, loop: bool = True, speed: float = 1.0):
        self.path = str(path)
        self.states = load_jsonl(path)
        if not self.states:
            raise ValueError(f"{path} has no states")
        self.times = [s.t for s in self.states]
        self.t0 = self.times[0]
        self.duration = self.times[-1] - self.t0
        self.loop = loop
        self.speed = speed
        self.start = time.perf_counter()

    def _now(self) -> float:
        el = (time.perf_counter() - self.start) * self.speed
        if self.loop and self.duration > 0:
            el %= self.duration
        return self.t0 + el

    def latest(self) -> Optional[PlayerState]:
        i = bisect.bisect_right(self.times, self._now())
        return self.states[max(0, i - 1)]

    def sample(self, delay: float = 0.0) -> Optional[PlayerState]:
        return _sample_sorted(self.states, self.times, self._now())

    def stats(self) -> dict:
        return {"source": self.path, "frames": len(self.states), "duration_s": round(self.duration, 2)}


class UdpReceiver(StateSource):
    """Listens for PlayerState datagrams in a background thread.

    Stale or duplicate packets (seq not newer) are dropped. sample(delay)
    renders `delay` seconds in the past and interpolates between the two
    packets around that instant, which hides jitter at the cost of latency.
    """

    def __init__(self, port: int = DEFAULT_PERCEPTION_PORT, host: str = "0.0.0.0", buffer: int = 120):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.settimeout(0.2)
        self.port = port
        self._lock = threading.Lock()
        self._buf: deque = deque(maxlen=buffer)       # (recv_time, state)
        self._offsets: deque = deque(maxlen=buffer)   # recv_time - sender t
        self._new: deque = deque(maxlen=10000)        # every accepted state, for drain()
        self._last_seq = {}
        self.received = 0
        self.dropped_stale = 0
        self.decode_errors = 0
        self.lost = 0
        self.last_error = ""
        self._running = True
        self._thread = threading.Thread(target=self._run, name=f"udp-rx-{port}", daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            try:
                data, _ = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            now = time.perf_counter()
            try:
                s = PlayerState.from_bytes(data)
            except Exception as e:  # never let a bad packet kill the thread
                self.decode_errors += 1
                self.last_error = str(e)
                continue
            with self._lock:
                last = self._last_seq.get(s.player_id)
                gap = now - self._buf[-1][0] if self._buf else 0.0
                # a sender restart shows up as seq jumping back, after a silence or by a lot
                restarted = last is not None and s.seq <= last and (gap > 1.0 or s.seq < last - 1000)
                if last is not None and s.seq <= last and not restarted:
                    self.dropped_stale += 1
                    continue
                if restarted:
                    self._buf.clear()
                    self._offsets.clear()
                elif last is not None and s.seq > last + 1:
                    self.lost += s.seq - last - 1
                self._last_seq[s.player_id] = s.seq
                self._buf.append((now, s))
                self._new.append(s)
                self._offsets.append(now - s.t)
                self.received += 1

    def latest(self) -> Optional[PlayerState]:
        with self._lock:
            return self._buf[-1][1] if self._buf else None

    def drain(self) -> List[PlayerState]:
        """Every state accepted since the last call, oldest first (for recording)."""
        with self._lock:
            out = list(self._new)
            self._new.clear()
        return out

    def age(self) -> float:
        """Seconds since the last packet arrived (inf if none)."""
        with self._lock:
            return time.perf_counter() - self._buf[-1][0] if self._buf else float("inf")

    def sample(self, delay: float = 0.05) -> Optional[PlayerState]:
        with self._lock:
            if not self._buf:
                return None
            offset = min(self._offsets)  # best estimate of clock offset (least delayed packet)
            states = [s for _, s in self._buf]
        target = time.perf_counter() - offset - delay
        return _sample_sorted(states, [s.t for s in states], target)

    def stats(self) -> dict:
        return {"port": self.port, "received": self.received, "lost": self.lost,
                "stale": self.dropped_stale, "decode_errors": self.decode_errors}

    def close(self) -> None:
        self._running = False
        try:
            self.sock.close()
        finally:
            self._thread.join(timeout=1.0)


class UdpSender:
    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PERCEPTION_PORT):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sent = 0

    def send(self, state: PlayerState) -> int:
        data = state.to_bytes()
        if len(data) > MAX_DATAGRAM:
            raise ValueError(f"PlayerState is {len(data)} bytes, limit is {MAX_DATAGRAM}")
        self.sock.sendto(data, self.addr)
        self.sent += 1
        return len(data)

    def close(self) -> None:
        self.sock.close()


def make_source(spec: str, loop: bool = True, speed: float = 1.0) -> StateSource:
    """'udp:5005', 'udp:0.0.0.0:5005' or a path to a .jsonl recording."""
    if spec.startswith("udp:"):
        host, port = parse_addr(spec[4:], default_host="0.0.0.0")
        return UdpReceiver(port=port, host=host)
    return FileReplaySource(spec, loop=loop, speed=speed)


def stream_states(states: List[PlayerState], sender: UdpSender, speed: float = 1.0,
                  loop: bool = False, player_id: Optional[int] = None, on_send=None) -> None:
    """Send states with their original timing. Rewrites t and seq so receivers see a clean, monotonic stream."""
    if not states:
        return
    seq = 0
    t_base = 0.0
    duration = states[-1].t - states[0].t
    period = duration / max(1, len(states) - 1)
    start = time.perf_counter()
    while True:
        t0 = states[0].t
        for s in states:
            local_t = t_base + (s.t - t0)
            wait = start + local_t / speed - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            out = PlayerState.from_dict(s.to_dict())
            out.t = local_t
            out.seq = seq
            if player_id is not None:
                out.player_id = player_id
            n = sender.send(out)
            if on_send:
                on_send(out, n)
            seq += 1
        if not loop:
            return
        t_base += duration + period
