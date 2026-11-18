"""Generate a synthetic PlayerState stream, to a .jsonl file or live over UDP.

    python -m tools.mock_generate --out recordings/mock_swings.jsonl --duration 120
    python -m tools.mock_generate --stream 127.0.0.1:5005           # live, loops forever
"""
import argparse
import sys

from pong3d.mock import generate_session, swing_schedule
from pong3d.transport import UdpSender, parse_addr, save_jsonl, stream_states


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write a .jsonl recording here")
    ap.add_argument("--stream", metavar="HOST:PORT", help="send live over UDP instead (loops)")
    ap.add_argument("--duration", type=float, default=120.0, help="seconds (default 120)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--noise", type=float, default=0.003, help="position jitter std, meters")
    ap.add_argument("--dropout", type=float, default=0.01, help="chance per frame of losing the hand")
    ap.add_argument("--player-id", type=int, default=0, choices=(0, 1))
    ap.add_argument("--no-face", action="store_true")
    a = ap.parse_args(argv)
    if not a.out and not a.stream:
        ap.error("give --out FILE or --stream HOST:PORT")

    states = generate_session(duration=a.duration, fps=a.fps, seed=a.seed, left_handed=a.left_handed,
                              noise=a.noise, dropout_rate=a.dropout, player_id=a.player_id,
                              with_face=not a.no_face)
    events = swing_schedule(states)
    if a.out:
        n = save_jsonl(states, a.out)
        counts = {}
        for _, g in events:
            counts[g] = counts.get(g, 0) + 1
        print(f"wrote {n} states ({a.duration:.0f} s at {a.fps:.0f} Hz) to {a.out}; swings: {counts}")
    if a.stream:
        host, port = parse_addr(a.stream)
        tx = UdpSender(host, port)
        print(f"streaming to {host}:{port} at {a.fps:.0f} Hz, Ctrl+C to stop")
        last_id = [None]

        def on_send(s, n):
            if last_id[0] is not None and s.gesture_id != last_id[0]:
                print(f"  t={s.t:7.2f}  {s.gesture.value}")
            last_id[0] = s.gesture_id

        try:
            stream_states(states, tx, loop=True, on_send=on_send)
        except KeyboardInterrupt:
            pass
        finally:
            tx.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
