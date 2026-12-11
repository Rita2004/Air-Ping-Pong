"""Replay a .jsonl recording over UDP with its original timing.

    python -m tools.replay recordings/mock_swings.jsonl --to 127.0.0.1:5005 --loop
    python -m tools.replay recordings/session.jsonl --speed 0.5      # slow motion

t and seq are rewritten so the receiver sees one clean monotonic stream,
even across loops.
"""
import argparse
import sys

from pong3d.transport import UdpSender, load_jsonl, parse_addr, stream_states


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--to", default="127.0.0.1:5005", metavar="HOST:PORT")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--player-id", type=int, choices=(0, 1), help="override player_id")
    a = ap.parse_args(argv)

    states = load_jsonl(a.file)
    host, port = parse_addr(a.to)
    tx = UdpSender(host, port)
    dur = states[-1].t - states[0].t
    print(f"replaying {len(states)} states ({dur:.1f} s) to {host}:{port}"
          f"{' in a loop' if a.loop else ''}, Ctrl+C to stop")
    try:
        stream_states(states, tx, speed=a.speed, loop=a.loop, player_id=a.player_id)
    except KeyboardInterrupt:
        pass
    finally:
        tx.close()
    print(f"sent {tx.sent} messages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
