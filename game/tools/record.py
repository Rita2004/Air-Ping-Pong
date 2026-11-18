"""Listen for PlayerState on a UDP port, print live stats, optionally record to .jsonl.

    python -m tools.record --port 5005                                   # monitor only
    python -m tools.record --port 5005 --out recordings/session.jsonl    # record
    python -m tools.record --port 5005 --out rec.jsonl --duration 60

Use it to check Dev A's tracker output (rate, loss, gestures) and to capture
real streams that Dev B can then replay with tools.replay.
"""
import argparse
import sys
import time

from pong3d.protocol import FACE_INDEX
from pong3d.transport import UdpReceiver, parse_addr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="5005", help="PORT or HOST:PORT to bind (default 0.0.0.0:5005)")
    ap.add_argument("--out", help="record every received state to this .jsonl file")
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    a = ap.parse_args(argv)

    host, port = parse_addr(a.port, default_host="0.0.0.0")
    rx = UdpReceiver(port=port, host=host)
    out = open(a.out, "w", encoding="utf-8", newline="\n") if a.out else None
    print(f"listening on {host}:{port}{' and recording to ' + a.out if out else ''}, Ctrl+C to stop")

    start = time.perf_counter()
    last_print = start
    last_gid = None
    window = 0
    written = 0
    try:
        while a.duration is None or time.perf_counter() - start < a.duration:
            time.sleep(0.01)
            for s in rx.drain():
                window += 1
                if out:
                    out.write(s.to_json() + "\n")
                    written += 1
                if last_gid is not None and s.gesture_id != last_gid:
                    print(f"  gesture #{s.gesture_id}: {s.gesture.value} ({s.gesture_conf:.2f})")
                last_gid = s.gesture_id
            s = rx.latest()
            now = time.perf_counter()
            if now - last_print >= 1.0:
                st = rx.stats()
                if s is not None:
                    p = s.paddle_pos
                    face = ""
                    if s.face_params:
                        face = (f" blink={s.face_params[FACE_INDEX['eyeBlinkLeft']]:.2f}"
                                f" jaw={s.face_params[FACE_INDEX['jawOpen']]:.2f}")
                    print(f"{window / (now - last_print):5.1f} Hz  recv={st['received']} lost={st['lost']} "
                          f"stale={st['stale']} bad={st['decode_errors']}  "
                          f"paddle=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) "
                          f"track={'y' if s.tracking else 'n'} arm={'y' if s.arm else 'n'}{face}")
                else:
                    print("  waiting for data...")
                window = 0
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        rx.close()
        if out:
            out.close()
            print(f"recorded {written} states to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
