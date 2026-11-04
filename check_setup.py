"""Run this first:  python check_setup.py   -> tells you exactly what is missing / broken."""
import sys, time
print("Python", sys.version.split()[0])
def need(name):
    try:
        m = __import__(name); print(f"  OK  {name} {getattr(m, '__version__', '')}"); return m
    except Exception as e:
        print(f"  FAIL {name}: {e}"); return None
cv2, np, pg, mp = need("cv2"), need("numpy"), need("pygame"), need("mediapipe")
if mp:
    try:
        try: h = mp.solutions.hands
        except AttributeError:
            from mediapipe.python.solutions import hands as h
        hands = h.Hands(max_num_hands=2); hands.process(np.zeros((480, 640, 3), np.uint8)); print("  OK  hand tracking model loads")
    except Exception as e:
        print("  FAIL hand tracking:", e)
if cv2:
    found = []
    for i in range(4):
        be = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        for b in be:
            c = cv2.VideoCapture(i, b)
            if c.isOpened() and c.read()[0]: found.append(i); c.release(); break
            c.release()
    print("  OK  working cameras (index):", found) if found else print("  FAIL no working camera found (close Zoom/Teams/browser tabs using it, check privacy settings)")
print("Done. If everything says OK, run:  python game.py")
