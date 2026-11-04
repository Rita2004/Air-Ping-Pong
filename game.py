"""Air Pong - webcam ping pong in Python.
Your index fingertip is the paddle (MediaPipe Hands + OpenCV capture + pygame rendering).
Run:  python game.py        (optional camera index:  python game.py 1)
"""
import sys, math, random, threading, time
import cv2, numpy as np, pygame
import mediapipe as mp

W, H, WIN = 1280, 720, 10
CYAN, PINK, INK, PAPER = (39, 232, 255), (255, 61, 139), (7, 11, 28), (234, 246, 255)
PW, PH = 16, 144
PX = (80, W - 80)


# ---------------------------------------------------------------- camera thread
def make_hands():
    try:
        mod = mp.solutions.hands
    except AttributeError:                       # some installs need the explicit import
        from mediapipe.python.solutions import hands as mod
    return mod.Hands(max_num_hands=2, model_complexity=1, min_detection_confidence=.6, min_tracking_confidence=.5)


def open_camera(src):
    """Open a webcam (index) or video file (path). Tries several backends on Windows."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win") and isinstance(src, int) else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(src, be)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            for _ in range(30):                                  # some cameras need a moment to warm up
                ok, _f = cap.read()
                if ok: return cap
                time.sleep(.05)
        cap.release()
    return None


class Tracker(threading.Thread):
    """Reads the webcam, finds index fingertips, keeps the latest dimmed frame."""
    def __init__(self, cam=0):
        super().__init__(daemon=True)
        self.frame, self.fingers, self.fid, self.running, self.err, self.cap, self.hands = None, [], 0, True, "", None, None
        try:
            self.cap = open_camera(cam)
            if self.cap is None: self.err = "Camera not found or in use by another app"
            else: self.hands = make_hands()
        except Exception as e:
            self.err = f"Hand tracking failed to start: {e}"
        self.ok = self.cap is not None and self.hands is not None

    def run(self):
        try:
            while self.running and self.ok:
                ok, img = self.cap.read()
                if not ok:
                    time.sleep(.01); continue
                img = cv2.flip(img, 1)                               # mirror view
                h, w = img.shape[:2]                                 # centre-crop to 16:9
                if w * 9 > h * 16:
                    nw = h * 16 // 9; img = img[:, (w - nw) // 2:(w + nw) // 2]
                else:
                    nh = w * 9 // 16; img = img[(h - nh) // 2:(h + nh) // 2]
                img = cv2.resize(img, (W, H))
                rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                res = self.hands.process(rgb)
                self.fingers = [(l.landmark[8].x, l.landmark[8].y) for l in (res.multi_hand_landmarks or [])]
                self.frame = (rgb * .4).astype(np.uint8)             # darken so the game pops
                self.fid += 1
        except Exception as e:
            self.err = f"Tracking stopped: {e}"; self.ok = False

    def stop(self):
        self.running = False; time.sleep(.1)
        if self.cap is not None: self.cap.release()


def beep(freq, dur=.08, vol=.25):
    n = int(44100 * dur); t = np.arange(n) / 44100
    wave = np.sign(np.sin(2 * np.pi * freq * t)) * np.linspace(1, 0, n) ** 2 * vol
    return pygame.sndarray.make_sound((wave * 32767).astype(np.int16))


# ---------------------------------------------------------------- game
class Game:
    def __init__(self, cam=0):
        pygame.mixer.pre_init(44100, -16, 1, 512); pygame.init()
        self.screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
        pygame.display.set_caption("Air Pong")
        self.clock = pygame.time.Clock()
        mk = lambda s: pygame.font.SysFont("segoeui,helveticaneue,arial", s, bold=True)
        self.f_huge, self.f_big, self.f_mid, self.f_small = mk(210), mk(80), mk(30), mk(20)
        self.tr = Tracker(cam); self.tr.start()
        try:
            self.snd = dict(hit=beep(660), hit2=beep(520), wall=beep(300, .05), lose=beep(180, .3), win=beep(880, .4))
        except Exception:
            self.snd = None
        self.state, self.mode, self.fid, self.bg = "menu", None, -1, None
        self.pad = [dict(y=H / 2, t=H / 2, seen=0.0) for _ in range(2)]
        self.score, self.parts, self.trail, self.flash, self.fingers, self.winner = [0, 0], [], [], 0, [], None
        self.btn = {}

    def play(self, name):
        if self.snd: self.snd[name].play()

    # ---- state changes
    def new_game(self, mode):
        self.mode, self.score, self.state = mode, [0, 0], "play"
        for p in self.pad: p["y"] = p["t"] = H / 2
        self.serve(random.choice((-1, 1)))

    def serve(self, d):
        self.ball = dict(x=W / 2, y=H / 2, vx=d * 540, vy=random.uniform(-.25, .25) * H, r=16)
        self.trail, self.serve_t = [], 1.0

    def finish(self, s):
        self.state, self.winner = "over", s; self.play("win")

    # ---- update
    def update(self, dt):
        if self.tr.fid != self.fid and self.tr.frame is not None:           # new camera frame
            self.fid = self.tr.fid
            self.bg = pygame.image.frombuffer(self.tr.frame.tobytes(), (W, H), "RGB")
        self.fingers = list(self.tr.fingers)
        now = time.time()
        if self.state == "play":
            for i, (x, y) in enumerate(self.fingers):
                side = 0 if self.mode == "cpu" else (0 if x < .5 else 1)
                if self.mode == "cpu" and i > 0: break                       # vs CPU: first hand only
                self.pad[side]["t"] = min(1, max(0, (y - .12) / .76)) * H    # use middle of frame for full reach
                self.pad[side]["seen"] = now
            if self.mode == "cpu" and not self.tr.ok:                        # no camera: mouse fallback
                self.pad[0]["t"] = pygame.mouse.get_pos()[1]; self.pad[0]["seen"] = now
            if self.mode == "cpu":                                           # computer opponent
                b, p = self.ball, self.pad[1]
                goal, ms = (b["y"], 450) if b["vx"] > 0 else (H / 2, 180)
                p["t"] += max(-ms * dt, min(ms * dt, goal - p["t"]))
        for p in self.pad:
            p["t"] = min(H - PH / 2, max(PH / 2, p["t"]))
            p["y"] += (p["t"] - p["y"]) * min(1, dt * 20)
        for q in self.parts: q[0] += q[2] * dt; q[1] += q[3] * dt; q[4] -= dt
        self.parts = [q for q in self.parts if q[4] > 0]
        self.flash = max(0, self.flash - dt)
        if self.state != "play": return
        if self.serve_t > 0: self.serve_t -= dt; return
        b = self.ball
        self.trail.append((b["x"], b["y"])); self.trail = self.trail[-14:]
        b["x"] += b["vx"] * dt; b["y"] += b["vy"] * dt
        if b["y"] < b["r"]: b["y"], b["vy"] = b["r"], abs(b["vy"]); self.play("wall")
        if b["y"] > H - b["r"]: b["y"], b["vy"] = H - b["r"], -abs(b["vy"]); self.play("wall")
        for i in (0, 1):
            d = 1 if i == 0 else -1
            incoming = b["vx"] * d < 0
            if incoming and abs(b["x"] - PX[i]) < PW / 2 + b["r"] and abs(b["y"] - self.pad[i]["y"]) < PH / 2 + b["r"]:
                off = (b["y"] - self.pad[i]["y"]) / (PH / 2)
                sp = min(math.hypot(b["vx"], b["vy"]) * 1.07, 1500); a = off * .85
                b["vx"], b["vy"] = d * sp * math.cos(a), sp * math.sin(a)
                b["x"] = PX[i] + d * (PW / 2 + b["r"] + 1)
                for _ in range(18):
                    an, s = random.uniform(0, 6.28), random.uniform(80, 320)
                    self.parts.append([b["x"], b["y"], math.cos(an) * s, math.sin(an) * s, .5, CYAN if i == 0 else PINK])
                self.flash = .12; self.play("hit" if i == 0 else "hit2")
        if b["x"] < -40 or b["x"] > W + 40:
            s = 0 if b["x"] > W / 2 else 1
            self.score[s] += 1; self.play("lose")
            if self.score[s] >= WIN: self.finish(s)
            else: self.serve(1 if s == 1 else -1)

    # ---- drawing helpers
    def text(self, s, font, col, center, alpha=255):
        t = font.render(s, True, col); t.set_alpha(alpha); self.screen.blit(t, t.get_rect(center=center))

    def button(self, name, rect, label, col, ghost=False):
        r = pygame.Rect(rect); self.btn[name] = r
        hover = r.collidepoint(pygame.mouse.get_pos()); rr = r.inflate(8, 8) if hover else r
        if ghost:
            pygame.draw.rect(self.screen, PAPER, rr, 2, border_radius=14); self.text(label, self.f_small, PAPER, rr.center)
        else:
            pygame.draw.rect(self.screen, col, rr, border_radius=14); self.text(label, self.f_small if r.h < 50 else self.f_mid, INK, rr.center)

    def panel(self, rect):
        s = pygame.Surface((rect[2], rect[3]), pygame.SRCALPHA)
        pygame.draw.rect(s, (*INK, 215), s.get_rect(), border_radius=24)
        pygame.draw.rect(s, (*CYAN, 120), s.get_rect(), 2, border_radius=24); self.screen.blit(s, rect[:2])

    def draw(self):
        scr, self.btn = self.screen, {}
        if self.bg: scr.blit(self.bg, (0, 0))
        else: scr.fill(INK)
        fx = pygame.Surface((W, H), pygame.SRCALPHA)                         # translucent / glow layer
        fx.fill((*CYAN, 14), (0, 0, W // 2, H)); fx.fill((*PINK, 14), (W // 2, 0, W // 2, H))
        scr.blit(fx, (0, 0))
        for y in range(0, H, 46): pygame.draw.line(scr, (235, 245, 255), (W // 2, y), (W // 2, y + 24), 3)
        pygame.draw.rect(scr, (255, 255, 255) if self.flash else (110, 120, 150), (0, 0, W, H), 4)
        for s, x, c in ((0, W * .3, CYAN), (1, W * .7, PINK)):
            self.text(str(self.score[s]), self.f_huge, c, (x, H // 2), 120)
        names = ("YOU", "COMPUTER") if self.mode == "cpu" else ("PLAYER 1", "PLAYER 2")
        self.text(names[0], self.f_small, PAPER, (W * .3, H - 40), 200); self.text(names[1], self.f_small, PAPER, (W * .7, H - 40), 200)

        if self.state in ("play", "over"):
            fx = pygame.Surface((W, H), pygame.SRCALPHA)
            for i, c in ((0, CYAN), (1, PINK)):
                r = pygame.Rect(0, 0, PW, PH); r.center = (PX[i], self.pad[i]["y"])
                for g in range(6, 0, -1): pygame.draw.rect(fx, (*c, 22), r.inflate(g * 8, g * 8), border_radius=20)
                pygame.draw.rect(fx, c, r, border_radius=8)
            b = self.ball
            for k, (x, y) in enumerate(self.trail):
                pygame.draw.circle(fx, (255, 255, 255, int(90 * k / len(self.trail))), (x, y), max(1, int(b["r"] * k / len(self.trail))))
            br = b["r"] * (1 + .2 * math.sin(self.serve_t * 20) if self.serve_t > 0 else 1)
            for g in range(5, 0, -1): pygame.draw.circle(fx, (255, 255, 255, 25), (b["x"], b["y"]), br + g * 7)
            pygame.draw.circle(fx, (255, 255, 255), (b["x"], b["y"]), br)
            for q in self.parts: pygame.draw.rect(fx, (*q[5], int(255 * min(1, q[4] * 2))), (q[0], q[1], 5, 5))
            for i, (x, y) in enumerate(self.fingers):                         # fingertip rings
                side = 0 if self.mode == "cpu" else (0 if x < .5 else 1)
                pygame.draw.circle(fx, CYAN if side == 0 else PINK, (x * W, y * H), 18, 3)
            scr.blit(fx, (0, 0))
            if self.tr.ok:
                for i in range(1 if self.mode == "cpu" else 2):
                    if time.time() - self.pad[i]["seen"] > 1.2:
                        self.text("Show your index finger", self.f_small, PAPER, (W * (.25 + .5 * i), 70))
        if self.state == "play":
            self.button("restart", (W // 2 - 112, 14, 104, 38), "Restart", CYAN)
            self.button("menu", (W // 2 + 8, 14, 104, 38), "Menu", CYAN, ghost=True)
        elif self.state == "menu":
            self.panel((W // 2 - 340, 150, 680, 420))
            self.text("Air Pong", self.f_big, CYAN, (W // 2, 235))
            self.text("Your index finger is the paddle. First to 10 wins.", self.f_small, PAPER, (W // 2, 300))
            self.button("cpu", (W // 2 - 300, 350, 280, 64), "Vs Computer", CYAN)
            self.button("2p", (W // 2 + 20, 350, 280, 64), "2 Players", PINK)
            for k, l in enumerate(("Vs Computer: one finger, anywhere. You are the left paddle.",
                                   "2 Players: one person per half of the camera view.",
                                   "Keys: R restart   M menu   F fullscreen   Esc quit")):
                self.text(l, self.f_small, PAPER, (W // 2, 455 + k * 30), 170)
            if not self.tr.ok: self.text((self.tr.err or "No camera") + " - mouse controls the left paddle", self.f_small, PINK, (W // 2, 540))
        else:
            self.panel((W // 2 - 300, 200, 600, 300))
            w = self.winner
            msg = ("You win!" if w == 0 else "Computer wins") if self.mode == "cpu" else ("Player 1 wins!" if w == 0 else "Player 2 wins!")
            self.text(msg, self.f_big, CYAN if w == 0 else PINK, (W // 2, 270))
            self.text(f"Final score {self.score[0]} - {self.score[1]}", self.f_mid, PAPER, (W // 2, 340))
            self.button("again", (W // 2 - 220, 400, 200, 56), "Play again", CYAN)
            self.button("menu", (W // 2 + 20, 400, 200, 56), "Menu", CYAN, ghost=True)
        pygame.display.flip()

    # ---- main loop
    def run(self):
        while True:
            dt = min(.05, self.clock.tick(60) / 1000)
            for e in pygame.event.get():
                if e.type == pygame.QUIT: return
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        if self.state == "menu": return
                        self.state = "menu"
                    elif e.key == pygame.K_m: self.state = "menu"
                    elif e.key == pygame.K_r and self.mode: self.new_game(self.mode)
                    elif e.key == pygame.K_f: pygame.display.toggle_fullscreen()
                    elif e.key == pygame.K_1 and self.state == "menu": self.new_game("cpu")
                    elif e.key == pygame.K_2 and self.state == "menu": self.new_game("2p")
                if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    for n, r in self.btn.items():
                        if r.collidepoint(e.pos):
                            if n in ("cpu", "2p"): self.new_game(n)
                            elif n in ("restart", "again"): self.new_game(self.mode)
                            elif n == "menu": self.state = "menu"
                            break
            self.update(dt); self.draw()


if __name__ == "__main__":
    g = Game(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    try: g.run()
    finally: g.tr.stop(); pygame.quit()
