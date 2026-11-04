"""Air Pong - Streamlit edition.
Your browser streams the webcam (WebRTC) to this Python app. MediaPipe finds your index fingertip,
the game is simulated + drawn with OpenCV, and the finished frames are streamed back to the page.
Run:  streamlit run web_app.py
"""
import threading, time, math, random
import av, cv2, numpy as np, streamlit as st
import mediapipe as mp
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

W, H, WIN = 960, 540, 10
CYAN, PINK, WHITE = (255, 232, 39), (139, 61, 255), (255, 255, 255)      # BGR
PW, PH, PXS, BR = 14, 108, (50, W - 50), 12
FONT = cv2.FONT_HERSHEY_DUPLEX


def _mp_hands():
    try:
        return mp.solutions.hands
    except AttributeError:
        from mediapipe.python.solutions import hands
        return hands


def put(img, s, cx, cy, scale, col, th=2):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, th)
    cv2.putText(img, s, (int(cx - w / 2), int(cy + h / 2)), FONT, scale, col, th, cv2.LINE_AA)


class PongProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.hands = _mp_hands().Hands(max_num_hands=2, model_complexity=0,
                                              min_detection_confidence=.6, min_tracking_confidence=.5)
        self.last = time.time()
        self.new_game("Vs Computer")

    # ------------------------------------------------------------ game state
    def new_game(self, mode):
        with self.lock:
            self.mode, self.score, self.over, self.winner = mode, [0, 0], False, 0
            self.pad, self.tgt, self.seen = [H / 2, H / 2], [H / 2, H / 2], [0.0, 0.0]
            self.parts, self.flash = [], 0.0
            self._serve(random.choice((-1, 1)))

    def _serve(self, d):
        self.ball = dict(x=W / 2, y=H / 2, vx=d * 405.0, vy=random.uniform(-.25, .25) * H)
        self.trail, self.serve_t = [], 1.0

    def _update(self, tips, dt, now):
        cpu = self.mode == "Vs Computer"
        for i, (x, y) in enumerate(tips):
            side = 0 if cpu else (0 if x < .5 else 1)
            if cpu and i > 0: break                                        # vs CPU: first hand only
            self.tgt[side] = min(1, max(0, (y - .12) / .76)) * H           # middle of the frame = full reach
            self.seen[side] = now
        b = self.ball
        if cpu and not self.over:                                          # computer opponent
            goal, ms = (b["y"], 340) if b["vx"] > 0 else (H / 2, 135)
            self.tgt[1] += max(-ms * dt, min(ms * dt, goal - self.tgt[1]))
        for i in (0, 1):
            self.tgt[i] = min(H - PH / 2, max(PH / 2, self.tgt[i]))
            self.pad[i] += (self.tgt[i] - self.pad[i]) * min(1, dt * 20)
        for q in self.parts: q[0] += q[2] * dt; q[1] += q[3] * dt; q[4] -= dt
        self.parts = [q for q in self.parts if q[4] > 0]
        self.flash = max(0, self.flash - dt)
        if self.over: return
        if self.serve_t > 0: self.serve_t -= dt; return
        self.trail = (self.trail + [(b["x"], b["y"])])[-12:]
        b["x"] += b["vx"] * dt; b["y"] += b["vy"] * dt
        if b["y"] < BR: b["y"], b["vy"] = BR, abs(b["vy"])
        if b["y"] > H - BR: b["y"], b["vy"] = H - BR, -abs(b["vy"])
        for i in (0, 1):
            d = 1 if i == 0 else -1
            if b["vx"] * d < 0 and abs(b["x"] - PXS[i]) < PW / 2 + BR and abs(b["y"] - self.pad[i]) < PH / 2 + BR:
                off = (b["y"] - self.pad[i]) / (PH / 2)
                sp = min(math.hypot(b["vx"], b["vy"]) * 1.07, 1100); a = off * .85
                b["vx"], b["vy"] = d * sp * math.cos(a), sp * math.sin(a)
                b["x"] = PXS[i] + d * (PW / 2 + BR + 1); self.flash = .12
                for _ in range(16):
                    an, s = random.uniform(0, 6.28), random.uniform(60, 240)
                    self.parts.append([b["x"], b["y"], math.cos(an) * s, math.sin(an) * s, .5, CYAN if i == 0 else PINK])
        if b["x"] < -30 or b["x"] > W + 30:
            s = 0 if b["x"] > W / 2 else 1
            self.score[s] += 1
            if self.score[s] >= WIN: self.over, self.winner = True, s
            else: self._serve(1 if s == 1 else -1)

    # ------------------------------------------------------------ drawing
    def _render(self, img, tips, now):
        out = cv2.convertScaleAbs(img, alpha=.45)                          # dim camera feed
        soft, crisp = np.zeros_like(out), np.zeros_like(out)
        soft[:, :W // 2] = (CYAN[0] // 14, CYAN[1] // 14, CYAN[2] // 14)
        soft[:, W // 2:] = (PINK[0] // 14, PINK[1] // 14, PINK[2] // 14)
        for y in range(0, H, 36): cv2.line(soft, (W // 2, y), (W // 2, y + 18), (200, 200, 200), 3)
        cv2.rectangle(soft, (1, 1), (W - 2, H - 2), WHITE if self.flash else (110, 110, 110), 3)
        put(soft, str(self.score[0]), W * .3, H * .5, 5, CYAN, 8); put(soft, str(self.score[1]), W * .7, H * .5, 5, PINK, 8)
        out = cv2.add(out, soft)
        cpu = self.mode == "Vs Computer"
        names = ("YOU", "COMPUTER") if cpu else ("PLAYER 1", "PLAYER 2")
        put(out, names[0], W * .3, H - 24, .6, WHITE, 1); put(out, names[1], W * .7, H - 24, .6, WHITE, 1)
        for i, c in ((0, CYAN), (1, PINK)):                                # paddles
            y0, y1 = int(self.pad[i] - PH / 2 + PW / 2), int(self.pad[i] + PH / 2 - PW / 2)
            cv2.line(crisp, (PXS[i], y0), (PXS[i], y1), c, PW, cv2.LINE_AA)
            cv2.circle(crisp, (PXS[i], y0), PW // 2, c, -1, cv2.LINE_AA); cv2.circle(crisp, (PXS[i], y1), PW // 2, c, -1, cv2.LINE_AA)
        b = self.ball
        for k, (x, y) in enumerate(self.trail):                            # ball + trail
            v = int(110 * (k + 1) / len(self.trail)); cv2.circle(crisp, (int(x), int(y)), max(2, BR * (k + 1) // len(self.trail)), (v, v, v), -1, cv2.LINE_AA)
        r = int(BR * (1 + .2 * math.sin(self.serve_t * 20))) if self.serve_t > 0 else BR
        cv2.circle(crisp, (int(b["x"]), int(b["y"])), r, WHITE, -1, cv2.LINE_AA)
        for q in self.parts: cv2.circle(crisp, (int(q[0]), int(q[1])), 2, q[5], -1)
        for x, y in tips:                                                  # fingertip rings
            side = 0 if cpu or x < .5 else 1
            cv2.circle(crisp, (int(x * W), int(y * H)), 14, CYAN if side == 0 else PINK, 2, cv2.LINE_AA)
        out = cv2.add(out, cv2.GaussianBlur(crisp, (0, 0), 10))            # glow
        mask = crisp.any(axis=2); out[mask] = crisp[mask]
        for i in range(1 if cpu else 2):                                   # hand hint
            if now - self.seen[i] > 1.2: put(out, "Show your index finger", W * (.25 + .5 * i), 40, .7, WHITE, 1)
        if self.over:
            out = cv2.convertScaleAbs(out, alpha=.35)
            msg = ("You win!" if self.winner == 0 else "Computer wins") if cpu else ("Player 1 wins!" if self.winner == 0 else "Player 2 wins!")
            put(out, msg, W / 2, H * .42, 2.2, CYAN if self.winner == 0 else PINK, 4)
            put(out, f"Final score {self.score[0]} - {self.score[1]}", W / 2, H * .56, 1, WHITE, 2)
            put(out, "Press Restart game in the sidebar", W / 2, H * .66, .7, WHITE, 1)
        return out

    # ------------------------------------------------------------ webrtc callback
    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)                # mirror view
        h, w = img.shape[:2]                                               # centre-crop to 16:9
        if w * 9 > h * 16: nw = h * 16 // 9; img = img[:, (w - nw) // 2:(w + nw) // 2]
        else: nh = w * 9 // 16; img = img[(h - nh) // 2:(h + nh) // 2]
        img = cv2.resize(img, (W, H))
        res = self.hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        tips = [(l.landmark[8].x, l.landmark[8].y) for l in (res.multi_hand_landmarks or [])]
        now = time.time(); dt = min(.05, now - self.last); self.last = now
        with self.lock:
            self._update(tips, dt, now)
            out = self._render(img, tips, now)
        return av.VideoFrame.from_ndarray(out, format="bgr24")


# ---------------------------------------------------------------- Streamlit UI
st.set_page_config(page_title="Air Pong", page_icon="🏓", layout="wide")
st.title("🏓 Air Pong")
st.caption("Webcam ping pong. Your index finger is the paddle. First to 10 wins.")

with st.sidebar:
    mode = st.radio("Game mode", ["Vs Computer", "2 Players"])
    restart = st.button("Restart game", use_container_width=True)
    st.markdown("**Vs Computer**: raise one finger anywhere, you are the left paddle.\n\n"
                "**2 Players**: one person per half of the camera view.\n\n"
                "Click **START** under the video and allow camera access. Good light helps a lot.")

ice = [{"urls": ["stun:stun.l.google.com:19302"]}]
try:   # optional TURN server (see README) for networks where plain STUN fails
    ice.append({"urls": [st.secrets["TURN_URL"]], "username": st.secrets["TURN_USER"], "credential": st.secrets["TURN_PASS"]})
except Exception:
    pass

ctx = webrtc_streamer(
    key="air-pong", mode=WebRtcMode.SENDRECV, video_processor_factory=PongProcessor,
    rtc_configuration={"iceServers": ice}, async_processing=True,
    media_stream_constraints={"video": {"width": {"ideal": 960}, "height": {"ideal": 540}}, "audio": False},
    video_html_attrs={"style": {"width": "100%", "borderRadius": "12px"}, "controls": False, "autoPlay": True, "muted": True},
)
if ctx.video_processor and (restart or ctx.video_processor.mode != mode):
    ctx.video_processor.new_game(mode)
