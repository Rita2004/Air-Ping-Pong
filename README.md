# Air Pong - webcam ping pong with your index finger

Tested on Python 3.12 with mediapipe 0.10.21. Two ways to play:
1. **Desktop game** (`game.py`) - smoothest, recommended.
2. **Browser game** (`web_app.py`, Streamlit) - shareable web demo.

## Setup
```
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python check_setup.py            # must say OK for everything
```
Do NOT also install `opencv-python` - mediapipe brings its own OpenCV and two copies conflict.

## Desktop game
```
python game.py                   # python game.py 1 -> use second camera
```
Menu: click Vs Computer / 2 Players (or press 1 / 2).
- Vs Computer: one finger anywhere, you are the left paddle.
- 2 Players: one person per half of the camera view.
- First to 10 wins. Keys: R restart, M menu, F fullscreen, Esc quit. No camera = mouse controls left paddle.

## Browser game (Streamlit)
```
streamlit run web_app.py         # open http://localhost:8501 -> press START, allow camera
```
Mode + Restart are in the sidebar. Deploy free: push to GitHub (keep requirements.txt + packages.txt at root),
share.streamlit.io -> main file `web_app.py`, Python 3.11/3.12. Video is processed on the server, so expect lag.
If video never starts online, add a TURN server in Streamlit secrets: TURN_URL, TURN_USER, TURN_PASS.

## Troubleshooting
- "Camera not found": close other apps using the camera; Windows Settings -> Privacy -> Camera -> allow desktop apps.
- Tracking jumpy: more light, hand clearly visible, ~1.5 m from camera.
- Anything else: run `python check_setup.py` and send me the output.
