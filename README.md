# Air Ping-Pong

Table tennis in 3D, played with a laptop webcam. A see-through avatar copies your body, the paddle follows your hand, and you play against a computer opponent.

Isis Komguem & Rita Gayitmazova — INF573 Image Analysis and Computer Vision, École polytechnique, 2026.

The method, design choices and results are in the project report. This file only explains how to run the code.

## Requirements

- Windows, macOS or Linux, with a webcam (not needed for the mouse and bot modes)
- Python **3.12** (Ursina needs 3.12 or newer)

## Install (once)

Run every command from this folder, the one that contains `play.py`.

**Windows (PowerShell)**

```powershell
conda deactivate                          # only if your prompt starts with (base)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1                # if refused: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements.txt
python -m tools.download_models           # hand and pose models -> models/
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tools.download_models
```

Check that everything works (no webcam or window needed):

```bash
python -m unittest discover -s tests -t .
```

## Play

```bash
python play.py            # with the webcam
python play.py --mouse    # no webcam: move the mouse, hold the left button to swing
python play.py --bot      # no webcam: watch the automatic player
```

Options: `--camera 1` if the wrong webcam opens, `--left-handed`.

**With the webcam**

1. Stand 1.5–2 m from the camera, in a lit room, so it sees you from your head to your hips.
2. Stand in the middle and keep still for a moment: that spot becomes the middle of the table.
3. Move your arm: the blue avatar copies it and holds the paddle. Bring the paddle onto the ring where the ball will arrive, and swing forward through the ball.
4. **Raise your free hand** above your shoulder for 1 second to switch the aim help on or off (on by default).

| Key | Action |
|---|---|
| `SPACE` | re-center (if you moved, or another person plays) |
| `B` | body on / off |
| `T` | target ring on / off |
| `R` | restart |
| `Esc` | quit |

## Optional tools

```bash
python -m tools.calibrate                          # 7-pose calibration per player (instead of the quick setup)
python -m tools.jitter --live                      # measure tracker noise and lag, filter off vs on
python -m tools.record_gestures --player NAME      # record strokes for the classifier
python -m tools.train_gestures                     # train and evaluate the stroke classifier
python -m perception.hand_sender --show            # run the tracker alone, with a preview window
```

No webcam? `python -m tools.synth_raw --out data/gestures/synthetic_1` generates synthetic landmarks that the tracker and the tools can replay (`--raw`, `--synthetic`, `--include-synthetic`). They test the code; they are not measurements.

## Project layout

```
play.py        one command: starts the tracker and the game
perception/    the tracker: webcam → MediaPipe → calibrated, filtered pose → UDP
game3d/        the game: avatar, ball physics, opponent, scene (Ursina)
pong3d/        the message shared by both (PlayerState) and the UDP transport
tools/         calibration, measurements, stroke dataset and training, replay
tests/         unit tests
docs/          ARCHITECTURE.md, PROTOCOL.md, EVALUATION.md
```

## Troubleshooting

- **`No module named 'cv2'` (or mediapipe, sklearn):** the packages went to another Python. Run `conda deactivate`, activate `.venv` again, and reinstall the requirements. Do not install `opencv-python` next to `opencv-contrib-python`.
- **Wrong camera, or a black camera picture:** try `--camera 1`, and close other apps that use the webcam (Teams, Zoom, the browser).
- **Windows blocks a MediaPipe or Panda3D DLL** ("Application Control policy"): that is Smart App Control (Windows Security → App & browser control). Turn it off only if you get this error, since some Windows versions cannot turn it back on.
- **Windows Firewall asks about Python:** allow private networks; the tracker and the game talk over UDP on your own PC.
- **"waiting for the tracker":** start the game with `python play.py`, not `game3d.game` alone.
- **Paddle shaky:** more light, plain background. **Paddle disappears:** your hand left the picture (watch the camera view in the corner). **Not smooth:** check the fps the tracker prints; close other programs if it is below about 20.
