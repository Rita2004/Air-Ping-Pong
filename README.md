# 3D ping-pong with webcam gestures (INF573)

Dev A builds perception (webcam to `PlayerState`), Dev B builds the game (3D, physics, networking, animation). Both sides only talk through `PlayerState` (spec in [docs/PROTOCOL.md](docs/PROTOCOL.md)), and Dev B works against recorded or synthetic streams until the tracker is ready.

![viewer driven by the mock stream](docs/viewer.png)


## Quick demo (no calibration needed)

```powershell
python -m pip install -r requirements.txt
python demo.py               # with a webcam
python demo.py --no-camera   # without a webcam: recorded swings in the 3D view
```

With the webcam, two windows open: the camera picture and the 3D table. Hold your paddle hand still in front of you at waist height for 1 second; that spot becomes the ready position, then the paddle and arm follow your hand. In the camera window: R sets the ready position again, F switches the smoothing filter, Q quits. `--camera 1` picks another webcam, `--left-handed` for lefties. For better accuracy, run `python -m tools.calibrate` once; the demo then uses that calibration instead.

## Stack (decided in week 1)

- Python 3.12 or 3.13 on both PCs. Ursina 8.3 needs at least 3.12.
- Ursina 8.3.0 (on Panda3D) for the 3D game.
- MediaPipe 1.2.3 for hands, pose and face. Version 1.x only has the Tasks API: `mp.solutions` no longer exists, so most online tutorials do not apply. Each task loads a `.task` model file (`tools.download_models`).
- OpenCV comes with MediaPipe as `opencv-contrib-python`. Do not install `opencv-python` next to it.
- Networking: standard library `socket`, UDP, JSON. Tests: standard library `unittest`. Nothing else to install for now (numpy comes with MediaPipe); Dev A adds PyTorch when the gesture models start.

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt   # not pip.exe: Windows app control blocks it
python -m unittest discover -s tests -t .
```

Run every command from this folder.

## Dev B: work without the tracker

```powershell
python -m game3d.viewer                                    # plays recordings/mock_swings.jsonl
python -m game3d.viewer --speed 0.3 --seek 1.7             # slow motion from the first forehand
```

Same thing over the network, the way the real tracker will feed the game:

```powershell
python -m tools.replay recordings/mock_swings.jsonl --loop   # terminal 1, sends to 127.0.0.1:5005
python -m game3d.viewer --source udp:5005                    # terminal 2
```

More synthetic data (seeds, left-handed player, noise, dropouts):

```powershell
python -m tools.mock_generate --out recordings/mock_long.jsonl --duration 600 --seed 7
python -m tools.mock_generate --stream 127.0.0.1:5005 --left-handed
```

In game code, read any source the same way:

```python
from pong3d.transport import make_source
src = make_source("udp:5005")        # or a .jsonl path
s = src.sample(delay=0.05)           # interpolated PlayerState, None until data arrives
```

## Dev A: send real data

Once per PC:

```powershell
python -m tools.download_models                  # hand, pose (lite), face -> models/
```

Once per player and camera placement (redo it if the camera moves):

```powershell
python -m tools.calibrate                        # add --left-handed for a lefty
```

Seven poses with the paddle hand, each held 1.5 s (SPACE to capture): ready, far left, far right, low, high, back, forward. The tool fits the mapping and shows a top view and a front view of the table with a red dot that follows your hand; press S to save `calib/calibration.json`. How it works is in `perception/mapping.py`: the hand position is measured in camera space, corrected for distance, then each axis is stretched so that your own comfortable reach covers the table (rest position, amplitude and depth come from your poses, not from constants).

Play:

```powershell
python -m perception.hand_sender --show          # terminal 1: webcam -> 127.0.0.1:5005
python -m game3d.viewer --source udp:5005        # terminal 2: see the paddle and the arm
python -m tools.record --port 5005               # or: check rate, loss, arm
```

In the preview, F toggles the One-Euro filter (to see the difference live), M the table minimap, Q quits. `--no-pose` skips MediaPipe Pose (faster, but no arm). The filter is tuned with `--min-cutoff` and `--beta`.

Measure the tremor before and after the filter (for the report):

```powershell
python -m tools.jitter --live                    # 8 s still + 8 s moving, then the table
python -m tools.jitter recordings/jitter_XXXX.jsonl.gz --sweep   # compare filter settings
```

It replays the same frames with the filter off and on and prints a markdown table (tremor and frame-to-frame jitter in mm, rotation jitter, lag in ms, peak speed), plus a per-frame CSV for plots.

Record the gesture dataset (raw hand and body landmarks, one label per stroke):

```powershell
python -m tools.record_gestures --player alice   # 10 forehands, 10 backhands, 10 smashes, 30 s of none
python -m tools.gesture_data summary             # what you have, and what is still missing
python -m tools.gesture_data review data/gestures/alice_YYYYMMDD_HHMMSS   # video + labels, X discards a stroke
python -m tools.gesture_data export              # -> data/gestures/dataset.npz for training
```

The recorder prompts each stroke ("FOREHAND!"), finds the swing in the prompt window from the wrist speed, and stores its start, peak and end; a prompt without a real swing is asked again. Run the default plan 5 times (about 3 minutes each) for 50 of each stroke; more people and lighting conditions make a better classifier. Keys: SPACE pause, X discard the last stroke, Q stop.

No webcam at hand? Everything above also runs on synthetic data:

```powershell
python -m tools.synth_raw                        # data/gestures/synthetic_demo (mock swings as landmarks)
python -m perception.hand_sender --raw data/gestures/synthetic_demo --show --loop
python -m tools.jitter --synthetic
```

Synthetic numbers only check that the tools work; they are not measurements, and `gesture_data` leaves synthetic sessions out unless you name their folder.

Notes for Dev B: the `arm` field is now filled (shoulder, elbow, wrist in the player frame). The wrist always holds the paddle (0.15 m below the blade center along the handle), the bones are 0.30 m and 0.27 m like the mock, and the elbow bends like the real elbow. Because the calibration amplifies the hand's movement, the shoulder leans toward the paddle when the paddle is out of reach. `gesture` stays `none` until the classifier (step 3).

## Layout

```
pong3d/protocol.py      PlayerState, frames, quaternion helpers, validation
pong3d/transport.py     UDP sender/receiver, .jsonl files, make_source()
pong3d/mock.py          synthetic swings: forehand, backhand, smash
game3d/viewer.py        Ursina smoke test: table, paddle, arm, HUD
perception/
  hand_sender.py        the tracker: webcam -> calibrated, filtered PlayerState with arm -> UDP
  capture.py            webcam + Hand and Pose Landmarkers -> RawFrame; preview drawing
  raw.py                RawFrame: raw landmarks, saved as .jsonl(.gz)
  mapping.py            hand features, calibration, paddle orientation, hand choice, arm
  filters.py            One-Euro filter (vector, quaternion)
  pipeline.py           RawFrame -> PlayerState (used live and offline)
  gesture_features.py   classifier features + swing detection (shared by training and live)
  synth.py              synthetic landmarks from the mock swings (tests, demos)
tools/
  calibrate.py          7-pose calibration -> calib/calibration.json
  jitter.py             tremor / lag before and after the filter
  record_gestures.py    gesture dataset recorder (raw landmarks + stroke labels + video)
  gesture_data.py       summary, review, export (.npz) of the gesture dataset
  synth_raw.py          synthetic raw session
  mock_generate, replay, record, download_models
recordings/             mock_swings.jsonl (120 s), mock_swings_lefty.jsonl (60 s)
calib/                  calibration.json (per PC, not in git)
data/gestures/          recorded sessions (videos not in git)
docs/PROTOCOL.md        the message spec
tests/                  43 unit tests (protocol, transport, mock, filter, calibration, arm, dataset tools)
```

## Week 1 status

Done: message agreed and frozen as v1, stack chosen and pinned, mock generator, recorder and replayer, a viewer proving the game side consumes the stream, a tracker skeleton proving the perception side produces it.

## Week 2 status (Dev A)

Done: calibration tool replacing the constants of `hand_sender`, One-Euro filter on position and orientation with a measuring tool (`tools.jitter`), arm from MediaPipe Pose in the `arm` field, paddle hand chosen with Pose when both hands are visible, a raw recorder for the gesture dataset with automatic swing segmentation, plus summary, review and export tools. 23 new tests, all on synthetic landmarks.

To do with the webcam: calibrate, run `tools.jitter --live` and put its table in the report (pick the filter setting from `--sweep`), record the ~50 + 50 + 50 strokes and the none passages.

Next (week 3): train the classifier on `dataset.npz`, then plug it in at `TODO(Dev A, step 3)` in `hand_sender`, using `perception.gesture_features` for the live features.
