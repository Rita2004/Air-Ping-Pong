# 3D ping-pong with webcam gestures (INF573)

Dev A builds perception (webcam to `PlayerState`), Dev B builds the game (3D, physics, networking, animation). Both sides only talk through `PlayerState` (spec in [docs/PROTOCOL.md](docs/PROTOCOL.md)), and Dev B works against recorded or synthetic streams until the tracker is ready.

![viewer driven by the mock stream](docs/viewer.png)

## Stack (decided in week 1)

- Python 3.12 or 3.13 on both PCs. Ursina 8.3 needs at least 3.12.
- Ursina 8.3.0 (on Panda3D) for the 3D game.
- MediaPipe 1.2.3 for hands, pose and face. Version 1.x only has the Tasks API: `mp.solutions` no longer exists, so most online tutorials do not apply. Each task loads a `.task` model file (`tools.download_models`).
- OpenCV comes with MediaPipe as `opencv-contrib-python`. Do not install `opencv-python` next to it.
- Networking: standard library `socket`, UDP, JSON. Tests: standard library `unittest`. Nothing else to install for now; Dev A adds PyTorch when the gesture models start.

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

```powershell
python -m tools.download_models                  # hand, pose (lite), face
python -m perception.hand_sender --show          # webcam, sends to 127.0.0.1:5005
python -m tools.record --port 5005               # check rate, loss, gestures
python -m tools.record --port 5005 --out recordings/session_01.jsonl
```

`hand_sender` is a skeleton: rough position from the image, orientation from the palm, no filter, no gesture. The `TODO(Dev A, step N)` markers show where filtering, the arm, gestures and the face plug in. Real recordings you capture go straight to Dev B through `tools.replay`.

## Layout

```
pong3d/protocol.py      PlayerState, frames, quaternion helpers, validation
pong3d/transport.py     UDP sender/receiver, .jsonl files, make_source()
pong3d/mock.py          synthetic swings: forehand, backhand, smash
tools/                  mock_generate, replay, record, download_models
game3d/viewer.py        Ursina smoke test: table, paddle, arm, HUD
perception/hand_sender.py  webcam -> Hand Landmarker -> UDP skeleton
recordings/             mock_swings.jsonl (120 s), mock_swings_lefty.jsonl (60 s)
docs/PROTOCOL.md        the message spec
tests/                  18 unit tests (protocol, mock, UDP loopback, geometry)
```

## Week 1 status

Done: message agreed and frozen as v1, stack chosen and pinned, mock generator, recorder and replayer, a viewer proving the game side consumes the stream, a tracker skeleton proving the perception side produces it.

Next (week 2): Dev A turns `hand_sender` into a calibrated, filtered tracker and adds the arm from Pose, then records the swing dataset. Dev B replaces the viewer with the real scene and ball physics, still fed by `mock_swings.jsonl`.
