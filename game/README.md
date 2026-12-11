---
noteId: "f7c1fd70f53a11f1a8ad91fe1eab1baa"
tags: []

---

# 3D ping-pong with webcam gestures (INF573)

Dev A builds perception (webcam to `PlayerState`), Dev B builds the game (3D, physics, networking, animation). Both sides only talk through `PlayerState` (spec in [docs/PROTOCOL.md](docs/PROTOCOL.md)), and Dev B works against recorded or synthetic streams until the tracker is ready.

![the game, bot against bot](docs/game.png)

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

## Play (Dev B, week 2)

```powershell
python -m game3d.game                          # you (mouse) against the bot, first to 11
python -m game3d.game --bot hard --assist 0.4  # harder bot, less forgiving
python -m game3d.game --player0 bot            # watch bot against bot
python -m game3d.game --input udp:5005         # your paddle from the webcam tracker
```

Mouse: left and right move the paddle, moving the mouse up pushes it toward the table, so a quick upward flick is a swing. Paddle height follows the ball. Keys: R restart, P pause, Esc quit.

`--assist` (0 to 1, default 0.7) forgives hits that would land just off the table or clip the net, up to `assist x 1.5` m of error; bigger mistakes stand. 0 is pure physics. It keeps the game playable with a mouse and with an approximate tracker.

What is simulated: ITTF ball (40 mm, 2.7 g), gravity, air drag, Magnus force from spin, bounces on table, net, net cord and floor with friction that creates spin, paddle hits computed from the paddle's speed and angle, all integrated at 600 Hz so a fast swing cannot pass through the ball. Rules: serve over own half then the receiver's, let on a net serve, one bounce per side in a rally, volleys and double hits lose the point, 11 points with a 2-point lead, serve every 2 points and every point from 10-10. The bot predicts the bounce, moves at limited speed and returns with a solved shot; easy, normal and hard change its misses and precision.

Game logic (`game3d/match.py` and below) has no Ursina dependency: a whole match runs in the tests.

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
game3d/game.py          the game (Ursina): scene, mouse/UDP paddle, HUD, score
game3d/match.py         game logic: serve sequence, physics, referee, bots, assist
game3d/physics.py       ball flight and collisions (table, net, floor, paddles)
game3d/rules.py         referee: faults, lets, score, serve rotation
game3d/shots.py         trajectory solvers: aim a shot, legal serve, assist, hit point
game3d/bot.py           computer opponent (easy, normal, hard)
game3d/scene.py         shared Ursina pieces: room, table, paddle, arm, ball
game3d/viewer.py        week 1 smoke test: table, paddle, arm, HUD
perception/hand_sender.py  webcam -> Hand Landmarker -> UDP skeleton
recordings/             mock_swings.jsonl (120 s), mock_swings_lefty.jsonl (60 s)
docs/PROTOCOL.md        the message spec
tests/                  35 unit tests (protocol, mock, UDP, geometry, physics, rules, shots, match)
```
![alt text](image.png)
## Week 1 status

Done: message agreed and frozen as v1, stack chosen and pinned, mock generator, recorder and replayer, a viewer proving the game side consumes the stream, a tracker skeleton proving the perception side produces it.

Week 2, Dev B, done: steps 1 and 2 of the plan, a lit 3D scene, ball physics, rules and score, a bot so the game is playable on one PC.

Next for Dev B (week 3): step 3 (paddle and arm rendering from Dev A's angles, two-bone IK) and step 4 (swing animations triggered by `gesture_id`, blended toward the ball). Dev A: calibrated, filtered tracker, arm from Pose, swing dataset.
