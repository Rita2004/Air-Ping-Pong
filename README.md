# pong3d: table tennis with your webcam

A computer vision project (2 students). A webcam watches your hand and body; MediaPipe finds the landmarks; we turn them into a calibrated, filtered 3D paddle pose plus a stroke label (forehand, backhand, smash); a 3D game uses them to play table tennis against a computer opponent.

```
 webcam ──> MediaPipe Hand + Pose ──> calibration ──> One-Euro filter ──> paddle pose + arm ─┐
 (perception/, Dev A)               └─> stroke classifier (forehand / backhand / smash) ───────┤ PlayerState
                                                                                             │ JSON over UDP :5005
 3D game (game3d/, Dev B) <── ball physics, computer opponent, scoring <─────────────────────┘
```

![the game](docs/game.png)

Two processes talking over UDP: the tracker and the game can be developed, tested and replayed separately (`docs/PROTOCOL.md`).

Architecture, with diagrams of the deep learning, computer vision and machine learning stages: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 1. Install (Windows, PowerShell)

Python 3.12 (the version we use on Windows). From the `game` folder:

```powershell
conda deactivate                          # only if your prompt shows (base): do not mix Conda and venv
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1                # if refused: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t . # 102 tests, all should pass
python -m tools.download_models           # hand and pose models -> models/
```

## 2. Play

```powershell
python play.py --bot       # no webcam: watch the automatic player (checks the game works)
python play.py --mouse     # no webcam: move the mouse, HOLD the left button to swing
python play.py             # webcam: your avatar copies your body
```

With the webcam:

1. Stand 1.5 to 2 m from the camera, in a lit room, so it sees your head, shoulders, arms and hips. Your camera picture is in the top-right corner of the game.
2. Stand in the middle and keep still a moment: that spot is the middle of the table.
3. Your blue see-through avatar **copies your body**: raise, stretch or bend your arm and its arm does the same; lean, turn or step sideways and it follows. The paddle is in its hand.
4. Your opponent (in red) serves. A **yellow ring** shows where the ball will reach your paddle: bring the paddle onto it (it turns **green**). Swing forward through the ball for a stronger shot.

Keys: **B** body on/off, **T** target circle on/off, **SPACE** re-center (if you moved or someone else plays), **R** restart, **Esc** quit.

Camera gesture: **raise your free hand** (the one without the paddle) above your shoulder and hold it 1 second to switch the **aim help** on or off.

Aim help (on by default): your returns always land on the table, and **you place them**: swing toward the left or right and the ball goes there; a soft touch drops it short, a hard swing sends it deep and fast. Move the opponent around to win points. The hit zone is also larger, to make up for the camera delay. Off = pure physics.

Smoothness: every body joint goes through a One-Euro filter in the tracker (steady when you hold still, no lag when you swing), the game interpolates between camera frames, and when the hand blurs in a fast swing the body model keeps following your arm.

Options: `python play.py --camera 1` (another webcam), `--left-handed`.

## 3. The full project, start to end

### 3.1 Calibrate (once per person and camera position)

```powershell
python -m tools.calibrate                 # 7 poses, SPACE to capture each, S to save
```

Poses: ready, far left, far right, low, high, back, forward. Your reach is mapped onto the table, saved in `calib/calibration.json`, and used automatically by `play.py` and the tracker (instead of the 1-second quick setup).

### 3.2 Measure the tracker (report numbers)

```powershell
python -m tools.jitter --live             # 8 s still + 8 s moving: tremor and lag, filter off vs on
python -m tools.jitter recordings\jitter_XXXX.jsonl.gz --sweep   # pick min_cutoff / beta
python -m perception.hand_sender --show --stats-out reports\timing.json   # play a minute, Q: ms per stage, fps, tracking rate
```

### 3.3 Record the stroke dataset

```powershell
python -m tools.record_gestures --player alice     # 10 forehands, 10 backhands, 10 smashes, 30 s of no stroke
python -m tools.gesture_data summary               # what you have, what is missing
python -m tools.gesture_data review data\gestures\alice_YYYYMMDD_HHMMSS   # video + labels, X discards
```

The screen prompts each stroke; the tool finds the swing by itself and saves the raw landmarks with the label. Aim for 50 of each stroke and 3 minutes of "none", over several sessions: at least 2 people, 2 lighting conditions. Each session is one evaluation fold, so more sessions give a more honest score.

### 3.4 Train and evaluate the classifier

```powershell
python -m tools.train_gestures
```

It compares a random forest and a logistic regression with leave-one-session-out cross-validation, replays each held-out session through the live recognizer (detected strokes, false alarms per minute, latency), saves `models/gesture_model.joblib`, and writes `reports/gestures.md` + `reports/gesture_confusion.png`. From then on, the tracker sends stroke events and the game shows them (a smash hits 15 % harder).

### 3.5 Write the report

`docs/EVALUATION.md` lists the experiments, the commands that produce each number, and the tables to fill.

## 4. No webcam? Everything runs on synthetic data

```powershell
python -m tools.synth_raw --out data\gestures\synthetic_1 --seed 1 --duration 120
python -m perception.hand_sender --raw data\gestures\synthetic_1 --show --loop    # + python -m game3d.game in another terminal
python -m tools.jitter --synthetic
python -m tools.train_gestures --include-synthetic
```

Synthetic landmarks are generated from scripted swings: they test the code, they are not results. Never report them as measurements, and delete `models/gesture_model.joblib` before training on real data if you trained on synthetic data.

## 5. Layout

```
play.py                 one command: tracker + game, or mouse / bot
perception/             Dev A: computer vision
  hand_sender.py        the tracker: webcam -> PlayerState over UDP (+ timings)
  body.py               your body joints from Pose, for the avatar
  capture.py            webcam + MediaPipe Hand and Pose -> RawFrame
  mapping.py            hand features, calibration, quick setup, paddle orientation, arm
  filters.py            One-Euro filter
  pipeline.py           RawFrame -> paddle pose (live and offline)
  gesture_features.py   per-frame features, swing detection for labelling
  gestures.py           window features, model file, live recognizer, event scoring
  raw.py, synth.py      raw landmark files; synthetic landmarks for tests
game3d/                 Dev B: the game
  physics.py            ball flight, table, net, paddle contact, aim assist
  rally.py              rules and score, ball machine, bot player
  opponent.py           the computer opponent: serves, moves, returns, makes mistakes
  figures.py            3D people: you (see-through, copying your body) and the opponent
  game.py               Ursina scene, inputs (tracker / mouse / bot), guides, HUD
  control.py            mirror / easy / full control: how your body drives the avatar and paddle
  motion.py             the avatar between camera frames, and how smooth it is (--motion-log)
  camera_feed.py        the camera picture shown inside the game
  viewer.py             replay viewer for PlayerState recordings
pong3d/                 shared: protocol (PlayerState), UDP transport, mock swing generator
tools/                  calibrate, jitter, record_gestures, gesture_data, train_gestures,
                        synth_raw, mock_generate, replay, record, download_models
tests/                  102 unit tests (protocol, perception, gestures, physics, rules, controls, motion)
docs/                   ARCHITECTURE.md (diagrams), PROTOCOL.md (the message), EVALUATION.md (the report plan)
recordings/             mock PlayerState streams (no webcam needed)
models/  calib/  data/  reports/    created by the tools (models, calibration, datasets, results)
```

## 6. Design decisions

- **Scope:** one player against a computer opponent. A second networked player, face expressions and full serve rules were cut: they add networking and game rules, not computer vision, and they were the riskiest parts of the plan. The opponent always serves.
- **Two processes over UDP:** the tracker and the game stay independent. Recordings replace the webcam for game work; synthetic landmarks replace it for perception tests.
- **Classic, explainable CV pipeline:** MediaPipe landmarks, a geometric calibration, a One-Euro filter, hand-made window features and scikit-learn models. The dataset is small (a few hundred strokes), and every stage can be measured on its own, which is what the report needs.
- **Physics first, labels second:** the ball reacts to the paddle's measured pose and velocity, so the game works even when the classifier is wrong. The stroke label adds feedback and a small smash bonus.
- **Aim help is switched by a camera gesture, not a menu:** webcam latency and depth noise make pure physics hard, so it is on by default; raising the free hand turns it off. Report results with it on and off.
- **Few settings:** one opponent level (easy), one control (your avatar copies you). Developer options (other control modes, a ball machine, fixed aim help) are hidden command-line flags in `game3d/game.py`; players never need them.

## 7. Troubleshooting

- `No module named 'cv2'` (or mediapipe, sklearn): the packages went to another Python. `conda deactivate`, activate `.venv`, then `python -m pip install -r requirements.txt`. Do not install `opencv-python` next to `opencv-contrib-python`.
- Windows blocks a DLL from MediaPipe or Panda3D ("an Application Control policy has blocked this file"): that is Smart App Control. Windows Security > App & browser control > Smart App Control > Off. On some Windows versions it cannot be turned back on without reinstalling, so turn it off only if you hit this error.
- Windows Firewall asks about Python on first run: allow private networks (UDP 5005 on your own PC).
- Wrong camera opens: `python play.py --camera 1`. Black or missing camera picture: close other apps that use the webcam (Teams, Zoom, the browser).
- The game says "waiting for the tracker": start it with `python play.py` (not `game3d.game` alone), or run `python -m perception.hand_sender --show` in a second terminal.
- The paddle moves too little or too much: `]` / `[` in the game (or `--sensitivity`). It shakes: more light, plain background. It disappears: your hand left the picture (watch the corner view).
- Still not smooth: check the fps printed by the tracker in the terminal. Below ~20 fps, close other programs; the tracker already runs the body model every second frame.

## 8. Working as two

Put the folder in a **private GitHub repository** and work on branches:

```powershell
git init
git add .
git commit -m "pong3d: tracker, game, tools"
gh repo create pong3d --private --source . --push     # or create it on github.com and git push
```

Dev A owns `perception/` and the CV tools, Dev B owns `game3d/`. `pong3d/protocol.py` and `docs/PROTOCOL.md` change only with both of you agreeing, in the same commit as `tests/test_protocol.py`. Run the tests before every push. `.gitignore` keeps calibrations, raw videos and virtual environments out of git; commit `reports/` and, once trained on real data, `models/gesture_model.joblib`.
