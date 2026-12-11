# Evaluation plan (for the report)

What to measure, the command that produces each number, and the table to fill. All numbers must come from **real webcam data**; synthetic data only checks that the tools run. Note for every experiment: camera model, resolution, distance to the camera, lighting, and the CPU.

## E1. Tracker speed and reliability

Question: is MediaPipe fast and stable enough to play in real time?

```powershell
python -m perception.hand_sender --show --stats-out reports\timing_bright.json      # play ~2 min, then Q
python -m perception.hand_sender --show --stats-out reports\timing_dim.json         # same in dim light
python -m perception.hand_sender --show --no-pose --stats-out reports\timing_nopose.json
```

| condition | fps | hand tracked % | arm tracked % | hand model ms (mean / p95) | pose model ms | classifier ms |
|---|---|---|---|---|---|---|
| bright, hand + pose | | | | | | |
| dim, hand + pose | | | | | | |
| bright, hand only | | | | | – | |

Discuss: which stage dominates, what the frame budget is at 30 fps (33 ms), and where tracking is lost (fast swings blur the hand; Pose still follows the wrist). The body joints that drive the avatar are One-Euro filtered too (`perception/body.py`, BodyFilter): report their still-arm jitter with and without the filter (`tests/test_perception.py` shows how to measure it).

## E2. Calibration

Question: does the mapping put the paddle where the player expects?

- `python -m tools.calibrate` prints, per pose, how many frames were used and the spread (mm) while holding still. Report the spreads (holding-still noise).
- Repeatability: calibrate twice in a row and compare the two `calib/calibration.json` (the feature values of each pose). Report the difference in mm.
- Show the check screen (top view + front view with the paddle trail) as a figure.
- Compare with the quick setup (no calibration): can the player reach both table edges? (yes / no, how far short).

## E3. One-Euro filter: tremor vs lag

Question: how much does the filter remove, and what does it cost?

```powershell
python -m tools.jitter --live
python -m tools.jitter recordings\jitter_XXXX.jsonl.gz --sweep
```

Table 1 (from the `--live` output): tremor (RMS, mm), frame-to-frame jitter (mm), rotation jitter (deg), filter off vs on.
Table 2 (from `--sweep`): min_cutoff x beta grid with tremor, lag (ms) and peak speed. Pick a setting and justify it (low tremor when still, small lag, peak swing speed preserved).
Figure: x position over time, raw vs filtered, from the CSV written next to the recording.

## E4. Stroke recognition

Question: can strokes be recognized from landmarks, by people the model never saw, fast enough for the game?

Data: `python -m tools.gesture_data summary` gives the dataset table (strokes per class, minutes of "none", sessions, people). Aim for 50+ per stroke and at least 2 people.

```powershell
python -m tools.train_gestures
```

Report from `reports/gestures.md`:
- window classification, leave-one-session-out: macro F1 for random forest vs logistic regression, per-class precision / recall, confusion matrix (`reports/gesture_confusion.png`);
- live recognizer on held-out sessions: detection rate, right label among detections, false alarms per minute, median latency after the stroke starts.

Discussion points: which strokes get confused (forehand vs smash?), effect of the person (train on one person, test on the other), and why the motion gate and the hard negatives matter (the recognizer fires on the follow-through without them).

## E5. The game

Question: can people actually play with it?

- Baseline without a webcam: against the ball machine, the bot wins 11-0 with pure physics (`tests/test_game.py`), so the physics allows good returns; against the computer opponent it plays real rallies.
- With players: 3 to 5 people, one game each with aim help on and one with it off (raise the free hand 1 s to switch). Report points won and best rally (shown in the game).

| player | aim help on: score / best rally | aim help off: score / best rally | comments |
|---|---|---|---|

- Filter trade-off for the avatar: `perception/body.py` BodyFilter (min_cutoff 1.2 Hz, beta 5, d_cutoff 2.5 Hz) keeps a still wrist within ~5 mm per frame (23 mm unfiltered, synthetic test) and adds no measurable lag after a fast swing; the earlier setting (1.0 / 3 / 1.0) was steadier (3 mm) but lagged ~33 ms. Repeat this on real data.
- End-to-end lag: film the screen and your hand with a phone at 60 fps or more, and count the frames between the hand moving and the paddle moving on screen (a few trials). This is the latency players feel.

## Limitations to state

Monocular depth from palm size is the noisiest axis; the paddle orientation comes from the palm, not from a real paddle; the dataset is small and recorded by a few people; the ball physics has no spin.
