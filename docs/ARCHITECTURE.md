---
noteId: "e9700980f53d11f1baed3d7614e4364c"
tags: []

---

# pong3d: architecture

How a webcam picture becomes a table tennis stroke in a 3D game: the processes, the modules, and the deep learning (DL), computer vision (CV) and machine learning (ML) stages in between.

Related docs: [PROTOCOL.md](PROTOCOL.md) (the message between the two processes), [EVALUATION.md](EVALUATION.md) (what to measure for the report), [README](../README.md) (install and play).

> [!NOTE]
> Diagrams are written in Mermaid, formulas in LaTeX, and the highlighted boxes are callouts. GitHub and Obsidian both render all three, with nothing to install.

## 1. Overview

```mermaid
mindmap
  root((pong3d))
    Deep learning
      MediaPipe Hand Landmarker
      MediaPipe Pose Landmarker lite
      Pre-trained and frozen, TFLite on CPU
    Computer vision
      Depth from palm size
      Per-player calibration
      Palm plane to quaternion
      One-Euro filtering
      Body retargeting and two-bone IK
    Machine learning
      Stroke classifier
      Hand-made window features
      Random forest vs logistic regression
      Leave-one-session-out evaluation
    Game
      Ball physics with air drag
      Rules and rally state machine
      Computer opponent
      Ursina 3D scene and avatar
    Engineering
      Two processes over UDP
      PlayerState protocol v1
      Replays and synthetic data
      102 unit tests
```

| | |
|---|---|
| Input | one RGB webcam, 640×480, about 30 fps, no depth sensor |
| DL models | MediaPipe Hand Landmarker (21 keypoints per hand), Pose Landmarker lite (33 keypoints) |
| ML model | stroke classifier (forehand, backhand, smash, none), scikit-learn |
| Output of the tracker | `PlayerState` JSON over UDP, about 30 Hz, about 470 bytes |
| Game engine | Ursina (Panda3D); ball physics in 1/240 s substeps |
| Code | about 7,900 lines of Python, 102 unit tests |

The pipeline is deliberately **modular rather than end-to-end**. Pre-trained deep networks find the keypoints; explicit geometry turns them into a calibrated 3D pose; a small classical model, trained on our own recordings, recognizes the strokes. The stroke dataset holds a few hundred examples, and each stage can be measured on its own, which is what the report needs.

## 2. Runtime: processes and messages

```mermaid
flowchart TB
    cam["Webcam<br/>640×480, 30 fps"]
    subgraph TRK["Tracker process: perception/"]
        cap["capture.py<br/>OpenCV + MediaPipe"]
        pipe["pipeline.py<br/>hand → paddle pose"]
        body["body.py<br/>Pose → body joints"]
        ges["gestures.py<br/>stroke recognizer"]
        snd["hand_sender.py<br/>builds PlayerState"]
    end
    subgraph GAME["Game process: game3d/"]
        rx["UdpReceiver<br/>buffer + clock offset"]
        inp["TrackerInput<br/>mirror / easy / full"]
        rally["Rally + World<br/>rules and physics"]
        scene["Ursina scene<br/>avatar, ball, HUD"]
        feed["CameraFeed<br/>picture-in-picture"]
    end
    cam --> cap
    cap --> pipe & body & ges
    pipe & body & ges --> snd
    snd -- "UDP 5005: PlayerState JSON" --> rx
    snd -. "UDP 5006: JPEG preview" .-> feed
    scene -. "UDP 5008: recenter" .-> snd
    rx --> inp --> rally --> scene
    feed --> scene
```

| Port | From → to | Content | Rate |
|---|---|---|---|
| UDP 5005 | tracker → game | `PlayerState` (JSON, one datagram) | one per camera frame |
| UDP 5006 | tracker → game | 320 px mirrored JPEG with an overlay | one per camera frame |
| UDP 5008 | game or launcher → tracker | `recenter`, `quit` | on demand |

Why two processes:

- The tracker and the game are developed and tested separately: recordings (`.jsonl`) replace the webcam for game work, and synthetic landmarks replace it for perception tests.
- A slow render frame never delays the camera loop, and the reverse.
- The only contract is `pong3d/protocol.py`. `game3d/` never imports `perception/`, and `perception/` never imports `game3d/`.

One frame, from the camera to the screen, as `play.py` runs it:

```mermaid
sequenceDiagram
    autonumber
    participant L as play.py
    participant G as Game process
    participant T as Tracker (hand_sender)
    participant M as MediaPipe
    L->>G: start subprocess with --paddle udp:5005
    L->>T: run in this process with --pose-every 1 --hand-every 2
    loop every camera frame, about 33 ms
        T->>T: read the webcam image
        T->>M: Pose Landmarker, every frame
        T->>M: Hand Landmarker, 1 frame in 2
        M-->>T: landmarks, image and world coordinates
        T->>T: Pipeline.step, BodyFilter, GestureRecognizer
        T-)G: PlayerState on UDP 5005
        T-)G: JPEG preview on UDP 5006
    end
    loop every render frame, about 16 ms
        G->>G: TrackerInput.get, Rally.update, draw
    end
    G-)T: recenter on UDP 5008 when SPACE is pressed
    L-)T: quit on UDP 5008 when the game window closes
```

## 3. Code map

Arrows point from a module to the modules it imports. `tools/` imports only `perception/` and `pong3d/` (section 10).

```mermaid
flowchart LR
    subgraph perception["perception/: DL inference + CV + ML"]
        hand_sender --> capture & pipeline & body & gestures
        capture --> raw
        pipeline --> mapping & filters
        body --> mapping & filters
        gestures --> gesture_features --> mapping
        mapping --> raw
        synth --> raw
    end
    subgraph game3d["game3d/: game"]
        game --> control & figures & rally & camera_feed & viewer & motion
        figures --> control
        control --> rally
        rally --> physics & opponent
        opponent --> physics
    end
    subgraph pong3d["pong3d/: shared contract"]
        transport --> protocol
        mock --> protocol
    end
    perception --> pong3d
    game3d --> pong3d
```

| Package | Owner | Role |
|---|---|---|
| `perception/` | Dev A | webcam → landmarks → paddle pose, body joints, stroke events |
| `game3d/` | Dev B | rules, physics, opponent, avatar, motion between camera frames, 3D scene, inputs (tracker, mouse, bot) |
| `pong3d/` | both | `PlayerState` and its JSON codec, quaternion helpers, UDP transport, mock swings, two-bone IK |
| `tools/` | both | calibration, filter measurements, dataset recording and review, training, replays |
| `tests/` | both | 102 unit tests that need no webcam and no window |

## 4. Where DL, ML and CV sit

```mermaid
flowchart TB
    frame["RGB frame"]:::io
    subgraph DL["Deep learning: pre-trained, frozen"]
        hand["Hand Landmarker<br/>21 keypoints, image + world"]:::dl
        pose["Pose Landmarker lite<br/>33 keypoints, image + world"]:::dl
    end
    subgraph CV["Computer vision: geometry and filtering"]
        sel["pick the paddle hand"]:::cv
        feat["depth from palm size<br/>X, Y, D"]:::cv
        cal["calibration<br/>piecewise-linear"]:::cv
        ori["palm plane<br/>to quaternion"]:::cv
        euro["One-Euro<br/>position, rotation"]:::cv
        bodyj["body joints<br/>+ sideways position"]:::cv
        beuro["One-Euro<br/>BodyFilter"]:::cv
    end
    subgraph ML["Machine learning: trained on our data"]
        ff["99 frame features"]:::ml
        wf["82 window features<br/>12 frames"]:::ml
        clf["random forest or<br/>logistic regression"]:::ml
        evt["event logic<br/>gate, streak, refractory"]:::ml
    end
    subgraph GM["Game"]
        ps[["PlayerState"]]:::io
        mir["mirror control, default<br/>avatar copies the body"]:::game
        full["easy / full control<br/>calibrated paddle pose"]:::game
        phy["ball physics + rules"]:::game
    end
    frame --> hand & pose
    hand --> sel
    pose --> sel
    sel --> feat --> cal --> euro
    sel --> ori --> euro
    pose --> bodyj --> beuro
    hand & pose --> ff
    ff --> wf --> clf --> evt
    euro & beuro & evt --> ps
    ps --> mir & full
    mir & full --> phy
    classDef dl fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
    classDef cv fill:#e0f2fe,stroke:#0284c7,color:#0c2a3e
    classDef ml fill:#dcfce7,stroke:#16a34a,color:#0b2e17
    classDef game fill:#ffedd5,stroke:#ea580c,color:#3b1a05
    classDef io fill:#f1f5f9,stroke:#475569,color:#0f172a
```

| Stage | Field | Method | Code |
|---|---|---|---|
| Hand and body keypoints | DL, inference | MediaPipe Hand Landmarker and Pose Landmarker lite (pre-trained CNNs) | `perception/capture.py`, `raw.py` |
| Paddle hand choice | CV | the hand whose wrist is nearest the paddle-side Pose wrist | `mapping.select_hand` |
| Distance to the camera | CV, geometry | palm size in the image ∝ 1 / distance | `mapping.hand_features` |
| Calibration | CV, regression | 7 poses → one piecewise-linear map per axis | `mapping.fit_calibration`, `tools/calibrate.py` |
| Paddle orientation | CV, 3D geometry | palm plane → quaternion | `mapping.paddle_orientation` |
| Tracking fallback | CV | follow the Pose wrist when the hand blurs | `pipeline.Pipeline.step` |
| Sideways body position | CV, geometry | torso length as a ruler that does not depend on distance | `body.body_from_pose` |
| Temporal filtering | signal processing | One-Euro filter on position, quaternion and joints; low-pass velocity | `filters.py`, `body.BodyFilter` |
| Avatar | animation | bone-direction retargeting, two-bone IK | `game3d/control.py`, `figures.py` |
| Stroke recognition | ML | window features → random forest or logistic regression → events | `gesture_features.py`, `gestures.py` |
| Evaluation | ML method | leave-one-session-out cross-validation, event-level replay | `tools/train_gestures.py` |
| Ball | physics | air drag, restitution, swept paddle contact, shooting-method aim | `game3d/physics.py` |

## 5. Deep learning: MediaPipe landmark models

Both models are pre-trained convolutional networks from Google's MediaPipe Tasks, run with TFLite on the CPU. We use them **frozen**, as keypoint extractors: nothing is trained or fine-tuned on our side. Each is a two-stage pipeline, a detector followed by a landmark regressor:

```mermaid
flowchart TB
    img["RGB frame"] --> qh{"hand tracked<br/>in the last frame?"}
    subgraph H["Hand Landmarker: hand_landmarker.task"]
        qh -- no --> pd["palm detector<br/>single-shot"] --> roi["hand region"]
        qh -- yes --> prev["region from the<br/>previous landmarks"] --> roi
        roi --> hl["hand landmark network"]
    end
    hl --> ho["21 image landmarks<br/>21 world landmarks, meters<br/>handedness + score"]
    img --> qp{"person tracked<br/>in the last frame?"}
    subgraph P["Pose Landmarker lite: pose_landmarker_lite.task"]
        qp -- no --> bd["pose detector"] --> proi["body region"]
        qp -- yes --> pprev["region from the<br/>previous landmarks"] --> proi
        proi --> pl["pose landmark network"]
    end
    pl --> po["33 image landmarks + visibility<br/>33 world landmarks, meters,<br/>origin between the hips"]
```

- **Running mode `VIDEO`**: the detector runs only when the target is lost; otherwise the previous landmarks give the region. MediaPipe needs strictly increasing timestamps, which `Capture.read()` enforces.
- **Two coordinate sets per landmark**: normalized image coordinates (x, y in [0, 1]), and *world* coordinates in meters (hand: origin near the center of the hand; pose: origin between the hips). The image set gives *where* the hand is; the world set gives *its shape*, which the depth estimate and the paddle orientation rely on.
- **Scheduling**: `Capture` can run each model on 1 frame in N and reuse the last result on the others. `play.py` runs Pose on every frame and the hand model on 1 frame in 2, because in the default mirror mode the body drives the avatar.
- **Lite variant** for speed (`python -m tools.download_models --pose full` for the larger one). Measure the cost per model with `--stats-out` (EVALUATION.md, E1).

Landmarks the project uses:

| Model | Indices | Used for |
|---|---|---|
| Hand | 0 wrist, 5 / 9 / 13 / 17 knuckles (MCP) | palm size (depth), palm center, palm plane (orientation) |
| Hand | all 21 (world) | stroke features |
| Pose | 11 / 12 shoulders, 13 / 14 elbows, 15 / 16 wrists, 23 / 24 hips | arm, avatar, torso length, stroke features |
| Pose | 17–20 pinky and index | direction of the avatar's hand |

## 6. Computer vision: from landmarks to a paddle and a body

### 6.1 Coordinate frames

```mermaid
flowchart LR
    A["MediaPipe image<br/>x right, y down, in 0..1"] -- "palm center and palm size" --> C
    B["MediaPipe world<br/>meters, x image-right, y down,<br/>z away from the camera"] -- "to_player: (−x, −y, −z)" --> C
    C["Player frame = Ursina world<br/>meters, origin on the floor under the table center<br/>x player's right, y up, z toward the opponent"]
```

The camera stands on the opponent's side, facing the player, and the image is **not** mirrored: image-right is the player's left. Hence the sign flip on every axis. Table surface at $y = 0.76$, table ends at $z = \pm 1.37$; the player stands at $z < -1.37$ (see PROTOCOL.md).

### 6.2 Depth from palm size

A single camera gives no depth. We use the palm as an object of known size: the hand world landmarks give its size in meters, the image landmarks its size in the image, and their ratio is the pinhole relation $s \approx f / Z$:

$$
s = \frac{\sum_{(a,b)} \lVert p^{\text{img}}_a - p^{\text{img}}_b \rVert}{\sum_{(a,b)} \lVert P^{\text{world},xy}_a - P^{\text{world},xy}_b \rVert}
$$

summed over 8 palm segments (wrist to each knuckle, and between knuckles), with image x scaled by the aspect ratio. Only the x–y part of the world lengths is used, so a tilted palm does not inflate $s$. When the palm is almost edge-on (x–y length below 35 % of the full 3D length), $s$ is unreliable and the last good value is kept.

Dividing by $s$ makes the hand position perspective-correct: the same 20 cm move gives the same feature whether the hand is near or far.

$$
X = -\frac{(c_x - 0.5)\,a}{s}, \qquad Y = -\frac{c_y - 0.5}{s}, \qquad D = -\frac{1}{s}
$$

with $(c_x, c_y)$ the palm center in the image and $a$ the aspect ratio. $X, Y, D$ are roughly in meters: offset right, offset up, and minus the distance to the camera.

### 6.3 Per-player calibration

`tools.calibrate` asks for 7 poses: ready, far left, far right, low, high, back, forward. The median features of each pose define, per axis, a **piecewise-linear map** with two slopes (a right-handed backhand reaches less far than a forehand):

$$
\text{map}(f) =
\begin{cases}
t_{\text{mid}} + (f - f_{\text{mid}})\,\dfrac{t_{\text{hi}} - t_{\text{mid}}}{f_{\text{hi}} - f_{\text{mid}}} & f \ge f_{\text{mid}} \\[2ex]
t_{\text{mid}} + (f - f_{\text{mid}})\,\dfrac{t_{\text{mid}} - t_{\text{lo}}}{f_{\text{mid}} - f_{\text{lo}}} & f < f_{\text{mid}}
\end{cases}
$$

Targets: the ready pose lands on $(0.20, 1.00, -1.55)$; the reach covers $x \in [-0.75, 0.85]$, $y \in [0.82, 1.70]$, $z \in [-1.95, -1.30]$. Calibration refuses poses that are less than 4 cm apart. Without a calibration file, the **quick setup** (`StillDetector`) takes the first second of a still hand as the ready pose, with typical amplitudes.

### 6.4 Paddle orientation from the palm

The blade is assumed to lie in the palm plane, with its handle along the hand:

$$
\mathbf u = P_{\text{middle MCP}} - P_{\text{wrist}}, \qquad
\mathbf a = P_{\text{index MCP}} - P_{\text{pinky MCP}}, \qquad
\mathbf n = \mathbf u \times \mathbf a
$$

(reversed for a left hand). `q_look(n, u)` builds the unit quaternion (w, x, y, z) whose local +z is the forehand face normal $\mathbf n$ and whose local +y points from the handle to the tip $\mathbf u$.

### 6.5 Losing the hand: the fallback

Fast swings blur the hand and the hand model loses it; Pose usually still sees the wrist. `Pipeline` learns the offset between the paddle and the Pose wrist while both are visible (exponential average), and follows the wrist when the hand disappears:

```mermaid
stateDiagram-v2
    state "HAND: palm features, calibration" as Hand
    state "POSE: Pose wrist + learned offset" as Wrist
    state "FROZEN: tracking = false, last pose repeated" as Frozen
    [*] --> Hand
    Hand --> Wrist: hand lost, wrist visible
    Wrist --> Hand: hand found again
    Hand --> Frozen: hand and wrist lost
    Wrist --> Frozen: wrist lost
    Frozen --> Hand: hand found
    Frozen --> Wrist: wrist found, offset known
```

After more than 0.5 s without tracking, the filters restart so the paddle does not slide in from its old position.

### 6.6 The body, for the avatar

`body.body_from_pose` sends the Pose world joints (shoulders, elbows, wrists, hand tips, hips) in player axes. World landmarks are centered on the hips, so they say nothing about *where* the player stands. The sideways position comes from the image, scaled by the torso as a ruler:

$$
x_{\text{body}} = -(c_x - 0.5)\,a\,\frac{L_{\text{torso}}^{\text{world}}}{L_{\text{torso}}^{\text{img}}}
$$

where $L_{\text{torso}}$ is the shoulder-center to hip-center length. It does not change when the player turns, so $x$ does not depend on the distance to the camera. If the hips are out of the picture, the shoulder width is used instead.

### 6.7 Temporal filtering: the One-Euro filter

Landmarks jitter by a few millimeters per frame, and the paddle sits at the end of the forearm, which multiplies that jitter. A fixed low-pass filter trades jitter against lag. The One-Euro filter (Casiez, Roussel, Vogel, CHI 2012) raises its cutoff with speed: heavy smoothing when still, little lag when swinging.

$$
\alpha(f_c, \Delta t) = \frac{1}{1 + \tau / \Delta t}, \qquad \tau = \frac{1}{2\pi f_c}
$$

$$
\hat{\dot x}_k = \alpha(f_d)\,\frac{x_k - \hat x_{k-1}}{\Delta t} + \bigl(1 - \alpha(f_d)\bigr)\,\hat{\dot x}_{k-1},
\qquad
f_c = f_{\min} + \beta\,\lVert \hat{\dot x}_k \rVert,
\qquad
\hat x_k = \alpha(f_c)\,x_k + \bigl(1 - \alpha(f_c)\bigr)\,\hat x_{k-1}
$$

For vectors, one cutoff is shared by all components (the norm of the derivative), so the direction of motion is not distorted. For quaternions, each input is first flipped onto the same hemisphere as the previous output ($q$ and $-q$ are the same rotation), then filtered as a 4-vector and renormalized.

| Filter | $f_{\min}$ (Hz) | $\beta$ | $f_d$ (Hz) | Where |
|---|---|---|---|---|
| Paddle position | 1.0 | 4 | 1.0 | `pipeline.FilterParams` |
| Paddle rotation | 1.5 | 3 | 1.0 | `pipeline.FilterParams` |
| Body joints, x and y | 1.2 | 5 | 2.5 | `body.BodyFilter` |
| Body joints, z (depth, noisiest) | 0.6 | 5 | 2.5 | `body.BodyFilter` |
| Body sideways position | 0.96 | 1.5 | 2.5 | `body.BodyFilter` |
| Paddle velocity | plain low-pass, 12 Hz | | | `pipeline.FilterParams` |

What this buys, as the time constant of the smoothing ($\tau = 1 / 2\pi f_c$) against hand speed. Orange: paddle position filter. Blue: body joint filter.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#ea580c, #2563eb"}}}}%%
xychart-beta
    title "One-Euro smoothing time constant vs speed"
    x-axis "speed (m/s)" ["0", "0.25", "0.5", "1", "1.5", "2", "3"]
    y-axis "time constant (ms)" 0 --> 170
    line [159, 80, 53, 32, 23, 18, 12]
    line [133, 65, 43, 26, 18, 14, 10]
```

`tools.jitter` measures the trade-off on real recordings: tremor when still, lag when moving, and a sweep over $f_{\min} \times \beta$ (EVALUATION.md, E3).

### 6.8 Retargeting the body and inverse kinematics

**Mirror mode (default).** Each avatar bone points the same way as the player's real bone, but keeps the avatar's own length, so the avatar never stretches:

$$
\mathbf e = \mathbf s + \ell_{\text{upper}}\,\frac{\mathbf E - \mathbf S}{\lVert \mathbf E - \mathbf S \rVert},
\qquad
\mathbf w = \mathbf e + \ell_{\text{fore}}\,\frac{\mathbf W - \mathbf E}{\lVert \mathbf W - \mathbf E \rVert}
$$

(capitals: real joints; lowercase: avatar joints). The spine direction comes from hips → shoulders, the shoulder line from left → right shoulder. The paddle sits 15 cm beyond the avatar's wrist, along the hand. Its face is chosen like a real player's: forehand face forward on the playing side, backhand across the body.

**Torso twist.** In a stroke the shoulders turn further than the hips, and the waist twists between them. The avatar has three torso parts, each with its own rotation (`game3d.control.torso_rotations`):

- the **chest** copies the spine and the shoulder line (above);
- the **pelvis** stays upright and turns about the vertical with the real hip line;
- the **waist** is halfway between them: $q_{\text{waist}} = \operatorname{slerp}(q_{\text{pelvis}}, q_{\text{chest}}, \tfrac12)$.

With $\psi(\mathbf r) = \operatorname{atan2}(-r_z, r_x)$ the turn of a part whose right axis is $\mathbf r$ (positive when the right side goes back):

$$
\delta = \operatorname{wrap}\!\big(\psi(\mathbf{RH} - \mathbf{LH}) - \psi_{\text{chest}}\big), \qquad
\psi_{\text{pelvis}} = \psi_{\text{chest}} + \operatorname{clamp}\!\big(\delta,\ -60^\circ,\ 60^\circ\big)
$$

A twist above 90° means Pose swapped the left and right hip: the hip line is turned back by 180° first. When the hips are out of the picture, $\psi_{\text{pelvis}} = \tfrac12\,\psi_{\text{chest}}$. The legs start from the turned pelvis; the feet stay planted. `tests/test_game.py` (`TestTorsoTwist`) checks it: shoulders turned 40° and hips 15° give a chest at 40°, a pelvis at 15° and a waist at 27.5°, each within 1.5°.

**Easy and full modes.** The paddle position is given, and the arm is solved backward with **two-bone IK** (`pong3d.mock.solve_elbow`). With $d = \lVert \mathbf w - \mathbf s \rVert$ and the law of cosines:

$$
a = \frac{\ell_1^2 - \ell_2^2 + d^2}{2d}, \qquad h = \sqrt{\ell_1^2 - a^2}, \qquad
\mathbf e = \mathbf s + a\,\hat{\mathbf d} + h\,\hat{\mathbf p}_\perp
$$

where $\hat{\mathbf p}_\perp$ is the pole direction (the real elbow, when Pose sees it) made perpendicular to $\hat{\mathbf d}$. The same solver bends the avatar's knees.

## 7. Machine learning: stroke recognition

The ball physics uses the paddle pose and velocity, so the game works even when the classifier is wrong. The stroke label adds feedback on screen, and a recognized smash hits 15 % harder.

### 7.1 Data and training

```mermaid
flowchart TB
    subgraph DATA["1 · Dataset, one folder per session"]
        direction LR
        rec["record_gestures<br/>on-screen prompts"] --> seg["detect_stroke<br/>automatic segmentation"]
        seg --> ses[("data/gestures/SESSION<br/>raw landmarks + labels")]
        ses --> rev["gesture_data review<br/>discard bad takes"]
    end
    subgraph FEAT["2 · Features"]
        direction LR
        ff["frame_features<br/>99 per frame"] --> wf["window_features<br/>12 frames → 82"]
        wf --> smp["training windows<br/>strokes: 2 to 6 frames after start<br/>none: 2 per stroke + hard negatives"]
    end
    subgraph TRAIN["3 · Training and evaluation"]
        direction LR
        loso{"leave-one-<br/>session-out"} --> rf["random forest<br/>150 trees, balanced"]
        loso --> lr["standardize +<br/>logistic regression, balanced"]
        rf & lr --> pick["best macro F1<br/>refit on all sessions"]
        pick --> mdl[("models/<br/>gesture_model.joblib")]
        loso --> ev["replay held-out sessions<br/>through the live recognizer"]
        ev --> rep[("reports/gestures.md<br/>confusion matrix")]
    end
    DATA --> FEAT --> TRAIN
```

- **Recording** (`tools.record_gestures`): the screen prompts each stroke; the swing is found automatically (wrist speed above 0.8 m/s, cut where the speed drops under 30 % of its peak, padded by 80 ms). Target: 50 of each stroke, 3 minutes of "none", at least 2 people and 2 lighting conditions.
- **Hard negatives**: "none" windows taken just before (preparation) and just after (follow-through) each stroke. Without them, the recognizer fires a second time on the follow-through.
- **Positive windows** end 2 to 6 frames after the stroke starts: what the live recognizer sees at the moment it has to fire.
- **Mirroring**: left-handed players are mirrored (x → −x, left and right swapped), so one model serves both.

### 7.2 Features

Per frame, 99 numbers (`perception/gesture_features.py`):

```mermaid
pie showData title Frame features, 99 per frame
    "Hand world landmarks, 21 x xyz" : 63
    "Pose upper body, 8 joints x xyz" : 24
    "Pose visibility, 8 joints" : 8
    "Hand X, Y, D and presence flag" : 4
```

Per window of 12 frames (about 0.4 s), 82 numbers (`perception/gestures.window_features`). Four 3D trajectories, each described by 20 statistics:

| Trajectory | Captures |
|---|---|
| paddle-side wrist − paddle-side shoulder | the arm's path |
| paddle-side elbow − paddle-side shoulder | elbow lead (forehand vs backhand) |
| paddle-side shoulder − other shoulder | torso rotation |
| hand X, Y, D (gaps filled with the last value) | the hand in camera space |

The 20 statistics: last value, mean, min, max, change over the window, mean velocity (3 each), plus peak speed and when it occurs. Two more numbers: the fraction of frames with a hand, and the mean wrist visibility.

The same functions run at training time and live, and `FEATURE_VERSION` refuses old models, so training and inference features cannot drift apart.

### 7.3 Live recognizer

`GestureRecognizer` turns per-frame probabilities into discrete events (`gesture_id` + 1), which is what the protocol expects:

```mermaid
stateDiagram-v2
    state "Filling the 12-frame window" as Fill
    state "Motion gate" as Gate
    state "Classify window" as Clf
    state "Confident streak" as Streak
    state "Event: gesture_id + 1, label held 0.25 s" as Event
    [*] --> Fill
    Fill --> Gate: window full
    Gate --> Gate: slow
    Gate --> Clf: fast
    Clf --> Gate: unsure
    Clf --> Streak: confident
    Streak --> Event: 2 frames, refractory over
    Streak --> Gate: label changes
    Event --> Gate
```

*fast*: peak wrist speed in the window at least 0.8 m/s (otherwise the classifier is skipped). *confident*: a stroke label with probability at least 0.6 (*unsure*: "none" or below 0.6). *2 frames*: the same label twice in a row. *refractory over*: at least 0.8 s since the last event.

- The **motion gate** skips the classifier while the player is still: most false alarms disappear at no cost. Speed is measured over 3 frames (about 0.1 s), because frame-to-frame landmark jitter, especially in depth, would look like motion.
- **2 confident frames in a row** and a **0.8 s refractory period** stop one swing from firing twice.

### 7.4 Evaluation protocol

| Level | Metric | Why |
|---|---|---|
| Window | macro F1, per-class precision and recall, confusion matrix | is the classifier good on balanced windows? |
| Event, live replay | detection rate, right label among detections | does a real swing produce the right event? |
| Event, live replay | false alarms per minute | does it fire when nobody swings? |
| Event, live replay | median latency after the stroke starts | is it early enough for the game? |

**Leave-one-session-out**: each session (one person, one day, one lighting) is tested by a model that never saw it. With sessions from different people, this is the honest estimate of performance on a new player. With a single session, the tool falls back to 5 folds and says so.

> [!IMPORTANT]
> The repository ships no trained model and no dataset. `tools.synth_raw` generates synthetic sessions to test the code; their scores are not results. Report only numbers from real webcam sessions, and delete `models/gesture_model.joblib` before training on real data if it was trained on synthetic data.

## 8. The game: physics, rules, opponent

```mermaid
classDiagram
    direction LR
    class PaddleInput {
        <<duck-typed>>
        +name
        +state
        +get(dt, rally) Paddle
        +status() str
        +close()
    }
    class TrackerInput {
        +control
        +sensitivity
        +recenter()
    }
    class MouseInput
    class BotInput
    class Rally {
        +phase
        +score
        +update(dt, paddle, power) List~Event~
        +landing_marker()
        +restart()
    }
    class World {
        +ball
        +assist
        +step(dt, paddle, power, opponent) List~Event~
        -_paddle_contact()
        -_assisted()
    }
    class CpuOpponent {
        +level
        +update(dt, world, coming) Paddle
        +shot(pos, v_phys) Vec3
        +serve()
    }
    class Ball {
        +pos
        +vel
        +alive
    }
    class Paddle {
        +pos
        +normal
        +vel
    }
    class Event {
        +kind
        +t
        +pos
        +speed
        +who
    }
    PaddleInput <|.. TrackerInput
    PaddleInput <|.. MouseInput
    PaddleInput <|.. BotInput
    TrackerInput --> UdpReceiver
    BotInput --> BotPaddle
    Rally *-- World
    Rally o-- CpuOpponent
    Rally o-- BallMachine
    World *-- Ball
    World ..> Paddle : collides with
    World ..> Event : emits
```

`physics.py`, `rally.py` and `opponent.py` import no graphics: they are unit-tested and deterministic given a seed. `game.py` only draws and wires the inputs.

### 8.1 Ball physics

Gravity plus quadratic air drag (a 2.7 g, 40 mm ball slows down a lot), integrated with semi-implicit Euler in 1/240 s substeps:

$$
\dot{\mathbf v} = \mathbf g - k\,\lVert \mathbf v \rVert\,\mathbf v, \qquad k = 0.12\ \text{m}^{-1}
$$

- **Table**: vertical restitution 0.88, 92 % of the horizontal speed kept. **Net**: a thin wall at $z = 0$. **Floor**: the ball is dead.
- **Paddle contact**: the blade is a disk of radius 8.5 cm. The test is *swept* (the paddle moves linearly between two frames inside each substep), so a fast swing cannot pass through the ball. The bounce is computed in the paddle's moving frame:

$$
\mathbf v_{\text{rel}} = \mathbf v_{\text{ball}} - \mathbf v_{\text{paddle}}, \qquad
v_n = \mathbf v_{\text{rel}} \cdot \mathbf n, \qquad
\mathbf v_t = \mathbf v_{\text{rel}} - v_n\,\mathbf n
$$

$$
\mathbf v_{\text{out}} = \mathbf v_{\text{paddle}} + \mu\,\mathbf v_t - e\,v_n\,\mathbf n, \qquad e = 0.80,\ \mu = 0.55
$$

- **No spin** (no Magnus effect): a stated limitation.

### 8.2 Aim help

Webcam latency and depth noise make pure-physics returns hard. With aim help on (the default, `assist = 0.8`; raise the free hand for 1 s to switch it), the hit zone grows into a sphere around the blade, and the outgoing velocity is replaced by one that lands on the opponent's half, **placed by the player's swing**:

```mermaid
flowchart TB
    v["paddle velocity"] --> pw["power = clamp((|v| − 1) / 4, 0, 1)"]
    v --> sd["side = clamp(vx / 2.5, −1, 1)"]
    pw --> tg["target on the opponent's half<br/>x from side, depth 0.45 + 0.65 · power"]
    sd --> tg
    pw --> sp["speed 4 + 4 · power m/s"]
    tg & sp --> sv["solve_shot: shooting method<br/>with drag, avoids the net"]
    sv --> out{"assist ≥ 0.5?"}
    out -- yes --> a1["aimed velocity"]
    out -- no --> a2["blend: physics → aimed"]
```

### 8.3 Rules

```mermaid
stateDiagram-v2
    [*] --> wait
    wait --> incoming: after 1.2 s, the opponent serves
    incoming --> returned: player hits
    returned --> incoming: opponent hits
    incoming --> wait: point ends
    returned --> wait: point ends
    incoming --> game_over: a player reaches 11
    returned --> game_over: a player reaches 11
    game_over --> wait: R restarts
```

A point ends on two bounces on one half, a shot landing on the hitter's own half, a ball out, or a ball still alive after 5 s. Hitting before the bounce is allowed, to make up for webcam latency.

### 8.4 Computer opponent

It plays through the same paddle contact as the player; only its outgoing direction comes from its aim. It makes mistakes on purpose, so it can be beaten:

| Level | Reaction (s) | Max speed (m/s) | Miss chance | Aim error (m) | Shot flight time (s) |
|---|---|---|---|---|---|
| easy (default) | 0.28 | 2.2 | 25 % | 0.13 | 0.95 |
| normal | 0.20 | 3.0 | 14 % | 0.10 | 0.80 |
| hard | 0.13 | 4.2 | 6 % | 0.06 | 0.66 |

## 9. Smoothness and latency: the motion chain

How a real movement reaches the avatar on screen, with every stage that smooths or delays it:

```mermaid
flowchart TB
    A["camera<br/>30 fps"] --> B["Pose CNN<br/>every frame with play.py"]
    B --> C["BodyFilter<br/>One-Euro, 1.2 Hz + 5 · speed<br/>depth 0.6 Hz"]
    C --> D["UDP 5005<br/>localhost"]
    D --> E["TrackerInput, mirror mode<br/>MotionPredictor: each joint moves on<br/>along its velocity, at most 35 ms"]
    E --> F["mirror_joints + arm IK<br/>no extra smoothing"]
    F --> G["render<br/>60+ fps"]
    D --> H["easy and full modes<br/>UdpReceiver.sample:<br/>interpolation 35 ms in the past"]
    H --> G
```

| Stage | What it does | Effect |
|---|---|---|
| Camera, 30 fps | one image every 33 ms | at most 30 new poses per second |
| `Capture` scheduling | `--pose-every N` reuses the last Pose result on N−1 frames | N > 1 sends repeated poses |
| `BodyFilter` | One-Euro per joint | removes tremor, adds about 130 ms of smoothing when still, under 30 ms during a fast move |
| `UdpReceiver.sample(delay)` | estimates the clock offset (least-delayed packet), interpolates between the two states around `now − delay` | smooth, but `delay` late |
| `TrackerInput`, mirror | `MotionPredictor` (`game3d/motion.py`): draws every joint where it should be at the drawn frame, between two camera frames | moves on every drawn frame, and less lag than drawing the newest pose |
| `Avatar.update_mirror` | copies the predicted joints, no smoothing of its own | smoothing twice would only add lag |

### 9.1 Between two camera frames: `MotionPredictor`

The render loop runs at 60+ fps but receives 30 poses per second. Drawing the newest pose (the game before this change) showed each pose for two frames: the avatar moved in steps. The predictor moves each joint on along its last velocity until the next pose arrives:

$$
v_n = \frac{p_n - p_{n-1}}{t_n - t_{n-1}}, \qquad
r_n = \min\!\left(1,\ \frac{\lVert v_n\rVert}{\lVert v_{n-1}\rVert}\right)
$$

$$
\hat p(t) = p_n + v_n \cdot \min\!\big(t - a_n,\ H\, r_n\big)
$$

$$
d_k = d_{k-1} + \left(1 - e^{-\Delta t_k/\tau}\right)\big(\hat p(t_k) - d_{k-1}\big), \qquad \tau = 0.6\ \overline{(t_n - t_{n-1})}
$$

- $p_n$, $t_n$: newest joint position and the time its frame was filmed (tracker clock); $a_n$: when its packet **arrived** (game clock). Counting from the arrival, a packet that comes in late is still followed for the full horizon, so the hand does not stop for a moment.
- $H = 35$ ms: the horizon, just over one camera frame. $r_n$ shrinks it when the joint slows down, so a swing that stops dead overshoots by a few millimetres only.
- $d_k$: the drawn position at frame $k$. The smoothing hides the small correction when a new pose lands; $\tau$ follows the measured tracker rate (20 ms at 30 Hz, 30 ms at 20 Hz).
- After 0.25 s without a new pose, the joints go back to their last measured position and hold still. The body's sideways position goes through the same predictor.

**How it is measured.** Two scores need no ground truth, so they work on any recording of the drawn hand:

$$
\text{stepping} = \frac{\text{mean drawn speed, frames with no new pose}}{\text{mean drawn speed, frames with a new pose}}
$$

$$
\text{irregularity} = \frac{\sum_k \lvert v_k - v_{k-1}\rvert}{\sum_k v_k}
$$

Stepping is 1 when the hand moves as much between camera frames as when one arrives, about 0.4 when each pose is shown twice. Irregularity ($v_k$ = drawn speed at frame $k$, moving frames only) also counts tracker noise and real changes of speed: compare it before and after on the same recording, not against a fixed number. `tests/test_motion.py` also measures the lag (best time shift against the true movement) and the overshoot after a 2 m/s movement that stops dead.

| Case (simulation, `tests/test_motion.py`) | Lag | Stepping | Irregularity | Overshoot |
|---|---|---|---|---|
| 30 Hz, on time | 38 → **30** ms | 0.42 → **1.00** | 0.77 → **0.15** | 4 → 5 mm |
| 30 Hz, packets 0–15 ms late, uneven frame times | 54 → **38** ms | 0.41 → **0.97** | 0.75 → **0.23** | 6 → 13 mm |
| 20 Hz, on time | 48 → **42** ms | 0.31 → **0.93** | 0.99 → **0.16** | 5 → 6 mm |
| 20 Hz, late packets, uneven frame times | 64 → **52** ms | 0.30 → **0.80** | 0.99 → **0.29** | 6 → 8 mm |

Before → after. Targets checked by the tests at 30 Hz: lag not above before (and ≤ 30 ms on time), stepping ≥ 0.8, irregularity ≤ 0.25, overshoot ≤ 15 mm.

Through the real game, with a synthetic session replayed by the tracker (`tools.synth_raw`, then `perception.hand_sender --raw`) into `game3d.game` off-screen at 60 fps: stepping 0.42 → **0.86**, irregularity 0.80 → **0.32**, lag behind the camera frames 28 → **14** ms. These are synthetic data; to measure with the webcam:

```powershell
python play.py --motion-log recordings/motion_webcam.csv
```

```powershell
python -m game3d.motion recordings/motion_webcam.csv
```

The log has one row per drawn frame: time, drawn position of the paddle hand, and the tracker frame it comes from.

## 10. Tools, data and tests

```mermaid
flowchart TB
    cal["tools.calibrate"] --> cj[("calib/<br/>calibration.json")]
    rg["tools.record_gestures"] --> gd[("data/gestures/<br/>SESSION")]
    sr["tools.synth_raw"] -. "tests only" .-> gd
    gd --> gdt["tools.gesture_data<br/>summary, review"]
    gd --> tg["tools.train_gestures"]
    tg --> gm[("models/<br/>gesture_model.joblib")]
    tg --> gr[("reports/<br/>gestures.md")]
    cj & gm --> hs["perception.hand_sender<br/>started by play.py"]
    hs -- "--stats-out" --> e1[("reports/<br/>timing_*.json")]
    jl["tools.jitter --live"] --> jr[("recordings/<br/>jitter_*.jsonl.gz")]
    jr --> js["tools.jitter --sweep"] --> e3[("filter tables + CSV")]
    mg["tools.mock_generate"] --> mr[("recordings/<br/>mock_swings.jsonl")]
    mr --> rp["tools.replay"] -- "UDP 5005" --> gv["game3d.game<br/>game3d.viewer"]
    hs -- "UDP 5005" --> rc["tools.record"] --> sj[("recordings/<br/>session*.jsonl")]
    gv -- "--motion-log" --> ml[("recordings/<br/>motion_*.csv")] --> gmo["game3d.motion<br/>stepping, irregularity"]
```

| Test file | Tests | Covers |
|---|---|---|
| `tests/test_protocol.py` | 19 | JSON codec, datagram size, quaternion axes, interpolation, mock swings, UDP loopback, replay |
| `tests/test_perception.py` | 31 | One-Euro filters, perspective-correct features, calibration, hand choice, wrist fallback, quick setup, swing detection, body filter |
| `tests/test_gestures.py` | 4 | window features, train then recognize live, quiet when still, old models refused |
| `tests/test_game.py` | 37 | flight and bounces, paddle contact and tunnelling, aim help, rules, opponent, controls, mirror avatar, torso twist, raise-hand switch |
| `tests/test_motion.py` | 11 | avatar between camera frames: lag, stepping, irregularity and overshoot before and after, at 30 and 20 Hz, on time and with late packets; stale tracker, repeated frames, joints that come and go |

```powershell
python -m unittest discover -s tests -t .
```

Every test runs without a webcam and without opening a window: synthetic landmarks (`perception/synth.py` projects the mock player into a pinhole camera) and mock streams (`pong3d/mock.py`) replace the camera.

## 11. Limitations and next steps

**Motion**

- *Stepped motion*: done, section 9.1. Still to do: measure it with the webcam (`--motion-log`).
- *Rigid torso*: done, section 6.8 (torso twist). Pose estimates the depth of the hips less well than that of the shoulders: check with the webcam that the pelvis does not shake.
- *Fixed height and depth*: the pelvis stays at 0.92 m and at a fixed z. Crouching and stepping forward or back can be read from the image, like the sideways position.
- *Procedural legs*: knees and ankles are not sent; the feet move only after the body has moved 20 cm.
- *Fixed wrist*: in mirror mode, the paddle face follows a forehand / backhand rule. The palm plane from the hand model (section 6.4) could tilt it.

**Perception and ML**

- Depth from palm size is the noisiest axis; the paddle orientation comes from the palm, not from a real paddle.
- The stroke dataset is small and recorded by a few people: report the effect of the person (train on one, test on another).

**Game**

- No spin. One player against the computer: a second networked player was cut on purpose (README, section 6).
