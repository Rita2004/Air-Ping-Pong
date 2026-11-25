# Dev A Week 2: What Changed in the Ping-Pong Game

Nov 25, 2026 · @Hello

Everything that changed since the first version of the project, in plain words.

## 1. The paddle now follows your hand properly

**Before:** the program guessed where the paddle should be using fixed numbers. They were the same for everyone, so the paddle often landed in the wrong place or moved too little or too much.

**Now:**

- **It corrects for distance.** A hand far from the camera looks smaller and moves less in the picture. The program takes that into account, so the same real movement gives the same paddle movement whether you're near or far.
- **Full calibration** (`tools/calibrate.py`): you show 7 poses (ready, left, right, low, high, back, forward), and the game fits the table to *your* reach. It's saved in a file and loaded automatically.
- **Quick setup:** if you don't want to calibrate, hold your hand still for 1 second and that becomes the starting position.

## 2. The paddle no longer shakes

**Before:** the hand detection trembles a little even when you're still, so the paddle shook.

**Now:** a smoothing filter (the "One-Euro filter") steadies it. It smooths a lot when your hand is still and very little when you swing fast, so the paddle stays steady without falling behind your swing.

There's also a tool to **measure** the shaking with and without the filter (`tools/jitter.py`). It prints a before/after table you can put in your report.

## 3. The arm is shown

**Before:** only the paddle was sent; the arm field was empty.

**Now:** the program also tracks your body (shoulder, elbow, wrist) and sends an arm the game can draw. The arm always holds the paddle and bends like yours. It also uses your body to tell which hand holds the paddle when both hands are visible.

## 4. A tool to record strokes for training

**Before:** there was no way to collect the data needed to teach the game to recognise strokes.

**Now:**

- **`tools/record_gestures.py`:** the screen says "FOREHAND!" and you swing. It finds the swing on its own, saves the raw hand and body points with the right label, and records a video. If you didn't really swing, it asks again.
- **`tools/gesture_data.py`:** this tool works with the recordings. It can:
  - count what you've recorded and what's still missing (the goal is 50 of each stroke);
  - replay the video with the labels so you can throw out bad strokes;
  - create the training file for next week's classifier.

## 5. Easy demo

- **`demo.py`:** one command opens everything. `python demo.py` uses the webcam, and `python demo.py --no-camera` plays recorded swings with no camera needed.

## 6. Testing without a camera

- The program can create **fake hand and body data** from the mock swings. That allowed testing everything without a webcam, and lets you try the tools that way too.
- **25 new automatic tests** were added (43 in total, all passing).

## 7. Small fixes and housekeeping

- **`requirements.txt`** now lists OpenCV and numpy (the missing OpenCV caused the `cv2` error).
- A test that failed only on Windows (a file left open) is fixed.
- Two old tests now check the new calibration instead of the removed fixed numbers.
- **README** has new sections: the quick demo, how to run the Dev A part, the week 2 status, and a note for Dev B.
- **`.gitignore`** keeps personal or large files out of git: the calibration file, recording videos and generated data.

## What did not change

- **The message format** sent to the game (`docs/PROTOCOL.md`) is the same, so Dev B's code still works. The only difference is that the `arm` field is now filled in.
- **Stroke recognition** (forehand, backhand, smash) is still off. That's next week's job, using the data recorded with the new tools.
