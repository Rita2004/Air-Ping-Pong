# PlayerState protocol, version 1

The single message between perception (Dev A) and the game (Dev B). Source of truth in code: `pong3d/protocol.py`. Any change goes through that file, this doc and `tests/test_protocol.py` in the same commit, approved by both devs.

## Transport

- UDP, one compact UTF-8 JSON object per datagram, at most 1400 bytes (a full message is about 470 bytes).
- About 30 Hz, one message per camera frame.
- Port 5005: tracker to the game on the same PC. One sender per port.
- Recordings: `.jsonl`, one message per line, same JSON. `tools.replay` sends them with their original timing.

## Coordinate frame (player frame)

Meters. Origin on the floor, under the center of the table.

- +x: to the player's right
- +y: up
- +z: from the player toward the opponent

Table surface at y = 0.76, table ends at z = -1.37 and z = +1.37, sides at x = -0.7625 and x = +0.7625, net top at y = 0.9125. The local player stands at z < -1.37.

This is also Ursina's world frame (x right, y up, z forward), so positions go into `entity.position` unchanged.

## Paddle orientation

`paddle_rot` is a unit quaternion (w, x, y, z), Hamilton convention, rotating paddle-local vectors into the player frame. Paddle-local axes:

- +y: from the handle to the blade tip
- +z: normal of the forehand rubber (red side)
- +x: y cross z

`q_look(forward, up)` builds it from a face normal and a handle direction; `q_axes(q)` goes back. In Ursina, `entity.quaternion = Quat(w, x, y, z)` gives the right result (checked against Panda3D for 500 random orientations).

## Fields

Required:

- `t` (float): sender clock in seconds, monotonic. Only meaningful relative to the same sender: never compare t values coming from two PCs.
- `paddle_pos` ([x, y, z]): blade center, meters, player frame.

Optional, with defaults:

- `v` (int, 1): protocol version. A receiver rejects a version higher than its own.
- `pid` (0 or 1, 0): player id. Always 0 for now (one player per game); kept so a second player can be added without a version bump.
- `seq` (int, 0): +1 per message from a sender. Receivers drop packets whose seq is not newer than the last one, and detect a restarted sender (seq jumps back after a silence over 1 s or by more than 1000).
- `paddle_rot` ([w, x, y, z], identity): see above. Normalized on decode.
- `paddle_vel` ([vx, vy, vz] or absent): filtered paddle velocity in m/s. Absent means the receiver differentiates positions itself.
- `gesture` ("none", "forehand", "backhand", "smash"; default "none"): classifier label for the current frame.
- `gesture_conf` (0 to 1, 0): classifier confidence.
- `gesture_id` (int, 0): increases by 1 each time a new swing is detected. The game triggers a swing animation when gesture_id changes, not when gesture changes. This survives lost and duplicated packets and two identical swings in a row.
- `tracking` (bool, true): false when the paddle cannot be followed. When only the hand is lost (motion blur in fast swings) but Pose still sees the wrist, the tracker follows the wrist and `tracking` stays true. When both are lost it is false and the pose fields repeat the last good values, so the paddle freezes instead of jumping.
- `body` ({"x": float, "j": {joint: [x, y, z]}} or absent): the real body, for the avatar to copy (mirror mode). `j` holds MediaPipe Pose world joints in meters, player axes, origin between the hips: `ls`/`rs` shoulders, `le`/`re` elbows, `lw`/`rw` wrists, `li`/`ri` hand tips, `lh`/`rh` hips (l/r = the person's own left/right; joints Pose cannot see are left out). `x` is how far the body stands to the side of the camera's center line, in meters, + = the player's right (measured in the image, scaled by the torso length). About 470 bytes for a full message. Built by `perception/body.py`.
- `arm` ({shoulder, elbow, wrist} or absent): joint positions in meters, player frame, for the arm holding the paddle. Absent when Pose does not see the arm. Positions rather than angles, so the game can run two-bone IK or read angles itself.

Unknown keys are ignored, so adding an optional field does not need a version bump. Changing the meaning or unit of an existing field does.

## Gesture timing

The label switches on a few frames after the forward swing starts (the classifier needs a window of frames and 2 confident frames in a row) and stays on for 0.25 s; a new event cannot fire within 0.8 s of the previous one (`perception/gestures.py`, `GestureRecognizer`). The mock generator reproduces a 66 ms delay (`gesture_delay=0.066`). The game uses the label for feedback and gives a recognized smash 15 % more power; the ball physics itself uses the paddle pose and velocity.

## Example

A real forehand frame from `recordings/mock_swings.jsonl`, for example:

```json
{"v":1,"pid":0,"seq":57,"t":1.9,"paddle_pos":[0.1905,1.1593,-1.3812],"paddle_rot":[0.92791,0.14549,-0.13011,-0.31762],"gesture":"forehand","gesture_conf":0.942,"gesture_id":1,"tracking":true,"paddle_vel":[-3.641,2.883,1.878],"arm":{"shoulder":[0.199,1.36,-1.78],"elbow":[0.2535,1.0916,-1.6575],"wrist":[0.1072,1.0452,-1.4353]}}
```
