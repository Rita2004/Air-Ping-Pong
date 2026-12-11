"""RawFrame -> PlayerState: hand choice, calibration, One-Euro filter, velocity, arm.

Stateful (filters, last good pose), one instance per stream:

    pipe = Pipeline(calib)
    for frame in frames:              # live (perception.capture) or from a raw file
        out = pipe.step(frame)
        state = out.to_state(seq=..., player_id=0)

The same object runs live in hand_sender and offline in tools.jitter, so the
before/after filter numbers are measured on the code that actually ships.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from pong3d.protocol import ArmPose, PlayerState, q_look, v_scale, v_sub

from .filters import LowPassVec, OneEuroQuat, OneEuroVec
from .mapping import (Calibration, HandFeatures, arm_from_pose, hand_features, paddle_orientation,
                      pose_arm_indices, pose_arm_world, select_hand)
from .raw import RawFrame

Vec3 = Tuple[float, float, float]


@dataclass
class FilterParams:
    """One-Euro settings. Position speeds in m/s, rotation speeds in quaternion units/s (~rad/s / 2)."""
    pos_min_cutoff: float = 1.0
    pos_beta: float = 4.0
    rot_min_cutoff: float = 1.5
    rot_beta: float = 3.0
    d_cutoff: float = 1.0
    vel_cutoff: float = 12.0     # Hz, low-pass on the velocity sent as paddle_vel
    reset_after: float = 0.5     # s without the hand -> restart the filters on reacquisition


@dataclass
class StepOutput:
    t: float
    tracking: bool
    pos: Vec3                         # sent (filtered unless the filter is off)
    rot: Tuple[float, float, float, float]
    vel: Optional[Vec3]
    arm: Optional[ArmPose]
    raw_pos: Optional[Vec3] = None    # before the filter (None when not tracking)
    raw_rot: Optional[Tuple[float, float, float, float]] = None
    features: Optional[HandFeatures] = None
    hand_index: Optional[int] = None
    pos_cutoff: float = 0.0           # One-Euro cutoff used this frame, Hz
    extra: dict = field(default_factory=dict)

    def to_state(self, seq: int = 0, player_id: int = 0) -> PlayerState:
        return PlayerState(t=self.t, paddle_pos=self.pos, paddle_rot=self.rot, paddle_vel=self.vel,
                           arm=self.arm, tracking=self.tracking, player_id=player_id, seq=seq)


class Pipeline:
    def __init__(self, calib: Calibration, use_filter: bool = True, params: Optional[FilterParams] = None,
                 use_arm: bool = True):
        self.calib = calib
        self.use_filter = use_filter
        self.params = params or FilterParams()
        self.use_arm = use_arm
        p = self.params
        self.f_pos = OneEuroVec(p.pos_min_cutoff, p.pos_beta, p.d_cutoff)
        self.f_rot = OneEuroQuat(p.rot_min_cutoff, p.rot_beta, p.d_cutoff)
        self.f_vel = LowPassVec(p.vel_cutoff)
        ready = (calib.x.t_mid, calib.y.t_mid, calib.z.t_mid)
        side = -1.0 if calib.left_handed else 1.0
        self.last_pos: Vec3 = ready
        self.last_rot = q_look((-0.1 * side, 0.15, 1.0), (0.35 * side, 0.9, 0.05))
        self.last_arm: Optional[ArmPose] = None
        self.last_t: Optional[float] = None      # time of the last tracked frame
        self.prev_out_pos: Optional[Vec3] = None
        self.last_s: Optional[float] = None      # last reliable palm scale
        self.wrist_offset: Optional[Vec3] = None # paddle position minus the Pose-wrist estimate

    def set_filter(self, on: bool) -> None:
        self.use_filter = on
        self._reset_filters()

    def _reset_filters(self) -> None:
        self.f_pos.reset()
        self.f_rot.reset()
        self.f_vel.reset()
        self.prev_out_pos = None

    def _wrist_estimate(self, frame: RawFrame):
        """Paddle position guessed from the Pose wrist (image), at the last known hand distance."""
        if frame.pose is None or self.last_s is None:
            return None
        p = frame.pose.img[pose_arm_indices(self.calib.left_handed)[2]]
        if p.visibility < 0.5:
            return None
        s, a = self.last_s, frame.aspect
        return self.calib.paddle_position(HandFeatures(-(p.x - 0.5) * a / s, -(p.y - 0.5) / s, -1.0 / s, s))

    def step(self, frame: RawFrame) -> StepOutput:
        t = frame.t
        left = self.calib.left_handed
        k = select_hand(frame, left)
        real_arm = pose_arm_world(frame, left) if self.use_arm else None
        wrist = self._wrist_estimate(frame) if self.use_arm else None
        feat = None

        if k is not None:
            source = "hand"
            hand = frame.hands[k]
            feat = hand_features(hand, frame.aspect)
            if feat.ok:
                self.last_s = feat.s
            elif self.last_s is not None:          # palm edge-on: keep the last good distance
                feat = hand_features(hand, frame.aspect, s_override=self.last_s)
            raw_pos = self.calib.paddle_position(feat)
            raw_rot = None
            if hand.world is not None:
                raw_rot, _ = paddle_orientation(hand.world, left)
            raw_rot = raw_rot or self.last_rot
            if wrist is not None:                  # learn where the paddle sits relative to the wrist
                off = v_sub(raw_pos, wrist)
                self.wrist_offset = off if self.wrist_offset is None else \
                    tuple(0.8 * o + 0.2 * n for o, n in zip(self.wrist_offset, off))
        elif wrist is not None and self.wrist_offset is not None:
            # hand lost (fast swings blur it) but the body model still sees the wrist: follow the wrist
            source = "pose"
            raw_pos = tuple(w + o for w, o in zip(wrist, self.wrist_offset))
            raw_rot = self.last_rot
        else:
            # nothing to follow: freeze the paddle and the arm (protocol: tracking=false repeats the last pose)
            arm = self.last_arm if real_arm is not None else None
            return StepOutput(t, False, self.last_pos, self.last_rot, None, arm, extra={"source": "none"})

        if self.last_t is not None and t - self.last_t > self.params.reset_after:
            self._reset_filters()
        if self.use_filter:
            pos = self.f_pos(t, raw_pos)
            rot = self.f_rot(t, raw_rot)
        else:
            pos, rot = raw_pos, raw_rot

        vel = None
        if self.prev_out_pos is not None and self.last_t is not None and t > self.last_t:
            vel = self.f_vel(t, v_scale(v_sub(pos, self.prev_out_pos), 1.0 / (t - self.last_t)))
        self.prev_out_pos = pos
        self.last_t = t

        arm = arm_from_pose(real_arm, pos, rot, self.calib) if real_arm is not None else None
        self.last_pos, self.last_rot, self.last_arm = pos, rot, arm
        return StepOutput(t, True, pos, rot, vel, arm, raw_pos=raw_pos, raw_rot=raw_rot, features=feat,
                          hand_index=k, pos_cutoff=self.f_pos.cutoff if self.use_filter else 0.0,
                          extra={"source": source})
