"""Unified policy protocol and frozen Stage 1 evaluation configuration.

Strict separation between Judge and Policy:
  - `plan(score: Score) -> Plan` receives ONLY standardized notes and CC64 pedal
    events (no filename, track title, composer, or song fingerprint).
  - `step(plan, t, observation) -> Targets` runs at 50 Hz (every 20 ms) and receives
    ONLY allowed physical sensor observations (never MjModel/MjData or hidden
    perturbation parameters).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Protocol

import numpy as np

from physics import (
    CONTROL_DT,
    CONTROL_HZ,
    JOINT_LIMIT_TOLERANCE_RAD,
    MAX_PENETRATION_LIMIT_M,
    PRESS_ANGLE_RAD,
    RELEASE_ANGLE_RAD,
    SIM_TIMESTEP_S,
)

# Frozen neutral resting pose of Dex5-S right hand (hovering clear of all white & black keys)
FROZEN_IDLE_JOINTS: Mapping[str, float] = MappingProxyType({
    "right_thumb_pitch_joint": -0.10,
    "right_thumb_roll_joint": -0.25,
    "right_thumb_yaw1_joint": 0.45,
    "right_thumb_yaw2_joint": -0.10,
    "right_thumb_yaw3_joint": -0.10,
    "right_index-finger_roll1_joint": 0.06,
    "right_index-finger_yaw_joint": 0.0,
    "right_index-finger_roll2_joint": -0.52,
    "right_index-finger_roll3_joint": -0.38,
    "right_middle-finger_roll1_joint": 0.06,
    "right_middle-finger_yaw_joint": 0.0,
    "right_middle-finger_roll2_joint": -0.52,
    "right_middle-finger_roll3_joint": -0.38,
    "right_ring-finger_roll1_joint": 0.06,
    "right_ring-finger_yaw_joint": 0.0,
    "right_ring-finger_roll2_joint": -0.52,
    "right_ring-finger_roll3_joint": -0.38,
    "right_little-finger_pitch_joint": -0.08,
    "right_little-finger_roll1_joint": -0.06,
    "right_little-finger_yaw_joint": 0.0,
    "right_little-finger_roll2_joint": -0.52,
    "right_little-finger_roll3_joint": -0.38,
})

FROZEN_LEFT_IDLE_JOINTS: Mapping[str, float] = MappingProxyType({
    "left_thumb_pitch_joint": -0.10,
    "left_thumb_roll_joint": -0.25,
    "left_thumb_yaw1_joint": -0.45,
    "left_thumb_yaw2_joint": 0.10,
    "left_thumb_yaw3_joint": 0.10,
    "left_index-finger_roll1_joint": -0.06,
    "left_index-finger_yaw_joint": 0.0,
    "left_index-finger_roll2_joint": -0.52,
    "left_index-finger_roll3_joint": -0.38,
    "left_middle-finger_roll1_joint": -0.06,
    "left_middle-finger_yaw_joint": 0.0,
    "left_middle-finger_roll2_joint": -0.52,
    "left_middle-finger_roll3_joint": -0.38,
    "left_ring-finger_roll1_joint": -0.06,
    "left_ring-finger_yaw_joint": 0.0,
    "left_ring-finger_roll2_joint": -0.52,
    "left_ring-finger_roll3_joint": -0.38,
    "left_little-finger_pitch_joint": 0.08,
    "left_little-finger_roll1_joint": -0.06,
    "left_little-finger_yaw_joint": 0.0,
    "left_little-finger_roll2_joint": -0.52,
    "left_little-finger_roll3_joint": -0.38,
})

HAND_JOINT_NAMES: tuple[str, ...] = tuple(FROZEN_IDLE_JOINTS.keys())
LEFT_HAND_JOINT_NAMES: tuple[str, ...] = tuple(FROZEN_LEFT_IDLE_JOINTS.keys())


@dataclass(frozen=True)
class FrozenEvalConfig:
    version: str = "stage1_frozen_v1"
    control_hz: float = CONTROL_HZ
    control_dt: float = CONTROL_DT
    sim_timestep_s: float = SIM_TIMESTEP_S
    prep_time_s: float = 0.80
    tail_time_s: float = 0.60
    match_window_s: float = 0.080
    chord_onset_tol_s: float = 0.015
    press_angle_rad: float = PRESS_ANGLE_RAD
    release_angle_rad: float = RELEASE_ANGLE_RAD
    max_penetration_m: float = MAX_PENETRATION_LIMIT_M
    joint_limit_tolerance_rad: float = JOINT_LIMIT_TOLERANCE_RAD
    max_rehearsal_sim_steps: int = 250_000
    seed: int = 20261230
    initial_wrist: tuple[float, float, float] = (0.0, 0.0, 0.010)
    initial_left_wrist: tuple[float, float, float] = (0.0, 0.0, 0.010)
    allowed_observations: tuple[str, ...] = (
        "t",
        "wrist_qpos",
        "wrist_qvel",
        "hand_qpos",
        "hand_qvel",
        "left_wrist_qpos",
        "left_wrist_qvel",
        "left_hand_qpos",
        "left_hand_qvel",
        "key_qpos",
        "key_qvel",
        "key_contacts",
        "pedal_pos",
    )


EVAL_CONFIG = FrozenEvalConfig()


@dataclass(frozen=True)
class Note:
    """Standardized MIDI note stripped of any song or track metadata."""

    id: int
    start_s: float
    end_s: float
    pitch: int       # Standard MIDI note number (88-key range is 21..108)
    velocity: int    # Standard MIDI velocity (1..127)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass(frozen=True)
class PedalEvent:
    """Standardized sustain pedal (CC64) event."""

    time_s: float
    value: int  # 0..127 (>= 64 engages damper sustain)


@dataclass(frozen=True)
class Score:
    """Metadata-free musical score passed into `policy.plan(score)`."""

    notes: tuple[Note, ...]
    pedals: tuple[PedalEvent, ...] = ()


@dataclass(frozen=True)
class Observation:
    """Allowed physical sensor snapshot passed to `policy.step(plan, t, obs)` at 50 Hz."""

    t: float
    wrist_qpos: tuple[float, float, float]
    wrist_qvel: tuple[float, float, float]
    hand_qpos: dict[str, float]
    hand_qvel: dict[str, float]
    key_qpos: np.ndarray  # shape (88,), read-only, index = pitch - 21
    key_qvel: np.ndarray  # shape (88,), read-only, index = pitch - 21
    key_contacts: tuple[tuple[int, str], ...] = ()
    pedal_pos: float = 0.0
    left_wrist_qpos: tuple[float, float, float] = (0.0, 0.0, 0.010)
    left_wrist_qvel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    left_hand_qpos: dict[str, float] = field(default_factory=dict)
    left_hand_qvel: dict[str, float] = field(default_factory=dict)


@dataclass
class Targets:
    """Actuator position commands returned every 20 ms by `policy.step(...)`."""

    wrist: tuple[float, float, float] = (0.0, 0.0, 0.010)
    joints: dict[str, float] = field(default_factory=lambda: dict(FROZEN_IDLE_JOINTS))
    pedal: float = 0.0
    left_wrist: tuple[float, float, float] | None = None
    left_joints: dict[str, float] | None = None


class PianistPolicyModule(Protocol):
    def plan(self, score: Score) -> Any: ...
    def step(self, plan: Any, t: float, observation: Observation) -> Targets: ...
