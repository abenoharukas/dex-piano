"""Shared physics loop for preflight, playback and evaluation."""
from __future__ import annotations

import mujoco

from src.baoding_feedback import Sample
from src.baoding_physics import (
    SUBSTEPS_PER_CTRL, BaodingConfig, BaodingLapJudge, BaodingMetrics, load_baoding_model,
)
from src.baoding_policy import BaodingParams, BaodingPolicy, FastOrbitPolicy, HOLD_POSE
from src.physics import CONTROL_DT, StribeckFriction


class Simulation:
    def __init__(self, config: BaodingConfig):
        self.config = config
        self.model = load_baoding_model(config)
        self.data = mujoco.MjData(self.model)
        self.judge = BaodingLapJudge(self.model, config)
        self.friction = StribeckFriction(self.model)
        self.judge.initialize_hand_pose(self.data, HOLD_POSE)

    def step(self, policy, *, record=None, miss_command=False):
        obs = self.judge.build_observation(self.data)
        if record is not None:
            record.append(Sample.capture(obs, self.model, self.data, self.judge))
        targets = HOLD_POSE if policy is None else policy.step(obs)
        # Optional actuator delay test. Physics keeps running with the last
        # command. The controller receives no advance notice of the delay.
        if not miss_command:
            self.judge.apply_targets(self.data, targets)
        for _ in range(SUBSTEPS_PER_CTRL):
            self.friction.step_update(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
            self.judge.observe_substep(self.data)


def run_trial(
    cfg: BaodingConfig,
    params: BaodingParams | FastOrbitPolicy,
    duration_s: float,
    hold_only: bool = False,
    *, cancelled=None, record=None,
) -> BaodingMetrics:
    sim = Simulation(cfg)
    policy = params if isinstance(params, FastOrbitPolicy) else BaodingPolicy(params=params, direction=cfg.target_direction)
    for _ in range(round(duration_s / CONTROL_DT)):
        if cancelled and cancelled():
            raise InterruptedError("New size selected")
        sim.step(None if hold_only else policy, record=record)
        if sim.judge.dropped:
            break
    return sim.judge.summarize(duration_s)
