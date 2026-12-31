"""Local feedback around a verified orbit, using only palm-frame observations."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from src.physics import CONTROL_DT

FINGERS = ("thumb", "index", "middle", "ring", "little")


@dataclass
class Support:
    ball: int
    finger: str
    joints: tuple[str, ...]
    inverse: np.ndarray
    inward: np.ndarray


@dataclass
class Sample:
    positions: np.ndarray
    velocities: np.ndarray
    contacts: tuple
    touching: bool
    supports: tuple[Support, ...] = ()

    @classmethod
    def read(cls, obs):
        return cls(np.array([obs.ball_a_pos_palm, obs.ball_b_pos_palm]),
                   np.array([obs.ball_a_vel_palm, obs.ball_b_vel_palm]),
                   (obs.ball_a_contacts, obs.ball_b_contacts), obs.balls_touching)

    @classmethod
    def capture(cls, obs, model, data, judge):
        """Linearize the supporting fingers during the existing verification run."""
        sample = cls.read(obs)
        rotation = data.xmat[judge.palm_bid].reshape(3, 3)
        jac = np.empty((3, model.nv))
        supports = {}
        for i, gid in enumerate((judge.ball_a_gid, judge.ball_b_gid)):
            for c in data.contact:
                if gid not in c.geom:
                    continue
                other = c.geom[1] if c.geom[0] == gid else c.geom[0]
                finger = judge.geom_region.get(other)
                if finger not in FINGERS:
                    continue
                joints = tuple(j for j in obs.hand_qpos if finger in j)
                cols = [model.joint(j).dofadr[0] for j in joints]
                mujoco.mj_jac(model, data, jac, None, c.pos, model.geom_bodyid[other])
                J = rotation.T @ jac[:, cols]
                # Damped inverse bounds the gain near a straight finger.
                inverse = np.linalg.solve(J @ J.T + .025**2 * np.eye(3), J).T
                inward = rotation.T @ (data.geom_xpos[gid] - c.pos)
                inward /= max(np.linalg.norm(inward), 1e-8)
                supports[i, finger] = Support(i, finger, joints, inverse, inward)
        sample.supports = tuple(supports.values())
        return sample


class BallFeedback:
    """Track small errors; brake in the measured grasp on loss of tracking."""

    def __init__(self, reference):
        self.reference = reference
        self.reset()

    def reset(self):
        self.grip = None
        self.brake_time = None
        self.hold_reference = None
        self.corrections = 0
        self.error_mm = 0.
        self.previous = {}
        self.active = False

    def adjust(self, obs, targets):
        if obs.t == 0:
            self.reset()
        actual = Sample.read(obs)
        tick = min(round(obs.t / CONTROL_DT), len(self.reference) - 1)
        ref = self.reference[tick]
        error = ref.positions - actual.positions
        slip = ref.velocities - actual.velocities
        self.active = False
        # Predict two control periods ahead. Beyond the local contact model,
        # continuing the time-indexed sweep can fling a ball over the edge.
        risk = np.linalg.norm(error + 2 * CONTROL_DT * slip, axis=1).max()
        # Near the heel, stopping before the thumb arrives can leave a
        # rolling ball unsupported. Continue a nearby planned interception.
        intercept = any(
            pos[1] < .030 and vel[1] < 0 and not set(contacts).intersection(FINGERS)
            for pos, vel, contacts in zip(actual.positions, actual.velocities, actual.contacts)
        ) and np.linalg.norm(error, axis=1).max() < .008
        if self.grip is None and risk > .0025 and not intercept:
            self.grip = dict(obs.hand_qpos)
            self.brake_time = obs.t
            self.hold_reference = Sample(actual.positions, np.zeros_like(actual.velocities),
                                         actual.contacts, actual.touching, ref.supports)
            self.previous = {}
        if self.grip is not None:
            # Stabilize around the caught positions, not a moving orbit.
            targets = dict(self.grip)
            ref = self.hold_reference
            error = ref.positions - actual.positions
            slip = -actual.velocities
        self.error_mm = float(np.linalg.norm(error, axis=1).max()) * 1000
        if (self.error_mm < .01 and np.max(np.abs(slip)) < .001
                and actual.contacts == ref.contacts and actual.touching == ref.touching
                and not self.previous):
            return targets

        motion = .45 * error + .018 * slip
        if actual.touching:
            motion = .75 * motion + .25 * motion[::-1]
        delta = {}
        for support in ref.supports:
            i = support.ball
            if support.finger in actual.contacts[i]:
                shift = motion[i]
            elif self.grip is not None:
                continue
            else:
                # Close a small gap toward the displaced ball before pushing.
                shift = .0003 * support.inward - .6 * error[i] - .012 * slip[i]
            for joint, change in zip(support.joints, support.inverse @ shift):
                delta[joint] = delta.get(joint, 0.) + change
        updated = {}
        limit = .015 if self.grip is not None else .09
        for joint in self.previous.keys() | delta.keys():
            old = self.previous.get(joint, 0.)
            change = float(np.clip(delta.get(joint, 0.), -limit, limit))
            offset = old + float(np.clip(change - old, -.035, .035))
            if abs(offset) > 1e-6:
                updated[joint] = offset
                targets[joint] += offset
        self.previous = updated
        self.active = bool(updated)
        self.corrections += int(self.active)
        return targets
