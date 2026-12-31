"""Search smooth joint controls for a specified pair of wooden balls.

Each branch advances a separate MuJoCo simulation. Only joint targets are
exported. The final replay starts from the standard scene and uses the judge.
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baoding_motion import SETTLE, diameter_mm, segment, plan_path
from src.baoding_physics import BaodingLapJudge, SUBSTEPS_PER_CTRL, load_baoding_model
from src.baoding_policy import BaodingParams, BaodingPolicy, FastOrbitPolicy, HOLD_POSE
from src.physics import JOINT_LIMIT_TOLERANCE_RAD, StribeckFriction
from src.baoding_trial import run_trial
from src.baoding_feedback import BallFeedback

SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


class Branch(NamedTuple):
    state: np.ndarray
    theta: float
    score: float
    history: list
    degrees: float
    centers: np.ndarray


class Simulator:
    def __init__(self, cfg):
        m = self.model = load_baoding_model(cfg)
        d = self.data = mujoco.MjData(m)
        self.judge = BaodingLapJudge(m, cfg)
        self.friction = StribeckFriction(m)
        self.judge.initialize_hand_pose(d, HOLD_POSE)
        self.ids = m.actuator_trnid[:, 0]
        self.names = [m.joint(i).name for i in range(m.nu)]
        self.tips = [i for i in range(m.ngeom) if "silicone" in m.geom(i).name and "3_link" in m.geom(i).name]
        self.spacing = cfg.ball_radius_m + cfg.radius_b
        # Large balls need a wider, more open cup during a swap.
        self.large = max(cfg.ball_radius_m, cfg.radius_b) > .020
        self.max_height = (.173 if self.large else .166) + max(cfg.ball_radius_m, cfg.radius_b)
        self.x_limit, self.y_min, self.y_max = (.042, .018, .109) if self.large else (.038, .026, .095)
        self.travel_cost, self.reverse_cost = (.009, .5) if self.large else (.038, 1.3)
        self.lo, self.hi = m.jnt_range[:m.nu].T
        self.safe_lo = self.lo - JOINT_LIMIT_TOLERANCE_RAD
        self.safe_hi = self.hi + JOINT_LIMIT_TOLERANCE_RAD

    def snapshot(self):
        state = np.empty(mujoco.mj_stateSize(self.model, SPEC))
        mujoco.mj_getState(self.model, self.data, state, SPEC)
        return state

    def step(self):
        # A transient violation between control ticks invalidates every
        # continuation of this branch, even if the next target recovers.
        q = self.data.qpos[:self.model.nu]
        for _ in range(SUBSTEPS_PER_CTRL):
            self.friction.step_update(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
            if ((q < self.safe_lo).any() or (q > self.safe_hi).any()
                    or (self.data.ncon and self.data.contact.dist.min() <= -.002)):
                return False
        return True

    def centers(self):
        a, b = self.data.xpos[[self.judge.ball_a_bid, self.judge.ball_b_bid]]
        return a, b, math.atan2(a[1] - b[1], a[0] - b[0])

    def rollout(self, job):
        state, u, v, theta = job
        m, d = self.model, self.data
        mujoco.mj_setState(m, d, state, SPEC)
        reverse = angle = penetration = 0.
        path = []
        for target in segment(u, v):
            d.ctrl[:] = target[self.ids]
            if not self.step():
                return None
            path.append(d.geom_xpos[self.tips])
            if d.ncon:
                penetration = max(penetration, -min(d.contact.dist) * 1000)
            q = d.qpos[:m.nu]
            a, b, new = self.centers()
            delta = math.degrees((new - theta + math.pi) % (2 * math.pi) - math.pi)
            theta = new
            angle += delta
            reverse += max(0., -delta)
            if (max(q - self.hi) > .004 or max(self.lo - q) > .004
                    or min(a[2], b[2]) < .15 or max(a[2], b[2]) > self.max_height
                    or max(abs(a[0]), abs(b[0])) > self.x_limit or min(a[1], b[1]) < self.y_min
                    or max(a[1], b[1]) > self.y_max or math.dist(a[:2], b[:2]) < .76 * self.spacing):
                return None
        xy = np.r_[a, b] * 1000
        x, y = (xy[:2] + xy[3:5]) / 2
        center_cost = abs(x) + .85 * abs(y - 56) + .5 * max(0, (math.dist(a, b) - self.spacing) * 1000 - 7)
        if self.large:
            # Penalize outward momentum before the ball reaches the palm edge.
            for ball, dof in ((a, self.judge.ball_a_dof_adr), (b, self.judge.ball_b_dof_adr)):
                px, py = (ball[:2] + .06 * d.qvel[dof:dof+2]) * 1000
                center_cost += 2 * max(0, abs(px) - 31, 24 - py, py - 93)
        travel = np.linalg.norm(np.diff(path, axis=0), axis=2).sum() * 1000
        gain = (angle - self.travel_cost * travel - self.reverse_cost * reverse - .16 * np.sum((v-u)**2)
                - 40 * max(0, penetration - 1.55) - 1.2 * max(0, 12 - angle))
        return self.snapshot(), theta, gain, center_cost, xy, angle


def initialize(cfg):
    global worker
    worker = Simulator(cfg)


def rollout(job):
    return worker.rollout(job)


def valid_orbit(result):
    return (result.completed_full_laps == 2 and not result.dropped
            and not result.solver_warnings and not result.cheat_violation
            and not result.joint_limit_violations and not result.stack_pause_steps
            and result.max_penetration_m < .002)


def verify_motion(policy, cancelled):
    reference = []
    result = run_trial(policy.config, policy, policy.duration_s, cancelled=cancelled, record=reference)
    if valid_orbit(result):
        policy.feedback = BallFeedback(reference)
        policy.mode = "SETTLE"
    return result


def verified_policy(a, b, *, progress=None, cancelled=None, attempt=0):
    """Verify the exact scene locally before allowing the viewer to move."""
    path = plan_path(a, b)
    cache = path.parents[2] / "logs" / "baoding" / "plans" / path.name
    for candidate in (path, cache):
        if not candidate.is_file():
            continue
        try:
            plan = json.loads(candidate.read_text(encoding="utf-8"))
            policy = FastOrbitPolicy(a, b, plan=plan)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if valid_orbit(verify_motion(policy, cancelled)):
            return policy

    for n in range(2):
        if cancelled and cancelled():
            raise InterruptedError("New size selected")
        large = max(a, b) > 40
        seed = (79 if large else 75) + 2 * attempt + n
        def update(angle):
            if progress:
                progress(n + 1, angle)
        try:
            width = (10 if large else 8) + 4*n
            plan, policy = search(
                a, b, seed, 8, width, 230 if large else 170,
                progress=update, cancelled=cancelled, return_policy=True,
            )
        except RuntimeError as exc:
            print(f"Search {seed} for {a} x {b} mm: {exc}", flush=True)
            continue
        try:
            cache.parent.mkdir(exist_ok=True, parents=True)
            with NamedTemporaryFile("w", dir=cache.parent, delete=False) as temp:
                json.dump(plan, temp)
            Path(temp.name).replace(cache)
        except OSError as exc:
            print(f"Cannot cache this verified motion: {exc}", flush=True)
        return policy
    raise RuntimeError("Could not verify a two-lap motion for these diameters")


def search(a, b, seed, workers, width, steps, *, progress=None, cancelled=None, return_policy=False):
    cfg = FastOrbitPolicy.configuration(a, b)
    sim = Simulator(cfg)
    def vec(pose):
        return np.array([pose[name] for name in sim.names])
    policy = BaodingPolicy(BaodingParams())
    hold = vec(HOLD_POSE)
    rec = vec(policy.params.recenter_pose_dict())
    waves = [vec(policy._compute_swap_pose(t, 0, 0, 0, 0)) for t in np.arange(1., 3., .05)]
    rng = np.random.default_rng(seed)
    for _ in range(SETTLE):
        if not sim.step():
            raise RuntimeError("Initial settling exceeded joint or contact limits")
    beam = [Branch(sim.snapshot(), sim.centers()[2], 0., [hold], 0., np.zeros(6))]
    if sim.large:
        local_prob, blend_prob = .64, .94
        base, middle, tip, curl = .12, .18, .12, 1.05
        path_cost, end_cost = .055, .9
    else:
        local_prob, blend_prob = .44, .8
        base, middle, tip, curl = .45, .45, .38, 1.67
        path_cost, end_cost = .08, 1.6
    next_check = 737
    with mp.get_context("spawn").Pool(workers, initialize, (cfg,)) as pool:
        for i in range(steps):
            if cancelled and cancelled():
                raise InterruptedError("New size selected")
            jobs = []
            for k in range(width * 8):
                parent = beam[k % len(beam)]
                u = parent.history[-1]
                w = waves[rng.integers(len(waves))].copy()
                r = rng.random()
                if r < .19:
                    w = rec
                elif r < local_prob:
                    w = u
                elif r < .72:
                    w[:5] = rec[:5]
                elif r < blend_prob:
                    w = (hold + w) * .5
                noise = rng.normal(size=22) * rng.uniform(.12, .55)
                noise[[6, 10, 14, 17, 19]] *= .7
                v = np.clip(w + noise, sim.lo + .05, sim.hi - .05)
                v = np.clip(v, u - .85, u + .85)
                for h, y, z in ((5, 7, 8), (9, 11, 12), (13, 15, 16), (18, 20, 21)):
                    sign = -1 if h == 18 else 1
                    v[h] = sign * max(base, v[h] * sign)
                    v[y] = min(-middle, v[y], v[h] * sign - curl)
                    v[z] = min(-tip, v[z])
                if i > 2:
                    active = rng.random(5) < rng.uniform(.4, 1.)
                    v = np.where(np.repeat(active, [5, 4, 4, 4, 5]), v, u)
                jobs.append((parent.state, u, v, parent.theta))
            candidates = []
            for k, result in enumerate(pool.map(rollout, jobs, chunksize=2)):
                if result is None:
                    continue
                state, theta, gain, cost, xy, delta = result
                parent = beam[k % len(beam)]
                score = parent.score + gain - path_cost * cost
                branch = Branch(state, theta, score, parent.history + [jobs[k][2]], parent.degrees + delta, xy)
                candidates.append((score - end_cost * cost, branch))
            beam = []
            for _, candidate in sorted(candidates, key=lambda item: -item[0]):
                if any(np.linalg.norm(candidate.centers - other.centers) < 3 and
                       np.linalg.norm(candidate.history[-1] - other.history[-1]) < .5 for other in beam):
                    continue
                beam.append(candidate)
                if len(beam) == width:
                    break
            if not beam:
                raise RuntimeError("No admissible next action")
            best = beam[0]
            if progress:
                progress(best.degrees)
            elif i % 10 == 0:
                print(a, b, i, round(best.degrees), flush=True)
            if best.degrees >= next_check:
                # Include one second of sustained contact after stopping. A plan
                # can roll back or overshoot a joint limit during this interval.
                plan = dict(diameters_mm=[a, b], joints=sim.names,
                            poses=np.array(best.history[1:]).tolist(), seed=seed)
                replay = FastOrbitPolicy(a, b, plan=plan)
                result = verify_motion(replay, cancelled)
                if valid_orbit(result):
                    return (plan, replay) if return_policy else plan
                print(f"Replay at {best.degrees:.1f}° rejected: "
                      f"net={result.signed_progress_deg:.1f}°, drop={result.drop_reason or 'none'}, "
                      f"limits={result.joint_limit_violations}, stack={result.stack_pause_steps}, "
                      f"penetration={result.max_penetration_m * 1000:.2f} mm", flush=True)
                # Allow a different final grip without replaying every 0.1 s.
                next_check = best.degrees + 15
                if next_check > 820:
                    raise RuntimeError("Final grip failed verification")
    raise RuntimeError(f"Only reached {best.degrees:.1f} degrees")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=diameter_mm)
    parser.add_argument("b", type=diameter_mm)
    parser.add_argument("--seed", type=int, default=75)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--steps", type=int, default=135)
    args = parser.parse_args()
    result = search(args.a, args.b, args.seed, args.workers, args.width, args.steps)
    path = plan_path(args.a, args.b)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result).replace("], [", "],\n [") + "\n")
