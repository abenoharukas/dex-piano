"""Unit & physical honesty regression tests for single-hand Dex5-S Baoding balls."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baoding_physics import (
    SUBSTEPS_PER_CTRL,
    BaodingConfig,
    BaodingLapJudge,
    load_baoding_model,
)
from src.baoding_policy import BaodingPolicy, HOLD_POSE, FastOrbitPolicy, SingleTurnPolicy
from src.physics import StribeckFriction


def test_lap_judge_honesty_and_anti_stacking() -> None:
    cfg = BaodingConfig(ball_radius_m=0.0135, target_direction=1)
    model = load_baoding_model(cfg)
    data = mujoco.MjData(model)
    judge = BaodingLapJudge(model, cfg)
    assert judge.cheat_violation == "", f"Unexpected structural violation: {judge.cheat_violation}"
    assert model.nu == 22 and model.neq == 0

    judge.initialize_hand_pose(data, HOLD_POSE)
    r_palm = data.xmat[judge.palm_bid].reshape(3, 3)
    p_palm = data.xpos[judge.palm_bid].copy()

    # 1. Pure in-place ball spin without orbital motion must count 0 degrees
    for _ in range(30):
        data.qvel[judge.ball_a_dof_adr + 3 : judge.ball_a_dof_adr + 6] = [0.0, 0.0, 25.0]
        mujoco.mj_forward(model, data)
        judge.observe_substep(data, count_rotation=True)
    assert abs(math.degrees(judge.net_angle_rad)) < 1.0

    # 2. Back-and-forth oscillation (+60 deg then -60 deg) must cancel back to ~0 deg
    judge = BaodingLapJudge(model, cfg)
    c_loc = np.array([0.002, 0.060, 0.026])
    for deg in list(range(0, 65, 5)) + list(range(60, -5, -5)):
        rad = math.radians(deg)
        pa = p_palm + r_palm @ (c_loc + np.array([0.015 * math.cos(rad), 0.015 * math.sin(rad), 0.0]))
        pb = p_palm + r_palm @ (c_loc - np.array([0.015 * math.cos(rad), 0.015 * math.sin(rad), 0.0]))
        data.qpos[judge.ball_a_qpos_adr : judge.ball_a_qpos_adr + 3] = pa
        data.qpos[judge.ball_b_qpos_adr : judge.ball_b_qpos_adr + 3] = pb
        mujoco.mj_forward(model, data)
        judge.observe_substep(data, count_rotation=True)
    assert abs(math.degrees(judge.net_angle_rad)) < 1.0
    assert math.degrees(judge.reverse_deducted_rad) > 50.0

    # 3. Vertical stacking (d_xy < 1.35 * R) must pause counting & reset baseline
    stack_before = judge.stack_pause_steps
    for deg in range(0, 360, 20):
        rad = math.radians(deg)
        # Tiny 3 mm planar radius << 18.2 mm threshold while stacked vertically
        pa = p_palm + r_palm @ (c_loc + np.array([0.003 * math.cos(rad), 0.003 * math.sin(rad), 0.014]))
        pb = p_palm + r_palm @ (c_loc - np.array([0.003 * math.cos(rad), 0.003 * math.sin(rad), 0.000]))
        data.qpos[judge.ball_a_qpos_adr : judge.ball_a_qpos_adr + 3] = pa
        data.qpos[judge.ball_b_qpos_adr : judge.ball_b_qpos_adr + 3] = pb
        mujoco.mj_forward(model, data)
        judge.observe_substep(data, count_rotation=True)
    assert judge.stack_pause_steps > stack_before + 10
    assert abs(math.degrees(judge.net_angle_rad)) < 1.0

    # 4. External force injection must be caught immediately by anti-cheat
    data.xfrc_applied[judge.ball_a_bid, 0] = 0.01
    judge.observe_substep(data, count_rotation=True)
    assert "external force" in judge.cheat_violation


def test_hold_5s_zero_penetration() -> None:
    cfg = BaodingConfig(ball_radius_m=0.0135, target_direction=1)
    model = load_baoding_model(cfg)
    data = mujoco.MjData(model)
    judge = BaodingLapJudge(model, cfg)
    stribeck = StribeckFriction(model)
    judge.initialize_hand_pose(data, HOLD_POSE)
    assert data.ncon == 0, f"Expected 0 initial overlaps, got ncon={data.ncon}"

    judge.apply_targets(data, HOLD_POSE)
    for _ in range(250):
        for _ in range(SUBSTEPS_PER_CTRL):
            stribeck.step_update(model, data)
            mujoco.mj_step(model, data)
            judge.observe_substep(data, count_rotation=True)
    res = judge.summarize(5.0)
    assert res.hold_5s_pass and not res.dropped and res.solver_warnings == 0
    assert res.max_penetration_m < 0.001


def test_independent_sizes() -> None:
    from src.baoding_motion import GRID_MM, segment
    from src.baoding_panel import diameter_at, handle_at
    assert [diameter_at(x) for x in (-5, 155, 330)] == [20, 35, 50]
    for value in np.linspace(20, 50, 1001):
        assert math.isclose(diameter_at(handle_at(value)), value, abs_tol=1e-12)
    assert 35 < diameter_at(155.01) < 35.002
    for a in GRID_MM:
        for b in GRID_MM:
            policy = FastOrbitPolicy(a, b)
            assert policy.config.ball_radius_m == a / 2000
            assert policy.config.radius_b == b / 2000
    for a, b in [(40, 50), (50, 40), (50, 50), (45, 50), (26, 30), (30, 26), (20, 40), (40, 20), (40, 40), (20, 20), (21.371, 37.432)]:
        cfg = FastOrbitPolicy.configuration(a, b)
        model = load_baoding_model(cfg)
        data = mujoco.MjData(model)
        judge = BaodingLapJudge(model, cfg)
        judge.initialize_hand_pose(data, HOLD_POSE)
        assert data.ncon == 0
        for name, diameter in (("ball_a", a), ("ball_b", b)):
            radius = diameter / 2000
            mass = 4 * math.pi * radius**3 * cfg.wood_density_kg_m3 / 3
            assert model.geom(name + "_geom").size[0] == radius
            assert abs(model.body(name).mass[0] - mass) < 1e-6
            assert np.allclose(model.body(name).inertia, .4 * mass * radius**2, atol=1e-9)
        assert np.isclose(judge.min_proj_dist_m, 1.35 * (a+b)/4000)
    values = segment(np.zeros(1), np.ones(1))[:, 0]
    assert values[0] < .15 and values[-1] == 1 and np.all(np.diff(values) > 0)


def test_exact_diameter_replay() -> None:
    from src.baoding_panel import Trial
    from scripts.plan_baoding import valid_orbit, verified_policy

    # Large default and two fractional pairs that failed with nearby commands.
    for pair in ((40, 50), (30.25, 26.25), (28.5, 27.25)):
        trial = Trial(pair)
        trial.advance()
        assert trial.data.time == 0  # Awaiting a checked motion.
        trial.policy = verified_policy(*pair)
        for _ in range(round(trial.policy.duration_s * 50)):
            trial.advance()
        result = trial.judge.summarize(trial.data.time)
        assert trial.done and valid_orbit(result), result
        assert result.ball_radius_m == pair[0] / 2000
        assert result.ball_b_radius_m == pair[1] / 2000

    # A missing plan must never quietly borrow commands from a neighbor.
    from unittest.mock import patch
    with patch("src.baoding_policy.plan_path", return_value=ROOT / "missing-plan.json"):
        try:
            FastOrbitPolicy(28.123, 26.125)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Accepted unrelated motion")


def test_feedback() -> None:
    from dataclasses import replace
    from scripts.plan_baoding import verified_policy, valid_orbit
    from src.baoding_panel import Trial

    pair = (40, 50)
    policy = verified_policy(*pair)
    fb = policy.feedback
    assert fb is not None
    trial = Trial(pair)
    trial.policy = policy
    for _ in range(50):
        trial.advance()
    obs = trial.judge.build_observation(trial.data)
    base = policy.step(obs)
    assert not fb.active and "index" in obs.ball_a_contacts
    for field in ("ball_a_pos_palm", "ball_a_vel_palm", "ball_a_contacts"):
        fb.reset()
        value = getattr(obs, field)
        if field.endswith("contacts"):
            changed = tuple(c for c in value if c != "index")
        else:
            changed = (value[0] + (.01 if "vel" in field else .0005), *value[1:])
        command = policy.step(replace(obs, **{field: changed}))
        assert fb.active and fb.grip is None, field
        assert 0 < max(abs(command[k] - base[k]) for k in base) <= .0350001
    fb.reset()
    # Miss a single actuator update at 4 s. Neither ball state is touched.
    for _ in range(150):
        trial.advance()
    trial.miss_command = True
    while not trial.done:
        trial.advance()
    result = trial.judge.summarize(trial.data.time)
    assert not result.dropped and fb.brake_time is not None and fb.corrections > 0
    assert not result.cheat_violation and not result.joint_limit_violations
    assert not valid_orbit(result)  # Retention alone does not count as two laps.

    replay = Trial(pair)
    replay.policy = policy
    while not replay.done:
        replay.advance()
    assert fb.grip is None and not fb.corrections
    assert valid_orbit(replay.judge.summarize(replay.data.time))


def test_reject_unverified_motion() -> None:
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from scripts.plan_baoding import verified_policy
    from src.baoding_motion import plan_path

    # Even a file named for the requested size may contain another pair's
    # controls. Reject it before simulation, then fail closed if search fails.
    with TemporaryDirectory() as folder:
        path = Path(folder) / "assets" / "baoding" / "30.25x26.25.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(plan_path(30, 26).read_bytes())
        with (patch("scripts.plan_baoding.plan_path", return_value=path),
              patch("scripts.plan_baoding.run_trial") as simulate,
              patch("scripts.plan_baoding.search", side_effect=RuntimeError("no plan")) as search):
            try:
                verified_policy(30.25, 26.25)
            except RuntimeError as exc:
                assert "Could not verify" in str(exc)
            else:
                raise AssertionError("Unverified motion accepted")
            simulate.assert_not_called()
            assert search.call_count == 2
            assert all(call.args[:2] == (30.25, 26.25) for call in search.call_args_list)
            try:
                verified_policy(30.25, 26.25, cancelled=lambda: True)
            except InterruptedError:
                pass
            else:
                raise AssertionError("Cancelled request continued")
            assert search.call_count == 2


def test_camera_orbit() -> None:
    from src.baoding_panel import Panel, Trial, ORBIT_SECONDS

    # Exercise the real MuJoCo camera without opening a GLFW window.
    panel = Panel.__new__(Panel)
    panel.cam = mujoco.MjvCamera()
    panel.trial = trial = Trial((40, 50))
    panel.paused, panel.drag = False, None
    panel.set_view("orbit")
    start = panel.cam.azimuth
    assert not panel.advance_camera(1)
    trial.policy = FastOrbitPolicy()
    scene = mujoco.MjvScene(trial.model, maxgeom=1000)
    steps = round(trial.policy.duration_s * 50)
    # Sweep a full revolution over the motion and check both spheres' bounds.
    for _ in range(steps):
        trial.advance()
        assert panel.advance_camera(ORBIT_SECONDS / steps)
        mujoco.mjv_updateCamera(trial.model, trial.data, panel.cam, scene)
        # The non-stereo viewer renders the midpoint of the two eyes.
        eye = mujoco.mjv_averageCamera(*scene.camera)
        right = np.cross(eye.forward, eye.up)
        for gid in (trial.judge.ball_a_gid, trial.judge.ball_b_gid):
            offset = trial.data.geom_xpos[gid] - eye.pos
            radius = trial.model.geom_size[gid, 0]
            half_height = (offset @ eye.forward - radius) * eye.frustum_top / eye.frustum_near
            assert abs(offset @ eye.up) + radius < half_height
            assert abs(offset @ right) + radius < half_height * 800 / 760
    assert trial.done and math.isclose(panel.cam.azimuth, start)
    assert panel.advance_camera(ORBIT_SECONDS / 4)
    assert math.isclose(panel.cam.azimuth, start + 90)
    panel.paused = True
    assert not panel.advance_camera(1)
    panel.paused = False
    panel.orbit(mujoco.mjtMouse.mjMOUSE_ROTATE_V, .02, 0)
    manual = panel.cam.azimuth
    assert not panel.advance_camera(1)
    panel.toggle_orbit()
    assert panel.cam.azimuth == manual and panel.advance_camera(1)


def test_fast_orbit() -> None:
    policy = FastOrbitPolicy(30, 26)
    model = load_baoding_model(policy.config)
    data = mujoco.MjData(model)
    judge = BaodingLapJudge(model, policy.config)
    friction = StribeckFriction(model)
    judge.initialize_hand_pose(data, policy.initial_pose)
    assert data.ncon == 0
    tips = [i for i in range(model.ngeom)
            if "silicone" in model.geom(i).name and "3_link" in model.geom(i).name]
    assert len(tips) == 5
    previous = data.geom_xpos[tips].copy()
    travel_m = 0.0
    progress = []
    for _ in range(round(policy.duration_s * 50)):
        judge.apply_targets(data, policy.step(judge.build_observation(data)))
        for _ in range(SUBSTEPS_PER_CTRL):
            friction.step_update(model, data)
            mujoco.mj_step(model, data)
            judge.observe_substep(data)
            if judge.net_angle_rad < 4 * math.pi:
                current = data.geom_xpos[tips]
                travel_m += np.linalg.norm(current - previous, axis=1).sum()
                previous = current
        if data.time <= policy.motion_s:
            progress.append(math.degrees(judge.net_angle_rad))
    result = judge.summarize(policy.duration_s)
    assert result.completed_full_laps == 2 and result.lap_times_s[1] < 9
    # A smoothed command cannot jump directly between distant knots.
    assert abs(np.diff(policy.targets, axis=0)).max() < .26
    assert travel_m < 4.0 and result.joint_limit_violations == 0
    assert min(b - a for a, b in zip(progress, progress[50:])) > 20
    assert result.reverse_deducted_deg < 0.05 * result.signed_progress_deg
    assert not result.dropped and not result.cheat_violation
    assert result.stack_pause_steps == result.solver_warnings == 0
    assert result.max_penetration_m < 0.002
    assert policy.mode == "HOLD"
    assert policy.step(judge.build_observation(data)) == dict(zip(policy.joints, policy.targets[-1]))


def test_single_turn_and_hold() -> None:
    policy = SingleTurnPolicy()
    model = load_baoding_model(policy.config)
    data = mujoco.MjData(model)
    judge = BaodingLapJudge(model, policy.config)
    friction = StribeckFriction(model)
    judge.initialize_hand_pose(data, policy.initial_pose)
    assert data.ncon == 0
    for _ in range(26 * 50):
        judge.apply_targets(data, policy.step(judge.build_observation(data)))
        for _ in range(SUBSTEPS_PER_CTRL):
            friction.step_update(model, data)
            mujoco.mj_step(model, data)
            judge.observe_substep(data)
    result = judge.summarize(26.0)
    assert policy.mode == "HOLD" and result.completed_full_laps == 1
    assert result.lap_times_s[0] < 23 and result.stack_pause_steps == 0
    assert not result.dropped and not result.cheat_violation
    assert result.solver_warnings == 0 and result.max_penetration_m < 0.002


def test_continuous_three_laps_nominal() -> None:
    cfg = BaodingConfig(ball_radius_m=0.0135, target_direction=1)
    model = load_baoding_model(cfg)
    data = mujoco.MjData(model)
    judge = BaodingLapJudge(model, cfg)
    stribeck = StribeckFriction(model)
    policy = BaodingPolicy(direction=1)
    judge.initialize_hand_pose(data, policy.initial_pose)

    duration_s = 120.0
    for _ in range(int(round(duration_s / 0.02))):
        obs = judge.build_observation(data)
        judge.apply_targets(data, policy.step(obs))
        for _ in range(SUBSTEPS_PER_CTRL):
            stribeck.step_update(model, data)
            mujoco.mj_step(model, data)
            judge.observe_substep(data, count_rotation=True)
        if judge.dropped:
            break

    res = judge.summarize(duration_s)
    assert not res.dropped, f"Ball dropped: {res.drop_reason}"
    assert res.solver_warnings == 0 and res.cheat_violation == ""
    assert res.max_penetration_m <= 0.004
    assert res.swap_once_pass and res.three_laps_pass, f"Expected >=1080 deg, got {res.signed_progress_deg:.1f} deg"
    assert res.completed_full_laps >= 3


if __name__ == "__main__":
    test_lap_judge_honesty_and_anti_stacking()
    test_hold_5s_zero_penetration()
    test_independent_sizes()
    test_exact_diameter_replay()
    test_feedback()
    test_reject_unverified_motion()
    test_camera_orbit()
    test_fast_orbit()
    test_single_turn_and_hold()
    test_continuous_three_laps_nominal()
    print("All Baoding judge, hold & 3-lap continuous rotation tests PASSED.")
