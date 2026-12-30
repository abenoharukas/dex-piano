"""Stage 1A single-finger C4 press simulation & contact logger.

Policy runs strictly at 50 Hz (every 20 ms), outputting joint position targets
for the Unitree Dex5-S position actuators. Piano keys move solely through
physical contact forces between the index silicone pad and the key geometry.

No direct qpos writes, no applied external forces, no score-triggered events.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from physics import StribeckFriction

ROOT = Path(__file__).resolve().parent.parent
SCENE_PATH = ROOT / "scene" / "dex5s_piano_mvp.xml"

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ

KEYS = ("C4", "Cs4", "D4", "Ds4")

# Natural resting/hover pose (matches scene/build_scene.py)
HOVER_JOINTS = {
    "right_index-finger_roll1_joint": 0.30,
    "right_index-finger_yaw_joint": 0.0,
    "right_index-finger_roll2_joint": -0.35,
    "right_index-finger_roll3_joint": -0.25,
    "right_middle-finger_roll1_joint": 0.02,
    "right_middle-finger_roll2_joint": -0.10,
    "right_middle-finger_roll3_joint": -0.10,
    "right_ring-finger_roll1_joint": 0.02,
    "right_ring-finger_roll2_joint": -0.10,
    "right_ring-finger_roll3_joint": -0.10,
    "right_little-finger_roll1_joint": -0.02,
    "right_little-finger_roll2_joint": -0.10,
    "right_little-finger_roll3_joint": -0.10,
    "right_thumb_pitch_joint": -0.10,
    "right_thumb_roll_joint": 0.0,
    "right_thumb_yaw1_joint": 0.10,
    "right_thumb_yaw2_joint": -0.10,
    "right_thumb_yaw3_joint": -0.10,
}

# Pressed pose: curl index MCP (roll1) down so fingertip presses C4 through contact
PRESS_JOINTS_DELTA = {
    "right_index-finger_roll1_joint": 0.32,
    "right_index-finger_roll2_joint": -0.06,
    "right_index-finger_roll3_joint": -0.04,
}

# Key event detection thresholds (radians of hinge angle)
PRESS_ANGLE_RAD = 0.030   # ~4.5 mm dip at front edge
RELEASE_ANGLE_RAD = 0.012 # ~1.8 mm dip at front edge


@dataclass
class KeyEvent:
    time_s: float
    key: str
    event: str  # "on" or "off"
    angle_rad: float
    angular_vel: float
    velocity: float  # normalized 0..1 from downward angular speed


@dataclass
class SimSummary:
    presses_requested: int
    events: list[KeyEvent]
    max_normal_force_n: float
    max_penetration_m: float
    max_key_angle_rad: dict[str, float]
    final_key_angle_rad: dict[str, float]
    contact_pairs_seen: list[str]
    joint_limit_violations: int
    solver_warning_count: int
    sim_duration_s: float


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def policy_target(t: float, period_s: float, n_presses: int, hover_only: bool) -> dict[str, float]:
    """Return 50 Hz joint position targets from elapsed simulation time."""
    target = dict(HOVER_JOINTS)
    if hover_only:
        return target

    # Lead-in settle before first press
    lead_in = 0.25
    t_rel = t - lead_in
    if t_rel < 0.0:
        return target

    idx = int(t_rel // period_s)
    if idx >= n_presses:
        return target

    phase = (t_rel % period_s) / period_s
    # 0.00..0.22: attack down
    # 0.22..0.48: hold down
    # 0.48..0.72: release up
    # 0.72..1.00: hover/rebound
    if phase < 0.22:
        blend = _smoothstep(phase / 0.22)
    elif phase < 0.48:
        blend = 1.0
    elif phase < 0.72:
        blend = 1.0 - _smoothstep((phase - 0.48) / 0.24)
    else:
        blend = 0.0

    for jname, delta in PRESS_JOINTS_DELTA.items():
        target[jname] = HOVER_JOINTS[jname] + blend * delta
    return target


def _set_initial_pose(model: mujoco.MjModel, data: mujoco.MjData):
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    for jname, val in HOVER_JOINTS.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
        if aid >= 0:
            data.ctrl[aid] = val
    mujoco.mj_forward(model, data)


def run_simulation(
    n_presses: int = 10,
    period_s: float = 0.65,
    hover_only: bool = False,
    palm_x_offset: float = 0.0,
    scene_path: Path = SCENE_PATH,
    save_log_path: Path | None = None,
) -> SimSummary:
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    if abs(palm_x_offset) > 0.0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")
        model.body_pos[bid, 0] += palm_x_offset

    data = mujoco.MjData(model)
    stribeck = StribeckFriction(model)
    _set_initial_pose(model, data)

    key_jids = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{k}") for k in KEYS}
    key_qadr = {k: int(model.jnt_qposadr[jid]) for k, jid in key_jids.items()}
    key_vadr = {k: int(model.jnt_dofadr[jid]) for k, jid in key_jids.items()}
    key_pressed = {k: False for k in KEYS}
    max_key_angle = {k: 0.0 for k in KEYS}

    act_ids = {}
    for jname in HOVER_JOINTS:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        if aid >= 0:
            act_ids[jname] = aid

    hand_jids = [
        j for j in range(model.njnt)
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("right_")
    ]

    sim_dt = float(model.opt.timestep)
    substeps = max(1, int(round(CONTROL_DT / sim_dt)))
    total_duration = 0.25 + n_presses * period_s + 0.50
    total_ctrl_steps = int(math.ceil(total_duration / CONTROL_DT))

    events: list[KeyEvent] = []
    contact_pairs_seen: set[str] = set()
    max_normal_force = 0.0
    max_penetration = 0.0
    joint_limit_violations = 0
    solver_warnings = 0
    step_logs = []

    force_buf = np.zeros(6, dtype=np.float64)

    for cstep in range(total_ctrl_steps):
        t_ctrl = data.time
        targets = policy_target(t_ctrl, period_s=period_s, n_presses=n_presses, hover_only=hover_only)
        for jname, val in targets.items():
            aid = act_ids.get(jname)
            if aid is not None:
                data.ctrl[aid] = val

        for _ in range(substeps):
            stribeck.step_update(model, data)
            mujoco.mj_step(model, data)

            # Check solver warnings
            for w in data.warning:
                if w.number > 0:
                    solver_warnings += 1

            # Check contacts
            step_normal_f = 0.0
            for ci in range(data.ncon):
                con = data.contact[ci]
                g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or str(con.geom1)
                g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or str(con.geom2)
                pair_name = " <-> ".join(sorted((g1, g2)))
                contact_pairs_seen.add(pair_name)
                if con.dist < 0:
                    max_penetration = max(max_penetration, float(-con.dist))
                mujoco.mj_contactForce(model, data, ci, force_buf)
                nf = float(abs(force_buf[0]))
                step_normal_f = max(step_normal_f, nf)
            max_normal_force = max(max_normal_force, step_normal_f)

            # Check hand joint limits (with tiny 0.005 rad solver tolerance)
            for jid in hand_jids:
                if model.jnt_limited[jid]:
                    lo, hi = model.jnt_range[jid]
                    q = data.qpos[model.jnt_qposadr[jid]]
                    if q < lo - 0.005 or q > hi + 0.005:
                        joint_limit_violations += 1

            # Key event detection with hysteresis (strictly from qpos/qvel)
            for k in KEYS:
                q = float(data.qpos[key_qadr[k]])
                qd = float(data.qvel[key_vadr[k]])
                max_key_angle[k] = max(max_key_angle[k], q)
                if not key_pressed[k] and q >= PRESS_ANGLE_RAD:
                    key_pressed[k] = True
                    vel_norm = max(0.05, min(1.0, qd / 1.2))
                    events.append(KeyEvent(
                        time_s=round(float(data.time), 4),
                        key=k,
                        event="on",
                        angle_rad=round(q, 5),
                        angular_vel=round(qd, 4),
                        velocity=round(vel_norm, 3),
                    ))
                elif key_pressed[k] and q <= RELEASE_ANGLE_RAD:
                    key_pressed[k] = False
                    events.append(KeyEvent(
                        time_s=round(float(data.time), 4),
                        key=k,
                        event="off",
                        angle_rad=round(q, 5),
                        angular_vel=round(qd, 4),
                        velocity=0.0,
                    ))

        if save_log_path is not None:
            step_logs.append({
                "t": round(float(data.time), 4),
                "ncon": int(data.ncon),
                "c4_qpos": round(float(data.qpos[key_qadr["C4"]]), 5),
                "c4_qvel": round(float(data.qvel[key_vadr["C4"]]), 4),
                "d4_qpos": round(float(data.qpos[key_qadr["D4"]]), 5),
            })

    final_angles = {k: round(float(data.qpos[key_qadr[k]]), 6) for k in KEYS}
    summary = SimSummary(
        presses_requested=0 if hover_only else n_presses,
        events=events,
        max_normal_force_n=round(max_normal_force, 4),
        max_penetration_m=round(max_penetration, 6),
        max_key_angle_rad={k: round(v, 5) for k, v in max_key_angle.items()},
        final_key_angle_rad=final_angles,
        contact_pairs_seen=sorted(contact_pairs_seen),
        joint_limit_violations=joint_limit_violations,
        solver_warning_count=solver_warnings,
        sim_duration_s=round(float(data.time), 4),
    )

    if save_log_path is not None:
        save_log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": asdict(summary),
            "trace_50hz": step_logs,
        }
        save_log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return summary


def main():
    log_path = ROOT / "logs" / "stage1a_c4_10x.json"
    summary = run_simulation(n_presses=10, save_log_path=log_path)
    c4_on = [e for e in summary.events if e.key == "C4" and e.event == "on"]
    c4_off = [e for e in summary.events if e.key == "C4" and e.event == "off"]
    others = [e for e in summary.events if e.key != "C4"]
    print(f"Duration: {summary.sim_duration_s:.2f}s | Log: {log_path}")
    print(f"C4 Note On: {len(c4_on)} | C4 Note Off: {len(c4_off)} | Neighbor triggers: {len(others)}")
    print(f"Max key angle: {summary.max_key_angle_rad}")
    print(f"Final key angle: {summary.final_key_angle_rad}")
    print(f"Max normal force: {summary.max_normal_force_n:.3f} N | Max penetration: {summary.max_penetration_m*1000:.2f} mm")
    print(f"Contact pairs: {summary.contact_pairs_seen}")
    print(f"Joint limit violations: {summary.joint_limit_violations} | Solver warnings: {summary.solver_warning_count}")


if __name__ == "__main__":
    main()
