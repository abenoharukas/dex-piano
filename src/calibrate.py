"""Stage 0 Empirical Capability Calibration & Initial Regression Suite (`src/calibrate.py`).

Measures what the Unitree Dex5-S hand + 3-axis wrist rail can physically achieve on the
88-key MuJoCo piano under Unitree SysID v2 Stribeck dynamic friction, starting every
trial from the identical frozen initial posture.

Produces:
  - `capabilities.json` (versioned capability table invalidated automatically on model hash change)
  - `logs/calibration/raw_trials.jsonl` (deterministic replayable trial log)

Usage:
  uv run python src/calibrate.py
  uv run python src/calibrate.py --replay <sample_id>
  uv run python src/calibrate.py --validate-only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from physics import (  # noqa: E402
    ALL_KEYS,
    CONTROL_DT,
    CONTROL_HZ,
    KEY_INFO,
    LEFT_ORIGIN_X_M,
    MAX_PENETRATION_LIMIT_M,
    MIDI_MAX,
    MIDI_MIN,
    MIDI_TO_KEY,
    PEDAL_MAX_RAD,
    PRESS_ANGLE_RAD,
    RELEASE_ANGLE_RAD,
    SCENE_88_PATH,
    SYSID_V2_PATH,
    PhysicalKeyEvent,
    PhysicalPianoMonitor,
    StribeckFriction,
    compute_model_fingerprint,
)
from protocol import (  # noqa: E402
    EVAL_CONFIG,
    FROZEN_IDLE_JOINTS,
    FROZEN_LEFT_IDLE_JOINTS,
    HAND_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
)

CAPABILITIES_PATH = ROOT / "capabilities.json"
RAW_LOG_PATH = ROOT / "logs" / "calibration" / "raw_trials.jsonl"
CALIBRATION_SCHEMA_VERSION = "dex5s_piano_capabilities_v1"

FINGERS = ("thumb", "index", "middle", "ring", "little")

PRIMARY_FLEX_JOINT: dict[str, str] = {
    "thumb": "right_thumb_roll_joint",
    "index": "right_index-finger_roll1_joint",
    "middle": "right_middle-finger_roll1_joint",
    "ring": "right_ring-finger_roll1_joint",
    "little": "right_little-finger_roll1_joint",
}

YAW_JOINT: dict[str, str | None] = {
    "thumb": None,
    "index": "right_index-finger_yaw_joint",
    "middle": "right_middle-finger_yaw_joint",
    "ring": "right_ring-finger_yaw_joint",
    "little": "right_little-finger_yaw_joint",
}

# Direction sign of flexion toward keybed (+1 for index/middle/ring, -1 for thumb/little)
FLEX_SIGN: dict[str, float] = {
    "thumb": -1.0,
    "index": 1.0,
    "middle": 1.0,
    "ring": 1.0,
    "little": -1.0,
}

NOMINAL_PAD_XY: dict[str, tuple[float, float]] = {
    "thumb": (-0.0313, -0.0722),
    "index": (0.0025, 0.0058),
    "middle": (0.0272, 0.0189),
    "ring": (0.0520, 0.0102),
    "little": (0.0769, -0.0046),
}

LEFT_NOMINAL_PAD_XY: dict[str, tuple[float, float]] = {
    "thumb": (0.0295, -0.0722),
    "index": (-0.0040, 0.0058),
    "middle": (-0.0282, 0.0189),
    "ring": (-0.0524, 0.0102),
    "little": (-0.0748, -0.0046),
}

LEFT_PRIMARY_FLEX_JOINT: dict[str, str] = {
    "thumb": "left_thumb_roll_joint",
    "index": "left_index-finger_roll1_joint",
    "middle": "left_middle-finger_roll1_joint",
    "ring": "left_ring-finger_roll1_joint",
    "little": "left_little-finger_roll1_joint",
}

LEFT_FLEX_SIGN: dict[str, float] = {f: -1.0 for f in FINGERS}


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


@dataclass
class FingerStrikeSpec:
    finger: str
    press_delta: float       # positive magnitude in rad along FLEX_SIGN[finger]
    yaw_rad: float = 0.0
    roll2_target: float | None = None
    roll3_target: float | None = None
    ready_ratio: float = 0.30
    attack_start_s: float = 0.22
    attack_ramp_s: float = 0.055
    hold_dur_s: float = 0.110
    release_ramp_s: float = 0.055


class CalibrationHarness:
    """Deterministic simulation runner reusing a single nominal MjModel + Stribeck friction."""

    def __init__(self, friction_mode: str = "stribeck", log_trials: bool = True):
        self.friction_mode = friction_mode
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
        self.data = mujoco.MjData(self.model)
        self.stribeck = StribeckFriction(self.model, mode=friction_mode)
        self.substeps = max(1, int(round(CONTROL_DT / float(self.model.opt.timestep))))

        self.wrist_names = ("wrist_x", "wrist_y", "wrist_z")
        self.left_wrist_names = ("left_wrist_x", "left_wrist_y", "left_wrist_z")
        self.has_left = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "left_wrist_x") >= 0
        self.pedal_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_sustain_pedal")
        all_names = [*self.wrist_names, *HAND_JOINT_NAMES]
        if self.has_left:
            all_names.extend([*self.left_wrist_names, *LEFT_HAND_JOINT_NAMES])
        self.act_ids = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{name}")
            for name in all_names
        }
        self.act_limits = {
            name: tuple(float(x) for x in self.model.actuator_ctrlrange[aid])
            for name, aid in self.act_ids.items()
        }
        self.wrist_qadr = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in self.wrist_names
        ]
        self.key_qadr = {
            k: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{k}")])
            for k in ALL_KEYS
        }

        self.log_trials = log_trials
        self.trial_counter = 0
        self.raw_records: list[dict[str, Any]] = []

    def reset_frozen_initial(self) -> None:
        """Reset every trial to the identical Stage 1 frozen initial state."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.stribeck.apply_initial(self.model)
        wx, wy, wz = EVAL_CONFIG.initial_wrist
        init_pairs = [("wrist_x", wx), ("wrist_y", wy), ("wrist_z", wz), *FROZEN_IDLE_JOINTS.items()]
        if self.has_left:
            lwx, lwy, lwz = EVAL_CONFIG.initial_left_wrist
            init_pairs.extend([
                ("left_wrist_x", lwx), ("left_wrist_y", lwy), ("left_wrist_z", lwz),
                *FROZEN_LEFT_IDLE_JOINTS.items(),
            ])
        for jname, val in init_pairs:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            aid = self.act_ids[jname]
            if jid >= 0:
                self.data.qpos[self.model.jnt_qposadr[jid]] = val
            if aid >= 0:
                self.data.ctrl[aid] = val
        if self.pedal_aid >= 0:
            self.data.ctrl[self.pedal_aid] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _apply_ctrl(self, wrist: tuple[float, float, float], joints: dict[str, float]) -> None:
        for i, wn in enumerate(self.wrist_names):
            lo, hi = self.act_limits[wn]
            self.data.ctrl[self.act_ids[wn]] = max(lo, min(hi, float(wrist[i])))
        for jn in HAND_JOINT_NAMES:
            lo, hi = self.act_limits[jn]
            val = float(joints.get(jn, FROZEN_IDLE_JOINTS[jn]))
            self.data.ctrl[self.act_ids[jn]] = max(lo, min(hi, val))

    def run_synthetic_schedule(
        self,
        category: str,
        params: dict[str, Any],
        duration_s: float,
        wrist_schedule: list[tuple[float, float, tuple[float, float, float]]],  # (t_start, t_arrive, target_xyz)
        strikes: list[FingerStrikeSpec],
        track_settling_target: tuple[float, tuple[float, float, float]] | None = None,
    ) -> dict[str, Any]:
        """Run a deterministic synthetic trajectory from the frozen initial state."""
        self.reset_frozen_initial()
        monitor = PhysicalPianoMonitor(self.model, keys=ALL_KEYS)
        total_ticks = int(math.ceil(duration_s / CONTROL_DT))

        settling_time_s: float | None = None
        max_target_key_angle: dict[str, float] = {}
        rest_return_time_by_key: dict[str, float] = {}
        key_peaked: set[str] = set()

        target_keys = params.get("target_keys", [])
        if isinstance(target_keys, str):
            target_keys = [target_keys]

        for _ in range(total_ticks):
            t = float(self.data.time)

            # Evaluate piecewise smooth wrist schedule from frozen initial wrist
            cur_w = EVAL_CONFIG.initial_wrist
            for idx, (t0, t1, w_xyz) in enumerate(wrist_schedule):
                prev_w = EVAL_CONFIG.initial_wrist if idx == 0 else wrist_schedule[idx - 1][2]
                if t < t0:
                    cur_w = prev_w
                    break
                if t <= t1:
                    u = _smoothstep((t - t0) / max(1e-4, t1 - t0))
                    cur_w = (
                        prev_w[0] + u * (w_xyz[0] - prev_w[0]),
                        prev_w[1] + u * (w_xyz[1] - prev_w[1]),
                        prev_w[2] + u * (w_xyz[2] - prev_w[2]),
                    )
                    break
                cur_w = w_xyz

            joints = dict(FROZEN_IDLE_JOINTS)
            for st in strikes:
                f = st.finger
                j_flex = PRIMARY_FLEX_JOINT[f]
                idle_v = FROZEN_IDLE_JOINTS[j_flex]
                sgn = FLEX_SIGN[f]
                ready_v = idle_v + sgn * (st.press_delta * st.ready_ratio)
                press_v = idle_v + sgn * st.press_delta

                t_a0 = st.attack_start_s
                t_h0 = t_a0 + st.attack_ramp_s
                t_r0 = t_h0 + st.hold_dur_s
                t_r1 = t_r0 + st.release_ramp_s
                t_pre = max(0.0, t_a0 - 0.060)

                if t_pre <= t < t_a0:
                    u = _smoothstep((t - t_pre) / max(0.015, t_a0 - t_pre))
                    joints[j_flex] = idle_v + u * (ready_v - idle_v)
                elif t_a0 <= t < t_h0:
                    u = _smoothstep((t - t_a0) / max(0.010, st.attack_ramp_s))
                    joints[j_flex] = ready_v + u * (press_v - ready_v)
                elif t_h0 <= t < t_r0:
                    joints[j_flex] = press_v
                elif t_r0 <= t <= t_r1:
                    u = _smoothstep((t - t_r0) / max(0.010, st.release_ramp_s))
                    joints[j_flex] = press_v + u * (idle_v - press_v)

                yj = YAW_JOINT[f]
                if yj is not None and abs(st.yaw_rad) > 1e-6 and t_pre <= t <= t_r1:
                    joints[yj] = st.yaw_rad
                if f != "thumb" and t_pre <= t <= t_r1:
                    if st.roll2_target is not None:
                        joints[f"right_{f}-finger_roll2_joint"] = st.roll2_target
                    if st.roll3_target is not None:
                        joints[f"right_{f}-finger_roll3_joint"] = st.roll3_target

            self._apply_ctrl(cur_w, joints)

            for _ in range(self.substeps):
                self.stribeck.step_update(self.model, self.data)
                mujoco.mj_step(self.model, self.data)
                monitor.observe_substep(self.data)

                t_sub = float(self.data.time)
                if track_settling_target is not None:
                    t_shift_start, w_goal = track_settling_target
                    if t_sub >= t_shift_start:
                        wx_a = float(self.data.qpos[self.wrist_qadr[0]])
                        wy_a = float(self.data.qpos[self.wrist_qadr[1]])
                        # Measure XY plane settling within 2.0 mm (wrist_z has static 3.0 mm gravity sag at kp=1800)
                        dist_xy = math.hypot(wx_a - w_goal[0], wy_a - w_goal[1])
                        if dist_xy > 0.0020:
                            settling_time_s = None
                        elif settling_time_s is None:
                            settling_time_s = t_sub - t_shift_start

                for tk in target_keys:
                    q_tk = float(self.data.qpos[self.key_qadr[tk]])
                    if q_tk > max_target_key_angle.get(tk, 0.0):
                        max_target_key_angle[tk] = q_tk
                    if q_tk >= PRESS_ANGLE_RAD:
                        key_peaked.add(tk)
                    elif tk in key_peaked and tk not in rest_return_time_by_key and q_tk <= 0.003:
                        rest_return_time_by_key[tk] = round(t_sub, 4)

        self.trial_counter += 1
        sample_id = f"cal_{self.trial_counter:05d}"

        on_evs = [e for e in monitor.events if e.event == "on"]
        off_evs = [e for e in monitor.events if e.event == "off"]

        record = {
            "sample_id": sample_id,
            "category": category,
            "params": params,
            "duration_s": round(duration_s, 4),
            "wrist_schedule": [
                [round(a, 4), round(b, 4), [round(v, 6) for v in xyz]]
                for a, b, xyz in wrist_schedule
            ],
            "strikes": [asdict(s) for s in strikes],
            "events": [asdict(e) for e in monitor.events],
            "on_keys": [e.key for e in on_evs],
            "off_keys": [e.key for e in off_evs],
            "max_target_key_angle": {k: round(v, 5) for k, v in max_target_key_angle.items()},
            "rest_return_time_by_key": rest_return_time_by_key,
            "settling_2mm_s": round(settling_time_s, 4) if settling_time_s is not None else None,
            "health": {
                "passed": monitor.health.passed and monitor.health.non_silicone_key_contacts == 0,
                "max_penetration_mm": round(monitor.health.max_penetration_m * 1000.0, 3),
                "joint_limit_violations": monitor.health.joint_limit_violations,
                "solver_warnings": monitor.health.solver_warnings,
                "silicone_contacts": monitor.health.silicone_key_contacts,
                "non_silicone_contacts": monitor.health.non_silicone_key_contacts,
            },
        }
        if self.log_trials:
            self.raw_records.append(record)
        return record


def _is_clean_single_hit(rec: dict[str, Any], target_key: str) -> bool:
    if not rec["health"]["passed"]:
        return False
    if rec["health"]["max_penetration_mm"] > 3.5:
        return False
    return rec["on_keys"] == [target_key] and rec["off_keys"] == [target_key]


def scan_single_fingers(harness: CalibrationHarness) -> dict[str, Any]:
    """Two-stage coarse-to-fine scan per finger on white (C4) and black (Fs4 & Cs4) keys."""
    results: dict[str, Any] = {}

    for finger in FINGERS:
        pad_x, pad_y = NOMINAL_PAD_XY[finger]
        f_out: dict[str, Any] = {}

        for key_class, ref_key in (("white", "C4"), ("black", "Fs4")):
            _, kx, is_black = KEY_INFO[ref_key]
            if not is_black:
                dx_grid = [-0.0045, 0.0, 0.0045]
                y_grid = [0.014, 0.018, 0.025] if finger != "thumb" else [0.012, 0.016, 0.022]
                wz_grid = [0.000, 0.004, 0.008] if finger != "thumb" else [0.002, 0.005, 0.009]
                p_grid = [0.52, 0.62, 0.72] if finger != "thumb" else [0.80, 0.92, 1.04]
            else:
                dx_grid = [-0.0025, 0.0, 0.0025]
                y_grid = [0.068, 0.076, 0.084]
                wz_grid = [0.009, 0.012, 0.015]
                p_grid = [0.50, 0.60, 0.70] if finger != "thumb" else [0.82, 0.94, 1.06]

            coarse_samples: list[tuple[tuple[float, float, float, float], bool, dict[str, Any]]] = []
            for dx in dx_grid:
                for ty in y_grid:
                    for wz in wz_grid:
                        for pd in p_grid:
                            wx = kx + dx - pad_x
                            wy = ty - pad_y
                            strike = FingerStrikeSpec(
                                finger=finger,
                                press_delta=pd,
                                attack_start_s=0.18,
                                attack_ramp_s=0.055,
                                hold_dur_s=0.100,
                                release_ramp_s=0.055,
                            )
                            rec = harness.run_synthetic_schedule(
                                category=f"single_coarse_{finger}_{key_class}",
                                params={
                                    "finger": finger,
                                    "key_class": key_class,
                                    "target_keys": [ref_key],
                                    "dx": dx,
                                    "target_y": ty,
                                    "wz": wz,
                                    "press_delta": pd,
                                },
                                duration_s=0.50,
                                wrist_schedule=[(0.0, 0.14, (wx, wy, wz))],
                                strikes=[strike],
                            )
                            ok = _is_clean_single_hit(rec, ref_key)
                            coarse_samples.append(((dx, ty, wz, pd), ok, rec))

            valid_coarse = [pt for pt, ok, _ in coarse_samples if ok]
            invalid_coarse = [pt for pt, ok, _ in coarse_samples if not ok]

            if not valid_coarse:
                f_out[key_class] = {
                    "feasible": False,
                    "ref_key": ref_key,
                    "coarse_tested": len(coarse_samples),
                    "coarse_valid": 0,
                }
                continue

            # Compute centroid of valid coarse region and run fine scan around it
            arr_v = np.array(valid_coarse, dtype=np.float64)
            center = np.median(arr_v, axis=0)
            dx_step = 0.0015 if not is_black else 0.0010
            fine_dx = [round(float(center[0] + s * dx_step), 5) for s in (-1, 0, 1)]
            fine_wz = [round(float(center[2] + s * 0.0015), 5) for s in (-1, 0, 1)]
            fine_pd = [round(float(center[3] + s * 0.04), 4) for s in (-1, 0, 1)]
            ty_best = round(float(center[1]), 5)

            fine_valid: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []
            fine_invalid: list[tuple[float, float, float, float]] = list(invalid_coarse)

            for dx in fine_dx:
                for wz in fine_wz:
                    for pd in fine_pd:
                        wx = kx + dx - pad_x
                        wy = ty_best - pad_y
                        strike = FingerStrikeSpec(
                            finger=finger,
                            press_delta=pd,
                            attack_start_s=0.18,
                            attack_ramp_s=0.055,
                            hold_dur_s=0.100,
                            release_ramp_s=0.055,
                        )
                        rec = harness.run_synthetic_schedule(
                            category=f"single_fine_{finger}_{key_class}",
                            params={
                                "finger": finger,
                                "key_class": key_class,
                                "target_keys": [ref_key],
                                "dx": dx,
                                "target_y": ty_best,
                                "wz": wz,
                                "press_delta": pd,
                            },
                            duration_s=0.50,
                            wrist_schedule=[(0.0, 0.14, (wx, wy, wz))],
                            strikes=[strike],
                        )
                        pt = (dx, ty_best, wz, pd)
                        if _is_clean_single_hit(rec, ref_key):
                            fine_valid.append((pt, rec))
                        else:
                            fine_invalid.append(pt)

            # Pick interior point maximizing normalized distance to nearest failure + angle safety margin
            scales = np.array([0.004, 0.008, 0.004, 0.12])
            candidates = fine_valid if fine_valid else [(pt, rec) for pt, ok, rec in coarse_samples if ok]
            inv_arr = np.array(fine_invalid, dtype=np.float64) if fine_invalid else None

            best_pt, best_rec = candidates[0]
            best_score = -1e9
            for pt, rec in candidates:
                pt_arr = np.array(pt, dtype=np.float64)
                if inv_arr is not None and len(inv_arr) > 0:
                    dists = np.linalg.norm((inv_arr - pt_arr) / scales, axis=1)
                    b_margin = float(np.min(dists))
                else:
                    b_margin = 2.0
                peak_q = rec["max_target_key_angle"].get(ref_key, PRESS_ANGLE_RAD)
                # Prefer comfortable ~0.048 rad dip (well above 0.026 trigger, below 0.068 bottom-out)
                angle_bonus = -abs(peak_q - 0.048) * 12.0 - abs(pt[0]) * 40.0
                sc = b_margin + angle_bonus
                if sc > best_score:
                    best_score = sc
                    best_pt, best_rec = pt, rec

            opt_dx, opt_ty, opt_wz, opt_pd = best_pt
            # Cross-verify black-key point on Cs4 as well (asymmetric white-key neighbor environment)
            cs4_verified = True
            if is_black:
                _, kx_cs, _ = KEY_INFO["Cs4"]
                rec_cs = harness.run_synthetic_schedule(
                    category=f"single_verify_cs4_{finger}",
                    params={"finger": finger, "target_keys": ["Cs4"]},
                    duration_s=0.50,
                    wrist_schedule=[(0.0, 0.14, (kx_cs + opt_dx - pad_x, opt_ty - pad_y, opt_wz))],
                    strikes=[FingerStrikeSpec(finger=finger, press_delta=opt_pd, attack_start_s=0.18)],
                )
                cs4_verified = _is_clean_single_hit(rec_cs, "Cs4")

            # Measure attack latency, release-to-rebound, and velocity response curve at optimal pose
            wx_opt = kx + opt_dx - pad_x
            wy_opt = opt_ty - pad_y
            latencies_ms: list[float] = []
            rebounds_ms: list[float] = []
            full_rest_ms: list[float] = []
            vel_curve: list[dict[str, float | int]] = []

            for ramp_s, p_scale in ((0.110, 0.86), (0.075, 0.94), (0.055, 1.00), (0.035, 1.08), (0.022, 1.16)):
                pd_scaled = round(opt_pd * p_scale, 4)
                a0 = 0.18
                h_dur = 0.110
                r0 = a0 + ramp_s + h_dur
                rec_v = harness.run_synthetic_schedule(
                    category=f"single_dynamics_{finger}_{key_class}",
                    params={
                        "finger": finger,
                        "key_class": key_class,
                        "target_keys": [ref_key],
                        "attack_ramp_s": ramp_s,
                        "press_delta": pd_scaled,
                    },
                    duration_s=0.56,
                    wrist_schedule=[(0.0, 0.14, (wx_opt, wy_opt, opt_wz))],
                    strikes=[FingerStrikeSpec(
                        finger=finger,
                        press_delta=pd_scaled,
                        attack_start_s=a0,
                        attack_ramp_s=ramp_s,
                        hold_dur_s=h_dur,
                        release_ramp_s=0.055,
                    )],
                )
                if _is_clean_single_hit(rec_v, ref_key):
                    ev_on = next(e for e in rec_v["events"] if e["event"] == "on")
                    ev_off = next(e for e in rec_v["events"] if e["event"] == "off")
                    lat_ms = (ev_on["time_s"] - a0) * 1000.0
                    reb_ms = (ev_off["time_s"] - r0) * 1000.0
                    latencies_ms.append(lat_ms)
                    rebounds_ms.append(reb_ms)
                    if ref_key in rec_v["rest_return_time_by_key"]:
                        full_rest_ms.append((rec_v["rest_return_time_by_key"][ref_key] - r0) * 1000.0)
                    vel_curve.append({
                        "attack_ramp_s": ramp_s,
                        "press_delta_rad": pd_scaled,
                        "angular_vel_rad_s": ev_on["angular_vel"],
                        "midi_velocity": ev_on["midi_velocity"],
                        "attack_latency_ms": round(lat_ms, 2),
                    })

            all_valid_pts = np.array([pt for pt, _ in candidates], dtype=np.float64)
            f_out[key_class] = {
                "feasible": True,
                "ref_key": ref_key,
                "cs4_cross_verified": cs4_verified if is_black else None,
                "samples_tested": len(coarse_samples) + len(fine_valid) + len(vel_curve),
                "valid_sample_count": len(valid_coarse) + len(fine_valid),
                "optimal_operating_point": {
                    "dx_offset_m": round(float(opt_dx), 5),
                    "target_y_m": round(float(opt_ty), 5),
                    "wrist_z_m": round(float(opt_wz), 5),
                    "press_delta_rad": round(float(opt_pd), 4),
                    "boundary_margin_score": round(float(best_score), 3),
                    "reference_sample_id": best_rec["sample_id"],
                },
                "safe_region_bounds": {
                    "dx_range_m": [round(float(all_valid_pts[:, 0].min()), 5), round(float(all_valid_pts[:, 0].max()), 5)],
                    "target_y_range_m": [round(float(arr_v[:, 1].min()), 5), round(float(arr_v[:, 1].max()), 5)],
                    "wrist_z_range_m": [round(float(all_valid_pts[:, 2].min()), 5), round(float(all_valid_pts[:, 2].max()), 5)],
                    "press_delta_range_rad": [round(float(all_valid_pts[:, 3].min()), 4), round(float(all_valid_pts[:, 3].max()), 4)],
                },
                "timing_ms": {
                    "nominal_attack_latency_ms": round(float(np.median(latencies_ms)), 2) if latencies_ms else None,
                    "attack_latency_min_max_ms": [round(min(latencies_ms), 2), round(max(latencies_ms), 2)] if latencies_ms else None,
                    "release_to_threshold_ms": round(float(np.median(rebounds_ms)), 2) if rebounds_ms else None,
                    "release_to_full_rest_ms": round(float(np.median(full_rest_ms)), 2) if full_rest_ms else None,
                },
                "velocity_response": vel_curve,
            }
        results[finger] = f_out
    return results


def _opt_finger_params(single_cal: dict[str, Any], finger: str, is_black: bool) -> tuple[float, float, float, float]:
    kc = "black" if is_black else "white"
    entry = single_cal[finger][kc]
    if entry.get("feasible"):
        op = entry["optimal_operating_point"]
        return op["dx_offset_m"], op["target_y_m"], op["wrist_z_m"], op["press_delta_rad"]
    return (0.0, 0.076 if is_black else 0.018, 0.012 if is_black else 0.004, 0.62 if finger != "thumb" else 0.92)


def scan_combinations(harness: CalibrationHarness, single_cal: dict[str, Any]) -> dict[str, Any]:
    """Scan 2-finger spans, 3-to-5 finger chords, wrist shift settling, repeats, and A0/C8 extremes."""
    # 1. Two-finger spans across all 10 finger pairs & (W/B) combinations
    pair_results: list[dict[str, Any]] = []
    # Anchor around C4 (MIDI 60) and C#4 (MIDI 61) to cover W-W, W-B, B-W, B-B
    base_midis = [60, 61]
    for i in range(len(FINGERS)):
        for j in range(i + 1, len(FINGERS)):
            f1, f2 = FINGERS[i], FINGERS[j]
            natural_dx = NOMINAL_PAD_XY[f2][0] - NOMINAL_PAD_XY[f1][0]
            by_combo: dict[str, dict[str, Any]] = {}

            for m1 in base_midis:
                k1 = MIDI_TO_KEY[m1]
                _, x1, b1 = KEY_INFO[k1]
                for semi in range(1, 13):
                    m2 = m1 + semi
                    k2 = MIDI_TO_KEY[m2]
                    _, x2, b2 = KEY_INFO[k2]
                    key_dist = x2 - x1
                    # Skip physically impossible huge mismatches (> natural_dx + 38 mm or < natural_dx - 30 mm)
                    if key_dist > natural_dx + 0.038 or key_dist < max(0.011, natural_dx - 0.030):
                        continue

                    combo_tag = f"{'B' if b1 else 'W'}{'B' if b2 else 'W'}"
                    dx1, ty1, wz1, pd1 = _opt_finger_params(single_cal, f1, b1)
                    dx2, ty2, wz2, pd2 = _opt_finger_params(single_cal, f2, b2)

                    # Compute required lateral stretch and distribute into safe yaw abduction (+-0.28 rad)
                    # Measured Dex5-S FK Jacobian: d(tip_x)/d(yaw) = -0.048 m/rad
                    stretch = key_dist - natural_dx
                    if YAW_JOINT[f1] and YAW_JOINT[f2]:
                        yaw1 = max(-0.28, min(0.28, +0.5 * stretch / 0.048))
                        yaw2 = max(-0.28, min(0.28, -0.5 * stretch / 0.048))
                    elif YAW_JOINT[f2]:
                        yaw1 = 0.0
                        yaw2 = max(-0.28, min(0.28, -stretch / 0.048))
                    else:
                        yaw1 = yaw2 = 0.0

                    wx1 = x1 + dx1 - (NOMINAL_PAD_XY[f1][0] - 0.048 * yaw1)
                    wx2 = x2 + dx2 - (NOMINAL_PAD_XY[f2][0] - 0.048 * yaw2)
                    shared_wx = 0.5 * (wx1 + wx2)
                    wy1 = ty1 - NOMINAL_PAD_XY[f1][1]
                    wy2 = ty2 - NOMINAL_PAD_XY[f2][1]
                    # When thumb is paired with a long finger, wy must keep thumb on keybed (>= wy1)
                    if f1 == "thumb":
                        shared_wy = wy1
                        r2_2, r3_2 = ((-0.25, -0.18) if b2 else (-0.95, -0.65))
                    elif b1 != b2:
                        shared_wy = 0.036
                        r2_2, r3_2 = ((-0.25, -0.18) if b2 else (-0.75, -0.55))
                    else:
                        shared_wy = 0.5 * (wy1 + wy2)
                        r2_2, r3_2 = None, None
                    r2_1, r3_1 = ((-0.25, -0.18) if b1 else (-0.75, -0.55)) if (f1 != "thumb" and b1 != b2) else (None, None)
                    shared_wz = max(wz1, wz2)

                    rec = harness.run_synthetic_schedule(
                        category="combo_two_finger_span",
                        params={"pair": f"{f1}+{f2}", "keys": [k1, k2], "combo": combo_tag, "semitones": semi},
                        duration_s=0.52,
                        wrist_schedule=[(0.0, 0.15, (shared_wx, shared_wy, shared_wz))],
                        strikes=[
                            FingerStrikeSpec(finger=f1, press_delta=pd1, yaw_rad=yaw1, roll2_target=r2_1, roll3_target=r3_1, attack_start_s=0.19),
                            FingerStrikeSpec(finger=f2, press_delta=pd2, yaw_rad=yaw2, roll2_target=r2_2, roll3_target=r3_2, attack_start_s=0.19),
                        ],
                    )
                    on_set = set(rec["on_keys"])
                    ok = (
                        rec["health"]["passed"]
                        and len(rec["on_keys"]) == 2
                        and on_set == {k1, k2}
                    )
                    bucket = by_combo.setdefault(combo_tag, {
                        "tested": 0,
                        "feasible_semitones": [],
                        "feasible_span_mm": [],
                        "min_sync_err_ms": None,
                    })
                    bucket["tested"] += 1
                    if ok:
                        evs = [e for e in rec["events"] if e["event"] == "on"]
                        sync_ms = round(abs(evs[0]["time_s"] - evs[1]["time_s"]) * 1000.0, 2)
                        bucket["feasible_semitones"].append(semi)
                        bucket["feasible_span_mm"].append(round(key_dist * 1000.0, 1))
                        if bucket["min_sync_err_ms"] is None or sync_ms < bucket["min_sync_err_ms"]:
                            bucket["min_sync_err_ms"] = sync_ms

            pair_results.append({
                "pair": [f1, f2],
                "natural_span_mm": round(natural_dx * 1000.0, 1),
                "by_key_type": by_combo,
            })

    # 2. Three-to-five finger chord combinations (comparing robot front-apron 2-3-5/2-3-4-5 vs human 1-3-5)
    chord_specs = [
        ("C_major_triad_235", [("index", "C4"), ("middle", "E4"), ("little", "G4")]),
        ("D_minor_triad_235", [("index", "D4"), ("middle", "F4"), ("little", "A4")]),
        ("D_major_triad_black_235", [("index", "D4"), ("middle", "Fs4"), ("little", "A4")]),
        ("F_major_triad_235", [("index", "F4"), ("middle", "A4"), ("little", "C5")]),
        ("C_cluster_4note_2345", [("index", "C4"), ("middle", "D4"), ("ring", "E4"), ("little", "F4")]),
        ("C_sixth_4note_2345", [("index", "C4"), ("middle", "E4"), ("ring", "G4"), ("little", "A4")]),
        ("C_major_triad_human_135_fixed_yaw", [("thumb", "C4"), ("middle", "E4"), ("little", "G4")]),
        ("C_pentachord_5note_fixed_yaw", [("thumb", "C4"), ("index", "D4"), ("middle", "E4"), ("ring", "F4"), ("little", "G4")]),
    ]
    multi_chord_results: list[dict[str, Any]] = []
    for cname, assignments in chord_specs:
        tkeys = [k for _, k in assignments]
        has_thumb = any(f == "thumb" for f, _ in assignments)
        has_black = any(KEY_INFO[k][2] for _, k in assignments)
        has_white = any(not KEY_INFO[k][2] for _, k in assignments)
        wxs = [KEY_INFO[k][1] - NOMINAL_PAD_XY[f][0] for f, k in assignments]
        shared_wx = float(np.mean(wxs))
        if has_thumb:
            shared_wy = 0.083
            shared_wz = 0.008
        elif has_black and has_white:
            shared_wy = 0.036
            shared_wz = 0.006
        elif has_black:
            shared_wy = 0.068
            shared_wz = 0.012
        else:
            shared_wy = 0.002
            shared_wz = 0.003

        strikes = []
        for f, k in assignments:
            _, kx, is_b = KEY_INFO[k]
            _dx, _ty, _wz, pd = _opt_finger_params(single_cal, f, is_b)
            yaw = 0.0
            r2_t = r3_t = None
            if f != "thumb":
                dx_err = kx - (shared_wx + NOMINAL_PAD_XY[f][0])
                yaw = max(-0.32, min(0.32, -dx_err / 0.045))
                if has_black and has_white and not has_thumb:
                    if is_b:
                        pd = 0.58
                        r2_t, r3_t = -0.25, -0.18
                    else:
                        pd = 0.78
                        r2_t, r3_t = -0.75, -0.55
            strikes.append(FingerStrikeSpec(
                finger=f, press_delta=pd, yaw_rad=yaw, roll2_target=r2_t, roll3_target=r3_t, attack_start_s=0.22
            ))

        shared_w = (shared_wx, shared_wy, shared_wz)
        rec = harness.run_synthetic_schedule(
            category="combo_multi_chord",
            params={"chord": cname, "target_keys": tkeys},
            duration_s=0.58,
            wrist_schedule=[(0.0, 0.16, shared_w)],
            strikes=strikes,
        )
        hit_set = set(rec["on_keys"]) & set(tkeys)
        false_keys = [k for k in rec["on_keys"] if k not in tkeys]
        on_times = [e["time_s"] for e in rec["events"] if e["event"] == "on" and e["key"] in tkeys]
        spread_ms = round((max(on_times) - min(on_times)) * 1000.0, 2) if len(on_times) >= 2 else None
        multi_chord_results.append({
            "name": cname,
            "size": len(assignments),
            "target_keys": tkeys,
            "hit_count": len(hit_set),
            "full_hit": len(hit_set) == len(tkeys) and len(false_keys) == 0 and rec["health"]["passed"],
            "false_keys": false_keys,
            "spread_ms": spread_ms,
            "sample_id": rec["sample_id"],
        })

    # 3. Wrist shift settling time across direction, distance, and W/B transitions
    shift_cases = [
        ("right_2_white_WW", "C4", "E4"),
        ("left_2_white_WW", "E4", "C4"),
        ("right_1oct_WW", "C4", "C5"),
        ("left_1oct_WW", "C5", "C4"),
        ("right_1oct_WB", "C4", "Cs5"),
        ("left_1oct_BW", "Fs5", "F4"),
        ("right_1oct_BB", "Cs4", "Cs5"),
        ("right_2oct_WW", "C3", "C5"),
        ("left_2oct_WW", "C5", "C3"),
        ("right_3oct_WW", "C3", "C6"),
    ]
    shift_results: list[dict[str, Any]] = []
    for label, k_from, k_to in shift_cases:
        _, x_from, b_from = KEY_INFO[k_from]
        _, x_to, b_to = KEY_INFO[k_to]
        dx1, ty1, wz1, pd1 = _opt_finger_params(single_cal, "middle", b_from)
        dx2, ty2, wz2, pd2 = _opt_finger_params(single_cal, "middle", b_to)
        px, py = NOMINAL_PAD_XY["middle"]
        w1 = (x_from + dx1 - px, ty1 - py, wz1)
        w2 = (x_to + dx2 - px, ty2 - py, wz2)
        dist_mm = round(abs(x_to - x_from) * 1000.0, 1)

        # Command step shift at t=0.44s after Note 1 releases, measure physical 2mm XY settling time
        # Allow physical rail travel time (max speed ~ 1.67 m/s -> 3 octaves 0.49m needs ~0.38s)
        rec = harness.run_synthetic_schedule(
            category="combo_wrist_shift",
            params={"case": label, "from": k_from, "to": k_to, "distance_mm": dist_mm, "target_keys": [k_from, k_to]},
            duration_s=1.22,
            wrist_schedule=[(0.0, 0.18, w1), (0.44, 0.46, w2)],
            strikes=[
                FingerStrikeSpec(finger="middle", press_delta=pd1, attack_start_s=0.20, hold_dur_s=0.07),
                FingerStrikeSpec(finger="middle", press_delta=pd2, attack_start_s=0.86, hold_dur_s=0.07),
            ],
            track_settling_target=(0.44, w2),
        )
        shift_results.append({
            "case": label,
            "direction": "+X" if x_to > x_from else "-X",
            "distance_mm": dist_mm,
            "transition": f"{'B' if b_from else 'W'}->{'B' if b_to else 'W'}",
            "settling_2mm_ms": round(rec["settling_2mm_s"] * 1000.0, 1) if rec["settling_2mm_s"] is not None else None,
            "both_notes_clean": rec["on_keys"] == [k_from, k_to] and rec["health"]["passed"],
            "sample_id": rec["sample_id"],
        })

    # 4. Same-finger & alternating-finger minimum repeat interval
    repeat_results: list[dict[str, Any]] = []
    intervals_ms = [300, 250, 200, 175, 150, 125, 100]
    for target_k in ("E4", "Fs4"):
        _, kx, is_b = KEY_INFO[target_k]
        for mode_name, finger_cycle in (("same_finger_middle", ("middle",)), ("alt_index_middle", ("index", "middle"))):
            min_clean_ms: int | None = None
            tested_outcomes: dict[str, str] = {}
            for iv_ms in intervals_ms:
                iv_s = iv_ms / 1000.0
                n_reps = 4
                w_sched: list[tuple[float, float, tuple[float, float, float]]] = []
                strikes: list[FingerStrikeSpec] = []
                t_cur = 0.20
                for r_i in range(n_reps):
                    f = finger_cycle[r_i % len(finger_cycle)]
                    dx, ty, wz, pd = _opt_finger_params(single_cal, f, is_b)
                    w_xyz = (kx + dx - NOMINAL_PAD_XY[f][0], ty - NOMINAL_PAD_XY[f][1], wz)
                    if r_i == 0:
                        w_sched.append((0.0, 0.15, w_xyz))
                    elif len(finger_cycle) > 1:
                        w_sched.append((t_cur - 0.45 * iv_s, t_cur - 0.05 * iv_s, w_xyz))

                    ramp = min(0.042, 0.30 * iv_s)
                    hold = max(0.018, 0.22 * iv_s)
                    rel = min(0.040, 0.26 * iv_s)
                    strikes.append(FingerStrikeSpec(
                        finger=f,
                        press_delta=pd,
                        attack_start_s=t_cur,
                        attack_ramp_s=ramp,
                        hold_dur_s=hold,
                        release_ramp_s=rel,
                    ))
                    t_cur += iv_s

                rec = harness.run_synthetic_schedule(
                    category="combo_repeat_interval",
                    params={"key": target_k, "mode": mode_name, "interval_ms": iv_ms, "target_keys": [target_k]},
                    duration_s=t_cur + 0.30,
                    wrist_schedule=w_sched,
                    strikes=strikes,
                )
                clean = (
                    rec["health"]["passed"]
                    and rec["on_keys"] == [target_k] * n_reps
                    and len(rec["off_keys"]) == n_reps
                )
                tested_outcomes[f"{iv_ms}ms"] = "PASS" if clean else f"hits={len(rec['on_keys'])}/{n_reps}"
                if clean:
                    min_clean_ms = iv_ms

            repeat_results.append({
                "key": target_k,
                "mode": mode_name,
                "min_clean_interval_ms": min_clean_ms,
                "trials": tested_outcomes,
            })

    # 5. Keyboard extremes (A0..C1 low end and A7..C8 high end)
    # Rail travels ~0.69 m from C4 origin at <=1.67 m/s, so allow 0.55 s travel before descending
    extreme_keys = ("A0", "As0", "B0", "C1", "A7", "As7", "B7", "C8")
    extreme_reach: dict[str, dict[str, Any]] = {}
    for ek in extreme_keys:
        _, kx, is_b = KEY_INFO[ek]
        ek_res: dict[str, Any] = {}
        for f in FINGERS:
            dx, ty, wz, pd = _opt_finger_params(single_cal, f, is_b)
            wx_req = kx + dx - NOMINAL_PAD_XY[f][0]
            rail_clipped = wx_req < -0.60 or wx_req > 0.72
            rec = harness.run_synthetic_schedule(
                category="combo_keyboard_extreme",
                params={"key": ek, "finger": f, "wx_requested": round(wx_req, 4), "target_keys": [ek]},
                duration_s=0.98,
                wrist_schedule=[(0.0, 0.50, (wx_req, ty - NOMINAL_PAD_XY[f][1], wz))],
                strikes=[FingerStrikeSpec(finger=f, press_delta=pd, attack_start_s=0.60)],
            )
            clean = _is_clean_single_hit(rec, ek)
            ek_res[f] = {
                "clean_hit": clean,
                "rail_clipped": rail_clipped,
                "wx_requested_m": round(wx_req, 4),
                "on_keys": rec["on_keys"],
                "sample_id": rec["sample_id"],
            }
        extreme_reach[ek] = ek_res

    # Also test triple repeat at A0 (index) and C8 (thumb)
    extreme_repeats: dict[str, Any] = {}
    for ek, f in (("A0", "index"), ("C8", "thumb")):
        _, kx, is_b = KEY_INFO[ek]
        dx, ty, wz, pd = _opt_finger_params(single_cal, f, is_b)
        w_xyz = (kx + dx - NOMINAL_PAD_XY[f][0], ty - NOMINAL_PAD_XY[f][1], wz)
        rec = harness.run_synthetic_schedule(
            category="combo_extreme_repeat_250ms",
            params={"key": ek, "finger": f, "interval_ms": 250, "target_keys": [ek]},
            duration_s=1.55,
            wrist_schedule=[(0.0, 0.50, w_xyz)],
            strikes=[
                FingerStrikeSpec(finger=f, press_delta=pd, attack_start_s=0.60, attack_ramp_s=0.045, hold_dur_s=0.06, release_ramp_s=0.045),
                FingerStrikeSpec(finger=f, press_delta=pd, attack_start_s=0.85, attack_ramp_s=0.045, hold_dur_s=0.06, release_ramp_s=0.045),
                FingerStrikeSpec(finger=f, press_delta=pd, attack_start_s=1.10, attack_ramp_s=0.045, hold_dur_s=0.06, release_ramp_s=0.045),
            ],
        )
        extreme_repeats[f"{ek}_{f}_250ms_3x"] = {
            "clean_3_of_3": rec["on_keys"] == [ek, ek, ek] and rec["health"]["passed"],
            "on_keys": rec["on_keys"],
            "sample_id": rec["sample_id"],
        }

    return {
        "two_finger_spans": pair_results,
        "multi_finger_chords": multi_chord_results,
        "wrist_shift_settling": shift_results,
        "repeat_intervals": repeat_results,
        "keyboard_extremes": {
            "per_key_finger_reachability": extreme_reach,
            "extreme_end_repeats": extreme_repeats,
        },
    }


def run_initial_regressions(harness: CalibrationHarness, single_cal: dict[str, Any]) -> dict[str, Any]:
    """Run all Stage 0 initial regressions + controlled black-key wz 15mm vs 12mm hypothesis test."""
    out: dict[str, Any] = {}

    def _run_monophonic_seq(name: str, notes: list[tuple[str, str, float, float]]) -> dict[str, Any]:
        # notes: (key, finger, onset_s, ioi_s)
        w_sched: list[tuple[float, float, tuple[float, float, float]]] = []
        strikes: list[FingerStrikeSpec] = []
        target_seq = [k for k, _, _, _ in notes]
        for idx, (k, f, t_target, ioi) in enumerate(notes):
            _, kx, is_b = KEY_INFO[k]
            dx, ty, wz, pd = _opt_finger_params(single_cal, f, is_b)
            lat_s = (single_cal[f]["black" if is_b else "white"]["timing_ms"]["nominal_attack_latency_ms"] or 60.0) / 1000.0
            a_start = max(0.04, t_target - lat_s)
            w_xyz = (kx + dx - NOMINAL_PAD_XY[f][0], ty - NOMINAL_PAD_XY[f][1], wz)
            if idx == 0:
                w_sched.append((0.0, max(0.08, a_start - 0.02), w_xyz))
            else:
                prev_end = strikes[-1].attack_start_s + strikes[-1].attack_ramp_s + strikes[-1].hold_dur_s + strikes[-1].release_ramp_s
                w_sched.append((min(prev_end, a_start - 0.03), max(min(prev_end, a_start - 0.03) + 0.02, a_start - 0.005), w_xyz))

            ramp = min(0.050, 0.30 * ioi)
            hold = max(0.022, min(0.110, 0.28 * ioi))
            rel = min(0.048, 0.25 * ioi)
            strikes.append(FingerStrikeSpec(
                finger=f,
                press_delta=pd,
                attack_start_s=a_start,
                attack_ramp_s=ramp,
                hold_dur_s=hold,
                release_ramp_s=rel,
            ))

        end_s = notes[-1][2] + notes[-1][3] + 0.35
        rec = harness.run_synthetic_schedule(
            category=f"regression_{name}",
            params={"regression": name, "target_keys": list(dict.fromkeys(target_seq))},
            duration_s=end_s,
            wrist_schedule=w_sched,
            strikes=strikes,
        )
        exact_match = rec["on_keys"] == target_seq and rec["health"]["passed"]
        return {
            "expected_count": len(target_seq),
            "actual_on_keys": rec["on_keys"],
            "exact_sequence_match": exact_match,
            "health_passed": rec["health"]["passed"],
            "sample_id": rec["sample_id"],
        }

    # 1. Five-finger white keys across 3 octaves (C2..G2, C4..G4, C6..G6)
    seq_octaves: list[tuple[str, str, float, float]] = []
    t = 0.35
    for oct_n in (2, 4, 6):
        for f, note_l in zip(FINGERS, ("C", "D", "E", "F", "G")):
            seq_octaves.append((f"{note_l}{oct_n}", f, t, 0.28))
            t += 0.28
        t += 0.22
    out["five_finger_white_across_octaves"] = _run_monophonic_seq("five_finger_white_octaves", seq_octaves)

    # 2. Five black keys (Cs4, Ds4, Fs4, Gs4, As4)
    blacks = ["Cs4", "Ds4", "Fs4", "Gs4", "As4"]
    out["five_black_keys"] = _run_monophonic_seq(
        "five_black_keys",
        [(k, "middle", 0.30 + i * 0.30, 0.30) for i, k in enumerate(blacks)],
    )

    # 3. Middle-finger 13-note chromatic scale (C4..C5)
    chrom = ["C4", "Cs4", "D4", "Ds4", "E4", "F4", "Fs4", "G4", "Gs4", "A4", "As4", "B4", "C5"]
    out["middle_chromatic_scale"] = _run_monophonic_seq(
        "middle_chromatic_scale",
        [(k, "middle", 0.30 + i * 0.28, 0.28) for i, k in enumerate(chrom)],
    )

    # 4. Three-note simultaneous triad (C4-E4-G4 using robot front-apron 2-3-5 voicing + yaw alignment)
    triad_assign = [("index", "C4"), ("middle", "E4"), ("little", "G4")]
    shared_wx = float(np.mean([KEY_INFO[k][1] - NOMINAL_PAD_XY[f][0] for f, k in triad_assign]))
    t_strikes = []
    for f, k in triad_assign:
        _, kx, _ = KEY_INFO[k]
        _dx, _ty, _wz, pd = _opt_finger_params(single_cal, f, False)
        lat_s = (single_cal[f]["white"]["timing_ms"]["nominal_attack_latency_ms"] or 100.0) / 1000.0
        dx_err = kx - (shared_wx + NOMINAL_PAD_XY[f][0])
        yaw = max(-0.32, min(0.32, -dx_err / 0.045))
        t_strikes.append(FingerStrikeSpec(finger=f, press_delta=pd, yaw_rad=yaw, attack_start_s=0.38 - lat_s))
    rec_triad = harness.run_synthetic_schedule(
        category="regression_triad_c_major",
        params={"target_keys": ["C4", "E4", "G4"], "voicing": "2-3-5_front_apron"},
        duration_s=0.72,
        wrist_schedule=[(0.0, 0.20, (shared_wx, 0.002, 0.003))],
        strikes=t_strikes,
    )
    triad_ons = [e["time_s"] for e in rec_triad["events"] if e["event"] == "on"]
    out["three_note_triad_c4_e4_g4"] = {
        "on_keys": rec_triad["on_keys"],
        "all_three_hit_clean": set(rec_triad["on_keys"]) == {"C4", "E4", "G4"} and len(rec_triad["on_keys"]) == 3 and rec_triad["health"]["passed"],
        "sync_spread_ms": round((max(triad_ons) - min(triad_ons)) * 1000.0, 2) if len(triad_ons) == 3 else None,
        "sample_id": rec_triad["sample_id"],
    }

    # 5 & 6. Repeated notes at 250 ms and 125 ms
    out["repeat_250ms_same_finger"] = _run_monophonic_seq(
        "repeat_250ms",
        [("E4", "middle", 0.30 + i * 0.25, 0.25) for i in range(6)],
    )
    out["repeat_125ms_same_finger"] = _run_monophonic_seq(
        "repeat_125ms_same",
        [("E4", "middle", 0.30 + i * 0.125, 0.125) for i in range(6)],
    )
    out["repeat_125ms_alternating_fingers"] = _run_monophonic_seq(
        "repeat_125ms_alt",
        [("E4", "index" if i % 2 == 0 else "middle", 0.30 + i * 0.125, 0.125) for i in range(6)],
    )

    # 7. Cross-octave alternation (C4 <-> C5)
    out["cross_octave_alternation"] = _run_monophonic_seq(
        "cross_octave_c4_c5",
        [("C4" if i % 2 == 0 else "C5", "middle", 0.35 + i * 0.38, 0.38) for i in range(6)],
    )

    # 8. Controlled Hypothesis Reproduction: Black-key wz = 15 mm vs 12 mm across fingers
    # Reproduce the prior borderline press-depth regime (roll1 delta ~ 0.44 rad under Stribeck / 0.50 rad)
    # AND nominal Stribeck press depth across all 5 fingers, without blindly generalizing!
    wz_experiment: dict[str, Any] = {}
    for f in FINGERS:
        f_exp: dict[str, Any] = {}
        borderline_pd = 0.50 if f != "thumb" else 0.84
        for wz_mm, wz_m in (("15mm", 0.015), ("12mm", 0.012)):
            hits = 0
            false_trigs = 0
            signed_biases_ms: list[float] = []
            for bk in blacks:
                _, kx, _ = KEY_INFO[bk]
                px, py = NOMINAL_PAD_XY[f]
                # Fixed reference target onset = 0.250s (command starts at 0.180s -> reference 70ms lead)
                target_onset_s = 0.250
                rec_h = harness.run_synthetic_schedule(
                    category=f"hypothesis_black_wz_{f}_{wz_mm}",
                    params={"finger": f, "key": bk, "wz_m": wz_m, "press_delta": borderline_pd, "target_keys": [bk]},
                    duration_s=0.50,
                    wrist_schedule=[(0.0, 0.14, (kx - px, 0.076 - py, wz_m))],
                    strikes=[FingerStrikeSpec(finger=f, press_delta=borderline_pd, attack_start_s=0.180)],
                )
                for ev in rec_h["events"]:
                    if ev["event"] == "on":
                        if ev["key"] == bk:
                            hits += 1
                            signed_biases_ms.append((ev["time_s"] - target_onset_s) * 1000.0)
                        else:
                            false_trigs += 1
            f_exp[wz_mm] = {
                "hits_out_of_5": hits,
                "false_triggers": false_trigs,
                "mean_signed_timing_bias_ms": round(float(np.mean(signed_biases_ms)), 2) if signed_biases_ms else None,
            }
        wz_experiment[f] = f_exp

    out["black_key_wz_15mm_vs_12mm_hypothesis"] = {
        "note": "Empirical per-finger reproduction; per TODO Stage 0, do NOT blindly generalize middle-finger wz=12mm shift to all fingers without per-finger timing & clearance compensation.",
        "results_by_finger": wz_experiment,
    }
    return out


def scan_left_hand_and_pedal_and_88_keys(harness: CalibrationHarness, single_cal: dict[str, Any]) -> dict[str, Any]:
    """Calibrate left-hand mirror poses, physical sustain pedal latency, and full 88/88 key sweep."""
    m = harness.model
    d = harness.data

    left_cal: dict[str, Any] = {}
    for f in FINGERS:
        pad_x, pad_y = LEFT_NOMINAL_PAD_XY[f]
        f_res: dict[str, Any] = {}
        for kc, rk in (("white", "C2"), ("black", "Fs2")):
            _, kx, is_b = KEY_INFO[rk]
            _dx, ty, wz, pd = _opt_finger_params(single_cal, f, is_b)
            lwx = (kx - LEFT_ORIGIN_X_M) - pad_x
            lwy = ty - pad_y
            lwz = wz
            harness.reset_frozen_initial()
            mon = PhysicalPianoMonitor(m, keys=ALL_KEYS)
            j_flex = LEFT_PRIMARY_FLEX_JOINT[f]
            idle_v = FROZEN_LEFT_IDLE_JOINTS[j_flex]
            press_v = idle_v + LEFT_FLEX_SIGN[f] * pd
            ready_v = idle_v + LEFT_FLEX_SIGN[f] * (0.30 * pd)
            for tick in range(int(round(0.54 / CONTROL_DT))):
                t = tick * CONTROL_DT
                u_w = _smoothstep(t / 0.14)
                cur_lw = (u_w * lwx, u_w * lwy, 0.010 + u_w * (lwz - 0.010))
                lj = dict(FROZEN_LEFT_IDLE_JOINTS)
                if 0.12 <= t < 0.18:
                    lj[j_flex] = idle_v + _smoothstep((t - 0.12) / 0.06) * (ready_v - idle_v)
                elif 0.18 <= t < 0.24:
                    lj[j_flex] = ready_v + _smoothstep((t - 0.18) / 0.06) * (press_v - ready_v)
                elif 0.24 <= t < 0.34:
                    lj[j_flex] = press_v
                elif 0.34 <= t <= 0.40:
                    lj[j_flex] = press_v + _smoothstep((t - 0.34) / 0.06) * (idle_v - press_v)

                harness._apply_ctrl((0.25, 0.0, 0.015), dict(FROZEN_IDLE_JOINTS))
                for idx_w, wn in enumerate(harness.left_wrist_names):
                    lo, hi = harness.act_limits[wn]
                    d.ctrl[harness.act_ids[wn]] = max(lo, min(hi, cur_lw[idx_w]))
                for jn in LEFT_HAND_JOINT_NAMES:
                    lo, hi = harness.act_limits[jn]
                    d.ctrl[harness.act_ids[jn]] = max(lo, min(hi, lj[jn]))
                for _ in range(harness.substeps):
                    harness.stribeck.step_update(m, d)
                    mujoco.mj_step(m, d)
                    mon.observe_substep(d)

            ons = [e for e in mon.events if e.event == "on"]
            offs = [e for e in mon.events if e.event == "off"]
            clean = len(ons) == 1 and ons[0].key == rk and len(offs) == 1 and mon.health.passed
            f_res[kc] = {
                "feasible": clean,
                "ref_key": rk,
                "pad_xy_rel_c2_m": [pad_x, pad_y],
                "target_y_m": ty,
                "wrist_z_m": lwz,
                "press_delta_rad": pd,
                "attack_latency_ms": round((ons[0].time_s - 0.18) * 1000.0, 2) if ons else None,
            }
        left_cal[f] = f_res

    harness.reset_frozen_initial()
    mon_p = PhysicalPianoMonitor(m, keys=ALL_KEYS)
    for tick in range(int(round(0.60 / CONTROL_DT))):
        t = tick * CONTROL_DT
        d.ctrl[harness.pedal_aid] = PEDAL_MAX_RAD if (0.10 <= t < 0.35) else 0.0
        for _ in range(harness.substeps):
            harness.stribeck.step_update(m, d)
            mujoco.mj_step(m, d)
            mon_p.observe_substep(d)
    eng_evs = [e for e in mon_p.pedal_events if e.engaged]
    rel_evs = [e for e in mon_p.pedal_events if not e.engaged]
    pedal_cal = {
        "engage_latency_ms": round((eng_evs[0].time_s - 0.10) * 1000.0, 2) if eng_evs else None,
        "release_latency_ms": round((rel_evs[0].time_s - 0.35) * 1000.0, 2) if rel_evs else None,
        "spurious_key_events": len(mon_p.events),
        "zero_spurious_note_on_verified": len(mon_p.events) == 0,
    }

    hits_88 = 0
    false_88 = 0
    missed_88: list[str] = []
    for midi_p in range(MIDI_MIN, MIDI_MAX + 1):
        kname = MIDI_TO_KEY[midi_p]
        _, kx, is_b = KEY_INFO[kname]
        use_left = midi_p < 60
        harness.reset_frozen_initial()
        mon_k = PhysicalPianoMonitor(m, keys=ALL_KEYS)
        _dx, ty, wz, pd = _opt_finger_params(single_cal, "middle", is_b)
        if use_left:
            px, py = LEFT_NOMINAL_PAD_XY["middle"]
            lwx, lwy, lwz = (kx - LEFT_ORIGIN_X_M) - px, ty - py, wz
        else:
            px, py = NOMINAL_PAD_XY["middle"]
            rwx, rwy, rwz = kx - px, ty - py, wz

        for tick in range(int(round(0.82 / CONTROL_DT))):
            t = tick * CONTROL_DT
            u_w = _smoothstep(t / 0.40)
            rj = dict(FROZEN_IDLE_JOINTS)
            lj = dict(FROZEN_LEFT_IDLE_JOINTS)
            if use_left:
                rw = (u_w * 0.35, 0.0, 0.018)
                lw = (u_w * lwx, u_w * lwy, 0.010 + u_w * (lwz - 0.010))
                jf = LEFT_PRIMARY_FLEX_JOINT["middle"]
                iv = FROZEN_LEFT_IDLE_JOINTS[jf]
                pv = iv - pd
                if 0.44 <= t < 0.50:
                    lj[jf] = iv + _smoothstep((t - 0.44) / 0.06) * (pv - iv)
                elif 0.50 <= t < 0.58:
                    lj[jf] = pv
                elif 0.58 <= t <= 0.64:
                    lj[jf] = pv + _smoothstep((t - 0.58) / 0.06) * (iv - pv)
            else:
                lw = (u_w * -0.15, 0.0, 0.018)
                rw = (u_w * rwx, u_w * rwy, 0.010 + u_w * (rwz - 0.010))
                jf = PRIMARY_FLEX_JOINT["middle"]
                iv = FROZEN_IDLE_JOINTS[jf]
                pv = iv + pd
                if 0.44 <= t < 0.50:
                    rj[jf] = iv + _smoothstep((t - 0.44) / 0.06) * (pv - iv)
                elif 0.50 <= t < 0.58:
                    rj[jf] = pv
                elif 0.58 <= t <= 0.64:
                    rj[jf] = pv + _smoothstep((t - 0.58) / 0.06) * (iv - pv)

            harness._apply_ctrl(rw, rj)
            for idx_w, wn in enumerate(harness.left_wrist_names):
                lo, hi = harness.act_limits[wn]
                d.ctrl[harness.act_ids[wn]] = max(lo, min(hi, lw[idx_w]))
            for jn in LEFT_HAND_JOINT_NAMES:
                lo, hi = harness.act_limits[jn]
                d.ctrl[harness.act_ids[jn]] = max(lo, min(hi, lj[jn]))
            for _ in range(harness.substeps):
                harness.stribeck.step_update(m, d)
                mujoco.mj_step(m, d)
                mon_k.observe_substep(d)

        on_ks = [e.key for e in mon_k.events if e.event == "on"]
        if on_ks == [kname] and mon_k.health.passed:
            hits_88 += 1
        else:
            missed_88.append(f"{kname}:{on_ks}")
            false_88 += sum(1 for k in on_ks if k != kname)

    return {
        "left_hand_single_finger": left_cal,
        "sustain_pedal": pedal_cal,
        "full_88_key_sweep": {
            "tested_keys": 88,
            "clean_hits": hits_88,
            "false_triggers": false_88,
            "all_88_verified": hits_88 == 88 and false_88 == 0,
            "anomalies": missed_88,
        },
    }


def validate_capabilities_freshness(
    cap_path: Path = CAPABILITIES_PATH,
    scene_path: Path = SCENE_88_PATH,
    sysid_path: Path = SYSID_V2_PATH,
    friction_mode: str = "stribeck",
) -> tuple[bool, str]:
    """Verify `capabilities.json` matches current scene XML, SysID JSON, and friction model."""
    if not cap_path.exists():
        return False, f"Capabilities file missing: {cap_path}"
    data = json.loads(cap_path.read_text(encoding="utf-8"))
    saved_fp = data.get("model_fingerprint", {}).get("fingerprint_sha256")
    live_fp = compute_model_fingerprint(scene_path, sysid_path, friction_mode)["fingerprint_sha256"]
    if saved_fp != live_fp:
        return False, f"Stale capabilities table: saved={saved_fp} != live={live_fp}"
    return True, f"Valid capabilities table (fingerprint={live_fp[:16]})"


def replay_calibration_sample(sample_id: str, raw_log_path: Path = RAW_LOG_PATH) -> dict[str, Any]:
    """Deterministically replay a recorded calibration sample and assert bit-identical events."""
    if not raw_log_path.exists():
        raise FileNotFoundError(f"Raw calibration log not found: {raw_log_path}")

    target_rec: dict[str, Any] | None = None
    with open(raw_log_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["sample_id"] == sample_id:
                target_rec = rec
                break
    if target_rec is None:
        raise KeyError(f"Sample ID {sample_id} not found in {raw_log_path}")

    harness = CalibrationHarness(friction_mode="stribeck", log_trials=False)
    w_sched = [(float(a), float(b), (float(xyz[0]), float(xyz[1]), float(xyz[2]))) for a, b, xyz in target_rec["wrist_schedule"]]
    strikes = [FingerStrikeSpec(**s) for s in target_rec["strikes"]]
    replayed = harness.run_synthetic_schedule(
        category=target_rec["category"],
        params=target_rec["params"],
        duration_s=float(target_rec["duration_s"]),
        wrist_schedule=w_sched,
        strikes=strikes,
    )

    norm_replayed = json.loads(json.dumps(replayed["events"]))
    if norm_replayed != target_rec["events"]:
        raise AssertionError(
            f"Replay mismatch for {sample_id}: expected {target_rec['events']}, got {norm_replayed}"
        )
    return replayed


def run_full_calibration() -> dict[str, Any]:
    t0 = time.perf_counter()
    harness = CalibrationHarness(friction_mode="stribeck", log_trials=True)

    print("[Stage 0] 1/3 Running single-finger coarse-to-fine white & black key scans...")
    single_cal = scan_single_fingers(harness)

    print("[Stage 0] 2/3 Running 2-finger span, 3-5 chord, wrist shift, repeat & A0/C8 extreme scans...")
    combo_cal = scan_combinations(harness, single_cal)

    print("[Stage 0] 3/4 Running initial regression suite & black-key wz 15mm vs 12mm experiment...")
    regressions = run_initial_regressions(harness, single_cal)

    print("[Stage 0] 4/4 Calibrating left hand, physical sustain pedal, and 88/88 full-keyboard sweep...")
    bimanual_cal = scan_left_hand_and_pedal_and_88_keys(harness, single_cal)

    wall_s = time.perf_counter() - t0
    fingerprint = compute_model_fingerprint(SCENE_88_PATH, SYSID_V2_PATH, "stribeck")

    RAW_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_LOG_PATH, "w", encoding="utf-8") as f:
        for rec in harness.raw_records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    capabilities = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "generated_at_epoch_s": round(time.time(), 3),
        "calibration_wall_time_s": round(wall_s, 2),
        "total_simulation_trials": harness.trial_counter,
        "control_hz": CONTROL_HZ,
        "model_fingerprint": fingerprint,
        "initial_state": {
            "wrist_xyz_m": list(EVAL_CONFIG.initial_wrist),
            "hand_joints_rad": dict(FROZEN_IDLE_JOINTS),
        },
        "single_finger": single_cal,
        "left_hand_and_pedal": bimanual_cal,
        "combinations": combo_cal,
        "initial_regressions": regressions,
        "untested_regions": {
            "allow_ik_and_rehearsal_verification": True,
            "policy_guidance": "Untested multi-finger combinations MUST NOT be treated as unreachable a priori; pass candidates to numerical IK (Stage 2) and nominal rehearsal (Stage 4).",
            "items": [
                "Arbitrary 3-to-5 finger voicings beyond the 8 representative chord shapes (deferred to Stage 2 DLS Jacobian IK)",
                "Thumb-under / finger-over dynamic crossing trajectories while sustaining a held note (deferred to Stage 3 per-finger state machines)",
                "Continuous multi-joint PIP/DIP (roll2/roll3) flexion modulation beyond nominal curved posture",
                "Left-hand Dex5-S mirror kinematics & bimanual crossing constraints (deferred to Stage 6)",
                "Continuous sustain pedal half-pedaling interaction (deferred to Stage 6)",
            ],
        },
        "raw_trial_log": str(RAW_LOG_PATH.relative_to(ROOT)),
    }

    CAPABILITIES_PATH.write_text(json.dumps(capabilities, indent=2), encoding="utf-8")
    print(
        f"[Stage 0] Calibration complete in {wall_s:.2f}s | {harness.trial_counter} physics trials -> "
        f"{CAPABILITIES_PATH.name} (fingerprint={fingerprint['fingerprint_sha256'][:12]})"
    )
    return capabilities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=str, default=None, help="Replay a specific sample_id (e.g. cal_00012) and verify determinism")
    parser.add_argument("--validate-only", action="store_true", help="Check whether capabilities.json matches current scene & SysID hashes")
    args = parser.parse_args()

    if args.validate_only:
        ok, msg = validate_capabilities_freshness()
        print(msg)
        sys.exit(0 if ok else 1)

    if args.replay is not None:
        rec = replay_calibration_sample(args.replay)
        print(f"Replay {args.replay} VERIFIED bit-identical: on_keys={rec['on_keys']}, events={len(rec['events'])}")
        return

    run_full_calibration()


if __name__ == "__main__":
    main()
