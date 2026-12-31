"""Stage 4 Automatic Nominal-Model Rehearsal Engine (`src/rehearsal.py`).

Allows the frozen policy to rehearse an unseen MIDI score inside an independent nominal
MuJoCo simulation during `plan(score)`, strictly within `EVAL_CONFIG.max_rehearsal_sim_steps`
and completely blind to hidden judge perturbations (`--perturb`) and judge logs.

Implements the 7 deterministic physical diagnosis & repair rules from `TODO.md` Stage 4:
  - R1_NO_CONTACT: target key peak angle < 0.003 rad -> center XY trim + earlier wrist arrival
  - R2_SUB_THRESHOLD: target key contacted but < PRESS_ANGLE_RAD -> increment press_scale / lower dz
  - R3_TIMING_BIAS: onset error e = actual - target -> shift command onset by -clamp(0.55*e) + velocity trim
  - R4_NEIGHBOR_FALSE_TRIGGER: unintended key triggered -> yaw/dx nudge away from neighbor + wrist_z clearance
  - R5_MISSED_REPEAT: key failed to drop below RELEASE_ANGLE_RAD between repeats -> earlier predecessor release
  - R6_CHORD_DESYNC: simultaneous chord spread > 16 ms -> per-finger individual onset compensation
  - R7_LATE_LEAP: late onset after >120 mm wrist jump -> advance predecessor release for earlier wrist glide

Every rule documents its trigger condition, action, scope, and regression test case in `REHEARSAL_RULE_SPECS`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import mujoco
import numpy as np

from physics import (
    ALL_KEYS,
    CONTROL_DT,
    KEY_INFO,
    MIDI_MAX,
    MIDI_MIN,
    MIDI_TO_KEY,
    PEDAL_MAX_RAD,
    PRESS_ANGLE_RAD,
    RELEASE_ANGLE_RAD,
    SCENE_88_PATH,
    PhysicalKeyEvent,
    PhysicalPianoMonitor,
    StribeckFriction,
)
from protocol import (
    EVAL_CONFIG,
    FROZEN_IDLE_JOINTS,
    FROZEN_LEFT_IDLE_JOINTS,
    HAND_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
    Note,
    Observation,
    Score,
    Targets,
)

REHEARSAL_RULE_SPECS: tuple[dict[str, str], ...] = (
    {
        "rule_id": "R1_NO_CONTACT",
        "trigger": "Target key missed AND nominal peak hinge angle < 0.003 rad",
        "action": "Recenter pad XY toward key center and advance wrist arrival window by 25 ms",
        "scope": "Single note or chord voice with large wrist tracking lag",
        "regression_case": "06_octave_leaps.mid",
    },
    {
        "rule_id": "R2_SUB_THRESHOLD",
        "trigger": "Target key missed AND 0.003 <= peak hinge angle < PRESS_ANGLE_RAD (0.026 rad)",
        "action": "Increase finger press_scale by +0.12 (clamped <=1.26) and lower wrist dz by 1.2 mm",
        "scope": "Soft pp velocity strikes or high-arch mixed black/white chords",
        "regression_case": "07_velocity_dynamics.mid",
    },
    {
        "rule_id": "R3_TIMING_AND_VEL_TRIM",
        "trigger": "Matched note |actual_on - target_start_s| > 10 ms OR |actual_vel - target_vel| > 16",
        "action": "Shift onset_trim_s by -clamp(0.55 * e, -45ms, +45ms) and scale attack_ramp_s/press_scale",
        "scope": "All matched notes within rehearsal window",
        "regression_case": "10_jingle_bells.mid / 07_velocity_dynamics.mid",
    },
    {
        "rule_id": "R4_NEIGHBOR_FALSE_TRIGGER",
        "trigger": "Unmatched physical Note-On on neighbor key within +-90 ms of an active strike",
        "action": "Adjust active finger yaw_trim_rad (+-0.055 rad) away from grazed key and lift dz +1.8 mm",
        "scope": "Black keys and B-W-B / W-B-W mixed triads",
        "regression_case": "05_dyads_and_triads.mid / 03_chromatic_scale.mid",
    },
    {
        "rule_id": "R5_MISSED_REPEAT",
        "trigger": "Missed note preceded within 320 ms by same pitch whose min angle stayed > 0.010 rad",
        "action": "Increase predecessor early_release_trim_s by +32 ms and shorten attack_ramp_s by 15%",
        "scope": "Rapid same-pitch repetition (125 ms - 250 ms IOI)",
        "regression_case": "04_repeated_notes.mid",
    },
    {
        "rule_id": "R6_CHORD_DESYNC",
        "trigger": "Simultaneous chord (size >= 2) has first-to-last physical Note-On spread > 16 ms",
        "action": "Apply per-finger onset_trim_s offset relative to chord mean while keeping shared wrist",
        "scope": "2-to-8 note single-hand and bimanual chords",
        "regression_case": "05_dyads_and_triads.mid / 11_bimanual_accompaniment.mid",
    },
    {
        "rule_id": "R7_LATE_LEAP",
        "trigger": "Note following >120 mm wrist shift arrives >22 ms late or misses due to late transit",
        "action": "Advance predecessor early_release_trim_s by +28 ms so look-ahead wrist glide starts earlier",
        "scope": "Cross-octave leaps and wide register shifts",
        "regression_case": "06_octave_leaps.mid",
    },
)


@dataclass
class NominalRolloutResult:
    sim_steps: int
    physics_violations: int
    missed_ids: set[int]
    false_events: list[PhysicalKeyEvent]
    matched_on_s: dict[int, float]
    matched_vel: dict[int, int]
    peak_key_angle: dict[int, float]  # note_id -> peak angle in [start-0.08, start+0.08]
    min_gap_angle: dict[int, float]   # repeated note_id -> min key angle between prev_on and target_start
    onset_mae_ms: float
    vel_mae: float

    def rank_tuple(self) -> tuple[int, int, float, float]:
        """Lexicographic objective: physics violations -> missed+false -> timing MAE -> velocity MAE."""
        return (
            self.physics_violations,
            len(self.missed_ids) + len(self.false_events),
            round(self.onset_mae_ms, 1),
            round(self.vel_mae, 1),
        )


class NominalRehearsalEngine:
    """Self-contained nominal simulator for local-window & full-piece plan refinement."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
        self.data = mujoco.MjData(self.model)
        self.stribeck = StribeckFriction(self.model, mode="stribeck")
        self.substeps = max(1, int(round(CONTROL_DT / float(self.model.opt.timestep))))

        self.wrist_names = ("wrist_x", "wrist_y", "wrist_z")
        self.left_wrist_names = ("left_wrist_x", "left_wrist_y", "left_wrist_z")
        self.has_left = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "left_wrist_x") >= 0
        self.pedal_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sustain_pedal")
        self.pedal_qadr = int(self.model.jnt_qposadr[self.pedal_jid]) if self.pedal_jid >= 0 else -1
        self.pedal_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_sustain_pedal")

        self.wrist_qadr = [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in self.wrist_names]
        self.wrist_vadr = [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in self.wrist_names]
        self.hand_qadr = {n: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}
        self.hand_vadr = {n: int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}

        self.left_wrist_qadr = [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in self.left_wrist_names] if self.has_left else []
        self.left_wrist_vadr = [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in self.left_wrist_names] if self.has_left else []
        self.left_hand_qadr = {n: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES} if self.has_left else {}
        self.left_hand_vadr = {n: int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES} if self.has_left else {}

        all_ctrl = [*self.wrist_names, *HAND_JOINT_NAMES]
        if self.has_left:
            all_ctrl.extend([*self.left_wrist_names, *LEFT_HAND_JOINT_NAMES])
        self.act_ids = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in all_ctrl}
        self.act_limits = {n: tuple(float(x) for x in self.model.actuator_ctrlrange[aid]) for n, aid in self.act_ids.items() if aid >= 0}

        self.key_qadr_arr = np.array(
            [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{MIDI_TO_KEY[m]}")]) for m in range(MIDI_MIN, MIDI_MAX + 1)],
            dtype=np.int32,
        )
        self.key_vadr_arr = np.array(
            [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{MIDI_TO_KEY[m]}")]) for m in range(MIDI_MIN, MIDI_MAX + 1)],
            dtype=np.int32,
        )

    def _reset_initial(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.stribeck.apply_initial(self.model)
        wx, wy, wz = EVAL_CONFIG.initial_wrist
        lwx, lwy, lwz = EVAL_CONFIG.initial_left_wrist
        pairs = [
            ("wrist_x", wx), ("wrist_y", wy), ("wrist_z", wz),
            *FROZEN_IDLE_JOINTS.items(),
        ]
        if self.has_left:
            pairs.extend([
                ("left_wrist_x", lwx), ("left_wrist_y", lwy), ("left_wrist_z", lwz),
                *FROZEN_LEFT_IDLE_JOINTS.items(),
            ])
        for jn, val in pairs:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            aid = self.act_ids.get(jn, -1)
            if jid >= 0:
                self.data.qpos[self.model.jnt_qposadr[jid]] = val
            if aid >= 0:
                self.data.ctrl[aid] = val
        if self.pedal_aid >= 0:
            self.data.ctrl[self.pedal_aid] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def simulate_plan(
        self,
        plan_obj: Any,
        step_fn: Callable[[Any, float, Observation], Targets],
        notes: tuple[Note, ...],
        max_end_s: float | None = None,
    ) -> NominalRolloutResult:
        """Roll out `plan_obj` on the nominal model and collect physical diagnostics."""
        self._reset_initial()
        # Reset any runtime stateful filter on plan_obj before rollout
        if hasattr(plan_obj, "reset_runtime_state"):
            plan_obj.reset_runtime_state()

        monitor = PhysicalPianoMonitor(self.model, keys=ALL_KEYS)
        playable = [n for n in notes if MIDI_MIN <= n.pitch <= MIDI_MAX]
        if max_end_s is not None:
            playable = [n for n in playable if n.start_s <= max_end_s]

        end_s = (max_end_s + 0.25) if max_end_s is not None else (max((n.end_s for n in playable), default=1.0) + 0.35)
        total_ticks = int(math.ceil(end_s / CONTROL_DT))

        # Track per-tick key angle history (50 Hz) for peak & inter-repeat rebound diagnostics
        tick_times: list[float] = []
        key_q_hist: list[np.ndarray] = []

        for _ in range(total_ticks):
            kq = self.data.qpos[self.key_qadr_arr].copy()
            kv = self.data.qvel[self.key_vadr_arr].copy()
            kq.flags.writeable = False
            kv.flags.writeable = False
            t_now = float(self.data.time)
            tick_times.append(t_now)

            obs = Observation(
                t=t_now,
                wrist_qpos=(float(self.data.qpos[self.wrist_qadr[0]]), float(self.data.qpos[self.wrist_qadr[1]]), float(self.data.qpos[self.wrist_qadr[2]])),
                wrist_qvel=(float(self.data.qvel[self.wrist_vadr[0]]), float(self.data.qvel[self.wrist_vadr[1]]), float(self.data.qvel[self.wrist_vadr[2]])),
                hand_qpos={jn: float(self.data.qpos[adr]) for jn, adr in self.hand_qadr.items()},
                hand_qvel={jn: float(self.data.qvel[adr]) for jn, adr in self.hand_vadr.items()},
                key_qpos=kq,
                key_qvel=kv,
                key_contacts=monitor.current_key_contacts,
                pedal_pos=float(self.data.qpos[self.pedal_qadr]) / PEDAL_MAX_RAD if self.pedal_qadr >= 0 else 0.0,
                left_wrist_qpos=(float(self.data.qpos[self.left_wrist_qadr[0]]), float(self.data.qpos[self.left_wrist_qadr[1]]), float(self.data.qpos[self.left_wrist_qadr[2]])) if self.has_left else (0.0, 0.0, 0.010),
                left_wrist_qvel=(float(self.data.qvel[self.left_wrist_vadr[0]]), float(self.data.qvel[self.left_wrist_vadr[1]]), float(self.data.qvel[self.left_wrist_vadr[2]])) if self.has_left else (0.0, 0.0, 0.0),
                left_hand_qpos={jn: float(self.data.qpos[adr]) for jn, adr in self.left_hand_qadr.items()} if self.has_left else {},
                left_hand_qvel={jn: float(self.data.qvel[adr]) for jn, adr in self.left_hand_vadr.items()} if self.has_left else {},
            )

            targets = step_fn(plan_obj, t_now, obs)
            for idx_w, wn in enumerate(self.wrist_names):
                lo, hi = self.act_limits[wn]
                self.data.ctrl[self.act_ids[wn]] = max(lo, min(hi, float(targets.wrist[idx_w])))
            for jn in HAND_JOINT_NAMES:
                lo, hi = self.act_limits[jn]
                self.data.ctrl[self.act_ids[jn]] = max(lo, min(hi, float(targets.joints.get(jn, FROZEN_IDLE_JOINTS[jn]))))

            if self.has_left:
                lw_t = targets.left_wrist if targets.left_wrist is not None else EVAL_CONFIG.initial_left_wrist
                for idx_w, wn in enumerate(self.left_wrist_names):
                    lo, hi = self.act_limits[wn]
                    self.data.ctrl[self.act_ids[wn]] = max(lo, min(hi, float(lw_t[idx_w])))
                lj_t = targets.left_joints if targets.left_joints is not None else FROZEN_LEFT_IDLE_JOINTS
                for jn in LEFT_HAND_JOINT_NAMES:
                    lo, hi = self.act_limits[jn]
                    self.data.ctrl[self.act_ids[jn]] = max(lo, min(hi, float(lj_t.get(jn, FROZEN_LEFT_IDLE_JOINTS[jn]))))

            if self.pedal_aid >= 0:
                self.data.ctrl[self.pedal_aid] = max(0.0, min(1.0, float(targets.pedal))) * PEDAL_MAX_RAD

            sub_max_q = kq.copy()
            for _ in range(self.substeps):
                self.stribeck.step_update(self.model, self.data)
                mujoco.mj_step(self.model, self.data)
                monitor.observe_substep(self.data)
                np.maximum(sub_max_q, self.data.qpos[self.key_qadr_arr], out=sub_max_q)
            key_q_hist.append(sub_max_q)

        if hasattr(plan_obj, "reset_runtime_state"):
            plan_obj.reset_runtime_state()

        sim_steps = total_ticks * self.substeps
        t_arr = np.array(tick_times, dtype=np.float64)
        q_mat = np.stack(key_q_hist, axis=0) if key_q_hist else np.zeros((1, 88), dtype=np.float64)

        # Match physical Note-On events per pitch (order-preserving within +-80 ms)
        on_events = [e for e in monitor.events if e.event == "on"]
        used_on = [False] * len(on_events)
        matched_on_s: dict[int, float] = {}
        matched_vel: dict[int, int] = {}

        by_pitch_notes: dict[int, list[Note]] = {}
        for n in playable:
            by_pitch_notes.setdefault(n.pitch, []).append(n)

        for pitch, p_notes in by_pitch_notes.items():
            p_ons = [(ei, ev) for ei, ev in enumerate(on_events) if ev.midi == pitch]
            # Exact DP alignment per pitch
            nn, mm = len(p_notes), len(p_ons)
            dp = [[(0, 0.0)] * (mm + 1) for _ in range(nn + 1)]
            ch = [[0] * (mm + 1) for _ in range(nn + 1)]
            for i in range(1, nn + 1):
                nt = p_notes[i - 1]
                for j in range(1, mm + 1):
                    best = dp[i - 1][j]
                    c = 1
                    if dp[i][j - 1][0] > best[0] or (dp[i][j - 1][0] == best[0] and dp[i][j - 1][1] > best[1] + 1e-12):
                        best = dp[i][j - 1]
                        c = 2
                    err = abs(p_ons[j - 1][1].time_s - nt.start_s)
                    if err <= EVAL_CONFIG.match_window_s + 1e-9:
                        cand3 = (dp[i - 1][j - 1][0] + 1, dp[i - 1][j - 1][1] - err)
                        if cand3[0] > best[0] or (cand3[0] == best[0] and cand3[1] > best[1] + 1e-12):
                            best = cand3
                            c = 3
                    dp[i][j] = best
                    ch[i][j] = c
            i, j = nn, mm
            while i > 0 and j > 0:
                if ch[i][j] == 3:
                    ei, ev = p_ons[j - 1]
                    used_on[ei] = True
                    matched_on_s[p_notes[i - 1].id] = ev.time_s
                    matched_vel[p_notes[i - 1].id] = ev.midi_velocity
                    i -= 1
                    j -= 1
                elif ch[i][j] == 1:
                    i -= 1
                else:
                    j -= 1

        missed_ids = {n.id for n in playable if n.id not in matched_on_s}
        false_events = [ev for ei, ev in enumerate(on_events) if not used_on[ei]]

        peak_key_angle: dict[int, float] = {}
        min_gap_angle: dict[int, float] = {}
        for pitch, p_notes in by_pitch_notes.items():
            k_col = pitch - MIDI_MIN
            for idx_p, n in enumerate(p_notes):
                mask = (t_arr >= n.start_s - 0.085) & (t_arr <= n.start_s + 0.085)
                peak_key_angle[n.id] = float(q_mat[mask, k_col].max()) if np.any(mask) else 0.0
                if idx_p > 0:
                    prev_n = p_notes[idx_p - 1]
                    gap_mask = (t_arr >= prev_n.start_s + 0.025) & (t_arr <= n.start_s)
                    if np.any(gap_mask):
                        min_gap_angle[n.id] = float(self.data.qpos[0] * 0.0 + q_mat[gap_mask, k_col].min())

        onset_errs = [abs(matched_on_s[n.id] - n.start_s) * 1000.0 for n in playable if n.id in matched_on_s]
        vel_errs = [abs(matched_vel[n.id] - n.velocity) for n in playable if n.id in matched_vel]

        phys_viol = (
            monitor.health.solver_warnings * 100
            + monitor.health.bimanual_hand_collisions * 10
            + monitor.health.joint_limit_violations
            + (10 if monitor.health.max_penetration_m > EVAL_CONFIG.max_penetration_m else 0)
        )

        return NominalRolloutResult(
            sim_steps=sim_steps,
            physics_violations=phys_viol,
            missed_ids=missed_ids,
            false_events=false_events,
            matched_on_s=matched_on_s,
            matched_vel=matched_vel,
            peak_key_angle=peak_key_angle,
            min_gap_angle=min_gap_angle,
            onset_mae_ms=float(np.mean(onset_errs)) if onset_errs else 999.0,
            vel_mae=float(np.mean(vel_errs)) if vel_errs else 127.0,
        )


def rehearse_and_refine_plan(
    plan_obj: Any,
    step_fn: Callable[[Any, float, Observation], Targets],
    rebuild_schedule_fn: Callable[[Any], None],
    score: Score,
    max_rounds: int = 5,
    budget_sim_steps: int = EVAL_CONFIG.max_rehearsal_sim_steps,
) -> dict[str, Any]:
    """Run bounded nominal-model rehearsal (up to `max_rounds`) with monotonic rollback."""
    if not plan_obj.actions:
        return {"rounds_run": 0, "sim_steps_used": 0, "rules_applied": []}

    engine = NominalRehearsalEngine()
    steps_used = 0
    rules_log: list[str] = []

    best_actions = copy.deepcopy(plan_obj.actions)
    best_res = engine.simulate_plan(plan_obj, step_fn, score.notes)
    steps_used += best_res.sim_steps

    # Estimate steps per full pass to respect frozen total simulation step budget
    steps_per_pass = max(1, best_res.sim_steps)

    for r_idx in range(max_rounds):
        if steps_used + steps_per_pass > budget_sim_steps:
            break
        # Stop early if already 0 physics violations, 0 misses, 0 false triggers, <8ms MAE, <12 VelMAE
        if (
            best_res.physics_violations == 0
            and len(best_res.missed_ids) == 0
            and len(best_res.false_events) == 0
            and best_res.onset_mae_ms <= 8.0
            and best_res.vel_mae <= 12.0
        ):
            break

        cand_actions = copy.deepcopy(best_actions)
        act_by_id = {a.note_id: a for a in cand_actions}
        by_pitch: dict[int, list[Any]] = {}
        by_cluster: dict[int, list[Any]] = {}
        for a in cand_actions:
            by_pitch.setdefault(a.pitch, []).append(a)
            by_cluster.setdefault(a.cluster_idx, []).append(a)

        round_edits: list[str] = []

        # Priority 1: Fix false triggers (R4_NEIGHBOR_FALSE_TRIGGER)
        for fev in best_res.false_events:
            _, bad_kx, _ = KEY_INFO[fev.key]
            # Find nearest active action in time (+-110 ms) and space (+-38 mm)
            suspects = [
                a for a in cand_actions
                if abs(a.target_start_s - fev.time_s) <= 0.120
                and abs(KEY_INFO[a.key_name][1] - bad_kx) <= 0.040
            ]
            for sa in suspects:
                _, sa_kx, _ = KEY_INFO[sa.key_name]
                # Shift pad/yaw away from bad_kx (+yaw moves tip toward -X on both hands!)
                dir_away = 1.0 if sa_kx > bad_kx else -1.0  # want +X shift if sa_kx > bad_kx -> -yaw!
                sa.yaw_trim_rad = float(np.clip(sa.yaw_trim_rad - dir_away * 0.040, -0.10, 0.10))
                sa.dx_trim_m = float(np.clip(sa.dx_trim_m + dir_away * 0.0018, -0.0045, 0.0045))
                sa.dz_trim_m = float(np.clip(sa.dz_trim_m + 0.0018, -0.004, 0.006))
                round_edits.append(f"R4({sa.key_name}!={fev.key})")

        # Priority 2: Fix missed notes (R5_MISSED_REPEAT / R7_LATE_LEAP / R2_SUB_THRESHOLD / R1_NO_CONTACT)
        for mid_id in sorted(best_res.missed_ids):
            a = act_by_id.get(mid_id)
            if a is None:
                continue
            p_list = by_pitch.get(a.pitch, [])
            idx_in_p = next((i for i, x in enumerate(p_list) if x.note_id == mid_id), -1)

            # Check R5: rapid same-pitch repeat failed to rebound
            if idx_in_p > 0:
                prev_a = p_list[idx_in_p - 1]
                ioi = a.target_start_s - prev_a.target_start_s
                min_gap_q = best_res.min_gap_angle.get(mid_id, 0.0)
                if ioi <= 0.320 and min_gap_q > RELEASE_ANGLE_RAD * 0.85:
                    prev_a.early_release_trim_s = min(0.095, prev_a.early_release_trim_s + 0.032)
                    a.attack_ramp_s = max(0.024, a.attack_ramp_s * 0.84)
                    a.press_scale = min(1.24, a.press_scale + 0.08)
                    round_edits.append(f"R5(id={mid_id},{a.key_name})")
                    continue

            # Check R7: preceded by a >120 mm wrist leap on same hand
            same_hand = [x for x in cand_actions if x.hand == a.hand and x.target_start_s < a.target_start_s - 0.015]
            if same_hand:
                prev_h = same_hand[-1]
                if abs(a.wrist_xyz[0] - prev_h.wrist_xyz[0]) > 0.105:
                    prev_h.early_release_trim_s = min(0.110, prev_h.early_release_trim_s + 0.038)
                    prev_h.attack_ramp_s = max(0.026, prev_h.attack_ramp_s * 0.85)
                    a.onset_trim_s = max(-0.080, a.onset_trim_s - 0.024)
                    round_edits.append(f"R7(id={mid_id},{a.key_name})")

            peak_q = best_res.peak_key_angle.get(mid_id, 0.0)
            if peak_q >= 0.003:
                # R2: contacted key but didn't cross PRESS_ANGLE_RAD
                a.press_scale = min(1.26, a.press_scale + 0.12)
                a.dz_trim_m = max(-0.0045, a.dz_trim_m - 0.0012)
                round_edits.append(f"R2(id={mid_id},{a.key_name},q={peak_q:.3f})")
            else:
                # R1: no contact
                a.press_scale = min(1.22, a.press_scale + 0.08)
                a.onset_trim_s = max(-0.075, a.onset_trim_s - 0.022)
                a.dy_trim_m = float(np.clip(a.dy_trim_m + (0.003 if a.is_black else 0.002), -0.006, 0.008))
                round_edits.append(f"R1(id={mid_id},{a.key_name})")

        # Priority 3: Chord desync (R6) & Onset timing / Velocity bias (R3)
        for c_acts in by_cluster.values():
            if len(c_acts) >= 2 and all(ca.note_id in best_res.matched_on_s for ca in c_acts):
                t_ons = [best_res.matched_on_s[ca.note_id] for ca in c_acts]
                if max(t_ons) - min(t_ons) > 0.016:
                    t_goal = c_acts[0].target_start_s
                    for ca in c_acts:
                        err_c = best_res.matched_on_s[ca.note_id] - t_goal
                        ca.onset_trim_s = float(np.clip(ca.onset_trim_s - 0.60 * err_c, -0.080, 0.080))
                    round_edits.append(f"R6(cluster={c_acts[0].cluster_idx})")
                    continue

            for a in c_acts:
                if a.note_id not in best_res.matched_on_s:
                    continue
                err_s = best_res.matched_on_s[a.note_id] - a.target_start_s
                if abs(err_s) > 0.010:
                    delta_t = float(np.clip(0.55 * err_s, -0.045, 0.045))
                    a.onset_trim_s = float(np.clip(a.onset_trim_s - delta_t, -0.085, 0.085))
                    round_edits.append(f"R3_t(id={a.note_id},{err_s*1000:+.0f}ms)")

                act_v = best_res.matched_vel[a.note_id]
                v_err = act_v - a.target_velocity
                if abs(v_err) > 16:
                    # Cap attack_ramp_s relative to local same-hand IOI so fast passages never
                    # bloat attack duration past the available wrist-travel window.
                    same_hand_after = [
                        x.target_start_s - a.target_start_s
                        for x in cand_actions
                        if x.hand == a.hand and x.target_start_s > a.target_start_s + 0.020
                    ]
                    ioi_next = min(same_hand_after) if same_hand_after else 0.50
                    max_ramp_s = max(0.042, min(0.098, 0.48 * ioi_next))
                    min_press_scale = 1.02 if a.is_black else 0.98
                    # Too loud (v_err > 0) -> lengthen attack_ramp_s (bounded by IOI) & soften press_scale gently
                    # Too soft (v_err < 0) -> shorten attack_ramp_s & deepen press_scale slightly
                    if v_err > 0:
                        ratio = min(1.25, 1.0 + (v_err / 200.0))
                        old_ramp = a.attack_ramp_s
                        a.attack_ramp_s = min(max_ramp_s, max(old_ramp, a.attack_ramp_s * ratio))
                        a.press_scale = max(min_press_scale, a.press_scale - 0.030 * (v_err / 40.0))
                        # Lengthening ramp delays threshold crossing slightly -> pre-advance onset_trim_s
                        a.onset_trim_s -= 0.48 * (a.attack_ramp_s - old_ramp)
                    else:
                        ratio = max(0.75, 1.0 + (v_err / 180.0))
                        old_ramp = a.attack_ramp_s
                        a.attack_ramp_s = max(0.024, a.attack_ramp_s * ratio)
                        a.press_scale = min(1.24, a.press_scale + 0.04 * (-v_err / 40.0))
                        a.onset_trim_s -= 0.48 * (a.attack_ramp_s - old_ramp)
                    round_edits.append(f"R3_v(id={a.note_id},dv={v_err:+d})")

        if not round_edits:
            break

        # Test candidate plan on nominal model; accept ONLY if rank strictly improves!
        plan_obj.actions = cand_actions
        rebuild_schedule_fn(plan_obj)
        cand_res = engine.simulate_plan(plan_obj, step_fn, score.notes)
        steps_used += cand_res.sim_steps

        if cand_res.rank_tuple() < best_res.rank_tuple():
            best_actions = cand_actions
            best_res = cand_res
            rules_log.append(f"round_{r_idx+1}:accepted({len(round_edits)}_edits,rank={cand_res.rank_tuple()})")
        else:
            # Monotonic rollback!
            plan_obj.actions = copy.deepcopy(best_actions)
            rebuild_schedule_fn(plan_obj)
            rules_log.append(f"round_{r_idx+1}:rolled_back(cand={cand_res.rank_tuple()}>=best={best_res.rank_tuple()})")
            break

    plan_obj.actions = best_actions
    rebuild_schedule_fn(plan_obj)
    return {
        "rounds_run": len(rules_log),
        "sim_steps_used": steps_used,
        "budget_sim_steps": budget_sim_steps,
        "final_nominal_rank": best_res.rank_tuple(),
        "rules_applied": rules_log,
    }
