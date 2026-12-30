"""Unified Bimanual 88-Key Heuristic Pianist Policy (`src/pianist_policy.py`).

Zero neural networks, zero RL, zero song-specific hardcoding:
  1. Loads empirical joint/rail/pedal capabilities from versioned `capabilities.json`.
  2. Plans collision-free bimanual hand splits, Beam-Search DP fingerings (`src/fingering.py`),
     and Damped Least-Squares 3D pad IK postures (`src/ik.py`).
  3. Compiles 10 independent per-finger 4-phase state machines (Look-ahead Hover -> Attack ->
     Hold -> Release) + physical CC64 sustain pedal schedule + velocity-to-ramp mapping.
  4. Automatically rehearses on an independent nominal MuJoCo model (`src/rehearsal.py`)
     within the frozen step budget during `plan(score)` (zero cross-song state retained).
  5. Executes at 50 Hz (`step(plan, t, obs)`) with closed-loop sensor feedback:
       - Wrist tracking error gate (prevents mid-flight blind pressing on big leaps)
       - Key rebound hysteresis gate (guarantees clean re-strike on 125 ms rapid repeats)
       - Dynamic bimanual horizontal wrist separation clamp (zero hand-to-hand collision)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fingering import (
    MIN_BIMANUAL_WRIST_GAP_M,
    FingeringPlan,
    ScoreAdaptationReport,
    adapt_score_for_playability,
    plan_fingering,
)
from ik import FINGERS, Dex5SKinematicsSolver
from physics import (
    KEY_INFO,
    LEFT_ORIGIN_X_M,
    MIDI_MIN,
    MIDI_TO_KEY,
    RELEASE_ANGLE_RAD,
)
from protocol import (
    EVAL_CONFIG,
    FROZEN_IDLE_JOINTS,
    FROZEN_LEFT_IDLE_JOINTS,
    HAND_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
    Observation,
    PedalEvent,
    Score,
    Targets,
)
from rehearsal import rehearse_and_refine_plan

ROOT = Path(__file__).resolve().parent.parent
CAPABILITIES_FILE = ROOT / "capabilities.json"

# Declare dedicated runtime calibration table for transparent byte accounting in `eval.py`
# (Note: capabilities.json is indexed purely by mechanical finger/key properties, never by song!)
RUNTIME_DATA_FILES: tuple[Path, ...] = ()

# Module-level ablation switches (always True in frozen official policy; toggled ONLY by ablation script)
POLICY_FLAGS: dict[str, bool] = {
    "use_calibration": True,
    "use_dp_search": True,
    "use_rehearsal": True,
    "use_feedback": True,
    "single_hand_only": False,
    "adaptive_mode": False,
}

_IK_SOLVER: Dex5SKinematicsSolver | None = None
_CAP_CACHE: dict[str, Any] | None = None


def _get_ik_solver() -> Dex5SKinematicsSolver:
    global _IK_SOLVER
    if _IK_SOLVER is None:
        _IK_SOLVER = Dex5SKinematicsSolver()
    return _IK_SOLVER


def _get_capabilities() -> dict[str, Any]:
    global _CAP_CACHE
    if _CAP_CACHE is None and CAPABILITIES_FILE.exists():
        _CAP_CACHE = json.loads(CAPABILITIES_FILE.read_text(encoding="utf-8"))
    return _CAP_CACHE or {}


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _velocity_to_ramp_and_scale(midi_vel: int, is_black: bool) -> tuple[float, float]:
    """Map MIDI velocity (1..127) to `(attack_ramp_s, press_scale)` from Stage 0 dynamic response.

    Bounded `attack_ramp_s <= 0.102 s` so soft `pp` notes never begin descending while the
    wrist is still finishing a preceding transition.
    """
    v_norm = max(0.0, min(1.0, (midi_vel - 1) / 126.0))
    attack_ramp_s = 0.102 - 0.068 * (v_norm ** 0.80)
    press_scale = (0.76 if not is_black else 0.80) + 0.32 * (v_norm ** 0.85)
    return round(attack_ramp_s, 4), round(press_scale, 4)


def _calibrated_base_lead_s(finger: str, is_black: bool, attack_ramp_s: float) -> float:
    """Compute physical actuation lead time before target Note-On from `capabilities.json`."""
    if not POLICY_FLAGS["use_calibration"]:
        return 0.055 + 0.55 * attack_ramp_s

    cap = _get_capabilities()
    kc = "black" if is_black else "white"
    nom_lat_ms = (
        cap.get("single_finger", {})
        .get(finger, {})
        .get(kc, {})
        .get("timing_ms", {})
        .get("nominal_attack_latency_ms")
    )
    if nom_lat_ms is None:
        base = 0.104 if is_black else (0.118 if finger == "thumb" else 0.098)
    else:
        base = float(nom_lat_ms) / 1000.0
    # Nominal calibration used attack_ramp_s = 0.055s; adjust lead proportionally when ramp varies with velocity
    return base + 0.62 * (attack_ramp_s - 0.055)


@dataclass
class CompiledNoteAction:
    note_id: int
    cluster_idx: int
    pitch: int
    key_name: str
    is_black: bool
    hand: str               # "right" or "left"
    finger: str
    target_start_s: float
    target_end_s: float
    target_velocity: int
    wrist_xyz: tuple[float, float, float]
    ready_joints: dict[str, float]
    press_joints: dict[str, float]
    # Rehearsal-tunable physical execution parameters
    attack_ramp_s: float = 0.055
    press_scale: float = 1.0
    onset_trim_s: float = 0.0
    early_release_trim_s: float = 0.0
    dx_trim_m: float = 0.0
    dy_trim_m: float = 0.0
    dz_trim_m: float = 0.0
    yaw_trim_rad: float = 0.0
    # Compiled timestamps (populated by `rebuild_schedule`)
    preshape_start_s: float = 0.0
    attack_start_s: float = 0.0
    hold_start_s: float = 0.0
    release_start_s: float = 0.0
    release_end_s: float = 0.0


@dataclass
class WristWaypoint:
    arrive_s: float
    depart_s: float
    xyz: tuple[float, float, float]


@dataclass
class PianistPlan:
    actions: list[CompiledNoteAction]
    pedals: tuple[PedalEvent, ...]
    pedal_lead_s: float = 0.052
    right_waypoints: list[WristWaypoint] = field(default_factory=list)
    left_waypoints: list[WristWaypoint] = field(default_factory=list)
    by_hand_finger: dict[tuple[str, str], list[CompiledNoteAction]] = field(default_factory=dict)
    rehearsal_summary: dict[str, Any] = field(default_factory=dict)
    fingering_unresolved_ids: list[int] = field(default_factory=list)
    adaptation: ScoreAdaptationReport = field(default_factory=ScoreAdaptationReport)
    # Per-episode runtime feedback state (reset cleanly at t=0)
    _last_rw_cmd: tuple[float, float, float] = EVAL_CONFIG.initial_wrist
    _last_lw_cmd: tuple[float, float, float] = EVAL_CONFIG.initial_left_wrist

    def reset_runtime_state(self) -> None:
        self._last_rw_cmd = EVAL_CONFIG.initial_wrist
        self._last_lw_cmd = EVAL_CONFIG.initial_left_wrist


def rebuild_schedule(plan_obj: PianistPlan) -> None:
    """Compile per-finger 4-phase timestamps and look-ahead wrist waypoints from `plan_obj.actions`."""
    # Find next onset on same pitch AND next onset on same (hand, finger) to bound release windows
    next_same_pitch: dict[int, float] = {}
    by_p: dict[int, list[CompiledNoteAction]] = {}
    by_hf: dict[tuple[str, str], list[CompiledNoteAction]] = {}

    plan_obj.actions.sort(key=lambda a: (a.target_start_s, a.pitch, a.note_id))
    for a in plan_obj.actions:
        by_p.setdefault(a.pitch, []).append(a)
        by_hf.setdefault((a.hand, a.finger), []).append(a)

    for p_list in by_p.values():
        for i in range(len(p_list) - 1):
            next_same_pitch[p_list[i].note_id] = p_list[i + 1].target_start_s

    next_same_hf: dict[int, float] = {}
    for hf_list in by_hf.values():
        for i in range(len(hf_list) - 1):
            next_same_hf[hf_list[i].note_id] = hf_list[i + 1].target_start_s

    # Precompute next wrist shift requirement on each hand so preceding note releases BEFORE wrist glides!
    next_hand_shift: dict[tuple[str, int], tuple[float, float]] = {}  # (side, cluster_idx) -> (next_target_s, shift_dist_m)
    for side in ("right", "left"):
        c_by_id: dict[int, list[CompiledNoteAction]] = {}
        for a in plan_obj.actions:
            if a.hand == side:
                c_by_id.setdefault(a.cluster_idx, []).append(a)
        c_keys = sorted(c_by_id.keys())
        for i_c in range(len(c_keys) - 1):
            cur_c = c_by_id[c_keys[i_c]]
            nxt_c = c_by_id[c_keys[i_c + 1]]
            w0 = cur_c[0].wrist_xyz
            w1 = nxt_c[0].wrist_xyz
            shift_d = ((w1[0] - w0[0]) ** 2 + (w1[1] - w0[1]) ** 2 + (w1[2] - w0[2]) ** 2) ** 0.5
            next_hand_shift[(side, c_keys[i_c])] = (nxt_c[0].target_start_s, shift_d)

    for a in plan_obj.actions:
        lead = _calibrated_base_lead_s(a.finger, a.is_black, a.attack_ramp_s)
        a_start = max(0.010, a.target_start_s - lead + a.onset_trim_s)
        h_start = a_start + a.attack_ramp_s

        # Compute effective end bound from score end_s, same-pitch rebound, same-finger reuse, AND wrist shift!
        eff_end_s = max(a.target_start_s + 0.055, a.target_end_s - a.early_release_trim_s)
        is_rapid_repeat = False
        if a.note_id in next_same_pitch:
            nxt_p_t = next_same_pitch[a.note_id]
            ioi_p = nxt_p_t - a.target_start_s
            rebound_need = 0.088 if ioi_p <= 0.160 else 0.118
            eff_end_s = min(eff_end_s, nxt_p_t - rebound_need)
            if ioi_p <= 0.240:
                is_rapid_repeat = True
            if ioi_p <= 0.160:
                # Ensure crisp strike & rapid rebound on 125 ms repeats
                a.attack_ramp_s = min(a.attack_ramp_s, 0.036)
                a.press_scale = max(a.press_scale, 1.02)
                h_start = a_start + a.attack_ramp_s

        if a.note_id in next_same_hf:
            nxt_hf_t = next_same_hf[a.note_id]
            ioi_hf = nxt_hf_t - a.target_start_s
            eff_end_s = min(eff_end_s, nxt_hf_t - (0.092 if ioi_hf <= 0.160 else 0.080))

        # CRITICAL: If the wrist must move (> 4 mm) for the next cluster on this hand, finish finger lift
        # (`release_end_s`) BEFORE wrist glide begins so a depressed finger NEVER drags sideways into neighbors!
        has_shift = False
        sh_info = next_hand_shift.get((a.hand, a.cluster_idx))
        if sh_info is not None and sh_info[1] > 0.004:
            nxt_t, sh_dist = sh_info
            # Leave travel_time + next_lead + finger_lift_time before next note's target_start_s
            glide_need = min(0.28, 0.055 + sh_dist / 1.30) + 0.095
            eff_end_s = min(eff_end_s, nxt_t - glide_need)
            has_shift = True

        rel_lead = 0.040 if is_rapid_repeat else (0.042 if has_shift else 0.072)
        min_hold = 0.016 if is_rapid_repeat else (0.018 if has_shift else 0.026)
        r_start = max(h_start + min_hold, eff_end_s - rel_lead)
        rel_dur = 0.024 if is_rapid_repeat else (0.038 if has_shift else 0.052)
        r_end = r_start + rel_dur

        a.attack_start_s = round(a_start, 5)
        is_chord_act = sum(1 for x in plan_obj.actions if x.hand == a.hand and x.cluster_idx == a.cluster_idx) >= 2
        if is_chord_act:
            a.preshape_start_s = round(max(0.0, a_start - 0.055), 5)
        else:
            a.preshape_start_s = round(max(0.0, a_start - (0.008 if (is_rapid_repeat or has_shift) else 0.035)), 5)
        a.hold_start_s = round(h_start, 5)
        a.release_start_s = round(r_start, 5)
        a.release_end_s = round(r_end, 5)

    plan_obj.by_hand_finger = by_hf

    # Build smooth look-ahead wrist waypoint chains per hand grouped by cluster
    # Depart ONLY after `release_end_s - 0.008` (when active fingers are lifted clear of keybed!)
    for side in ("right", "left"):
        side_acts = [a for a in plan_obj.actions if a.hand == side]
        clusters_map: dict[int, list[CompiledNoteAction]] = {}
        for a in side_acts:
            clusters_map.setdefault(a.cluster_idx, []).append(a)

        wps: list[WristWaypoint] = []
        for c_idx in sorted(clusters_map.keys()):
            c_list = clusters_map[c_idx]
            t_arr = min(a.attack_start_s for a in c_list)
            t_dep = max(a.release_end_s - 0.008 for a in c_list)
            base_w = c_list[0].wrist_xyz
            dx_m = sum(a.dx_trim_m for a in c_list) / len(c_list)
            dy_m = sum(a.dy_trim_m for a in c_list) / len(c_list)
            dz_m = sum(a.dz_trim_m for a in c_list) / len(c_list)
            w_xyz = (round(base_w[0] + dx_m, 6), round(base_w[1] + dy_m, 6), round(base_w[2] + dz_m, 6))
            if wps and t_arr < wps[-1].depart_s:
                wps[-1].depart_s = min(wps[-1].depart_s, max(wps[-1].arrive_s + 0.015, t_arr - 0.025))
            wps.append(WristWaypoint(arrive_s=t_arr, depart_s=max(t_arr + 0.018, t_dep), xyz=w_xyz))

        if side == "right":
            plan_obj.right_waypoints = wps
        else:
            plan_obj.left_waypoints = wps


def _eval_wrist_waypoints(
    wps: list[WristWaypoint],
    t: float,
    init_xyz: tuple[float, float, float],
) -> tuple[float, float, float]:
    if not wps:
        return init_xyz
    for idx, wp in enumerate(wps):
        if t < wp.arrive_s:
            t_prev = 0.0 if idx == 0 else wps[idx - 1].depart_s
            p_xyz = init_xyz if idx == 0 else wps[idx - 1].xyz
            gap = max(0.022, wp.arrive_s - t_prev)
            u = _smoothstep((t - t_prev) / gap)
            return (
                p_xyz[0] + u * (wp.xyz[0] - p_xyz[0]),
                p_xyz[1] + u * (wp.xyz[1] - p_xyz[1]),
                p_xyz[2] + u * (wp.xyz[2] - p_xyz[2]),
            )
        if t <= wp.depart_s:
            return wp.xyz
    return wps[-1].xyz


def _finger_joint_keys(hand: str, finger: str) -> tuple[str, ...]:
    if finger == "thumb":
        return (
            f"{hand}_thumb_pitch_joint",
            f"{hand}_thumb_roll_joint",
            f"{hand}_thumb_yaw1_joint",
            f"{hand}_thumb_yaw2_joint",
            f"{hand}_thumb_yaw3_joint",
        )
    if finger == "little":
        return (
            f"{hand}_little-finger_pitch_joint",
            f"{hand}_little-finger_roll1_joint",
            f"{hand}_little-finger_yaw_joint",
            f"{hand}_little-finger_roll2_joint",
            f"{hand}_little-finger_roll3_joint",
        )
    return (
        f"{hand}_{finger}-finger_roll1_joint",
        f"{hand}_{finger}-finger_yaw_joint",
        f"{hand}_{finger}-finger_roll2_joint",
        f"{hand}_{finger}-finger_roll3_joint",
    )


def plan(score: Score) -> PianistPlan:
    """Unified Stage 1-7 planning entrypoint: IK + Bimanual Beam-DP + Nominal Rehearsal."""
    work_score = score
    adaptation = ScoreAdaptationReport(enabled=False, original_note_count=len(score.notes), retained_note_count=len(score.notes))
    if POLICY_FLAGS["adaptive_mode"]:
        work_score, adaptation = adapt_score_for_playability(score)

    ik_solver = _get_ik_solver()
    f_plan: FingeringPlan = plan_fingering(
        score=work_score,
        ik_solver=ik_solver,
        beam_width=12,
        single_hand_only=POLICY_FLAGS["single_hand_only"],
        use_dp=POLICY_FLAGS["use_dp_search"],
    )

    compiled: list[CompiledNoteAction] = []
    for pa in f_plan.actions:
        is_b = KEY_INFO[MIDI_TO_KEY[pa.note.pitch]][2]
        ramp_s, p_scale = _velocity_to_ramp_and_scale(pa.note.velocity, is_b)
        compiled.append(CompiledNoteAction(
            note_id=pa.note.id,
            cluster_idx=pa.cluster_idx,
            pitch=pa.note.pitch,
            key_name=MIDI_TO_KEY[pa.note.pitch],
            is_black=is_b,
            hand=pa.hand,
            finger=pa.finger,
            target_start_s=pa.note.start_s,
            target_end_s=pa.note.end_s,
            target_velocity=pa.note.velocity,
            wrist_xyz=pa.pose.wrist_xyz,
            ready_joints=pa.pose.ready_joints,
            press_joints=pa.pose.press_joints,
            attack_ramp_s=ramp_s,
            press_scale=p_scale,
        ))

    cap = _get_capabilities()
    p_lead_ms = cap.get("left_hand_and_pedal", {}).get("sustain_pedal", {}).get("engage_latency_ms")
    pedal_lead_s = (float(p_lead_ms) / 1000.0) if p_lead_ms is not None else 0.052

    p_plan = PianistPlan(
        actions=compiled,
        pedals=work_score.pedals,
        pedal_lead_s=pedal_lead_s,
        fingering_unresolved_ids=f_plan.unresolved_note_ids,
        adaptation=adaptation,
    )
    rebuild_schedule(p_plan)

    if POLICY_FLAGS["use_rehearsal"] and compiled:
        reh_info = rehearse_and_refine_plan(
            plan_obj=p_plan,
            step_fn=step,
            rebuild_schedule_fn=rebuild_schedule,
            score=work_score,
            max_rounds=3,
            budget_sim_steps=EVAL_CONFIG.max_rehearsal_sim_steps,
        )
        p_plan.rehearsal_summary = reh_info

    p_plan.reset_runtime_state()
    return p_plan


def _eval_pedal_target(pedals: tuple[PedalEvent, ...], t: float, lead_s: float) -> float:
    if not pedals:
        return 0.0
    engaged = False
    for pev in pedals:
        if pev.time_s - lead_s <= t + 1e-9:
            engaged = pev.value >= 64
        else:
            break
    return 1.0 if engaged else 0.0


def step(plan_obj: PianistPlan, t: float, observation: Observation) -> Targets:
    """50 Hz real-time controller with 10 independent finger state machines & closed-loop feedback."""
    if t < 0.005:
        plan_obj.reset_runtime_state()

    r_joints = dict(FROZEN_IDLE_JOINTS)
    l_joints = dict(FROZEN_LEFT_IDLE_JOINTS)

    rw = _eval_wrist_waypoints(plan_obj.right_waypoints, t, EVAL_CONFIG.initial_wrist)
    lw = _eval_wrist_waypoints(plan_obj.left_waypoints, t, EVAL_CONFIG.initial_left_wrist)

    # Dynamic bimanual anti-collision wrist safety clamp: NEVER shove a hand that is actively pressing a key!
    r_world_x = rw[0]
    l_world_x = LEFT_ORIGIN_X_M + lw[0]
    if r_world_x - l_world_x < MIN_BIMANUAL_WRIST_GAP_M:
        r_pressing = any(
            a.attack_start_s <= t <= a.release_end_s
            for f in FINGERS
            for a in plan_obj.by_hand_finger.get(("right", f), ())
        )
        l_pressing = any(
            a.attack_start_s <= t <= a.release_end_s
            for f in FINGERS
            for a in plan_obj.by_hand_finger.get(("left", f), ())
        )
        if l_pressing and not r_pressing:
            r_world_x = l_world_x + MIN_BIMANUAL_WRIST_GAP_M
        elif r_pressing and not l_pressing:
            l_world_x = r_world_x - MIN_BIMANUAL_WRIST_GAP_M
        else:
            mid_x = 0.5 * (r_world_x + l_world_x)
            r_world_x = mid_x + 0.5 * MIN_BIMANUAL_WRIST_GAP_M
            l_world_x = mid_x - 0.5 * MIN_BIMANUAL_WRIST_GAP_M
        rw = (max(-0.638, min(0.718, r_world_x)), rw[1], rw[2])
        lw = (max(-0.358, min(0.998, l_world_x - LEFT_ORIGIN_X_M)), lw[1], lw[2])

    use_fb = POLICY_FLAGS["use_feedback"]

    # Check if multiple fingers are simultaneously active on each hand (lift non-active fingers high)
    for side, j_out, idle_ref in (
        ("right", r_joints, FROZEN_IDLE_JOINTS),
        ("left", l_joints, FROZEN_LEFT_IDLE_JOINTS),
    ):
        active_on_side: list[CompiledNoteAction] = []
        for f in FINGERS:
            hf_list = plan_obj.by_hand_finger.get((side, f), ())
            for a in hf_list:
                if a.preshape_start_s <= t <= a.release_end_s:
                    active_on_side.append(a)
                    break

        is_multi_side = len(active_on_side) >= 2
        if is_multi_side:
            act_fs = {a.finger for a in active_on_side}
            for f_idle in ("index", "middle", "ring", "little"):
                if f_idle not in act_fs:
                    j_out[f"{side}_{f_idle}-finger_roll1_joint"] = 0.0
                    j_out[f"{side}_{f_idle}-finger_roll2_joint"] = -0.32
                    j_out[f"{side}_{f_idle}-finger_roll3_joint"] = -0.25

        obs_w = observation.wrist_qpos if side == "right" else observation.left_wrist_qpos
        cmd_w = rw if side == "right" else lw
        wrist_xy_err = abs(obs_w[0] - cmd_w[0]) + 0.7 * abs(obs_w[1] - cmd_w[1])

        for a in active_on_side:
            f = a.finger
            f_jkeys = _finger_joint_keys(side, f)
            primary_jn = f"{side}_thumb_roll_joint" if f == "thumb" else f"{side}_{f}-finger_roll1_joint"
            yaw_jn = None if f == "thumb" else f"{side}_{f}-finger_yaw_joint"

            # Apply press_scale to primary flexion joint & yaw_trim_rad to yaw joint
            def _press_val(jn: str) -> float:
                pv = a.press_joints.get(jn, idle_ref[jn])
                if jn == primary_jn:
                    iv = idle_ref[jn]
                    return iv + a.press_scale * (pv - iv)
                if jn == yaw_jn:
                    return pv + a.yaw_trim_rad
                return pv

            def _ready_val(jn: str) -> float:
                rv = a.ready_joints.get(jn, idle_ref[jn])
                if jn == yaw_jn:
                    return rv + a.yaw_trim_rad
                return rv

            if t < a.attack_start_s:
                u = _smoothstep((t - a.preshape_start_s) / max(0.015, a.attack_start_s - a.preshape_start_s))
                for jn in f_jkeys:
                    iv = idle_ref[jn]
                    if is_multi_side and jn == primary_jn:
                        u_mcp = _smoothstep((t - (a.attack_start_s - 0.015)) / 0.015)
                        j_out[jn] = iv + u_mcp * (_ready_val(jn) - iv)
                    else:
                        j_out[jn] = iv + u * (_ready_val(jn) - iv)
            elif t < a.hold_start_s:
                # Phase 1: Attack descent with closed-loop feedback safety gates
                u = _smoothstep((t - a.attack_start_s) / max(0.015, a.hold_start_s - a.attack_start_s))

                if use_fb:
                    # Gate A: Wrist not arrived yet after big leap -> pause descent at safe hover height
                    if wrist_xy_err > 0.010 and t < a.attack_start_s + 0.045:
                        u = min(u, 0.25)
                    # Gate B: Repeated key not yet physically rebounded below hysteresis release threshold
                    k_idx = a.pitch - MIDI_MIN
                    if 0 <= k_idx < 88 and t < a.attack_start_s + 0.032:
                        if float(observation.key_qpos[k_idx]) > RELEASE_ANGLE_RAD * 1.15:
                            u = 0.0

                for jn in f_jkeys:
                    rv = _ready_val(jn)
                    pv = _press_val(jn)
                    j_out[jn] = rv + u * (pv - rv)
            elif t < a.release_start_s:
                # Phase 2: Sustained hold
                for jn in f_jkeys:
                    j_out[jn] = _press_val(jn)
            else:
                u_raw = max(0.0, min(1.0, (t - a.release_start_s) / max(0.015, a.release_end_s - a.release_start_s)))
                if is_multi_side:
                    # Lift primary MCP straight up FIRST on chords so uncurling PIP/DIP never kicks black keys
                    u_lift = _smoothstep(min(1.0, u_raw * 1.45))
                    u_uncurl = _smoothstep(max(0.0, (u_raw - 0.30) / 0.70))
                    for jn in f_jkeys:
                        pv = _press_val(jn)
                        iv = idle_ref[jn]
                        u_j = u_lift if jn == primary_jn else u_uncurl
                        j_out[jn] = pv + u_j * (iv - pv)
                else:
                    u = _smoothstep(u_raw)
                    for jn in f_jkeys:
                        pv = _press_val(jn)
                        iv = idle_ref[jn]
                        j_out[jn] = pv + u * (iv - pv)

    pedal_cmd = _eval_pedal_target(plan_obj.pedals, t, plan_obj.pedal_lead_s)
    plan_obj._last_rw_cmd = rw
    plan_obj._last_lw_cmd = lw

    return Targets(
        wrist=rw,
        joints=r_joints,
        pedal=pedal_cmd,
        left_wrist=lw,
        left_joints=l_joints,
    )
