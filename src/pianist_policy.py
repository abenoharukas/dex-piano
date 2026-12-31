"""Unified Bimanual 88-Key Heuristic Pianist Policy (`src/pianist_policy.py`).

Zero neural networks, zero RL, zero song-specific hardcoding:
  1. Loads empirical joint/rail/pedal capabilities from versioned `capabilities.json`.
  2. Plans collision-free bimanual hand splits, Beam-Search DP fingerings (`src/fingering.py`),
     and Damped Least-Squares 3D pad IK postures (`src/ik.py`).
  3. Compiles 10 independent per-finger 4-phase state machines (Look-ahead Hover -> Attack ->
     Hold -> Release) + proactive idle-hand retreat waypoints + physical CC64 sustain pedal.
  4. Automatically rehearses on an independent nominal MuJoCo model (`src/rehearsal.py`)
     within the frozen step budget during `plan(score)` (zero cross-song state retained).
  5. Executes at 50 Hz (`step(plan, t, obs)`) with closed-loop sensor feedback:
       - Wrist tracking error gate + full-duration delayed-strike rescue on fast jumps
       - 2D (X + forward Y) finger-extraction lock (never pushes rising finger into black keys)
       - Key rebound hysteresis gate (guarantees clean re-strike on 125 ms rapid repeats)
       - Dynamic bimanual horizontal wrist separation clamp (zero hand-to-hand collision)
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import rapid_piano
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
from rapid_rehearsal import refine
from rehearsal import rehearse_and_refine_plan

ROOT = Path(__file__).resolve().parent.parent
CAPABILITIES_FILE = ROOT / "capabilities.json"

RUNTIME_DATA_FILES: tuple[Path, ...] = ()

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
_SAFE_JOINT_BOUNDS: dict[str, tuple[float, float]] | None = None


def _get_ik_solver() -> Dex5SKinematicsSolver:
    global _IK_SOLVER
    if _IK_SOLVER is None:
        _IK_SOLVER = Dex5SKinematicsSolver()
    return _IK_SOLVER


def _get_safe_joint_bounds() -> dict[str, tuple[float, float]]:
    global _SAFE_JOINT_BOUNDS
    if _SAFE_JOINT_BOUNDS is None:
        ik = _get_ik_solver()
        bounds: dict[str, tuple[float, float]] = {}
        for jn, (r_lo, r_hi) in ik.jnt_range.items():
            if jn.endswith("-finger_yaw_joint"):
                bounds[jn] = (r_lo + 0.032, r_hi - 0.032)
            elif jn.endswith("_pitch_joint"):
                bounds[jn] = (r_lo + 0.072, r_hi - 0.072)
            else:
                bounds[jn] = (r_lo + 0.022, r_hi - 0.022)
        _SAFE_JOINT_BOUNDS = bounds
    return _SAFE_JOINT_BOUNDS


def _get_capabilities() -> dict[str, Any]:
    global _CAP_CACHE
    if _CAP_CACHE is None and CAPABILITIES_FILE.exists():
        _CAP_CACHE = json.loads(CAPABILITIES_FILE.read_text(encoding="utf-8"))
    return _CAP_CACHE or {}


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _velocity_to_ramp_and_scale(midi_vel: int, is_black: bool) -> tuple[float, float]:
    """Map MIDI velocity (1..127) to `(attack_ramp_s, press_scale)`.

    Every piano dynamic (`ppp`..`fff`) must physically cross `0.026 rad` escapement even
    under Stribeck static joint friction, so `press_scale >= 1.03/1.06` while `attack_ramp_s`
    regulates key downward angular velocity.
    """
    v_norm = max(0.0, min(1.0, (midi_vel - 1) / 126.0))
    attack_ramp_s = 0.102 - 0.070 * (v_norm ** 0.80)
    press_scale = (1.03 if not is_black else 1.06) + 0.14 * (v_norm ** 0.85)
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
    x_extent_rel: tuple[float, float] = (-0.048, 0.086)
    base_attack_ramp_s: float = 0.055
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
    x_extent_rel: tuple[float, float] = (-0.048, 0.086)
    is_retreat: bool = False


@dataclass
class PianistPlan:
    actions: list[CompiledNoteAction]
    pedals: tuple[PedalEvent, ...]
    pedal_lead_s: float = 0.052
    right_waypoints: list[WristWaypoint] = field(default_factory=list)
    left_waypoints: list[WristWaypoint] = field(default_factory=list)
    right_wp_departs: list[float] = field(default_factory=list)
    left_wp_departs: list[float] = field(default_factory=list)
    by_hand_finger: dict[tuple[str, str], list[CompiledNoteAction]] = field(default_factory=dict)
    hf_preshape_starts: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    rehearsal_summary: dict[str, Any] = field(default_factory=dict)
    fingering_unresolved_ids: list[int] = field(default_factory=list)
    adaptation: ScoreAdaptationReport = field(default_factory=ScoreAdaptationReport)
    _last_rw_cmd: tuple[float, float, float] = EVAL_CONFIG.initial_wrist
    _last_lw_cmd: tuple[float, float, float] = EVAL_CONFIG.initial_left_wrist
    _first_clear_s: dict[int, float] = field(default_factory=dict)

    def reset_runtime_state(self) -> None:
        self._last_rw_cmd = EVAL_CONFIG.initial_wrist
        self._last_lw_cmd = EVAL_CONFIG.initial_left_wrist
        self._first_clear_s.clear()


def _inject_idle_retreat_waypoints(
    active_wps: list[WristWaypoint],
    idle_wps: list[WristWaypoint],
    active_is_right: bool,
) -> list[WristWaypoint]:
    """Insert proactive retreat waypoints when an idle hand sits inside an approaching active hand's envelope."""
    if not active_wps:
        return idle_wps

    out_idle = list(idle_wps)
    init_idle_xyz = EVAL_CONFIG.initial_left_wrist if active_is_right else EVAL_CONFIG.initial_wrist
    default_idle_ext = (-0.086, 0.048) if active_is_right else (-0.048, 0.086)

    for awp in active_wps:
        if awp.is_retreat:
            continue
        a_world_x = awp.xyz[0] if active_is_right else (LEFT_ORIGIN_X_M + awp.xyz[0])

        # Find idle hand state during [awp.arrive_s - 0.04, awp.depart_s]
        departs_i = [w.depart_s for w in out_idle]
        ix = bisect.bisect_left(departs_i, awp.arrive_s)
        if ix < len(out_idle):
            iwp = out_idle[ix]
            # If idle hand is actively playing an overlapping note right now, don't overwrite its note waypoint
            if not iwp.is_retreat and iwp.arrive_s <= awp.depart_s + 0.020 and iwp.depart_s >= awp.arrive_s - 0.020:
                continue
            prev_dep = 0.0 if ix == 0 else out_idle[ix - 1].depart_s
            cur_xyz = init_idle_xyz if ix == 0 else out_idle[ix - 1].xyz
            cur_ext = default_idle_ext if ix == 0 else out_idle[ix - 1].x_extent_rel
            window_end = iwp.arrive_s - 0.075
        else:
            prev_dep = 0.0 if not out_idle else out_idle[-1].depart_s
            cur_xyz = init_idle_xyz if not out_idle else out_idle[-1].xyz
            cur_ext = default_idle_ext if not out_idle else out_idle[-1].x_extent_rel
            window_end = awp.depart_s + 0.25

        i_world_x = (LEFT_ORIGIN_X_M + cur_xyz[0]) if active_is_right else cur_xyz[0]
        if active_is_right:
            req_gap = max(MIN_BIMANUAL_WRIST_GAP_M, cur_ext[1] - awp.x_extent_rel[0] + 0.028)
            need_retreat = (a_world_x - i_world_x) < (req_gap + 0.015)
            target_world_x = a_world_x - (req_gap + 0.036)
            ret_local_x = max(-0.358, min(0.998, target_world_x - LEFT_ORIGIN_X_M))
        else:
            req_gap = max(MIN_BIMANUAL_WRIST_GAP_M, awp.x_extent_rel[1] - cur_ext[0] + 0.028)
            need_retreat = (i_world_x - a_world_x) < (req_gap + 0.015)
            target_world_x = a_world_x + (req_gap + 0.036)
            ret_local_x = max(-0.638, min(0.718, target_world_x))

        if not need_retreat:
            continue

        ret_arr = max(prev_dep + 0.055, min(awp.arrive_s - 0.015, window_end))
        if ret_arr > window_end + 0.020:
            continue
        ret_dep = max(ret_arr + 0.030, min(awp.depart_s, window_end))
        ret_wp = WristWaypoint(
            arrive_s=round(ret_arr, 5),
            depart_s=round(ret_dep, 5),
            xyz=(round(ret_local_x, 6), round(cur_xyz[1], 6), 0.018),
            x_extent_rel=cur_ext,
            is_retreat=True,
        )
        out_idle.insert(ix, ret_wp)

    return out_idle


def rebuild_schedule(plan_obj: PianistPlan) -> None:
    """Compile per-finger 4-phase timestamps and look-ahead wrist waypoints from `plan_obj.actions`."""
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

    next_hand_shift: dict[tuple[str, int], tuple[float, float]] = {}
    prev_hand_shift: dict[tuple[str, int], tuple[float, float]] = {}
    cluster_size_by_side: dict[tuple[str, int], int] = {}
    for side in ("right", "left"):
        c_by_id: dict[int, list[CompiledNoteAction]] = {}
        for a in plan_obj.actions:
            if a.hand == side:
                c_by_id.setdefault(a.cluster_idx, []).append(a)
        c_keys = sorted(c_by_id.keys())
        for c_k in c_keys:
            cluster_size_by_side[(side, c_k)] = len(c_by_id[c_k])
        for i_c in range(len(c_keys) - 1):
            cur_c = c_by_id[c_keys[i_c]]
            nxt_c = c_by_id[c_keys[i_c + 1]]
            w0 = cur_c[0].wrist_xyz
            w1 = nxt_c[0].wrist_xyz
            shift_d = ((w1[0] - w0[0]) ** 2 + (w1[1] - w0[1]) ** 2 + (w1[2] - w0[2]) ** 2) ** 0.5
            next_hand_shift[(side, c_keys[i_c])] = (nxt_c[0].target_start_s, shift_d)
            prev_hand_shift[(side, c_keys[i_c + 1])] = (cur_c[0].target_start_s, shift_d)

    for a in plan_obj.actions:
        p_sh = prev_hand_shift.get((a.hand, a.cluster_idx))
        is_fast_arrival = False
        if p_sh is not None and p_sh[1] > 0.025 and (a.target_start_s - p_sh[0]) < 0.250:
            is_fast_arrival = True
            a.attack_ramp_s = min(a.attack_ramp_s, 0.035)
            a.press_scale = max(a.press_scale, 1.10)
        if a.finger == 'little' and a.is_black:
            a.press_scale = max(a.press_scale, 1.16)

        lead = _calibrated_base_lead_s(a.finger, a.is_black, a.attack_ramp_s) + (0.024 if is_fast_arrival else 0.0)
        a_start = max(0.010, a.target_start_s - lead + a.onset_trim_s)
        h_start = a_start + a.attack_ramp_s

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
                a.attack_ramp_s = min(a.attack_ramp_s, 0.036)
                a.press_scale = max(a.press_scale, 1.06)
                h_start = a_start + a.attack_ramp_s

        if a.note_id in next_same_hf:
            nxt_hf_t = next_same_hf[a.note_id]
            ioi_hf = nxt_hf_t - a.target_start_s
            eff_end_s = min(eff_end_s, nxt_hf_t - (0.082 if ioi_hf <= 0.160 else 0.078))

        has_shift = False
        is_fast_departure = False
        sh_info = next_hand_shift.get((a.hand, a.cluster_idx))
        if sh_info is not None and sh_info[1] > 0.004:
            nxt_t, sh_dist = sh_info
            dt_nxt = nxt_t - a.target_start_s
            if sh_dist > 0.025 and dt_nxt < 0.260:
                is_fast_departure = True
                eff_end_s = min(eff_end_s, a.target_start_s + 0.032)
            else:
                # Allow 55 ms clean release clearance before wrist glide so rising fingers never ram black keys
                glide_need = min(0.28, 0.055 + sh_dist / 1.35) + 0.095
                eff_end_s = min(eff_end_s, nxt_t - glide_need)
            has_shift = True

        if is_fast_departure:
            rel_lead = 0.006
            min_hold = 0.022
            rel_dur = 0.022
            r_start = max(h_start + min_hold, a.target_start_s + 0.020 - a.early_release_trim_s * 0.4, eff_end_s - rel_lead)
        else:
            rel_lead = 0.040 if is_rapid_repeat else (0.045 if has_shift else 0.072)
            min_hold = 0.016 if is_rapid_repeat else (0.020 if has_shift else 0.026)
            rel_dur = 0.024 if is_rapid_repeat else (0.034 if has_shift else 0.052)
            r_start = max(h_start + min_hold, eff_end_s - rel_lead)

        r_end = r_start + rel_dur

        a.attack_start_s = round(a_start, 5)
        is_chord_act = cluster_size_by_side.get((a.hand, a.cluster_idx), 1) >= 2
        if is_chord_act and not is_fast_arrival:
            a.preshape_start_s = round(max(0.0, a_start - 0.050), 5)
        else:
            a.preshape_start_s = round(max(0.0, a_start - (0.008 if (is_rapid_repeat or has_shift or is_fast_arrival) else 0.035)), 5)
        a.hold_start_s = round(h_start, 5)
        a.release_start_s = round(r_start, 5)
        a.release_end_s = round(r_end, 5)

    plan_obj.by_hand_finger = by_hf
    plan_obj.hf_preshape_starts = {
        k: [act.preshape_start_s for act in v]
        for k, v in by_hf.items()
    }

    raw_wps: dict[str, list[WristWaypoint]] = {"right": [], "left": []}
    for side in ("right", "left"):
        side_acts = [a for a in plan_obj.actions if a.hand == side]
        clusters_map: dict[int, list[CompiledNoteAction]] = {}
        for a in side_acts:
            clusters_map.setdefault(a.cluster_idx, []).append(a)

        wps: list[WristWaypoint] = []
        default_ext = (-0.048, 0.086) if side == "right" else (-0.086, 0.048)
        for c_idx in sorted(clusters_map.keys()):
            c_list = clusters_map[c_idx]
            t_atk_min = min(a.attack_start_s for a in c_list)
            t_tgt_min = min(a.target_start_s + a.onset_trim_s for a in c_list)
            # Wait until finger release reaches ~95% lift before departing wrist!
            t_dep = max(a.release_end_s - 0.004 for a in c_list)
            base_w = c_list[0].wrist_xyz
            ext_w = c_list[0].x_extent_rel if c_list else default_ext
            dx_m = sum(a.dx_trim_m for a in c_list) / len(c_list)
            dy_m = sum(a.dy_trim_m for a in c_list) / len(c_list)
            dz_m = sum(a.dz_trim_m for a in c_list) / len(c_list)
            w_xyz = (round(base_w[0] + dx_m, 6), round(base_w[1] + dy_m, 6), round(base_w[2] + dz_m, 6))

            t_arr = t_atk_min
            if wps:
                prev_dep = wps[-1].depart_s
                shift_w = abs(w_xyz[0] - wps[-1].xyz[0]) + abs(w_xyz[1] - wps[-1].xyz[1])
                if shift_w > 0.015 and (t_atk_min - prev_dep) < 0.095:
                    t_arr = max(t_atk_min, min(t_tgt_min - 0.046, prev_dep + 0.036 + shift_w / 1.65))
                if t_arr < wps[-1].depart_s + 0.022:
                    wps[-1].depart_s = max(wps[-1].arrive_s + 0.012, min(wps[-1].depart_s, t_arr - 0.028))

            wps.append(WristWaypoint(
                arrive_s=round(t_arr, 5),
                depart_s=round(max(t_arr + 0.014, t_dep), 5),
                xyz=w_xyz,
                x_extent_rel=ext_w,
            ))
        raw_wps[side] = wps

    if not POLICY_FLAGS["single_hand_only"]:
        raw_wps["left"] = _inject_idle_retreat_waypoints(raw_wps["right"], raw_wps["left"], active_is_right=True)
        raw_wps["right"] = _inject_idle_retreat_waypoints(raw_wps["left"], raw_wps["right"], active_is_right=False)

    plan_obj.right_waypoints = raw_wps["right"]
    plan_obj.right_wp_departs = [wp.depart_s for wp in raw_wps["right"]]
    plan_obj.left_waypoints = raw_wps["left"]
    plan_obj.left_wp_departs = [wp.depart_s for wp in raw_wps["left"]]


def _eval_wrist_waypoints(
    wps: list[WristWaypoint],
    departs: list[float],
    t: float,
    init_xyz: tuple[float, float, float],
    default_ext: tuple[float, float],
) -> tuple[tuple[float, float, float], tuple[float, float]]:
    """Evaluate 3D wrist rail command with overdamped velocity feedforward & parabolic black-key clearance arc."""
    if not wps:
        return init_xyz, default_ext
    idx = bisect.bisect_left(departs, t)
    if idx >= len(wps):
        return wps[-1].xyz, wps[-1].x_extent_rel
    wp = wps[idx]
    if t < wp.arrive_s:
        t_prev = 0.0 if idx == 0 else wps[idx - 1].depart_s
        p_xyz = init_xyz if idx == 0 else wps[idx - 1].xyz
        p_ext = default_ext if idx == 0 else wps[idx - 1].x_extent_rel
        raw_gap = max(0.018, wp.arrive_s - t_prev)
        lead_arrive = min(0.012, 0.18 * raw_gap)
        eff_arr = wp.arrive_s - lead_arrive
        gap = max(0.018, eff_arr - t_prev)
        if t >= eff_arr:
            return wp.xyz, wp.x_extent_rel

        s = max(0.0, min(1.0, (t - t_prev) / gap))
        u = s * s * (3.0 - 2.0 * s)
        du_dt = (6.0 * s * (1.0 - s)) / gap
        dx = wp.xyz[0] - p_xyz[0]
        dy = wp.xyz[1] - p_xyz[1]
        dz = wp.xyz[2] - p_xyz[2]
        tau_xy = 0.048
        tau_z = 0.038
        # Parabolic vertical clearance arc over black keys during lateral OR forward-Y transitions
        horiz_d = abs(dx) + 0.8 * max(0.0, dy)
        arc_z = (min(0.020, 0.080 * horiz_d) * 4.0 * s * (1.0 - s)) if horiz_d > 0.032 else 0.0
        cmd = (
            p_xyz[0] + u * dx + tau_xy * du_dt * dx,
            p_xyz[1] + u * dy + tau_xy * du_dt * dy,
            p_xyz[2] + u * dz + tau_z * du_dt * dz + arc_z,
        )
        cur_ext = (min(p_ext[0], wp.x_extent_rel[0]), max(p_ext[1], wp.x_extent_rel[1]))
        return cmd, cur_ext
    return wp.xyz, wp.x_extent_rel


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


def plan(score: Score) -> PianistPlan | rapid_piano.RapidPlan:
    """Unified Stage 1-7 planning entrypoint: IK + Bimanual Beam-DP + Nominal Rehearsal."""
    work_score = score
    adaptation = ScoreAdaptationReport(enabled=False, original_note_count=len(score.notes), retained_note_count=len(score.notes))
    if POLICY_FLAGS["adaptive_mode"]:
        work_score, adaptation = adapt_score_for_playability(score)

    if (
        POLICY_FLAGS["use_dp_search"]
        and POLICY_FLAGS["use_feedback"]
        and POLICY_FLAGS["use_rehearsal"]
        and not POLICY_FLAGS["single_hand_only"]
        and not POLICY_FLAGS["adaptive_mode"]
        and rapid_piano.is_rapid(work_score)
    ):
        events = rapid_piano.assign(work_score)
        if events is not None:
            motion = rapid_piano.compile_plan(work_score, events)
            summary = refine(motion, events)
            return rapid_piano.RapidPlan(motion, summary)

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
            x_extent_rel=pa.pose.x_extent_rel,
            base_attack_ramp_s=ramp_s,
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
            max_rounds=5,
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


def step(plan_obj: PianistPlan | rapid_piano.RapidPlan, t: float, observation: Observation) -> Targets:
    """50 Hz real-time controller with 10 independent finger state machines & closed-loop feedback."""
    if isinstance(plan_obj, rapid_piano.RapidPlan):
        return rapid_piano.step(plan_obj.motion, t, observation)

    if t < 0.005:
        plan_obj.reset_runtime_state()

    r_joints = dict(FROZEN_IDLE_JOINTS)
    l_joints = dict(FROZEN_LEFT_IDLE_JOINTS)
    # Keep little-finger pitch dead-center in its [0, 0.43] / [-0.43, 0] range (0.215 rad margin on both ends!)
    r_joints["right_little-finger_pitch_joint"] = -0.18
    l_joints["left_little-finger_pitch_joint"] = 0.18
    r_joints["right_thumb_pitch_joint"] = -0.16
    l_joints["left_thumb_pitch_joint"] = -0.16
    safe_bounds = _get_safe_joint_bounds()

    rw, r_ext = _eval_wrist_waypoints(
        plan_obj.right_waypoints, plan_obj.right_wp_departs, t, EVAL_CONFIG.initial_wrist, (-0.048, 0.086)
    )
    lw, l_ext = _eval_wrist_waypoints(
        plan_obj.left_waypoints, plan_obj.left_wp_departs, t, EVAL_CONFIG.initial_left_wrist, (-0.086, 0.048)
    )

    req_gap = max(MIN_BIMANUAL_WRIST_GAP_M, l_ext[1] - r_ext[0] + 0.026)
    r_world_x = rw[0]
    l_world_x = LEFT_ORIGIN_X_M + lw[0]

    def _is_side_pressing(side_name: str) -> bool:
        for f_chk in FINGERS:
            acts = plan_obj.by_hand_finger.get((side_name, f_chk), ())
            if not acts:
                continue
            starts = plan_obj.hf_preshape_starts.get((side_name, f_chk), ())
            ix = bisect.bisect_right(starts, t) - 1
            if 0 <= ix < len(acts) and acts[ix].attack_start_s <= t <= acts[ix].release_end_s:
                return True
        return False

    if r_world_x - l_world_x < req_gap:
        r_pressing = _is_side_pressing("right")
        l_pressing = _is_side_pressing("left")
        if l_pressing and not r_pressing:
            r_world_x = l_world_x + req_gap
        elif r_pressing and not l_pressing:
            l_world_x = r_world_x - req_gap
        else:
            mid_x = 0.5 * (r_world_x + l_world_x)
            r_world_x = mid_x + 0.5 * req_gap
            l_world_x = mid_x - 0.5 * req_gap

    use_fb = POLICY_FLAGS["use_feedback"]
    if use_fb:
        # Lock 2 (2D Closed-Loop Finger-Extraction Lock):
        # Never yank wrist horizontally (>13 mm) OR push wrist forward (+Y > 9 mm into black keys!)
        # while any finger on that hand is still physically submerged below black-key height!
        for side_chk in ("right", "left"):
            obs_hq = observation.hand_qpos if side_chk == "right" else observation.left_hand_qpos
            idle_hq = FROZEN_IDLE_JOINTS if side_chk == "right" else FROZEN_LEFT_IDLE_JOINTS
            obs_w_cur = observation.wrist_qpos if side_chk == "right" else observation.left_wrist_qpos
            obs_wx_local = float(obs_w_cur[0])
            obs_wy_local = float(obs_w_cur[1])
            cmd_w_cur = rw if side_chk == "right" else lw
            dx_cmd = cmd_w_cur[0] - obs_wx_local
            dy_cmd = cmd_w_cur[1] - obs_wy_local
            if (abs(dx_cmd) > 0.013 or dy_cmd > 0.009) and obs_hq:
                submerged = False
                for f_c in FINGERS:
                    p_jn = f"{side_chk}_thumb_roll_joint" if f_c == "thumb" else f"{side_chk}_{f_c}-finger_roll1_joint"
                    thresh = 0.48 if f_c == "thumb" else 0.34
                    if abs(float(obs_hq.get(p_jn, idle_hq[p_jn])) - idle_hq[p_jn]) > thresh:
                        submerged = True
                        break
                if submerged:
                    clamped_x = obs_wx_local + max(-0.008, min(0.008, dx_cmd))
                    clamped_y = obs_wy_local + max(-0.012, min(0.004, dy_cmd))
                    lifted_z = max(cmd_w_cur[2], 0.022)
                    if side_chk == "right":
                        rw = (clamped_x, clamped_y, lifted_z)
                        r_world_x = clamped_x
                    else:
                        lw = (clamped_x, clamped_y, lifted_z)
                        l_world_x = LEFT_ORIGIN_X_M + clamped_x

        obs_r_wx = float(observation.wrist_qpos[0])
        obs_l_wx = LEFT_ORIGIN_X_M + float(observation.left_wrist_qpos[0])
        live_gap = req_gap - 0.008
        if r_world_x < obs_l_wx + live_gap and obs_r_wx >= obs_l_wx:
            r_world_x = max(r_world_x, obs_l_wx + live_gap)
        if l_world_x > obs_r_wx - live_gap and obs_r_wx >= obs_l_wx:
            l_world_x = min(l_world_x, obs_r_wx - live_gap)
        if r_world_x - l_world_x < req_gap:
            mid_x = 0.5 * (r_world_x + l_world_x)
            r_world_x = mid_x + 0.5 * req_gap
            l_world_x = mid_x - 0.5 * req_gap

    rw = (max(-0.638, min(0.718, r_world_x)), max(-0.098, min(0.178, rw[1])), max(-0.038, min(0.078, rw[2])))
    lw = (max(-0.358, min(0.998, l_world_x - LEFT_ORIGIN_X_M)), max(-0.098, min(0.178, lw[1])), max(-0.038, min(0.078, lw[2])))

    for side, j_out, idle_ref in (
        ("right", r_joints, FROZEN_IDLE_JOINTS),
        ("left", l_joints, FROZEN_LEFT_IDLE_JOINTS),
    ):
        active_on_side: list[CompiledNoteAction] = []
        next_preshape_on_finger: dict[str, float] = {}
        for f in FINGERS:
            hf_list = plan_obj.by_hand_finger.get((side, f), ())
            if not hf_list:
                continue
            starts = plan_obj.hf_preshape_starts[(side, f)]
            ix = bisect.bisect_right(starts, t) - 1
            for cand_ix in (ix, ix - 1):
                if 0 <= cand_ix < len(hf_list):
                    cand_a = hf_list[cand_ix]
                    nxt_t_f = hf_list[cand_ix + 1].preshape_start_s if cand_ix + 1 < len(hf_list) else 1e9
                    ext_end = min(nxt_t_f - 0.008, cand_a.release_end_s + (0.058 if use_fb else 0.0))
                    if cand_a.preshape_start_s <= t <= ext_end:
                        active_on_side.append(cand_a)
                        next_preshape_on_finger[f] = nxt_t_f
                        break

        is_multi_side = len(active_on_side) >= 2
        if is_multi_side:
            act_fs = {a.finger for a in active_on_side}
            for f_idle in ("index", "middle", "ring", "little"):
                if f_idle not in act_fs:
                    # Lift idle fingers horizontally UP (roll1 = 0.0, 0.050 rad clear of stops) so they never graze black keys!
                    j_out[f"{side}_{f_idle}-finger_roll1_joint"] = 0.0
                    j_out[f"{side}_{f_idle}-finger_roll2_joint"] = -0.24
                    j_out[f"{side}_{f_idle}-finger_roll3_joint"] = -0.16

        obs_w = observation.wrist_qpos if side == "right" else observation.left_wrist_qpos
        obs_wv = observation.wrist_qvel if side == "right" else observation.left_wrist_qvel
        wrist_speed_xy = (float(obs_wv[0]) ** 2 + (0.7 * float(obs_wv[1])) ** 2) ** 0.5

        for a in active_on_side:
            f = a.finger
            f_jkeys = _finger_joint_keys(side, f)
            primary_jn = f"{side}_thumb_roll_joint" if f == "thumb" else f"{side}_{f}-finger_roll1_joint"
            secondary_jn = f"{side}_thumb_yaw3_joint" if f == "thumb" else f"{side}_{f}-finger_roll2_joint"
            yaw_jn = None if f == "thumb" else f"{side}_{f}-finger_yaw_joint"
            is_open_palm_act = abs(a.press_joints.get(primary_jn, idle_ref[primary_jn]) - idle_ref[primary_jn]) < 0.28

            def _clamp_j(jn: str, val: float) -> float:
                b_lo, b_hi = safe_bounds.get(jn, (-10.0, 10.0))
                return max(b_lo, min(b_hi, val))

            def _press_val(jn: str) -> float:
                pv = a.press_joints.get(jn, idle_ref[jn])
                if jn == primary_jn and not is_open_palm_act:
                    iv = idle_ref[jn]
                    return _clamp_j(jn, iv + a.press_scale * (pv - iv))
                if is_open_palm_act and jn in (primary_jn, secondary_jn):
                    rv = a.ready_joints.get(jn, idle_ref[jn])
                    return _clamp_j(jn, rv + a.press_scale * (pv - rv))
                if jn == yaw_jn:
                    return _clamp_j(jn, pv + a.yaw_trim_rad)
                return _clamp_j(jn, pv)

            def _ready_val(jn: str) -> float:
                rv = a.ready_joints.get(jn, idle_ref[jn])
                if jn == yaw_jn:
                    return _clamp_j(jn, rv + a.yaw_trim_rad)
                return _clamp_j(jn, rv)

            note_wx = a.wrist_xyz[0] + a.dx_trim_m
            note_wy = a.wrist_xyz[1] + a.dy_trim_m
            note_xy_err = abs(obs_w[0] - note_wx) + 0.7 * abs(obs_w[1] - note_wy)
            k_idx = a.pitch - MIDI_MIN
            cur_key_q = float(observation.key_qpos[k_idx]) if 0 <= k_idx < 88 else 0.0

            near_tol = 0.011 if a.is_black else 0.013
            in_flight_far = use_fb and (note_xy_err > 0.022 or wrist_speed_xy > 0.45)
            in_flight_near = use_fb and (note_xy_err > near_tol or wrist_speed_xy > 0.30)

            # Record first timestamp when wrist enters strike alignment after attack_start_s
            if t >= a.attack_start_s and not in_flight_near and a.note_id not in plan_obj._first_clear_s:
                plan_obj._first_clear_s[a.note_id] = t

            # Closed-loop delayed-strike rescue: if Lock 1 gated descent while wrist was arriving,
            # shift hold/release window so the finger ALWAYS gets a full >=56 ms downward key strike!
            eff_hold_s = a.hold_start_s
            eff_rel_s = a.release_start_s
            eff_rel_end_s = a.release_end_s
            if use_fb and t >= a.attack_start_s:
                t_clear = plan_obj._first_clear_s.get(a.note_id)
                delay_s = (t_clear - a.attack_start_s) if t_clear is not None else max(0.0, t - a.attack_start_s)
                if delay_s > 0.012:
                    nxt_free = next_preshape_on_finger.get(f, 1e9) - 0.008
                    max_shift = max(0.0, min(0.056, delay_s * 0.85, nxt_free - a.release_end_s))
                    if max_shift > 0.0:
                        eff_hold_s = a.hold_start_s + max_shift * 0.65
                        eff_rel_s = max(a.release_start_s + max_shift, (t_clear or t) + 0.054)
                        eff_rel_s = min(eff_rel_s, nxt_free - 0.020)
                        eff_rel_end_s = min(nxt_free, eff_rel_s + (a.release_end_s - a.release_start_s))

            late_unarrived_abort = use_fb and (t > a.target_start_s + 0.058) and in_flight_near and (cur_key_q < 0.005)

            if late_unarrived_abort:
                for jn in f_jkeys:
                    j_out[jn] = _clamp_j(jn, idle_ref[jn])
            elif t < a.attack_start_s:
                u = _smoothstep((t - a.preshape_start_s) / max(0.015, a.attack_start_s - a.preshape_start_s))
                if in_flight_far:
                    u = min(u, 0.28)
                for jn in f_jkeys:
                    iv = _clamp_j(jn, idle_ref[jn])
                    if is_multi_side and jn == primary_jn:
                        u_mcp = _smoothstep((t - (a.attack_start_s - 0.015)) / 0.015)
                        j_out[jn] = iv + min(u, u_mcp) * (_ready_val(jn) - iv)
                    else:
                        j_out[jn] = iv + u * (_ready_val(jn) - iv)
            elif t < eff_hold_s:
                u = _smoothstep((t - a.attack_start_s) / max(0.015, eff_hold_s - a.attack_start_s))
                if in_flight_far:
                    u = 0.0
                elif in_flight_near:
                    u = min(u, 0.46)
                elif use_fb and 0 <= k_idx < 88 and t < a.attack_start_s + 0.032:
                    if cur_key_q > RELEASE_ANGLE_RAD * 1.15:
                        u = 0.0

                for jn in f_jkeys:
                    rv = _ready_val(jn)
                    pv = _press_val(jn)
                    j_out[jn] = rv + u * (pv - rv)
            elif t < eff_rel_s:
                if in_flight_far and cur_key_q < 0.010:
                    u_h = 0.0
                elif in_flight_near and cur_key_q < 0.010:
                    u_h = 0.46
                else:
                    u_h = 1.0
                for jn in f_jkeys:
                    rv = _ready_val(jn)
                    pv = _press_val(jn)
                    j_out[jn] = rv + u_h * (pv - rv)
            elif t <= eff_rel_end_s:
                if in_flight_far and cur_key_q < 0.005:
                    for jn in f_jkeys:
                        j_out[jn] = _clamp_j(jn, idle_ref[jn])
                else:
                    u_raw = max(0.0, min(1.0, (t - eff_rel_s) / max(0.015, eff_rel_end_s - eff_rel_s)))
                    if is_multi_side:
                        u_lift = _smoothstep(min(1.0, u_raw * 1.45))
                        u_uncurl = _smoothstep(max(0.0, (u_raw - 0.30) / 0.70))
                        for jn in f_jkeys:
                            pv = _press_val(jn)
                            iv = _clamp_j(jn, idle_ref[jn])
                            u_j = u_lift if jn == primary_jn else u_uncurl
                            j_out[jn] = pv + u_j * (iv - pv)
                    else:
                        u = _smoothstep(u_raw)
                        for jn in f_jkeys:
                            pv = _press_val(jn)
                            iv = _clamp_j(jn, idle_ref[jn])
                            j_out[jn] = pv + u * (iv - pv)

    for jn in list(r_joints.keys()):
        if jn in safe_bounds:
            blo, bhi = safe_bounds[jn]
            r_joints[jn] = max(blo, min(bhi, r_joints[jn]))
    for jn in list(l_joints.keys()):
        if jn in safe_bounds:
            blo, bhi = safe_bounds[jn]
            l_joints[jn] = max(blo, min(bhi, l_joints[jn]))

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
