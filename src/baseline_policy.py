"""Stage 1 reference heuristic policy implementing the unified `plan` / `step` protocol.

Zero neural networks, zero song-specific hardcoding:
  - Uses periodic 88-key geometry (`WHITE_PITCH = 23.5 mm`) and calibrated single-hand
    pad offsets to play white and black keys across A0..C8.
  - Supports multi-finger look-ahead wrist positioning, velocity-scaled press depth,
    and simultaneous chord strikes within a hand span.
"""

from __future__ import annotations

from dataclasses import dataclass

from physics import KEY_INFO, MIDI_MAX, MIDI_MIN, MIDI_TO_KEY, RELEASE_ANGLE_RAD
from protocol import FROZEN_IDLE_JOINTS, Note, Observation, Score, Targets

FINGERS = ("thumb", "index", "middle", "ring", "little")

READY_POSE: dict[str, dict[str, float]] = {
    "thumb": {"right_thumb_roll_joint": -0.68},
    "index": {"right_index-finger_roll1_joint": 0.24},
    "middle": {"right_middle-finger_roll1_joint": 0.24},
    "ring": {"right_ring-finger_roll1_joint": 0.24},
    "little": {"right_little-finger_roll1_joint": -0.24},
}

# Nominal press angles calibrated under Unitree SysID v2 Stribeck dynamic friction
PRESS_POSE_WHITE: dict[str, dict[str, float]] = {
    "thumb": {"right_thumb_roll_joint": -1.16},
    "index": {"right_index-finger_roll1_joint": 0.68},
    "middle": {"right_middle-finger_roll1_joint": 0.68},
    "ring": {"right_ring-finger_roll1_joint": 0.68},
    "little": {"right_little-finger_roll1_joint": -0.68},
}

PRESS_POSE_BLACK: dict[str, dict[str, float]] = {
    "thumb": {"right_thumb_roll_joint": -1.18},
    "index": {"right_index-finger_roll1_joint": 0.66},
    "middle": {"right_middle-finger_roll1_joint": 0.66},
    "ring": {"right_ring-finger_roll1_joint": 0.66},
    "little": {"right_little-finger_roll1_joint": -0.66},
}

PRESSED_PAD_XY: dict[str, tuple[float, float]] = {
    "thumb": (-0.0313, -0.0722),
    "index": (0.0025, 0.0058),
    "middle": (0.0272, 0.0189),
    "ring": (0.0520, 0.0102),
    "little": (0.0769, -0.0046),
}


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _wrist_for_key_finger(key_name: str, finger: str) -> tuple[float, float, float]:
    _, kx, is_black = KEY_INFO[key_name]
    pad_x, pad_y = PRESSED_PAD_XY[finger]
    target_y = 0.076 if is_black else (0.016 if finger == "thumb" else 0.018)
    wx = max(-0.60, min(0.72, kx - pad_x))
    wy = max(-0.10, min(0.18, target_y - pad_y))
    # Black key top sits +12 mm above white key top; 12 mm wrist_z keeps pad poised cleanly
    wz = 0.012 if is_black else (0.005 if finger == "thumb" else 0.003)
    return wx, wy, wz


@dataclass(frozen=True)
class ScheduledAction:
    note_id: int
    pitch: int
    key_name: str
    is_black: bool
    finger: str
    velocity: int
    wrist_xyz: tuple[float, float, float]
    attack_start: float
    hold_start: float
    release_start: float
    release_end: float


@dataclass
class BaselinePlan:
    actions: list[ScheduledAction]
    wrist_waypoints: list[tuple[float, float, tuple[float, float, float]]]  # (t_arrive, t_hold_until, xyz)


def _assign_fingers_heuristic(notes: tuple[Note, ...]) -> list[tuple[Note, str, tuple[float, float, float]]]:
    """Simple Stage 1 moving-window finger assignment across 88 keys (upgraded to DP+IK in Stage 2)."""
    playable = [n for n in notes if MIDI_MIN <= n.pitch <= MIDI_MAX]
    if not playable:
        return []

    # Group simultaneous onset clusters (within 15 ms)
    clusters: list[list[Note]] = []
    for n in playable:
        if clusters and abs(n.start_s - clusters[-1][0].start_s) <= 0.015:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    assigned: list[tuple[Note, str, tuple[float, float, float]]] = []
    anchor_wx = 0.0  # Starts near Middle C
    prev_pitch: int | None = None
    prev_finger_idx: int = 2

    # Initialize anchor_wx to center the opening phrase if single-position 5-finger span fits
    opening_pitches = [n.pitch for c in clusters[:8] for n in c]
    if opening_pitches:
        xs = [KEY_INFO[MIDI_TO_KEY[p]][1] for p in opening_pitches]
        if max(xs) - min(xs) <= 0.100:
            # Fits inside one 5-finger hand position (thumb on min_x)
            anchor_wx = min(xs) - PRESSED_PAD_XY["thumb"][0]

    for cluster in clusters:
        cluster_sorted = sorted(cluster, key=lambda x: x.pitch)
        if len(cluster_sorted) == 1:
            n = cluster_sorted[0]
            kname = MIDI_TO_KEY[n.pitch]
            _, kx, is_black = KEY_INFO[kname]

            # Score each finger by proximity to current anchor_wx + black-key preference
            best_f = "middle"
            best_cost = float("inf")
            for fi, f in enumerate(FINGERS):
                wx_need = kx - PRESSED_PAD_XY[f][0]
                if wx_need < -0.60 or wx_need > 0.72:
                    continue
                shift = abs(wx_need - anchor_wx)
                cost = shift * 18.0
                if is_black and f in ("thumb", "little"):
                    cost += 0.45
                # Encourage same finger on repeated pitch when interval >= 0.22s, or neighbor finger on fast repeat
                if prev_pitch == n.pitch:
                    if fi == prev_finger_idx:
                        cost -= 0.08
                elif prev_pitch is not None:
                    dp = n.pitch - prev_pitch
                    df = fi - prev_finger_idx
                    if (dp > 0 and df <= 0) or (dp < 0 and df >= 0):
                        cost += 0.06
                if cost < best_cost:
                    best_cost = cost
                    best_f = f

            w_xyz = _wrist_for_key_finger(kname, best_f)
            anchor_wx = w_xyz[0]
            prev_pitch = n.pitch
            prev_finger_idx = FINGERS.index(best_f)
            assigned.append((n, best_f, w_xyz))
        else:
            # Multi-note chord: use robot-calibrated front-apron fingers 2-3-4-5 first (avoiding thumb -75mm Y offset)
            selected = cluster_sorted[:5]
            m = len(selected)
            if m == 2:
                span = KEY_INFO[MIDI_TO_KEY[selected[1].pitch]][1] - KEY_INFO[MIDI_TO_KEY[selected[0].pitch]][1]
                f_pair = ("index", "little") if span > 0.055 else (("index", "ring") if span > 0.032 else ("index", "middle"))
                f_list = list(f_pair)
            elif m == 3:
                f_list = ["index", "middle", "little"]
            elif m == 4:
                f_list = ["index", "middle", "ring", "little"]
            else:
                f_list = list(FINGERS)

            has_black = any(KEY_INFO[MIDI_TO_KEY[n.pitch]][2] for n in selected)
            has_white = any(not KEY_INFO[MIDI_TO_KEY[n.pitch]][2] for n in selected)
            wxs = [KEY_INFO[MIDI_TO_KEY[n.pitch]][1] - PRESSED_PAD_XY[f][0] for n, f in zip(selected, f_list)]
            shared_wx = max(-0.60, min(0.72, sum(wxs) / m))
            if has_black and has_white and "thumb" not in f_list:
                shared_wy = 0.036
                shared_wz = 0.006
            elif has_black:
                shared_wy = sum(_wrist_for_key_finger(MIDI_TO_KEY[n.pitch], f)[1] for n, f in zip(selected, f_list)) / m
                shared_wz = 0.012
            else:
                shared_wy = 0.002
                shared_wz = 0.003
            shared_xyz = (shared_wx, shared_wy, shared_wz)
            anchor_wx = shared_wx
            for n, f in zip(selected, f_list):
                assigned.append((n, f, shared_xyz))
            prev_pitch = selected[-1].pitch
            prev_finger_idx = FINGERS.index(f_list[-1])

    return assigned


def plan(score: Score) -> BaselinePlan:
    assigned = _assign_fingers_heuristic(score.notes)
    actions: list[ScheduledAction] = []
    waypoints: list[tuple[float, float, tuple[float, float, float]]] = []

    phase_advance_white_s = 0.125
    phase_advance_black_s = 0.095
    thumb_trim_s = -0.025
    attack_lead_s = 0.055

    # Group next onset on same pitch to bound release time for clean key rebound
    next_onset_by_id: dict[int, float] = {}
    by_pitch: dict[int, list[Note]] = {}
    for n, _, _ in assigned:
        by_pitch.setdefault(n.pitch, []).append(n)
    for p_notes in by_pitch.values():
        for i in range(len(p_notes) - 1):
            next_onset_by_id[p_notes[i].id] = p_notes[i + 1].start_s

    for n, finger, w_xyz in assigned:
        kname = MIDI_TO_KEY[n.pitch]
        _, _, is_black = KEY_INFO[kname]
        base_lead = phase_advance_black_s if is_black else phase_advance_white_s
        lead = base_lead + (thumb_trim_s if finger == "thumb" and not is_black else 0.0)
        t0 = n.start_s - lead
        a_start = max(0.0, t0 - attack_lead_s)
        h_start = t0 + 0.020

        dur = max(0.080, n.duration_s)
        if n.id in next_onset_by_id:
            dur = min(dur, max(0.070, next_onset_by_id[n.id] - n.start_s))

        r_start = min(t0 + 0.62 * dur, t0 + dur - 0.135)
        r_start = max(h_start + 0.032, r_start)
        r_end = min(t0 + dur - 0.065, r_start + 0.060)
        r_end = max(r_start + 0.035, r_end)

        act = ScheduledAction(
            note_id=n.note_id if hasattr(n, "note_id") else n.id,
            pitch=n.pitch,
            key_name=kname,
            is_black=is_black,
            finger=finger,
            velocity=n.velocity,
            wrist_xyz=w_xyz,
            attack_start=a_start,
            hold_start=h_start,
            release_start=r_start,
            release_end=r_end,
        )
        actions.append(act)

        if waypoints and abs(waypoints[-1][0] - a_start) <= 0.015:
            prev_a, prev_r, _ = waypoints[-1]
            waypoints[-1] = (min(prev_a, a_start), max(prev_r, r_end), w_xyz)
        else:
            waypoints.append((a_start, r_end, w_xyz))

    return BaselinePlan(actions=actions, wrist_waypoints=waypoints)


def step(plan_obj: BaselinePlan, t: float, observation: Observation) -> Targets:
    joints = dict(FROZEN_IDLE_JOINTS)
    if not plan_obj.actions:
        return Targets(wrist=(0.0, 0.0, 0.010), joints=joints)

    # 1. Look-ahead wrist trajectory across waypoints (including initial prep glide)
    wps = plan_obj.wrist_waypoints
    wx, wy, wz = wps[-1][2]
    for idx, (t_arr, t_end, xyz) in enumerate(wps):
        if t < t_arr:
            if idx == 0:
                p_xyz = (0.0, 0.0, 0.010)
                t_prev = 0.0
            else:
                t_prev = wps[idx - 1][1]
                p_xyz = wps[idx - 1][2]
            gap = max(0.025, t_arr - t_prev)
            u = _smoothstep((t - t_prev) / gap)
            wx = p_xyz[0] + u * (xyz[0] - p_xyz[0])
            wy = p_xyz[1] + u * (xyz[1] - p_xyz[1])
            wz = p_xyz[2] + u * (xyz[2] - p_xyz[2])
            break
        if t <= t_end:
            wx, wy, wz = xyz
            break

    # 2. Per-finger state machine with velocity scaling, lateral yaw alignment & physical rebound guard
    active_now = [a for a in plan_obj.actions if a.attack_start <= t <= a.release_end]
    is_chord = len(active_now) >= 2
    has_mixed_wb = is_chord and any(a.is_black for a in active_now) and any(not a.is_black for a in active_now)
    if is_chord:
        active_fs = {a.finger for a in active_now}
        for f_idle in ("index", "middle", "ring", "little"):
            if f_idle not in active_fs:
                joints[f"right_{f_idle}-finger_roll1_joint"] = 0.0
                joints[f"right_{f_idle}-finger_roll2_joint"] = -0.35

    for act in active_now:
        f = act.finger
        press_map = dict(PRESS_POSE_BLACK[f] if act.is_black else PRESS_POSE_WHITE[f])
        if has_mixed_wb and f != "thumb":
            sgn = -1.0 if f == "little" else 1.0
            if act.is_black:
                press_map[f"right_{f}-finger_roll1_joint"] = sgn * 0.64
                joints[f"right_{f}-finger_roll2_joint"] = -0.25
                joints[f"right_{f}-finger_roll3_joint"] = -0.18
            else:
                press_map[f"right_{f}-finger_roll1_joint"] = sgn * 0.84
                joints[f"right_{f}-finger_roll2_joint"] = -0.75
                joints[f"right_{f}-finger_roll3_joint"] = -0.55

        if is_chord and f != "thumb":
            _, kx, _ = KEY_INFO[act.key_name]
            dx_err = kx - (act.wrist_xyz[0] + PRESSED_PAD_XY[f][0])
            joints[f"right_{f}-finger_yaw_joint"] = max(-0.32, min(0.32, -dx_err / 0.045))

        # Scale press depth slightly with MIDI velocity (pp -> 0.88x, ff -> 1.08x around mf=90)
        vel_scale = 0.88 + 0.20 * ((act.velocity - 1) / 126.0)

        if t < act.hold_start:
            # Physical feedback guard: if repeated key hasn't rebounded yet near attack start, hold READY briefly
            key_idx = act.pitch - MIDI_MIN
            if 0 <= key_idx < 88 and t < act.attack_start + 0.020:
                if float(observation.key_qpos[key_idx]) > RELEASE_ANGLE_RAD * 1.35:
                    for jn, rval in READY_POSE[f].items():
                        joints[jn] = rval
                    continue

            u = _smoothstep((t - act.attack_start) / max(0.018, act.hold_start - act.attack_start))
            for jn, pval in press_map.items():
                ival = FROZEN_IDLE_JOINTS[jn]
                scaled_p = ival + vel_scale * (pval - ival)
                rval = READY_POSE[f][jn]
                joints[jn] = rval + u * (scaled_p - rval)
        elif t < act.release_start:
            for jn, pval in press_map.items():
                ival = FROZEN_IDLE_JOINTS[jn]
                joints[jn] = ival + vel_scale * (pval - ival)
        else:
            u = _smoothstep((t - act.release_start) / max(0.018, act.release_end - act.release_start))
            for jn, pval in press_map.items():
                ival = FROZEN_IDLE_JOINTS[jn]
                scaled_p = ival + vel_scale * (pval - ival)
                joints[jn] = scaled_p + u * (ival - scaled_p)

    return Targets(wrist=(wx, wy, wz), joints=joints)
