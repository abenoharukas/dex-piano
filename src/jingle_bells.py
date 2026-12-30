"""Jingle Bells 5-finger heuristic performance & evaluator on MuJoCo + Unitree Dex5-S.

All piano keys are triggered strictly by physical silicone-pad-to-key contact
in MuJoCo (24 independently hinged keys, C4-B5, 3-axis wrist rail, 22 hand DoF).
No direct qpos writes, no injected forces, no score-triggered audio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from physics import StribeckFriction

ROOT = Path(__file__).resolve().parent.parent
SCENE_88_PATH = ROOT / "scene" / "dex5s_piano_88.xml"

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
WHITE_PITCH = 0.0235

# Full 88-key metadata (A0 MIDI 21 .. C8 MIDI 108), Middle C (C4) at x = 0.0
_NOTE_NAMES = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")
_IS_BLACK = (False, True, False, True, False, False, True, False, True, False, True, False)

KEY_INFO: dict[str, tuple[int, float, bool]] = {}
_w_idx = 0
_C4_WHITE_IDX = 23
for _midi in range(21, 109):
    _pc = _midi % 12
    _oct = (_midi // 12) - 1
    _name = f"{_NOTE_NAMES[_pc]}{_oct}"
    if _IS_BLACK[_pc]:
        KEY_INFO[_name] = (_midi, (_w_idx - 0.5 - _C4_WHITE_IDX) * WHITE_PITCH, True)
    else:
        KEY_INFO[_name] = (_midi, (_w_idx - _C4_WHITE_IDX) * WHITE_PITCH, False)
        _w_idx += 1

ALL_KEYS = list(KEY_INFO.keys())

# Key trigger hysteresis (radians of rear-hinge angle)
PRESS_ANGLE_RAD = 0.026    # ~3.9 mm dip at front edge
RELEASE_ANGLE_RAD = 0.011  # ~1.6 mm dip at front edge

# Natural curved pianist IDLE pose (curled DIP/PIP keeps fingertips in front of black keys,
# lifted MCP keeps all idle fingertips ~46 mm above keybed / ~14 mm clear of black keys)
IDLE_JOINTS = {
    "right_thumb_pitch_joint": -0.05,
    "right_thumb_roll_joint": -0.25,
    "right_thumb_yaw1_joint": 0.45,
    "right_thumb_yaw2_joint": -0.10,
    "right_thumb_yaw3_joint": -0.10,
    "right_index-finger_roll1_joint": 0.06,
    "right_index-finger_yaw_joint": 0.0,
    "right_index-finger_roll2_joint": -0.52,
    "right_index-finger_roll3_joint": -0.38,
    "right_middle-finger_roll1_joint": 0.06,
    "right_middle-finger_yaw_joint": 0.0,
    "right_middle-finger_roll2_joint": -0.52,
    "right_middle-finger_roll3_joint": -0.38,
    "right_ring-finger_roll1_joint": 0.06,
    "right_ring-finger_yaw_joint": 0.0,
    "right_ring-finger_roll2_joint": -0.52,
    "right_ring-finger_roll3_joint": -0.38,
    "right_little-finger_pitch_joint": -0.04,
    "right_little-finger_roll1_joint": -0.06,
    "right_little-finger_yaw_joint": 0.0,
    "right_little-finger_roll2_joint": -0.52,
    "right_little-finger_roll3_joint": -0.38,
}

# Pre-strike hover (~10 mm above white key surface, well clear of key top)
READY_POSE: dict[str, dict[str, float]] = {
    "thumb": {"right_thumb_roll_joint": -0.68},
    "index": {"right_index-finger_roll1_joint": 0.24},
    "middle": {"right_middle-finger_roll1_joint": 0.24},
    "ring": {"right_ring-finger_roll1_joint": 0.24},
    "little": {"right_little-finger_roll1_joint": -0.24},
}

# Strike pose calibrated for Unitree SysID v2 Stribeck friction (~7-8 mm key dip, zero joint limit jam)
PRESS_POSE: dict[str, dict[str, float]] = {
    "thumb": {"right_thumb_roll_joint": -1.16},
    "index": {"right_index-finger_roll1_joint": 0.68},
    "middle": {"right_middle-finger_roll1_joint": 0.68},
    "ring": {"right_ring-finger_roll1_joint": 0.68},
    "little": {"right_little-finger_roll1_joint": -0.68},
}

# Calibrated pressed pad (x, y) at wrist=(0, 0, 0) in dex5s_piano_88.xml
# (thumb X offset shifted +5 mm right onto C4 center to keep full clearance from B3)
PRESSED_PAD_XY: dict[str, tuple[float, float]] = {
    "thumb": (-0.0313, -0.0722),
    "index": (0.0025, 0.0058),
    "middle": (0.0272, 0.0189),
    "ring": (0.0520, 0.0102),
    "little": (0.0769, -0.0046),
}

# Classic 5-finger C-position fingering for C4..G4
C_POS_FINGER = {
    "C4": "thumb",
    "D4": "index",
    "E4": "middle",
    "F4": "ring",
    "G4": "little",
}


@dataclass(frozen=True)
class ScoreNote:
    start_s: float
    duration_s: float
    key: str
    finger: str
    velocity: float = 0.85


@dataclass
class KeyEvent:
    time_s: float
    key: str
    midi: int
    event: str  # "on" or "off"
    angle_rad: float
    velocity: float


@dataclass
class EvalReport:
    total_notes: int
    matched_notes: int
    recall: float
    false_triggers: int
    mean_abs_error_ms: float
    max_abs_error_ms: float
    max_penetration_m: float
    joint_limit_violations: int
    solver_warnings: int
    events: list[KeyEvent]
    missed_notes: list[tuple[int, str, float]]


def build_jingle_bells_score(bpm: float = 112.0, lead_in_s: float = 0.65) -> list[ScoreNote]:
    """Complete 16-bar Jingle Bells Chorus (51 notes) in C major."""
    beat = 60.0 / bpm
    raw = [
        # Bar 1: Jin-gle bells,
        ("E4", 1.0), ("E4", 1.0), ("E4", 2.0),
        # Bar 2: jin-gle bells,
        ("E4", 1.0), ("E4", 1.0), ("E4", 2.0),
        # Bar 3: jin-gle all the
        ("E4", 1.0), ("G4", 1.0), ("C4", 1.5), ("D4", 0.5),
        # Bar 4: way!
        ("E4", 4.0),
        # Bar 5: Oh, what fun it
        ("F4", 1.0), ("F4", 1.0), ("F4", 1.5), ("F4", 0.5),
        # Bar 6: is to ride in a
        ("F4", 1.0), ("E4", 1.0), ("E4", 1.0), ("E4", 0.5), ("E4", 0.5),
        # Bar 7: one-horse o-pen
        ("E4", 1.0), ("D4", 1.0), ("D4", 1.0), ("E4", 1.0),
        # Bar 8: sleigh! Hey!
        ("D4", 2.0), ("G4", 2.0),
        # Bar 9: Jin-gle bells,
        ("E4", 1.0), ("E4", 1.0), ("E4", 2.0),
        # Bar 10: jin-gle bells,
        ("E4", 1.0), ("E4", 1.0), ("E4", 2.0),
        # Bar 11: jin-gle all the
        ("E4", 1.0), ("G4", 1.0), ("C4", 1.5), ("D4", 0.5),
        # Bar 12: way!
        ("E4", 4.0),
        # Bar 13: Oh, what fun it
        ("F4", 1.0), ("F4", 1.0), ("F4", 1.5), ("F4", 0.5),
        # Bar 14: is to ride in a
        ("F4", 1.0), ("E4", 1.0), ("E4", 1.0), ("E4", 0.5), ("E4", 0.5),
        # Bar 15: one-horse o-pen
        ("G4", 1.0), ("G4", 1.0), ("F4", 1.0), ("D4", 1.0),
        # Bar 16: sleigh!
        ("C4", 4.0),
    ]
    notes: list[ScoreNote] = []
    t = lead_in_s
    for k, b in raw:
        dur = b * beat
        finger = C_POS_FINGER.get(k, "middle")
        notes.append(ScoreNote(start_s=t, duration_s=dur, key=k, finger=finger))
        t += dur
    return notes


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def wrist_target_for(key: str, finger: str) -> tuple[float, float, float]:
    """Compute (wrist_x, wrist_y, wrist_z) so finger pad lands squarely on key."""
    _, kx, is_black = KEY_INFO[key]
    pad_x, pad_y = PRESSED_PAD_XY[finger]
    # Strike white keys near the front (y = 0.018 m) so curved fingers never cross black keys (y >= 0.055 m).
    # For thumb, strike at y = 0.016 m; idle fingers stay lifted ~18 mm above black keys.
    target_y = 0.078 if is_black else (0.016 if finger == "thumb" else 0.018)
    wx = kx - pad_x
    wy = target_y - pad_y
    # +0.003 m compensates the 3.2 mm wrist_z gravity sag; thumb uses +0.005 m extra clearance
    wz = (0.015 if is_black else (0.005 if finger == "thumb" else 0.003))
    return wx, wy, wz


class HeuristicPianistPolicy:
    """Pure-code 50 Hz 5-finger heuristic controller with look-ahead wrist tracking."""

    def __init__(self, score: list[ScoreNote]):
        self.score = score
        # Calibrated mechanical actuation lead (finger descent + key travel to trigger angle)
        self._phase_advance_s = 0.125
        self._thumb_trim_s = -0.025  # thumb hits ~25 ms earlier than long fingers
        self._attack_lead_s = 0.055

    def _note_schedule(self, n: ScoreNote) -> tuple[float, float, float, float]:
        """Return (attack_start, hold_start, release_start, release_end)."""
        lead = self._phase_advance_s + (self._thumb_trim_s if n.finger == "thumb" else 0.0)
        t0 = n.start_s - lead
        attack_start = t0 - self._attack_lead_s
        hold_start = t0 + 0.020
        # Always leave >= 0.14 s before next note starts so key physically rebounds past RELEASE_ANGLE_RAD
        release_start = min(t0 + 0.58 * n.duration_s, t0 + n.duration_s - 0.145)
        release_start = max(hold_start + 0.040, release_start)
        release_end = min(t0 + n.duration_s - 0.075, release_start + 0.065)
        release_end = max(release_start + 0.040, release_end)
        return attack_start, hold_start, release_start, release_end

    def compute_targets(self, t: float) -> tuple[tuple[float, float, float], dict[str, float]]:
        joints = dict(IDLE_JOINTS)

        active_idx: int | None = None
        next_idx: int | None = None
        for i, n in enumerate(self.score):
            a_start, _, _, r_end = self._note_schedule(n)
            if a_start <= t <= r_end:
                active_idx = i
            if a_start > t and next_idx is None:
                next_idx = i

        # Wrist position with smooth transition during release/gap windows
        if active_idx is not None:
            n = self.score[active_idx]
            wx, wy, wz = wrist_target_for(n.key, n.finger)
        elif next_idx is not None:
            n_next = self.score[next_idx]
            wx, wy, wz = wrist_target_for(n_next.key, n_next.finger)
            if next_idx > 0:
                prev = self.score[next_idx - 1]
                _, _, _, prev_end = self._note_schedule(prev)
                next_start, _, _, _ = self._note_schedule(n_next)
                gap = max(0.03, next_start - prev_end)
                u = _smoothstep((t - prev_end) / gap)
                px, py, pz = wrist_target_for(prev.key, prev.finger)
                wx = px + u * (wx - px)
                wy = py + u * (wy - py)
                wz = pz + u * (wz - pz)
        else:
            last = self.score[-1]
            wx, wy, wz = wrist_target_for(last.key, last.finger)

        # Execute active note: IDLE/READY -> PRESS -> HOLD -> IDLE
        if active_idx is not None:
            n = self.score[active_idx]
            f = n.finger
            a_start, h_start, r_start, r_end = self._note_schedule(n)

            if t < h_start:
                u = _smoothstep((t - a_start) / max(0.02, h_start - a_start))
                for jn, pval in PRESS_POSE[f].items():
                    rval = READY_POSE[f][jn]
                    joints[jn] = rval + u * (pval - rval)
            elif t < r_start:
                for jn, pval in PRESS_POSE[f].items():
                    joints[jn] = pval
            else:
                u = _smoothstep((t - r_start) / max(0.02, r_end - r_start))
                for jn, pval in PRESS_POSE[f].items():
                    ival = IDLE_JOINTS[jn]
                    joints[jn] = pval + u * (ival - pval)

        return (wx, wy, wz), joints


def init_piano88_state(model: mujoco.MjModel, data: mujoco.MjData, score: list[ScoreNote]) -> None:
    """Place hand in initial idle pose above the first note."""
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    wx, wy, wz = wrist_target_for(score[0].key, score[0].finger)
    for jname, val in [("wrist_x", wx), ("wrist_y", wy), ("wrist_z", wz), *IDLE_JOINTS.items()]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
        if aid >= 0:
            data.ctrl[aid] = val
    mujoco.mj_forward(model, data)


def evaluate_events(
    score: list[ScoreNote],
    events: list[KeyEvent],
    window_s: float = 0.080,
) -> tuple[int, int, float, float, list[tuple[int, str, float]]]:
    """Match detected physical Note-On events to score notes (1-to-1 greedy within +-window_s)."""
    on_events = [e for e in events if e.event == "on"]
    used = [False] * len(on_events)
    errors_ms: list[float] = []
    missed: list[tuple[int, str, float]] = []

    for idx, note in enumerate(score):
        best_i = -1
        best_err = float("inf")
        for ei, ev in enumerate(on_events):
            if used[ei] or ev.key != note.key:
                continue
            err = abs(ev.time_s - note.start_s)
            if err <= window_s and err < best_err:
                best_err = err
                best_i = ei
        if best_i >= 0:
            used[best_i] = True
            errors_ms.append(best_err * 1000.0)
        else:
            missed.append((idx, note.key, round(note.start_s, 3)))

    matched = len(errors_ms)
    false_triggers = sum(1 for u in used if not u)
    mean_err = float(np.mean(errors_ms)) if errors_ms else 0.0
    max_err = float(np.max(errors_ms)) if errors_ms else 0.0
    return matched, false_triggers, mean_err, max_err, missed


def run_jingle_bells(
    bpm: float = 112.0,
    hover_only: bool = False,
    on_event: Callable[[KeyEvent], None] | None = None,
) -> EvalReport:
    score = build_jingle_bells_score(bpm=bpm)
    policy = HeuristicPianistPolicy(score)

    model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
    data = mujoco.MjData(model)
    stribeck = StribeckFriction(model)
    init_piano88_state(model, data, score)

    key_qadr = {k: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{k}")]) for k in ALL_KEYS}
    key_vadr = {k: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{k}")]) for k in ALL_KEYS}
    key_pressed = {k: False for k in ALL_KEYS}

    act_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{name}")
        for name in ("wrist_x", "wrist_y", "wrist_z", *IDLE_JOINTS.keys())
    }
    hand_jids = [
        j for j in range(model.njnt)
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("right_")
    ]

    sim_dt = float(model.opt.timestep)
    substeps = max(1, int(round(CONTROL_DT / sim_dt)))
    total_s = score[-1].start_s + score[-1].duration_s + 0.5
    total_steps = int(math.ceil(total_s / CONTROL_DT))

    events: list[KeyEvent] = []
    max_pen = 0.0
    jlim_violations = 0
    solver_warns = 0

    init_wx, init_wy, init_wz = wrist_target_for(score[0].key, score[0].finger)

    for _ in range(total_steps):
        if hover_only:
            wx, wy, wz = init_wx, init_wy, init_wz
            jtargets = IDLE_JOINTS
        else:
            (wx, wy, wz), jtargets = policy.compute_targets(data.time)

        data.ctrl[act_ids["wrist_x"]] = wx
        data.ctrl[act_ids["wrist_y"]] = wy
        data.ctrl[act_ids["wrist_z"]] = wz
        for jn, val in jtargets.items():
            data.ctrl[act_ids[jn]] = val

        for _ in range(substeps):
            stribeck.step_update(model, data)
            mujoco.mj_step(model, data)

            for w in data.warning:
                if w.number > 0:
                    solver_warns += 1
            for ci in range(data.ncon):
                d = data.contact[ci].dist
                if d < 0:
                    max_pen = max(max_pen, float(-d))
            for jid in hand_jids:
                if model.jnt_limited[jid]:
                    lo, hi = model.jnt_range[jid]
                    q = data.qpos[model.jnt_qposadr[jid]]
                    if q < lo - 0.006 or q > hi + 0.006:
                        jlim_violations += 1

            for k in ALL_KEYS:
                q = float(data.qpos[key_qadr[k]])
                qd = float(data.qvel[key_vadr[k]])
                midi = KEY_INFO[k][0]
                if not key_pressed[k] and q >= PRESS_ANGLE_RAD:
                    key_pressed[k] = True
                    vel = max(0.25, min(1.0, qd / 1.1))
                    ev = KeyEvent(round(float(data.time), 4), k, midi, "on", round(q, 5), round(vel, 3))
                    events.append(ev)
                    if on_event is not None:
                        on_event(ev)
                elif key_pressed[k] and q <= RELEASE_ANGLE_RAD:
                    key_pressed[k] = False
                    ev = KeyEvent(round(float(data.time), 4), k, midi, "off", round(q, 5), 0.0)
                    events.append(ev)
                    if on_event is not None:
                        on_event(ev)

    matched, false_trig, mean_err, max_err, missed = evaluate_events(score, events)
    return EvalReport(
        total_notes=len(score),
        matched_notes=matched,
        recall=matched / len(score),
        false_triggers=false_trig,
        mean_abs_error_ms=round(mean_err, 2),
        max_abs_error_ms=round(max_err, 2),
        max_penetration_m=round(max_pen, 6),
        joint_limit_violations=jlim_violations,
        solver_warnings=solver_warns,
        events=events,
        missed_notes=missed,
    )


def main():
    rep = run_jingle_bells()
    print(f"Jingle Bells Evaluation (51 notes, 5 fingers, 88-key MuJoCo piano):")
    print(f"  Recall: {rep.matched_notes}/{rep.total_notes} ({rep.recall*100:.1f}%)")
    print(f"  False triggers: {rep.false_triggers}")
    print(f"  Timing error: mean={rep.mean_abs_error_ms:.1f} ms, max={rep.max_abs_error_ms:.1f} ms")
    print(f"  Max penetration: {rep.max_penetration_m*1000:.2f} mm | Joint limit violations: {rep.joint_limit_violations} | Solver warnings: {rep.solver_warnings}")
    if rep.missed_notes:
        print(f"  Missed notes ({len(rep.missed_notes)}): {rep.missed_notes[:10]}")
    on_evs = [e for e in rep.events if e.event == "on"]
    print(f"  Total physical Note-On events: {len(on_evs)}")


if __name__ == "__main__":
    main()
