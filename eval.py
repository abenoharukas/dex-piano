"""Frozen Independent Piano Performance Judge (`eval.py`).

Modeled after Trinkle23897's `unitree/eval.py` + `TASK.md`:
  - Holds the authoritative MuJoCo simulation + Unitree SysID v2 Stribeck dynamic friction.
  - Feeds the policy ONLY standardized `Score(notes, pedals)` (no filenames or titles)
    and 50 Hz allowed sensor `Observation`s.
  - Evaluates all 6 dimensions:
      1. Recall (per-pitch order-preserving 1-to-1 DP alignment within +-80 ms)
      2. False triggers (wrong_key / repeat_extra / out_of_window) + chord hit rate & spread
      3. Onset & release timing error (mechanical key release vs CC64 pedal sustain)
      4. Velocity accuracy (physical downward angular speed -> MIDI velocity vs target)
      5. Physics health (max penetration, joint limit violations, solver warnings -> any >0 FAIL)
      6. Policy code & dedicated data byte size

Usage:
  uv run python eval.py --policy src/baseline_policy.py --suite dev
  uv run python eval.py --policy src/baseline_policy.py --suite benchmarks/dev/10_jingle_bells.mid --view
  uv run python eval.py --policy src/baseline_policy.py --suite dev --perturb
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _ensure_mjpython_on_macos_if_viewing() -> None:
    if "--view" not in sys.argv or platform.system() != "Darwin":
        return
    if os.environ.get("MJPYTHON_BIN"):
        return
    mjpython_bin = Path(sys.executable).parent / "mjpython"
    if not mjpython_bin.exists():
        mjpython_bin = Path(sys.executable).resolve(strict=False).parent / "mjpython"
    if not mjpython_bin.exists():
        raise RuntimeError(f"mjpython not found next to {sys.executable}")

    real_python = Path(os.path.realpath(sys.executable))
    real_lib_dir = real_python.parent.parent / "lib"
    existing = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    parts = [str(real_lib_dir)]
    parts.extend(existing.split(":") if existing else ["/usr/local/lib", "/usr/lib"])
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(parts)
    os.execv(str(mjpython_bin), [str(mjpython_bin), *sys.argv])


_ensure_mjpython_on_macos_if_viewing()

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from midi_io import load_midi_score  # noqa: E402
from piano_audio import PianoSynth  # noqa: E402
from physics import (  # noqa: E402
    ALL_KEYS,
    KEY_INFO,
    MIDI_MAX,
    MIDI_MIN,
    MIDI_TO_KEY,
    PEDAL_MAX_RAD,
    PerturbationSpec,
    PhysicalKeyEvent,
    PhysicalPedalEvent,
    PhysicalPianoMonitor,
    PhysicsHealthStats,
    SCENE_88_PATH,
    StribeckFriction,
    apply_perturbation,
    build_perturbation_suite,
    compute_model_fingerprint,
    sha256_file,
)
from protocol import (  # noqa: E402
    EVAL_CONFIG,
    FROZEN_IDLE_JOINTS,
    FROZEN_LEFT_IDLE_JOINTS,
    HAND_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
    FrozenEvalConfig,
    Note,
    Observation,
    PedalEvent,
    Score,
    Targets,
)

WHITE_RGBA = (0.96, 0.95, 0.92, 1.0)
BLACK_RGBA = (0.11, 0.11, 0.13, 1.0)
ACTIVE_WHITE_RGBA = (1.00, 0.72, 0.20, 1.0)
ACTIVE_BLACK_RGBA = (0.95, 0.50, 0.12, 1.0)


@dataclass
class MatchedNotePair:
    note_id: int
    pitch: int
    target_start_s: float
    target_end_s: float
    target_velocity: int
    actual_on_s: float
    actual_mech_off_s: float | None
    actual_sustain_off_s: float | None
    actual_velocity: int


@dataclass
class FalseTriggerBreakdown:
    total: int = 0
    wrong_key: int = 0
    repeat_extra: int = 0
    out_of_window: int = 0


@dataclass
class PieceEvalMetrics:
    piece_name: str
    perturbation: str
    passed: bool
    fail_reasons: list[str]
    # 1. Recall
    total_notes: int
    matched_notes: int
    recall: float
    out_of_range_notes: int
    execution_missed_notes: int
    # 2. False triggers & Chords
    false_triggers: FalseTriggerBreakdown
    chord_count: int
    chord_full_hits: int
    chord_full_hit_rate: float | None
    chord_spread_mean_ms: float | None
    chord_spread_max_ms: float | None
    # 3. Timing error (ms) — None means N/A (0 matched notes)
    onset_mae_ms: float | None
    onset_p95_ms: float | None
    onset_max_ms: float | None
    onset_bias_ms: float | None
    mech_release_mae_ms: float | None
    mech_release_p95_ms: float | None
    mech_release_bias_ms: float | None
    sustain_release_mae_ms: float | None
    sustain_release_bias_ms: float | None
    missing_releases: int
    # 4. Velocity accuracy
    velocity_mae_midi: float | None
    velocity_mae_norm: float | None
    # 5. Physics health
    max_penetration_mm: float
    joint_limit_violations: int
    solver_warnings: int
    silicone_contacts: int
    non_silicone_contacts: int
    unexpected_contacts: list[str]
    # 6. Policy size & runtime
    policy_code_bytes: int
    policy_data_bytes: int
    policy_total_bytes: int
    plan_wall_ms: float
    sim_duration_s: float
    missed_preview: list[tuple[int, str, float]] = field(default_factory=list)


def load_policy_module(policy_path: Path) -> tuple[Any, int, int, str]:
    """Dynamically load a policy `.py` file and measure its exact byte footprint."""
    resolved = policy_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Policy file not found: {resolved}")

    code_bytes = resolved.stat().st_size
    code_sha256 = sha256_file(resolved)

    spec = importlib.util.spec_from_file_location("dex_loaded_policy", str(resolved))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load policy module from {resolved}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    if not hasattr(mod, "plan") or not hasattr(mod, "step"):
        raise AttributeError(
            f"Policy {resolved.name} must define `plan(score) -> Plan` and `step(plan, t, obs) -> Targets`"
        )

    data_bytes = 0
    for df in getattr(mod, "RUNTIME_DATA_FILES", ()):
        dp = Path(df)
        if not dp.is_absolute():
            dp = (resolved.parent / dp).resolve()
        if dp.exists():
            data_bytes += dp.stat().st_size

    return mod, code_bytes, data_bytes, code_sha256


def _dp_align_pitch(
    notes: list[Note],
    on_events: list[tuple[int, PhysicalKeyEvent]],  # (global_on_idx, event)
    window_s: float,
) -> list[tuple[Note, int, PhysicalKeyEvent]]:
    """Exact order-preserving 1-to-1 DP alignment for a single MIDI pitch.

    Objective (lexicographic):
      1. Maximize number of matched notes within `|ev.time_s - note.start_s| <= window_s`
      2. Minimize total absolute timing error `sum(|ev.time_s - note.start_s|)`
    """
    n = len(notes)
    m = len(on_events)
    if n == 0 or m == 0:
        return []

    # dp[i][j] = (matched_count, -total_abs_error_s)
    dp: list[list[tuple[int, float]]] = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    choice: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    # choice: 1 = skip note i-1, 2 = skip event j-1, 3 = match (i-1, j-1)

    for i in range(1, n + 1):
        note = notes[i - 1]
        for j in range(1, m + 1):
            # Option 1: skip note i-1
            best = dp[i - 1][j]
            c = 1
            # Option 2: skip event j-1
            cand2 = dp[i][j - 1]
            if (cand2[0] > best[0]) or (cand2[0] == best[0] and cand2[1] > best[1] + 1e-12):
                best = cand2
                c = 2
            # Option 3: match note i-1 with event j-1 if inside +-window_s
            _, ev = on_events[j - 1]
            err = abs(ev.time_s - note.start_s)
            if err <= window_s + 1e-9:
                prev = dp[i - 1][j - 1]
                cand3 = (prev[0] + 1, prev[1] - err)
                if (cand3[0] > best[0]) or (cand3[0] == best[0] and cand3[1] > best[1] + 1e-12):
                    best = cand3
                    c = 3
            dp[i][j] = best
            choice[i][j] = c

    pairs: list[tuple[Note, int, PhysicalKeyEvent]] = []
    i, j = n, m
    while i > 0 and j > 0:
        c = choice[i][j]
        if c == 3:
            g_idx, ev = on_events[j - 1]
            pairs.append((notes[i - 1], g_idx, ev))
            i -= 1
            j -= 1
        elif c == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _compute_sustain_end(
    mech_off_s: float | None,
    next_same_pitch_on_s: float | None,
    pedals: tuple[PedalEvent, ...],
    physical_pedal_events: list[PhysicalPedalEvent] | None = None,
) -> float | None:
    """Compute acoustic note end from physical damper pedal state (or CC64 fallback in synthetic unit tests)."""
    if mech_off_s is None:
        return None

    if physical_pedal_events is not None:
        if not physical_pedal_events:
            return mech_off_s
        pedal_down = False
        release_time: float | None = None
        for pev in physical_pedal_events:
            if pev.time_s <= mech_off_s + 1e-9:
                pedal_down = pev.engaged
            else:
                if pedal_down and not pev.engaged:
                    release_time = pev.time_s
                    pedal_down = False
                    break
        if not pedal_down and release_time is None:
            return mech_off_s
        sustain_off = release_time
        if sustain_off is not None and next_same_pitch_on_s is not None:
            sustain_off = min(sustain_off, next_same_pitch_on_s)
        elif sustain_off is None and next_same_pitch_on_s is not None:
            sustain_off = next_same_pitch_on_s
        return sustain_off

    if not pedals:
        return mech_off_s

    # Determine pedal state at mech_off_s
    pedal_down = False
    release_time: float | None = None
    for pev in pedals:
        if pev.time_s <= mech_off_s + 1e-9:
            pedal_down = pev.value >= 64
        else:
            if pedal_down and pev.value < 64:
                release_time = pev.time_s
                pedal_down = False
                break

    if not pedal_down and release_time is None:
        return mech_off_s

    sustain_off = release_time  # None if pedal held past end of simulation
    if sustain_off is not None and next_same_pitch_on_s is not None:
        sustain_off = min(sustain_off, next_same_pitch_on_s)
    elif sustain_off is None and next_same_pitch_on_s is not None:
        sustain_off = next_same_pitch_on_s
    return sustain_off


def score_physical_events(
    score: Score,
    events: list[PhysicalKeyEvent],
    health: PhysicsHealthStats,
    piece_name: str = "piece",
    perturbation_name: str = "nominal",
    policy_code_bytes: int = 0,
    policy_data_bytes: int = 0,
    plan_wall_ms: float = 0.0,
    sim_duration_s: float = 0.0,
    cfg: FrozenEvalConfig = EVAL_CONFIG,
    physical_pedal_events: list[PhysicalPedalEvent] | None = None,
) -> PieceEvalMetrics:
    """Pure, deterministic judge scoring function (unit-testable on synthetic event streams)."""
    on_events: list[PhysicalKeyEvent] = [e for e in events if e.event == "on"]
    off_events_by_pitch: dict[int, list[float]] = {}
    on_times_by_pitch: dict[int, list[float]] = {}
    for e in events:
        if e.event == "off":
            off_events_by_pitch.setdefault(e.midi, []).append(e.time_s)
        elif e.event == "on":
            on_times_by_pitch.setdefault(e.midi, []).append(e.time_s)

    # Group score notes and physical Note-Ons by MIDI pitch
    notes_by_pitch: dict[int, list[Note]] = {}
    out_of_range_ids: set[int] = set()
    for n in score.notes:
        if n.pitch < MIDI_MIN or n.pitch > MIDI_MAX:
            out_of_range_ids.add(n.id)
        notes_by_pitch.setdefault(n.pitch, []).append(n)

    indexed_ons_by_pitch: dict[int, list[tuple[int, PhysicalKeyEvent]]] = {}
    for g_idx, ev in enumerate(on_events):
        indexed_ons_by_pitch.setdefault(ev.midi, []).append((g_idx, ev))

    matched_on_indices: set[int] = set()
    matched_by_note_id: dict[int, MatchedNotePair] = {}
    missing_releases = 0

    for pitch, p_notes in notes_by_pitch.items():
        p_notes_sorted = sorted(p_notes, key=lambda x: (x.start_s, x.end_s, x.id))
        p_ons = indexed_ons_by_pitch.get(pitch, [])
        aligned = _dp_align_pitch(p_notes_sorted, p_ons, cfg.match_window_s)

        p_offs = off_events_by_pitch.get(pitch, [])
        all_p_on_times = on_times_by_pitch.get(pitch, [])

        for note, g_idx, ev_on in aligned:
            matched_on_indices.add(g_idx)
            # Find next Note-On on the same pitch strictly after ev_on
            next_on_s: float | None = None
            for t_on in all_p_on_times:
                if t_on > ev_on.time_s + 1e-6:
                    next_on_s = t_on
                    break

            # Mechanical release: first Note-Off on same pitch after ev_on and (if re-struck) <= next_on_s
            mech_off_s: float | None = None
            for t_off in p_offs:
                if t_off >= ev_on.time_s - 1e-9:
                    if next_on_s is None or t_off <= next_on_s + 1e-6:
                        mech_off_s = t_off
                    break

            if mech_off_s is None:
                missing_releases += 1

            sustain_off_s = _compute_sustain_end(
                mech_off_s, next_on_s, score.pedals, physical_pedal_events=physical_pedal_events
            )

            matched_by_note_id[note.id] = MatchedNotePair(
                note_id=note.id,
                pitch=pitch,
                target_start_s=note.start_s,
                target_end_s=note.end_s,
                target_velocity=note.velocity,
                actual_on_s=ev_on.time_s,
                actual_mech_off_s=mech_off_s,
                actual_sustain_off_s=sustain_off_s,
                actual_velocity=ev_on.midi_velocity,
            )

    # Classify unmatched physical Note-Ons (False Triggers)
    unmatched_notes_by_pitch: dict[int, list[Note]] = {}
    matched_notes_by_pitch: dict[int, list[MatchedNotePair]] = {}
    for n in score.notes:
        if n.id in matched_by_note_id:
            matched_notes_by_pitch.setdefault(n.pitch, []).append(matched_by_note_id[n.id])
        else:
            unmatched_notes_by_pitch.setdefault(n.pitch, []).append(n)

    ft = FalseTriggerBreakdown()
    for g_idx, ev in enumerate(on_events):
        if g_idx in matched_on_indices:
            continue
        ft.total += 1
        # Check if repeat bounce near an already-matched note of the same pitch
        is_repeat = any(
            (mp.actual_on_s - 0.040) <= ev.time_s <= (max(mp.actual_on_s, mp.target_end_s) + 0.160)
            for mp in matched_notes_by_pitch.get(ev.midi, ())
        )
        if is_repeat:
            ft.repeat_extra += 1
            continue
        # Check if out-of-window hit for an unmatched score note of the same pitch (within +-0.50 s)
        is_oow = any(
            abs(ev.time_s - un.start_s) <= 0.500
            for un in unmatched_notes_by_pitch.get(ev.midi, ())
        )
        if is_oow:
            ft.out_of_window += 1
        else:
            ft.wrong_key += 1

    # Chord metrics (score notes grouped within cfg.chord_onset_tol_s)
    sorted_notes = sorted(score.notes, key=lambda x: (x.start_s, x.pitch, x.id))
    clusters: list[list[Note]] = []
    for n in sorted_notes:
        if clusters and abs(n.start_s - clusters[-1][0].start_s) <= cfg.chord_onset_tol_s:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    chords = [c for c in clusters if len(c) >= 2]
    chord_count = len(chords)
    chord_full_hits = 0
    chord_spreads_ms: list[float] = []
    for ch in chords:
        if all(n.id in matched_by_note_id for n in ch):
            chord_full_hits += 1
            t_ons = [matched_by_note_id[n.id].actual_on_s for n in ch]
            chord_spreads_ms.append((max(t_ons) - min(t_ons)) * 1000.0)

    chord_full_hit_rate = round(chord_full_hits / chord_count, 4) if chord_count > 0 else None
    chord_spread_mean_ms = round(float(np.mean(chord_spreads_ms)), 2) if chord_spreads_ms else None
    chord_spread_max_ms = round(float(np.max(chord_spreads_ms)), 2) if chord_spreads_ms else None

    # Timing & velocity distributions (None when 0 hits -> rendered as N/A)
    matched_pairs = list(matched_by_note_id.values())
    total_notes = len(score.notes)
    matched_count = len(matched_pairs)
    recall = (matched_count / total_notes) if total_notes > 0 else 1.0

    if matched_count > 0:
        onset_signed_ms = np.array([(m.actual_on_s - m.target_start_s) * 1000.0 for m in matched_pairs])
        onset_abs_ms = np.abs(onset_signed_ms)
        onset_mae_ms = round(float(np.mean(onset_abs_ms)), 2)
        onset_p95_ms = round(float(np.percentile(onset_abs_ms, 95)), 2)
        onset_max_ms = round(float(np.max(onset_abs_ms)), 2)
        onset_bias_ms = round(float(np.mean(onset_signed_ms)), 2)

        mech_errs = np.array([
            (m.actual_mech_off_s - m.target_end_s) * 1000.0
            for m in matched_pairs
            if m.actual_mech_off_s is not None
        ])
        if len(mech_errs) > 0:
            mech_release_mae_ms = round(float(np.mean(np.abs(mech_errs))), 2)
            mech_release_p95_ms = round(float(np.percentile(np.abs(mech_errs), 95)), 2)
            mech_release_bias_ms = round(float(np.mean(mech_errs)), 2)
        else:
            mech_release_mae_ms = mech_release_p95_ms = mech_release_bias_ms = None

        sus_errs = np.array([
            (m.actual_sustain_off_s - m.target_end_s) * 1000.0
            for m in matched_pairs
            if m.actual_sustain_off_s is not None
        ])
        if len(sus_errs) > 0:
            sustain_release_mae_ms = round(float(np.mean(np.abs(sus_errs))), 2)
            sustain_release_bias_ms = round(float(np.mean(sus_errs)), 2)
        else:
            sustain_release_mae_ms = sustain_release_bias_ms = None

        vel_errs = np.array([abs(m.actual_velocity - m.target_velocity) for m in matched_pairs], dtype=np.float64)
        velocity_mae_midi = round(float(np.mean(vel_errs)), 2)
        velocity_mae_norm = round(float(np.mean(vel_errs / 127.0)), 4)
    else:
        onset_mae_ms = onset_p95_ms = onset_max_ms = onset_bias_ms = None
        mech_release_mae_ms = mech_release_p95_ms = mech_release_bias_ms = None
        sustain_release_mae_ms = sustain_release_bias_ms = None
        velocity_mae_midi = velocity_mae_norm = None

    missed_preview: list[tuple[int, str, float]] = []
    exec_missed = 0
    for n in score.notes:
        if n.id not in matched_by_note_id:
            if n.id not in out_of_range_ids:
                exec_missed += 1
            if len(missed_preview) < 12:
                klabel = MIDI_TO_KEY.get(n.pitch, f"MIDI_{n.pitch}")
                missed_preview.append((n.id, klabel, round(n.start_s, 3)))

    fail_reasons: list[str] = []
    if health.solver_warnings > 0:
        fail_reasons.append(f"solver_warnings={health.solver_warnings}")
    if health.joint_limit_violations > 0:
        fail_reasons.append(f"joint_limit_violations={health.joint_limit_violations}")
    if health.bimanual_hand_collisions > 0:
        fail_reasons.append(f"bimanual_collisions={health.bimanual_hand_collisions}")
    if health.max_penetration_m > cfg.max_penetration_m:
        fail_reasons.append(f"penetration={health.max_penetration_m*1000:.2f}mm>{cfg.max_penetration_m*1000:.1f}mm")

    passed = len(fail_reasons) == 0 and recall >= 0.95 and ft.total == 0

    return PieceEvalMetrics(
        piece_name=piece_name,
        perturbation=perturbation_name,
        passed=passed,
        fail_reasons=fail_reasons,
        total_notes=total_notes,
        matched_notes=matched_count,
        recall=round(recall, 4),
        out_of_range_notes=len(out_of_range_ids),
        execution_missed_notes=exec_missed,
        false_triggers=ft,
        chord_count=chord_count,
        chord_full_hits=chord_full_hits,
        chord_full_hit_rate=chord_full_hit_rate,
        chord_spread_mean_ms=chord_spread_mean_ms,
        chord_spread_max_ms=chord_spread_max_ms,
        onset_mae_ms=onset_mae_ms,
        onset_p95_ms=onset_p95_ms,
        onset_max_ms=onset_max_ms,
        onset_bias_ms=onset_bias_ms,
        mech_release_mae_ms=mech_release_mae_ms,
        mech_release_p95_ms=mech_release_p95_ms,
        mech_release_bias_ms=mech_release_bias_ms,
        sustain_release_mae_ms=sustain_release_mae_ms,
        sustain_release_bias_ms=sustain_release_bias_ms,
        missing_releases=missing_releases,
        velocity_mae_midi=velocity_mae_midi,
        velocity_mae_norm=velocity_mae_norm,
        max_penetration_mm=round(health.max_penetration_m * 1000.0, 3),
        joint_limit_violations=health.joint_limit_violations,
        solver_warnings=health.solver_warnings,
        silicone_contacts=health.silicone_key_contacts,
        non_silicone_contacts=health.non_silicone_key_contacts,
        unexpected_contacts=sorted(health.unexpected_contact_pairs),
        policy_code_bytes=policy_code_bytes,
        policy_data_bytes=policy_data_bytes,
        policy_total_bytes=policy_code_bytes + policy_data_bytes,
        plan_wall_ms=round(plan_wall_ms, 2),
        sim_duration_s=round(sim_duration_s, 3),
        missed_preview=missed_preview,
    )


def _reset_to_frozen_initial_state(model: mujoco.MjModel, data: mujoco.MjData, cfg: FrozenEvalConfig) -> None:
    """Initialize simulation to the single frozen neutral posture (never peeking at Note 0)."""
    mujoco.mj_resetData(model, data)
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    wx, wy, wz = cfg.initial_wrist
    lwx, lwy, lwz = cfg.initial_left_wrist
    init_pairs = [
        ("wrist_x", wx), ("wrist_y", wy), ("wrist_z", wz),
        ("left_wrist_x", lwx), ("left_wrist_y", lwy), ("left_wrist_z", lwz),
        ("sustain_pedal", 0.0),
        *FROZEN_IDLE_JOINTS.items(),
        *FROZEN_LEFT_IDLE_JOINTS.items(),
    ]
    for jname, val in init_pairs:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
        if aid >= 0:
            data.ctrl[aid] = val
    mujoco.mj_forward(model, data)


def evaluate_score_in_sim(
    policy_mod: Any,
    score: Score,
    piece_name: str,
    policy_code_bytes: int,
    policy_data_bytes: int,
    perturbation: PerturbationSpec = PerturbationSpec(),
    view: bool = False,
    cfg: FrozenEvalConfig = EVAL_CONFIG,
) -> PieceEvalMetrics:
    model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
    apply_perturbation(model, perturbation)
    data = mujoco.MjData(model)
    stribeck = StribeckFriction(model, mode="stribeck")
    _reset_to_frozen_initial_state(model, data, cfg)

    monitor = PhysicalPianoMonitor(
        model,
        keys=ALL_KEYS,
        press_angle_rad=cfg.press_angle_rad,
        release_angle_rad=cfg.release_angle_rad,
    )

    # Plan phase (policy sees ONLY metadata-free Score)
    t_plan0 = time.perf_counter()
    plan_obj = policy_mod.plan(score)
    plan_wall_ms = (time.perf_counter() - t_plan0) * 1000.0

    # Cache joint & actuator indices (Right hand + optional Left hand + Sustain Pedal)
    wrist_names = ("wrist_x", "wrist_y", "wrist_z")
    left_wrist_names = ("left_wrist_x", "left_wrist_y", "left_wrist_z")
    has_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_wrist_x") >= 0
    pedal_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "sustain_pedal")
    pedal_qadr = int(model.jnt_qposadr[pedal_jid]) if pedal_jid >= 0 else -1
    pedal_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_sustain_pedal")

    wrist_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in wrist_names]
    wrist_vadr = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in wrist_names]
    hand_qadr = {n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}
    hand_vadr = {n: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}

    left_wrist_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in left_wrist_names] if has_left else []
    left_wrist_vadr = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in left_wrist_names] if has_left else []
    left_hand_qadr = {n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES} if has_left else {}
    left_hand_vadr = {n: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES} if has_left else {}

    key_qadr_arr = np.array([monitor.key_qadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)], dtype=np.int32)
    key_vadr_arr = np.array([monitor.key_vadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)], dtype=np.int32)

    all_ctrl_names = [*wrist_names, *HAND_JOINT_NAMES]
    if has_left:
        all_ctrl_names.extend([*left_wrist_names, *LEFT_HAND_JOINT_NAMES])
    act_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{name}")
        for name in all_ctrl_names
    }
    act_limits = {
        name: tuple(float(x) for x in model.actuator_ctrlrange[aid])
        for name, aid in act_ids.items()
        if aid >= 0
    }

    last_end_s = max(
        [*(n.end_s for n in score.notes), *(p.time_s for p in score.pedals), cfg.prep_time_s]
    )
    total_sim_s = last_end_s + cfg.tail_time_s
    substeps = max(1, int(round(cfg.control_dt / float(model.opt.timestep))))
    total_ticks = int(math.ceil(total_sim_s / cfg.control_dt))

    synth: PianoSynth | None = None
    key_gid: dict[str, int] = {}
    viewer_ctx = nullcontext(None)
    if view:
        from mujoco import viewer as mj_viewer

        for k in ALL_KEYS:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{k}")
            key_gid[k] = gid
            model.geom_matid[gid] = -1
            model.geom_rgba[gid] = BLACK_RGBA if KEY_INFO[k][2] else WHITE_RGBA

        synth = PianoSynth(master_gain=0.30)
        synth.start()
        viewer_ctx = mj_viewer.launch_passive(model, data)

    def _on_live_event(ev: PhysicalKeyEvent) -> None:
        if not view or synth is None:
            return
        is_black = KEY_INFO[ev.key][2]
        if ev.event == "on":
            synth.note_on(ev.midi, max(0.25, ev.unit_velocity))
            model.geom_rgba[key_gid[ev.key]] = ACTIVE_BLACK_RGBA if is_black else ACTIVE_WHITE_RGBA
        else:
            synth.note_off(ev.midi)
            model.geom_rgba[key_gid[ev.key]] = BLACK_RGBA if is_black else WHITE_RGBA

    try:
        with viewer_ctx as viewer:
            if viewer is not None:
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = [0.06, 0.05, 0.04]
                viewer.cam.distance = 0.92
                viewer.cam.azimuth = 108.0
                viewer.cam.elevation = -30.0

            next_wall = time.perf_counter()
            for _ in range(total_ticks):
                if viewer is not None and not viewer.is_running():
                    break

                kq = data.qpos[key_qadr_arr].copy()
                kv = data.qvel[key_vadr_arr].copy()
                kq.flags.writeable = False
                kv.flags.writeable = False

                obs = Observation(
                    t=float(data.time),
                    wrist_qpos=(
                        float(data.qpos[wrist_qadr[0]]),
                        float(data.qpos[wrist_qadr[1]]),
                        float(data.qpos[wrist_qadr[2]]),
                    ),
                    wrist_qvel=(
                        float(data.qvel[wrist_vadr[0]]),
                        float(data.qvel[wrist_vadr[1]]),
                        float(data.qvel[wrist_vadr[2]]),
                    ),
                    hand_qpos={jn: float(data.qpos[adr]) for jn, adr in hand_qadr.items()},
                    hand_qvel={jn: float(data.qvel[adr]) for jn, adr in hand_vadr.items()},
                    key_qpos=kq,
                    key_qvel=kv,
                    key_contacts=monitor.current_key_contacts,
                    pedal_pos=round(float(data.qpos[pedal_qadr]) / PEDAL_MAX_RAD, 4) if pedal_qadr >= 0 else 0.0,
                    left_wrist_qpos=(
                        float(data.qpos[left_wrist_qadr[0]]),
                        float(data.qpos[left_wrist_qadr[1]]),
                        float(data.qpos[left_wrist_qadr[2]]),
                    ) if has_left else (0.0, 0.0, 0.010),
                    left_wrist_qvel=(
                        float(data.qvel[left_wrist_vadr[0]]),
                        float(data.qvel[left_wrist_vadr[1]]),
                        float(data.qvel[left_wrist_vadr[2]]),
                    ) if has_left else (0.0, 0.0, 0.0),
                    left_hand_qpos={jn: float(data.qpos[adr]) for jn, adr in left_hand_qadr.items()} if has_left else {},
                    left_hand_qvel={jn: float(data.qvel[adr]) for jn, adr in left_hand_vadr.items()} if has_left else {},
                )

                targets: Targets = policy_mod.step(plan_obj, float(data.time), obs)
                for idx_w, wname in enumerate(wrist_names):
                    aid = act_ids[wname]
                    lo, hi = act_limits[wname]
                    val = float(targets.wrist[idx_w])
                    if not math.isfinite(val):
                        raise ValueError(f"Non-finite wrist target for {wname}: {val}")
                    data.ctrl[aid] = max(lo, min(hi, val))

                for jn in HAND_JOINT_NAMES:
                    aid = act_ids[jn]
                    val = float(targets.joints.get(jn, FROZEN_IDLE_JOINTS[jn]))
                    if not math.isfinite(val):
                        raise ValueError(f"Non-finite joint target for {jn}: {val}")
                    lo, hi = act_limits[jn]
                    data.ctrl[aid] = max(lo, min(hi, val))

                if has_left:
                    lw_target = targets.left_wrist if targets.left_wrist is not None else cfg.initial_left_wrist
                    for idx_w, wname in enumerate(left_wrist_names):
                        aid = act_ids[wname]
                        lo, hi = act_limits[wname]
                        val = float(lw_target[idx_w])
                        if not math.isfinite(val):
                            raise ValueError(f"Non-finite left wrist target for {wname}: {val}")
                        data.ctrl[aid] = max(lo, min(hi, val))
                    lj_map = targets.left_joints if targets.left_joints is not None else FROZEN_LEFT_IDLE_JOINTS
                    for jn in LEFT_HAND_JOINT_NAMES:
                        aid = act_ids[jn]
                        val = float(lj_map.get(jn, FROZEN_LEFT_IDLE_JOINTS[jn]))
                        if not math.isfinite(val):
                            raise ValueError(f"Non-finite left joint target for {jn}: {val}")
                        lo, hi = act_limits[jn]
                        data.ctrl[aid] = max(lo, min(hi, val))

                if pedal_aid >= 0:
                    pval = float(targets.pedal)
                    if not math.isfinite(pval):
                        raise ValueError(f"Non-finite pedal target: {pval}")
                    data.ctrl[pedal_aid] = max(0.0, min(1.0, pval)) * PEDAL_MAX_RAD

                for _ in range(substeps):
                    stribeck.step_update(model, data)
                    mujoco.mj_step(model, data)
                    prev_damper = monitor.damper_engaged
                    monitor.observe_substep(data, on_event=_on_live_event if view else None)
                    if view and synth is not None and monitor.damper_engaged != prev_damper:
                        synth.set_sustain(monitor.damper_engaged)

                if viewer is not None:
                    viewer.sync()
                    next_wall += cfg.control_dt
                    sleep_s = next_wall - time.perf_counter()
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    else:
                        next_wall = time.perf_counter()
    finally:
        if synth is not None:
            synth.stop()

    return score_physical_events(
        score=score,
        events=monitor.events,
        health=monitor.health,
        piece_name=piece_name,
        perturbation_name=perturbation.name,
        policy_code_bytes=policy_code_bytes,
        policy_data_bytes=policy_data_bytes,
        plan_wall_ms=plan_wall_ms,
        sim_duration_s=float(data.time),
        cfg=cfg,
        physical_pedal_events=monitor.pedal_events,
    )


def _resolve_suite_files(suite_arg: str) -> list[Path]:
    if suite_arg == "dev":
        suite_dir = ROOT / "benchmarks" / "dev"
        files = sorted(suite_dir.glob("*.mid"))
        if not files:
            raise FileNotFoundError(f"No .mid files found in {suite_dir}")
        return files
    if suite_arg == "blind":
        suite_dir = ROOT / "benchmarks" / "blind_test"
        files = sorted(suite_dir.glob("*.mid"))
        if not files:
            raise FileNotFoundError(f"No .mid files found in {suite_dir}")
        return files
    p = Path(suite_arg)
    if p.is_dir():
        files = sorted(p.glob("*.mid"))
        if not files:
            raise FileNotFoundError(f"No .mid files found in directory {p}")
        return files
    if not p.exists():
        raise FileNotFoundError(f"MIDI file or suite not found: {suite_arg}")
    return [p]


def _fmt_opt(val: float | None, suffix: str = "") -> str:
    return "N/A" if val is None else f"{val:.1f}{suffix}"


def _print_report_table(results: list[PieceEvalMetrics], policy_path: Path, policy_sha: str) -> None:
    if not results:
        return
    r0 = results[0]
    print("=" * 114)
    print(
        f"heuristic-dexhand Frozen Judge ({EVAL_CONFIG.version}) | Policy: {policy_path.name} "
        f"({r0.policy_total_bytes} B = {r0.policy_code_bytes} code + {r0.policy_data_bytes} data | sha256={policy_sha[:12]})"
    )
    print("=" * 114)
    header = (
        f"{'Piece':<28} {'Perturb':<22} {'Recall':>13} {'False(W/R/O)':>14} "
        f"{'OnMAE':>8} {'VelMAE':>7} {'Pen(mm)':>8} {'Warn':>5} {'Status':>7}"
    )
    print(header)
    print("-" * 114)
    for r in results:
        rec_str = f"{r.matched_notes}/{r.total_notes}({r.recall*100:5.1f}%)"
        ft = r.false_triggers
        ft_str = f"{ft.total}({ft.wrong_key}/{ft.repeat_extra}/{ft.out_of_window})"
        status = "PASS" if r.passed else "FAIL"
        print(
            f"{r.piece_name[:28]:<28} {r.perturbation[:22]:<22} {rec_str:>13} {ft_str:>14} "
            f"{_fmt_opt(r.onset_mae_ms, 'ms'):>8} {_fmt_opt(r.velocity_mae_midi):>7} "
            f"{r.max_penetration_mm:>7.2f} {r.solver_warnings:>5d} {status:>7}"
        )
    print("-" * 114)
    tot_notes = sum(r.total_notes for r in results)
    tot_hits = sum(r.matched_notes for r in results)
    tot_ft = sum(r.false_triggers.total for r in results)
    tot_warns = sum(r.solver_warnings for r in results)
    pass_cnt = sum(1 for r in results if r.passed)
    valid_maes = [r.onset_mae_ms for r in results if r.onset_mae_ms is not None]
    mean_mae = f"{np.mean(valid_maes):.1f}ms" if valid_maes else "N/A"
    agg_rec = (tot_hits / tot_notes * 100.0) if tot_notes > 0 else 100.0
    print(
        f"Aggregate: {pass_cnt}/{len(results)} runs PASS | Total Recall: {tot_hits}/{tot_notes} ({agg_rec:.1f}%) | "
        f"Total False Triggers: {tot_ft} | Mean Onset MAE: {mean_mae} | Solver Warnings: {tot_warns}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=ROOT / "src" / "pianist_policy.py", help="Path to policy .py")
    parser.add_argument("--suite", type=str, default="dev", help="'dev', 'blind', or path to .mid file / folder")
    parser.add_argument("--perturb", action="store_true", help="Run physical perturbation robustness suite (+-20% stiffness, +-1.5mm keybed)")
    parser.add_argument("--adaptive", action="store_true", help="Explicitly enable Adaptive score mode (reported separately from Strict)")
    parser.add_argument("--view", action="store_true", help="Launch live 3D viewer with contact-triggered audio")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to save full JSON evaluation report")
    args = parser.parse_args()

    policy_mod, code_bytes, data_bytes, policy_sha = load_policy_module(args.policy)
    if hasattr(policy_mod, "POLICY_FLAGS"):
        policy_mod.POLICY_FLAGS["adaptive_mode"] = bool(args.adaptive)
    midi_files = _resolve_suite_files(args.suite)
    perturbations = [PerturbationSpec()]
    if args.perturb:
        perturbations.extend(build_perturbation_suite(seed=EVAL_CONFIG.seed))

    all_results: list[PieceEvalMetrics] = []
    for mfile in midi_files:
        score, _diag = load_midi_score(mfile, prep_time_s=EVAL_CONFIG.prep_time_s, strict=True)
        for p_spec in perturbations:
            res = evaluate_score_in_sim(
                policy_mod=policy_mod,
                score=score,
                piece_name=mfile.stem,
                policy_code_bytes=code_bytes,
                policy_data_bytes=data_bytes,
                perturbation=p_spec,
                view=args.view,
                cfg=EVAL_CONFIG,
            )
            all_results.append(res)

    _print_report_table(all_results, args.policy, policy_sha)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "eval_config": asdict(EVAL_CONFIG),
            "model_fingerprint": compute_model_fingerprint(),
            "policy_file": str(args.policy),
            "policy_sha256": policy_sha,
            "suite": args.suite,
            "results": [asdict(r) for r in all_results],
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved full JSON report to {args.json}")


if __name__ == "__main__":
    main()
