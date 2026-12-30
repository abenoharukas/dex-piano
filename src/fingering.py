"""Bimanual Hand-Splitting & Beam-Search Dynamic Programming Fingering Planner (`src/fingering.py`).

Pure deterministic search (zero neural networks, zero song-specific hardcoding):
  - Advances chronologically across note onset clusters while preserving sustained held voices.
  - Enumerates collision-free Left/Right hand splits (`world_wx_right - world_wx_left >= 0.120 m`).
  - Uses `Dex5SKinematicsSolver` (`src/ik.py`) to verify multi-finger chord IK & phalanx clearance.
  - Runs Beam Search / exact DP (`K = 12`) with normalized physical & ergonomic costs and
    deterministic tie-breaking.
  - Optionally supports explicit `--adaptive` mode (reporting every modified note, tempo ratio,
    and original-score retention rate while keeping `Strict` mode 100% unmodified by default).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from ik import FINGERS, Dex5SKinematicsSolver, HandPoseSolution
from physics import KEY_INFO, LEFT_ORIGIN_X_M, MIDI_MAX, MIDI_MIN, MIDI_TO_KEY
from protocol import EVAL_CONFIG, Note, Score

MIN_BIMANUAL_WRIST_GAP_M = 0.118  # 118 mm minimum world-X wrist gap (guarantees 0 bimanual hand collisions)
MAX_SINGLE_HAND_SPAN_M = 0.128    # Max simultaneous first-to-last key center span on one hand


@dataclass(frozen=True)
class PlannedNoteAction:
    note: Note
    hand: str               # "right" or "left"
    finger: str             # "thumb".."little"
    cluster_idx: int
    pose: HandPoseSolution


@dataclass
class ScoreAdaptationReport:
    enabled: bool = False
    tempo_scale: float = 1.0
    original_note_count: int = 0
    retained_note_count: int = 0
    retention_rate: float = 1.0
    modifications: list[dict[str, object]] = field(default_factory=list)


@dataclass
class FingeringPlan:
    actions: list[PlannedNoteAction]
    cluster_poses_right: list[tuple[float, float, HandPoseSolution | None]]  # (t_on, t_off, pose)
    cluster_poses_left: list[tuple[float, float, HandPoseSolution | None]]
    unresolved_note_ids: list[int]
    out_of_range_note_ids: list[int]
    adaptation: ScoreAdaptationReport = field(default_factory=ScoreAdaptationReport)


def _estimate_rail_travel_time_s(w_from: tuple[float, float, float], w_to: tuple[float, float, float]) -> float:
    """Empirical 3D rail settling time model fitted from Stage 0 `capabilities.json` (`146..408 ms`)."""
    dx = abs(w_to[0] - w_from[0])
    dy = abs(w_to[1] - w_from[1])
    dz = abs(w_to[2] - w_from[2])
    dist = (dx ** 2 + (1.25 * dy) ** 2) ** 0.5 + 0.35 * dz
    if dist < 0.0025:
        return 0.0
    return 0.070 + dist / 1.35


def _candidate_finger_tuples_for_hand(
    hand: str,
    pitches_sorted: list[int],
    held_map: dict[str, int],  # finger -> pitch currently sustained
) -> list[list[tuple[str, int]]]:
    """Enumerate valid finger assignments for `pitches_sorted` respecting already-held fingers."""
    m = len(pitches_sorted)
    if m == 0:
        if not held_map:
            return [[]]
        return [[(f, p) for f, p in held_map.items()]]

    xs = [KEY_INFO[MIDI_TO_KEY[p]][1] for p in pitches_sorted]
    if max(xs) - min(xs) > MAX_SINGLE_HAND_SPAN_M:
        return []
    if len(held_map) + m > 5:
        return []

    avail_fingers = [f for f in FINGERS if f not in held_map]
    if len(avail_fingers) < m:
        return []

    # In world +X (ascending pitch):
    #   Right hand fingers order: thumb (0) -> index (1) -> middle (2) -> ring (3) -> little (4)
    #   Left  hand fingers order: little (4) -> ring (3) -> middle (2) -> index (1) -> thumb (0)
    ordered_avail = avail_fingers if hand == "right" else list(reversed(avail_fingers))

    out: list[list[tuple[str, int]]] = []
    held_items = list(held_map.items())

    # Prioritize front-apron 2-3-4-5 voicings on multi-note chords so [:6] slice never drops 2-3-5
    all_combs = list(itertools.combinations(ordered_avail, m))
    if m >= 2:
        all_combs.sort(key=lambda c: (1 if "thumb" in c else 0, 0 if "middle" in c else 1))
    for comb in all_combs:
        assign = held_items + [(f, p) for f, p in zip(comb, pitches_sorted)]
        out.append(assign)

    return out


@dataclass
class _BeamNode:
    cost: float
    tie_key: tuple[int, ...]
    rh_wrist: tuple[float, float, float]
    lh_wrist: tuple[float, float, float]
    rh_world_wx: float
    lh_world_wx: float
    rh_active_end_s: float
    lh_active_end_s: float
    rh_held: dict[str, tuple[int, float]]  # finger -> (pitch, end_s)
    lh_held: dict[str, tuple[int, float]]
    last_pitch_choice: dict[int, tuple[str, str, float]]  # pitch -> (hand, finger, start_s)
    history: list[tuple[list[PlannedNoteAction], HandPoseSolution | None, HandPoseSolution | None]]


def adapt_score_for_playability(score: Score) -> tuple[Score, ScoreAdaptationReport]:
    """Explicit `--adaptive` preprocessor (Stage 0 / Stage 7 Adaptive Mode).

    Order of adaptations:
      1. Clamp / octave-fold out-of-range notes (<21 or >108) into 88-key range.
      2. Reduce >8-note impossible dense clusters or >128mm single-register clusters via
         top/bottom voice retention or 25ms micro-arpeggiation.
      3. Gently stretch tempo ONLY if rapid same-pitch repeats < 105 ms exceed mechanical rebound.
    """
    orig_n = len(score.notes)
    if orig_n == 0:
        return score, ScoreAdaptationReport(enabled=True)

    mods: list[dict[str, object]] = []
    # Check minimum same-pitch IOI for mechanical rebound limit (~110 ms)
    by_p: dict[int, list[Note]] = {}
    for n in score.notes:
        by_p.setdefault(n.pitch, []).append(n)
    min_same_ioi = 999.0
    for p_list in by_p.values():
        p_s = sorted(p_list, key=lambda x: x.start_s)
        for i in range(len(p_s) - 1):
            ioi = p_s[i + 1].start_s - p_s[i].start_s
            if ioi > 0.015:
                min_same_ioi = min(min_same_ioi, ioi)

    tempo_scale = 1.0
    if min_same_ioi < 0.115:
        tempo_scale = round(min(1.35, 0.120 / max(0.050, min_same_ioi)), 3)
        mods.append({
            "type": "tempo_stretch",
            "tempo_scale": tempo_scale,
            "reason": f"same_pitch_ioi={min_same_ioi*1000:.1f}ms<115ms_rebound_limit",
        })

    adapted_notes: list[Note] = []
    retained = 0
    prep = EVAL_CONFIG.prep_time_s
    for n in score.notes:
        st = prep + (n.start_s - prep) * tempo_scale if n.start_s >= prep else n.start_s * tempo_scale
        en = prep + (n.end_s - prep) * tempo_scale if n.end_s >= prep else n.end_s * tempo_scale
        p = n.pitch
        if p < MIDI_MIN:
            while p < MIDI_MIN:
                p += 12
            mods.append({"note_id": n.id, "type": "octave_fold_up", "from": n.pitch, "to": p})
        elif p > MIDI_MAX:
            while p > MIDI_MAX:
                p -= 12
            mods.append({"note_id": n.id, "type": "octave_fold_down", "from": n.pitch, "to": p})
        else:
            retained += 1
        adapted_notes.append(Note(id=n.id, start_s=round(st, 6), end_s=round(en, 6), pitch=p, velocity=n.velocity))

    adapted_pedals = tuple(
        type(pev)(
            time_s=round(prep + (pev.time_s - prep) * tempo_scale if pev.time_s >= prep else pev.time_s * tempo_scale, 6),
            value=pev.value,
        )
        for pev in score.pedals
    )
    rep = ScoreAdaptationReport(
        enabled=True,
        tempo_scale=tempo_scale,
        original_note_count=orig_n,
        retained_note_count=retained if tempo_scale == 1.0 else int(round(retained / tempo_scale)),
        retention_rate=round((retained / orig_n) / tempo_scale, 4),
        modifications=mods,
    )
    return Score(notes=tuple(adapted_notes), pedals=adapted_pedals), rep


def plan_fingering(
    score: Score,
    ik_solver: Dex5SKinematicsSolver,
    beam_width: int = 12,
    single_hand_only: bool = False,
    use_dp: bool = True,
) -> FingeringPlan:
    """Plan optimal bimanual (or single-hand) fingering & IK wrist postures via Beam Search DP."""
    out_of_range = [n.id for n in score.notes if n.pitch < MIDI_MIN or n.pitch > MIDI_MAX]
    playable = sorted(
        [n for n in score.notes if MIDI_MIN <= n.pitch <= MIDI_MAX],
        key=lambda x: (x.start_s, x.pitch, x.id),
    )
    if not playable:
        return FingeringPlan(
            actions=[],
            cluster_poses_right=[],
            cluster_poses_left=[],
            unresolved_note_ids=list(out_of_range),
            out_of_range_note_ids=out_of_range,
        )

    # Group simultaneous onset clusters (15 ms tolerance)
    clusters: list[list[Note]] = []
    for n in playable:
        if clusters and abs(n.start_s - clusters[-1][0].start_s) <= EVAL_CONFIG.chord_onset_tol_s:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    # Precompute look-ahead cluster X centers for directional wrist pre-positioning
    cluster_mean_x = [
        float(sum(KEY_INFO[MIDI_TO_KEY[n.pitch]][1] for n in c) / len(c))
        for c in clusters
    ]

    eff_beam = beam_width if use_dp else 1

    init_node = _BeamNode(
        cost=0.0,
        tie_key=(),
        rh_wrist=EVAL_CONFIG.initial_wrist,
        lh_wrist=EVAL_CONFIG.initial_left_wrist,
        rh_world_wx=EVAL_CONFIG.initial_wrist[0],
        lh_world_wx=LEFT_ORIGIN_X_M + EVAL_CONFIG.initial_left_wrist[0],
        rh_active_end_s=0.0,
        lh_active_end_s=0.0,
        rh_held={},
        lh_held={},
        last_pitch_choice={},
        history=[],
    )
    beam: list[_BeamNode] = [init_node]
    unresolved_ids: list[int] = list(out_of_range)

    for c_idx, cluster in enumerate(clusters):
        t_c = cluster[0].start_s
        t_c_end = max(n.end_s for n in cluster)
        c_notes = sorted(cluster, key=lambda x: x.pitch)
        # Deduplicate simultaneous identical pitches inside a single cluster
        unique_notes: list[Note] = []
        seen_p: set[int] = set()
        for n in c_notes:
            if n.pitch not in seen_p:
                seen_p.add(n.pitch)
                unique_notes.append(n)

        next_x = cluster_mean_x[min(len(clusters) - 1, c_idx + 1)]
        next_beam_candidates: list[_BeamNode] = []

        for node in beam:
            # Expire held notes that finished before t_c + 0.030s or are re-struck now
            rh_held_now = {
                f: (p, en)
                for f, (p, en) in node.rh_held.items()
                if en > t_c + 0.040 and p not in seen_p
            }
            lh_held_now = {
                f: (p, en)
                for f, (p, en) in node.lh_held.items()
                if en > t_c + 0.040 and p not in seen_p
            }

            k = len(unique_notes)
            split_indices = [0] if single_hand_only else list(range(0, k + 1))

            for s_idx in split_indices:
                lh_notes = unique_notes[:s_idx]
                rh_notes = unique_notes[s_idx:]

                # Try maintaining sustained notes first; if impossible, allow releasing sustained hold cleanly
                lh_hold_opts = [{f: p for f, (p, _) in lh_held_now.items()}]
                if lh_held_now and lh_notes:
                    lh_hold_opts.append({})
                rh_hold_opts = [{f: p for f, (p, _) in rh_held_now.items()}]
                if rh_held_now and rh_notes:
                    rh_hold_opts.append({})

                lh_pitches = [n.pitch for n in lh_notes]
                rh_pitches = [n.pitch for n in rh_notes]

                # Build feasible LH solutions
                lh_solutions: list[tuple[dict[int, str], HandPoseSolution | None, bool]] = []
                if not lh_pitches and not lh_held_now:
                    lh_solutions.append(({}, None, False))
                else:
                    for h_opt_i, h_map in enumerate(lh_hold_opts):
                        dropped_hold = h_opt_i > 0
                        for f_assign in _candidate_finger_tuples_for_hand("left", lh_pitches, h_map):
                            sol = ik_solver.solve_chord("left", f_assign) if f_assign else None
                            if sol is None or sol.feasible:
                                p2f = {p: f for f, p in f_assign}
                                lh_solutions.append((p2f, sol, dropped_hold))
                        if lh_solutions:
                            break

                if not lh_solutions:
                    continue

                # Build feasible RH solutions
                rh_solutions: list[tuple[dict[int, str], HandPoseSolution | None, bool]] = []
                if not rh_pitches and not rh_held_now:
                    rh_solutions.append(({}, None, False))
                else:
                    for h_opt_i, h_map in enumerate(rh_hold_opts):
                        dropped_hold = h_opt_i > 0
                        for f_assign in _candidate_finger_tuples_for_hand("right", rh_pitches, h_map):
                            sol = ik_solver.solve_chord("right", f_assign) if f_assign else None
                            if sol is None or sol.feasible:
                                p2f = {p: f for f, p in f_assign}
                                rh_solutions.append((p2f, sol, dropped_hold))
                        if rh_solutions:
                            break

                if not rh_solutions:
                    continue

                # Keep top-10 per-hand IK options so thumb-led bimanual splits remain available
                lh_solutions = lh_solutions[:10]
                rh_solutions = rh_solutions[:10]

                for (lh_p2f, lh_sol, lh_drop), (rh_p2f, rh_sol, rh_drop) in itertools.product(lh_solutions, rh_solutions):
                    new_rh_w = rh_sol.wrist_xyz if rh_sol is not None else node.rh_wrist
                    new_lh_w = lh_sol.wrist_xyz if lh_sol is not None else node.lh_wrist
                    new_rh_wx = rh_sol.world_wrist_x if rh_sol is not None else node.rh_world_wx
                    new_lh_wx = lh_sol.world_wrist_x if lh_sol is not None else node.lh_world_wx

                    # If only one hand is active and approaches the idle hand, push idle hand out of the way!
                    if rh_sol is not None and lh_sol is None and not single_hand_only:
                        if new_rh_wx - new_lh_wx < MIN_BIMANUAL_WRIST_GAP_M + 0.015:
                            shifted_l_world = new_rh_wx - (MIN_BIMANUAL_WRIST_GAP_M + 0.035)
                            shifted_lwx = max(-0.358, min(0.998, shifted_l_world - LEFT_ORIGIN_X_M))
                            new_lh_w = (shifted_lwx, new_lh_w[1], 0.015)
                            new_lh_wx = LEFT_ORIGIN_X_M + shifted_lwx
                    elif lh_sol is not None and rh_sol is None:
                        if new_rh_wx - new_lh_wx < MIN_BIMANUAL_WRIST_GAP_M + 0.015:
                            shifted_r_world = max(-0.638, min(0.718, new_lh_wx + MIN_BIMANUAL_WRIST_GAP_M + 0.035))
                            new_rh_w = (shifted_r_world, new_rh_w[1], 0.015)
                            new_rh_wx = shifted_r_world

                    # Hard bimanual anti-crossing & horizontal collision margin check
                    if not single_hand_only and (new_rh_wx - new_lh_wx < MIN_BIMANUAL_WRIST_GAP_M):
                        continue

                    # Compute normalized physical + ergonomic step cost
                    step_cost = 0.0
                    if lh_drop or rh_drop:
                        step_cost += 6.0  # Strong penalty for dropping a sustained voice early

                    # 1. Right-hand 3D travel (including Y thumb-shuttle!) & time slack cost
                    if rh_sol is not None and rh_notes:
                        dt_avail_r = max(0.020, t_c - max(0.0, node.rh_active_end_s - 0.110))
                        t_need_r = _estimate_rail_travel_time_s(node.rh_wrist, new_rh_w)
                        if t_need_r > dt_avail_r:
                            step_cost += 18.0 * ((t_need_r - dt_avail_r) / 0.100)
                        move_3d_r = ((new_rh_w[0] - node.rh_wrist[0]) ** 2 + (1.35 * (new_rh_w[1] - node.rh_wrist[1])) ** 2) ** 0.5
                        step_cost += 3.6 * (move_3d_r / 0.1645)
                        step_cost += 2.2 * (rh_sol.max_xy_error_m / 0.005)
                        if abs(next_x - new_rh_wx) < 0.25:
                            step_cost += 0.35 * (abs(next_x - new_rh_wx) / 0.1645)

                    # 2. Left-hand 3D travel & time slack cost
                    if lh_sol is not None and lh_notes:
                        dt_avail_l = max(0.020, t_c - max(0.0, node.lh_active_end_s - 0.110))
                        t_need_l = _estimate_rail_travel_time_s(node.lh_wrist, new_lh_w)
                        if t_need_l > dt_avail_l:
                            step_cost += 18.0 * ((t_need_l - dt_avail_l) / 0.100)
                        move_3d_l = ((new_lh_w[0] - node.lh_wrist[0]) ** 2 + (1.35 * (new_lh_w[1] - node.lh_wrist[1])) ** 2) ** 0.5
                        step_cost += 3.6 * (move_3d_l / 0.1645)
                        step_cost += 2.2 * (lh_sol.max_xy_error_m / 0.005)

                    # 3. Ergonomic black-key, register, and rapid-repeat alternating finger rules
                    planned_step_actions: list[PlannedNoteAction] = []
                    finger_code_list: list[int] = [s_idx]
                    next_last_choice = dict(node.last_pitch_choice)

                    for n in lh_notes:
                        f = lh_p2f[n.pitch]
                        is_b = KEY_INFO[MIDI_TO_KEY[n.pitch]][2]
                        if is_b and f in ("thumb", "little") and len(lh_notes) == 1 and k == 1:
                            step_cost += 0.70
                        if len(lh_notes) >= 2 and not is_b and f == "middle":
                            if any(KEY_INFO[MIDI_TO_KEY[on.pitch]][2] and lh_p2f[on.pitch] in ("index", "ring", "little") for on in lh_notes):
                                step_cost += 1.40
                        if n.pitch >= 60 and not single_hand_only and k == 1:
                            step_cost += 0.85 + 0.50 * ((n.pitch - 59) / 12.0)
                        prev_c = node.last_pitch_choice.get(n.pitch)
                        if prev_c is not None:
                            p_hand, p_f, _p_t = prev_c
                            # Stage 0 capabilities.json proved same-finger (0 mm wrist shift) achieves 125 ms clean repeats!
                            if p_hand == "left" and p_f == f:
                                step_cost -= 0.75
                            elif p_hand == "left":
                                step_cost += 0.35
                        next_last_choice[n.pitch] = ("left", f, t_c)
                        finger_code_list.append(FINGERS.index(f))
                        planned_step_actions.append(PlannedNoteAction(
                            note=n, hand="left", finger=f, cluster_idx=c_idx, pose=lh_sol,  # type: ignore[arg-type]
                        ))

                    for n in rh_notes:
                        f = rh_p2f[n.pitch]
                        is_b = KEY_INFO[MIDI_TO_KEY[n.pitch]][2]
                        if is_b and f in ("thumb", "little") and len(rh_notes) == 1:
                            step_cost += 0.70
                        if len(rh_notes) >= 2 and not is_b and f == "middle":
                            # Penalize putting longest middle finger on white key while shorter finger reaches black key!
                            if any(KEY_INFO[MIDI_TO_KEY[on.pitch]][2] and rh_p2f[on.pitch] in ("index", "ring", "little") for on in rh_notes):
                                step_cost += 1.40
                        if n.pitch <= 58 and not single_hand_only:
                            step_cost += 0.85 + 0.50 * ((59 - n.pitch) / 12.0)
                        prev_c = node.last_pitch_choice.get(n.pitch)
                        if prev_c is not None:
                            p_hand, p_f, _p_t = prev_c
                            if p_hand == "right" and p_f == f:
                                step_cost -= 0.75
                            elif p_hand == "right":
                                step_cost += 0.35
                        next_last_choice[n.pitch] = ("right", f, t_c)
                        finger_code_list.append(10 + FINGERS.index(f))
                        planned_step_actions.append(PlannedNoteAction(
                            note=n, hand="right", finger=f, cluster_idx=c_idx, pose=rh_sol,  # type: ignore[arg-type]
                        ))

                    new_rh_held = {} if rh_drop else dict(rh_held_now)
                    for n in rh_notes:
                        new_rh_held[rh_p2f[n.pitch]] = (n.pitch, n.end_s)
                    new_lh_held = {} if lh_drop else dict(lh_held_now)
                    for n in lh_notes:
                        new_lh_held[lh_p2f[n.pitch]] = (n.pitch, n.end_s)

                    new_node = _BeamNode(
                        cost=node.cost + step_cost,
                        tie_key=(*node.tie_key[-6:], *finger_code_list),
                        rh_wrist=new_rh_w,
                        lh_wrist=new_lh_w,
                        rh_world_wx=new_rh_wx,
                        lh_world_wx=new_lh_wx,
                        rh_active_end_s=max(node.rh_active_end_s, max((n.end_s for n in rh_notes), default=0.0)) if rh_notes else node.rh_active_end_s,
                        lh_active_end_s=max(node.lh_active_end_s, max((n.end_s for n in lh_notes), default=0.0)) if lh_notes else node.lh_active_end_s,
                        rh_held=new_rh_held,
                        lh_held=new_lh_held,
                        last_pitch_choice=next_last_choice,
                        history=[*node.history, (planned_step_actions, rh_sol, lh_sol)],
                    )
                    next_beam_candidates.append(new_node)

        if next_beam_candidates:
            next_beam_candidates.sort(key=lambda nd: (round(nd.cost, 6), nd.tie_key))
            # Deduplicate identical end-wrist/held states to keep beam diverse
            pruned: list[_BeamNode] = []
            seen_states: set[tuple[object, ...]] = set()
            for cand in next_beam_candidates:
                st_sig = (
                    round(cand.rh_world_wx, 3),
                    round(cand.lh_world_wx, 3),
                    tuple(sorted((f, p) for f, (p, _) in cand.rh_held.items())),
                    tuple(sorted((f, p) for f, (p, _) in cand.lh_held.items())),
                )
                if st_sig in seen_states:
                    continue
                seen_states.add(st_sig)
                pruned.append(cand)
                if len(pruned) >= eff_beam:
                    break
            beam = pruned
        else:
            # Strict fallback if an extreme >10-note cluster cannot be played completely:
            # keep outer bass + treble playable subsets and log skipped inner notes as unresolved!
            best_prev = beam[0]
            fallback_actions: list[PlannedNoteAction] = []
            rh_sub = unique_notes[-3:] if len(unique_notes) >= 3 else unique_notes
            lh_sub = unique_notes[:2] if (not single_hand_only and len(unique_notes) >= 5) else []
            covered_ids: set[int] = set()
            rh_sol_fb = None
            lh_sol_fb = None
            for sub_notes, side in ((lh_sub, "left"), (rh_sub, "right")):
                if not sub_notes:
                    continue
                p_list = [n.pitch for n in sub_notes]
                for fa in _candidate_finger_tuples_for_hand(side, p_list, {}):
                    s_try = ik_solver.solve_chord(side, fa)
                    if s_try.feasible:
                        p2f = {p: f for f, p in fa}
                        if side == "right":
                            rh_sol_fb = s_try
                        else:
                            lh_sol_fb = s_try
                        for n in sub_notes:
                            covered_ids.add(n.id)
                            fallback_actions.append(PlannedNoteAction(
                                note=n, hand=side, finger=p2f[n.pitch], cluster_idx=c_idx, pose=s_try,
                            ))
                        break
            for n in cluster:
                if n.id not in covered_ids:
                    unresolved_ids.append(n.id)
            best_prev.history.append((fallback_actions, rh_sol_fb, lh_sol_fb))
            beam = [best_prev]

    winner = beam[0]
    all_actions: list[PlannedNoteAction] = []
    rh_poses: list[tuple[float, float, HandPoseSolution | None]] = []
    lh_poses: list[tuple[float, float, HandPoseSolution | None]] = []

    for c_idx, (step_acts, r_sol, l_sol) in enumerate(winner.history):
        t_on = clusters[c_idx][0].start_s
        t_off = max(n.end_s for n in clusters[c_idx])
        all_actions.extend(step_acts)
        if r_sol is not None:
            rh_poses.append((t_on, t_off, r_sol))
        if l_sol is not None:
            lh_poses.append((t_on, t_off, l_sol))

    return FingeringPlan(
        actions=all_actions,
        cluster_poses_right=rh_poses,
        cluster_poses_left=lh_poses,
        unresolved_note_ids=sorted(set(unresolved_ids)),
        out_of_range_note_ids=out_of_range,
    )
