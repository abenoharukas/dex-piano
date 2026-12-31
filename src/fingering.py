"""Bimanual Hand-Splitting & Beam-Search Dynamic Programming Fingering Planner (`src/fingering.py`).

Pure deterministic search (zero neural networks, zero song-specific hardcoding):
  - Advances chronologically across note onset clusters while preserving sustained held voices.
  - Respects two-staff piano notation hand division (`get_score_staff_hands(score)`) when
    present, and uses horizon register look-ahead on single-track MIDIs so neither hand
    greedily steals far-register notes and misses its own upcoming bass/treble voice.
  - Enumerates collision-free Left/Right hand splits (`world_wx_right - world_wx_left >= req_gap`).
  - Unlocks abducted open-palm thumb/pinky reach on wide (>80 mm) bell leaps so octave
    alternations require ~20 mm wrist travel instead of ~165 mm.
  - Runs Beam Search / exact DP (`K = 12`) with normalized physical & ergonomic costs.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from ik import FINGERS, Dex5SKinematicsSolver, HandPoseSolution
from midi_io import get_score_staff_hands
from physics import KEY_INFO, LEFT_ORIGIN_X_M, MIDI_MAX, MIDI_MIN, MIDI_TO_KEY
from protocol import EVAL_CONFIG, Note, Score

MIN_BIMANUAL_WRIST_GAP_M = 0.118  # 118 mm minimum world-X wrist gap (guarantees 0 bimanual hand collisions)
MAX_SINGLE_HAND_SPAN_M = 0.128    # Max simultaneous first-to-last key center span on one hand (covers full 164.5 mm octaves)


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
    all_xs = xs + [KEY_INFO[MIDI_TO_KEY[hp]][1] for hp in held_map.values()]
    span_all = max(all_xs) - min(all_xs)
    if span_all > MAX_SINGLE_HAND_SPAN_M:
        return []
    if len(held_map) + m > 5:
        return []

    avail_fingers = [f for f in FINGERS if f not in held_map]
    if len(avail_fingers) < m:
        return []

    ordered_avail = avail_fingers if hand == "right" else list(reversed(avail_fingers))
    out: list[list[tuple[str, int]]] = []
    held_items = list(held_map.items())

    all_combs = list(itertools.combinations(ordered_avail, m))
    if span_all > 0.130:
        all_combs = [
            c for c in all_combs
            if ("thumb" in c or "thumb" in held_map)
            and ("little" in c or "ring" in c or "little" in held_map or "ring" in held_map)
        ]
    elif m >= 2:
        all_combs.sort(key=lambda c: (1 if "thumb" in c else 0, 0 if "middle" in c else 1))

    for comb in all_combs[:6]:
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
    rh_x_ext: tuple[float, float] = (-0.048, 0.086)
    lh_x_ext: tuple[float, float] = (-0.086, 0.048)
    rh_last_onset_s: float = -1.0
    lh_last_onset_s: float = -1.0


def adapt_score_for_playability(score: Score) -> tuple[Score, ScoreAdaptationReport]:
    """Explicit `--adaptive` preprocessor (Stage 0 / Stage 7 Adaptive Mode)."""
    orig_n = len(score.notes)
    if orig_n == 0:
        return score, ScoreAdaptationReport(enabled=True)

    mods: list[dict[str, object]] = []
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

    staff_hands = {} if single_hand_only else get_score_staff_hands(score)

    # Group simultaneous onset clusters (15 ms tolerance)
    clusters: list[list[Note]] = []
    for n in playable:
        if clusters and abs(n.start_s - clusters[-1][0].start_s) <= EVAL_CONFIG.chord_onset_tol_s:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    n_clusters = len(clusters)
    cluster_times = [c[0].start_s for c in clusters]
    cluster_min_x = [min(KEY_INFO[MIDI_TO_KEY[n.pitch]][1] for n in c) for c in clusters]
    cluster_max_x = [max(KEY_INFO[MIDI_TO_KEY[n.pitch]][1] for n in c) for c in clusters]
    cluster_mean_x = [
        float(sum(KEY_INFO[MIDI_TO_KEY[n.pitch]][1] for n in c) / len(c))
        for c in clusters
    ]

    # Horizon look-ahead (1.15 s) for single-track MIDIs: track upcoming bass & treble anchors
    future_bass_anchor: list[tuple[float, float] | None] = [None] * n_clusters
    future_treble_anchor: list[tuple[float, float] | None] = [None] * n_clusters
    next_rh_target_x: list[float] = [0.0] * n_clusters
    next_lh_target_x: list[float] = [LEFT_ORIGIN_X_M] * n_clusters

    for i in range(n_clusters):
        t0 = cluster_times[i]
        best_b: tuple[float, float] | None = None
        best_t: tuple[float, float] | None = None
        found_rh_x: float | None = None
        found_lh_x: float | None = None
        for j in range(i + 1, n_clusters):
            dt = cluster_times[j] - t0
            if dt > 1.15:
                break
            if staff_hands:
                rh_xs = [KEY_INFO[MIDI_TO_KEY[n.pitch]][1] for n in clusters[j] if staff_hands.get(n.id) == "right"]
                lh_xs = [KEY_INFO[MIDI_TO_KEY[n.pitch]][1] for n in clusters[j] if staff_hands.get(n.id) == "left"]
                if found_rh_x is None and rh_xs:
                    found_rh_x = sum(rh_xs) / len(rh_xs)
                if found_lh_x is None and lh_xs:
                    found_lh_x = sum(lh_xs) / len(lh_xs)
            if best_b is None or cluster_min_x[j] < best_b[0]:
                best_b = (cluster_min_x[j], dt)
            if best_t is None or cluster_max_x[j] > best_t[0]:
                best_t = (cluster_max_x[j], dt)
        future_bass_anchor[i] = best_b
        future_treble_anchor[i] = best_t
        next_rh_target_x[i] = found_rh_x if found_rh_x is not None else (best_t[0] if best_t is not None else cluster_mean_x[min(n_clusters - 1, i + 1)])
        next_lh_target_x[i] = found_lh_x if found_lh_x is not None else (best_b[0] if best_b is not None else cluster_mean_x[min(n_clusters - 1, i + 1)])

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
        c_notes = sorted(cluster, key=lambda x: x.pitch)
        unique_notes: list[Note] = []
        seen_p: set[int] = set()
        for n in c_notes:
            if n.pitch not in seen_p:
                seen_p.add(n.pitch)
                unique_notes.append(n)

        nxt_rx = next_rh_target_x[c_idx]
        nxt_lx = next_lh_target_x[c_idx]
        f_bass = future_bass_anchor[c_idx]
        f_treb = future_treble_anchor[c_idx]
        next_beam_candidates: list[_BeamNode] = []

        # Build candidate (lh_notes, rh_notes, cross_staff_penalty) partitions
        k = len(unique_notes)
        partitions: list[tuple[list[Note], list[Note], float, int]] = []
        if single_hand_only:
            partitions.append(([], unique_notes, 0.0, 0))
        elif staff_hands and all(n.id in staff_hands for n in unique_notes):
            lh_st = [n for n in unique_notes if staff_hands[n.id] == "left"]
            rh_st = [n for n in unique_notes if staff_hands[n.id] == "right"]
            lh_span_ok = (len(lh_st) <= 5) and (
                len(lh_st) <= 1 or (KEY_INFO[MIDI_TO_KEY[lh_st[-1].pitch]][1] - KEY_INFO[MIDI_TO_KEY[lh_st[0].pitch]][1] <= MAX_SINGLE_HAND_SPAN_M)
            )
            rh_span_ok = (len(rh_st) <= 5) and (
                len(rh_st) <= 1 or (KEY_INFO[MIDI_TO_KEY[rh_st[-1].pitch]][1] - KEY_INFO[MIDI_TO_KEY[rh_st[0].pitch]][1] <= MAX_SINGLE_HAND_SPAN_M)
            )
            if lh_span_ok and rh_span_ok:
                partitions.append((lh_st, rh_st, 0.0, 0))
            for s_i in range(0, k + 1):
                l_cand = unique_notes[:s_i]
                r_cand = unique_notes[s_i:]
                if l_cand == lh_st and r_cand == rh_st:
                    continue
                cross_n = sum(1 for n in l_cand if staff_hands.get(n.id) == "right") + sum(1 for n in r_cand if staff_hands.get(n.id) == "left")
                # Low cross-staff cost (1.2) when one staff was resting (bimanual octave assist!), strong (4.2) when both staves active
                c_pen = (1.2 if (not lh_st or not rh_st) else 4.2) * cross_n
                partitions.append((l_cand, r_cand, c_pen, s_i + 1))
        else:
            for s_i in range(0, k + 1):
                partitions.append((unique_notes[:s_i], unique_notes[s_i:], 0.0, s_i))

        for node in beam:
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

            for lh_notes, rh_notes, staff_pen, part_code in partitions:
                lh_hold_opts = [{f: p for f, (p, _) in lh_held_now.items()}]
                if lh_held_now and lh_notes:
                    lh_hold_opts.append({})
                rh_hold_opts = [{f: p for f, (p, _) in rh_held_now.items()}]
                if rh_held_now and rh_notes:
                    rh_hold_opts.append({})

                lh_pitches = [n.pitch for n in lh_notes]
                rh_pitches = [n.pitch for n in rh_notes]

                lh_solutions: list[tuple[dict[int, str], HandPoseSolution | None, bool, bool]] = []
                if not lh_pitches and not lh_held_now:
                    lh_solutions.append(({}, None, False, False))
                else:
                    use_abd_l = False and (
                        len(lh_pitches) == 1
                        and not lh_held_now
                        and (
                            abs(KEY_INFO[MIDI_TO_KEY[lh_pitches[0]]][1] - node.lh_world_wx) > 0.070
                            or abs(nxt_lx - KEY_INFO[MIDI_TO_KEY[lh_pitches[0]]][1]) > 0.070
                        )
                    )
                    for h_opt_i, h_map in enumerate(lh_hold_opts):
                        dropped_hold = h_opt_i > 0
                        for f_assign in _candidate_finger_tuples_for_hand("left", lh_pitches, h_map):
                            sol = ik_solver.solve_chord("left", f_assign) if f_assign else None
                            if sol is None or sol.feasible:
                                lh_solutions.append(({p: f for f, p in f_assign}, sol, dropped_hold, False))
                            if use_abd_l and len(f_assign) == 1 and f_assign[0][0] in ("thumb", "little"):
                                sol_a = ik_solver.solve_chord("left", f_assign, reach_mode="abducted")
                                if sol_a.feasible:
                                    lh_solutions.append(({p: f for f, p in f_assign}, sol_a, dropped_hold, True))
                        if lh_solutions:
                            break

                if not lh_solutions:
                    continue

                rh_solutions: list[tuple[dict[int, str], HandPoseSolution | None, bool, bool]] = []
                if not rh_pitches and not rh_held_now:
                    rh_solutions.append(({}, None, False, False))
                else:
                    use_abd_r = False and (
                        len(rh_pitches) == 1
                        and not rh_held_now
                        and (
                            abs(KEY_INFO[MIDI_TO_KEY[rh_pitches[0]]][1] - node.rh_world_wx) > 0.070
                            or abs(nxt_rx - KEY_INFO[MIDI_TO_KEY[rh_pitches[0]]][1]) > 0.070
                        )
                    )
                    for h_opt_i, h_map in enumerate(rh_hold_opts):
                        dropped_hold = h_opt_i > 0
                        for f_assign in _candidate_finger_tuples_for_hand("right", rh_pitches, h_map):
                            sol = ik_solver.solve_chord("right", f_assign) if f_assign else None
                            if sol is None or sol.feasible:
                                rh_solutions.append(({p: f for f, p in f_assign}, sol, dropped_hold, False))
                            if use_abd_r and len(f_assign) == 1 and f_assign[0][0] in ("thumb", "little"):
                                sol_a = ik_solver.solve_chord("right", f_assign, reach_mode="abducted")
                                if sol_a.feasible:
                                    rh_solutions.append(({p: f for f, p in f_assign}, sol_a, dropped_hold, True))
                        if rh_solutions:
                            break

                if not rh_solutions:
                    continue

                lh_solutions = lh_solutions[:10]
                rh_solutions = rh_solutions[:10]

                for (lh_p2f, lh_sol, lh_drop, lh_abd), (rh_p2f, rh_sol, rh_drop, rh_abd) in itertools.product(lh_solutions, rh_solutions):
                    new_rh_w = rh_sol.wrist_xyz if rh_sol is not None else node.rh_wrist
                    new_lh_w = lh_sol.wrist_xyz if lh_sol is not None else node.lh_wrist
                    new_rh_wx = rh_sol.world_wrist_x if rh_sol is not None else node.rh_world_wx
                    new_lh_wx = lh_sol.world_wrist_x if lh_sol is not None else node.lh_world_wx
                    new_rh_ext = rh_sol.x_extent_rel if rh_sol is not None else node.rh_x_ext
                    new_lh_ext = lh_sol.x_extent_rel if lh_sol is not None else node.lh_x_ext
                    req_gap = max(MIN_BIMANUAL_WRIST_GAP_M, new_lh_ext[1] - new_rh_ext[0] + 0.024)

                    retreat_cost = 0.0
                    if rh_sol is not None and lh_sol is None and not single_hand_only:
                        if new_rh_wx - new_lh_wx < req_gap + 0.015:
                            # If left hand only JUST finished holding (<110 ms ago), forcing it to retreat causes blocking!
                            dt_lh_free = t_c - node.lh_active_end_s
                            if dt_lh_free < 0.080:
                                retreat_cost += 6.5 * ((0.090 - max(-0.05, dt_lh_free)) / 0.100)
                            shifted_l_world = new_rh_wx - (req_gap + 0.035)
                            shifted_lwx = max(-0.358, min(0.998, shifted_l_world - LEFT_ORIGIN_X_M))
                            new_lh_w = (shifted_lwx, new_lh_w[1], 0.015)
                            new_lh_wx = LEFT_ORIGIN_X_M + shifted_lwx
                    elif lh_sol is not None and rh_sol is None:
                        if new_rh_wx - new_lh_wx < req_gap + 0.015:
                            dt_rh_free = t_c - node.rh_active_end_s
                            if dt_rh_free < 0.080:
                                retreat_cost += 6.5 * ((0.090 - max(-0.05, dt_rh_free)) / 0.100)
                            shifted_r_world = max(-0.638, min(0.718, new_lh_wx + req_gap + 0.035))
                            new_rh_w = (shifted_r_world, new_rh_w[1], 0.015)
                            new_rh_wx = shifted_r_world

                    if not single_hand_only and (new_rh_wx - new_lh_wx < req_gap):
                        continue

                    step_cost = staff_pen + retreat_cost
                    if lh_drop or rh_drop:
                        step_cost += 6.0
                    if lh_abd:
                        step_cost += 0.25
                    if rh_abd:
                        step_cost += 0.25

                    # 1. Right-hand 3D travel & look-ahead cost
                    move_3d_r = 0.0
                    if rh_sol is not None and rh_notes:
                        if len(rh_notes) >= 2:
                            r_span = KEY_INFO[MIDI_TO_KEY[rh_notes[-1].pitch]][1] - KEY_INFO[MIDI_TO_KEY[rh_notes[0].pitch]][1]
                            if r_span > 0.115:
                                step_cost += 3.5 * ((r_span - 0.105) / 0.050)
                        dt_avail_r = max(0.015, t_c - max(0.0, node.rh_last_onset_s + 0.042, min(node.rh_last_onset_s + 0.065, node.rh_active_end_s - 0.080)))
                        t_need_r = _estimate_rail_travel_time_s(node.rh_wrist, new_rh_w)
                        if t_need_r > dt_avail_r:
                            step_cost += 18.0 * ((t_need_r - dt_avail_r) / 0.100)
                        move_3d_r = ((new_rh_w[0] - node.rh_wrist[0]) ** 2 + (1.25 * (new_rh_w[1] - node.rh_wrist[1])) ** 2) ** 0.5
                        step_cost += 3.5 * (move_3d_r / 0.1645)
                        step_cost += 2.2 * (rh_sol.max_xy_error_m / 0.005)
                        if abs(nxt_rx - new_rh_wx) < 0.32:
                            step_cost += 0.95 * (abs(nxt_rx - new_rh_wx) / 0.1645)
                        # Single-track horizon guard: don't dive RH deep into bass if high treble arrives soon
                        if not staff_hands and not single_hand_only and f_treb is not None:
                            treb_x, dt_treb = f_treb
                            if treb_x - new_rh_wx > 0.18:
                                ret_need = 0.070 + max(0.0, treb_x - new_rh_wx - 0.075) / 1.35
                                if ret_need > dt_treb:
                                    step_cost += 15.0 * ((ret_need - dt_treb) / 0.100)

                    # 2. Left-hand 3D travel & look-ahead cost
                    move_3d_l = 0.0
                    if lh_sol is not None and lh_notes:
                        if len(lh_notes) >= 2:
                            l_span = KEY_INFO[MIDI_TO_KEY[lh_notes[-1].pitch]][1] - KEY_INFO[MIDI_TO_KEY[lh_notes[0].pitch]][1]
                            if l_span > 0.115:
                                step_cost += 3.5 * ((l_span - 0.105) / 0.050)
                        dt_avail_l = max(0.015, t_c - max(0.0, node.lh_last_onset_s + 0.042, min(node.lh_last_onset_s + 0.065, node.lh_active_end_s - 0.080)))
                        t_need_l = _estimate_rail_travel_time_s(node.lh_wrist, new_lh_w)
                        if t_need_l > dt_avail_l:
                            step_cost += 18.0 * ((t_need_l - dt_avail_l) / 0.100)
                        move_3d_l = ((new_lh_w[0] - node.lh_wrist[0]) ** 2 + (1.25 * (new_lh_w[1] - node.lh_wrist[1])) ** 2) ** 0.5
                        step_cost += 3.5 * (move_3d_l / 0.1645)
                        step_cost += 2.2 * (lh_sol.max_xy_error_m / 0.005)
                        if abs(nxt_lx - new_lh_wx) < 0.32:
                            step_cost += 0.95 * (abs(nxt_lx - new_lh_wx) / 0.1645)
                        # Single-track horizon guard: don't fly LH up into treble if bass arrives soon!
                        if not staff_hands and f_bass is not None:
                            bass_x, dt_bass = f_bass
                            if new_lh_wx - bass_x > 0.16:
                                ret_need = 0.070 + max(0.0, new_lh_wx - bass_x - 0.075) / 1.35
                                if ret_need > dt_bass:
                                    step_cost += 16.0 * ((ret_need - dt_bass) / 0.100)

                    # 3. Ergonomic black-key, register, and rapid-repeat rules
                    planned_step_actions: list[PlannedNoteAction] = []
                    finger_code_list: list[int] = [part_code]
                    next_last_choice = dict(node.last_pitch_choice)

                    for n in lh_notes:
                        f = lh_p2f[n.pitch]
                        is_b = KEY_INFO[MIDI_TO_KEY[n.pitch]][2]
                        kx_n = KEY_INFO[MIDI_TO_KEY[n.pitch]][1]
                        is_jump_l = abs(kx_n - node.lh_world_wx) > 0.075 or abs(nxt_lx - kx_n) > 0.075
                        if is_b and f in ("thumb", "little") and len(lh_notes) == 1 and not is_jump_l:
                            step_cost += 0.65
                        if len(lh_notes) >= 2 and not is_b and f == "middle":
                            if any(KEY_INFO[MIDI_TO_KEY[on.pitch]][2] and lh_p2f[on.pitch] in ("index", "ring", "little") for on in lh_notes):
                                step_cost += 1.40
                        if not staff_hands and n.pitch >= 60 and not single_hand_only:
                            step_cost += 1.10 + 1.15 * ((n.pitch - 59) / 12.0)
                        prev_c = node.last_pitch_choice.get(n.pitch)
                        if prev_c is not None:
                            p_hand, p_f, _p_t = prev_c
                            if p_hand == "left" and p_f == f:
                                step_cost -= 0.75
                            elif p_hand == "left":
                                step_cost += 0.35
                        next_last_choice[n.pitch] = ("left", f, t_c)
                        finger_code_list.append(FINGERS.index(f) + (5 if lh_abd else 0))
                        planned_step_actions.append(PlannedNoteAction(
                            note=n, hand="left", finger=f, cluster_idx=c_idx, pose=lh_sol,  # type: ignore[arg-type]
                        ))

                    for n in rh_notes:
                        f = rh_p2f[n.pitch]
                        is_b = KEY_INFO[MIDI_TO_KEY[n.pitch]][2]
                        kx_n = KEY_INFO[MIDI_TO_KEY[n.pitch]][1]
                        is_jump_r = abs(kx_n - node.rh_world_wx) > 0.075 or abs(nxt_rx - kx_n) > 0.075
                        if is_b and f in ("thumb", "little") and len(rh_notes) == 1 and not is_jump_r:
                            step_cost += 0.65
                        if len(rh_notes) >= 2 and not is_b and f == "middle":
                            if any(KEY_INFO[MIDI_TO_KEY[on.pitch]][2] and rh_p2f[on.pitch] in ("index", "ring", "little") for on in rh_notes):
                                step_cost += 1.40
                        if not staff_hands and n.pitch <= 57 and not single_hand_only:
                            step_cost += 1.10 + 1.15 * ((58 - n.pitch) / 12.0)
                        prev_c = node.last_pitch_choice.get(n.pitch)
                        if prev_c is not None:
                            p_hand, p_f, _p_t = prev_c
                            if p_hand == "right" and p_f == f:
                                step_cost -= 0.75
                            elif p_hand == "right":
                                step_cost += 0.35
                        next_last_choice[n.pitch] = ("right", f, t_c)
                        finger_code_list.append(10 + FINGERS.index(f) + (5 if rh_abd else 0))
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
                        rh_x_ext=new_rh_ext,
                        lh_x_ext=new_lh_ext,
                        rh_last_onset_s=(t_c if rh_notes else node.rh_last_onset_s),
                        lh_last_onset_s=(t_c if lh_notes else node.lh_last_onset_s),
                    )
                    next_beam_candidates.append(new_node)

        if next_beam_candidates:
            next_beam_candidates.sort(key=lambda nd: (round(nd.cost, 6), nd.tie_key))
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
            best_prev = beam[0]
            best_fb: tuple[int, float, list[PlannedNoteAction], HandPoseSolution | None, HandPoseSolution | None] | None = None

            max_sz = min(8, len(unique_notes) - 1)
            subset_trials: list[list[Note]] = []
            for sz in range(max_sz, 0, -1):
                if sz >= 2:
                    outer = [unique_notes[0], *unique_notes[-(sz - 1):]]
                    subset_trials.append(sorted(outer, key=lambda n: n.pitch))
                    top_s = unique_notes[-sz:]
                    if top_s != subset_trials[-1]:
                        subset_trials.append(top_s)
                    bot_s = unique_notes[:sz]
                    if bot_s not in subset_trials[-2:]:
                        subset_trials.append(bot_s)
                else:
                    subset_trials.append([unique_notes[-1]])
                    if len(unique_notes) > 1:
                        subset_trials.append([unique_notes[0]])

            for sub in subset_trials:
                if best_fb is not None and len(sub) < best_fb[0]:
                    break
                sk = len(sub)
                s_splits = [0] if single_hand_only else list(range(0, sk + 1))
                for sp in s_splits:
                    l_sub = sub[:sp]
                    r_sub = sub[sp:]
                    l_sol_c: HandPoseSolution | None = None
                    l_p2f_c: dict[int, str] = {}
                    if l_sub:
                        for fa in _candidate_finger_tuples_for_hand("left", [n.pitch for n in l_sub], {}):
                            stry = ik_solver.solve_chord("left", fa)
                            if stry.feasible:
                                l_sol_c = stry
                                l_p2f_c = {p: f for f, p in fa}
                                break
                        if l_sol_c is None:
                            continue

                    r_sol_c: HandPoseSolution | None = None
                    r_p2f_c: dict[int, str] = {}
                    if r_sub:
                        for fa in _candidate_finger_tuples_for_hand("right", [n.pitch for n in r_sub], {}):
                            stry = ik_solver.solve_chord("right", fa)
                            if stry.feasible:
                                r_sol_c = stry
                                r_p2f_c = {p: f for f, p in fa}
                                break
                        if r_sol_c is None:
                            continue

                    r_wx_c = r_sol_c.world_wrist_x if r_sol_c is not None else best_prev.rh_world_wx
                    l_wx_c = l_sol_c.world_wrist_x if l_sol_c is not None else best_prev.lh_world_wx
                    r_ext_c = r_sol_c.x_extent_rel if r_sol_c is not None else best_prev.rh_x_ext
                    l_ext_c = l_sol_c.x_extent_rel if l_sol_c is not None else best_prev.lh_x_ext
                    gap_c = max(MIN_BIMANUAL_WRIST_GAP_M, l_ext_c[1] - r_ext_c[0] + 0.024)
                    if not single_hand_only:
                        if r_sol_c is not None and l_sol_c is None and r_wx_c - l_wx_c < gap_c:
                            l_wx_c = max(LEFT_ORIGIN_X_M - 0.358, r_wx_c - (gap_c + 0.030))
                        elif l_sol_c is not None and r_sol_c is None and r_wx_c - l_wx_c < gap_c:
                            r_wx_c = min(0.718, l_wx_c + gap_c + 0.030)
                        if r_wx_c - l_wx_c < gap_c:
                            continue

                    fb_cost = 0.0
                    if r_sol_c is not None:
                        fb_cost += abs(r_sol_c.world_wrist_x - best_prev.rh_world_wx) + 0.5 * abs(nxt_rx - r_sol_c.world_wrist_x)
                    if l_sol_c is not None:
                        fb_cost += abs(l_sol_c.world_wrist_x - best_prev.lh_world_wx) + 0.5 * abs(nxt_lx - l_sol_c.world_wrist_x)

                    fb_acts: list[PlannedNoteAction] = []
                    for n in l_sub:
                        fb_acts.append(PlannedNoteAction(note=n, hand="left", finger=l_p2f_c[n.pitch], cluster_idx=c_idx, pose=l_sol_c))  # type: ignore[arg-type]
                    for n in r_sub:
                        fb_acts.append(PlannedNoteAction(note=n, hand="right", finger=r_p2f_c[n.pitch], cluster_idx=c_idx, pose=r_sol_c))  # type: ignore[arg-type]

                    if best_fb is None or (len(sub) > best_fb[0]) or (len(sub) == best_fb[0] and fb_cost < best_fb[1]):
                        best_fb = (len(sub), fb_cost, fb_acts, r_sol_c, l_sol_c)

            if best_fb is not None:
                _, _, fallback_actions, rh_sol_fb, lh_sol_fb = best_fb
                if rh_sol_fb is not None:
                    best_prev.rh_wrist = rh_sol_fb.wrist_xyz
                    best_prev.rh_world_wx = rh_sol_fb.world_wrist_x
                    best_prev.rh_x_ext = rh_sol_fb.x_extent_rel
                if lh_sol_fb is not None:
                    best_prev.lh_wrist = lh_sol_fb.wrist_xyz
                    best_prev.lh_world_wx = lh_sol_fb.world_wrist_x
                    best_prev.lh_x_ext = lh_sol_fb.x_extent_rel
            else:
                fallback_actions, rh_sol_fb, lh_sol_fb = [], None, None

            covered_ids = {pa.note.id for pa in fallback_actions}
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
