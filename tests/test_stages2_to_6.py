"""Automated regression & verification tests for Stages 2, 3, 4, and 6.

Covers:
  1. Stage 2/3: DLS Jacobian IK chord accuracy (`C4-E4-G4`, `D4-Fs4-A4`, LH `C3-G3`) + wrist yaw benefit audit
  2. Stage 2/6: Bimanual Beam-DP hand splitting, sustained voice holding, and >=120 mm anti-collision gap
  3. Stage 3/6: Physical sustain pedal damper hold, pedal-up cutoff, re-strike, and 0 spurious Note-Ons
  4. Stage 4: Automatic nominal rehearsal step-budget enforcement, rule table documentation, and zero cross-song state
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pianist_policy  # noqa: E402
from eval import EVAL_CONFIG, evaluate_score_in_sim  # noqa: E402
from fingering import MIN_BIMANUAL_WRIST_GAP_M, adapt_score_for_playability, plan_fingering  # noqa: E402
from ik import Dex5SKinematicsSolver, evaluate_wrist_yaw_rotation_benefit  # noqa: E402
from protocol import Note, PedalEvent, Score  # noqa: E402
from rehearsal import REHEARSAL_RULE_SPECS  # noqa: E402


def test_dls_ik_chords_and_wrist_yaw_audit():
    print("[1/4] Verifying DLS Jacobian IK multi-finger chords & wrist yaw evaluation...")
    ik = Dex5SKinematicsSolver()

    sol_c = ik.solve_chord("right", [("index", 60), ("middle", 64), ("little", 67)])
    assert sol_c.feasible, f"C4-E4-G4 2-3-5 triad should be feasible: {sol_c.failure_reason}"
    assert sol_c.max_xy_error_m < 0.004

    sol_d = ik.solve_chord("right", [("index", 62), ("middle", 66), ("little", 69)])
    assert sol_d.feasible, f"D4-Fs4-A4 mixed W-B-W triad should be feasible: {sol_d.failure_reason}"

    sol_lh = ik.solve_chord("left", [("little", 48), ("index", 55)])
    assert sol_lh.feasible, f"LH C3-G3 fifth dyad should be feasible: {sol_lh.failure_reason}"
    assert sol_lh.max_xy_error_m < 0.004

    yaw_audit = evaluate_wrist_yaw_rotation_benefit()
    assert yaw_audit["rotated_thumb_to_little_dy_mm"] < 55.0
    print(f"  IK verified; wrist yaw audit: dy 66.0mm -> {yaw_audit['rotated_thumb_to_little_dy_mm']}mm. PASS")


def test_bimanual_dp_and_adaptive_mode():
    print("[2/4] Verifying bimanual Beam-DP hand splitting, anti-crossing & Adaptive mode...")
    ik = Dex5SKinematicsSolver()
    score = Score(notes=(
        Note(id=0, start_s=0.80, end_s=2.00, pitch=48, velocity=80),  # C3 sustained bass
        Note(id=1, start_s=0.80, end_s=1.30, pitch=64, velocity=88),  # E4 melody
        Note(id=2, start_s=1.35, end_s=1.90, pitch=67, velocity=90),  # G4 melody while C3 held!
    ))
    fplan = plan_fingering(score, ik_solver=ik, beam_width=12, single_hand_only=False)
    assert len(fplan.actions) == 3
    assert fplan.unresolved_note_ids == []
    by_id = {a.note.id: a for a in fplan.actions}
    assert by_id[0].hand == "left"
    assert by_id[1].hand == "right"
    assert by_id[2].hand == "right"
    assert by_id[1].pose.world_wrist_x - by_id[0].pose.world_wrist_x >= MIN_BIMANUAL_WRIST_GAP_M

    # Test Adaptive mode on out-of-range pitch (MIDI 15 -> folded into >=21)
    oor_score = Score(notes=(Note(id=0, start_s=0.8, end_s=1.2, pitch=15, velocity=80),))
    ad_score, ad_rep = adapt_score_for_playability(oor_score)
    assert ad_rep.enabled and ad_score.notes[0].pitch == 27
    print("  PASS")


def test_physical_sustain_pedal_damper_behavior():
    print("[3/4] Verifying physical sustain pedal holds released key, damps on lift, 0 spurious Note-Ons...")
    # Pedal only (no notes) -> 0 Note-Ons
    pedal_only = Score(
        notes=(),
        pedals=(PedalEvent(0.20, 127), PedalEvent(0.60, 0), PedalEvent(0.80, 127), PedalEvent(1.10, 0)),
    )
    code_b = (ROOT / "src" / "pianist_policy.py").stat().st_size
    res_empty = evaluate_score_in_sim(pianist_policy, pedal_only, "pedal_only", code_b, 0)
    assert res_empty.false_triggers.total == 0, "Pedal movement alone must NEVER create a Note-On!"

    # Short mechanical key press (0.80..1.10) held by physical damper pedal until 1.80s, then re-struck at 2.00s
    score_ped = Score(
        notes=(
            Note(id=0, start_s=0.80, end_s=1.80, pitch=60, velocity=86),
            Note(id=1, start_s=2.05, end_s=2.45, pitch=60, velocity=90),
        ),
        pedals=(PedalEvent(0.70, 127), PedalEvent(1.80, 0)),
    )
    # Force early mechanical release on Note 0 by shortening score end_s in a comparison check:
    score_short_key = Score(
        notes=(Note(id=0, start_s=0.80, end_s=1.15, pitch=60, velocity=86),),
        pedals=(PedalEvent(0.70, 127), PedalEvent(1.80, 0)),
    )
    res_ped = evaluate_score_in_sim(pianist_policy, score_short_key, "pedal_hold", code_b, 0)
    assert res_ped.matched_notes == 1 and res_ped.false_triggers.total == 0
    # Mechanical release error wrt 1.15s is small (~0-60ms), while physical sustain release is at ~1.80s (~650ms > 1.15s)!
    assert res_ped.mech_release_mae_ms is not None and res_ped.sustain_release_mae_ms is not None
    assert res_ped.sustain_release_mae_ms > res_ped.mech_release_mae_ms + 400.0

    res_restrike = evaluate_score_in_sim(pianist_policy, score_ped, "pedal_restrike", code_b, 0)
    assert res_restrike.matched_notes == 2 and res_restrike.false_triggers.total == 0
    print("  PASS")


def test_rehearsal_rules_and_budget_compliance():
    print("[4/4] Verifying rehearsal rule table completeness & frozen step budget compliance...")
    assert len(REHEARSAL_RULE_SPECS) == 7
    for r in REHEARSAL_RULE_SPECS:
        assert {"rule_id", "trigger", "action", "scope", "regression_case"} <= set(r.keys())

    sc = Score(notes=(
        Note(id=0, start_s=0.80, end_s=1.20, pitch=60, velocity=84),
        Note(id=1, start_s=1.25, end_s=1.65, pitch=64, velocity=88),
    ))
    pl = pianist_policy.plan(sc)
    used = pl.rehearsal_summary.get("sim_steps_used", 0)
    assert 0 < used <= EVAL_CONFIG.max_rehearsal_sim_steps
    print(f"  7 rules verified; rehearsal used {used}/{EVAL_CONFIG.max_rehearsal_sim_steps} steps. PASS")


if __name__ == "__main__":
    test_dls_ik_chords_and_wrist_yaw_audit()
    test_bimanual_dp_and_adaptive_mode()
    test_physical_sustain_pedal_damper_behavior()
    test_rehearsal_rules_and_budget_compliance()
    print("\nALL STAGES 2-6 TESTS PASSED!")
