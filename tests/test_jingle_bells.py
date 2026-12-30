"""Headless regression test for Jingle Bells on 88-key MuJoCo piano + Unitree Dex5-S.

Run:
  make test  (or: uv run python tests/test_jingle_bells.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from jingle_bells import run_jingle_bells  # noqa: E402


def test_jingle_bells_full():
    print("[1/2] Full Jingle Bells 5-finger performance on 88-key piano (51 notes)...")
    rep = run_jingle_bells(bpm=112.0)
    print(
        f"  recall={rep.matched_notes}/{rep.total_notes} ({rep.recall*100:.1f}%), "
        f"false={rep.false_triggers}, mean_err={rep.mean_abs_error_ms:.1f}ms, "
        f"max_err={rep.max_abs_error_ms:.1f}ms, pen={rep.max_penetration_m*1000:.2f}mm, "
        f"jlim={rep.joint_limit_violations}, warn={rep.solver_warnings}"
    )
    if rep.missed_notes:
        print(f"  missed={rep.missed_notes}")
    assert rep.matched_notes == rep.total_notes, f"Missed notes: {rep.missed_notes}"
    assert rep.false_triggers == 0, f"False triggers: {rep.false_triggers}"
    assert rep.mean_abs_error_ms < 50.0, f"Timing error too high: {rep.mean_abs_error_ms} ms"
    assert rep.joint_limit_violations == 0, f"Joint limit violations: {rep.joint_limit_violations}"
    assert rep.solver_warnings == 0, f"Solver warnings: {rep.solver_warnings}"
    print("  PASS")


def test_hover_silent():
    print("[2/2] Hover-only zero-trigger test...")
    rep = run_jingle_bells(bpm=112.0, hover_only=True)
    on_evs = [e for e in rep.events if e.event == "on"]
    print(f"  Note-On events while hovering: {len(on_evs)}")
    assert len(on_evs) == 0, f"Unexpected triggers while hovering: {on_evs}"
    print("  PASS")


if __name__ == "__main__":
    test_jingle_bells_full()
    test_hover_silent()
    print("\nALL JINGLE BELLS TESTS PASSED!")
