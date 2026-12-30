"""Headless regression tests for Stage 1A (Unitree Dex5-S single-finger C4 press).

Run:
  .venv/bin/python tests/test_stage1a.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from press_demo import run_simulation  # noqa: E402


def test_ten_presses_c4():
    print("[1/3] 10x C4 press test...")
    s = run_simulation(n_presses=10, period_s=0.65)
    c4_on = [e for e in s.events if e.key == "C4" and e.event == "on"]
    c4_off = [e for e in s.events if e.key == "C4" and e.event == "off"]
    others = [e for e in s.events if e.key != "C4"]

    print(f"  C4 on={len(c4_on)}, off={len(c4_off)}, others={len(others)}, "
          f"maxF={s.max_normal_force_n:.2f}N, pen={s.max_penetration_m*1000:.2f}mm, "
          f"final={s.final_key_angle_rad}, jlim={s.joint_limit_violations}, warn={s.solver_warning_count}")
    print(f"  contacts={s.contact_pairs_seen}")

    assert len(c4_on) == 10, f"Expected 10 C4 Note On events, got {len(c4_on)}"
    assert len(c4_off) == 10, f"Expected 10 C4 Note Off events, got {len(c4_off)}"
    assert len(others) == 0, f"Expected 0 neighbor false triggers, got {others}"
    assert abs(s.final_key_angle_rad["C4"]) < 0.002, f"C4 did not return to rest: {s.final_key_angle_rad['C4']}"
    assert s.joint_limit_violations == 0, f"Joint limit violations: {s.joint_limit_violations}"
    assert s.solver_warning_count == 0, f"Solver warnings: {s.solver_warning_count}"
    assert s.max_penetration_m < 0.004, f"Excessive penetration: {s.max_penetration_m*1000:.2f} mm"
    print("  PASS")


def test_hover_only_zero_triggers():
    print("[2/3] Hover-only test...")
    s = run_simulation(n_presses=3, period_s=0.65, hover_only=True)
    print(f"  events={len(s.events)}, max_angles={s.max_key_angle_rad}")
    assert len(s.events) == 0, f"Expected 0 triggers while hovering, got {s.events}"
    assert max(s.max_key_angle_rad.values()) < 0.001, f"Keys moved while hovering: {s.max_key_angle_rad}"
    print("  PASS")


def test_shifted_key_detects_wrong_pitch():
    print("[3/3] Shifted +1 white key (+23.5 mm -> D4) test...")
    s = run_simulation(n_presses=2, period_s=0.65, palm_x_offset=0.0235)
    c4_on = [e for e in s.events if e.key == "C4" and e.event == "on"]
    d4_on = [e for e in s.events if e.key == "D4" and e.event == "on"]
    print(f"  C4 on={len(c4_on)}, D4 on={len(d4_on)}, max_angles={s.max_key_angle_rad}")
    assert len(c4_on) == 0, f"Expected 0 C4 triggers when shifted to D4, got {len(c4_on)}"
    assert len(d4_on) == 2, f"Expected 2 D4 triggers when shifted to D4, got {len(d4_on)}"
    print("  PASS")


if __name__ == "__main__":
    test_ten_presses_c4()
    test_hover_only_zero_triggers()
    test_shifted_key_detects_wrong_pitch()
    print("\nALL STAGE 1A TESTS PASSED!")
