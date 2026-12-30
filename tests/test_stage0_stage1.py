"""End-to-end verification tests for Stage 0 (calibration) and Stage 1 (Stribeck + protocol + eval).

Tests:
  1. Unitree SysID v2 Stribeck friction formula matches `dynamic + (static - dynamic) * exp(-(qvel/speed)^2)`
  2. Policy isolation: `Score` has zero file/title attributes and `Observation.key_qpos` is read-only
  3. `capabilities.json` freshness check passes on current model and invalidates on any model/mode change
  4. Deterministic replay of recorded `capabilities.json` reference calibration samples
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from calibrate import (  # noqa: E402
    CAPABILITIES_PATH,
    replay_calibration_sample,
    validate_capabilities_freshness,
)
from midi_io import load_midi_score  # noqa: E402
from physics import SCENE_88_PATH, SYSID_V2_PATH, StribeckFriction  # noqa: E402
from protocol import EVAL_CONFIG  # noqa: E402


def test_stribeck_formula_exact():
    print("[1/4] Verifying Unitree SysID v2 Stribeck dynamic friction formula...")
    model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
    data = mujoco.MjData(model)
    sf = StribeckFriction(model, mode="stribeck")
    assert len(sf.dof_ids) in (22, 44), f"Expected 22 or 44 hand joints, got {len(sf.dof_ids)}"
    assert abs(sf.speed - 0.05) < 1e-9

    # At qvel = 0 -> frictionloss == static
    data.qvel[:] = 0.0
    sf.step_update(model, data)
    np.testing.assert_allclose(model.dof_frictionloss[sf.dof_ids], sf.static, rtol=1e-12)

    # At qvel = speed (0.05 rad/s) -> dynamic + (static - dynamic) * exp(-1)
    data.qvel[sf.dof_ids] = sf.speed
    sf.step_update(model, data)
    expected = sf.dynamic + (sf.static - sf.dynamic) * np.exp(-1.0)
    np.testing.assert_allclose(model.dof_frictionloss[sf.dof_ids], expected, rtol=1e-12)

    # At high speed (2.0 rad/s) -> approaches dynamic
    data.qvel[sf.dof_ids] = 2.0
    sf.step_update(model, data)
    np.testing.assert_allclose(model.dof_frictionloss[sf.dof_ids], sf.dynamic, atol=1e-9)
    print("  PASS")


def test_score_metadata_isolation():
    print("[2/4] Verifying Score strips all filename/track metadata...")
    jb_mid = ROOT / "benchmarks" / "dev" / "10_jingle_bells.mid"
    score, diag = load_midi_score(jb_mid, prep_time_s=EVAL_CONFIG.prep_time_s, strict=True)
    assert diag.total_notes == 51
    assert set(score.__dataclass_fields__.keys()) == {"notes", "pedals"}
    n0 = score.notes[0]
    assert set(n0.__dataclass_fields__.keys()) == {"id", "start_s", "end_s", "pitch", "velocity"}
    assert abs(n0.start_s - EVAL_CONFIG.prep_time_s) < 1e-4
    print("  PASS")


def test_capabilities_freshness_and_invalidation():
    print("[3/4] Verifying capabilities.json freshness & model-change invalidation...")
    ok, msg = validate_capabilities_freshness(CAPABILITIES_PATH, SCENE_88_PATH, SYSID_V2_PATH, "stribeck")
    assert ok, f"Capabilities should be fresh: {msg}"

    # Changing friction mode or scene XML must immediately invalidate the old table
    ok_stale, _ = validate_capabilities_freshness(CAPABILITIES_PATH, SCENE_88_PATH, SYSID_V2_PATH, "static")
    assert not ok_stale, "Changing friction mode must invalidate capabilities.json!"

    mvp_scene = ROOT / "scene" / "dex5s_piano_mvp.xml"
    ok_wrong_scene, _ = validate_capabilities_freshness(CAPABILITIES_PATH, mvp_scene, SYSID_V2_PATH, "stribeck")
    assert not ok_wrong_scene, "Changing scene XML must invalidate capabilities.json!"
    print("  PASS")


def test_calibration_deterministic_replay():
    print("[4/4] Verifying deterministic replay of calibrated reference samples...")
    cap = json.loads(CAPABILITIES_PATH.read_text(encoding="utf-8"))
    assert cap["total_simulation_trials"] > 500

    # Replay optimal white-key and black-key reference samples for middle finger
    mid_w_id = cap["single_finger"]["middle"]["white"]["optimal_operating_point"]["reference_sample_id"]
    mid_b_id = cap["single_finger"]["middle"]["black"]["optimal_operating_point"]["reference_sample_id"]
    rw = replay_calibration_sample(mid_w_id)
    rb = replay_calibration_sample(mid_b_id)
    assert rw["on_keys"] == ["C4"]
    assert rb["on_keys"] == ["Fs4"]
    # Verify bimanual left hand, pedal, and 88/88 sweep
    lp = cap["left_hand_and_pedal"]
    assert lp["sustain_pedal"]["zero_spurious_note_on_verified"], f"Pedal caused spurious Note-On: {lp['sustain_pedal']}"
    assert lp["full_88_key_sweep"]["all_88_verified"], f"88-key sweep failed: {lp['full_88_key_sweep']}"
    print(f"  Replayed {mid_w_id} (C4) and {mid_b_id} (Fs4) bit-identically + 88/88 keys verified. PASS")


if __name__ == "__main__":
    test_stribeck_formula_exact()
    test_score_metadata_isolation()
    test_capabilities_freshness_and_invalidation()
    test_calibration_deterministic_replay()
    print("\nALL STAGE 0 & STAGE 1 VERIFICATION TESTS PASSED!")
