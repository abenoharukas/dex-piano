"""Unit tests for the frozen independent judge (`eval.py`) & MIDI parser (`src/midi_io.py`).

Covers all synthetic edge cases mandated by Stage 1:
  1. Order-preserving DP optimality vs greedy failure on dense repeated notes (`密集重复音`)
  2. Missing note-off / stuck keys (`缺失离键`)
  3. Zero hits -> N/A timing & velocity metrics (`零命中`)
  4. Extra triggers classified into wrong_key, repeat_extra, out_of_window (`多余起音`)
  5. CC64 sustain pedal vs mechanical key release separation (`踏板延音与机械离键分开计`)
  6. Chord full-hit rate & first-to-last onset spread (`和弦全音命中率和首末起音时间差`)
  7. Any MuJoCo solver warning > 0 immediately forces FAIL (`任意求解器告警直接判 FAIL`)
  8. Out-of-range pitches (<21 or >108) stay in Strict denominator
  9. Multi-track / variable-tempo / overlapping MIDI parsing without silent truncation
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import mido

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eval import score_physical_events  # noqa: E402
from midi_io import load_midi_score, write_midi_score  # noqa: E402
from physics import PhysicalKeyEvent, PhysicsHealthStats  # noqa: E402
from protocol import Note, PedalEvent, Score  # noqa: E402


def _ev(t: float, key: str, midi: int, kind: str = "on", vel: int = 80) -> PhysicalKeyEvent:
    return PhysicalKeyEvent(
        time_s=t,
        key=key,
        midi=midi,
        event=kind,
        angle_rad=0.035 if kind == "on" else 0.005,
        angular_vel=0.65 if kind == "on" else -0.4,
        midi_velocity=vel if kind == "on" else 0,
        unit_velocity=round(vel / 127.0, 4) if kind == "on" else 0.0,
        contact_sources=("right_middle-finger-silicone_roll3_link_col",),
    )


def test_dense_repeated_notes_dp_beats_greedy():
    print("[1/7] Dense repeated notes & order-preserving DP optimality...")
    # Score notes on C4 (MIDI 60): t = 1.000, 1.110
    # Physical events on C4:       t = 1.070, 1.185
    # Greedy matching Note 0 (1.000) to nearest event?:
    # Wait: suppose Note 0 = 1.000, Note 1 = 1.090, Events = 1.050, 1.160:
    #   - Note 0 (1.000) greedy picks 1.050 (err 50ms), Note 1 (1.090) picks 1.160 (err 70ms) -> 2 hits
    # Now consider where greedy picks the WRONG event for Note 0:
    #   Note 0 = 1.000, Note 1 = 1.060
    #   Event 0 = 0.930 (err 70ms from Note 0, 130ms from Note 1 -> only valid for Note 0!)
    #   Event 1 = 1.010 (err 10ms from Note 0, 50ms from Note 1 -> valid for both!)
    # A naive nearest-first greedy for Note 0 grabs Event 1 (10ms < 70ms), leaving Note 1 with
    # only Event 0 (130ms > 80ms AND out-of-order) -> only 1/2 hits!
    # Exact order-preserving DP matches (Note 0 -> Event 0, err 70ms) + (Note 1 -> Event 1, err 50ms) -> 2/2 hits!
    score = Score(notes=(
        Note(id=0, start_s=1.000, end_s=1.050, pitch=60, velocity=80),
        Note(id=1, start_s=1.060, end_s=1.120, pitch=60, velocity=80),
    ))
    events = [
        _ev(0.930, "C4", 60, "on"),
        _ev(0.990, "C4", 60, "off"),
        _ev(1.010, "C4", 60, "on"),
        _ev(1.115, "C4", 60, "off"),
    ]
    res = score_physical_events(score, events, PhysicsHealthStats())
    assert res.matched_notes == 2, f"DP should match both notes (2/2), got {res.matched_notes}"
    assert res.false_triggers.total == 0
    assert abs(res.onset_mae_ms - 60.0) < 0.2
    print("  PASS")


def test_missing_release_and_pedal_sustain():
    print("[2/7] Missing release & CC64 sustain vs mechanical key release...")
    score = Score(
        notes=(
            Note(id=0, start_s=1.000, end_s=2.000, pitch=60, velocity=90),
            Note(id=1, start_s=2.500, end_s=3.000, pitch=64, velocity=90),
        ),
        pedals=(
            PedalEvent(time_s=0.900, value=127),  # Sustain pedal down
            PedalEvent(time_s=2.020, value=0),    # Sustain pedal released near target end_s=2.000
        ),
    )
    # Note 0 (C4): mechanically released early at 1.300 (-700ms error),
    #              but held acoustically by sustain pedal until 2.020 (+20ms sustain error)!
    # Note 1 (E4): pressed at 2.505, NEVER released -> missing_releases == 1
    events = [
        _ev(1.000, "C4", 60, "on", vel=90),
        _ev(1.300, "C4", 60, "off"),
        _ev(2.505, "E4", 64, "on", vel=90),
    ]
    res = score_physical_events(score, events, PhysicsHealthStats())
    assert res.matched_notes == 2
    assert res.missing_releases == 1, f"Expected 1 missing release, got {res.missing_releases}"
    assert abs(res.mech_release_mae_ms - 700.0) < 0.5
    assert abs(res.sustain_release_mae_ms - 20.0) < 0.5
    print("  PASS")


def test_zero_hits_reports_na():
    print("[3/7] Zero hits -> N/A timing and velocity metrics...")
    score = Score(notes=(Note(id=0, start_s=1.0, end_s=1.5, pitch=60, velocity=80),))
    res = score_physical_events(score, [], PhysicsHealthStats())
    assert res.matched_notes == 0
    assert res.recall == 0.0
    assert res.onset_mae_ms is None
    assert res.onset_p95_ms is None
    assert res.mech_release_mae_ms is None
    assert res.velocity_mae_midi is None
    assert not res.passed
    print("  PASS")


def test_false_trigger_classification():
    print("[4/7] False trigger classification (wrong_key / repeat_extra / out_of_window)...")
    score = Score(notes=(
        Note(id=0, start_s=1.000, end_s=1.400, pitch=60, velocity=80),  # C4 matched
        Note(id=1, start_s=2.000, end_s=2.400, pitch=62, velocity=80),  # D4 missed in window
    ))
    events = [
        _ev(1.005, "C4", 60, "on"),   # Valid match for Note 0
        _ev(1.120, "C4", 60, "off"),
        _ev(1.180, "C4", 60, "on"),   # Extra bounce on C4 while Note 0 active -> repeat_extra
        _ev(1.380, "C4", 60, "off"),
        _ev(1.450, "Cs4", 61, "on"),  # Wrong key C#4 -> wrong_key
        _ev(1.600, "Cs4", 61, "off"),
        _ev(2.220, "D4", 62, "on"),   # Late D4 (+220ms > 80ms, <= 500ms) -> out_of_window
        _ev(2.450, "D4", 62, "off"),
    ]
    res = score_physical_events(score, events, PhysicsHealthStats())
    assert res.matched_notes == 1
    assert res.false_triggers.total == 3
    assert res.false_triggers.repeat_extra == 1
    assert res.false_triggers.wrong_key == 1
    assert res.false_triggers.out_of_window == 1
    print("  PASS")


def test_chord_metrics_and_solver_warning_fail():
    print("[5/7] Chord full-hit rate, spread, and solver warning -> FAIL...")
    score = Score(notes=(
        Note(id=0, start_s=1.000, end_s=1.500, pitch=60, velocity=85),
        Note(id=1, start_s=1.000, end_s=1.500, pitch=64, velocity=85),
        Note(id=2, start_s=1.000, end_s=1.500, pitch=67, velocity=85),
        Note(id=3, start_s=2.000, end_s=2.500, pitch=60, velocity=85),
        Note(id=4, start_s=2.000, end_s=2.500, pitch=65, velocity=85),
    ))
    # Chord 1 (C4-E4-G4): all 3 hit at 0.992, 1.004, 1.012 -> spread = 20.0 ms
    # Chord 2 (C4-F4): only C4 hit -> partial chord
    events = [
        _ev(0.992, "C4", 60, "on"), _ev(1.480, "C4", 60, "off"),
        _ev(1.004, "E4", 64, "on"), _ev(1.480, "E4", 64, "off"),
        _ev(1.012, "G4", 67, "on"), _ev(1.480, "G4", 67, "off"),
        _ev(2.000, "C4", 60, "on"), _ev(2.480, "C4", 60, "off"),
    ]
    res = score_physical_events(score, events, PhysicsHealthStats())
    assert res.chord_count == 2
    assert res.chord_full_hits == 1
    assert res.chord_full_hit_rate == 0.5
    assert abs(res.chord_spread_mean_ms - 20.0) < 0.2

    # Even with 100% recall and 0 false triggers, 1 solver warning MUST force passed=False
    perfect_score = Score(notes=(Note(id=0, start_s=1.0, end_s=1.4, pitch=60, velocity=80),))
    perfect_evs = [_ev(1.0, "C4", 60, "on"), _ev(1.4, "C4", 60, "off")]
    bad_health = PhysicsHealthStats(solver_warnings=1)
    res_warn = score_physical_events(perfect_score, perfect_evs, bad_health)
    assert res_warn.recall == 1.0
    assert not res_warn.passed, "Any solver warning > 0 must immediately fail evaluation!"
    assert "solver_warnings=1" in res_warn.fail_reasons
    print("  PASS")


def test_out_of_range_notes_kept_in_strict_denominator():
    print("[6/7] Out-of-range pitches (<21 or >108) retained in Strict denominator...")
    score = Score(notes=(
        Note(id=0, start_s=1.0, end_s=1.4, pitch=18, velocity=80),   # Below A0 (21)
        Note(id=1, start_s=1.5, end_s=1.9, pitch=60, velocity=80),   # Valid C4
        Note(id=2, start_s=2.0, end_s=2.4, pitch=112, velocity=80),  # Above C8 (108)
    ))
    events = [_ev(1.5, "C4", 60, "on"), _ev(1.9, "C4", 60, "off")]
    res = score_physical_events(score, events, PhysicsHealthStats())
    assert res.total_notes == 3
    assert res.matched_notes == 1
    assert res.out_of_range_notes == 2
    assert res.execution_missed_notes == 0
    print("  PASS")


def test_midi_io_variable_tempo_overlap_and_cc64():
    print("[7/7] MIDI parser multi-track variable tempo, overlap diagnostics & CC64...")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_complex.mid"
        write_midi_score(
            p,
            notes=[(0.5, 1.0, 60, 72), (1.0, 1.5, 64, 96)],
            pedals=[(0.5, 127), (1.5, 0)],
            bpm=120.0,
        )
        sc, diag = load_midi_score(p, prep_time_s=0.80, strict=True)
        assert len(sc.notes) == 2
        assert abs(sc.notes[0].start_s - 0.80) < 1e-3
        assert abs(sc.notes[1].start_s - 1.30) < 1e-3
        assert len(sc.pedals) == 2

        # Craft multi-track variable tempo + overlapping same-pitch MIDI
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        t0 = mido.MidiTrack()
        t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))   # 0.5s/beat
        t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60), time=480))  # At t=0.5s -> 1.0s/beat
        t0.append(mido.MetaMessage("end_of_track", time=0))
        t1 = mido.MidiTrack()
        t1.append(mido.Message("note_on", channel=0, note=60, velocity=80, time=0))
        t1.append(mido.Message("note_on", channel=1, note=60, velocity=90, time=240))  # Overlapping C4!
        t1.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=240))  # At tick 480 (0.5s)
        t1.append(mido.Message("note_off", channel=1, note=60, velocity=0, time=480))  # At tick 960 (0.5s + 1.0s = 1.5s)
        t1.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.extend([t0, t1])
        p2 = Path(td) / "var_tempo.mid"
        mid.save(str(p2))

        sc2, diag2 = load_midi_score(p2, prep_time_s=0.0, strict=True)
        assert len(sc2.notes) == 2
        assert diag2.tempo_changes == 2
        assert diag2.overlapping_same_pitch_count == 1
        assert abs(sc2.notes[0].end_s - 0.50) < 1e-3
        assert abs(sc2.notes[1].start_s - 0.25) < 1e-3
        assert abs(sc2.notes[1].end_s - 1.50) < 1e-3
    print("  PASS")


if __name__ == "__main__":
    test_dense_repeated_notes_dp_beats_greedy()
    test_missing_release_and_pedal_sustain()
    test_zero_hits_reports_na()
    test_false_trigger_classification()
    test_chord_metrics_and_solver_warning_fail()
    test_out_of_range_notes_kept_in_strict_denominator()
    test_midi_io_variable_tempo_overlap_and_cc64()
    print("\nALL JUDGE & MIDI PARSER UNIT TESTS PASSED!")
