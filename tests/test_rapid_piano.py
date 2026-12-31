"""Timing regressions independent of any local showcase file."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pianist_policy
from midi_io import load_musicxml_score
from piano_audio import PianoSynth
from protocol import EVAL_CONFIG, Note, Score
from rapid_piano import RapidPlan
from rehearsal import NominalRehearsalEngine


def test_shared_tempo():
    # A tempo mark one quarter into a measure applies to both voices,
    # including a held note spanning that mark and a pedal on the new beat.
    xml = """<score-partwise><part><measure>
    <attributes><divisions>4</divisions></attributes>
    <direction><sound tempo="120"/></direction>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
    <direction><sound tempo="60"/></direction>
    <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration></note>
    <backup><duration>8</duration></backup>
    <direction><direction-type><pedal type="start"/></direction-type><offset>4</offset></direction>
    <note><pitch><step>C</step><octave>3</octave></pitch><staff>2</staff><duration>8</duration></note>
    </measure><measure>
    <note><grace/><pitch><step>D</step><octave>4</octave></pitch></note>
    <note><grace/><pitch><step>E</step><octave>4</octave></pitch></note>
    <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure></part></score-partwise>"""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "tempo.musicxml"
        path.write_text(xml)
        score, diag = load_musicxml_score(path)
    assert diag.tempo_changes == 2
    assert [n.start_s for n in score.notes] == [0, 0, 0.5, 1.392, 1.446, 1.5]
    assert score.notes[0].end_s == 1.32
    assert score.pedals[0].time_s == 0.5


def test_audio_substeps():
    synth = PianoSynth(sample_rate=44100)
    synth.begin_piece(0)
    synth.schedule(0.002, synth.note_on, 60)
    synth.schedule(0.014, synth.note_on, 67)
    out = np.empty((882, 2), np.float32)
    synth._callback(out[:512], 512, None, None)
    synth._callback(out[512:], 370, None, None)
    assert [round(v.age_s * synth.sample_rate) for v in synth._voices] == [794, 265]
    assert np.all(out[:88] == 0) and np.any(out[90:] != 0)
    synth.begin_piece()
    assert not synth._voices and not synth._pending


def test_rapid_replay():
    score = Score(tuple(Note(i, 0.8 + 0.15 * i, 0.89 + 0.15 * i, 60 + (i % 2) * 16, 76) for i in range(12)))
    plan = pianist_policy.plan(score)
    assert isinstance(plan, RapidPlan)
    assert 0 < plan.rehearsal_summary["sim_steps_used"] <= EVAL_CONFIG.max_rehearsal_sim_steps
    sim = NominalRehearsalEngine()
    first = sim.simulate_plan(plan, pianist_policy.step, score.notes)
    again = sim.simulate_plan(plan, pianist_policy.step, score.notes)
    assert not first.physics_violations and not first.missed_ids and not first.false_events
    assert first.onset_mae_ms < 10
    assert first.matched_on_s == again.matched_on_s


if __name__ == "__main__":
    test_shared_tempo()
    test_audio_substeps()
    test_rapid_replay()
    print("Shared tempo, audio scheduling and rapid-leap replay passed.")
