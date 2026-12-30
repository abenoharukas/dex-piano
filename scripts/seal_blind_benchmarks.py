"""Independent Blind-Test Custodian generator & validator for `benchmarks/blind_test/`.

Generates 12 authentic public-domain classical & traditional `.mid` benchmark files
grouped by distinct `work_id` (zero overlap with `benchmarks/dev/`), validates each
with `load_midi_score(..., strict=True)`, and writes `SEALED_MANIFEST.json` containing
ONLY `file`, `work_id`, `composer_and_work`, and `sha256` per piece.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_io import load_midi_score, write_midi_score  # noqa: E402
from physics import KEY_INFO, sha256_file  # noqa: E402

BLIND_DIR = ROOT / "benchmarks" / "blind_test"

_FLAT_EQUIV = {
    "Db": "Cs",
    "Eb": "Ds",
    "Gb": "Fs",
    "Ab": "Gs",
    "Bb": "As",
}

DEV_FORBIDDEN_WORK_IDS = frozenset({
    "twinkle_twinkle",
    "ah_vous_dirai_je_maman",
    "beethoven_op125_ode_to_joy",
    "ode_to_joy",
    "pierpont_jingle_bells",
    "jingle_bells",
})


def _k(name: str) -> int:
    for flat, sharp in _FLAT_EQUIV.items():
        if name.startswith(flat) and name[len(flat):].lstrip("-").isdigit():
            name = sharp + name[len(flat):]
            break
    return KEY_INFO[name][0]


def _seq_to_notes(
    seq: list[tuple[str | tuple[str, ...] | None, float, int]],
    bpm: float,
    legato: float = 0.88,
) -> list[tuple[float, float, int, int]]:
    """Convert sequential `(keys_or_None_for_rest, beats, velocity)` items into MIDI note tuples."""
    beat_s = 60.0 / bpm
    t = 0.0
    out: list[tuple[float, float, int, int]] = []
    for keys, beats, vel in seq:
        dur = beats * beat_s
        if keys is not None:
            note_len = max(0.055, dur * legato)
            k_tuple = (keys,) if isinstance(keys, str) else keys
            for kn in k_tuple:
                out.append((round(t, 6), round(t + note_len, 6), _k(kn), vel))
        t += dur
    return out


def _bars_pedal(
    bar_windows_beats: list[tuple[float, float]],
    bpm: float,
    depress_offset_beats: float = 0.08,
    release_early_beats: float = 0.10,
) -> list[tuple[float, int]]:
    """Build clean CC64 sustain pedal depress/release cycles over `[start_beat, end_beat]` windows."""
    beat_s = 60.0 / bpm
    events: list[tuple[float, int]] = []
    for b_start, b_end in bar_windows_beats:
        t_down = round((b_start + depress_offset_beats) * beat_s, 6)
        t_up = round(max(t_down + 0.05, (b_end - release_early_beats) * beat_s), 6)
        events.append((t_down, 127))
        events.append((t_up, 0))
    return events


def _piece_01_fur_elise() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # Ludwig van Beethoven — Bagatelle No. 25 in A minor ("Für Elise"), WoO 59 (3/8, 1 beat = eighth)
    bpm = 132.0
    phrase_a1 = [
        ("E5", 0.5, 72), ("Ds5", 0.5, 70),
        ("E5", 0.5, 74), ("Ds5", 0.5, 70), ("E5", 0.5, 74), ("B4", 0.5, 72), ("D5", 0.5, 72), ("C5", 0.5, 70),
        ("A4", 1.0, 74), (None, 0.5, 0), ("C4", 0.5, 64), ("E4", 0.5, 68), ("A4", 0.5, 72),
        ("B4", 1.0, 74), (None, 0.5, 0), ("E4", 0.5, 66), ("Gs4", 0.5, 70), ("B4", 0.5, 72),
        ("C5", 1.0, 76), (None, 0.5, 0), ("E4", 0.5, 66), ("E5", 0.5, 72), ("Ds5", 0.5, 70),
        ("E5", 0.5, 74), ("Ds5", 0.5, 70), ("E5", 0.5, 74), ("B4", 0.5, 72), ("D5", 0.5, 72), ("C5", 0.5, 70),
        ("A4", 1.0, 74), (None, 0.5, 0), ("C4", 0.5, 64), ("E4", 0.5, 68), ("A4", 0.5, 72),
        ("B4", 1.0, 74), (None, 0.5, 0), ("E4", 0.5, 66), ("C5", 0.5, 74), ("B4", 0.5, 72),
    ]
    bridge_and_b = [
        ("A4", 1.0, 74), (None, 0.5, 0), ("B4", 0.5, 74), ("C5", 0.5, 76), ("D5", 0.5, 78),
        ("E5", 1.5, 84), ("G4", 0.5, 70), ("F5", 0.5, 82), ("E5", 0.5, 80),
        ("D5", 1.5, 82), ("F4", 0.5, 68), ("E5", 0.5, 80), ("D5", 0.5, 78),
        ("C5", 1.5, 80), ("E4", 0.5, 66), ("D5", 0.5, 78), ("C5", 0.5, 76),
        ("B4", 1.0, 74), (None, 0.5, 0), ("E4", 0.5, 66), ("E5", 0.5, 72), ("Ds5", 0.5, 70),
        ("E5", 0.5, 74), ("Ds5", 0.5, 70), ("E5", 0.5, 74), ("B4", 0.5, 72), ("D5", 0.5, 72), ("C5", 0.5, 70),
        ("A4", 1.0, 74), (None, 0.5, 0), ("C4", 0.5, 64), ("E4", 0.5, 68), ("A4", 0.5, 72),
        ("B4", 1.0, 74), (None, 0.5, 0), ("E4", 0.5, 66), ("C5", 0.5, 74), ("B4", 0.5, 72),
        ("A4", 2.0, 74),
    ]
    return bpm, _seq_to_notes(phrase_a1 + bridge_and_b, bpm=bpm, legato=0.90), None


def _piece_02_canon_in_d() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # Johann Pachelbel — Canon in D major, P. 37 (4/4, D - A - Bm - F#m - G - D - G - A)
    bpm = 68.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        # Cycle 1: 2-voice lyrical dyads (6ths & 5ths)
        (("A4", "Fs5"), 2.0, 74), (("A4", "E5"), 2.0, 72),
        (("Fs4", "D5"), 2.0, 72), (("Fs4", "Cs5"), 2.0, 70),
        (("D4", "B4"), 2.0, 72), (("D4", "A4"), 2.0, 70),
        (("D4", "B4"), 2.0, 74), (("E4", "Cs5"), 2.0, 76),
        # Cycle 2: Quarter-note descending/arch variation
        ("Fs5", 1.0, 78), ("D5", 1.0, 74), ("E5", 1.0, 76), ("Cs5", 1.0, 74),
        ("D5", 1.0, 76), ("B4", 1.0, 72), ("Cs5", 1.0, 74), ("A4", 1.0, 72),
        ("B4", 1.0, 74), ("G4", 1.0, 72), ("A4", 1.0, 74), ("Fs4", 1.0, 70),
        ("G4", 1.0, 74), ("B4", 1.0, 76), ("A4", 1.0, 78), ("Cs5", 1.0, 80),
        # Cycle 3: Eighth-note flowing variation + tonic cadence
        ("D5", 0.5, 82), ("Cs5", 0.5, 78), ("D5", 0.5, 82), ("Fs4", 0.5, 74),
        ("A4", 0.5, 78), ("G4", 0.5, 76), ("A4", 0.5, 78), ("E4", 0.5, 74),
        ("Fs4", 0.5, 76), ("D4", 0.5, 72), ("Fs4", 0.5, 76), ("B4", 0.5, 80),
        ("A4", 0.5, 78), ("Fs4", 0.5, 74), ("A4", 0.5, 78), ("Cs5", 0.5, 82),
        ("B4", 0.5, 82), ("D5", 0.5, 84), ("Cs5", 0.5, 82), ("B4", 0.5, 80),
        ("A4", 0.5, 78), ("Fs4", 0.5, 74), ("D4", 0.5, 72), ("Fs4", 0.5, 76),
        ("G4", 0.5, 78), ("B4", 0.5, 80), ("A4", 0.5, 78), ("G4", 0.5, 76),
        ("A4", 0.5, 80), ("E4", 0.5, 76), ("A4", 0.5, 80), ("Cs5", 0.5, 84),
        (("Fs4", "A4", "D5"), 3.0, 82),
    ]
    windows = [(2.0 * i, 2.0 * (i + 1)) for i in range(24)] + [(48.0, 51.0)]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.92), _bars_pedal(windows, bpm=bpm)


def _piece_03_minuet_in_g() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # Christian Petzold — Minuet in G major, BWV Anh. 114 (3/4, bars 1-16)
    bpm = 116.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        # Bars 1-4
        (("B4", "D5"), 1.0, 82), ("G4", 0.5, 76), ("A4", 0.5, 78), ("B4", 0.5, 80), ("C5", 0.5, 82),
        ("D5", 1.0, 84), ("G4", 1.0, 76), ("G4", 1.0, 74),
        (("C5", "E5"), 1.0, 84), ("C5", 0.5, 78), ("D5", 0.5, 80), ("E5", 0.5, 82), ("Fs5", 0.5, 84),
        ("G5", 1.0, 86), ("G4", 1.0, 76), ("G4", 1.0, 74),
        # Bars 5-8
        (("A4", "C5"), 1.0, 82), ("D5", 0.5, 80), ("C5", 0.5, 78), ("B4", 0.5, 76), ("A4", 0.5, 76),
        ("B4", 1.0, 80), ("C5", 0.5, 78), ("B4", 0.5, 76), ("A4", 0.5, 74), ("G4", 0.5, 74),
        ("Fs4", 1.0, 78), ("G4", 0.5, 76), ("A4", 0.5, 78), ("B4", 0.5, 80), ("G4", 0.5, 76),
        (("D4", "B4"), 1.0, 82), (("Fs4", "A4"), 2.0, 78),
        # Bars 9-12
        (("B4", "D5"), 1.0, 82), ("G4", 0.5, 76), ("A4", 0.5, 78), ("B4", 0.5, 80), ("C5", 0.5, 82),
        ("D5", 1.0, 84), ("G4", 1.0, 76), ("G4", 1.0, 74),
        (("C5", "E5"), 1.0, 84), ("C5", 0.5, 78), ("D5", 0.5, 80), ("E5", 0.5, 82), ("Fs5", 0.5, 84),
        ("G5", 1.0, 86), ("G4", 1.0, 76), ("G4", 1.0, 74),
        # Bars 13-16
        (("A4", "C5"), 1.0, 82), ("D5", 0.5, 80), ("C5", 0.5, 78), ("B4", 0.5, 76), ("A4", 0.5, 76),
        ("B4", 1.0, 80), ("C5", 0.5, 78), ("B4", 0.5, 76), ("A4", 0.5, 74), ("G4", 0.5, 74),
        ("A4", 1.0, 80), ("B4", 0.5, 78), ("A4", 0.5, 76), ("G4", 0.5, 74), ("Fs4", 0.5, 74),
        (("B3", "G4"), 3.0, 84),
    ]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.84), None


def _piece_04_rondo_alla_turca() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # W. A. Mozart — Piano Sonata No. 11 in A major, K. 331, III. Alla Turca (2/4, bars 1-16)
    bpm = 116.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        # Pickup + Bars 1-8 (A minor -> E minor)
        ("B4", 0.25, 78), ("A4", 0.25, 76), ("Gs4", 0.25, 76), ("A4", 0.25, 78),
        ("C5", 1.0, 84), ("D5", 0.25, 80), ("C5", 0.25, 78), ("B4", 0.25, 78), ("C5", 0.25, 80),
        ("E5", 1.0, 86), ("F5", 0.25, 82), ("E5", 0.25, 80), ("Ds5", 0.25, 80), ("E5", 0.25, 82),
        ("B5", 0.25, 86), ("A5", 0.25, 84), ("Gs5", 0.25, 84), ("A5", 0.25, 86),
        ("B5", 0.25, 88), ("A5", 0.25, 86), ("Gs5", 0.25, 84), ("A5", 0.25, 86),
        ("C6", 1.0, 92), ("A5", 0.5, 86), ("C6", 0.5, 88),
        ("B5", 0.5, 88), (("Fs5", "A5"), 0.5, 84), (("E5", "G5"), 0.5, 82), (("Fs5", "A5"), 0.5, 84),
        ("B5", 0.5, 88), (("Fs5", "A5"), 0.5, 84), (("E5", "G5"), 0.5, 82), (("Fs5", "A5"), 0.5, 84),
        ("B5", 0.5, 88), (("Fs5", "A5"), 0.5, 84), (("E5", "G5"), 0.5, 82), (("Ds5", "Fs5"), 0.5, 82),
        ("E5", 1.0, 86),
        # Pickup + Bars 9-16 (C major -> A minor return)
        ("E5", 0.5, 88), ("F5", 0.5, 88),
        ("G5", 0.5, 92), ("G5", 0.5, 90), ("A5", 0.25, 88), ("G5", 0.25, 86), ("F5", 0.25, 84), ("E5", 0.25, 84),
        ("D5", 1.0, 88), ("E5", 0.5, 88), ("F5", 0.5, 88),
        ("G5", 0.5, 92), ("G5", 0.5, 90), ("A5", 0.25, 88), ("G5", 0.25, 86), ("F5", 0.25, 84), ("E5", 0.25, 84),
        ("D5", 1.0, 86), ("B4", 0.5, 80), ("C5", 0.5, 80),
        ("D5", 0.5, 84), ("D5", 0.5, 82), ("E5", 0.25, 82), ("D5", 0.25, 80), ("C5", 0.25, 78), ("B4", 0.25, 78),
        ("A4", 1.0, 82), ("B4", 0.5, 80), ("C5", 0.5, 80),
        ("D5", 0.5, 84), ("D5", 0.5, 82), ("E5", 0.25, 82), ("D5", 0.25, 80), ("C5", 0.25, 78), ("B4", 0.25, 78),
        ("A4", 1.5, 86),
    ]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.80), None


def _piece_05_greensleeves() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # Traditional English (16th c.) — Greensleeves (E minor / G major, 3/4 dotted rhythm)
    bpm = 102.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        # Verse (E minor / Dorian + harmonic minor inflections)
        ("E4", 1.0, 72),
        (("E4", "G4"), 2.0, 78), ("A4", 1.0, 76),
        ("B4", 1.5, 82), ("Cs5", 0.5, 78), ("B4", 1.0, 80),
        (("Fs4", "A4"), 2.0, 78), ("Fs4", 1.0, 74),
        ("D4", 1.5, 74), ("E4", 0.5, 72), ("Fs4", 1.0, 76),
        (("E4", "G4"), 2.0, 78), ("E4", 1.0, 74),
        ("E4", 1.5, 76), ("Ds4", 0.5, 74), ("E4", 1.0, 76),
        (("Ds4", "Fs4"), 2.0, 78), ("Ds4", 1.0, 74),
        ("B3", 2.0, 72), ("E4", 1.0, 74),
        (("E4", "G4"), 2.0, 78), ("A4", 1.0, 76),
        ("B4", 1.5, 82), ("Cs5", 0.5, 78), ("B4", 1.0, 80),
        (("Fs4", "A4"), 2.0, 78), ("Fs4", 1.0, 74),
        ("D4", 1.5, 74), ("E4", 0.5, 72), ("Fs4", 1.0, 76),
        ("G4", 1.5, 80), ("Fs4", 0.5, 76), ("E4", 1.0, 74),
        ("Ds4", 1.5, 76), ("Cs4", 0.5, 72), ("Ds4", 1.0, 74),
        (("B3", "E4"), 3.0, 78), (("B3", "E4"), 2.0, 74),
        # Refrain ("Greensleeves was all my joy" — G major -> E minor)
        (None, 1.0, 0),
        (("B4", "D5"), 3.0, 86),
        ("D5", 1.5, 86), ("Cs5", 0.5, 82), ("B4", 1.0, 82),
        (("Fs4", "A4"), 2.0, 80), ("Fs4", 1.0, 74),
        ("D4", 1.5, 74), ("E4", 0.5, 72), ("Fs4", 1.0, 76),
        ("G4", 2.0, 78), ("E4", 1.0, 74),
        ("E4", 1.5, 76), ("Ds4", 0.5, 74), ("E4", 1.0, 76),
        ("Fs4", 2.0, 78), ("Ds4", 1.0, 74),
        ("B3", 3.0, 72),
        (("B4", "D5"), 3.0, 88),
        ("D5", 1.5, 86), ("Cs5", 0.5, 82), ("B4", 1.0, 82),
        (("Fs4", "A4"), 2.0, 80), ("Fs4", 1.0, 74),
        ("D4", 1.5, 74), ("E4", 0.5, 72), ("Fs4", 1.0, 76),
        ("G4", 1.5, 80), ("Fs4", 0.5, 76), ("E4", 1.0, 74),
        (("B3", "Ds4"), 1.5, 78), ("Cs4", 0.5, 74), ("Ds4", 1.0, 76),
        (("B3", "E4"), 4.0, 80),
    ]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.88), None


def _piece_06_chopin_prelude_op28_no7() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # Frédéric Chopin — Prelude Op. 28, No. 7 in A major (3/4, complete 16-bar parallel period)
    bpm = 76.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        # Phrase 1 (m.0-2, E7)
        ("E4", 1.0, 62),
        (("Gs4", "Cs5"), 0.75, 68), (("Gs4", "D5"), 0.25, 66), (("D4", "Gs4", "B4"), 2.0, 66),
        (("D4", "Gs4", "B4"), 2.0, 64),
        # Phrase 2 (m.2-4, A major)
        ("E4", 1.0, 62),
        (("Cs4", "E4", "A4"), 0.75, 68), (("D4", "Fs4", "B4"), 0.25, 66), (("E4", "A4", "Cs5"), 2.0, 68),
        (("E4", "A4", "Cs5"), 2.0, 64),
        # Phrase 3 (m.4-6, E7)
        ("Fs4", 1.0, 64),
        (("Fs4", "B4", "D5"), 0.75, 70), (("D4", "Gs4", "B4"), 0.25, 68), (("D4", "E4", "Gs4"), 2.0, 66),
        (("D4", "E4", "Gs4"), 2.0, 64),
        # Phrase 4 (m.6-8, A major)
        ("E4", 1.0, 60),
        (("Cs4", "E4", "A4"), 0.75, 66), (("Cs4", "E4", "A4"), 0.25, 64), (("Cs4", "E4", "A4"), 2.0, 66),
        (("Cs4", "E4", "A4"), 2.0, 62),
        # Phrase 5 (m.8-10, E7)
        ("E4", 1.0, 64),
        (("Gs4", "Cs5"), 0.75, 70), (("Gs4", "D5"), 0.25, 68), (("D4", "Gs4", "B4"), 2.0, 68),
        (("D4", "Gs4", "B4"), 2.0, 66),
        # Phrase 6 (m.10-12, F#7 -> Bm secondary-dominant climax)
        ("Cs5", 1.0, 74),
        (("As4", "Cs5", "Fs5"), 0.75, 84), (("As4", "Cs5", "E5"), 0.25, 80), (("Fs4", "B4", "D5"), 2.0, 80),
        (("Fs4", "B4", "D5"), 2.0, 76),
        # Phrase 7 (m.12-14, E7)
        ("Fs4", 1.0, 68),
        (("Fs4", "B4", "D5"), 0.75, 72), (("D4", "Gs4", "B4"), 0.25, 68), (("D4", "E4", "Gs4"), 2.0, 66),
        (("D4", "E4", "Gs4"), 2.0, 62),
        # Phrase 8 (m.14-16, A major pianissimo close)
        ("E4", 1.0, 56),
        (("Cs4", "E4", "A4"), 0.75, 60), (("Cs4", "E4", "A4"), 0.25, 56), (("Cs4", "E4", "A4"), 2.0, 58),
        (("Cs4", "E4", "A4"), 2.5, 54),
    ]
    # 8 two-bar harmony windows starting at beat 1.0 (after initial 1-beat pickup)
    windows = [(1.0 + 6.0 * i, 1.0 + 6.0 * (i + 1) - 1.0) for i in range(8)]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.90), _bars_pedal(windows, bpm=bpm)


def _piece_07_gymnopedie_no1() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # Erik Satie — Gymnopédie No. 1 (3/4, D major / Gmaj7 <-> Dmaj7 + E Dorian shift)
    bpm = 66.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        # Bars 1-4: Alternating Gmaj7 and Dmaj7 accompaniment
        ("G3", 1.0, 56), (("B3", "D4", "Fs4"), 2.0, 60),
        ("D3", 1.0, 54), (("A3", "Cs4", "Fs4"), 2.0, 58),
        ("G3", 1.0, 56), (("B3", "D4", "Fs4"), 2.0, 60),
        ("D3", 1.0, 54), (("A3", "Cs4", "Fs4"), 2.0, 58),
        # Bars 5-10: First statement of cantabile melody
        (("B4", "D5"), 1.0, 60), ("Fs5", 1.0, 70), ("A5", 1.0, 74),
        ("G5", 1.0, 72), ("Fs5", 1.0, 70), ("Cs5", 1.0, 68),
        ("B4", 1.0, 68), ("Cs5", 1.0, 70), ("D5", 1.0, 72),
        ("A4", 3.0, 66),
        ("Fs4", 1.0, 64), (("B3", "D4", "Fs4"), 2.0, 58),
        ("D3", 1.0, 54), (("A3", "Cs4", "Fs4"), 2.0, 58),
        # Bars 11-19: Second statement climbing to F#5 + E-Dorian modal cadence
        ("G3", 1.0, 56), ("Fs5", 1.0, 72), ("A5", 1.0, 76),
        ("G5", 1.0, 74), ("Fs5", 1.0, 72), ("Cs5", 1.0, 70),
        ("B4", 1.0, 70), ("Cs5", 1.0, 72), ("D5", 1.0, 74),
        ("A4", 3.0, 68),
        ("Cs5", 3.0, 72),
        ("Fs5", 3.0, 74),
        ("E3", 1.0, 56), (("G3", "B3", "E4"), 2.0, 62),
        ("E4", 1.0, 64), ("A4", 1.0, 68), ("B4", 1.0, 70),
        ("C5", 1.0, 72), ("E5", 1.0, 74), ("D5", 1.0, 72),
        ("B4", 1.0, 70), ("D5", 1.0, 72), ("C5", 1.0, 68),
        ("B4", 3.0, 66),
        (("A3", "D4", "Fs4"), 3.0, 62),
    ]
    windows = [(3.0 * i, 3.0 * (i + 1)) for i in range(22)]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.92), _bars_pedal(windows, bpm=bpm)


def _piece_08_bach_prelude_c_bwv846() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # J. S. Bach — Prelude No. 1 in C major, BWV 846 (WTC I, broken-chord 16th-note arpeggios, bars 1-11 cadence)
    bpm = 80.0
    cells = [
        ("C4", "E4", "G4", "C5", "E5"),   # Bar 1: C
        ("C4", "D4", "A4", "D5", "F5"),   # Bar 2: Dm7/C
        ("B3", "D4", "G4", "D5", "F5"),   # Bar 3: G7/B
        ("C4", "E4", "G4", "C5", "E5"),   # Bar 4: C
        ("C4", "E4", "A4", "E5", "A5"),   # Bar 5: Am/C
        ("C4", "D4", "Fs4", "A4", "D5"),  # Bar 6: D7/C
        ("B3", "D4", "G4", "D5", "G5"),   # Bar 7: G/B
        ("B3", "C4", "E4", "G4", "C5"),   # Bar 8: Cmaj7/B
        ("A3", "C4", "E4", "G4", "C5"),   # Bar 9: Am7
        ("D3", "A3", "D4", "Fs4", "C5"),  # Bar 10: D7
        ("G3", "B3", "D4", "G4", "B4"),   # Bar 11: G
    ]
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = []
    for idx, (p0, p1, p2, p3, p4) in enumerate(cells):
        pattern = [p0, p1, p2, p3, p4, p2, p3, p4]
        for j, kn in enumerate(pattern):
            dur = 1.5 if (idx == len(cells) - 1 and j == len(pattern) - 1) else 0.25
            vel = 74 + (2 * (j % 4))
            seq.append((kn, dur, vel))
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.90), None


def _piece_09_brahms_lullaby() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # Johannes Brahms — Wiegenlied ("Lullaby"), Op. 49, No. 4 (Eb major, 3/4, wide octave leaps)
    bpm = 84.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        ("G4", 0.5, 64), ("G4", 0.5, 66),
        ("Bb4", 2.0, 72), ("G4", 0.5, 66), ("G4", 0.5, 68),
        (("Eb4", "Bb4"), 2.0, 74), ("G4", 0.5, 68), ("Bb4", 0.5, 72),
        ("Eb5", 1.0, 78), ("D5", 1.5, 76), ("C5", 0.5, 72),
        ("C5", 1.0, 72), ("Bb4", 1.0, 70), ("F4", 0.5, 66), ("G4", 0.5, 68),
        ("Ab4", 1.0, 72), ("F4", 1.0, 68), ("F4", 0.5, 66), ("G4", 0.5, 68),
        ("Ab4", 2.0, 74), ("F4", 0.5, 68), ("Ab4", 0.5, 72),
        ("D5", 0.5, 76), ("C5", 0.5, 74), ("Bb4", 1.0, 74), ("D5", 1.0, 78),
        (("G4", "Eb5"), 2.0, 80), ("Eb4", 0.5, 68), ("Eb4", 0.5, 70),
        (("Ab4", "Eb5"), 2.0, 82), ("C5", 0.5, 76), ("Ab4", 0.5, 72),
        (("G4", "Bb4"), 2.0, 76), ("G4", 0.5, 70), ("Eb4", 0.5, 68),
        ("Ab4", 1.0, 74), ("Bb4", 1.0, 76), ("C5", 1.0, 78),
        (("G4", "Bb4"), 2.0, 74), ("Eb4", 0.5, 68), ("Eb4", 0.5, 70),
        (("Ab4", "Eb5"), 2.0, 82), ("C5", 0.5, 76), ("Ab4", 0.5, 72),
        (("G4", "Bb4"), 2.0, 76), ("G4", 0.5, 70), ("Eb4", 0.5, 68),
        ("Ab4", 1.0, 74), ("G4", 1.0, 70), ("F4", 1.0, 68),
        (("G3", "Bb3", "Eb4"), 3.0, 70),
    ]
    windows = [(1.0 + 3.0 * i, 1.0 + 3.0 * (i + 1)) for i in range(16)]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.90), _bars_pedal(windows, bpm=bpm)


def _piece_10_swan_lake_theme() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # P. I. Tchaikovsky — Swan Lake, Op. 20, Act II Scene (No. 10) in original B minor (4/4)
    bpm = 76.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        # Bars 1-4: Main oboe theme + harp B-minor octave arpeggio
        ("Fs5", 2.0, 76), ("B4", 0.5, 70), ("Cs5", 0.5, 72), ("D5", 0.5, 74), ("E5", 0.5, 76),
        ("Fs5", 1.5, 80), ("D5", 0.5, 74), ("Fs5", 2.0, 78),
        ("Fs5", 1.5, 80), ("B4", 0.5, 72), ("D5", 0.5, 74), ("B4", 0.5, 72), ("G4", 0.5, 70), ("D5", 0.5, 74),
        ("B4", 2.0, 74), ("B3", 0.5, 64), ("D4", 0.5, 66), ("Fs4", 0.5, 70), ("B4", 0.5, 74),
        # Bars 5-8: Repeat leading into middle episode
        ("Fs5", 2.0, 78), ("B4", 0.5, 72), ("Cs5", 0.5, 74), ("D5", 0.5, 76), ("E5", 0.5, 78),
        ("Fs5", 1.5, 82), ("D5", 0.5, 76), ("Fs5", 2.0, 80),
        ("Fs5", 1.5, 82), ("B4", 0.5, 72), ("D5", 0.5, 74), ("B4", 0.5, 72), ("G4", 0.5, 70), ("D5", 0.5, 74),
        ("B4", 2.0, 76), ("B4", 0.5, 74), ("Cs5", 0.5, 76), ("D5", 0.5, 78), ("B4", 0.5, 76),
        # Bars 9-13: Sequential episode + F#7 melodic-minor G#/A# chromatic ascent
        ("E5", 2.0, 82), ("D5", 0.5, 78), ("Cs5", 0.5, 76), ("B4", 0.5, 74), ("Cs5", 0.5, 76),
        ("D5", 1.5, 80), ("Cs5", 0.5, 78), ("B4", 1.0, 76), ("D5", 0.5, 78), ("E5", 0.5, 80),
        ("Fs5", 2.0, 86), ("E5", 0.5, 82), ("D5", 0.5, 80), ("Cs5", 0.5, 78), ("D5", 0.5, 80),
        ("E5", 1.5, 84), ("D5", 0.5, 80), ("Cs5", 2.0, 82),
        ("Fs4", 0.5, 74), ("Gs4", 0.5, 76), ("As4", 0.5, 78), ("B4", 0.5, 80),
        ("Cs5", 0.5, 82), ("D5", 0.5, 84), ("E5", 0.5, 86), ("Fs5", 0.5, 88),
        # Bars 14-16: Climax return & B-minor cadence
        (("B4", "Fs5"), 2.0, 90), ("B4", 0.5, 80), ("Cs5", 0.5, 82), ("D5", 0.5, 84), ("E5", 0.5, 86),
        (("As4", "Fs5"), 1.5, 88), ("D5", 0.5, 82), (("B4", "Fs5"), 2.0, 86),
        (("D4", "Fs4", "B4"), 3.0, 80),
    ]
    windows = [(4.0 * i, 4.0 * (i + 1)) for i in range(15)] + [(60.0, 63.0)]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.90), _bars_pedal(windows, bpm=bpm)


def _piece_11_schumann_melody_op68_1() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # Robert Schumann — Album for the Young, Op. 68, No. 1 ("Melodie", C major, true 2-voice RH polyphony)
    bpm = 92.0
    beat_s = 60.0 / bpm

    # Soprano: (start_beat, dur_beats, key, vel)
    soprano = [
        # Bars 1-4 (C major -> G major half/authentic cadence)
        (0.0, 1.5, "E5", 82), (1.5, 0.5, "D5", 78), (2.0, 1.0, "C5", 80), (3.0, 1.0, "B4", 78),
        (4.0, 1.0, "A4", 78), (5.0, 1.0, "D5", 82), (6.0, 1.0, "C5", 80), (7.0, 1.0, "B4", 78),
        (8.0, 1.5, "D5", 82), (9.5, 0.5, "C5", 78), (10.0, 1.0, "B4", 80), (11.0, 1.0, "A4", 78),
        (12.0, 1.0, "A4", 78), (13.0, 3.0, "G4", 76),
        # Bars 5-8 (B section sequential arch)
        (16.0, 1.5, "B4", 80), (17.5, 0.5, "C5", 78), (18.0, 1.0, "D5", 82), (19.0, 1.0, "B4", 78),
        (20.0, 1.5, "C5", 82), (21.5, 0.5, "D5", 80), (22.0, 1.0, "E5", 84), (23.0, 1.0, "C5", 80),
        (24.0, 1.0, "F5", 86), (25.0, 1.0, "E5", 84), (26.0, 1.0, "D5", 82), (27.0, 1.0, "C5", 80),
        (28.0, 1.0, "C5", 80), (29.0, 3.0, "B4", 76),
        # Bars 9-12 (A' return to C major tonic)
        (32.0, 1.5, "E5", 82), (33.5, 0.5, "D5", 78), (34.0, 1.0, "C5", 80), (35.0, 1.0, "B4", 78),
        (36.0, 1.0, "A4", 78), (37.0, 1.0, "D5", 82), (38.0, 1.0, "C5", 80), (39.0, 1.0, "B4", 78),
        (40.0, 1.5, "C5", 82), (41.5, 0.5, "B4", 78), (42.0, 1.0, "A4", 80), (43.0, 1.0, "D5", 82),
        (44.0, 1.0, "B4", 78), (45.0, 3.0, "C5", 80),
    ]

    # Alto inner voice (strictly below soprano & within <= 9 semitones so 1 hand holds soprano while moving alto)
    alto = [
        # Bars 1-4
        (0.0, 0.5, "G4", 66), (0.5, 0.5, "C5", 68), (1.0, 0.5, "G4", 66), (1.5, 0.5, "F4", 66),
        (2.0, 0.5, "E4", 66), (2.5, 0.5, "A4", 68), (3.0, 0.5, "D4", 66), (3.5, 0.5, "G4", 68),
        (4.0, 1.0, "C4", 66), (5.0, 1.0, "F4", 68), (6.0, 1.0, "E4", 66), (7.0, 1.0, "D4", 66),
        (8.0, 0.5, "Fs4", 66), (8.5, 0.5, "A4", 68), (9.0, 1.0, "Fs4", 66),
        (10.0, 1.0, "G4", 68), (11.0, 1.0, "C4", 66),
        (12.0, 1.0, "Cs4", 66), (13.0, 1.0, "D4", 66), (14.0, 2.0, "B3", 64),
        # Bars 5-8
        (16.0, 0.5, "D4", 66), (16.5, 0.5, "G4", 68), (17.0, 1.0, "F4", 66),
        (18.0, 1.0, "F4", 68), (19.0, 1.0, "D4", 66),
        (20.0, 0.5, "E4", 66), (20.5, 0.5, "G4", 68), (21.0, 1.0, "G4", 66),
        (22.0, 1.0, "G4", 68), (23.0, 1.0, "E4", 66),
        (24.0, 1.0, "A4", 70), (25.0, 1.0, "G4", 68), (26.0, 1.0, "F4", 68), (27.0, 1.0, "E4", 66),
        (28.0, 1.0, "D4", 66), (29.0, 1.0, "G4", 68), (30.0, 2.0, "D4", 64),
        # Bars 9-12
        (32.0, 0.5, "G4", 66), (32.5, 0.5, "C5", 68), (33.0, 0.5, "G4", 66), (33.5, 0.5, "F4", 66),
        (34.0, 0.5, "E4", 66), (34.5, 0.5, "A4", 68), (35.0, 0.5, "D4", 66), (35.5, 0.5, "G4", 68),
        (36.0, 1.0, "C4", 66), (37.0, 1.0, "F4", 68), (38.0, 1.0, "E4", 66), (39.0, 1.0, "D4", 66),
        (40.0, 1.0, "E4", 68), (41.0, 1.0, "E4", 66), (42.0, 1.0, "C4", 66), (43.0, 1.0, "F4", 68),
        (44.0, 1.0, "D4", 66), (45.0, 3.0, "E4", 68),
    ]

    notes: list[tuple[float, float, int, int]] = []
    for st_b, dur_b, kn, vel in soprano + alto:
        st_s = round(st_b * beat_s, 6)
        en_s = round((st_b + dur_b * 0.90) * beat_s, 6)
        notes.append((st_s, en_s, _k(kn), vel))
    notes.sort(key=lambda x: (x[0], x[2], x[1]))
    return bpm, notes, None


def _piece_12_mozart_sonata_k545_i() -> tuple[float, list[tuple[float, float, int, int]], list[tuple[float, int]] | None]:
    # W. A. Mozart — Piano Sonata No. 16 in C major, K. 545, I. Allegro (opening theme + scales + Alberti)
    bpm = 120.0
    seq: list[tuple[str | tuple[str, ...] | None, float, int]] = [
        # Bars 1-4: Opening C-major theme
        ("C5", 2.0, 82), ("E5", 1.0, 80), ("G5", 1.0, 84),
        ("B4", 1.5, 80), ("C5", 0.25, 76), ("D5", 0.25, 78), ("C5", 1.0, 80), ("E4", 0.5, 68), ("G4", 0.5, 70),
        ("A5", 2.0, 86), ("G5", 1.0, 84), ("C6", 1.0, 88),
        ("G5", 1.0, 82), ("F5", 0.25, 78), ("E5", 0.25, 76), ("F5", 0.25, 78), ("D5", 0.25, 76),
        ("E5", 1.0, 82), ("C5", 0.5, 74), ("G4", 0.5, 72),
        # Bars 5-7: Signature 16th-note C-major scale cascades
        ("A4", 0.25, 78), ("B4", 0.25, 78), ("C5", 0.25, 80), ("D5", 0.25, 80),
        ("E5", 0.25, 82), ("F5", 0.25, 82), ("G5", 0.25, 84), ("A5", 0.25, 86),
        ("G5", 0.25, 84), ("F5", 0.25, 82), ("E5", 0.25, 80), ("D5", 0.25, 80),
        ("C5", 0.25, 78), ("B4", 0.25, 78), ("A4", 0.25, 76), ("G4", 0.25, 76),
        ("F4", 0.25, 76), ("G4", 0.25, 76), ("A4", 0.25, 78), ("B4", 0.25, 78),
        ("C5", 0.25, 80), ("D5", 0.25, 80), ("E5", 0.25, 82), ("F5", 0.25, 84),
        ("E5", 0.25, 82), ("D5", 0.25, 80), ("C5", 0.25, 78), ("B4", 0.25, 78),
        ("A4", 0.25, 76), ("G4", 0.25, 76), ("F4", 0.25, 74), ("E4", 0.25, 74),
        ("D4", 0.25, 74), ("E4", 0.25, 76), ("F4", 0.25, 76), ("G4", 0.25, 78),
        ("A4", 0.25, 80), ("B4", 0.25, 80), ("C5", 0.25, 82), ("D5", 0.25, 84),
        ("B4", 0.25, 80), ("G4", 0.25, 78), ("A4", 0.25, 80), ("B4", 0.25, 82),
        ("C5", 0.25, 82), ("D5", 0.25, 84), ("E5", 0.25, 86), ("Fs5", 0.25, 86),
        # Bars 8-10: Arrival on G major + Alberti broken-chord passagework to half-cadence
        ("G5", 1.0, 88), ("D5", 0.5, 82), ("B4", 0.5, 80),
        ("G4", 0.25, 76), ("D5", 0.25, 80), ("B4", 0.25, 78), ("D5", 0.25, 80),
        ("Fs4", 0.25, 76), ("D5", 0.25, 80), ("A4", 0.25, 78), ("D5", 0.25, 80),
        ("G4", 0.25, 76), ("D5", 0.25, 80), ("B4", 0.25, 78), ("D5", 0.25, 80),
        ("G4", 1.5, 84),
    ]
    return bpm, _seq_to_notes(seq, bpm=bpm, legato=0.84), None


def seal_blind_benchmarks() -> None:
    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    for old in BLIND_DIR.glob("*.mid"):
        old.unlink()

    builders = [
        (
            "blind_01_fur_elise.mid",
            "beethoven_woo59",
            "Ludwig van Beethoven — Bagatelle No. 25 in A minor ('Für Elise'), WoO 59",
            _piece_01_fur_elise,
        ),
        (
            "blind_02_canon_in_d.mid",
            "pachelbel_canon_d",
            "Johann Pachelbel — Canon in D major, P. 37",
            _piece_02_canon_in_d,
        ),
        (
            "blind_03_minuet_in_g.mid",
            "petzold_bwv_anh114",
            "Christian Petzold — Minuet in G major, BWV Anh. 114",
            _piece_03_minuet_in_g,
        ),
        (
            "blind_04_rondo_alla_turca.mid",
            "mozart_k331_iii",
            "Wolfgang Amadeus Mozart — Piano Sonata No. 11 in A major, K. 331, III. Alla Turca",
            _piece_04_rondo_alla_turca,
        ),
        (
            "blind_05_greensleeves.mid",
            "trad_greensleeves",
            "Traditional English (16th c.) — Greensleeves",
            _piece_05_greensleeves,
        ),
        (
            "blind_06_chopin_prelude_op28_no7.mid",
            "chopin_op28_7",
            "Frédéric Chopin — Prelude Op. 28, No. 7 in A major",
            _piece_06_chopin_prelude_op28_no7,
        ),
        (
            "blind_07_gymnopedie_no1.mid",
            "satie_gymnopedie_1",
            "Erik Satie — Gymnopédie No. 1",
            _piece_07_gymnopedie_no1,
        ),
        (
            "blind_08_bach_prelude_c_bwv846.mid",
            "bach_bwv846",
            "Johann Sebastian Bach — Prelude No. 1 in C major, BWV 846 (WTC Book I)",
            _piece_08_bach_prelude_c_bwv846,
        ),
        (
            "blind_09_brahms_lullaby.mid",
            "brahms_op49_4",
            "Johannes Brahms — Wiegenlied ('Lullaby'), Op. 49, No. 4",
            _piece_09_brahms_lullaby,
        ),
        (
            "blind_10_swan_lake_theme.mid",
            "tchaikovsky_op20_theme",
            "Pyotr Ilyich Tchaikovsky — Swan Lake, Op. 20, Act II Scene (No. 10)",
            _piece_10_swan_lake_theme,
        ),
        (
            "blind_11_schumann_melody_op68_1.mid",
            "schumann_op68_1",
            "Robert Schumann — Album for the Young, Op. 68, No. 1 ('Melodie')",
            _piece_11_schumann_melody_op68_1,
        ),
        (
            "blind_12_mozart_sonata_k545_i.mid",
            "mozart_k545_i",
            "Wolfgang Amadeus Mozart — Piano Sonata No. 16 in C major, K. 545, I. Allegro",
            _piece_12_mozart_sonata_k545_i,
        ),
    ]

    seen_work_ids: set[str] = set()
    seen_hashes: set[str] = set()
    manifest_pieces: list[dict[str, str]] = []

    for fname, work_id, composer_and_work, fn in builders:
        if work_id in DEV_FORBIDDEN_WORK_IDS:
            raise ValueError(f"Work-level overlap with dev benchmarks detected: {work_id}")
        if work_id in seen_work_ids:
            raise ValueError(f"Duplicate work_id in blind suite: {work_id}")
        seen_work_ids.add(work_id)

        bpm, notes, pedals = fn()
        fpath = BLIND_DIR / fname
        write_midi_score(fpath, notes=notes, pedals=pedals, bpm=bpm)

        # Strict round-trip validation without leaking note contents
        _score, diag = load_midi_score(fpath, strict=True)
        if diag.total_notes < 30:
            raise AssertionError(f"{fname}: total_notes={diag.total_notes} < 30")
        if diag.out_of_range_note_ids:
            raise AssertionError(f"{fname}: out_of_range_note_ids={diag.out_of_range_note_ids}")
        if diag.overlapping_same_pitch_count > 0:
            raise AssertionError(f"{fname}: overlapping_same_pitch_count={diag.overlapping_same_pitch_count}")
        if diag.unclosed_notes_closed_at_eof > 0:
            raise AssertionError(f"{fname}: unclosed_notes_closed_at_eof={diag.unclosed_notes_closed_at_eof}")
        if diag.zero_duration_notes_count > 0:
            raise AssertionError(f"{fname}: zero_duration_notes_count={diag.zero_duration_notes_count}")

        digest = sha256_file(fpath)
        if digest in seen_hashes:
            raise AssertionError(f"{fname}: duplicate SHA-256 hash {digest}")
        seen_hashes.add(digest)

        manifest_pieces.append({
            "file": fname,
            "work_id": work_id,
            "composer_and_work": composer_and_work,
            "sha256": digest,
        })

    sealed_manifest = {
        "suite_version": "blind_test_v1",
        "sealed_by": "Independent Blind-Test Custodian (scripts/seal_blind_benchmarks.py)",
        "isolation_policy": (
            "STRICT_DEV_EXAM_ISOLATION: Development agents and tuning loops must NOT read, parse, "
            "tune against, or run eval.py --suite blind prior to Stage 7 policy freeze. "
            "All 12 pieces are grouped by distinct work_id with zero work-level or transposed overlap "
            "with benchmarks/dev/. Note arrays, pitch histograms, and timing details are omitted by design."
        ),
        "pieces": manifest_pieces,
    }

    manifest_path = BLIND_DIR / "SEALED_MANIFEST.json"
    manifest_path.write_text(json.dumps(sealed_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Sealed and validated {len(manifest_pieces)} blind-test .mid files in {BLIND_DIR}:")
    for entry in manifest_pieces:
        print(f"  {entry['file']:<38} work_id={entry['work_id']:<24} sha256={entry['sha256']}")


if __name__ == "__main__":
    seal_blind_benchmarks()
