"""Generate the 10 standard development benchmark `.mid` files in `benchmarks/dev/`.

Covers all Stage 1 development skill unit tests & foundation pieces:
  01_c_major_scale.mid       - C major scale C4..C5 ascending & descending
  02_g_d_major_black_keys.mid- G major (F#4) & D major (F#4, C#5) scales with black keys
  03_chromatic_scale.mid     - Full 13-note chromatic scale C4..C5
  04_repeated_notes.mid      - Rapid same-key repeats at 250 ms and 125 ms intervals
  05_dyads_and_triads.mid    - 2-note dyads & 3-note triads (white + black keys)
  06_octave_leaps.mid        - Cross-octave jumps (C3..C6) and alternating octaves
  07_velocity_dynamics.mid   - Dynamic contrast (pp=28, mp=52, mf=78, f=102, ff=122)
  08_twinkle_twinkle.mid     - Twinkle Twinkle Little Star (complete 42-note melody)
  09_ode_to_joy.mid          - Beethoven Ode to Joy (complete 62-note 16-bar theme)
  10_jingle_bells.mid        - Jingle Bells Chorus (51 notes @ 112 BPM, baseline anchor)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from jingle_bells import build_jingle_bells_score  # noqa: E402
from midi_io import write_midi_score  # noqa: E402
from physics import KEY_INFO, sha256_file  # noqa: E402

DEV_DIR = ROOT / "benchmarks" / "dev"


def _k(name: str) -> int:
    return KEY_INFO[name][0]


def _seq_to_notes(
    seq: list[tuple[str | tuple[str, ...], float, int]],
    bpm: float,
    legato: float = 0.88,
) -> list[tuple[float, float, int, int]]:
    beat = 60.0 / bpm
    t = 0.0
    out: list[tuple[float, float, int, int]] = []
    for keys, beats, vel in seq:
        dur = beats * beat
        note_len = max(0.060, dur * legato)
        k_tuple = (keys,) if isinstance(keys, str) else keys
        for kn in k_tuple:
            out.append((round(t, 6), round(t + note_len, 6), _k(kn), vel))
        t += dur
    return out


def build_all_dev() -> None:
    DEV_DIR.mkdir(parents=True, exist_ok=True)
    for old in DEV_DIR.glob("*.mid"):
        old.unlink()

    specs: list[tuple[str, str, float, list[tuple[float, float, int, int]]]] = []

    # 01: C Major Scale (C4..C5 up & down)
    c_maj = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "B4", "A4", "G4", "F4", "E4", "D4", "C4"]
    specs.append((
        "01_c_major_scale.mid",
        "C major scale ascending & descending (white-key thumb crossing / position shift)",
        108.0,
        _seq_to_notes([(k, 1.0 if i < len(c_maj) - 1 else 2.0, 84) for i, k in enumerate(c_maj)], bpm=108.0),
    ))

    # 02: G Major & D Major Scales (black keys F#4, C#5)
    gd_seq = [
        "G3", "A3", "B3", "C4", "D4", "E4", "Fs4", "G4",
        "D4", "E4", "Fs4", "G4", "A4", "B4", "Cs5", "D5",
    ]
    specs.append((
        "02_g_d_major_black_keys.mid",
        "G major and D major scales testing F#4 and C#5 black-key accuracy",
        104.0,
        _seq_to_notes([(k, 2.0 if i in (7, 15) else 1.0, 84) for i, k in enumerate(gd_seq)], bpm=104.0),
    ))

    # 03: Chromatic Scale (C4..C5)
    chrom = ["C4", "Cs4", "D4", "Ds4", "E4", "F4", "Fs4", "G4", "Gs4", "A4", "As4", "B4", "C5"]
    specs.append((
        "03_chromatic_scale.mid",
        "13-note chromatic scale C4..C5 across all 5 black keys",
        100.0,
        _seq_to_notes([(k, 1.0 if i < 12 else 2.0, 82) for i, k in enumerate(chrom)], bpm=100.0),
    ))

    # 04: Repeated Notes (250 ms and 125 ms intervals)
    rep_notes: list[tuple[float, float, int, int]] = []
    t = 0.0
    for pitch_name in ("E4", "Fs4"):
        # 6x at 250 ms
        for _ in range(6):
            rep_notes.append((round(t, 6), round(t + 0.170, 6), _k(pitch_name), 86))
            t += 0.250
        t += 0.350
        # 6x at 125 ms
        for _ in range(6):
            rep_notes.append((round(t, 6), round(t + 0.080, 6), _k(pitch_name), 88))
            t += 0.125
        t += 0.450
    specs.append((
        "04_repeated_notes.mid",
        "Same-key rapid repetition on E4 (white) and F#4 (black) at 250 ms and 125 ms",
        120.0,
        rep_notes,
    ))

    # 05: Dyads and Triads (white & mixed black/white chords)
    chords = [
        (("C4", "E4"), 1.5, 84),
        (("D4", "Fs4"), 1.5, 84),
        (("C4", "G4"), 1.5, 86),
        (("C4", "E4", "G4"), 2.0, 88),
        (("D4", "F4", "A4"), 2.0, 86),
        (("D4", "Fs4", "A4"), 2.0, 88),
        (("Cs4", "F4", "Gs4"), 2.0, 88),
        (("C4", "E4", "G4"), 3.0, 92),
    ]
    specs.append((
        "05_dyads_and_triads.mid",
        "2-note dyads and 3-note triads (C major, D minor, D major, C# major)",
        96.0,
        _seq_to_notes(chords, bpm=96.0, legato=0.84),
    ))

    # 06: Cross-Octave Leaps
    leaps = [
        ("C4", 1.0, 85), ("C5", 1.0, 85), ("C4", 1.0, 85), ("C5", 1.0, 85),
        ("G3", 1.0, 85), ("G4", 1.0, 85), ("G5", 1.0, 85), ("G4", 1.0, 85),
        ("C3", 1.5, 90), ("C5", 1.5, 90), ("F3", 1.5, 88), ("Fs5", 1.5, 88),
        ("C6", 1.5, 90), ("C4", 2.5, 86),
    ]
    specs.append((
        "06_octave_leaps.mid",
        "Cross-octave alternating leaps spanning C3..C6 (1-octave and 2-octave jumps)",
        104.0,
        _seq_to_notes(leaps, bpm=104.0, legato=0.82),
    ))

    # 07: Velocity Dynamics Contrast (pp -> mp -> mf -> f -> ff)
    dyn_levels = [28, 52, 78, 102, 122]
    dyn_seq: list[tuple[str, float, int]] = []
    for v in dyn_levels:
        for kn in ("C4", "E4", "G4", "Fs4"):
            dyn_seq.append((kn, 1.0, v))
    specs.append((
        "07_velocity_dynamics.mid",
        "Five-tier dynamic velocity step test (pp=28, mp=52, mf=78, f=102, ff=122)",
        100.0,
        _seq_to_notes(dyn_seq, bpm=100.0, legato=0.85),
    ))

    # 08: Twinkle Twinkle Little Star (42 notes, C4..A4)
    twinkle_raw = [
        ("C4", 1), ("C4", 1), ("G4", 1), ("G4", 1), ("A4", 1), ("A4", 1), ("G4", 2),
        ("F4", 1), ("F4", 1), ("E4", 1), ("E4", 1), ("D4", 1), ("D4", 1), ("C4", 2),
        ("G4", 1), ("G4", 1), ("F4", 1), ("F4", 1), ("E4", 1), ("E4", 1), ("D4", 2),
        ("G4", 1), ("G4", 1), ("F4", 1), ("F4", 1), ("E4", 1), ("E4", 1), ("D4", 2),
        ("C4", 1), ("C4", 1), ("G4", 1), ("G4", 1), ("A4", 1), ("A4", 1), ("G4", 2),
        ("F4", 1), ("F4", 1), ("E4", 1), ("E4", 1), ("D4", 1), ("D4", 1), ("C4", 2),
    ]
    specs.append((
        "08_twinkle_twinkle.mid",
        "Twinkle Twinkle Little Star (42 notes, requires 6th span C4..A4)",
        108.0,
        _seq_to_notes([(k, float(b), 84) for k, b in twinkle_raw], bpm=108.0),
    ))

    # 09: Ode to Joy — Beethoven Symphony No. 9 Theme (62 notes, G3..G4)
    ode_phrase_a = [
        ("E4", 1), ("E4", 1), ("F4", 1), ("G4", 1),
        ("G4", 1), ("F4", 1), ("E4", 1), ("D4", 1),
        ("C4", 1), ("C4", 1), ("D4", 1), ("E4", 1),
    ]
    ode_raw = [
        *ode_phrase_a, ("E4", 1.5), ("D4", 0.5), ("D4", 2),
        *ode_phrase_a, ("D4", 1.5), ("C4", 0.5), ("C4", 2),
        ("D4", 1), ("D4", 1), ("E4", 1), ("C4", 1),
        ("D4", 1), ("E4", 0.5), ("F4", 0.5), ("E4", 1), ("C4", 1),
        ("D4", 1), ("E4", 0.5), ("F4", 0.5), ("E4", 1), ("D4", 1),
        ("C4", 1), ("D4", 1), ("G3", 2),
        *ode_phrase_a, ("D4", 1.5), ("C4", 0.5), ("C4", 2),
    ]
    specs.append((
        "09_ode_to_joy.mid",
        "Beethoven Ode to Joy complete 16-bar melody (includes G3 below C4)",
        112.0,
        _seq_to_notes([(k, float(b), 86) for k, b in ode_raw], bpm=112.0),
    ))

    # 10: Jingle Bells Chorus (51 notes @ 112 BPM — matches baseline regression)
    jb_score = build_jingle_bells_score(bpm=112.0, lead_in_s=0.0)
    jb_notes = [
        (round(n.start_s, 6), round(n.start_s + n.duration_s * 0.88, 6), _k(n.key), 90)
        for n in jb_score
    ]
    specs.append((
        "10_jingle_bells.mid",
        "Jingle Bells 16-bar Chorus (51 notes @ 112 BPM in C4..G4)",
        112.0,
        jb_notes,
    ))

    manifest_entries = []
    for fname, desc, bpm, notes in specs:
        fpath = DEV_DIR / fname
        write_midi_score(fpath, notes=notes, bpm=bpm)
        manifest_entries.append({
            "file": fname,
            "description": desc,
            "bpm": bpm,
            "note_count": len(notes),
            "sha256": sha256_file(fpath),
        })

    # 11: Bimanual Two-Hand Accompaniment + Melody (Left Hand C2..G3 + Right Hand C4..A4)
    bim_notes: list[tuple[float, float, int, int]] = []
    beat11 = 60.0 / 100.0
    # 8 bars of bimanual C-F-G-C progression (LH broken/dyad bass + RH melody)
    bim_bars = [
        # Bar 1 (C): LH C3-G3 dyad + E3, RH E4-G4-C5-G4
        ([(("C3", "G3"), 0.0, 1.8, 76), ("E3", 2.0, 1.8, 74)], [("E4", 0.0, 0.9, 88), ("F4", 1.0, 0.9, 86), ("G4", 2.0, 1.8, 92)]),
        # Bar 2 (F): LH F2-C3 dyad + A2, RH A4-G4-F4
        ([(("F2", "C3"), 0.0, 1.8, 76), ("A2", 2.0, 1.8, 74)], [("A4", 0.0, 0.9, 90), ("G4", 1.0, 0.9, 86), ("F4", 2.0, 1.8, 88)]),
        # Bar 3 (G): LH G2-D3 dyad + B2, RH D4-F#4-G4
        ([(("G2", "D3"), 0.0, 1.8, 78), ("B2", 2.0, 1.8, 74)], [("D4", 0.0, 0.9, 86), ("Fs4", 1.0, 0.9, 88), ("G4", 2.0, 1.8, 92)]),
        # Bar 4 (C): LH C2-C3 + G2, RH C4-E4-G4 triad
        ([("C2", 0.0, 1.8, 82), ("G2", 2.0, 1.8, 78)], [(("C4", "E4", "G4"), 0.0, 3.5, 92)]),
    ]
    t_bar = 0.0
    for lh_ev, rh_ev in bim_bars:
        for keys, b_st, b_dur, vel in [*lh_ev, *rh_ev]:
            kt = (keys,) if isinstance(keys, str) else keys
            for kn in kt:
                bim_notes.append((round(t_bar + b_st * beat11, 6), round(t_bar + (b_st + b_dur) * beat11, 6), _k(kn), vel))
        t_bar += 4.0 * beat11
    f11 = DEV_DIR / "11_bimanual_accompaniment.mid"
    write_midi_score(f11, notes=bim_notes, bpm=100.0)
    manifest_entries.append({
        "file": f11.name,
        "description": "Bimanual two-hand piano arrangement (Left Hand C2..G3 bass dyads + Right Hand melody & triad)",
        "bpm": 100.0,
        "note_count": len(bim_notes),
        "sha256": sha256_file(f11),
    })

    # 12: Physical Sustain Pedal Etude (CC64 damper hold, pedal change cutoff & re-strike)
    ped_notes: list[tuple[float, float, int, int]] = []
    ped_events: list[tuple[float, int]] = []
    # Arpeggiated C major & G major phrases where keys release early while CC64 holds resonance, plus re-strike
    ped_events.extend([
        (0.05, 127), (2.35, 0),    # Pedal 1: C major harmony
        (2.45, 127), (4.75, 0),    # Pedal 2: G major harmony + D4 re-strike under pedal
        (4.85, 127), (6.80, 0),    # Pedal 3: Final C2 + C4-E4-G4 cadence
    ])
    ped_seq = [
        ("C3", 0.10, 0.45, 84), ("G3", 0.60, 0.45, 80), ("E4", 1.10, 0.45, 88), ("G4", 1.60, 0.60, 90),
        ("G2", 2.50, 0.45, 84), ("D4", 3.00, 0.35, 86), ("D4", 3.55, 0.35, 92), ("B4", 4.10, 0.55, 90),
        ("C2", 4.90, 1.60, 88), ("C4", 5.30, 1.30, 88), ("E4", 5.30, 1.30, 88), ("G4", 5.30, 1.30, 90),
    ]
    for kn, st, dur, vel in ped_seq:
        ped_notes.append((st, round(st + dur, 6), _k(kn), vel))
    f12 = DEV_DIR / "12_sustain_pedal_etude.mid"
    write_midi_score(f12, notes=ped_notes, pedals=ped_events, bpm=100.0)
    manifest_entries.append({
        "file": f12.name,
        "description": "Physical sustain pedal (CC64) damper hold, pedal-change cutoff, and under-pedal re-strike",
        "bpm": 100.0,
        "note_count": len(ped_notes),
        "sha256": sha256_file(f12),
    })

    manifest_path = DEV_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps({"suite": "dev_v1", "count": len(manifest_entries), "pieces": manifest_entries}, indent=2),
        encoding="utf-8",
    )
    print(f"Generated {len(manifest_entries)} development .mid files in {DEV_DIR}")


if __name__ == "__main__":
    build_all_dev()
