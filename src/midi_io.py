"""Standard MIDI (.mid) parser and writer for dex-piano.

Uses `mido` to parse Format 0/1 multi-track MIDI files with variable tempo maps,
arbitrary PPQ (`ticks_per_beat`), overlapping notes, and CC64 sustain pedal events.
In Strict mode (default), never silently merges, drops, or stretches notes, and
strips all filenames / text metadata before producing `Score`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mido

from physics import MIDI_MAX, MIDI_MIN
from protocol import Note, PedalEvent, Score


@dataclass
class MidiDiagnostics:
    ticks_per_beat: int = 480
    track_count: int = 0
    tempo_changes: int = 0
    total_notes: int = 0
    out_of_range_note_ids: list[int] = field(default_factory=list)
    overlapping_same_pitch_count: int = 0
    unclosed_notes_closed_at_eof: int = 0
    zero_duration_notes_count: int = 0
    unsupported_messages_ignored: int = 0


def load_midi_score(
    midi_path: Path | str,
    prep_time_s: float = 0.0,
    strict: bool = True,
) -> tuple[Score, MidiDiagnostics]:
    """Parse a `.mid` file into a metadata-free `Score` + `MidiDiagnostics`.

    Args:
        midi_path: Path to standard `.mid` file.
        prep_time_s: Non-negative time offset added to all score timestamps so the
            hand can move from the frozen initial pose before the first note.
            If the MIDI has leading silence, relative timing is preserved and
            shifted so the first event starts at `prep_time_s` (when `prep_time_s > 0`)
            or exact MIDI time + `prep_time_s`.
        strict: If True, keep every note unmodified (including out-of-range pitches
            and ultra-short notes) and record diagnostics.
    """
    mid = mido.MidiFile(str(midi_path))
    diag = MidiDiagnostics(
        ticks_per_beat=int(mid.ticks_per_beat),
        track_count=len(mid.tracks),
    )

    # Collect all raw events with absolute ticks across tracks so tempo changes apply globally
    # Tuple: (abs_tick, priority, track_idx, seq_idx, msg)
    # Priority order at identical tick: set_tempo (0) -> note_off (1) -> cc64 (2) -> note_on (3)
    raw_events: list[tuple[int, int, int, int, mido.Message | mido.MetaMessage]] = []
    seq_counter = 0
    for t_idx, track in enumerate(mid.tracks):
        abs_tick = 0
        for msg in track:
            abs_tick += int(msg.time)
            seq_counter += 1
            if msg.is_meta:
                if msg.type == "set_tempo":
                    raw_events.append((abs_tick, 0, t_idx, seq_counter, msg))
                continue
            if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                raw_events.append((abs_tick, 1, t_idx, seq_counter, msg))
            elif msg.type == "control_change" and msg.control == 64:
                raw_events.append((abs_tick, 2, t_idx, seq_counter, msg))
            elif msg.type == "note_on" and msg.velocity > 0:
                raw_events.append((abs_tick, 3, t_idx, seq_counter, msg))
            else:
                diag.unsupported_messages_ignored += 1

    raw_events.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    tpb = max(1, int(mid.ticks_per_beat))
    tempo_us = 500_000  # Default 120 BPM
    cur_tick = 0
    cur_time_s = 0.0

    # Active FIFO stacks keyed by (channel, pitch) for clean pairing, plus global pitch count for overlap detection
    active_by_chan_pitch: dict[tuple[int, int], list[tuple[float, int]]] = {}
    active_pitch_count: dict[int, int] = {}

    parsed_notes: list[tuple[float, float, int, int, int]] = []  # (start_s, end_s, pitch, vel, order)
    parsed_pedals: list[PedalEvent] = []
    note_order = 0

    for abs_tick, _prio, _t_idx, _seq, msg in raw_events:
        dt_ticks = abs_tick - cur_tick
        if dt_ticks > 0:
            cur_time_s += mido.tick2second(dt_ticks, tpb, tempo_us)
            cur_tick = abs_tick

        if msg.is_meta and msg.type == "set_tempo":
            tempo_us = int(msg.tempo)
            diag.tempo_changes += 1
        elif msg.type == "control_change" and msg.control == 64:
            parsed_pedals.append(PedalEvent(time_s=cur_time_s, value=int(msg.value)))
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (int(msg.channel), int(msg.note))
            pitch = int(msg.note)
            if active_pitch_count.get(pitch, 0) > 0:
                diag.overlapping_same_pitch_count += 1
            active_pitch_count[pitch] = active_pitch_count.get(pitch, 0) + 1
            active_by_chan_pitch.setdefault(key, []).append((cur_time_s, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (int(msg.channel), int(msg.note))
            pitch = int(msg.note)
            stack = active_by_chan_pitch.get(key)
            if stack:
                start_s, vel = stack.pop(0)
                active_pitch_count[pitch] = max(0, active_pitch_count.get(pitch, 1) - 1)
                end_s = max(start_s, cur_time_s)
                if end_s - start_s < 1e-6:
                    diag.zero_duration_notes_count += 1
                    if not strict:
                        end_s = start_s + 0.020
                parsed_notes.append((start_s, end_s, pitch, vel, note_order))
                note_order += 1

    # Close any dangling unclosed notes at EOF
    for (_chan, pitch), stack in list(active_by_chan_pitch.items()):
        while stack:
            start_s, vel = stack.pop(0)
            diag.unclosed_notes_closed_at_eof += 1
            parsed_notes.append((start_s, max(start_s + 0.050, cur_time_s), pitch, vel, note_order))
            note_order += 1

    parsed_notes.sort(key=lambda x: (x[0], x[2], x[1], x[4]))

    # Compute time shift: normalize leading silence when prep_time_s > 0 so Note 0 lands at prep_time_s
    shift_s = 0.0
    if prep_time_s > 0.0 and parsed_notes:
        first_note_t = parsed_notes[0][0]
        first_event_t = first_note_t
        if parsed_pedals:
            first_event_t = min(first_event_t, parsed_pedals[0].time_s)
        shift_s = prep_time_s - first_event_t

    final_notes: list[Note] = []
    for nid, (st, en, pitch, vel, _ord) in enumerate(parsed_notes):
        note = Note(
            id=nid,
            start_s=round(max(0.0, st + shift_s), 6),
            end_s=round(max(0.0, en + shift_s), 6),
            pitch=pitch,
            velocity=max(1, min(127, vel)),
        )
        if pitch < MIDI_MIN or pitch > MIDI_MAX:
            diag.out_of_range_note_ids.append(nid)
        final_notes.append(note)

    final_pedals = tuple(
        PedalEvent(time_s=round(max(0.0, p.time_s + shift_s), 6), value=max(0, min(127, p.value)))
        for p in parsed_pedals
    )

    diag.total_notes = len(final_notes)
    return Score(notes=tuple(final_notes), pedals=final_pedals), diag


def write_midi_score(
    path: Path | str,
    notes: list[tuple[float, float, int, int]],
    pedals: list[tuple[float, int]] | None = None,
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> None:
    """Write `(start_s, end_s, pitch, velocity)` tuples to a clean Format-1 `.mid` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    tempo_us = mido.bpm2tempo(bpm)

    meta_track = mido.MidiTrack()
    meta_track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    perf_track = mido.MidiTrack()
    mid.tracks.append(perf_track)

    # Build absolute tick events: (tick, priority, msg)
    # priority: note_off (0) before cc64 (1) before note_on (2) at identical tick
    events: list[tuple[int, int, mido.Message]] = []
    for st, en, pitch, vel in notes:
        t_on = max(0, int(round(mido.second2tick(st, ticks_per_beat, tempo_us))))
        t_off = max(t_on + 1, int(round(mido.second2tick(en, ticks_per_beat, tempo_us))))
        events.append((t_on, 2, mido.Message("note_on", channel=0, note=int(pitch), velocity=max(1, min(127, int(vel))))))
        events.append((t_off, 0, mido.Message("note_off", channel=0, note=int(pitch), velocity=0)))

    if pedals:
        for pt, val in pedals:
            t_cc = max(0, int(round(mido.second2tick(pt, ticks_per_beat, tempo_us))))
            events.append((t_cc, 1, mido.Message("control_change", channel=0, control=64, value=max(0, min(127, int(val))))))

    events.sort(key=lambda x: (x[0], x[1], getattr(x[2], "note", 0)))

    last_tick = 0
    for tick, _prio, msg in events:
        delta = tick - last_tick
        perf_track.append(msg.copy(time=delta))
        last_tick = tick
    perf_track.append(mido.MetaMessage("end_of_track", time=0))

    mid.save(str(out_path))
