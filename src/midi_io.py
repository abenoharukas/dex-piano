"""Standard MIDI (.mid) and Sheet-Music MusicXML (.mxl/.musicxml/.xml) parser and writer.

Uses `mido` for Format 0/1 multi-track MIDI files and `xml.etree.ElementTree` + `zipfile`
for uncompressed/compressed MusicXML piano sheet music:
  - Preserves variable tempo maps, arbitrary PPQ/divisions, ties, staccato, arpeggiate
    rolled chords, and CC64 / `<pedal>` sustain events.
  - Keeps `Score` and `Note` frozen dataclass schemas 100% free of song/filename metadata,
    while registering two-staff piano hand division (`Staff 1 / Piano right` -> `"right"`,
    `Staff 2 / Piano left` -> `"left"`) in an internal weak/signature lookup for bimanual
    fingering when multi-staff notation is available.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import mido

from physics import KEY_INFO, MIDI_MAX, MIDI_MIN, MIDI_TO_KEY
from protocol import Note, PedalEvent, Score

_STEP_TO_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_DYN_TAG_TO_VEL = {
    "ppp": 30,
    "pp": 42,
    "p": 54,
    "mp": 68,
    "mf": 82,
    "f": 96,
    "ff": 110,
    "fff": 122,
    "sfz": 112,
    "fp": 92,
}

# Bounded lookup mapping score content signature -> {note_id: "right" | "left"}
_SCORE_STAFF_REGISTRY: dict[tuple[object, ...], dict[int, str]] = {}


def _score_signature(notes: tuple[Note, ...]) -> tuple[object, ...] | None:
    if not notes:
        return None
    n0, n1 = notes[0], notes[-1]
    return (len(notes), n0.id, n0.pitch, round(n0.start_s, 3), n1.id, n1.pitch, round(n1.end_s, 3))


def register_score_staff_hands(score: Score, staff_by_note_id: dict[int, str]) -> None:
    if not staff_by_note_id or not score.notes:
        return
    sig = _score_signature(score.notes)
    if sig is None:
        return
    if len(_SCORE_STAFF_REGISTRY) > 64:
        _SCORE_STAFF_REGISTRY.pop(next(iter(_SCORE_STAFF_REGISTRY)))
    _SCORE_STAFF_REGISTRY[sig] = dict(staff_by_note_id)


def get_score_staff_hands(score: Score) -> dict[int, str]:
    sig = _score_signature(score.notes)
    if sig is None:
        return {}
    return _SCORE_STAFF_REGISTRY.get(sig, {})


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
    staff_assigned_notes: int = 0


def _infer_midi_track_hands(mid: mido.MidiFile) -> dict[int, str]:
    """Detect explicit Left/Right piano staff tracks in Format-1 MIDI files."""
    by_track: dict[int, str] = {}
    note_tracks: list[tuple[int, float]] = []
    for t_idx, track in enumerate(mid.tracks):
        names = " ".join(
            msg.name.strip().lower()
            for msg in track
            if msg.is_meta and msg.type == "track_name" and getattr(msg, "name", "")
        )
        pitches = [int(msg.note) for msg in track if not msg.is_meta and msg.type == "note_on" and msg.velocity > 0]
        if pitches:
            note_tracks.append((t_idx, sum(pitches) / len(pitches)))
        if any(tok in names for tok in ("piano right", "right hand", "rh", "treble", "staff 1")):
            by_track[t_idx] = "right"
        elif any(tok in names for tok in ("piano left", "left hand", "lh", "bass", "staff 2")):
            by_track[t_idx] = "left"

    if not by_track and len(note_tracks) == 2:
        (t0, p0), (t1, p1) = note_tracks
        if abs(p0 - p1) >= 8.0:
            if p0 >= p1:
                by_track[t0], by_track[t1] = "right", "left"
            else:
                by_track[t1], by_track[t0] = "right", "left"
    return by_track


def _measure_clock(measure: ET.Element, divs: int, bpm: float):
    """Collect tempo marks before reading voices. <backup> rewinds beats, never tempo."""
    tick = 0
    changes = {}
    grace_leads = {}
    pending = []
    for element in measure:
        duration = int(element.findtext("duration") or 0)
        if element.tag == "backup":
            tick = max(0, tick - duration)
        elif element.tag == "forward":
            tick += duration
        elif element.tag == "note":
            if element.find("grace") is not None:
                pending.append(element)
                continue
            # Consecutive ornaments precede the main beat in notation order.
            for i, grace in enumerate(reversed(pending), 1):
                grace_leads[grace] = 0.054 * i
            pending.clear()
            if element.find("chord") is None:
                tick += duration
        elif element.tag in ("direction", "sound"):
            sound = element if element.tag == "sound" else element.find(".//sound")
            if sound is not None and "tempo" in sound.attrib:
                offset = sound.findtext("offset") or element.findtext("offset") or 0
                changes[max(0, tick + float(offset))] = max(10.0, float(sound.attrib["tempo"]))

    marks = sorted(changes.items())

    def seconds(at: float) -> float:
        start, elapsed, rate = 0, 0.0, bpm
        for boundary, new_rate in marks:
            if boundary >= at:
                break
            elapsed += (boundary - start) * 60.0 / (divs * rate)
            start, rate = boundary, new_rate
        return elapsed + (at - start) * 60.0 / (divs * rate)

    return seconds, marks[-1][1] if marks else bpm, len(marks), grace_leads


def load_musicxml_score(
    xml_path: Path | str,
    prep_time_s: float = 0.0,
    max_seconds: float | None = None,
) -> tuple[Score, MidiDiagnostics]:
    """Parse compressed `.mxl` or uncompressed `.musicxml`/`.xml` piano sheet music into `Score`."""
    p = Path(xml_path)
    if p.suffix.lower() == ".mxl":
        with zipfile.ZipFile(p, "r") as zf:
            xml_candidates = [
                n for n in zf.namelist()
                if n.lower().endswith((".xml", ".musicxml")) and not n.startswith("META-INF")
            ]
            if not xml_candidates:
                raise ValueError(f"No MusicXML score found inside archive: {p}")
            root = ET.fromstring(zf.read(xml_candidates[0]))
    else:
        root = ET.parse(p).getroot()

    divs = 240
    bpm = 100.0
    cur_vel = 68
    cur_time_s = 0.0
    tempo_changes = 0

    # Raw chord groups per measure so `<arpeggiate/>` rolled 10th chords expand authentically
    # Item: (onset_s, dur_s, midi_pitch, velocity, hand_str, is_staccato, is_arpeggiated, chord_group_id)
    raw_items: list[tuple[float, float, int, int, str, bool, bool, int]] = []
    raw_pedals: list[PedalEvent] = []
    tied_open: dict[tuple[int, str, int], list[object]] = {}  # (staff, voice, pitch) -> [start_s, vel, hand_str, cg_id]
    chord_group_seq = 0

    for meas in root.findall(".//measure"):
        divs = max(1, int(meas.findtext("attributes/divisions") or divs))
        seconds, bpm, count, grace_leads = _measure_clock(meas, divs, bpm)
        tempo_changes += count
        m_pos = 0
        max_pos = 0
        prev_onset_ticks = 0
        prev_cg_id = 0

        for el in meas:
            if el.tag == "direction":
                for d_tag in el.findall(".//dynamics/*"):
                    tag_l = d_tag.tag.lower()
                    if tag_l in _DYN_TAG_TO_VEL:
                        cur_vel = _DYN_TAG_TO_VEL[tag_l]
                snd = el.find(".//sound")
                if snd is not None:
                    if "dynamics" in snd.attrib:
                        # MusicXML sound dynamics is percentage of mezzo-forte (100 -> ~90 MIDI vel)
                        cur_vel = max(24, min(124, int(round(float(snd.attrib["dynamics"]) * 0.90))))
                for ped in el.findall(".//pedal"):
                    ptype = ped.attrib.get("type", "")
                    t_ped = cur_time_s + seconds(m_pos + float(el.findtext("offset") or 0))
                    if ptype in ("start", "continue"):
                        raw_pedals.append(PedalEvent(time_s=t_ped, value=127))
                    elif ptype == "stop":
                        raw_pedals.append(PedalEvent(time_s=t_ped, value=0))
                    elif ptype == "change":
                        raw_pedals.append(PedalEvent(time_s=max(0.0, t_ped - 0.018), value=0))
                        raw_pedals.append(PedalEvent(time_s=t_ped + 0.012, value=127))
            elif el.tag == "sound":
                if "dynamics" in el.attrib:
                    cur_vel = max(24, min(124, int(round(float(el.attrib["dynamics"]) * 0.90))))
            elif el.tag == "backup":
                m_pos = max(0, m_pos - int(el.findtext("duration") or 0))
            elif el.tag == "forward":
                m_pos += int(el.findtext("duration") or 0)
                max_pos = max(max_pos, m_pos)
            elif el.tag == "note":
                is_grace = el.find("grace") is not None
                is_chord = el.find("chord") is not None
                dur_ticks = int(el.findtext("duration") or 0)

                if is_chord and not is_grace:
                    onset_ticks = prev_onset_ticks
                    cg_id = prev_cg_id
                else:
                    onset_ticks = m_pos
                    chord_group_seq += 1
                    cg_id = chord_group_seq
                    if not is_grace:
                        prev_onset_ticks = m_pos
                        prev_cg_id = cg_id

                if el.find("rest") is None:
                    p_el = el.find("pitch")
                    if p_el is not None:
                        step_s = (p_el.findtext("step") or "C").strip().upper()
                        alter = int(round(float(p_el.findtext("alter") or 0)))
                        octave = int(p_el.findtext("octave") or 4)
                        midi_p = (octave + 1) * 12 + _STEP_TO_SEMI[step_s] + alter
                        staff_num = int(el.findtext("staff") or 1)
                        hand_str = "right" if staff_num == 1 else "left"
                        voice_s = el.findtext("voice") or "1"

                        t_on = cur_time_s + seconds(onset_ticks)
                        if is_grace:
                            dur_s = 0.052
                            t_on = max(0.0, t_on - grace_leads.get(el, 0.054))
                        else:
                            dur_s = max(0.045, seconds(onset_ticks + dur_ticks) - seconds(onset_ticks))

                        is_stacc = el.find(".//staccato") is not None
                        is_arp = el.find(".//arpeggiate") is not None
                        ties = {t.attrib.get("type") for t in el.findall("tie")}
                        tkey = (staff_num, voice_s, midi_p)

                        if "stop" in ties and tkey in tied_open:
                            st0, v0, h0, cg0 = tied_open.pop(tkey)
                            if "start" in ties:
                                tied_open[tkey] = [st0, v0, h0, cg0]
                            else:
                                raw_items.append((float(st0), (t_on + dur_s * 0.90) - float(st0), midi_p, int(v0), str(h0), False, False, int(cg0)))
                        elif "start" in ties:
                            tied_open[tkey] = [t_on, cur_vel, hand_str, cg_id]
                        else:
                            eff_dur = min(dur_s * 0.58, 0.115) if (is_stacc and not is_grace) else (dur_s * 0.88)
                            raw_items.append((t_on, max(0.045, eff_dur), midi_p, cur_vel, hand_str, is_stacc, is_arp, cg_id))

                if not is_chord and not is_grace:
                    m_pos += dur_ticks
                    max_pos = max(max_pos, m_pos)

        cur_time_s += seconds(max_pos)
        if max_seconds is not None and cur_time_s > max_seconds + 1.0:
            break

    for (_stf, _vc, mp), (st0, v0, h0, cg0) in list(tied_open.items()):
        raw_items.append((float(st0), 0.12, mp, int(v0), str(h0), False, False, int(cg0)))

    # Expand `<arpeggiate/>` rolled wide chords (e.g. Liszt's 10th chords in Left Hand):
    # Bottom bass note rolls slightly ahead and releases onto the sustain pedal so the hand
    # glides smoothly up to the upper dyad just like a real pianist!
    by_cg: dict[int, list[tuple[float, float, int, int, str, bool, bool, int]]] = {}
    for it in raw_items:
        by_cg.setdefault(it[7], []).append(it)

    expanded: list[tuple[float, float, int, int, str, int]] = []  # (start_s, end_s, pitch, vel, hand, order)
    ord_seq = 0
    for cg_id in sorted(by_cg.keys()):
        grp = sorted(by_cg[cg_id], key=lambda x: x[2])
        has_arp = any(x[6] for x in grp)
        if len(grp) >= 2 and has_arp:
            p_xs = [KEY_INFO[MIDI_TO_KEY[x[2]]][1] for x in grp if MIDI_MIN <= x[2] <= MIDI_MAX]
            span = (max(p_xs) - min(p_xs)) if len(p_xs) >= 2 else 0.0
            if span > 0.130:
                # Roll bass note(s) that exceed 130 mm below top note ahead by 85 ms (pedal catches sustain!)
                top_x = KEY_INFO[MIDI_TO_KEY[grp[-1][2]]][1] if MIDI_MIN <= grp[-1][2] <= MIDI_MAX else 0.0
                low_rolled = [x for x in grp if MIDI_MIN <= x[2] <= MIDI_MAX and (top_x - KEY_INFO[MIDI_TO_KEY[x[2]]][1]) > 0.130]
                upper_chord = [x for x in grp if x not in low_rolled]
                n_low = len(low_rolled)
                for li, x in enumerate(low_rolled):
                    st_r = max(0.0, x[0] - 0.085 * (n_low - li))
                    en_r = st_r + 0.060
                    expanded.append((st_r, en_r, x[2], x[3], x[4], ord_seq))
                    ord_seq += 1
                for x in upper_chord:
                    expanded.append((x[0], x[0] + x[1], x[2], x[3], x[4], ord_seq))
                    ord_seq += 1
                continue
            else:
                for gi, x in enumerate(grp):
                    st_r = x[0] + gi * 0.032
                    expanded.append((st_r, max(st_r + 0.050, x[0] + x[1]), x[2], x[3], x[4], ord_seq))
                    ord_seq += 1
                continue

        for x in grp:
            expanded.append((x[0], x[0] + x[1], x[2], x[3], x[4], ord_seq))
            ord_seq += 1

    # Sort chronologically and deduplicate dual-voice unison stems on the exact same key & beat (+-8 ms)
    expanded.sort(key=lambda x: (x[0], x[2], x[1], x[5]))
    dedup: list[tuple[float, float, int, int, str]] = []
    for st, en, mp, vel, hnd, _o in expanded:
        if max_seconds is not None and st > max_seconds:
            continue
        if max_seconds is not None:
            en = min(en, max_seconds + 0.5)
        if dedup and dedup[-1][2] == mp and abs(st - dedup[-1][0]) <= 0.008:
            p_st, p_en, p_mp, p_vel, p_hnd = dedup[-1]
            dedup[-1] = (p_st, min(p_en, en), p_mp, max(p_vel, vel), p_hnd)
        else:
            dedup.append((st, en, mp, vel, hnd))

    raw_pedals.sort(key=lambda pe: pe.time_s)
    if max_seconds is not None:
        raw_pedals = [pe for pe in raw_pedals if pe.time_s <= max_seconds]
        if raw_pedals and raw_pedals[-1].value >= 64:
            raw_pedals.append(PedalEvent(time_s=max_seconds + 0.4, value=0))

    shift_s = 0.0
    if prep_time_s > 0.0 and dedup:
        first_t = dedup[0][0]
        if raw_pedals:
            first_t = min(first_t, raw_pedals[0].time_s)
        shift_s = prep_time_s - first_t

    diag = MidiDiagnostics(
        ticks_per_beat=divs,
        track_count=2,
        tempo_changes=tempo_changes,
    )
    final_notes: list[Note] = []
    staff_by_id: dict[int, str] = {}
    for nid, (st, en, mp, vel, hnd) in enumerate(dedup):
        final_notes.append(Note(
            id=nid,
            start_s=round(max(0.0, st + shift_s), 6),
            end_s=round(max(0.0, en + shift_s), 6),
            pitch=mp,
            velocity=max(1, min(127, vel)),
        ))
        staff_by_id[nid] = hnd
        if mp < MIDI_MIN or mp > MIDI_MAX:
            diag.out_of_range_note_ids.append(nid)

    final_pedals = tuple(
        PedalEvent(time_s=round(max(0.0, pe.time_s + shift_s), 6), value=max(0, min(127, pe.value)))
        for pe in raw_pedals
    )
    diag.total_notes = len(final_notes)
    diag.staff_assigned_notes = len(staff_by_id)
    score_obj = Score(notes=tuple(final_notes), pedals=final_pedals)
    register_score_staff_hands(score_obj, staff_by_id)
    return score_obj, diag


def load_midi_score(
    midi_path: Path | str,
    prep_time_s: float = 0.0,
    strict: bool = True,
) -> tuple[Score, MidiDiagnostics]:
    """Parse a `.mid` or MusicXML `.mxl`/`.musicxml` file into a metadata-free `Score` + `MidiDiagnostics`."""
    path_obj = Path(midi_path)
    if path_obj.suffix.lower() in (".mxl", ".musicxml", ".xml"):
        return load_musicxml_score(path_obj, prep_time_s=prep_time_s)

    mid = mido.MidiFile(str(path_obj))
    diag = MidiDiagnostics(
        ticks_per_beat=int(mid.ticks_per_beat),
        track_count=len(mid.tracks),
    )
    track_hands = _infer_midi_track_hands(mid)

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
    tempo_us = 500_000
    cur_tick = 0
    cur_time_s = 0.0

    # Key by (track_idx, channel, pitch) first; fall back to (channel, pitch) if note_off is on another track
    active_by_trk_chan_pitch: dict[tuple[int, int, int], list[tuple[float, int, str | None]]] = {}
    active_by_chan_pitch: dict[tuple[int, int], list[tuple[int, float, int, str | None]]] = {}
    active_pitch_count: dict[int, int] = {}

    parsed_notes: list[tuple[float, float, int, int, int, str | None]] = []
    parsed_pedals: list[PedalEvent] = []
    note_order = 0

    for abs_tick, _prio, t_idx, _seq, msg in raw_events:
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
            pitch = int(msg.note)
            chan = int(msg.channel)
            h_hint = track_hands.get(t_idx)
            if active_pitch_count.get(pitch, 0) > 0:
                diag.overlapping_same_pitch_count += 1
            active_pitch_count[pitch] = active_pitch_count.get(pitch, 0) + 1
            active_by_trk_chan_pitch.setdefault((t_idx, chan, pitch), []).append((cur_time_s, int(msg.velocity), h_hint))
            active_by_chan_pitch.setdefault((chan, pitch), []).append((t_idx, cur_time_s, int(msg.velocity), h_hint))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            pitch = int(msg.note)
            chan = int(msg.channel)
            tstack = active_by_trk_chan_pitch.get((t_idx, chan, pitch))
            cstack = active_by_chan_pitch.get((chan, pitch))
            matched_on: tuple[float, int, str | None] | None = None
            if tstack:
                matched_on = tstack.pop(0)
                if cstack:
                    for ci, item in enumerate(cstack):
                        if item[0] == t_idx:
                            cstack.pop(ci)
                            break
            elif cstack:
                orig_t, st_c, vel_c, hh_c = cstack.pop(0)
                matched_on = (st_c, vel_c, hh_c)
                ot_stack = active_by_trk_chan_pitch.get((orig_t, chan, pitch))
                if ot_stack:
                    ot_stack.pop(0)

            if matched_on is not None:
                start_s, vel, h_hint = matched_on
                active_pitch_count[pitch] = max(0, active_pitch_count.get(pitch, 1) - 1)
                end_s = max(start_s, cur_time_s)
                if end_s - start_s < 1e-6:
                    diag.zero_duration_notes_count += 1
                    if not strict:
                        end_s = start_s + 0.020
                parsed_notes.append((start_s, end_s, pitch, vel, note_order, h_hint))
                note_order += 1

    for (_chan, pitch), cstack in list(active_by_chan_pitch.items()):
        while cstack:
            _ot, start_s, vel, h_hint = cstack.pop(0)
            diag.unclosed_notes_closed_at_eof += 1
            parsed_notes.append((start_s, max(start_s + 0.050, cur_time_s), pitch, vel, note_order, h_hint))
            note_order += 1

    parsed_notes.sort(key=lambda x: (x[0], x[2], x[1], x[4]))

    shift_s = 0.0
    if prep_time_s > 0.0 and parsed_notes:
        first_note_t = parsed_notes[0][0]
        first_event_t = first_note_t
        if parsed_pedals:
            first_event_t = min(first_event_t, parsed_pedals[0].time_s)
        shift_s = prep_time_s - first_event_t

    final_notes: list[Note] = []
    staff_by_id: dict[int, str] = {}
    for nid, (st, en, pitch, vel, _ord, h_hint) in enumerate(parsed_notes):
        note = Note(
            id=nid,
            start_s=round(max(0.0, st + shift_s), 6),
            end_s=round(max(0.0, en + shift_s), 6),
            pitch=pitch,
            velocity=max(1, min(127, vel)),
        )
        if pitch < MIDI_MIN or pitch > MIDI_MAX:
            diag.out_of_range_note_ids.append(nid)
        if h_hint in ("right", "left"):
            staff_by_id[nid] = h_hint
        final_notes.append(note)

    final_pedals = tuple(
        PedalEvent(time_s=round(max(0.0, p.time_s + shift_s), 6), value=max(0, min(127, p.value)))
        for p in parsed_pedals
    )

    diag.total_notes = len(final_notes)
    diag.staff_assigned_notes = len(staff_by_id)
    score_obj = Score(notes=tuple(final_notes), pedals=final_pedals)
    if staff_by_id:
        register_score_staff_hands(score_obj, staff_by_id)
    return score_obj, diag


def write_midi_score(
    path: Path | str,
    notes: list[tuple[float, float, int, int]] | list[tuple[float, float, int, int, str]],
    pedals: list[tuple[float, int]] | None = None,
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> None:
    """Write 4-tuples `(st, en, pitch, vel)` or 5-tuples `(st, en, pitch, vel, hand)` to Format-1 `.mid`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    tempo_us = mido.bpm2tempo(bpm)

    meta_track = mido.MidiTrack()
    meta_track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    has_hand_split = any(len(item) >= 5 and item[4] in ("right", "left") for item in notes)
    if not has_hand_split:
        perf_track = mido.MidiTrack()
        mid.tracks.append(perf_track)
        events: list[tuple[int, int, mido.Message]] = []
        for item in notes:
            st, en, pitch, vel = item[0], item[1], item[2], item[3]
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
            perf_track.append(msg.copy(time=tick - last_tick))
            last_tick = tick
        perf_track.append(mido.MetaMessage("end_of_track", time=0))
    else:
        for side_label, side_key, include_pedals in (("Piano right", "right", True), ("Piano left", "left", False)):
            trk = mido.MidiTrack()
            trk.append(mido.MetaMessage("track_name", name=side_label, time=0))
            mid.tracks.append(trk)
            evs: list[tuple[int, int, mido.Message]] = []
            for item in notes:
                st, en, pitch, vel = item[0], item[1], item[2], item[3]
                h_side = item[4] if len(item) >= 5 else "right"
                if h_side != side_key:
                    continue
                t_on = max(0, int(round(mido.second2tick(st, ticks_per_beat, tempo_us))))
                t_off = max(t_on + 1, int(round(mido.second2tick(en, ticks_per_beat, tempo_us))))
                evs.append((t_on, 2, mido.Message("note_on", channel=0, note=int(pitch), velocity=max(1, min(127, int(vel))))))
                evs.append((t_off, 0, mido.Message("note_off", channel=0, note=int(pitch), velocity=0)))
            if include_pedals and pedals:
                for pt, val in pedals:
                    t_cc = max(0, int(round(mido.second2tick(pt, ticks_per_beat, tempo_us))))
                    evs.append((t_cc, 1, mido.Message("control_change", channel=0, control=64, value=max(0, min(127, int(val))))))
            evs.sort(key=lambda x: (x[0], x[1], getattr(x[2], "note", 0)))
            last_tick = 0
            for tick, _prio, msg in evs:
                trk.append(msg.copy(time=tick - last_tick))
                last_tick = tick
            trk.append(mido.MetaMessage("end_of_track", time=0))

    mid.save(str(out_path))
