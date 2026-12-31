/**
 * Lightweight zero-dependency Standard MIDI File (SMF Format 0 & 1) binary parser.
 * Extracts tempo-mapped notes (clamped to A0..C8) and CC64 sustain pedal events.
 */

import { MIDI_MAX, MIDI_MIN } from './constants';

export interface ParsedMidiNote {
  id: number;
  startS: number;
  endS: number;
  pitch: number;
  velocity: number;
  trackIdx: number;
}

export interface ParsedMidiPedal {
  timeS: number;
  value: number;
}

export interface ParsedMidiScore {
  notes: ParsedMidiNote[];
  pedals: ParsedMidiPedal[];
  durationS: number;
}

interface RawEvent {
  tick: number;
  order: number;
  trackIdx: number;
  kind: 'tempo' | 'note_on' | 'note_off' | 'cc64';
  a: number;
  b: number;
}

export function parseStandardMidi(buffer: ArrayBuffer, prepTimeS = 0.8): ParsedMidiScore {
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  let pos = 0;

  const readStr = (len: number): string => {
    let s = '';
    for (let i = 0; i < len; i++) s += String.fromCharCode(bytes[pos + i]);
    pos += len;
    return s;
  };
  const readU32 = (): number => {
    const v = view.getUint32(pos, false);
    pos += 4;
    return v;
  };
  const readU16 = (): number => {
    const v = view.getUint16(pos, false);
    pos += 2;
    return v;
  };
  const readVlq = (): number => {
    let val = 0;
    for (let i = 0; i < 4; i++) {
      const b = bytes[pos++];
      val = (val << 7) | (b & 0x7f);
      if ((b & 0x80) === 0) break;
    }
    return val;
  };

  const headerId = readStr(4);
  if (headerId !== 'MThd') {
    throw new Error('Invalid MIDI file: missing MThd header');
  }
  const headerLen = readU32();
  const _format = readU16();
  const nTracks = readU16();
  const division = readU16();
  if (division & 0x8000) {
    throw new Error('SMPTE timecode MIDI files are not supported');
  }
  const ppq = division;
  pos = 8 + headerLen;

  const rawEvents: RawEvent[] = [];
  let seq = 0;

  for (let tIdx = 0; tIdx < nTracks && pos + 8 <= bytes.length; tIdx++) {
    const chunkId = readStr(4);
    const chunkLen = readU32();
    const chunkEnd = Math.min(bytes.length, pos + chunkLen);
    if (chunkId !== 'MTrk') {
      pos = chunkEnd;
      continue;
    }

    let absTick = 0;
    let runningStatus = 0;

    while (pos < chunkEnd) {
      const delta = readVlq();
      absTick += delta;
      if (pos >= chunkEnd) break;

      let status = bytes[pos];
      if (status < 0x80) {
        status = runningStatus;
      } else {
        pos++;
        if (status < 0xf0) runningStatus = status;
      }

      if (status === 0xff) {
        // Meta event
        const metaType = bytes[pos++];
        const len = readVlq();
        if (metaType === 0x51 && len === 3) {
          const usPerBeat = (bytes[pos] << 16) | (bytes[pos + 1] << 8) | bytes[pos + 2];
          rawEvents.push({ tick: absTick, order: seq++, trackIdx: tIdx, kind: 'tempo', a: usPerBeat, b: 0 });
        }
        pos += len;
      } else if (status === 0xf0 || status === 0xf7) {
        const len = readVlq();
        pos += len;
      } else {
        const type = status & 0xf0;
        const ch = status & 0x0f;
        if (type === 0x90) {
          const pitch = bytes[pos++];
          const vel = bytes[pos++];
          if (ch !== 9) {
            rawEvents.push({
              tick: absTick,
              order: seq++,
              trackIdx: tIdx,
              kind: vel > 0 ? 'note_on' : 'note_off',
              a: pitch,
              b: vel,
            });
          }
        } else if (type === 0x80) {
          const pitch = bytes[pos++];
          const vel = bytes[pos++];
          if (ch !== 9) {
            rawEvents.push({ tick: absTick, order: seq++, trackIdx: tIdx, kind: 'note_off', a: pitch, b: vel });
          }
        } else if (type === 0xb0) {
          const cc = bytes[pos++];
          const val = bytes[pos++];
          if (cc === 64) {
            rawEvents.push({ tick: absTick, order: seq++, trackIdx: tIdx, kind: 'cc64', a: val, b: 0 });
          }
        } else if (type === 0xa0 || type === 0xe0) {
          pos += 2;
        } else if (type === 0xc0 || type === 0xd0) {
          pos += 1;
        }
      }
    }
    pos = chunkEnd;
  }

  rawEvents.sort((a, b) => a.tick - b.tick || (a.kind === 'tempo' ? -1 : b.kind === 'tempo' ? 1 : a.order - b.order));

  let curTick = 0;
  let curSec = 0;
  let usPerBeat = 500000; // 120 BPM default
  const activeNotes = new Map<string, Array<{ startS: number; velocity: number; trackIdx: number }>>();
  const notes: ParsedMidiNote[] = [];
  const pedals: ParsedMidiPedal[] = [];

  for (const ev of rawEvents) {
    if (ev.tick > curTick) {
      curSec += ((ev.tick - curTick) * (usPerBeat / 1e6)) / ppq;
      curTick = ev.tick;
    }
    if (ev.kind === 'tempo') {
      usPerBeat = Math.max(10000, ev.a);
    } else if (ev.kind === 'cc64') {
      pedals.push({ timeS: curSec + prepTimeS, value: ev.a });
    } else if (ev.kind === 'note_on') {
      const pitch = ev.a;
      if (pitch < MIDI_MIN || pitch > MIDI_MAX) continue;
      const key = `${ev.trackIdx}:${pitch}`;
      let stack = activeNotes.get(key);
      if (!stack) {
        stack = [];
        activeNotes.set(key, stack);
      }
      stack.push({ startS: curSec, velocity: Math.max(1, Math.min(127, ev.b)), trackIdx: ev.trackIdx });
    } else if (ev.kind === 'note_off') {
      const pitch = ev.a;
      const key = `${ev.trackIdx}:${pitch}`;
      const stack = activeNotes.get(key);
      if (stack && stack.length > 0) {
        const opened = stack.shift()!;
        const startS = opened.startS + prepTimeS;
        const endS = Math.max(startS + 0.06, curSec + prepTimeS);
        notes.push({
          id: notes.length,
          startS,
          endS,
          pitch,
          velocity: opened.velocity,
          trackIdx: opened.trackIdx,
        });
      }
    }
  }

  // Close any dangling notes
  for (const [key, stack] of activeNotes.entries()) {
    const pitch = parseInt(key.split(':')[1], 10);
    for (const opened of stack) {
      const startS = opened.startS + prepTimeS;
      const endS = Math.max(startS + 0.18, curSec + prepTimeS);
      notes.push({
        id: notes.length,
        startS,
        endS,
        pitch,
        velocity: opened.velocity,
        trackIdx: opened.trackIdx,
      });
    }
  }

  notes.sort((a, b) => a.startS - b.startS || a.pitch - b.pitch);
  notes.forEach((n, idx) => {
    n.id = idx;
  });

  const durationS = notes.length > 0 ? Math.max(...notes.map((n) => n.endS)) + 0.8 : 2.0;
  return { notes, pedals, durationS };
}
