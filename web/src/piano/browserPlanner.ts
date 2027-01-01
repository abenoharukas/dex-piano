/**
 * Instant (<15 ms) pure-code bimanual heuristic pianist planner for the browser.
 *
 * Uses MuJoCo-measured mode-aware 3D silicone pad forward kinematics (`KIN`),
 * cross-track unison deduplication, bimanual Beam-DP finger/hand assignment,
 * tucked idle fingers, and vertical high-clearance (`z = +32 mm`) strikes
 * driven by `RapidMotionController`'s 50 Hz inverted `rail()` servo.
 *
 * Strictly ZERO machine learning / neural networks — 100% score-driven geometry & timing.
 */

import {
  CONTROL_DT,
  FINGERS,
  FROZEN_IDLE_JOINTS,
  FROZEN_LEFT_IDLE_JOINTS,
  LEFT_ORIGIN_X_M,
  MIDI_TO_META,
  fingerJointKeys,
  type FingerName,
  type HandSide,
} from './constants';
import type { ParsedMidiNote, ParsedMidiScore } from './midiParser';
import type { SerializedNoteAction, SerializedPianistPlan, SerializedWaypoint } from './policy';
import {
  LEFT_JOINT_KEYS,
  RIGHT_JOINT_KEYS,
  type SerializedRapidMotionPlan,
} from './rapidPolicy';

export interface SingleNoteIkEntry {
  w: [number, number, number];
  r: number[];
  p: number[];
  e: [number, number];
}

export interface IkTableData {
  safeBounds: Record<string, [number, number]>;
  latenciesMs: Record<FingerName, { white: number; black: number }>;
  pedalLeadS: number;
  singleNoteIk: Record<HandSide, Record<FingerName, Record<string, SingleNoteIkEntry>>>;
}

export interface PlannedHandStrike {
  tick: number;
  x: number;
  y: number;
  z: number;
  notes: ParsedMidiNote[];
  fingers: number[];
  yaw: number[];
  rolls: number[];
  r2s: number[];
  r3s: number[];
  cost: number;
}

export interface BimanualHeuristicWorkspace {
  retainedNotes: ParsedMidiNote[];
  leftEvents: PlannedHandStrike[];
  rightEvents: PlannedHandStrike[];
  leftDicts: Record<string, number>[];
  rightDicts: Record<string, number>[];
  leftXyz: [number, number, number][];
  rightXyz: [number, number, number][];
  pedals: number[];
  leftIdleDict: Record<string, number>;
  rightIdleDict: Record<string, number>;
  size: number;
}

interface FingerKinEntry {
  x0: number;
  y0: number;
  arm: number;
  r2: number;
  r3: number;
}

type CurlMode = 'standard' | 'curled_white' | 'semi_curl' | 'ext_black';

/**
 * Exact 3D silicone fingertip pad offsets `(x0, y0)` and yaw lever arms `arm = d(padX)/d(yaw)`
 * calibrated directly from `dex5s_piano_88.xml` in MuJoCo 4.2 WASM across curl modes.
 * Thumb `x0` includes outer `thumb_yaw3_link` body clearance (`±53.8 mm`) so thumb strikes
 * never graze adjacent `E|F` or `B|C` white keys.
 */
const KIN: Record<
  HandSide,
  {
    thumb: FingerKinEntry;
    standard: Array<FingerKinEntry | null>;
    curled_white: Array<FingerKinEntry | null>;
    semi_curl: Array<FingerKinEntry | null>;
    ext_black: Array<FingerKinEntry | null>;
  }
> = {
  right: {
    thumb: { x0: -0.0538, y0: -0.0857, arm: 0.0, r2: 0, r3: 0 },
    standard: [
      null,
      { x0: 0.0023, y0: 0.0074, arm: -0.0593, r2: -0.48, r3: -0.26 },
      { x0: 0.0272, y0: 0.0204, arm: -0.0603, r2: -0.48, r3: -0.26 },
      { x0: 0.0521, y0: 0.0118, arm: -0.0607, r2: -0.48, r3: -0.26 },
      { x0: 0.0709, y0: -0.0027, arm: -0.0597, r2: -0.48, r3: -0.26 },
    ],
    curled_white: [
      null,
      { x0: 0.0062, y0: -0.0270, arm: -0.0299, r2: -1.29, r3: -0.43 },
      { x0: 0.0278, y0: -0.0141, arm: -0.0304, r2: -1.29, r3: -0.43 },
      { x0: 0.0494, y0: -0.0227, arm: -0.0306, r2: -1.29, r3: -0.43 },
      { x0: 0.0645, y0: -0.0366, arm: -0.0301, r2: -1.29, r3: -0.43 },
    ],
    semi_curl: [
      null,
      { x0: 0.0041, y0: -0.0079, arm: -0.0484, r2: -0.82, r3: -0.36 },
      { x0: 0.0274, y0: 0.0051, arm: -0.0492, r2: -0.82, r3: -0.36 },
      { x0: 0.0509, y0: -0.0035, arm: -0.0495, r2: -0.82, r3: -0.36 },
      { x0: 0.0677, y0: -0.0178, arm: -0.0487, r2: -0.82, r3: -0.36 },
    ],
    ext_black: [
      null,
      { x0: 0.0011, y0: 0.0181, arm: -0.0647, r2: -0.20, r3: -0.22 },
      { x0: 0.0270, y0: 0.0313, arm: -0.0657, r2: -0.20, r3: -0.22 },
      { x0: 0.0529, y0: 0.0226, arm: -0.0662, r2: -0.20, r3: -0.22 },
      { x0: 0.0735, y0: 0.0079, arm: -0.0651, r2: -0.20, r3: -0.22 },
    ],
  },
  left: {
    thumb: { x0: 0.0534, y0: -0.0860, arm: 0.0, r2: 0, r3: 0 },
    standard: [
      null,
      { x0: -0.0031, y0: 0.0072, arm: -0.0607, r2: -0.48, r3: -0.26 },
      { x0: -0.0280, y0: 0.0203, arm: -0.0605, r2: -0.48, r3: -0.26 },
      { x0: -0.0529, y0: 0.0117, arm: -0.0597, r2: -0.48, r3: -0.26 },
      { x0: -0.0716, y0: -0.0028, arm: -0.0582, r2: -0.48, r3: -0.26 },
    ],
    curled_white: [
      null,
      { x0: -0.0070, y0: -0.0271, arm: -0.0306, r2: -1.29, r3: -0.43 },
      { x0: -0.0286, y0: -0.0142, arm: -0.0305, r2: -1.29, r3: -0.43 },
      { x0: -0.0502, y0: -0.0227, arm: -0.0301, r2: -1.29, r3: -0.43 },
      { x0: -0.0652, y0: -0.0367, arm: -0.0293, r2: -1.29, r3: -0.43 },
    ],
    semi_curl: [
      null,
      { x0: -0.0049, y0: -0.0080, arm: -0.0495, r2: -0.82, r3: -0.36 },
      { x0: -0.0282, y0: 0.0050, arm: -0.0494, r2: -0.82, r3: -0.36 },
      { x0: -0.0517, y0: -0.0036, arm: -0.0487, r2: -0.82, r3: -0.36 },
      { x0: -0.0684, y0: -0.0178, arm: -0.0475, r2: -0.82, r3: -0.36 },
    ],
    ext_black: [
      null,
      { x0: -0.0019, y0: 0.0180, arm: -0.0662, r2: -0.20, r3: -0.22 },
      { x0: -0.0278, y0: 0.0312, arm: -0.0659, r2: -0.20, r3: -0.22 },
      { x0: -0.0537, y0: 0.0225, arm: -0.0651, r2: -0.20, r3: -0.22 },
      { x0: -0.0743, y0: 0.0078, arm: -0.0634, r2: -0.20, r3: -0.22 },
    ],
  },
};

function safeKeyTargetX(pitch: number, chordPitches: Set<number>): number {
  const meta = MIDI_TO_META.get(pitch)!;
  if (meta.isBlack) return meta.x;
  let tx = meta.x;
  const prevMeta = MIDI_TO_META.get(pitch - 1);
  const nextMeta = MIDI_TO_META.get(pitch + 1);
  if (prevMeta?.isBlack && !chordPitches.has(pitch - 1)) tx += 0.0020;
  if (nextMeta?.isBlack && !chordPitches.has(pitch + 1)) tx -= 0.0020;
  return tx;
}

function combinations(n: number, k: number): number[][] {
  const res: number[][] = [];
  const cur: number[] = [];
  const rec = (s: number) => {
    if (cur.length === k) {
      res.push([...cur]);
      return;
    }
    for (let i = s; i <= n - (k - cur.length); i++) {
      cur.push(i);
      rec(i + 1);
      cur.pop();
    }
  };
  rec(0);
  return res;
}

function fingerCurlMode(
  f: number,
  isB: boolean,
  anyBlack: boolean,
  allBlack: boolean,
  hasThumb: boolean,
  hasPinky: boolean
): CurlMode | 'thumb' {
  if (f === 0) return 'thumb';
  if (!isB && anyBlack && !hasThumb) return 'curled_white';
  if (!isB && hasThumb && !allBlack) return 'curled_white';
  if (!isB && hasPinky && f !== 4) return 'semi_curl';
  if (isB && !allBlack && !hasThumb) return 'ext_black';
  return 'standard';
}

function buildHandPoses(notes: ParsedMidiNote[], sign: 1 | -1): Array<PlannedHandStrike | null> {
  if (notes.length === 0) return [null];
  if (notes.length > 5) return [];

  const side: HandSide = sign > 0 ? 'right' : 'left';
  const kinSide = KIN[side];
  const out: PlannedHandStrike[] = [];
  const tick = Math.round(
    notes.reduce((sum, n) => sum + n.startS, 0) / notes.length / CONTROL_DT
  );
  const black = notes.map((n) => Boolean(MIDI_TO_META.get(n.pitch)?.isBlack));
  const anyBlack = black.some(Boolean);
  const allBlack = black.every(Boolean);
  const mixed = anyBlack && !allBlack;
  const chordSet = new Set(notes.map((n) => n.pitch));
  const xs = notes.map((n) => safeKeyTargetX(n.pitch, chordSet));

  for (let i = 0; i < xs.length - 1; i++) {
    if (xs[i] >= xs[i + 1] - 1e-4) return [];
  }

  for (let fingers of combinations(5, notes.length)) {
    if (sign < 0) fingers = [...fingers].reverse();

    const thumbIdx = fingers.indexOf(0);
    const hasThumb = thumbIdx >= 0;
    const hasPinky = fingers.includes(4);

    const modes = fingers.map((f, idx) =>
      fingerCurlMode(f, black[idx], anyBlack, allBlack, hasThumb, hasPinky)
    );
    const fKin = fingers.map((f, idx) => {
      const m = modes[idx];
      return m === 'thumb' ? kinSide.thumb : kinSide[m][f]!;
    });

    const wristCandidates = xs.map((x, idx) => x - fKin[idx].x0);
    let wx = (Math.max(...wristCandidates) + Math.min(...wristCandidates)) / 2;
    if (hasThumb) wx = wristCandidates[thumbIdx];

    let wy: number;
    if (hasThumb) wy = black[thumbIdx] ? 0.144 : 0.105;
    else if (mixed) wy = 0.045;
    else wy = allBlack ? 0.072 : hasPinky ? 0.022 : 0.012;

    const yaw: number[] = [];
    const r2s: number[] = [];
    const r3s: number[] = [];
    let maxResErr = 0;
    let feasible = true;

    for (let idx = 0; idx < fingers.length; idx++) {
      const f = fingers[idx];
      const fk = fKin[idx];
      let y = 0.0;
      if (f > 0) {
        y = Math.max(-0.29, Math.min(0.29, (xs[idx] - wx - fk.x0) / fk.arm));
      }
      const actualPadX = wx + fk.x0 + fk.arm * y;
      const resErr = Math.abs(actualPadX - xs[idx]);
      // Strict safe key-width residual gate: never allow a finger to aim into a crack between keys
      if (resErr > (black[idx] ? 0.0028 : 0.0045)) {
        feasible = false;
        break;
      }
      const actualPadY = wy + fk.y0;
      if (black[idx]) {
        if (actualPadY < 0.056 || actualPadY > 0.132) {
          feasible = false;
          break;
        }
      } else if (actualPadY < 0.003 || actualPadY > 0.049) {
        feasible = false;
        break;
      }
      if (resErr > maxResErr) maxResErr = resErr;
      yaw.push(y);
      r2s.push(fk.r2);
      r3s.push(fk.r3);
    }
    if (!feasible) continue;

    let cost = yaw.reduce((s, v) => s + v * v, 0) * 3.5 + 8000 * maxResErr;
    if (hasThumb) {
      cost += notes.length === 1 ? 14.0 : !anyBlack ? 65.0 : 30.0;
    }
    if (mixed) cost += 4.0;

    let wz = allBlack ? 0.011 : -0.001;
    if (hasThumb) wz = black[thumbIdx] ? 0.004 : -0.004;

    const rolls = fingers.map((f, idx) => {
      const b = black[idx];
      if (f === 0) return b ? 0.95 : 1.10;
      return (b && mixed ? 0.57 : !b && mixed ? 0.66 : 0.64) - (f === 4 ? 0.03 : 0);
    });

    out.push({ tick, x: wx, y: wy, z: wz, notes, fingers, yaw, rolls, r2s, r3s, cost });
  }
  return out;
}

function buildGroupOptions(rawChord: ParsedMidiNote[]): {
  chord: ParsedMidiNote[];
  opts: Array<[PlannedHandStrike | null, PlannedHandStrike | null]>;
} {
  const candidates: ParsedMidiNote[][] = [rawChord];
  if (rawChord.length >= 4) {
    candidates.push([
      rawChord[0],
      rawChord[1],
      rawChord[rawChord.length - 2],
      rawChord[rawChord.length - 1],
    ]);
  }
  if (rawChord.length >= 3) {
    candidates.push([rawChord[0], rawChord[rawChord.length - 2], rawChord[rawChord.length - 1]]);
    candidates.push([rawChord[0], rawChord[1], rawChord[rawChord.length - 1]]);
    candidates.push([rawChord[0], rawChord[rawChord.length - 1]]);
  }
  if (rawChord.length >= 2) {
    candidates.push([rawChord[rawChord.length - 1]]);
  }

  for (const chord of candidates) {
    const opts: Array<[PlannedHandStrike | null, PlannedHandStrike | null]> = [];
    for (let j = 0; j <= chord.length; j++) {
      const leftPoses = buildHandPoses(chord.slice(0, j), -1);
      if (leftPoses.length === 0) continue;
      const rightPoses = buildHandPoses(chord.slice(j), 1);
      if (rightPoses.length === 0) continue;
      for (const l of leftPoses) {
        for (const r of rightPoses) {
          if (l && r && r.x - l.x < 0.145) continue;
          opts.push([l, r]);
        }
      }
    }
    if (opts.length > 0) return { chord, opts };
  }
  return { chord: [], opts: [[null, null]] };
}

function travelCost(prev: PlannedHandStrike | null, cur: PlannedHandStrike | null): number {
  if (!cur) return 0;
  if (!prev) return cur.cost;
  const d = Math.max(Math.abs(prev.x - cur.x), Math.abs(prev.y - cur.y) * 1.05);
  const gap = (cur.tick - prev.tick) * CONTROL_DT;
  const excess = Math.max(0, d - 1.57 * Math.max(0, gap - 0.036));
  const reuse = cur.fingers.some((f) => prev.fingers.includes(f));
  return (
    cur.cost +
    Math.pow(d / Math.max(0.09, gap), 2) * 3 +
    30000 * excess * excess +
    (reuse && gap < 0.13 ? 10 : 0)
  );
}

function compileHandTimeline(
  events: PlannedHandStrike[],
  sign: 1 | -1,
  size: number
): {
  idleDict: Record<string, number>;
  dicts: Record<string, number>[];
  xyz: [number, number, number][];
} {
  const name: HandSide = sign > 0 ? 'right' : 'left';
  let x = events.length > 0 ? events[0].x : sign > 0 ? 0.22 : LEFT_ORIGIN_X_M;
  let y = events.length > 0 ? events[0].y : 0.01;

  // Tucked non-playing idle finger pose so unplayed fingers stay clear of tall (+12 mm) black keys
  const idle: Record<string, number> =
    sign > 0 ? { ...FROZEN_IDLE_JOINTS } : { ...FROZEN_LEFT_IDLE_JOINTS };
  idle[`${name}_little-finger_pitch_joint`] = -sign * 0.10;
  idle[`${name}_thumb_yaw1_joint`] = sign * 0.32;
  idle[`${name}_thumb_pitch_joint`] = -0.275;
  idle[`${name}_thumb_roll_joint`] = -0.22;
  for (let f = 1; f <= 4; f++) {
    const j = `${name}_${FINGERS[f]}`;
    idle[`${j}-finger_roll1_joint`] = (sign > 0 && f !== 4 ? 1 : -1) * -0.04;
    idle[`${j}-finger_roll2_joint`] = -0.68;
    idle[`${j}-finger_roll3_joint`] = -0.45;
  }

  const joints = Array.from({ length: size }, () => ({ ...idle }));
  const xyz: [number, number, number][] = [];
  let start = 0;

  for (let ei = 0; ei < events.length; ei++) {
    const a = events[ei];
    if (a.fingers.includes(0)) {
      for (let k = Math.max(0, a.tick - 15); k < Math.min(size, a.tick + 2); k++) {
        joints[k][`${name}_thumb_yaw1_joint`] = sign * 1.01;
      }
    }
    const end = a.tick - 1;
    for (let k = start; k < end; k++) {
      const u = (k + 1 - start) / Math.max(1, end - start);
      xyz.push([x + (a.x - x) * u, y + (a.y - y) * u, 0.032]);
    }
    x = a.x;
    y = a.y;
    for (let k = Math.max(start, end); k < a.tick; k++) {
      xyz.push([x, y, a.z]);
    }
    start = a.tick;

    const prev = ei > 0 ? events[ei - 1] : null;
    for (let idx = 0; idx < a.fingers.length; idx++) {
      const f = a.fingers[idx];
      const yaw = a.yaw[idx];
      let roll = a.rolls[idx];
      const j = `${name}_${FINGERS[f]}`;
      if (f > 0) {
        for (let k = Math.max(0, a.tick - 6); k < Math.min(size, a.tick + 2); k++) {
          joints[k][`${j}-finger_yaw_joint`] = yaw;
        }
      }
      const late = Boolean(prev && prev.fingers.includes(0) && f > 0 && a.tick - prev.tick <= 2);
      if (late) roll = 1.22;
      for (let k = Math.max(0, a.tick - (late ? 2 : 5)); k < Math.min(size, a.tick); k++) {
        if (f > 0) {
          joints[k][`${j}-finger_roll2_joint`] = a.r2s[idx];
          joints[k][`${j}-finger_roll3_joint`] = a.r3s[idx];
          joints[k][`${j}-finger_roll1_joint`] = roll * (sign > 0 && f !== 4 ? 1 : -1);
        } else {
          joints[k][`${j}_roll_joint`] = -roll;
        }
      }
    }
  }

  while (xyz.length < size) xyz.push([x, y, 0.032]);

  for (const a of events) {
    for (const [di, dz] of [
      [-3, 0.021],
      [-2, 0.010],
      [-1, 0.0],
      [0, 0.015],
      [1, 0.024],
    ] as const) {
      const k = a.tick + di;
      if (k >= 0 && k < size) {
        xyz[k] = [xyz[k][0], xyz[k][1], Math.min(xyz[k][2], a.z + dz)];
      }
    }
    const k = a.tick;
    if (k >= 0 && k < size) {
      xyz[k] = [
        a.x + 0.23 * (xyz[k][0] - a.x),
        a.y + 0.23 * (xyz[k][1] - a.y),
        a.z + 0.015,
      ];
    }
  }

  return { idleDict: idle, dicts: joints, xyz };
}

/**
 * Core bimanual score-driven geometric planner (exposed so offline WASM physical
 * rehearsal can start from the exact same baseline workspace with zero code duplication).
 */
export function planBimanualHeuristic(score: ParsedMidiScore): BimanualHeuristicWorkspace {
  // 1. Cross-track simultaneous unison deduplication (< 35 ms same-pitch merge)
  const dedup: ParsedMidiNote[] = [];
  const sorted = [...score.notes].sort(
    (a, b) => a.startS - b.startS || a.pitch - b.pitch || b.velocity - a.velocity
  );
  for (const n of sorted) {
    if (!MIDI_TO_META.has(n.pitch)) continue;
    let isDup = false;
    for (let i = Math.max(0, dedup.length - 20); i < dedup.length; i++) {
      if (dedup[i].pitch === n.pitch && Math.abs(n.startS - dedup[i].startS) < 0.035) {
        isDup = true;
        break;
      }
    }
    if (!isDup) {
      dedup.push({ ...n, id: dedup.length });
    }
  }

  // 2. Group simultaneous onset chords (within 25 ms)
  const groups: ParsedMidiNote[][] = [];
  for (const n of dedup) {
    const last = groups[groups.length - 1];
    if (last && n.startS - last[0].startS <= 0.025) {
      last.push(n);
    } else {
      groups.push([n]);
    }
  }

  // 3. Bimanual Beam-DP over exact mode-aware hand poses
  type BeamState = {
    cost: number;
    pl: PlannedHandStrike | null;
    pr: PlannedHandStrike | null;
    hist: Array<[PlannedHandStrike | null, PlannedHandStrike | null]>;
  };
  let beam: BeamState[] = [{ cost: 0, pl: null, pr: null, hist: [] }];
  const retainedNotes: ParsedMidiNote[] = [];

  for (const grp of groups) {
    const rawChord = [...grp].sort((a, b) => a.pitch - b.pitch);
    const { chord, opts } = buildGroupOptions(rawChord);
    retainedNotes.push(...chord);
    const best = new Map<string, BeamState>();
    for (const st of beam) {
      for (const [left, right] of opts) {
        const nl = left || st.pl;
        const nr = right || st.pr;
        let gapCost = 0;
        if (nl && nr) {
          const dt = Math.abs(nr.tick - nl.tick) * CONTROL_DT;
          const pen = Math.max(0, 0.148 + nl.x - nr.x - Math.max(0, dt - 0.045) * 1.15);
          gapCost = 35000 * pen * pen;
        }
        const c = st.cost + travelCost(st.pl, left) + travelCost(st.pr, right) + gapCost;
        const key = `${nl ? `${nl.tick}:${nl.x.toFixed(3)}` : 'none'}|${
          nr ? `${nr.tick}:${nr.x.toFixed(3)}` : 'none'
        }`;
        const prevBest = best.get(key);
        if (!prevBest || c < prevBest.cost) {
          best.set(key, { cost: c, pl: nl, pr: nr, hist: [...st.hist, [left, right]] });
        }
      }
    }
    beam = [...best.values()].sort((a, b) => a.cost - b.cost).slice(0, 32);
  }

  const winner = beam[0] ?? { hist: [] };
  const leftEvents = winner.hist.map((h) => h[0]).filter((x): x is PlannedHandStrike => x !== null);
  const rightEvents = winner.hist.map((h) => h[1]).filter((x): x is PlannedHandStrike => x !== null);

  for (const hand of [leftEvents, rightEvents]) {
    for (let i = 0; i < hand.length - 1; i++) {
      const prev = hand[i];
      const cur = hand[i + 1];
      const need =
        Math.round(Math.max(Math.abs(prev.x - cur.x), Math.abs(prev.y - cur.y)) / 0.032) + 2;
      if (cur.tick - prev.tick < need && cur.tick - prev.tick >= 4) {
        prev.tick -= 1;
        cur.tick += 1;
      }
    }
    for (let i = 0; i < hand.length - 1; i++) {
      hand[i + 1].tick = Math.max(hand[i].tick + 3, hand[i + 1].tick);
    }
  }

  const maxEndS =
    retainedNotes.length > 0 ? Math.max(...retainedNotes.map((n) => n.endS)) : 1.2;
  const size = Math.max(100, Math.round(maxEndS / CONTROL_DT) + 60);

  const L = compileHandTimeline(leftEvents, -1, size);
  const R = compileHandTimeline(rightEvents, 1, size);

  // 4. Bimanual horizontal collision yield between staggered left/right wrists
  for (let k = 0; k < size; k++) {
    const minGap = Math.abs(R.xyz[k][1] - L.xyz[k][1]) > 0.09 ? 0.112 : 0.145;
    const gap = minGap - (R.xyz[k][0] - L.xyz[k][0]);
    if (gap > 0) {
      let lt = 999;
      let rt = 999;
      for (const a of leftEvents) {
        const d = a.tick >= k - 1 ? a.tick - k : (k - a.tick) * 4;
        if (d < lt) lt = Math.max(0, d);
      }
      for (const a of rightEvents) {
        const d = a.tick >= k - 1 ? a.tick - k : (k - a.tick) * 4;
        if (d < rt) rt = Math.max(0, d);
      }
      let portion: number;
      if (lt <= 5 && rt > 5) portion = 0.0;
      else if (rt <= 5 && lt > 5) portion = 1.0;
      else portion = Math.max(0, Math.min(1, 0.5 + (lt - rt) * 0.18));
      L.xyz[k] = [L.xyz[k][0] - gap * portion, L.xyz[k][1], L.xyz[k][2]];
      R.xyz[k] = [R.xyz[k][0] + gap * (1 - portion), R.xyz[k][1], R.xyz[k][2]];
    }
  }

  // 5. CC64 sustain pedal compilation onto 50 Hz ticks
  const pedals = new Array<number>(size).fill(0);
  const sortedPedals = [...score.pedals].sort((a, b) => a.timeS - b.timeS);
  let pIdx = 0;
  let pVal = 0;
  for (let k = 0; k < size; k++) {
    const tLead = k * CONTROL_DT + 0.010;
    while (pIdx < sortedPedals.length && sortedPedals[pIdx].timeS <= tLead) {
      pVal = sortedPedals[pIdx].value >= 64 ? 1 : 0;
      pIdx++;
    }
    pedals[k] = pVal;
  }

  return {
    retainedNotes,
    leftEvents,
    rightEvents,
    leftDicts: L.dicts,
    rightDicts: R.dicts,
    leftXyz: L.xyz,
    rightXyz: R.xyz,
    pedals,
    leftIdleDict: L.idleDict,
    rightIdleDict: R.idleDict,
    size,
  };
}

export function serializeWorkspaceToRapidPlan(
  ws: BimanualHeuristicWorkspace
): SerializedRapidMotionPlan {
  const hands: ('left' | 'right')[] = [];
  if (ws.leftEvents.length > 0) hands.push('left');
  if (ws.rightEvents.length > 0) hands.push('right');
  if (hands.length === 0) hands.push('right');

  return {
    kind: 'rapid_motion',
    durationS: Math.round(ws.size * CONTROL_DT * 1000) / 1000,
    leftJoints: ws.leftDicts.map((d) => LEFT_JOINT_KEYS.map((k) => d[k])),
    rightJoints: ws.rightDicts.map((d) => RIGHT_JOINT_KEYS.map((k) => d[k])),
    leftRail: ws.leftXyz,
    rightRail: ws.rightXyz,
    pedals: ws.pedals,
    notes: ws.retainedNotes.map((n) => ({
      id: n.id,
      pitch: n.pitch,
      startS: Math.round(n.startS * 10000) / 10000,
    })),
    meta: {
      noteCount: ws.retainedNotes.length,
      hands,
      hasPedal: ws.pedals.some((v) => v > 0),
    },
  };
}

/**
 * Compiles any parsed MIDI score directly in the browser into a 50 Hz `SerializedRapidMotionPlan`
 * with exact key-center aiming and vertical strike clearance (zero per-song rehearsal needed).
 */
export function compileMidiInBrowser(
  score: ParsedMidiScore,
  _ikTable?: IkTableData
): SerializedRapidMotionPlan {
  const ws = planBimanualHeuristic(score);
  return serializeWorkspaceToRapidPlan(ws);
}

function velocityToRampAndScale(midiVel: number, isBlack: boolean): [number, number] {
  const vNorm = Math.max(0, Math.min(1, (midiVel - 1) / 126));
  const attackRampS = 0.102 - 0.070 * Math.pow(vNorm, 0.8);
  const pressScale = (isBlack ? 1.06 : 1.03) + 0.14 * Math.pow(vNorm, 0.85);
  return [attackRampS, pressScale];
}

function expandFingerJoints(
  hand: HandSide,
  finger: FingerName,
  vals: number[]
): Record<string, number> {
  const base = hand === 'right' ? { ...FROZEN_IDLE_JOINTS } : { ...FROZEN_LEFT_IDLE_JOINTS };
  const keys = fingerJointKeys(hand, finger);
  for (let i = 0; i < keys.length && i < vals.length; i++) {
    base[keys[i]] = vals[i];
  }
  return base;
}

/**
 * Creates a single interactive key-strike action relative to current simulation time `nowS`
 * so clicking any piano key causes the MuJoCo Dex5-S hand to glide over and physically strike it!
 */
export function buildInteractiveKeyPlan(
  midi: number,
  nowS: number,
  ikTable: IkTableData
): SerializedPianistPlan | null {
  const hand: HandSide = midi < 57 ? 'left' : 'right';
  const meta = MIDI_TO_META.get(midi);
  if (!meta) return null;

  const preferred: FingerName[] = meta.isBlack
    ? ['middle', 'index', 'ring', 'thumb', 'little']
    : ['index', 'middle', 'ring', 'thumb', 'little'];

  let chosenF: FingerName | null = null;
  let entry: SingleNoteIkEntry | null = null;
  for (const f of preferred) {
    const e = ikTable.singleNoteIk[hand]?.[f]?.[String(midi)];
    if (e) {
      chosenF = f;
      entry = e;
      break;
    }
  }
  if (!chosenF || !entry) return null;

  const [attackRampS, pressScale] = velocityToRampAndScale(92, meta.isBlack);
  const arriveS = nowS + 0.24;
  const attackStartS = arriveS;
  const preshapeStartS = nowS + 0.14;
  const holdStartS = attackStartS + attackRampS;
  const releaseStartS = holdStartS + 0.14;
  const releaseEndS = releaseStartS + 0.055;

  const action: SerializedNoteAction = {
    noteId: Math.floor(nowS * 1000) + midi,
    clusterIdx: 0,
    pitch: midi,
    keyName: meta.name,
    isBlack: meta.isBlack,
    hand,
    finger: chosenF,
    targetStartS: holdStartS,
    targetEndS: releaseStartS,
    targetVelocity: 92,
    wristXyz: entry.w,
    readyJoints: expandFingerJoints(hand, chosenF, entry.r),
    pressJoints: expandFingerJoints(hand, chosenF, entry.p),
    xExtentRel: entry.e,
    pressScale,
    dxTrimM: 0,
    dyTrimM: 0,
    dzTrimM: 0,
    yawTrimRad: 0,
    preshapeStartS,
    attackStartS,
    holdStartS,
    releaseStartS,
    releaseEndS,
  };

  const wp: SerializedWaypoint = {
    arriveS,
    departS: releaseEndS + 0.15,
    xyz: entry.w,
    xExtentRel: entry.e,
    isRetreat: false,
  };

  return {
    pedalLeadS: ikTable.pedalLeadS,
    durationS: releaseEndS + 0.6,
    actions: [action],
    rightWaypoints: hand === 'right' ? [wp] : [],
    leftWaypoints: hand === 'left' ? [wp] : [],
    pedals: [],
  };
}
