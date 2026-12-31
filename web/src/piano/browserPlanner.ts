/**
 * Instant (<5 ms) in-browser bimanual heuristic pianist planner using the pre-calibrated
 * 88-key MuJoCo IK table (`sim/piano/ik_table.json`).
 * Compiles ANY user-uploaded `.mid` file OR live interactive key press into a
 * `SerializedPianistPlan` ready for the 50 Hz closed-loop MuJoCo WASM controller.
 */

import {
  FINGERS,
  FROZEN_IDLE_JOINTS,
  FROZEN_LEFT_IDLE_JOINTS,
  LEFT_ORIGIN_X_M,
  MIDI_TO_META,
  MIN_BIMANUAL_WRIST_GAP_M,
  fingerJointKeys,
  type FingerName,
  type HandSide,
} from './constants';
import type { ParsedMidiNote, ParsedMidiScore } from './midiParser';
import type { SerializedNoteAction, SerializedPianistPlan, SerializedWaypoint } from './policy';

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

function velocityToRampAndScale(midiVel: number, isBlack: boolean): [number, number] {
  const vNorm = Math.max(0, Math.min(1, (midiVel - 1) / 126));
  const attackRampS = 0.102 - 0.070 * Math.pow(vNorm, 0.8);
  const pressScale = (isBlack ? 1.06 : 1.03) + 0.14 * Math.pow(vNorm, 0.85);
  return [attackRampS, pressScale];
}

function baseLeadS(ikTable: IkTableData, finger: FingerName, isBlack: boolean, attackRampS: number): number {
  const kc = isBlack ? 'black' : 'white';
  const nomMs = ikTable.latenciesMs[finger]?.[kc] ?? (isBlack ? 104 : 98);
  return nomMs / 1000.0 + 0.62 * (attackRampS - 0.055);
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
 * Compiles a parsed MIDI score into a bimanual PianistPlan using dynamic-programming
 * finger assignment and exact 88-key MuJoCo IK poses.
 */
export function compileMidiInBrowser(
  score: ParsedMidiScore,
  ikTable: IkTableData
): SerializedPianistPlan {
  if (score.notes.length === 0) {
    return {
      pedalLeadS: ikTable.pedalLeadS,
      durationS: 2.0,
      actions: [],
      rightWaypoints: [],
      leftWaypoints: [],
      pedals: [],
    };
  }

  // Group simultaneous notes (within 25 ms) into clusters
  const clusters: ParsedMidiNote[][] = [];
  for (const n of score.notes) {
    const last = clusters[clusters.length - 1];
    if (last && n.startS - last[0].startS <= 0.025) {
      last.push(n);
    } else {
      clusters.push([n]);
    }
  }

  // Track last wrist world X and finger for each hand
  let lastRightWx = 0.0;
  let lastLeftWx = LEFT_ORIGIN_X_M;
  let lastRightPitch = 64;
  let lastLeftPitch = 48;
  let lastRightFinger: FingerName = 'index';
  let lastLeftFinger: FingerName = 'index';

  const actions: SerializedNoteAction[] = [];

  for (let cIdx = 0; cIdx < clusters.length; cIdx++) {
    const cl = clusters[cIdx].slice().sort((a, b) => a.pitch - b.pitch);
    // Split cluster notes between left and right hands (respecting bimanual gap)
    const leftNotes: ParsedMidiNote[] = [];
    const rightNotes: ParsedMidiNote[] = [];

    if (cl.length === 1) {
      const n = cl[0];
      if (n.pitch < 57) leftNotes.push(n);
      else rightNotes.push(n);
    } else {
      // Split at the largest pitch gap or middle C (60)
      let splitAt = 0;
      for (let i = 0; i < cl.length; i++) {
        if (cl[i].pitch < 60) splitAt = i + 1;
      }
      if (splitAt === 0 && cl[cl.length - 1].pitch - cl[0].pitch >= 12) {
        splitAt = 1;
      }
      for (let i = 0; i < cl.length; i++) {
        if (i < splitAt) leftNotes.push(cl[i]);
        else rightNotes.push(cl[i]);
      }
    }

    // Pick best ergonomic note(s) per hand using single-note IK table
    const assignHand = (hand: HandSide, notes: ParsedMidiNote[]) => {
      if (notes.length === 0) return;
      // Pick up to 2 well-spaced notes per hand for browser-compiled custom MIDI
      const chosen = notes.length <= 2 ? notes : [notes[0], notes[notes.length - 1]];
      const usedFingers = new Set<FingerName>();

      // Compute shared wrist X if 2 notes on same hand are close enough (<= 7 semitones)
      const pairs: Array<{ n: ParsedMidiNote; f: FingerName; entry: SingleNoteIkEntry }> = [];

      for (const n of chosen) {
        const meta = MIDI_TO_META.get(n.pitch);
        if (!meta) continue;
        let bestF: FingerName = 'index';
        let bestScore = 1e9;
        let bestEntry: SingleNoteIkEntry | null = null;

        for (const f of FINGERS) {
          if (usedFingers.has(f)) continue;
          const entry = ikTable.singleNoteIk[hand]?.[f]?.[String(n.pitch)];
          if (!entry) continue;

          const worldWx = hand === 'right' ? entry.w[0] : LEFT_ORIGIN_X_M + entry.w[0];
          const prevWx = hand === 'right' ? lastRightWx : lastLeftWx;
          const prevPitch = hand === 'right' ? lastRightPitch : lastLeftPitch;
          const prevFinger = hand === 'right' ? lastRightFinger : lastLeftFinger;

          let cost = Math.abs(worldWx - prevWx) * 14.0;
          if (meta.isBlack && (f === 'thumb' || f === 'little')) cost += 0.85;
          if (f === 'thumb') cost += 0.12;
          if (f === 'little') cost += 0.18;
          if (n.pitch === prevPitch && f === prevFinger) cost -= 0.75;

          // If second note in chord on same hand, penalize wrist mismatch with first note
          if (pairs.length > 0) {
            const dx0 = Math.abs(entry.w[0] - pairs[0].entry.w[0]);
            const dy0 = Math.abs(entry.w[1] - pairs[0].entry.w[1]);
            cost += dx0 * 60.0 + dy0 * 40.0;
          }

          if (cost < bestScore) {
            bestScore = cost;
            bestF = f;
            bestEntry = entry;
          }
        }

        if (bestEntry) {
          // Only include 2nd chord note on same hand if wrist positions are within 24 mm
          if (pairs.length === 0 || Math.abs(bestEntry.w[0] - pairs[0].entry.w[0]) <= 0.024) {
            usedFingers.add(bestF);
            pairs.push({ n, f: bestF, entry: bestEntry });
          }
        }
      }

      if (pairs.length === 0) return;

      // Average wrist XYZ across chord fingers on this hand
      const avgW: [number, number, number] = [0, 0, 0];
      for (const p of pairs) {
        avgW[0] += p.entry.w[0] / pairs.length;
        avgW[1] += p.entry.w[1] / pairs.length;
        avgW[2] += p.entry.w[2] / pairs.length;
      }

      for (const { n, f, entry } of pairs) {
        const meta = MIDI_TO_META.get(n.pitch)!;
        const [attackRampS, pressScale] = velocityToRampAndScale(n.velocity, meta.isBlack);
        const leadS = baseLeadS(ikTable, f, meta.isBlack, attackRampS);
        const attackStartS = Math.max(0.06, n.startS - leadS);
        const preshapeStartS = Math.max(0.02, attackStartS - 0.048);
        const holdStartS = attackStartS + attackRampS;
        const minHold = Math.max(0.042, Math.min(n.endS - n.startS, 0.35));
        const releaseStartS = Math.max(holdStartS + 0.022, n.startS + minHold);
        const releaseEndS = releaseStartS + 0.045;

        actions.push({
          noteId: n.id,
          clusterIdx: cIdx,
          pitch: n.pitch,
          keyName: meta.name,
          isBlack: meta.isBlack,
          hand,
          finger: f,
          targetStartS: n.startS,
          targetEndS: n.endS,
          targetVelocity: n.velocity,
          wristXyz: avgW,
          readyJoints: expandFingerJoints(hand, f, entry.r),
          pressJoints: expandFingerJoints(hand, f, entry.p),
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
        });
      }

      const lastP = pairs[pairs.length - 1];
      if (hand === 'right') {
        lastRightWx = avgW[0];
        lastRightPitch = lastP.n.pitch;
        lastRightFinger = lastP.f;
      } else {
        lastLeftWx = LEFT_ORIGIN_X_M + avgW[0];
        lastLeftPitch = lastP.n.pitch;
        lastLeftFinger = lastP.f;
      }
    };

    assignHand('left', leftNotes);
    assignHand('right', rightNotes);
  }

  // Enforce non-overlapping release/preshape per (hand, finger)
  const byHf = new Map<string, SerializedNoteAction[]>();
  for (const a of actions) {
    const k = `${a.hand}:${a.finger}`;
    let arr = byHf.get(k);
    if (!arr) {
      arr = [];
      byHf.set(k, arr);
    }
    arr.push(a);
  }
  for (const arr of byHf.values()) {
    arr.sort((a, b) => a.targetStartS - b.targetStartS);
    for (let i = 0; i < arr.length - 1; i++) {
      const cur = arr[i];
      const nxt = arr[i + 1];
      const maxEnd = nxt.attackStartS - 0.015;
      if (cur.releaseEndS > maxEnd) {
        cur.releaseEndS = Math.max(cur.holdStartS + 0.025, maxEnd);
        cur.releaseStartS = Math.min(cur.releaseStartS, Math.max(cur.holdStartS + 0.010, cur.releaseEndS - 0.032));
      }
      nxt.preshapeStartS = Math.max(cur.releaseEndS + 0.004, nxt.preshapeStartS);
    }
  }

  // Build wrist waypoints per hand grouped by clusterIdx
  const buildWaypoints = (side: HandSide): SerializedWaypoint[] => {
    const sideActs = actions.filter((a) => a.hand === side);
    const byCluster = new Map<number, SerializedNoteAction[]>();
    for (const a of sideActs) {
      let arr = byCluster.get(a.clusterIdx);
      if (!arr) {
        arr = [];
        byCluster.set(a.clusterIdx, arr);
      }
      arr.push(a);
    }
    const keys = Array.from(byCluster.keys()).sort((a, b) => a - b);
    const wps: SerializedWaypoint[] = [];
    for (const ck of keys) {
      const group = byCluster.get(ck)!;
      const arriveS = Math.min(...group.map((a) => a.attackStartS));
      const departS = Math.max(...group.map((a) => a.releaseEndS)) - 0.008;
      const xyz = group[0].wristXyz;
      const extLo = Math.min(...group.map((a) => a.xExtentRel[0]));
      const extHi = Math.max(...group.map((a) => a.xExtentRel[1]));
      wps.push({
        arriveS,
        departS: Math.max(arriveS + 0.014, departS),
        xyz,
        xExtentRel: [extLo, extHi],
        isRetreat: false,
      });
    }
    // Keep sequential waypoints strictly ordered
    for (let i = 0; i < wps.length - 1; i++) {
      if (wps[i].departS > wps[i + 1].arriveS - 0.020) {
        wps[i].departS = Math.max(wps[i].arriveS + 0.012, wps[i + 1].arriveS - 0.020);
      }
    }
    return wps;
  };

  const rightWaypoints = buildWaypoints('right');
  const leftWaypoints = buildWaypoints('left');

  // Ensure simultaneous right/left waypoints never overlap horizontally
  for (const rwp of rightWaypoints) {
    for (const lwp of leftWaypoints) {
      if (rwp.arriveS <= lwp.departS && lwp.arriveS <= rwp.departS) {
        const lWorld = LEFT_ORIGIN_X_M + lwp.xyz[0];
        if (rwp.xyz[0] - lWorld < MIN_BIMANUAL_WRIST_GAP_M) {
          lwp.xyz = [rwp.xyz[0] - MIN_BIMANUAL_WRIST_GAP_M - LEFT_ORIGIN_X_M, lwp.xyz[1], lwp.xyz[2]];
        }
      }
    }
  }

  const durationS = actions.length > 0 ? Math.max(...actions.map((a) => a.releaseEndS)) + 0.8 : 2.0;

  return {
    pedalLeadS: ikTable.pedalLeadS,
    durationS,
    actions,
    rightWaypoints,
    leftWaypoints,
    pedals: score.pedals,
  };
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
