/**
 * 50 Hz closed-loop port of `src/rapid_piano.py` for rapid-leap and polyphonic
 * heuristic motion: precomputed per-tick finger joint targets + inverted wrist rail
 * servo driven by measured wrist position and velocity.
 */

import {
  CONTROL_DT,
  FROZEN_IDLE_JOINTS,
  FROZEN_LEFT_IDLE_JOINTS,
  LEFT_ORIGIN_X_M,
} from './constants';
import type { PianoObservation, PianoTargets } from './policy';

export interface SerializedJudgeNote {
  id: number;
  pitch: number;
  startS: number;
  endS?: number;
}

export interface SerializedRapidMotionPlan {
  kind: 'rapid_motion';
  durationS: number;
  leftJoints?: number[][];
  rightJoints?: number[][];
  leftIdle?: number[];
  rightIdle?: number[];
  /** Sparse per-tick `[jointIndex, value, ...]` deltas relative to `leftIdle`. */
  compactLeftJoints?: number[][];
  /** Sparse per-tick `[jointIndex, value, ...]` deltas relative to `rightIdle`. */
  compactRightJoints?: number[][];
  leftRail: [number, number, number][];
  rightRail: [number, number, number][];
  pedals: number[];
  /** Target score notes retained by the planner for live ±180 ms hit / mis-strike judging. */
  notes?: SerializedJudgeNote[];
  meta: { noteCount: number; hands: ('left' | 'right')[]; hasPedal: boolean };
}

export const RIGHT_JOINT_KEYS = Object.keys(FROZEN_IDLE_JOINTS);
export const LEFT_JOINT_KEYS = Object.keys(FROZEN_LEFT_IDLE_JOINTS);

// Nominal 20 ms slide response inversion (matching `rapid_piano.rail`).
const RAIL_A = [0.214, 0.214, 0.260];
const RAIL_B = [0.007, 0.007, 0.005];
const RAIL_FF = [0, 0, 0.0032];

export function rail(
  goal: [number, number, number],
  pos: [number, number, number],
  vel: [number, number, number],
  offset: number
): [number, number, number] {
  const o = [offset, 0, 0];
  return [
    pos[0] + (goal[0] - o[0] - pos[0] - RAIL_B[0] * vel[0]) / RAIL_A[0] + RAIL_FF[0],
    pos[1] + (goal[1] - o[1] - pos[1] - RAIL_B[1] * vel[1]) / RAIL_A[1] + RAIL_FF[1],
    pos[2] + (goal[2] - o[2] - pos[2] - RAIL_B[2] * vel[2]) / RAIL_A[2] + RAIL_FF[2],
  ];
}

function jointsFromRow(keys: string[], row: number[]): Record<string, number> {
  const out: Record<string, number> = {};
  for (let i = 0; i < keys.length; i++) out[keys[i]] = row[i] ?? 0;
  return out;
}

function unpackSparseJoints(
  dense: number[][] | undefined,
  idle: number[] | undefined,
  compact: number[][] | undefined,
  tickCount: number,
  dofCount: number
): number[][] {
  if (dense) return dense;
  const base = idle && idle.length > 0 ? idle : new Array<number>(dofCount).fill(0);
  const out: number[][] = new Array(tickCount);
  for (let k = 0; k < tickCount; k++) {
    const row = base.slice();
    const delta = compact?.[k];
    if (delta) {
      for (let i = 0; i + 1 < delta.length; i += 2) {
        row[delta[i]] = delta[i + 1];
      }
    }
    out[k] = row;
  }
  return out;
}

export function packSparseJoints(
  dense: number[][],
  idle: number[]
): { idle: number[]; compact: number[][] } {
  const rIdle = idle.map((v) => Math.round(v * 10000) / 10000);
  const compact: number[][] = new Array(dense.length);
  for (let k = 0; k < dense.length; k++) {
    const row = dense[k];
    const delta: number[] = [];
    for (let i = 0; i < row.length; i++) {
      const rv = Math.round(row[i] * 10000) / 10000;
      if (Math.abs(rv - rIdle[i]) > 1e-5) {
        delta.push(i, rv);
      }
    }
    compact[k] = delta;
  }
  return { idle: rIdle, compact };
}

export class RapidMotionController {
  private readonly leftRows: number[][];
  private readonly rightRows: number[][];

  constructor(public readonly plan: SerializedRapidMotionPlan) {
    const n = plan.rightRail.length;
    this.leftRows = unpackSparseJoints(
      plan.leftJoints,
      plan.leftIdle,
      plan.compactLeftJoints,
      n,
      LEFT_JOINT_KEYS.length
    );
    this.rightRows = unpackSparseJoints(
      plan.rightJoints,
      plan.rightIdle,
      plan.compactRightJoints,
      n,
      RIGHT_JOINT_KEYS.length
    );
  }

  resetRuntimeState(): void {
    // Rail feedback uses the live wrist measurement only.
  }

  step(t: number, obs: PianoObservation): PianoTargets {
    const k = Math.max(0, Math.min(this.plan.rightRail.length - 1, Math.round(t / CONTROL_DT)));
    return {
      wrist: rail(this.plan.rightRail[k], obs.wristQpos, obs.wristQvel, 0),
      joints: jointsFromRow(RIGHT_JOINT_KEYS, this.rightRows[k]),
      pedal: this.plan.pedals[k] ?? 0,
      leftWrist: rail(this.plan.leftRail[k], obs.leftWristQpos, obs.leftWristQvel, LEFT_ORIGIN_X_M),
      leftJoints: jointsFromRow(LEFT_JOINT_KEYS, this.leftRows[k]),
    };
  }
}
