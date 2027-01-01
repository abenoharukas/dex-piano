/**
 * 50 Hz closed-loop port of `src/rapid_piano.py` for the rehearsed La Campanella
 * rapid-leap motion: precomputed per-tick finger joint targets + inverted wrist rail
 * servo driven by measured wrist position and velocity.
 */

import {
  CONTROL_DT,
  FROZEN_IDLE_JOINTS,
  FROZEN_LEFT_IDLE_JOINTS,
  LEFT_ORIGIN_X_M,
} from './constants';
import type { PianoObservation, PianoTargets } from './policy';

export interface SerializedRapidMotionPlan {
  kind: 'rapid_motion';
  durationS: number;
  leftJoints: number[][];
  rightJoints: number[][];
  leftRail: [number, number, number][];
  rightRail: [number, number, number][];
  pedals: number[];
  meta: { noteCount: number; hands: ('left' | 'right')[]; hasPedal: boolean };
}

const RIGHT_JOINT_KEYS = Object.keys(FROZEN_IDLE_JOINTS);
const LEFT_JOINT_KEYS = Object.keys(FROZEN_LEFT_IDLE_JOINTS);

// Nominal 20 ms slide response inversion (matching `rapid_piano.rail`).
const RAIL_A = [0.214, 0.214, 0.260];
const RAIL_B = [0.007, 0.007, 0.005];
const RAIL_FF = [0, 0, 0.0032];

function rail(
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

export class RapidMotionController {
  constructor(public readonly plan: SerializedRapidMotionPlan) {}

  resetRuntimeState(): void {
    // Rail feedback uses the live wrist measurement only.
  }

  step(t: number, obs: PianoObservation): PianoTargets {
    const k = Math.max(0, Math.min(this.plan.rightRail.length - 1, Math.round(t / CONTROL_DT)));
    return {
      wrist: rail(this.plan.rightRail[k], obs.wristQpos, obs.wristQvel, 0),
      joints: jointsFromRow(RIGHT_JOINT_KEYS, this.plan.rightJoints[k]),
      pedal: this.plan.pedals[k] ?? 0,
      leftWrist: rail(this.plan.leftRail[k], obs.leftWristQpos, obs.leftWristQvel, LEFT_ORIGIN_X_M),
      leftJoints: jointsFromRow(LEFT_JOINT_KEYS, this.plan.leftJoints[k]),
    };
  }
}
