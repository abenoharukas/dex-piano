/**
 * Exact 50 Hz closed-loop TypeScript port of `src/pianist_policy.py`.
 * Runs 10 independent per-finger 4-phase state machines (Look-ahead Hover -> Attack ->
 * Hold -> Release) + overdamped wrist rail feedforward + 2D finger-extraction lock +
 * delayed-strike rescue + key rebound hysteresis gate + bimanual separation clamp.
 */

import {
  FINGERS,
  FROZEN_IDLE_JOINTS,
  FROZEN_LEFT_IDLE_JOINTS,
  INITIAL_LEFT_WRIST,
  INITIAL_WRIST,
  LEFT_ORIGIN_X_M,
  MIDI_MIN,
  MIN_BIMANUAL_WRIST_GAP_M,
  RELEASE_ANGLE_RAD,
  fingerJointKeys,
  type FingerName,
  type HandSide,
} from './constants';

export interface SerializedNoteAction {
  noteId: number;
  clusterIdx: number;
  pitch: number;
  keyName: string;
  isBlack: boolean;
  hand: HandSide;
  finger: FingerName;
  targetStartS: number;
  targetEndS: number;
  targetVelocity: number;
  wristXyz: [number, number, number];
  readyJoints: Record<string, number>;
  pressJoints: Record<string, number>;
  xExtentRel: [number, number];
  pressScale: number;
  dxTrimM: number;
  dyTrimM: number;
  dzTrimM: number;
  yawTrimRad: number;
  preshapeStartS: number;
  attackStartS: number;
  holdStartS: number;
  releaseStartS: number;
  releaseEndS: number;
}

export interface SerializedWaypoint {
  arriveS: number;
  departS: number;
  xyz: [number, number, number];
  xExtentRel: [number, number];
  isRetreat: boolean;
}

export interface SerializedPedalEvent {
  timeS: number;
  value: number;
}

export interface SerializedPianistPlan {
  kind?: 'pianist_plan';
  pedalLeadS: number;
  durationS: number;
  actions: SerializedNoteAction[];
  rightWaypoints: SerializedWaypoint[];
  leftWaypoints: SerializedWaypoint[];
  pedals: SerializedPedalEvent[];
}

export interface PianoObservation {
  t: number;
  wristQpos: [number, number, number];
  wristQvel: [number, number, number];
  handQpos: Record<string, number>;
  leftWristQpos: [number, number, number];
  leftWristQvel: [number, number, number];
  leftHandQpos: Record<string, number>;
  keyQpos: Float64Array; // length 88
}

export interface PianoTargets {
  wrist: [number, number, number];
  joints: Record<string, number>;
  pedal: number;
  leftWrist: [number, number, number];
  leftJoints: Record<string, number>;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(u: number): number {
  const c = clamp(u, 0, 1);
  return c * c * (3 - 2 * c);
}

function bisectLeft(arr: number[], x: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function bisectRight(arr: number[], x: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (x < arr[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

function evalWristWaypoints(
  wps: SerializedWaypoint[],
  departs: number[],
  t: number,
  initXyz: [number, number, number],
  defaultExt: [number, number]
): { xyz: [number, number, number]; ext: [number, number] } {
  if (wps.length === 0) return { xyz: [...initXyz], ext: [...defaultExt] };
  const idx = bisectLeft(departs, t);
  if (idx >= wps.length) {
    const last = wps[wps.length - 1];
    return { xyz: [...last.xyz], ext: [...last.xExtentRel] };
  }
  const wp = wps[idx];
  if (t < wp.arriveS) {
    const tPrev = idx === 0 ? 0.0 : wps[idx - 1].departS;
    const pXyz = idx === 0 ? initXyz : wps[idx - 1].xyz;
    const pExt = idx === 0 ? defaultExt : wps[idx - 1].xExtentRel;
    const rawGap = Math.max(0.018, wp.arriveS - tPrev);
    const leadArrive = Math.min(0.012, 0.18 * rawGap);
    const effArr = wp.arriveS - leadArrive;
    const gap = Math.max(0.018, effArr - tPrev);
    if (t >= effArr) {
      return { xyz: [...wp.xyz], ext: [...wp.xExtentRel] };
    }
    const s = clamp((t - tPrev) / gap, 0, 1);
    const u = s * s * (3.0 - 2.0 * s);
    const duDt = (6.0 * s * (1.0 - s)) / gap;
    const dx = wp.xyz[0] - pXyz[0];
    const dy = wp.xyz[1] - pXyz[1];
    const dz = wp.xyz[2] - pXyz[2];
    const tauXy = 0.048;
    const tauZ = 0.038;
    const horizD = Math.abs(dx) + 0.8 * Math.max(0, dy);
    const arcZ = horizD > 0.032 ? Math.min(0.02, 0.08 * horizD) * 4.0 * s * (1.0 - s) : 0.0;
    return {
      xyz: [
        pXyz[0] + u * dx + tauXy * duDt * dx,
        pXyz[1] + u * dy + tauXy * duDt * dy,
        pXyz[2] + u * dz + tauZ * duDt * dz + arcZ,
      ],
      ext: [Math.min(pExt[0], wp.xExtentRel[0]), Math.max(pExt[1], wp.xExtentRel[1])],
    };
  }
  return { xyz: [...wp.xyz], ext: [...wp.xExtentRel] };
}

function evalPedalTarget(pedals: SerializedPedalEvent[], t: number, leadS: number): number {
  if (pedals.length === 0) return 0.0;
  let engaged = false;
  for (let i = 0; i < pedals.length; i++) {
    const pev = pedals[i];
    if (pev.timeS - leadS <= t + 1e-9) {
      engaged = pev.value >= 64;
    } else {
      break;
    }
  }
  return engaged ? 1.0 : 0.0;
}

export class ClosedLoopPianistController {
  private readonly rightWpDeparts: number[];
  private readonly leftWpDeparts: number[];
  private readonly byHandFinger = new Map<string, SerializedNoteAction[]>();
  private readonly hfPreshapeStarts = new Map<string, number[]>();
  private readonly firstClearS = new Map<number, number>();

  constructor(
    public readonly plan: SerializedPianistPlan,
    private readonly safeBounds: Record<string, [number, number]>
  ) {
    this.rightWpDeparts = plan.rightWaypoints.map((w) => w.departS);
    this.leftWpDeparts = plan.leftWaypoints.map((w) => w.departS);

    for (const a of plan.actions) {
      const key = `${a.hand}:${a.finger}`;
      let list = this.byHandFinger.get(key);
      if (!list) {
        list = [];
        this.byHandFinger.set(key, list);
      }
      list.push(a);
    }
    for (const [k, list] of this.byHandFinger.entries()) {
      list.sort((a, b) => a.preshapeStartS - b.preshapeStartS);
      this.hfPreshapeStarts.set(k, list.map((a) => a.preshapeStartS));
    }
  }

  resetRuntimeState(): void {
    this.firstClearS.clear();
  }

  private isSidePressing(side: HandSide, t: number): boolean {
    for (const f of FINGERS) {
      const k = `${side}:${f}`;
      const acts = this.byHandFinger.get(k);
      if (!acts || acts.length === 0) continue;
      const starts = this.hfPreshapeStarts.get(k)!;
      const ix = bisectRight(starts, t) - 1;
      if (ix >= 0 && ix < acts.length && acts[ix].attackStartS <= t && t <= acts[ix].releaseEndS) {
        return true;
      }
    }
    return false;
  }

  private clampJoint(jn: string, val: number): number {
    const b = this.safeBounds[jn];
    if (!b) return val;
    return clamp(val, b[0], b[1]);
  }

  step(t: number, obs: PianoObservation): PianoTargets {
    if (t < 0.005) {
      this.resetRuntimeState();
    }

    const rJoints: Record<string, number> = { ...FROZEN_IDLE_JOINTS };
    const lJoints: Record<string, number> = { ...FROZEN_LEFT_IDLE_JOINTS };
    rJoints['right_little-finger_pitch_joint'] = -0.18;
    lJoints['left_little-finger_pitch_joint'] = 0.18;
    rJoints['right_thumb_pitch_joint'] = -0.16;
    lJoints['left_thumb_pitch_joint'] = -0.16;

    const rEval = evalWristWaypoints(
      this.plan.rightWaypoints,
      this.rightWpDeparts,
      t,
      INITIAL_WRIST,
      [-0.048, 0.086]
    );
    const lEval = evalWristWaypoints(
      this.plan.leftWaypoints,
      this.leftWpDeparts,
      t,
      INITIAL_LEFT_WRIST,
      [-0.086, 0.048]
    );

    let rw = rEval.xyz;
    let lw = lEval.xyz;
    const reqGap = Math.max(MIN_BIMANUAL_WRIST_GAP_M, lEval.ext[1] - rEval.ext[0] + 0.026);
    let rWorldX = rw[0];
    let lWorldX = LEFT_ORIGIN_X_M + lw[0];

    if (rWorldX - lWorldX < reqGap) {
      const rPress = this.isSidePressing('right', t);
      const lPress = this.isSidePressing('left', t);
      if (lPress && !rPress) {
        rWorldX = lWorldX + reqGap;
      } else if (rPress && !lPress) {
        lWorldX = rWorldX - reqGap;
      } else {
        const midX = 0.5 * (rWorldX + lWorldX);
        rWorldX = midX + 0.5 * reqGap;
        lWorldX = midX - 0.5 * reqGap;
      }
    }

    // Lock 2: 2D Closed-Loop Finger-Extraction Lock
    for (const sideChk of ['right', 'left'] as const) {
      const obsHq = sideChk === 'right' ? obs.handQpos : obs.leftHandQpos;
      const idleHq = sideChk === 'right' ? FROZEN_IDLE_JOINTS : FROZEN_LEFT_IDLE_JOINTS;
      const obsWCur = sideChk === 'right' ? obs.wristQpos : obs.leftWristQpos;
      const cmdWCur = sideChk === 'right' ? rw : lw;
      const dxCmd = cmdWCur[0] - obsWCur[0];
      const dyCmd = cmdWCur[1] - obsWCur[1];
      if (Math.abs(dxCmd) > 0.013 || dyCmd > 0.009) {
        let submerged = false;
        for (const f of FINGERS) {
          const pJn = f === 'thumb' ? `${sideChk}_thumb_roll_joint` : `${sideChk}_${f}-finger_roll1_joint`;
          const thresh = f === 'thumb' ? 0.48 : 0.34;
          const curQ = obsHq[pJn] ?? idleHq[pJn];
          if (Math.abs(curQ - idleHq[pJn]) > thresh) {
            submerged = true;
            break;
          }
        }
        if (submerged) {
          const clampedX = obsWCur[0] + clamp(dxCmd, -0.008, 0.008);
          const clampedY = obsWCur[1] + clamp(dyCmd, -0.012, 0.004);
          const liftedZ = Math.max(cmdWCur[2], 0.022);
          if (sideChk === 'right') {
            rw = [clampedX, clampedY, liftedZ];
            rWorldX = clampedX;
          } else {
            lw = [clampedX, clampedY, liftedZ];
            lWorldX = LEFT_ORIGIN_X_M + clampedX;
          }
        }
      }
    }

    const obsRWx = obs.wristQpos[0];
    const obsLWx = LEFT_ORIGIN_X_M + obs.leftWristQpos[0];
    const liveGap = reqGap - 0.008;
    if (rWorldX < obsLWx + liveGap && obsRWx >= obsLWx) {
      rWorldX = Math.max(rWorldX, obsLWx + liveGap);
    }
    if (lWorldX > obsRWx - liveGap && obsRWx >= obsLWx) {
      lWorldX = Math.min(lWorldX, obsRWx - liveGap);
    }
    if (rWorldX - lWorldX < reqGap) {
      const midX = 0.5 * (rWorldX + lWorldX);
      rWorldX = midX + 0.5 * reqGap;
      lWorldX = midX - 0.5 * reqGap;
    }

    rw = [clamp(rWorldX, -0.638, 0.718), clamp(rw[1], -0.098, 0.178), clamp(rw[2], -0.038, 0.078)];
    lw = [
      clamp(lWorldX - LEFT_ORIGIN_X_M, -0.358, 0.998),
      clamp(lw[1], -0.098, 0.178),
      clamp(lw[2], -0.038, 0.078),
    ];

    const sides: Array<{ side: HandSide; jOut: Record<string, number>; idleRef: Record<string, number> }> = [
      { side: 'right', jOut: rJoints, idleRef: FROZEN_IDLE_JOINTS },
      { side: 'left', jOut: lJoints, idleRef: FROZEN_LEFT_IDLE_JOINTS },
    ];

    for (const { side, jOut, idleRef } of sides) {
      const activeOnSide: SerializedNoteAction[] = [];
      const nextPreshapeOnFinger = new Map<FingerName, number>();

      for (const f of FINGERS) {
        const key = `${side}:${f}`;
        const hfList = this.byHandFinger.get(key);
        if (!hfList || hfList.length === 0) continue;
        const starts = this.hfPreshapeStarts.get(key)!;
        const ix = bisectRight(starts, t) - 1;
        for (const candIx of [ix, ix - 1]) {
          if (candIx >= 0 && candIx < hfList.length) {
            const candA = hfList[candIx];
            const nxtTF = candIx + 1 < hfList.length ? hfList[candIx + 1].preshapeStartS : 1e9;
            const extEnd = Math.min(nxtTF - 0.008, candA.releaseEndS + 0.058);
            if (candA.preshapeStartS <= t && t <= extEnd) {
              activeOnSide.push(candA);
              nextPreshapeOnFinger.set(f, nxtTF);
              break;
            }
          }
        }
      }

      const isMultiSide = activeOnSide.length >= 2;
      if (isMultiSide) {
        const actFs = new Set(activeOnSide.map((a) => a.finger));
        for (const fIdle of ['index', 'middle', 'ring', 'little'] as const) {
          if (!actFs.has(fIdle)) {
            jOut[`${side}_${fIdle}-finger_roll1_joint`] = 0.0;
            jOut[`${side}_${fIdle}-finger_roll2_joint`] = -0.24;
            jOut[`${side}_${fIdle}-finger_roll3_joint`] = -0.16;
          }
        }
      }

      const obsW = side === 'right' ? obs.wristQpos : obs.leftWristQpos;
      const obsWv = side === 'right' ? obs.wristQvel : obs.leftWristQvel;
      const wristSpeedXy = Math.hypot(obsWv[0], 0.7 * obsWv[1]);

      for (const a of activeOnSide) {
        const f = a.finger;
        const fJkeys = fingerJointKeys(side, f);
        const primaryJn = f === 'thumb' ? `${side}_thumb_roll_joint` : `${side}_${f}-finger_roll1_joint`;
        const secondaryJn = f === 'thumb' ? `${side}_thumb_yaw3_joint` : `${side}_${f}-finger_roll2_joint`;
        const yawJn = f === 'thumb' ? null : `${side}_${f}-finger_yaw_joint`;
        const isOpenPalmAct =
          Math.abs((a.pressJoints[primaryJn] ?? idleRef[primaryJn]) - idleRef[primaryJn]) < 0.28;

        const pressVal = (jn: string): number => {
          const pv = a.pressJoints[jn] ?? idleRef[jn];
          if (jn === primaryJn && !isOpenPalmAct) {
            const iv = idleRef[jn];
            return this.clampJoint(jn, iv + a.pressScale * (pv - iv));
          }
          if (isOpenPalmAct && (jn === primaryJn || jn === secondaryJn)) {
            const rv = a.readyJoints[jn] ?? idleRef[jn];
            return this.clampJoint(jn, rv + a.pressScale * (pv - rv));
          }
          if (jn === yawJn) {
            return this.clampJoint(jn, pv + a.yawTrimRad);
          }
          return this.clampJoint(jn, pv);
        };

        const readyVal = (jn: string): number => {
          const rv = a.readyJoints[jn] ?? idleRef[jn];
          if (jn === yawJn) {
            return this.clampJoint(jn, rv + a.yawTrimRad);
          }
          return this.clampJoint(jn, rv);
        };

        const noteWx = a.wristXyz[0] + a.dxTrimM;
        const noteWy = a.wristXyz[1] + a.dyTrimM;
        const noteXyErr = Math.abs(obsW[0] - noteWx) + 0.7 * Math.abs(obsW[1] - noteWy);
        const kIdx = a.pitch - MIDI_MIN;
        const curKeyQ = kIdx >= 0 && kIdx < 88 ? obs.keyQpos[kIdx] : 0.0;

        const nearTol = a.isBlack ? 0.011 : 0.013;
        const inFlightFar = noteXyErr > 0.022 || wristSpeedXy > 0.45;
        const inFlightNear = noteXyErr > nearTol || wristSpeedXy > 0.30;

        if (t >= a.attackStartS && !inFlightNear && !this.firstClearS.has(a.noteId)) {
          this.firstClearS.set(a.noteId, t);
        }

        let effHoldS = a.holdStartS;
        let effRelS = a.releaseStartS;
        let effRelEndS = a.releaseEndS;

        if (t >= a.attackStartS) {
          const tClear = this.firstClearS.get(a.noteId);
          const delayS = tClear !== undefined ? tClear - a.attackStartS : Math.max(0, t - a.attackStartS);
          if (delayS > 0.012) {
            const nxtFree = (nextPreshapeOnFinger.get(f) ?? 1e9) - 0.008;
            const maxShift = Math.max(0, Math.min(0.056, delayS * 0.85, nxtFree - a.releaseEndS));
            if (maxShift > 0) {
              effHoldS = a.holdStartS + maxShift * 0.65;
              effRelS = Math.max(a.releaseStartS + maxShift, (tClear ?? t) + 0.054);
              effRelS = Math.min(effRelS, nxtFree - 0.020);
              effRelEndS = Math.min(nxtFree, effRelS + (a.releaseEndS - a.releaseStartS));
            }
          }
        }

        const lateUnarrivedAbort = t > a.targetStartS + 0.058 && inFlightNear && curKeyQ < 0.005;

        if (lateUnarrivedAbort) {
          for (const jn of fJkeys) {
            jOut[jn] = this.clampJoint(jn, idleRef[jn]);
          }
        } else if (t < a.attackStartS) {
          let u = smoothstep((t - a.preshapeStartS) / Math.max(0.015, a.attackStartS - a.preshapeStartS));
          if (inFlightFar) u = Math.min(u, 0.28);
          for (const jn of fJkeys) {
            const iv = this.clampJoint(jn, idleRef[jn]);
            if (isMultiSide && jn === primaryJn) {
              const uMcp = smoothstep((t - (a.attackStartS - 0.015)) / 0.015);
              jOut[jn] = iv + Math.min(u, uMcp) * (readyVal(jn) - iv);
            } else {
              jOut[jn] = iv + u * (readyVal(jn) - iv);
            }
          }
        } else if (t < effHoldS) {
          let u = smoothstep((t - a.attackStartS) / Math.max(0.015, effHoldS - a.attackStartS));
          if (inFlightFar) u = 0.0;
          else if (inFlightNear) u = Math.min(u, 0.46);
          else if (kIdx >= 0 && kIdx < 88 && t < a.attackStartS + 0.032 && curKeyQ > RELEASE_ANGLE_RAD * 1.15) {
            u = 0.0;
          }
          for (const jn of fJkeys) {
            const rv = readyVal(jn);
            jOut[jn] = rv + u * (pressVal(jn) - rv);
          }
        } else if (t < effRelS) {
          let uH = 1.0;
          if (inFlightFar && curKeyQ < 0.010) uH = 0.0;
          else if (inFlightNear && curKeyQ < 0.010) uH = 0.46;
          for (const jn of fJkeys) {
            const rv = readyVal(jn);
            jOut[jn] = rv + uH * (pressVal(jn) - rv);
          }
        } else if (t <= effRelEndS) {
          if (inFlightFar && curKeyQ < 0.005) {
            for (const jn of fJkeys) {
              jOut[jn] = this.clampJoint(jn, idleRef[jn]);
            }
          } else {
            const uRaw = clamp((t - effRelS) / Math.max(0.015, effRelEndS - effRelS), 0, 1);
            if (isMultiSide) {
              const uLift = smoothstep(Math.min(1, uRaw * 1.45));
              const uUncurl = smoothstep(Math.max(0, (uRaw - 0.3) / 0.7));
              for (const jn of fJkeys) {
                const pv = pressVal(jn);
                const iv = this.clampJoint(jn, idleRef[jn]);
                const uJ = jn === primaryJn ? uLift : uUncurl;
                jOut[jn] = pv + uJ * (iv - pv);
              }
            } else {
              const u = smoothstep(uRaw);
              for (const jn of fJkeys) {
                const pv = pressVal(jn);
                const iv = this.clampJoint(jn, idleRef[jn]);
                jOut[jn] = pv + u * (iv - pv);
              }
            }
          }
        }
      }
    }

    for (const jn of Object.keys(rJoints)) {
      rJoints[jn] = this.clampJoint(jn, rJoints[jn]);
    }
    for (const jn of Object.keys(lJoints)) {
      lJoints[jn] = this.clampJoint(jn, lJoints[jn]);
    }

    const pedal = evalPedalTarget(this.plan.pedals, t, this.plan.pedalLeadS);

    return {
      wrist: rw,
      joints: rJoints,
      pedal,
      leftWrist: lw,
      leftJoints: lJoints,
    };
  }
}
