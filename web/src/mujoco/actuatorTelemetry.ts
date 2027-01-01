import type { MjData, MjModel } from '@mujoco/mujoco';
import type { MujocoModule } from './runtime';

export type ActuatorGroup = 'right_rail' | 'right_hand' | 'left_rail' | 'left_hand' | 'pedal';

export interface ActuatorMeta {
  index: number;
  actuatorName: string;
  jointName: string;
  shortName: string;
  group: ActuatorGroup;
  finger: 'rail' | 'thumb' | 'index' | 'middle' | 'ring' | 'little' | 'pedal';
  isSlide: boolean;
  qadr: number;
  dadr: number;
  lo: number;
  hi: number;
  kp: number;
}

export interface ActuatorSnapshot {
  ctrl: Float32Array;
  qpos: Float32Array;
  qvel: Float32Array;
  force: Float32Array;
  ncon: number;
  nefc: number;
  handTorqueSumNm: number;
  maxHandTrackErrRad: number;
  activeCount: number;
}

function formatShortActuatorName(rawActName: string, jointName: string): string {
  if (jointName === 'wrist_x') return 'R_wrist_x';
  if (jointName === 'wrist_y') return 'R_wrist_y';
  if (jointName === 'wrist_z') return 'R_wrist_z';
  if (jointName === 'left_wrist_x') return 'L_wrist_x';
  if (jointName === 'left_wrist_y') return 'L_wrist_y';
  if (jointName === 'left_wrist_z') return 'L_wrist_z';
  if (jointName === 'sustain_pedal') return 'sustain_pedal';

  return rawActName
    .replace(/^act_/, '')
    .replace(/^right_/, 'R_')
    .replace(/^left_/, 'L_')
    .replace(/-finger/g, '')
    .replace(/_joint$/, '');
}

function classifyGroup(jointName: string): ActuatorGroup {
  if (jointName === 'sustain_pedal') return 'pedal';
  if (jointName === 'wrist_x' || jointName === 'wrist_y' || jointName === 'wrist_z') {
    return 'right_rail';
  }
  if (
    jointName === 'left_wrist_x' ||
    jointName === 'left_wrist_y' ||
    jointName === 'left_wrist_z'
  ) {
    return 'left_rail';
  }
  if (jointName.startsWith('left_')) return 'left_hand';
  return 'right_hand';
}

function classifyFinger(
  jointName: string
): 'rail' | 'thumb' | 'index' | 'middle' | 'ring' | 'little' | 'pedal' {
  if (jointName === 'sustain_pedal') return 'pedal';
  if (jointName.includes('wrist_')) return 'rail';
  if (jointName.includes('thumb')) return 'thumb';
  if (jointName.includes('index')) return 'index';
  if (jointName.includes('middle')) return 'middle';
  if (jointName.includes('ring')) return 'ring';
  return 'little';
}

export function buildActuatorMetas(mujoco: MujocoModule, model: MjModel): ActuatorMeta[] {
  const OBJ_ACT = mujoco.mjtObj.mjOBJ_ACTUATOR.value;
  const OBJ_JNT = mujoco.mjtObj.mjOBJ_JOINT.value;
  const JNT_SLIDE = mujoco.mjtJoint.mjJNT_SLIDE.value;

  const actTrnId = model.actuator_trnid as Int32Array;
  const ctrlRange = model.actuator_ctrlrange as Float64Array;
  const gainPrm = model.actuator_gainprm as Float64Array;
  const jntType = model.jnt_type as Int32Array;
  const jntQadr = model.jnt_qposadr as Int32Array;
  const jntDadr = model.jnt_dofadr as Int32Array;

  const metas: ActuatorMeta[] = [];
  for (let a = 0; a < model.nu; a++) {
    const rawActName = mujoco.mj_id2name(model, OBJ_ACT, a) || `act_${a}`;
    const jid = actTrnId[a * 2];
    const jointName = (jid >= 0 ? mujoco.mj_id2name(model, OBJ_JNT, jid) : null) || rawActName;
    const isSlide = jid >= 0 ? jntType[jid] === JNT_SLIDE : jointName.includes('wrist_');
    const qadr = jid >= 0 ? jntQadr[jid] : 0;
    const dadr = jid >= 0 ? jntDadr[jid] : 0;
    const lo = ctrlRange[a * 2];
    const hi = ctrlRange[a * 2 + 1];
    const kp = gainPrm ? gainPrm[a * 10] : 1.0;

    metas.push({
      index: a,
      actuatorName: rawActName,
      jointName,
      shortName: formatShortActuatorName(rawActName, jointName),
      group: classifyGroup(jointName),
      finger: classifyFinger(jointName),
      isSlide,
      qadr,
      dadr,
      lo,
      hi,
      kp,
    });
  }
  return metas;
}

export function sampleActuatorSnapshot(
  data: MjData,
  metas: readonly ActuatorMeta[]
): ActuatorSnapshot {
  const n = metas.length;
  const ctrlOut = new Float32Array(n);
  const qposOut = new Float32Array(n);
  const qvelOut = new Float32Array(n);
  const forceOut = new Float32Array(n);

  const qpos = data.qpos as Float64Array;
  const qvel = data.qvel as Float64Array;
  const ctrl = data.ctrl as Float64Array;
  const actForce = data.actuator_force as Float64Array | undefined;

  let handTorqueSumNm = 0;
  let maxHandTrackErrRad = 0;
  let activeCount = 0;

  for (let i = 0; i < n; i++) {
    const m = metas[i];
    const u = ctrl[m.index] ?? 0;
    const q = qpos[m.qadr] ?? 0;
    const v = qvel[m.dadr] ?? 0;
    const f = actForce ? actForce[m.index] ?? 0 : m.kp * (u - q);

    ctrlOut[i] = u;
    qposOut[i] = q;
    qvelOut[i] = v;
    forceOut[i] = f;

    const err = Math.abs(u - q);
    if (!m.isSlide && m.group !== 'pedal') {
      handTorqueSumNm += Math.abs(f);
      if (err > maxHandTrackErrRad) maxHandTrackErrRad = err;
    }

    const moving = m.isSlide ? Math.abs(v) > 0.008 || err > 0.002 : Math.abs(v) > 0.06 || err > 0.025;
    if (moving) activeCount++;
  }

  const rawData = data as unknown as { ncon?: number; nefc?: number };
  return {
    ctrl: ctrlOut,
    qpos: qposOut,
    qvel: qvelOut,
    force: forceOut,
    ncon: rawData.ncon ?? 0,
    nefc: rawData.nefc ?? 0,
    handTorqueSumNm,
    maxHandTrackErrRad,
    activeCount,
  };
}
