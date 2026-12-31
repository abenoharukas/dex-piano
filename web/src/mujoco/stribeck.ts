import type { MjData, MjModel } from '@mujoco/mujoco';
import type { MujocoModule, SysIdData } from './runtime';

/**
 * Exact TypeScript port of Unitree Dex5-S Stribeck dynamic joint friction (`src/physics.py`):
 *   frictionloss = dynamic + (static - dynamic) * exp(-(qvel / speed)^2)
 * Applied to `model.dof_frictionloss` right before every `mj_step`.
 */
export class StribeckFriction {
  private readonly speed: number;
  private readonly invSpeedSq: number;
  private readonly dofIds: Int32Array;
  private readonly statics: Float64Array;
  private readonly dynamics: Float64Array;
  private readonly diffs: Float64Array;

  constructor(mujoco: MujocoModule, model: MjModel, sysid: SysIdData) {
    this.speed = Number(sysid.friction_transition_speed ?? 0.05);
    this.invSpeedSq = 1.0 / (this.speed * this.speed);

    const bySuffix = new Map<string, { friction: number; dynamic_friction: number }>();
    for (const entry of sysid.joints) {
      const uname = entry.name;
      const hname = uname.replace('_finger_', '-finger_');
      for (const nm of [uname, hname]) {
        if (nm.startsWith('right_')) {
          bySuffix.set(nm.slice('right_'.length), entry.fitted);
        }
      }
    }

    const dofIds: number[] = [];
    const statics: number[] = [];
    const dynamics: number[] = [];
    const jntTypeObj = mujoco.mjtObj.mjOBJ_JOINT.value;
    const jntDofAdr = model.jnt_dofadr as Int32Array;

    for (let jid = 0; jid < model.njnt; jid++) {
      const jname = mujoco.mj_id2name(model, jntTypeObj, jid);
      if (!jname) continue;
      let suffix: string | null = null;
      if (jname.startsWith('right_')) suffix = jname.slice('right_'.length);
      else if (jname.startsWith('left_')) suffix = jname.slice('left_'.length);
      if (!suffix) continue;
      const fitted = bySuffix.get(suffix);
      if (!fitted) continue;
      dofIds.push(jntDofAdr[jid]);
      statics.push(Number(fitted.friction));
      dynamics.push(Number(fitted.dynamic_friction));
    }

    this.dofIds = Int32Array.from(dofIds);
    this.statics = Float64Array.from(statics);
    this.dynamics = Float64Array.from(dynamics);
    this.diffs = new Float64Array(dofIds.length);
    for (let i = 0; i < dofIds.length; i++) {
      this.diffs[i] = this.statics[i] - this.dynamics[i];
    }

    // Apply initial static friction
    const fl = model.dof_frictionloss as Float64Array;
    for (let i = 0; i < this.dofIds.length; i++) {
      fl[this.dofIds[i]] = this.statics[i];
    }
  }

  get count(): number {
    return this.dofIds.length;
  }

  stepUpdate(model: MjModel, data: MjData): void {
    const n = this.dofIds.length;
    if (n === 0) return;
    const qvel = data.qvel as Float64Array;
    const fl = model.dof_frictionloss as Float64Array;
    const invSq = this.invSpeedSq;
    for (let i = 0; i < n; i++) {
      const dof = this.dofIds[i];
      const v = qvel[dof];
      fl[dof] = this.dynamics[i] + this.diffs[i] * Math.exp(-(v * v) * invSq);
    }
  }
}
