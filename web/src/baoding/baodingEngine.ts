import type { MjData, MjModel } from '@mujoco/mujoco';
import {
  VFS_ROOT,
  ensureMeshesLoaded,
  fetchTextCached,
  getMujoco,
  getSysIdData,
  writeVfsFile,
  type MujocoModule,
  type SysIdData,
} from '../mujoco/runtime';
import {
  buildActuatorMetas,
  sampleActuatorSnapshot,
  type ActuatorMeta,
  type ActuatorSnapshot,
} from '../mujoco/actuatorTelemetry';
import { StribeckFriction } from '../mujoco/stribeck';
import type { CameraPreset, MujocoThreeViewport } from '../mujoco/threeScene';

export interface BaodingCatalogItem {
  id: string;
  diameterA: number;
  diameterB: number;
  label: string;
  durationS: number;
  featured: boolean;
  default: boolean;
  controller?: 'closed_loop' | 'fast_orbit';
  palmTiltDeg?: number;
  stopAtDeg?: number;
  planUrl?: string;
}

interface BaodingPlanJson {
  diameters_mm: [number, number];
  joints: string[];
  poses: number[][];
}

export interface BaodingTelemetry {
  simTimeS: number;
  durationS: number;
  playing: boolean;
  diameterA: number;
  diameterB: number;
  massAG: number;
  massBG: number;
  netAngleDeg: number;
  completedLaps: number;
  mode: 'SETTLE' | 'SWAP' | 'RECENTER' | 'ORBIT' | 'HOLD';
  controllerType: 'closed_loop' | 'fast_orbit';
  dropped: boolean;
  dropReason: string;
  autoOrbit: boolean;
  transparentFingers: boolean;
  missedCmdCount: number;
  realtimeRatio: number;
  actuatorMetas: ActuatorMeta[];
  actuatorSnapshot: ActuatorSnapshot | null;
}

const CONTROL_DT = 0.02;
const SUBSTEPS_PER_CTRL = 10;
const TICKS_PER_KNOT = 5;
const SETTLE_TICKS = 10;
const WOOD_DENSITY = 780.0;

const MIN_PLANAR_PROJ_TO_RADIUS = 1.35;
const DROP_MIN_LOCAL_Z_M = -0.005;
const DROP_MAX_ABS_LOCAL_X_M = 0.072;
const DROP_MIN_LOCAL_Y_M = -0.015;
const DROP_MAX_LOCAL_Y_M = 0.155;

const HOLD_POSE: Record<string, number> = {
  right_thumb_roll_joint: -0.25,
  right_thumb_pitch_joint: -0.35,
  right_thumb_yaw1_joint: 0.35,
  right_thumb_yaw2_joint: -0.25,
  right_thumb_yaw3_joint: -0.20,
  'right_index-finger_roll1_joint': 0.45,
  'right_index-finger_roll2_joint': -0.45,
  'right_index-finger_roll3_joint': -0.25,
  'right_index-finger_yaw_joint': 0.0,
  'right_middle-finger_roll1_joint': 0.48,
  'right_middle-finger_roll2_joint': -0.45,
  'right_middle-finger_roll3_joint': -0.25,
  'right_middle-finger_yaw_joint': 0.0,
  'right_ring-finger_roll1_joint': 0.48,
  'right_ring-finger_roll2_joint': -0.45,
  'right_ring-finger_roll3_joint': -0.25,
  'right_ring-finger_yaw_joint': -0.02,
  'right_little-finger_roll1_joint': -0.48,
  'right_little-finger_roll2_joint': -0.45,
  'right_little-finger_roll3_joint': -0.25,
  'right_little-finger_yaw_joint': -0.10,
  'right_little-finger_pitch_joint': -0.15,
};

// Calibrated SWAP + RECENTER closed-loop heuristic parameters (`src/baoding_policy.py`)
const CL_PARAMS = {
  omega: 3.17,
  settleS: 0.40,
  rampS: 0.35,
  thRollC: -0.4978646499510504,
  thPitchC: -0.10,
  thYaw1C: -0.025120440058600424,
  thYaw2C: -0.36891742806077776,
  fR1C: [1.1285564336707459, 1.567542598571967, 1.2453168469702893, 1.6199999999999997],
  fR2C: [-0.954471105738082, -1.5199999999999996, -1.5199999999999996, -1.1096903395157889],
  fR3Ratio: 0.68,
  fYawC: [-0.02, 0.0, 0.02, -0.06],
  litPitchC: -0.3795370075166057,
  thRollA: 0.06662218496413791,
  thPitchA: 0.047549559222741296,
  thYaw1A: 0.08638595049519202,
  thYaw2A: 0.55,
  fR1A: [0.21077192763930952, -0.55, 0.55, 0.2042995606561358],
  fR2A: [0.02270950701098709, 0.5262664794197898, 0.1240009327628808, 0.55],
  fYawA: [0.3029061321897825, 0.33999999999999997, 0.14034233345688923, 0.13670790799492372],
  litPitchA: -0.07293099292073008,
  phases: [2.0839450112866125, 1.8509616274907392, 2.101940881140849, 4.716109653429296],
  yawPhaseShift: 1.785726043148574,
  guardGain: 0.22,
  kTrackSwap: 0.02925237274084796,
  recDurS: 1.55,
  kTrackRec: 1.1249459219695994,
  needFirstDeg: 164.47304939109705,
  needNextDeg: 143.35328311648743,
  minTableYM: 0.047511276967372854,
  maxPairDyM: 0.015910177719410435,
  minRightXM: 0.021,
};

const REC_POSE: Record<string, number> = {
  ...HOLD_POSE,
  right_thumb_roll_joint: -0.37988885049272414,
  right_thumb_pitch_joint: -0.9030192209993511,
  right_thumb_yaw1_joint: -0.03387089082301639,
  right_thumb_yaw2_joint: -0.8765063615449796,
  right_thumb_yaw3_joint: -0.8765063615449796 * 0.72,
  'right_index-finger_roll1_joint': 1.026591237015222,
  'right_index-finger_roll2_joint': -1.2964932710521,
  'right_index-finger_roll3_joint': -1.2964932710521 * 0.68,
  'right_index-finger_yaw_joint': -0.3213903904072228,
  'right_middle-finger_roll1_joint': 0.9700130480900239,
  'right_middle-finger_roll2_joint': -0.75,
  'right_middle-finger_roll3_joint': -0.45,
  'right_middle-finger_yaw_joint': -0.25,
  'right_ring-finger_roll1_joint': 1.0501318650058915,
  'right_ring-finger_roll2_joint': -0.70,
  'right_ring-finger_roll3_joint': -0.42,
  'right_ring-finger_yaw_joint': -0.18,
  'right_little-finger_roll1_joint': -0.26979590558181843,
  'right_little-finger_roll2_joint': -0.60,
  'right_little-finger_roll3_joint': -0.35,
  'right_little-finger_yaw_joint': -0.30082511157925396,
  'right_little-finger_pitch_joint': -0.16,
};

const CL_FNAMES = ['index', 'middle', 'ring', 'little'] as const;
const CL_RSIGN: Record<(typeof CL_FNAMES)[number], number> = {
  index: 1,
  middle: 1,
  ring: 1,
  little: -1,
};

export const BAODING_CAMERA_PRESETS: CameraPreset[] = [
  {
    id: 'oblique',
    label: 'Oblique Orbit',
    labelZh: '环绕斜视',
    pos: [0.165, -0.115, 0.325],
    target: [0.004, 0.064, 0.165],
    fov: 38,
  },
  {
    id: 'palm_top',
    label: 'Palm Top-Down',
    labelZh: '掌心俯视',
    pos: [0.004, 0.060, 0.405],
    target: [0.004, 0.064, 0.165],
    fov: 36,
  },
  {
    id: 'side_thumb',
    label: 'Thumb Profile',
    labelZh: '拇指侧视',
    pos: [0.245, 0.064, 0.245],
    target: [0.004, 0.064, 0.165],
    fov: 36,
  },
];

function computeWoodBallMassKg(radiusM: number): number {
  return (4 / 3) * Math.PI * radiusM * radiusM * radiusM * WOOD_DENSITY;
}

function defaultBallInitialPosition(
  side: 'a' | 'b',
  radiusM: number,
  palmTiltDeg: number
): [number, number, number] {
  const sepHalfX = radiusM + 0.0008;
  const localZ = 0.0125 + radiusM + 0.002;
  let lx = side === 'a' ? +sepHalfX : -sepHalfX;
  let ly = side === 'a' ? 0.06 : 0.062;
  if (side === 'a' && radiusM > 0.02) {
    const amount = Math.min(1, (radiusM - 0.02) / 0.005);
    lx = 0.0208 - 0.0018 * amount;
    ly = 0.06 - 0.025 * amount;
  }
  const rad = (palmTiltDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const ry = ly * c - localZ * s;
  const rz = ly * s + localZ * c;
  return [lx, ry, 0.14 + rz];
}

function patchBaodingXml(baseXml: string, daMm: number, dbMm: number, palmTiltDeg: number): string {
  const ra = daMm / 2000;
  const rb = dbMm / 2000;
  const ma = computeWoodBallMassKg(ra);
  const mb = computeWoodBallMassKg(rb);
  const posA = defaultBallInitialPosition('a', ra, palmTiltDeg);
  const posB = defaultBallInitialPosition('b', rb, palmTiltDeg);
  const rad = (palmTiltDeg * Math.PI) / 180;
  const qw = Math.cos(rad / 2);
  const qx = Math.sin(rad / 2);

  let xml = baseXml;
  xml = xml.replace(
    /<body name="right_palm_link" pos="[^"]+" quat="[^"]+">/,
    `<body name="right_palm_link" pos="0 0 0.14" quat="${qw.toFixed(6)} ${qx.toFixed(6)} 0 0">`
  );
  xml = xml.replace(
    /<body name="ball_a" pos="[^"]+">/,
    `<body name="ball_a" pos="${posA[0].toFixed(6)} ${posA[1].toFixed(6)} ${posA[2].toFixed(6)}">`
  );
  xml = xml.replace(
    /<body name="ball_b" pos="[^"]+">/,
    `<body name="ball_b" pos="${posB[0].toFixed(6)} ${posB[1].toFixed(6)} ${posB[2].toFixed(6)}">`
  );
  xml = xml.replace(
    /(<geom name="ball_a_geom" type="sphere" size=")[^"]+(" mass=")[^"]+(")/,
    `$1${ra.toFixed(6)}$2${ma.toFixed(6)}$3`
  );
  xml = xml.replace(
    /(<geom name="ball_b_geom" type="sphere" size=")[^"]+(" mass=")[^"]+(")/,
    `$1${rb.toFixed(6)}$2${mb.toFixed(6)}$3`
  );
  return xml;
}

function buildCubicTrajectory(plan: BaodingPlanJson): Float64Array[] {
  const joints = plan.joints;
  const start = joints.map((jn) => HOLD_POSE[jn] ?? 0);
  const controls = [start, ...plan.poses];
  const out: Float64Array[] = [];
  for (let seg = 0; seg < controls.length - 1; seg++) {
    const a = controls[seg];
    const b = controls[seg + 1];
    for (let k = 1; k <= TICKS_PER_KNOT; k++) {
      const t = k / TICKS_PER_KNOT;
      const blend = t * t * (3 - 2 * t);
      const row = new Float64Array(joints.length);
      for (let j = 0; j < joints.length; j++) {
        row[j] = a[j] + blend * (b[j] - a[j]);
      }
      out.push(row);
    }
  }
  return out;
}

export class BaodingSimEngine {
  private mujoco: MujocoModule | null = null;
  private sysid: SysIdData | null = null;
  private baseXml = '';
  private model: MjModel | null = null;
  private data: MjData | null = null;
  private friction: StribeckFriction | null = null;

  private controllerType: 'closed_loop' | 'fast_orbit' = 'closed_loop';
  private diameterA = 30;
  private diameterB = 30;
  private palmTiltDeg = 0;
  private stopAtDeg: number | null = 380;
  private planJoints: string[] = [];
  private targetsSeq: Float64Array[] = [];
  private durationS = 26.0;
  private mode: 'SETTLE' | 'SWAP' | 'RECENTER' | 'ORBIT' | 'HOLD' = 'SETTLE';

  // Closed-loop SWAP + RECENTER state machine
  private clMode: 'SWAP' | 'RECENTER' | 'HOLD' = 'SWAP';
  private clModeT0 = 0;
  private clSwaps = 0;
  private clPrevTheta: number | null = null;
  private clNetRad = 0;
  private clSwapBaseDeg = 0;

  private palmBid = -1;
  private ballABid = -1;
  private ballBBid = -1;
  private handJoints: Array<{ name: string; qadr: number; aid: number; lo: number; hi: number }> = [];
  private actByJoint = new Map<string, number>();
  private jointRange = new Map<string, [number, number]>();
  private actuatorMetas: ActuatorMeta[] = [];

  // Independent lap judge state
  private minProjDistM = 0.02;
  private prevTheta: number | null = null;
  private netAngleRad = 0;
  private dropped = false;
  private dropReason = '';

  private playing = true;
  private speed = 1.0;
  private accumSec = 0;
  private transparentFingers = false;
  private missNextCmd = false;
  private missedCmdCount = 0;
  private realtimeRatio = 1.0;

  private rafId: number | null = null;
  private lastWallMs = 0;
  private lastTelemetryMs = 0;
  private disposed = false;

  constructor(
    private readonly viewport: MujocoThreeViewport,
    private readonly onTelemetry: (t: BaodingTelemetry) => void
  ) {}

  async init(onProgress?: (pct: number, text: string) => void): Promise<void> {
    onProgress?.(8, 'Initializing MuJoCo 4.2 WASM runtime...');
    const mujoco = await getMujoco();
    this.mujoco = mujoco;

    const [sysid, baseXml] = await Promise.all([
      getSysIdData(),
      fetchTextCached('sim/scene/dex5s_baoding.xml'),
    ]);
    this.sysid = sysid;
    this.baseXml = baseXml;

    await ensureMeshesLoaded(mujoco, ['dex5s_right'], (done, total, label) => {
      const pct = 15 + Math.round((done / Math.max(1, total)) * 75);
      onProgress?.(pct, label);
    });
    if (this.disposed) return;

    onProgress?.(100, 'Ready');
  }

  async loadDiameterPair(item: BaodingCatalogItem): Promise<void> {
    if (!this.mujoco || !this.sysid) return;

    this.controllerType = item.controller ?? 'fast_orbit';
    this.diameterA = item.diameterA;
    this.diameterB = item.diameterB;
    this.palmTiltDeg = item.palmTiltDeg ?? 0;
    this.stopAtDeg = item.stopAtDeg ?? null;

    if (this.controllerType === 'fast_orbit' && item.planUrl) {
      const plan = (await fetch(item.planUrl).then((r) => r.json())) as BaodingPlanJson;
      this.planJoints = plan.joints;
      this.targetsSeq = buildCubicTrajectory(plan);
      const motionS = (SETTLE_TICKS + this.targetsSeq.length) / 50;
      this.durationS = motionS + 1.0;
    } else {
      this.planJoints = Object.keys(HOLD_POSE);
      this.targetsSeq = [];
      this.durationS = item.durationS || 26.0;
    }

    this.data?.delete();
    this.model?.delete();

    const xml = patchBaodingXml(this.baseXml, this.diameterA, this.diameterB, this.palmTiltDeg);
    const xmlPath = `${VFS_ROOT}/scene/dex5s_baoding_active.xml`;
    writeVfsFile(this.mujoco, xmlPath, xml);

    const model = this.mujoco.MjModel.mj_loadXML(xmlPath);
    const data = new this.mujoco.MjData(model);
    this.model = model;
    this.data = data;
    this.friction = new StribeckFriction(this.mujoco, model, this.sysid);

    this.indexModel(this.mujoco, model);
    this.viewport.loadModel(this.mujoco, model, 'baoding');
    this.viewport.setFingerTransparency(this.transparentFingers);
    this.viewport.setCameraPreset(BAODING_CAMERA_PRESETS[0], true);
    this.viewport.setAutoOrbit(true, [0.004, 0.064, 0.165]);

    this.resetSimulation();
    this.viewport.syncFromData(data);
    this.viewport.renderFrame(0.016);
    this.playing = true;
    this.emitTelemetry();
  }

  private indexModel(mujoco: MujocoModule, model: MjModel): void {
    const OBJ_BODY = mujoco.mjtObj.mjOBJ_BODY.value;
    const OBJ_JNT = mujoco.mjtObj.mjOBJ_JOINT.value;

    this.palmBid = mujoco.mj_name2id(model, OBJ_BODY, 'right_palm_link');
    this.ballABid = mujoco.mj_name2id(model, OBJ_BODY, 'ball_a');
    this.ballBBid = mujoco.mj_name2id(model, OBJ_BODY, 'ball_b');

    this.handJoints = [];
    this.actByJoint.clear();
    this.jointRange.clear();

    const actTrnId = model.actuator_trnid as Int32Array;
    const jntQadr = model.jnt_qposadr as Int32Array;
    const jntRange = model.jnt_range as Float64Array;

    for (let aid = 0; aid < model.nu; aid++) {
      const jid = actTrnId[aid * 2];
      const name = mujoco.mj_id2name(model, OBJ_JNT, jid);
      if (!name) continue;
      const qadr = jntQadr[jid];
      const lo = jntRange[jid * 2];
      const hi = jntRange[jid * 2 + 1];
      this.handJoints.push({ name, qadr, aid, lo, hi });
      this.actByJoint.set(name, aid);
      this.jointRange.set(name, [lo, hi]);
    }

    this.actuatorMetas = buildActuatorMetas(mujoco, model);
    const avgR = (this.diameterA + this.diameterB) / 4000;
    this.minProjDistM = MIN_PLANAR_PROJ_TO_RADIUS * avgR;
  }

  private resetSimulation(): void {
    if (!this.mujoco || !this.model || !this.data) return;
    this.mujoco.mj_resetData(this.model, this.data);
    const qpos = this.data.qpos as Float64Array;
    const ctrl = this.data.ctrl as Float64Array;
    for (const j of this.handJoints) {
      const v = Math.max(j.lo, Math.min(j.hi, HOLD_POSE[j.name] ?? 0));
      qpos[j.qadr] = v;
      ctrl[j.aid] = v;
    }
    this.mujoco.mj_forward(this.model, this.data);

    this.prevTheta = null;
    this.netAngleRad = 0;
    this.dropped = false;
    this.dropReason = '';
    this.mode = 'SETTLE';
    this.accumSec = 0;
    this.missNextCmd = false;
    this.missedCmdCount = 0;

    this.clMode = 'SWAP';
    this.clModeT0 = 0;
    this.clSwaps = 0;
    this.clPrevTheta = null;
    this.clNetRad = 0;
    this.clSwapBaseDeg = 0;
  }

  replay(): void {
    this.resetSimulation();
    this.playing = true;
    this.emitTelemetry();
  }

  setPlaying(playing: boolean): void {
    this.playing = playing;
    this.emitTelemetry();
  }

  setSpeed(speed: number): void {
    this.speed = Math.max(0.25, Math.min(2.0, speed));
  }

  toggleAutoOrbit(): void {
    this.viewport.setAutoOrbit(!this.viewport.isAutoOrbit, [0.004, 0.064, 0.165]);
    this.emitTelemetry();
  }

  toggleTransparency(): void {
    this.transparentFingers = !this.transparentFingers;
    this.viewport.setFingerTransparency(this.transparentFingers);
    this.emitTelemetry();
  }

  injectLatencyDrop(): void {
    this.missNextCmd = true;
    this.missedCmdCount++;
    this.emitTelemetry();
  }

  setCameraPreset(presetId: string): void {
    const preset = BAODING_CAMERA_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    this.viewport.setCameraPreset(preset);
    this.emitTelemetry();
  }

  startLoop(): void {
    if (this.rafId !== null) return;
    this.lastWallMs = performance.now();
    const tick = (nowMs: number) => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(tick);

      const dtWall = Math.min(0.05, Math.max(0.001, (nowMs - this.lastWallMs) / 1000));
      this.lastWallMs = nowMs;

      if (this.playing && this.model && this.data && this.mujoco) {
        const t0 = performance.now();
        this.accumSec += dtWall * this.speed;
        let ticks = 0;
        const maxTicks = 3;
        while (this.accumSec >= CONTROL_DT && ticks < maxTicks) {
          this.stepControlTick();
          this.accumSec -= CONTROL_DT;
          ticks++;
        }
        if (this.accumSec > CONTROL_DT * 3) this.accumSec = 0;
        if (ticks > 0) {
          const simMs = ticks * CONTROL_DT * 1000;
          const compMs = Math.max(0.1, performance.now() - t0);
          const ratio = Math.min(1.0, simMs / Math.max(simMs, compMs));
          this.realtimeRatio = this.realtimeRatio * 0.85 + ratio * 0.15;
        }
        this.viewport.syncFromData(this.data);
      }

      this.viewport.renderFrame(this.playing ? dtWall : 0);

      if (nowMs - this.lastTelemetryMs >= 50) {
        this.lastTelemetryMs = nowMs;
        this.emitTelemetry();
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private getPalmLocalBalls(data: MjData): [[number, number, number], [number, number, number]] {
    const xpos = data.xpos as Float64Array;
    const xmat = data.xmat as Float64Array;
    const p0 = this.palmBid * 3;
    const r0 = this.palmBid * 9;
    const a0 = this.ballABid * 3;
    const b0 = this.ballBBid * 3;

    const dax = xpos[a0] - xpos[p0];
    const day = xpos[a0 + 1] - xpos[p0 + 1];
    const daz = xpos[a0 + 2] - xpos[p0 + 2];

    const dbx = xpos[b0] - xpos[p0];
    const dby = xpos[b0 + 1] - xpos[p0 + 1];
    const dbz = xpos[b0 + 2] - xpos[p0 + 2];

    return [
      [
        xmat[r0] * dax + xmat[r0 + 3] * day + xmat[r0 + 6] * daz,
        xmat[r0 + 1] * dax + xmat[r0 + 4] * day + xmat[r0 + 7] * daz,
        xmat[r0 + 2] * dax + xmat[r0 + 5] * day + xmat[r0 + 8] * daz,
      ],
      [
        xmat[r0] * dbx + xmat[r0 + 3] * dby + xmat[r0 + 6] * dbz,
        xmat[r0 + 1] * dbx + xmat[r0 + 4] * dby + xmat[r0 + 7] * dbz,
        xmat[r0 + 2] * dbx + xmat[r0 + 5] * dby + xmat[r0 + 8] * dbz,
      ],
    ];
  }

  private computeClosedLoopTargets(data: MjData): Record<string, number> {
    const t = Math.round(data.time * 50) * 0.02;
    const [[xa, ya], [xb, yb]] = this.getPalmLocalBalls(data);
    const dx = xa - xb;
    const dy = ya - yb;

    if (Math.hypot(dx, dy) < this.minProjDistM) {
      this.clPrevTheta = null;
    } else {
      const th = Math.atan2(dy, dx);
      if (this.clPrevTheta !== null) {
        this.clNetRad += Math.atan2(Math.sin(th - this.clPrevTheta), Math.cos(th - this.clPrevTheta));
      }
      this.clPrevTheta = th;
    }
    const polDeg = (this.clNetRad * 180) / Math.PI;

    if (this.clMode === 'HOLD') {
      this.mode = 'HOLD';
      return { ...HOLD_POSE };
    }
    if (this.stopAtDeg !== null && polDeg >= this.stopAtDeg) {
      this.clMode = 'HOLD';
      this.mode = 'HOLD';
      return { ...HOLD_POSE };
    }

    let qDes: Record<string, number>;
    let kt: number;

    if (this.clMode === 'SWAP') {
      const tLoc = t - this.clModeT0 + (this.clModeT0 === 0 ? 0 : CL_PARAMS.settleS + CL_PARAMS.rampS);
      if (tLoc < CL_PARAMS.settleS) {
        this.mode = 'SETTLE';
        qDes = { ...HOLD_POSE };
      } else {
        this.mode = 'SWAP';
        const u = Math.min(1, (tLoc - CL_PARAMS.settleS) / CL_PARAMS.rampS);
        const ph = CL_PARAMS.omega * (tLoc - CL_PARAMS.settleS);
        const raw: Record<string, number> = { ...HOLD_POSE };
        raw.right_thumb_roll_joint = CL_PARAMS.thRollC + CL_PARAMS.thRollA * Math.sin(ph);
        raw.right_thumb_pitch_joint =
          CL_PARAMS.thPitchC + CL_PARAMS.thPitchA * Math.sin(ph + CL_PARAMS.yawPhaseShift);
        raw.right_thumb_yaw1_joint = CL_PARAMS.thYaw1C + CL_PARAMS.thYaw1A * Math.cos(ph);
        raw.right_thumb_yaw2_joint = CL_PARAMS.thYaw2C + CL_PARAMS.thYaw2A * Math.sin(ph);
        raw.right_thumb_yaw3_joint = raw.right_thumb_yaw2_joint * 0.72;

        for (let i = 0; i < 4; i++) {
          const fn = CL_FNAMES[i];
          const sr = CL_RSIGN[fn];
          const s = Math.sin(ph - CL_PARAMS.phases[i]);
          const sw = Math.sin(ph - CL_PARAMS.phases[i] + CL_PARAMS.yawPhaseShift);
          raw[`right_${fn}-finger_roll1_joint`] = sr * (CL_PARAMS.fR1C[i] + CL_PARAMS.fR1A[i] * s);
          raw[`right_${fn}-finger_roll2_joint`] = CL_PARAMS.fR2C[i] - CL_PARAMS.fR2A[i] * s;
          raw[`right_${fn}-finger_roll3_joint`] = raw[`right_${fn}-finger_roll2_joint`] * CL_PARAMS.fR3Ratio;
          raw[`right_${fn}-finger_yaw_joint`] = CL_PARAMS.fYawC[i] + CL_PARAMS.fYawA[i] * sw;
        }
        raw['right_little-finger_pitch_joint'] =
          CL_PARAMS.litPitchC + CL_PARAMS.litPitchA * Math.sin(ph - CL_PARAMS.phases[3]);

        // Edge-containment closed-loop guard
        const maxX = Math.max(xa, xb);
        const minX = Math.min(xa, xb);
        const maxY = Math.max(ya, yb);
        if (maxX > 0.028) {
          const e = Math.min(1, (maxX - 0.028) / 0.022);
          raw.right_thumb_pitch_joint -= CL_PARAMS.guardGain * e;
          raw.right_thumb_yaw1_joint -= CL_PARAMS.guardGain * 0.5 * e;
        }
        if (minX < -0.028) {
          const e = Math.min(1, (-0.028 - minX) / 0.022);
          raw['right_little-finger_roll1_joint'] -= CL_PARAMS.guardGain * e;
          raw['right_little-finger_pitch_joint'] -= CL_PARAMS.guardGain * 0.5 * e;
        }
        if (maxY > 0.078) {
          const e = Math.min(1, (maxY - 0.078) / 0.025);
          for (const fn of CL_FNAMES) {
            raw[`right_${fn}-finger_roll1_joint`] += CL_RSIGN[fn] * CL_PARAMS.guardGain * e;
          }
        }

        qDes = {};
        for (const k of Object.keys(HOLD_POSE)) {
          qDes[k] = HOLD_POSE[k] + u * (raw[k] - HOLD_POSE[k]);
        }
      }
      kt = CL_PARAMS.kTrackSwap;
      const need = this.clSwaps === 0 ? CL_PARAMS.needFirstDeg : CL_PARAMS.needNextDeg;
      if (
        polDeg - this.clSwapBaseDeg >= need &&
        Math.min(ya, yb) > CL_PARAMS.minTableYM &&
        Math.abs(ya - yb) < CL_PARAMS.maxPairDyM &&
        Math.max(xa, xb) > CL_PARAMS.minRightXM
      ) {
        this.clMode = 'RECENTER';
        this.clModeT0 = t;
      }
    } else {
      this.mode = 'RECENTER';
      qDes = REC_POSE;
      kt = CL_PARAMS.kTrackRec;
      const maxRx = this.clSwaps === 0 ? 0.017 : 0.0145;
      if ((Math.min(xa, xb) <= -0.0125 && Math.max(xa, xb) <= maxRx) || t - this.clModeT0 >= CL_PARAMS.recDurS) {
        this.clMode = 'SWAP';
        this.clModeT0 = t;
        this.clSwapBaseDeg = polDeg;
        this.clSwaps++;
      }
    }

    const qpos = data.qpos as Float64Array;
    const out: Record<string, number> = {};
    for (const j of this.handJoints) {
      const qd = qDes[j.name] ?? HOLD_POSE[j.name] ?? 0;
      out[j.name] = qd + kt * (qd - qpos[j.qadr]);
    }
    return out;
  }

  private stepControlTick(): void {
    const mujoco = this.mujoco!;
    const model = this.model!;
    const data = this.data!;
    const ctrl = data.ctrl as Float64Array;

    if (!this.missNextCmd) {
      if (this.controllerType === 'closed_loop') {
        const targets = this.computeClosedLoopTargets(data);
        for (const j of this.handJoints) {
          const val = targets[j.name] ?? HOLD_POSE[j.name] ?? 0;
          ctrl[j.aid] = Math.max(j.lo, Math.min(j.hi, val));
        }
      } else {
        const idx = Math.round(data.time * 50) - SETTLE_TICKS;
        if (idx < 0) {
          this.mode = 'SETTLE';
          for (const j of this.handJoints) {
            ctrl[j.aid] = Math.max(j.lo, Math.min(j.hi, HOLD_POSE[j.name] ?? 0));
          }
        } else if (idx >= this.targetsSeq.length) {
          this.mode = 'HOLD';
          const last = this.targetsSeq[this.targetsSeq.length - 1];
          if (last) {
            for (let i = 0; i < this.planJoints.length; i++) {
              const jn = this.planJoints[i];
              const aid = this.actByJoint.get(jn);
              const rng = this.jointRange.get(jn);
              if (aid !== undefined && rng) {
                ctrl[aid] = Math.max(rng[0], Math.min(rng[1], last[i]));
              }
            }
          }
        } else {
          this.mode = 'ORBIT';
          const row = this.targetsSeq[idx];
          for (let i = 0; i < this.planJoints.length; i++) {
            const jn = this.planJoints[i];
            const aid = this.actByJoint.get(jn);
            const rng = this.jointRange.get(jn);
            if (aid !== undefined && rng) {
              ctrl[aid] = Math.max(rng[0], Math.min(rng[1], row[i]));
            }
          }
        }
      }
    } else {
      this.missNextCmd = false;
    }

    for (let s = 0; s < SUBSTEPS_PER_CTRL; s++) {
      this.friction?.stepUpdate(model, data);
      mujoco.mj_step(model, data);
      this.observeSubstep(data);
    }

    if (!this.dropped && data.time > this.durationS + 3.0) {
      this.resetSimulation();
    }
  }

  private observeSubstep(data: MjData): void {
    const [[laX, laY, laZ], [lbX, lbY, lbZ]] = this.getPalmLocalBalls(data);

    if (!this.dropped) {
      const checkBall = (name: string, x: number, y: number, z: number) => {
        if (z < DROP_MIN_LOCAL_Z_M) {
          this.dropped = true;
          this.dropReason = `${name} fell below palm (z=${(z * 1000).toFixed(1)}mm)`;
        } else if (Math.abs(x) > DROP_MAX_ABS_LOCAL_X_M) {
          this.dropped = true;
          this.dropReason = `${name} rolled off side edge (x=${(x * 1000).toFixed(1)}mm)`;
        } else if (y < DROP_MIN_LOCAL_Y_M || y > DROP_MAX_LOCAL_Y_M) {
          this.dropped = true;
          this.dropReason = `${name} rolled off palm bounds (y=${(y * 1000).toFixed(1)}mm)`;
        }
      };
      checkBall('Ball A', laX, laY, laZ);
      if (!this.dropped) checkBall('Ball B', lbX, lbY, lbZ);
    }

    if (this.dropped) return;

    const dx = laX - lbX;
    const dy = laY - lbY;
    const dxy = Math.hypot(dx, dy);
    if (dxy < this.minProjDistM) {
      this.prevTheta = null;
      return;
    }

    const theta = Math.atan2(dy, dx);
    if (this.prevTheta !== null) {
      this.netAngleRad += Math.atan2(Math.sin(theta - this.prevTheta), Math.cos(theta - this.prevTheta));
    }
    this.prevTheta = theta;
  }

  private emitTelemetry(): void {
    const netDeg = (this.netAngleRad * 180) / Math.PI;
    const completedLaps = Math.max(0, Math.floor(netDeg / 360));
    this.onTelemetry({
      simTimeS: this.data?.time ?? 0,
      durationS: this.durationS,
      playing: this.playing,
      diameterA: this.diameterA,
      diameterB: this.diameterB,
      massAG: computeWoodBallMassKg(this.diameterA / 2000) * 1000,
      massBG: computeWoodBallMassKg(this.diameterB / 2000) * 1000,
      netAngleDeg: netDeg,
      completedLaps,
      mode: this.mode,
      controllerType: this.controllerType,
      dropped: this.dropped,
      dropReason: this.dropReason,
      autoOrbit: this.viewport.isAutoOrbit,
      transparentFingers: this.transparentFingers,
      missedCmdCount: this.missedCmdCount,
      realtimeRatio: this.realtimeRatio,
      actuatorMetas: this.actuatorMetas,
      actuatorSnapshot:
        this.data && this.actuatorMetas.length > 0
          ? sampleActuatorSnapshot(this.data, this.actuatorMetas)
          : null,
    });
  }

  dispose(): void {
    this.disposed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.data?.delete();
    this.model?.delete();
    this.data = null;
    this.model = null;
  }
}
