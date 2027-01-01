import type { MjData, MjModel } from '@mujoco/mujoco';
import {
  VFS_ROOT,
  ensureMeshesLoaded,
  fetchTextCached,
  getMujoco,
  getSysIdData,
  writeVfsFile,
  type MujocoModule,
} from '../mujoco/runtime';
import {
  buildActuatorMetas,
  sampleActuatorSnapshot,
  type ActuatorMeta,
  type ActuatorSnapshot,
} from '../mujoco/actuatorTelemetry';
import { StribeckFriction } from '../mujoco/stribeck';
import type { CameraPreset, MujocoThreeViewport } from '../mujoco/threeScene';
import type { PhysicalPianoAudio } from '../audio/pianoAudio';
import {
  CONTROL_DT,
  FROZEN_IDLE_JOINTS,
  FROZEN_LEFT_IDLE_JOINTS,
  INITIAL_LEFT_WRIST,
  INITIAL_WRIST,
  KEY_METAS,
  LEFT_ORIGIN_X_M,
  MIDI_MIN,
  NUM_KEYS,
  PEDAL_ENGAGE_RAD,
  PEDAL_MAX_RAD,
  PEDAL_RELEASE_RAD,
  PRESS_ANGLE_RAD,
  RELEASE_ANGLE_RAD,
  SUBSTEPS_PER_CTRL,
  omegaToMidiVelocity,
} from './constants';
import {
  ClosedLoopPianistController,
  type PianoObservation,
  type SerializedPianistPlan,
} from './policy';
import { buildInteractiveKeyPlan, compileMidiInBrowser, type IkTableData } from './browserPlanner';
import { parseStandardMidi } from './midiParser';
import {
  RapidMotionController,
  type SerializedJudgeNote,
  type SerializedRapidMotionPlan,
} from './rapidPolicy';

export interface PianoSectionMarker {
  label: string;
  timeS: number;
}

export interface PianoCatalogItem {
  id: string;
  title: string;
  titleZh: string;
  composer: string;
  category: string;
  badge: string;
  noteCount: number;
  rawMidiNoteCount?: number;
  durationS: number;
  hands: ('left' | 'right')[];
  hasPedal: boolean;
  planUrl?: string;
  midiUrl?: string;
  zeroShot?: boolean;
  sections?: PianoSectionMarker[];
}

export type PianoPieceMode = 'repertoire' | 'zero_shot' | 'custom_midi' | 'interactive';

export interface PianoTelemetry {
  simTimeS: number;
  durationS: number;
  playing: boolean;
  pieceTitle: string;
  pieceMode: PianoPieceMode;
  struckNotesCount: number;
  targetNotesCount: number;
  rawMidiNoteCount: number;
  hasActionJudge: boolean;
  matchedHitsCount: number;
  dueTargetsCount: number;
  falseStrikesCount: number;
  meanOnsetErrorMs: number | null;
  activeKeys: number[]; // MIDI numbers currently physically depressed
  pedalEngaged: boolean;
  rightWristMm: [number, number, number];
  leftWristMm: [number, number, number];
  realtimeRatio: number;
  stribeckJoints: number;
  activeCameraId: string;
  actuatorMetas: ActuatorMeta[];
  actuatorSnapshot: ActuatorSnapshot | null;
}

const JUDGE_ONSET_WINDOW_S = 0.18;

export const PIANO_CAMERA_PRESETS: CameraPreset[] = [
  {
    id: 'finger_side',
    label: 'Finger Profile',
    labelZh: '侧向观指',
    pos: [0.87, 0.08, 0.80],
    target: [0.06, 0.20, 0.04],
    fov: 43,
  },
  {
    id: 'hand_closeup',
    label: 'Finger Close-Up',
    labelZh: '指尖特写',
    pos: [0.50, 0.08, 0.34],
    target: [0.04, 0.14, 0.03],
    fov: 37,
  },
  {
    id: 'overview',
    label: 'Side-Front Overview',
    labelZh: '前侧斜视',
    pos: [0.58, -0.34, 0.48],
    target: [0.05, 0.12, 0.03],
    fov: 41,
  },
  {
    id: 'top_view',
    label: 'Top Down',
    labelZh: '正上方俯视',
    pos: [0.05, 0.18, 1.12],
    target: [0.05, 0.18, 0.02],
    fov: 45,
  },
];

export class PianoSimEngine {
  private mujoco: MujocoModule | null = null;
  private model: MjModel | null = null;
  private data: MjData | null = null;
  private friction: StribeckFriction | null = null;
  private ikTable: IkTableData | null = null;
  private controller: ClosedLoopPianistController | RapidMotionController | null = null;

  private jointQadr = new Map<string, number>();
  private jointDadr = new Map<string, number>();
  private actByJoint = new Map<string, number>();
  private actLo = new Float64Array(0);
  private actHi = new Float64Array(0);
  private keyQadr = new Int32Array(NUM_KEYS);
  private keyDadr = new Int32Array(NUM_KEYS);
  private pedalQadr = -1;
  private pedalActId = -1;
  private actuatorMetas: ActuatorMeta[] = [];

  private keyPressed = new Uint8Array(NUM_KEYS);
  private keyQposBuf = new Float64Array(NUM_KEYS);
  private pedalEngaged = false;
  private struckNotesCount = 0;

  private seekOriginS = 0;
  private rawMidiNoteCount = 0;
  private judgeTargets: SerializedJudgeNote[] = [];
  private judgeTargetsByPitch = new Map<number, SerializedJudgeNote[]>();
  private matchedActionIds = new Set<number>();
  private matchedAbsErrSumS = 0;
  private falseStrikesCount = 0;

  private playing = true;
  private speed = 1.0;
  private accumSec = 0;
  private pieceTitle = 'Chiquitita · ABBA';
  private pieceMode: PianoPieceMode = 'repertoire';
  private activeCameraId = PIANO_CAMERA_PRESETS[0].id;
  private realtimeRatio = 1.0;

  private rafId: number | null = null;
  private lastWallMs = 0;
  private lastTelemetryMs = 0;
  private disposed = false;

  constructor(
    private readonly viewport: MujocoThreeViewport,
    private readonly audio: PhysicalPianoAudio,
    private readonly onTelemetry: (t: PianoTelemetry) => void
  ) {}

  async init(onProgress?: (pct: number, text: string) => void): Promise<void> {
    onProgress?.(5, 'Initializing MuJoCo 4.2 WASM runtime...');
    // Pre-fetch Yamaha C5 Salamander Grand Piano samples (~1.96 MB) in parallel
    void this.audio.preloadSamples();
    const mujoco = await getMujoco();
    this.mujoco = mujoco;

    const [sysid, pianoXml, ikTable] = await Promise.all([
      getSysIdData(),
      fetchTextCached('sim/scene/dex5s_piano_88.xml'),
      fetch('sim/piano/ik_table.json').then((r) => r.json() as Promise<IkTableData>),
    ]);
    this.ikTable = ikTable;

    await ensureMeshesLoaded(mujoco, ['dex5s_right', 'dex5s_left'], (done, total, label) => {
      const pct = 12 + Math.round((done / Math.max(1, total)) * 68);
      onProgress?.(pct, label);
    });
    if (this.disposed) return;

    onProgress?.(84, 'Compiling 88-key bimanual Dex5-S MJCF model...');
    const xmlPath = `${VFS_ROOT}/scene/dex5s_piano_88.xml`;
    writeVfsFile(mujoco, xmlPath, pianoXml);

    const model = mujoco.MjModel.mj_loadXML(xmlPath);
    const data = new mujoco.MjData(model);
    this.model = model;
    this.data = data;
    this.friction = new StribeckFriction(mujoco, model, sysid);

    this.indexModelAddresses(mujoco, model);

    onProgress?.(94, 'Building Three.js concert piano scene...');
    this.viewport.loadModel(mujoco, model, 'piano');
    this.viewport.setCameraPreset(PIANO_CAMERA_PRESETS[0], true);

    this.resetSimulationState(0);
    this.viewport.syncFromData(data);
    this.viewport.renderFrame(0.016);
    onProgress?.(100, 'Ready');
  }

  private indexModelAddresses(mujoco: MujocoModule, model: MjModel): void {
    this.jointQadr.clear();
    this.jointDadr.clear();
    this.actByJoint.clear();
    this.actLo = new Float64Array(model.nu);
    this.actHi = new Float64Array(model.nu);

    const OBJ_JNT = mujoco.mjtObj.mjOBJ_JOINT.value;
    const jntQadr = model.jnt_qposadr as Int32Array;
    const jntDadr = model.jnt_dofadr as Int32Array;
    const actTrnId = model.actuator_trnid as Int32Array;
    const ctrlRange = model.actuator_ctrlrange as Float64Array;

    for (let j = 0; j < model.njnt; j++) {
      const name = mujoco.mj_id2name(model, OBJ_JNT, j);
      if (!name) continue;
      this.jointQadr.set(name, jntQadr[j]);
      this.jointDadr.set(name, jntDadr[j]);
    }

    for (let a = 0; a < model.nu; a++) {
      const jid = actTrnId[a * 2];
      const jname = mujoco.mj_id2name(model, OBJ_JNT, jid);
      if (jname) this.actByJoint.set(jname, a);
      this.actLo[a] = ctrlRange[a * 2];
      this.actHi[a] = ctrlRange[a * 2 + 1];
    }

    for (let i = 0; i < NUM_KEYS; i++) {
      const jn = `joint_${KEY_METAS[i].name}`;
      this.keyQadr[i] = this.jointQadr.get(jn) ?? -1;
      this.keyDadr[i] = this.jointDadr.get(jn) ?? -1;
    }

    this.pedalQadr = this.jointQadr.get('sustain_pedal') ?? -1;
    this.pedalActId = this.actByJoint.get('sustain_pedal') ?? -1;
    this.actuatorMetas = buildActuatorMetas(mujoco, model);
  }

  private rebuildActionJudgeIndex(): void {
    this.judgeTargets = [];
    this.judgeTargetsByPitch.clear();
    const plan = this.controller?.plan;
    if (!plan) return;

    if ('actions' in plan) {
      this.judgeTargets = plan.actions.map((a) => ({
        id: a.noteId,
        pitch: a.pitch,
        startS: a.targetStartS,
        endS: a.targetEndS,
      }));
    } else if (plan.notes && plan.notes.length > 0) {
      this.judgeTargets = plan.notes;
    }

    for (const n of this.judgeTargets) {
      let arr = this.judgeTargetsByPitch.get(n.pitch);
      if (!arr) {
        arr = [];
        this.judgeTargetsByPitch.set(n.pitch, arr);
      }
      arr.push(n);
    }
    for (const arr of this.judgeTargetsByPitch.values()) {
      arr.sort((x, y) => x.startS - y.startS);
    }
  }

  private resetSimulationState(startTimeS = 0): void {
    if (!this.mujoco || !this.model || !this.data) return;
    this.mujoco.mj_resetData(this.model, this.data);
    this.audio.allNotesOff();

    const durS = this.controller?.plan.durationS ?? 0;
    const clampedT = durS > 0 ? Math.max(0, Math.min(startTimeS, durS)) : 0;
    this.data.time = clampedT;

    const qpos = this.data.qpos as Float64Array;
    const ctrl = this.data.ctrl as Float64Array;

    const setJ = (name: string, val: number) => {
      const qa = this.jointQadr.get(name);
      if (qa !== undefined) qpos[qa] = val;
      const aid = this.actByJoint.get(name);
      if (aid !== undefined) ctrl[aid] = val;
    };

    setJ('wrist_x', INITIAL_WRIST[0]);
    setJ('wrist_y', INITIAL_WRIST[1]);
    setJ('wrist_z', INITIAL_WRIST[2]);
    setJ('left_wrist_x', INITIAL_LEFT_WRIST[0]);
    setJ('left_wrist_y', INITIAL_LEFT_WRIST[1]);
    setJ('left_wrist_z', INITIAL_LEFT_WRIST[2]);

    for (const [k, v] of Object.entries(FROZEN_IDLE_JOINTS)) setJ(k, v);
    for (const [k, v] of Object.entries(FROZEN_LEFT_IDLE_JOINTS)) setJ(k, v);
    if (this.pedalActId >= 0) ctrl[this.pedalActId] = 0;

    this.controller?.resetRuntimeState();
    this.mujoco.mj_forward(this.model, this.data);

    // When jumping to a mid-song timestamp, pre-align wrist rails at `clampedT` while keeping fingers lifted above keys
    if (this.controller && clampedT > 0.01) {
      if (this.controller instanceof RapidMotionController) {
        const rp = this.controller.plan;
        const k = Math.max(0, Math.min(rp.rightRail.length - 1, Math.round(clampedT / CONTROL_DT)));
        const rg = rp.rightRail[k];
        const lg = rp.leftRail[k];
        setJ('wrist_x', Math.max(-0.638, Math.min(0.718, rg[0])));
        setJ('wrist_y', Math.max(-0.098, Math.min(0.178, rg[1])));
        setJ('wrist_z', Math.max(0.022, Math.min(0.078, rg[2])));
        setJ('left_wrist_x', Math.max(-0.358, Math.min(0.998, lg[0] - LEFT_ORIGIN_X_M)));
        setJ('left_wrist_y', Math.max(-0.098, Math.min(0.178, lg[1])));
        setJ('left_wrist_z', Math.max(0.022, Math.min(0.078, lg[2])));
        const initObs = this.buildObservation();
        const initTargets = this.controller.step(clampedT, initObs);
        for (const [jn, v] of Object.entries(initTargets.joints)) setJ(jn, v);
        for (const [jn, v] of Object.entries(initTargets.leftJoints)) setJ(jn, v);
      } else {
        const initObs = this.buildObservation();
        const initTargets = this.controller.step(clampedT, initObs);
        setJ('wrist_x', Math.max(-0.638, Math.min(0.718, initTargets.wrist[0])));
        setJ('wrist_y', Math.max(-0.098, Math.min(0.178, initTargets.wrist[1])));
        setJ('wrist_z', Math.max(0.016, Math.min(0.078, initTargets.wrist[2])));
        setJ('left_wrist_x', Math.max(-0.358, Math.min(0.998, initTargets.leftWrist[0])));
        setJ('left_wrist_y', Math.max(-0.098, Math.min(0.178, initTargets.leftWrist[1])));
        setJ('left_wrist_z', Math.max(0.016, Math.min(0.078, initTargets.leftWrist[2])));
      }
      this.controller.resetRuntimeState();
      this.mujoco.mj_forward(this.model, this.data);
    }

    for (let i = 0; i < NUM_KEYS; i++) {
      if (this.keyPressed[i]) {
        this.viewport.setKeyHighlight(MIDI_MIN + i, false);
      }
      this.keyPressed[i] = 0;
    }
    this.pedalEngaged = false;
    this.viewport.setPedalHighlight(false);
    this.struckNotesCount = 0;
    this.seekOriginS = clampedT;
    this.matchedActionIds.clear();
    this.matchedAbsErrSumS = 0;
    this.falseStrikesCount = 0;
    this.accumSec = 0;
    this.viewport.syncFromData(this.data);
  }

  async loadCatalogPiece(item: PianoCatalogItem): Promise<void> {
    if (!this.ikTable) return;
    if (item.midiUrl && (!item.planUrl || item.zeroShot)) {
      const resp = await fetch(item.midiUrl);
      if (!resp.ok) {
        throw new Error(`Failed to fetch MIDI ${item.midiUrl} (${resp.status})`);
      }
      const buffer = await resp.arrayBuffer();
      const score = parseStandardMidi(buffer, 0.8);
      const plan = compileMidiInBrowser(score, this.ikTable);
      this.controller = new RapidMotionController(plan);
      this.rawMidiNoteCount = score.notes.length;
      this.pieceMode = 'zero_shot';
    } else if (item.planUrl) {
      const plan = (await fetch(item.planUrl).then((r) => r.json())) as
        | SerializedPianistPlan
        | SerializedRapidMotionPlan;
      this.controller =
        plan.kind === 'rapid_motion'
          ? new RapidMotionController(plan)
          : new ClosedLoopPianistController(plan, this.ikTable.safeBounds);
      this.rawMidiNoteCount =
        item.rawMidiNoteCount ?? ('actions' in plan ? plan.actions.length : plan.meta.noteCount);
      this.pieceMode = 'repertoire';
    } else {
      throw new Error(`Catalog piece ${item.id} has neither midiUrl nor planUrl`);
    }

    this.rebuildActionJudgeIndex();
    this.pieceTitle = `${item.titleZh} · ${item.title}`;
    this.resetSimulationState(0);
    this.playing = true;
    this.emitTelemetry(true);
  }

  loadCustomMidi(fileName: string, buffer: ArrayBuffer): { noteCount: number; durationS: number } {
    if (!this.ikTable) throw new Error('IK table not ready');
    const score = parseStandardMidi(buffer, 0.8);
    const plan = compileMidiInBrowser(score, this.ikTable);
    this.controller = new RapidMotionController(plan);
    this.rawMidiNoteCount = score.notes.length;
    this.rebuildActionJudgeIndex();
    this.pieceTitle = fileName.replace(/\.(mid|midi)$/i, '');
    this.pieceMode = 'custom_midi';
    this.resetSimulationState(0);
    this.playing = true;
    this.emitTelemetry(true);
    return { noteCount: plan.meta.noteCount, durationS: plan.durationS };
  }

  strikeInteractiveKey(midi: number): void {
    if (!this.ikTable || !this.data) return;
    this.audio.unlock();
    const nowS = this.data.time;
    const plan = buildInteractiveKeyPlan(midi, nowS, this.ikTable);
    if (!plan) return;
    this.controller = new ClosedLoopPianistController(plan, this.ikTable.safeBounds);
    this.rawMidiNoteCount = 1;
    this.rebuildActionJudgeIndex();
    this.pieceMode = 'interactive';
    this.pieceTitle = `Interactive Play · 实时击键 (${KEY_METAS[midi - MIDI_MIN]?.displayName ?? midi})`;
    this.playing = true;
    this.emitTelemetry(true);
  }

  seekTo(timeS: number): void {
    if (!this.controller) return;
    this.audio.unlock();
    this.resetSimulationState(timeS);
    this.playing = true;
    this.emitTelemetry(true);
  }

  setPlaying(playing: boolean): void {
    this.playing = playing;
    if (!playing) {
      this.audio.allNotesOff();
    } else {
      this.audio.unlock();
    }
    this.emitTelemetry(true);
  }

  restart(): void {
    this.audio.unlock();
    this.resetSimulationState(0);
    this.playing = true;
    this.emitTelemetry(true);
  }

  setSpeed(speed: number): void {
    this.speed = Math.max(0.25, Math.min(2.0, speed));
  }

  setCameraPreset(presetId: string): void {
    const preset = PIANO_CAMERA_PRESETS.find((p) => p.id === presetId);
    if (preset) {
      this.activeCameraId = preset.id;
      this.viewport.setCameraPreset(preset);
      this.emitTelemetry(true);
    }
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
        // Cap sub-ticks per frame so low-end CPUs stay responsive
        let ticks = 0;
        const maxTicks = 3;
        while (this.accumSec >= CONTROL_DT && ticks < maxTicks) {
          this.stepControlTick();
          this.accumSec -= CONTROL_DT;
          ticks++;
        }
        if (this.accumSec > CONTROL_DT * 3) {
          this.accumSec = 0;
        }
        if (ticks > 0) {
          const simMs = ticks * CONTROL_DT * 1000;
          const compMs = Math.max(0.1, performance.now() - t0);
          const ratio = Math.min(1.0, simMs / Math.max(simMs, compMs));
          this.realtimeRatio = this.realtimeRatio * 0.85 + ratio * 0.15;
        }
        this.viewport.syncFromData(this.data);
      }

      this.viewport.renderFrame(dtWall);
      if (nowMs - this.lastTelemetryMs >= 50) {
        this.lastTelemetryMs = nowMs;
        this.emitTelemetry(false);
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private buildObservation(): PianoObservation {
    const data = this.data!;
    const qpos = data.qpos as Float64Array;
    const qvel = data.qvel as Float64Array;

    const rHand: Record<string, number> = {};
    for (const jn of Object.keys(FROZEN_IDLE_JOINTS)) {
      const qa = this.jointQadr.get(jn);
      if (qa !== undefined) rHand[jn] = qpos[qa];
    }
    const lHand: Record<string, number> = {};
    for (const jn of Object.keys(FROZEN_LEFT_IDLE_JOINTS)) {
      const qa = this.jointQadr.get(jn);
      if (qa !== undefined) lHand[jn] = qpos[qa];
    }
    for (let i = 0; i < NUM_KEYS; i++) {
      const qa = this.keyQadr[i];
      this.keyQposBuf[i] = qa >= 0 ? qpos[qa] : 0;
    }

    const rwx = this.jointQadr.get('wrist_x')!;
    const rwy = this.jointQadr.get('wrist_y')!;
    const rwz = this.jointQadr.get('wrist_z')!;
    const rwvx = this.jointDadr.get('wrist_x')!;
    const rwvy = this.jointDadr.get('wrist_y')!;
    const rwvz = this.jointDadr.get('wrist_z')!;

    const lwx = this.jointQadr.get('left_wrist_x')!;
    const lwy = this.jointQadr.get('left_wrist_y')!;
    const lwz = this.jointQadr.get('left_wrist_z')!;
    const lwvx = this.jointDadr.get('left_wrist_x')!;
    const lwvy = this.jointDadr.get('left_wrist_y')!;
    const lwvz = this.jointDadr.get('left_wrist_z')!;

    return {
      t: data.time,
      wristQpos: [qpos[rwx], qpos[rwy], qpos[rwz]],
      wristQvel: [qvel[rwvx], qvel[rwvy], qvel[rwvz]],
      handQpos: rHand,
      leftWristQpos: [qpos[lwx], qpos[lwy], qpos[lwz]],
      leftWristQvel: [qvel[lwvx], qvel[lwvy], qvel[lwvz]],
      leftHandQpos: lHand,
      keyQpos: this.keyQposBuf,
    };
  }

  private recordPhysicalStrikeForJudge(midi: number, strikeTimeS: number): void {
    if (this.judgeTargets.length === 0 || this.pieceMode === 'interactive') return;

    const cands = this.judgeTargetsByPitch.get(midi);
    let bestTarget: SerializedJudgeNote | null = null;
    let bestErr = 1e9;
    if (cands) {
      for (let i = 0; i < cands.length; i++) {
        const a = cands[i];
        if (a.startS < this.seekOriginS - 0.02) continue;
        if (a.startS > strikeTimeS + JUDGE_ONSET_WINDOW_S) break;
        if (this.matchedActionIds.has(a.id)) continue;
        const err = Math.abs(strikeTimeS - a.startS);
        if (err <= JUDGE_ONSET_WINDOW_S && err < bestErr) {
          bestErr = err;
          bestTarget = a;
        }
      }
    }
    if (bestTarget) {
      this.matchedActionIds.add(bestTarget.id);
      this.matchedAbsErrSumS += bestErr;
      return;
    }
    // If user seeked into the middle of an already-sustained chord, pressing the held key as the wrist lowers after seek is valid continuation
    if (this.seekOriginS > 0.01 && strikeTimeS <= this.seekOriginS + 0.36 && cands) {
      const held = cands.find(
        (a) => a.startS < this.seekOriginS && (a.endS ?? a.startS) >= Math.min(this.seekOriginS, strikeTimeS) - 0.05
      );
      if (held) return;
    }
    this.falseStrikesCount++;
  }

  private stepControlTick(): void {
    const mujoco = this.mujoco!;
    const model = this.model!;
    const data = this.data!;
    const ctrl = data.ctrl as Float64Array;

    if (this.controller) {
      const obs = this.buildObservation();
      const targets = this.controller.step(data.time, obs);

      const setAct = (name: string, val: number) => {
        const aid = this.actByJoint.get(name);
        if (aid !== undefined) {
          ctrl[aid] = Math.max(this.actLo[aid], Math.min(this.actHi[aid], val));
        }
      };

      setAct('wrist_x', targets.wrist[0]);
      setAct('wrist_y', targets.wrist[1]);
      setAct('wrist_z', targets.wrist[2]);
      setAct('left_wrist_x', targets.leftWrist[0]);
      setAct('left_wrist_y', targets.leftWrist[1]);
      setAct('left_wrist_z', targets.leftWrist[2]);

      for (const [k, v] of Object.entries(targets.joints)) setAct(k, v);
      for (const [k, v] of Object.entries(targets.leftJoints)) setAct(k, v);
      if (this.pedalActId >= 0) {
        ctrl[this.pedalActId] = targets.pedal * PEDAL_MAX_RAD;
      }
    }

    const qpos = data.qpos as Float64Array;
    const qvel = data.qvel as Float64Array;

    for (let s = 0; s < SUBSTEPS_PER_CTRL; s++) {
      this.friction?.stepUpdate(model, data);
      mujoco.mj_step(model, data);

      // Pure physical-contact key hysteresis detection
      for (let i = 0; i < NUM_KEYS; i++) {
        const qa = this.keyQadr[i];
        if (qa < 0) continue;
        const q = qpos[qa];
        const midi = MIDI_MIN + i;
        if (!this.keyPressed[i] && q >= PRESS_ANGLE_RAD) {
          this.keyPressed[i] = 1;
          this.struckNotesCount++;
          this.recordPhysicalStrikeForJudge(midi, data.time);
          const vel = omegaToMidiVelocity(qvel[this.keyDadr[i]]);
          this.audio.noteOn(midi, vel);
          this.viewport.setKeyHighlight(midi, true);
        } else if (this.keyPressed[i] && q < RELEASE_ANGLE_RAD) {
          this.keyPressed[i] = 0;
          this.audio.noteOff(midi);
          this.viewport.setKeyHighlight(midi, false);
        }
      }

      // Physical sustain pedal damper hysteresis detection
      if (this.pedalQadr >= 0) {
        const pq = qpos[this.pedalQadr];
        if (!this.pedalEngaged && pq >= PEDAL_ENGAGE_RAD) {
          this.pedalEngaged = true;
          this.audio.setSustainPedal(true);
          this.viewport.setPedalHighlight(true);
        } else if (this.pedalEngaged && pq < PEDAL_RELEASE_RAD) {
          this.pedalEngaged = false;
          this.audio.setSustainPedal(false);
          this.viewport.setPedalHighlight(false);
        }
      }
    }

    // Auto-loop repertoire pieces cleanly after tail finishes
    if (
      this.controller &&
      this.pieceMode !== 'interactive' &&
      data.time > this.controller.plan.durationS + 1.2
    ) {
      this.resetSimulationState(0);
    }
  }

  private targetNotesCount(): number {
    const plan = this.controller?.plan;
    if (!plan) return 0;
    return 'actions' in plan ? plan.actions.length : plan.meta.noteCount;
  }

  private computeDueTargetsCount(simTimeS: number): number {
    if (this.judgeTargets.length === 0) return 0;
    const minDueS = this.seekOriginS > 0.01 ? this.seekOriginS + 0.10 : -0.02;
    let count = 0;
    for (let i = 0; i < this.judgeTargets.length; i++) {
      const a = this.judgeTargets[i];
      if (this.matchedActionIds.has(a.id)) {
        if (a.startS >= this.seekOriginS - 0.02) count++;
        continue;
      }
      if (a.startS < minDueS) continue;
      if (a.startS + JUDGE_ONSET_WINDOW_S < simTimeS) {
        count++;
      }
    }
    return count;
  }

  private emitTelemetry(_force: boolean): void {
    const activeKeys: number[] = [];
    for (let i = 0; i < NUM_KEYS; i++) {
      if (this.keyPressed[i]) activeKeys.push(MIDI_MIN + i);
    }

    let rw: [number, number, number] = [0, 0, 10];
    let lw: [number, number, number] = [0, 0, 10];
    if (this.data) {
      const q = this.data.qpos as Float64Array;
      const rwx = this.jointQadr.get('wrist_x');
      const lwx = this.jointQadr.get('left_wrist_x');
      if (rwx !== undefined) {
        rw = [
          Math.round(q[rwx] * 1000),
          Math.round(q[this.jointQadr.get('wrist_y')!] * 1000),
          Math.round(q[this.jointQadr.get('wrist_z')!] * 1000),
        ];
      }
      if (lwx !== undefined) {
        lw = [
          Math.round(q[lwx] * 1000),
          Math.round(q[this.jointQadr.get('left_wrist_y')!] * 1000),
          Math.round(q[this.jointQadr.get('left_wrist_z')!] * 1000),
        ];
      }
    }

    const simTimeS = this.data?.time ?? 0;
    const plan = this.controller?.plan;
    const hasActionJudge = Boolean(this.judgeTargets.length > 0 && this.pieceMode !== 'interactive');
    const matchedHitsCount = this.matchedActionIds.size;
    const dueTargetsCount = hasActionJudge ? this.computeDueTargetsCount(simTimeS) : 0;
    const meanOnsetErrorMs =
      hasActionJudge && matchedHitsCount > 0
        ? Math.round((this.matchedAbsErrSumS / matchedHitsCount) * 10000) / 10
        : null;

    this.onTelemetry({
      simTimeS,
      durationS: plan?.durationS ?? 0,
      playing: this.playing,
      pieceTitle: this.pieceTitle,
      pieceMode: this.pieceMode,
      struckNotesCount: this.struckNotesCount,
      targetNotesCount: this.targetNotesCount(),
      rawMidiNoteCount: this.rawMidiNoteCount || this.targetNotesCount(),
      hasActionJudge,
      matchedHitsCount,
      dueTargetsCount,
      falseStrikesCount: this.falseStrikesCount,
      meanOnsetErrorMs,
      activeKeys,
      pedalEngaged: this.pedalEngaged,
      rightWristMm: rw,
      leftWristMm: lw,
      realtimeRatio: this.realtimeRatio,
      stribeckJoints: this.friction?.count ?? 0,
      activeCameraId: this.activeCameraId,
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
    this.audio.allNotesOff();
    this.data?.delete();
    this.model?.delete();
    this.data = null;
    this.model = null;
  }
}
