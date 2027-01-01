/**
 * Pure-code deterministic MuJoCo 4.2 WASM physical heuristic rehearsal CLI (`ZERO ML`).
 *
 * Preserves score-driven articulation (short staccato quick-release vs stationary physical
 * finger holds + harmony-aware physical damper pedaling) while eliminating dynamic
 * inertia / Stribeck-friction edge grazes and under-strikes down to 0 mis-strikes.
 *
 * Usage:
 *   node scripts/rehearseMidiWasm.mjs [midiRelPath] [outJsonRelPath]
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '@mujoco/mujoco';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, '..');

const midiRel = process.argv[2] || 'public/sim/piano/midis/chiquitita_abba.mid';
const outRel = process.argv[3] || 'public/sim/piano/plans/chiquitita_abba.json';

const vite = await createServer({
  root: webDir,
  configFile: false,
  server: { middlewareMode: true, ws: false, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});

try {
  const { parseStandardMidi } = await vite.ssrLoadModule('/src/piano/midiParser.ts');
  const { planBimanualHeuristic } = await vite.ssrLoadModule('/src/piano/browserPlanner.ts');
  const {
    LEFT_JOINT_KEYS,
    RIGHT_JOINT_KEYS,
    RapidMotionController,
    packSparseJoints,
    rail,
  } = await vite.ssrLoadModule('/src/piano/rapidPolicy.ts');
  const { StribeckFriction } = await vite.ssrLoadModule('/src/mujoco/stribeck.ts');
  const constants = await vite.ssrLoadModule('/src/piano/constants.ts');

  const midiPath = path.resolve(webDir, midiRel);
  const outPath = path.resolve(webDir, outRel);
  const midiBuf = fs.readFileSync(midiPath);
  const ab = midiBuf.buffer.slice(midiBuf.byteOffset, midiBuf.byteOffset + midiBuf.byteLength);
  const rawScore = parseStandardMidi(ab, 0.8);

  const ws = planBimanualHeuristic(rawScore);
  const {
    retainedNotes,
    leftEvents,
    rightEvents,
    leftDicts,
    rightDicts,
    leftXyz,
    rightXyz,
    pedals,
    leftIdleDict,
    rightIdleDict,
    size,
  } = ws;

  console.log(
    `Loaded ${path.basename(midiPath)}: rawNotes=${rawScore.notes.length}, plannedNotes=${retainedNotes.length}, leftStrikes=${leftEvents.length}, rightStrikes=${rightEvents.length}, pedalRatio=${((100 * pedals.filter(Boolean).length) / size).toFixed(1)}%, ticks=${size} (${(size * constants.CONTROL_DT).toFixed(2)}s)`
  );

  const sysid = JSON.parse(
    fs.readFileSync(path.join(webDir, 'public/sim/assets/dex5s_sysid_v2.json'), 'utf8')
  );
  const manifest = JSON.parse(
    fs.readFileSync(path.join(webDir, 'public/sim/assets/manifest.json'), 'utf8')
  );
  const pianoXml = fs.readFileSync(
    path.join(webDir, 'public/sim/scene/dex5s_piano_88.xml'),
    'utf8'
  );
  const mujoco = await loadMujoco();
  const ensureDir = (p) => {
    const parts = p.split('/').filter(Boolean);
    let c = '';
    for (let i = 0; i < parts.length - 1; i++) {
      c += '/' + parts[i];
      try {
        mujoco.FS.mkdir(c);
      } catch {}
    }
  };
  for (const side of ['dex5s_right', 'dex5s_left']) {
    for (const rel of manifest[side]) {
      const vp = `/working/assets/${rel}`;
      ensureDir(vp);
      mujoco.FS.writeFile(
        vp,
        new Uint8Array(fs.readFileSync(path.join(webDir, 'public/sim/assets', rel)))
      );
    }
  }
  ensureDir('/working/scene/dex5s_piano_88.xml');
  mujoco.FS.writeFile('/working/scene/dex5s_piano_88.xml', pianoXml);

  const model = mujoco.MjModel.mj_loadXML('/working/scene/dex5s_piano_88.xml');
  const data = new mujoco.MjData(model);
  const friction = new StribeckFriction(mujoco, model, sysid);

  const OBJ_JNT = mujoco.mjtObj.mjOBJ_JOINT.value;
  const jointQadr = new Map();
  const jointDadr = new Map();
  const actByJoint = new Map();
  const actLo = new Float64Array(model.nu);
  const actHi = new Float64Array(model.nu);
  for (let j = 0; j < model.njnt; j++) {
    const nm = mujoco.mj_id2name(model, OBJ_JNT, j);
    if (nm) {
      jointQadr.set(nm, model.jnt_qposadr[j]);
      jointDadr.set(nm, model.jnt_dofadr[j]);
    }
  }
  for (let a = 0; a < model.nu; a++) {
    const nm = mujoco.mj_id2name(model, OBJ_JNT, model.actuator_trnid[a * 2]);
    if (nm) actByJoint.set(nm, a);
    actLo[a] = model.actuator_ctrlrange[a * 2];
    actHi[a] = model.actuator_ctrlrange[a * 2 + 1];
  }
  const keyQadr = new Int32Array(constants.NUM_KEYS);
  for (let i = 0; i < constants.NUM_KEYS; i++) {
    keyQadr[i] = jointQadr.get(`joint_${constants.KEY_METAS[i].name}`) ?? -1;
  }
  const pedalQadr = jointQadr.get('sustain_pedal') ?? -1;
  const pedalActId = actByJoint.get('sustain_pedal') ?? -1;

  const rActIds = RIGHT_JOINT_KEYS.map((k) => actByJoint.get(k));
  const lActIds = LEFT_JOINT_KEYS.map((k) => actByJoint.get(k));
  const rwQ = ['wrist_x', 'wrist_y', 'wrist_z'].map((k) => jointQadr.get(k));
  const rwD = ['wrist_x', 'wrist_y', 'wrist_z'].map((k) => jointDadr.get(k));
  const rwA = ['wrist_x', 'wrist_y', 'wrist_z'].map((k) => actByJoint.get(k));
  const lwQ = ['left_wrist_x', 'left_wrist_y', 'left_wrist_z'].map((k) => jointQadr.get(k));
  const lwD = ['left_wrist_x', 'left_wrist_y', 'left_wrist_z'].map((k) => jointDadr.get(k));
  const lwA = ['left_wrist_x', 'left_wrist_y', 'left_wrist_z'].map((k) => actByJoint.get(k));

  function resetSim() {
    mujoco.mj_resetData(model, data);
    const setJ = (nm, val) => {
      if (jointQadr.has(nm)) data.qpos[jointQadr.get(nm)] = val;
      if (actByJoint.has(nm)) data.ctrl[actByJoint.get(nm)] = val;
    };
    setJ('wrist_x', constants.INITIAL_WRIST[0]);
    setJ('wrist_y', constants.INITIAL_WRIST[1]);
    setJ('wrist_z', constants.INITIAL_WRIST[2]);
    setJ('left_wrist_x', constants.INITIAL_LEFT_WRIST[0]);
    setJ('left_wrist_y', constants.INITIAL_LEFT_WRIST[1]);
    setJ('left_wrist_z', constants.INITIAL_LEFT_WRIST[2]);
    for (const [k, v] of Object.entries(constants.FROZEN_IDLE_JOINTS)) setJ(k, v);
    for (const [k, v] of Object.entries(constants.FROZEN_LEFT_IDLE_JOINTS)) setJ(k, v);
    if (pedalActId >= 0) data.ctrl[pedalActId] = 0;
    mujoco.mj_forward(model, data);
  }

  function runTicks(lo, hi, keyPressed, outEvents) {
    const qpos = data.qpos;
    const qvel = data.qvel;
    const ctrl = data.ctrl;
    for (let k = lo; k < hi; k++) {
      const rc = rail(
        rightXyz[k],
        [qpos[rwQ[0]], qpos[rwQ[1]], qpos[rwQ[2]]],
        [qvel[rwD[0]], qvel[rwD[1]], qvel[rwD[2]]],
        0
      );
      const lc = rail(
        leftXyz[k],
        [qpos[lwQ[0]], qpos[lwQ[1]], qpos[lwQ[2]]],
        [qvel[lwD[0]], qvel[lwD[1]], qvel[lwD[2]]],
        constants.LEFT_ORIGIN_X_M
      );
      for (let i = 0; i < 3; i++) {
        ctrl[rwA[i]] = Math.max(actLo[rwA[i]], Math.min(actHi[rwA[i]], rc[i]));
        ctrl[lwA[i]] = Math.max(actLo[lwA[i]], Math.min(actHi[lwA[i]], lc[i]));
      }
      const rDict = rightDicts[k];
      const lDict = leftDicts[k];
      for (let i = 0; i < RIGHT_JOINT_KEYS.length; i++) {
        const aid = rActIds[i];
        ctrl[aid] = Math.max(actLo[aid], Math.min(actHi[aid], rDict[RIGHT_JOINT_KEYS[i]]));
      }
      for (let i = 0; i < LEFT_JOINT_KEYS.length; i++) {
        const aid = lActIds[i];
        ctrl[aid] = Math.max(actLo[aid], Math.min(actHi[aid], lDict[LEFT_JOINT_KEYS[i]]));
      }
      if (pedalActId >= 0) {
        ctrl[pedalActId] = (pedals[k] ?? 0) * constants.PEDAL_MAX_RAD;
      }

      for (let s = 0; s < constants.SUBSTEPS_PER_CTRL; s++) {
        friction.stepUpdate(model, data);
        mujoco.mj_step(model, data);
        for (let i = 0; i < constants.NUM_KEYS; i++) {
          const q = qpos[keyQadr[i]];
          if (!keyPressed[i] && q >= constants.PRESS_ANGLE_RAD) {
            keyPressed[i] = 1;
            outEvents.push({ timeS: data.time, pitch: constants.MIDI_MIN + i });
          } else if (keyPressed[i] && q < constants.RELEASE_ANGLE_RAD) {
            keyPressed[i] = 0;
          }
        }
      }
    }
  }

  function judgeEvents(evs) {
    const byPitch = new Map();
    for (const n of retainedNotes) {
      let arr = byPitch.get(n.pitch);
      if (!arr) {
        arr = [];
        byPitch.set(n.pitch, arr);
      }
      arr.push(n);
    }
    const matched = new Set();
    let errSum = 0;
    const fp = [];
    for (const ev of evs) {
      const cands = byPitch.get(ev.pitch) || [];
      let best = null;
      let bestErr = 1e9;
      for (const n of cands) {
        if (n.startS > ev.timeS + 0.18) break;
        if (matched.has(n.id)) continue;
        const err = Math.abs(ev.timeS - n.startS);
        if (err <= 0.18 && err < bestErr) {
          bestErr = err;
          best = n;
        }
      }
      if (best) {
        matched.add(best.id);
        errSum += bestErr;
      } else {
        fp.push(ev);
      }
    }
    return {
      hits: matched.size,
      fpCount: fp.length,
      fp,
      maeMs: (1000 * errSum) / Math.max(1, matched.size),
    };
  }

  function evalFullWorkspace(label) {
    resetSim();
    const kp = new Uint8Array(constants.NUM_KEYS);
    const evs = [];
    runTicks(0, size, kp, evs);
    const res = judgeEvents(evs);
    console.log(
      `[${label}] Planned=${retainedNotes.length}, Strikes=${evs.length}, Hits=${res.hits}/${retainedNotes.length} (${((100 * res.hits) / retainedNotes.length).toFixed(2)}%), Mis-Strikes (误触)=${res.fpCount}, MAE=${res.maeMs.toFixed(1)}ms`
    );
    return res;
  }

  // Stage 1: Evaluate Zero-Rehearsal Pure Score Geometry + Articulation
  evalFullWorkspace('STAGE 1: ZERO-REHEARSAL SCORE GEOMETRY + ARTICULATION');

  // Stage 2: Pure-Code MuJoCo WASM Local-Window Physical Heuristic Rehearsal
  const allStrikes = [
    ...leftEvents.map((a) => ({ side: 0, a })),
    ...rightEvents.map((a) => ({ side: 1, a })),
  ].sort((x, y) => x.a.tick - y.a.tick);

  const strikeGroups = [];
  for (const item of allStrikes) {
    const lastG = strikeGroups[strikeGroups.length - 1];
    if (!lastG || item.a.tick - lastG[lastG.length - 1].a.tick >= 6) {
      strikeGroups.push([item]);
    } else {
      lastG.push(item);
    }
  }

  let seed = 20270102;
  const rand = () => {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const uniform = (lo, hi) => lo + (hi - lo) * rand();

  function saveState() {
    return {
      time: data.time,
      qpos: Float64Array.from(data.qpos),
      qvel: Float64Array.from(data.qvel),
      act: Float64Array.from(data.act),
      ctrl: Float64Array.from(data.ctrl),
      qacc_warmstart: Float64Array.from(data.qacc_warmstart),
    };
  }
  function restoreState(st) {
    data.time = st.time;
    data.qpos.set(st.qpos);
    data.qvel.set(st.qvel);
    data.act.set(st.act);
    data.ctrl.set(st.ctrl);
    data.qacc_warmstart.set(st.qacc_warmstart);
    mujoco.mj_forward(model, data);
  }

  function scoreWindow(ons, evalNotes) {
    const pool = [...ons];
    const misses = [];
    let loss = 0;
    for (const item of evalNotes) {
      const { n } = item;
      let bi = -1;
      let be = 1e9;
      for (let i = 0; i < pool.length; i++) {
        if (pool[i].pitch !== n.pitch) continue;
        const e = Math.abs(pool[i].timeS - n.startS);
        if (e < be) {
          be = e;
          bi = i;
        }
      }
      if (bi >= 0 && be <= 0.165) {
        pool.splice(bi, 1);
        loss += Math.min(60, be * 1000);
      } else {
        misses.push(item);
      }
    }
    return {
      badCount: misses.length + 3 * pool.length,
      fpCount: pool.length,
      missCount: misses.length,
      loss,
      misses,
      extras: pool,
    };
  }

  function rankLess(A, B) {
    if (A.fpCount !== B.fpCount && A.badCount <= B.badCount) return A.fpCount < B.fpCount;
    if (A.badCount !== B.badCount) return A.badCount < B.badCount;
    if (A.fpCount !== B.fpCount) return A.fpCount < B.fpCount;
    return A.loss < B.loss - 0.2;
  }

  function runRehearsalPass(passNum, maxIters) {
    const t0 = Date.now();
    resetSim();
    const liveKp = new Uint8Array(constants.NUM_KEYS);
    const dummyEvs = [];
    let lastTick = 0;
    let dirty = 0;
    let fixed = 0;

    for (let gi = 0; gi < strikeGroups.length; gi++) {
      const grp = strikeGroups[gi];
      const nextGrp = gi + 1 < strikeGroups.length ? strikeGroups[gi + 1] : null;
      const lo = Math.max(lastTick, grp[0].a.tick - 5);
      const grpMaxHoldEnd = Math.max(...grp.map((g) => g.a.holdEndTick));
      const evalHi = Math.min(size, Math.max(grpMaxHoldEnd + 3, grp[grp.length - 1].a.tick + 5));

      if (lo > lastTick) runTicks(lastTick, lo, liveKp, dummyEvs);

      // Include all notes whose onset strike falls inside [lo - 1 .. evalHi + 1] so long-hold evaluation is exact
      const grpNotes = [];
      for (const { side, a } of grp) {
        for (let j = 0; j < a.notes.length; j++) {
          grpNotes.push({ side, a, j, n: a.notes[j], editable: true });
        }
      }
      const evalNotes = [...grpNotes];
      for (let nj = gi + 1; nj < strikeGroups.length; nj++) {
        const ng = strikeGroups[nj];
        if (ng[0].a.tick > evalHi + 2) break;
        for (const { side, a } of ng) {
          if (a.tick <= evalHi + 1) {
            for (let j = 0; j < a.notes.length; j++) {
              evalNotes.push({ side, a, j, n: a.notes[j], editable: false });
            }
          }
        }
      }

      const savedSt = saveState();
      const savedKp = Uint8Array.from(liveKp);

      const evalCandidate = () => {
        restoreState(savedSt);
        const kp = Uint8Array.from(savedKp);
        const ons = [];
        runTicks(lo, evalHi, kp, ons);
        return scoreWindow(ons, evalNotes);
      };

      let best = evalCandidate();
      const hasLocalIssue =
        best.extras.length > 0 || best.misses.some((m) => m.editable);

      if (best.badCount > 0 && hasLocalIssue) {
        dirty++;
        for (let it = 0; it < maxIters && best.badCount > 0; it++) {
          const editableMisses = best.misses.filter((m) => m.editable);
          let target = null;
          if (best.extras.length > 0 && (editableMisses.length === 0 || rand() < 0.75)) {
            const ex = best.extras[Math.floor(rand() * best.extras.length)];
            let bestD = 1e9;
            for (const wn of grpNotes) {
              const d =
                Math.abs(wn.n.pitch - ex.pitch) +
                Math.abs(wn.a.tick * constants.CONTROL_DT - ex.timeS) * 14;
              if (d < bestD) {
                bestD = d;
                target = { ...wn, extraPitch: ex.pitch };
              }
            }
          } else if (editableMisses.length > 0) {
            target = editableMisses[Math.floor(rand() * editableMisses.length)];
          }
          if (!target) break;

          const { side, a, j, extraPitch } = target;
          const name = side === 1 ? 'right' : 'left';
          const Hxyz = side === 1 ? rightXyz : leftXyz;
          const Hdicts = side === 1 ? rightDicts : leftDicts;
          const f = a.fingers[j];
          const fEnd = Math.max(a.tick, a.fingerEndTicks[j]);
          const jointPrefix = `${name}_${constants.FINGERS[f]}`;
          const k = a.tick;

          const editLo = Math.max(lo, k - 5);
          const editHi = Math.min(evalHi, Math.max(a.holdEndTick + 2, fEnd + 2));
          const oldXyz = Hxyz.slice(editLo, editHi).map((v) => [...v]);
          const oldDicts = Hdicts.slice(editLo, editHi).map((d) => ({ ...d }));

          let dx = 0;
          let dy = 0;
          let dz = 0;
          let dr = 0;
          let dyaw = 0;
          let dcurl = 0;

          if (it < 10) {
            [dx, dy, dz, dr] = [
              [0, 0, 0.004, -0.08],
              [0, 0, -0.004, 0.12],
              [0.0035, 0, 0.002, 0],
              [-0.0035, 0, 0.002, 0],
              [0, -0.010, 0, 0],
              [0, 0.010, 0, 0],
              [0, 0, 0.007, -0.15],
              [0, 0, -0.006, 0.18],
              [0.006, 0, 0.003, -0.06],
              [-0.006, 0, 0.003, -0.06],
            ][it];
          } else if (extraPitch !== undefined && it % 2 === 0) {
            const delta = a.notes[j].pitch - extraPitch;
            const dir = delta >= 0 ? 1 : -1;
            if (f > 0) {
              dyaw = -dir * uniform(0.04, 0.17);
              dcurl = uniform(-0.28, 0.18);
            }
            dx = dir * uniform(0.001, 0.006);
            dz = uniform(0.001, 0.007);
            dr = uniform(-0.16, 0.02);
          } else {
            const sc = [0.6, 1.0, 1.55][it % 3];
            dx = uniform(-0.006, 0.006) * sc;
            dy = uniform(-0.012, 0.012) * sc;
            dz = uniform(-0.006, 0.007) * sc;
            dr = uniform(-0.20, 0.24) * sc;
            dyaw = f > 0 ? uniform(-0.17, 0.17) * sc : 0;
            dcurl = f > 0 ? uniform(-0.35, 0.28) : 0;
          }

          const xyzEnd = Math.min(editHi, a.holdEndTick + 2);
          const jointEnd = Math.min(editHi, Math.max(k + 1, fEnd));

          for (let u = editLo; u < xyzEnd; u++) {
            const w = u < k ? Math.min(1, (u - k + 6) / 4) : 1.0;
            Hxyz[u] = [
              Math.round((Hxyz[u][0] + dx * w) * 100000) / 100000,
              Math.round((Hxyz[u][1] + dy * w) * 100000) / 100000,
              Math.round((Hxyz[u][2] + dz * w) * 100000) / 100000,
            ];
          }
          for (let u = editLo; u < jointEnd; u++) {
            const q = { ...Hdicts[u] };
            if (f > 0) {
              const r2k = `${jointPrefix}-finger_roll2_joint`;
              const yk = `${jointPrefix}-finger_yaw_joint`;
              const r1k = `${jointPrefix}-finger_roll1_joint`;
              q[r2k] =
                Math.round(Math.max(-1.55, Math.min(-0.05, q[r2k] + dcurl)) * 10000) / 10000;
              q[yk] = Math.round(Math.max(-0.31, Math.min(0.31, q[yk] + dyaw)) * 10000) / 10000;
              const sgnR1 = side === 1 && f !== 4 ? 1 : -1;
              q[r1k] =
                Math.round(
                  Math.max(0.04, Math.min(1.22, Math.abs(q[r1k]) + dr)) * sgnR1 * 10000
                ) / 10000;
            } else {
              const rk = `${jointPrefix}_roll_joint`;
              q[rk] = Math.round(Math.max(-1.45, Math.min(-0.05, q[rk] - dr)) * 10000) / 10000;
            }
            Hdicts[u] = q;
          }

          const cand = evalCandidate();
          if (rankLess(cand, best)) {
            best = cand;
          } else {
            for (let u = editLo; u < editHi; u++) {
              Hxyz[u] = oldXyz[u - editLo];
              Hdicts[u] = oldDicts[u - editLo];
            }
          }
        }
        if (best.extras.length === 0 && best.misses.filter((m) => m.editable).length === 0) {
          fixed++;
        }
      }

      // Advance live simulator only up to the start of the next group's preshape window!
      const advanceHi = Math.min(
        size,
        nextGrp ? Math.max(lo, nextGrp[0].a.tick - 5) : evalHi
      );
      restoreState(savedSt);
      if (advanceHi > lo) {
        runTicks(lo, advanceHi, liveKp, dummyEvs);
        lastTick = advanceHi;
      }
    }

    console.log(
      `[Rehearsal Pass ${passNum}] finished in ${((Date.now() - t0) / 1000).toFixed(2)}s — fixed ${fixed}/${dirty} imperfect groups`
    );
  }

  runRehearsalPass(1, 64);
  for (let k = 0; k < size; k++) {
    leftXyz[k] = leftXyz[k].map((v) => Math.round(v * 100000) / 100000);
    rightXyz[k] = rightXyz[k].map((v) => Math.round(v * 100000) / 100000);
    for (const jn of LEFT_JOINT_KEYS) leftDicts[k][jn] = Math.round(leftDicts[k][jn] * 10000) / 10000;
    for (const jn of RIGHT_JOINT_KEYS)
      rightDicts[k][jn] = Math.round(rightDicts[k][jn] * 10000) / 10000;
  }
  runRehearsalPass(2, 64);

  const leftDense = leftDicts.map((d) => LEFT_JOINT_KEYS.map((k) => d[k]));
  const rightDense = rightDicts.map((d) => RIGHT_JOINT_KEYS.map((k) => d[k]));
  const leftPacked = packSparseJoints(
    leftDense,
    LEFT_JOINT_KEYS.map((k) => leftIdleDict[k])
  );
  const rightPacked = packSparseJoints(
    rightDense,
    RIGHT_JOINT_KEYS.map((k) => rightIdleDict[k])
  );

  const hands = [];
  if (leftEvents.length > 0) hands.push('left');
  if (rightEvents.length > 0) hands.push('right');

  const payload = {
    kind: 'rapid_motion',
    durationS: Math.round(size * constants.CONTROL_DT * 1000) / 1000,
    leftIdle: leftPacked.idle,
    rightIdle: rightPacked.idle,
    compactLeftJoints: leftPacked.compact,
    compactRightJoints: rightPacked.compact,
    leftRail: leftXyz.map((t) => t.map((v) => Math.round(v * 100000) / 100000)),
    rightRail: rightXyz.map((t) => t.map((v) => Math.round(v * 100000) / 100000)),
    pedals,
    notes: retainedNotes.map((n) => ({
      id: n.id,
      pitch: n.pitch,
      startS: Math.round(n.startS * 10000) / 10000,
      endS: Math.round(n.endS * 10000) / 10000,
    })),
    meta: {
      noteCount: retainedNotes.length,
      hands,
      hasPedal: pedals.some((v) => v > 0),
    },
  };

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const jsonStr = JSON.stringify(payload);
  fs.writeFileSync(outPath, jsonStr, 'utf8');
  console.log(
    `Saved rehearsed plan -> ${path.relative(webDir, outPath)} (${(Buffer.byteLength(jsonStr) / 1024).toFixed(1)} KB)`
  );

  // Stage 3: End-to-End Reload Verification + Physical Acoustic Duration Audit
  const reloadedPlan = JSON.parse(fs.readFileSync(outPath, 'utf8'));
  const controller = new RapidMotionController(reloadedPlan);
  resetSim();
  const kp = new Uint8Array(constants.NUM_KEYS);
  const keyQposBuf = new Float64Array(constants.NUM_KEYS);
  let pedalDown = false;
  const activeSound = new Map();
  const evs = [];
  const qpos = data.qpos;
  const qvel = data.qvel;
  const ctrl = data.ctrl;

  for (let k = 0; k < size; k++) {
    const targets = controller.step(data.time, {
      t: data.time,
      wristQpos: [qpos[rwQ[0]], qpos[rwQ[1]], qpos[rwQ[2]]],
      wristQvel: [qvel[rwD[0]], qvel[rwD[1]], qvel[rwD[2]]],
      handQpos: {},
      leftWristQpos: [qpos[lwQ[0]], qpos[lwQ[1]], qpos[lwQ[2]]],
      leftWristQvel: [qvel[lwD[0]], qvel[lwD[1]], qvel[lwD[2]]],
      leftHandQpos: {},
      keyQpos: keyQposBuf,
    });
    const setAct = (nm, val) => {
      const aid = actByJoint.get(nm);
      if (aid !== undefined) ctrl[aid] = Math.max(actLo[aid], Math.min(actHi[aid], val));
    };
    setAct('wrist_x', targets.wrist[0]);
    setAct('wrist_y', targets.wrist[1]);
    setAct('wrist_z', targets.wrist[2]);
    setAct('left_wrist_x', targets.leftWrist[0]);
    setAct('left_wrist_y', targets.leftWrist[1]);
    setAct('left_wrist_z', targets.leftWrist[2]);
    for (const [jn, v] of Object.entries(targets.joints)) setAct(jn, v);
    for (const [jn, v] of Object.entries(targets.leftJoints)) setAct(jn, v);
    if (pedalActId >= 0) ctrl[pedalActId] = targets.pedal * constants.PEDAL_MAX_RAD;

    for (let s = 0; s < constants.SUBSTEPS_PER_CTRL; s++) {
      friction.stepUpdate(model, data);
      mujoco.mj_step(model, data);
      if (pedalQadr >= 0) {
        const pq = qpos[pedalQadr];
        if (!pedalDown && pq >= constants.PEDAL_ENGAGE_RAD) pedalDown = true;
        else if (pedalDown && pq < constants.PEDAL_RELEASE_RAD) {
          pedalDown = false;
          for (const [pitch, ev] of [...activeSound.entries()]) {
            if (!kp[pitch - constants.MIDI_MIN]) {
              ev.soundEndS = data.time;
              activeSound.delete(pitch);
            }
          }
        }
      }
      for (let i = 0; i < constants.NUM_KEYS; i++) {
        const q = qpos[keyQadr[i]];
        const pitch = constants.MIDI_MIN + i;
        if (!kp[i] && q >= constants.PRESS_ANGLE_RAD) {
          kp[i] = 1;
          if (activeSound.has(pitch)) activeSound.get(pitch).soundEndS = data.time;
          const ev = { timeS: data.time, keyUpS: null, soundEndS: null, pitch };
          evs.push(ev);
          activeSound.set(pitch, ev);
        } else if (kp[i] && q < constants.RELEASE_ANGLE_RAD) {
          kp[i] = 0;
          const ev = activeSound.get(pitch);
          if (ev) {
            ev.keyUpS = data.time;
            if (!pedalDown) {
              ev.soundEndS = data.time;
              activeSound.delete(pitch);
            }
          }
        }
      }
    }
  }
  for (const ev of activeSound.values()) ev.soundEndS = data.time;

  const verified = judgeEvents(evs);
  console.log(
    `[STAGE 3: RELOADED JSON E2E VERIFIED] Planned=${retainedNotes.length}, Strikes=${evs.length}, Hits=${verified.hits}/${retainedNotes.length} (${((100 * verified.hits) / retainedNotes.length).toFixed(2)}%), Mis-Strikes (误触)=${verified.fpCount}, MAE=${verified.maeMs.toFixed(1)}ms`
  );

  // Print physical articulation duration buckets
  const matched = new Set();
  const buckets = { short: [], med: [], long: [], vlong: [] };
  for (const ev of evs) {
    let best = null;
    let be = 1e9;
    for (const n of retainedNotes) {
      if (n.pitch !== ev.pitch || matched.has(n.id)) continue;
      const e = Math.abs(ev.timeS - n.startS);
      if (e <= 0.18 && e < be) {
        be = e;
        best = n;
      }
    }
    if (best) {
      matched.add(best.id);
      const scoreDur = best.endS - best.startS;
      const keyDur = (ev.keyUpS ?? data.time) - ev.timeS;
      const soundDur = (ev.soundEndS ?? data.time) - ev.timeS;
      const b =
        scoreDur <= 0.22 ? 'short' : scoreDur <= 0.50 ? 'med' : scoreDur <= 1.10 ? 'long' : 'vlong';
      buckets[b].push({ scoreDur, keyDur, soundDur });
    }
  }
  const avg = (arr, k) => (arr.reduce((s, x) => s + x[k], 0) / Math.max(1, arr.length)).toFixed(3);
  for (const [b, arr] of Object.entries(buckets)) {
    console.log(
      `  Articulation ${b.padEnd(6)} (n=${String(arr.length).padStart(4)}): scoreDur=${avg(arr, 'scoreDur')}s | physicalKeyHold=${avg(arr, 'keyDur')}s | acousticSustain=${avg(arr, 'soundDur')}s`
    );
  }
  if (verified.fpCount > 0) {
    for (const f of verified.fp) {
      console.log(`   Remaining FP: t=${f.timeS.toFixed(3)}s pitch=${f.pitch}`);
    }
  }

  data.delete();
  model.delete();
} finally {
  await vite.close();
}
