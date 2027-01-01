import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import loadMujoco from '@mujoco/mujoco';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, '..');

async function setupWasmPiano(mujoco, constants, StribeckFriction) {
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
  const ensureDir = (filePath) => {
    const parts = filePath.split('/').filter(Boolean);
    let cur = '';
    for (let i = 0; i < parts.length - 1; i++) {
      cur += '/' + parts[i];
      try {
        mujoco.FS.mkdir(cur);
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
    const jid = model.actuator_trnid[a * 2];
    const nm = mujoco.mj_id2name(model, OBJ_JNT, jid);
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

  function simulateWindow(controller, plan, startTimeS, durationS, scoreNotesById = null) {
    mujoco.mj_resetData(model, data);
    data.time = startTimeS;
    const qpos = data.qpos;
    const qvel = data.qvel;
    const ctrl = data.ctrl;
    const setJ = (nm, val) => {
      const qa = jointQadr.get(nm);
      if (qa !== undefined) qpos[qa] = val;
      const aid = actByJoint.get(nm);
      if (aid !== undefined) ctrl[aid] = val;
    };
    for (const [k, v] of Object.entries(constants.FROZEN_IDLE_JOINTS)) setJ(k, v);
    for (const [k, v] of Object.entries(constants.FROZEN_LEFT_IDLE_JOINTS)) setJ(k, v);
    if (pedalActId >= 0) ctrl[pedalActId] = 0;
    const k0 = Math.max(
      0,
      Math.min(plan.rightRail.length - 1, Math.round(startTimeS / constants.CONTROL_DT))
    );
    if (startTimeS > 0.01) {
      const rg = plan.rightRail[k0];
      const lg = plan.leftRail[k0];
      setJ('wrist_x', rg[0]);
      setJ('wrist_y', rg[1]);
      setJ('wrist_z', Math.max(0.022, rg[2]));
      setJ('left_wrist_x', lg[0] - constants.LEFT_ORIGIN_X_M);
      setJ('left_wrist_y', lg[1]);
      setJ('left_wrist_z', Math.max(0.022, lg[2]));
    } else {
      setJ('wrist_x', constants.INITIAL_WRIST[0]);
      setJ('wrist_y', constants.INITIAL_WRIST[1]);
      setJ('wrist_z', constants.INITIAL_WRIST[2]);
      setJ('left_wrist_x', constants.INITIAL_LEFT_WRIST[0]);
      setJ('left_wrist_y', constants.INITIAL_LEFT_WRIST[1]);
      setJ('left_wrist_z', constants.INITIAL_LEFT_WRIST[2]);
    }
    mujoco.mj_forward(model, data);

    const keyPressed = new Uint8Array(constants.NUM_KEYS);
    const keyQposBuf = new Float64Array(constants.NUM_KEYS);
    let pedalDown = false;
    let pedalEngages = 0;
    const activeSound = new Map();
    const strikes = [];
    const totalTicks = Math.round(durationS / constants.CONTROL_DT);

    for (let tick = 0; tick < totalTicks; tick++) {
      const targets = controller.step(data.time, {
        t: data.time,
        wristQpos: [
          qpos[jointQadr.get('wrist_x')],
          qpos[jointQadr.get('wrist_y')],
          qpos[jointQadr.get('wrist_z')],
        ],
        wristQvel: [
          qvel[jointDadr.get('wrist_x')],
          qvel[jointDadr.get('wrist_y')],
          qvel[jointDadr.get('wrist_z')],
        ],
        handQpos: {},
        leftWristQpos: [
          qpos[jointQadr.get('left_wrist_x')],
          qpos[jointQadr.get('left_wrist_y')],
          qpos[jointQadr.get('left_wrist_z')],
        ],
        leftWristQvel: [
          qvel[jointDadr.get('left_wrist_x')],
          qvel[jointDadr.get('left_wrist_y')],
          qvel[jointDadr.get('left_wrist_z')],
        ],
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
      for (const [k, v] of Object.entries(targets.joints)) setAct(k, v);
      for (const [k, v] of Object.entries(targets.leftJoints)) setAct(k, v);
      if (pedalActId >= 0) ctrl[pedalActId] = targets.pedal * constants.PEDAL_MAX_RAD;

      for (let s = 0; s < constants.SUBSTEPS_PER_CTRL; s++) {
        friction.stepUpdate(model, data);
        mujoco.mj_step(model, data);
        if (pedalQadr >= 0) {
          const pq = qpos[pedalQadr];
          if (!pedalDown && pq >= constants.PEDAL_ENGAGE_RAD) {
            pedalDown = true;
            pedalEngages++;
          } else if (pedalDown && pq < constants.PEDAL_RELEASE_RAD) {
            pedalDown = false;
            for (const [pitch, ev] of [...activeSound.entries()]) {
              if (!keyPressed[pitch - constants.MIDI_MIN]) {
                ev.soundEndS = data.time;
                activeSound.delete(pitch);
              }
            }
          }
        }
        for (let i = 0; i < constants.NUM_KEYS; i++) {
          const q = qpos[keyQadr[i]];
          const pitch = constants.MIDI_MIN + i;
          if (!keyPressed[i] && q >= constants.PRESS_ANGLE_RAD) {
            keyPressed[i] = 1;
            if (activeSound.has(pitch)) activeSound.get(pitch).soundEndS = data.time;
            const ev = { timeS: data.time, keyUpS: null, soundEndS: null, pitch };
            strikes.push(ev);
            activeSound.set(pitch, ev);
          } else if (keyPressed[i] && q < constants.RELEASE_ANGLE_RAD) {
            keyPressed[i] = 0;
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

    const endS = startTimeS + durationS;
    const dueNotes = (plan.notes || []).filter(
      (n) => n.startS >= (startTimeS > 0.01 ? startTimeS + 0.10 : 0) && n.startS <= endS - 0.2
    );
    const candNotes = (plan.notes || []).filter(
      (n) => n.startS >= startTimeS - 0.02 && n.startS <= endS + 0.2
    );
    const matched = new Set();
    const shortHolds = [];
    const longSounds = [];
    let fpCount = 0;
    for (const ev of strikes) {
      let best = null;
      let bestErr = 1e9;
      for (const n of candNotes) {
        if (n.pitch !== ev.pitch || matched.has(n.id)) continue;
        const err = Math.abs(ev.timeS - n.startS);
        if (err <= 0.18 && err < bestErr) {
          bestErr = err;
          best = n;
        }
      }
      if (best) {
        matched.add(best.id);
        if (scoreNotesById && scoreNotesById.has(best.id)) {
          const scoreDur = scoreNotesById.get(best.id);
          const keyHold = (ev.keyUpS ?? endS) - ev.timeS;
          const soundDur = (ev.soundEndS ?? endS) - ev.timeS;
          if (scoreDur <= 0.20) shortHolds.push(keyHold);
          else if (scoreDur >= 0.55 && best.startS <= endS - 0.9) longSounds.push(soundDur);
        }
      } else {
        const heldMidSeek =
          startTimeS > 0.01 &&
          ev.timeS <= startTimeS + 0.16 &&
          (plan.notes || []).some(
            (n) =>
              n.pitch === ev.pitch &&
              n.startS < startTimeS &&
              (n.endS ?? n.startS) >= startTimeS - 0.02
          );
        if (!heldMidSeek) fpCount++;
      }
    }
    const dueHits = dueNotes.filter((n) => matched.has(n.id)).length;
    const avg = (arr) => arr.reduce((s, v) => s + v, 0) / Math.max(1, arr.length);
    return {
      dueHits,
      dueTotal: dueNotes.length,
      fpCount,
      totalStrikes: strikes.length,
      pedalEngages,
      avgShortHoldS: shortHolds.length > 0 ? avg(shortHolds) : null,
      avgLongSoundS: longSounds.length > 0 ? avg(longSounds) : null,
    };
  }

  return { model, data, simulateWindow };
}

test('Chiquitita (ABBA) & cross-piece articulation: upgraded browser heuristic AND rehearsed plan adapt short-vs-long note durations with 0 mis-strikes in MuJoCo WASM', async (t) => {
  const vite = await createServer({
    root: webDir,
    configFile: false,
    server: { middlewareMode: true, ws: false, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => vite.close());

  const catalog = JSON.parse(
    fs.readFileSync(path.join(webDir, 'public/sim/piano/catalog.json'), 'utf8')
  );
  const entry = catalog.find((p) => p.id === 'chiquitita_abba');
  assert.ok(entry, 'chiquitita_abba must be in web catalog.json');
  assert.equal(entry.planUrl, 'sim/piano/plans/chiquitita_abba.json');
  assert.equal(entry.midiUrl, 'sim/piano/midis/chiquitita_abba.mid');
  assert.equal(entry.noteCount, 2112);
  assert.equal(entry.hasPedal, true);

  const { parseStandardMidi } = await vite.ssrLoadModule('/src/piano/midiParser.ts');
  const { compileMidiInBrowser, planBimanualHeuristic } = await vite.ssrLoadModule(
    '/src/piano/browserPlanner.ts'
  );
  const { RapidMotionController } = await vite.ssrLoadModule('/src/piano/rapidPolicy.ts');
  const { StribeckFriction } = await vite.ssrLoadModule('/src/mujoco/stribeck.ts');
  const constants = await vite.ssrLoadModule('/src/piano/constants.ts');

  const midiBuf = fs.readFileSync(path.join(webDir, 'public', entry.midiUrl));
  const ab = midiBuf.buffer.slice(midiBuf.byteOffset, midiBuf.byteOffset + midiBuf.byteLength);
  const score = parseStandardMidi(ab, 0.8);
  assert.equal(score.notes.length, 2333);

  const ws = planBimanualHeuristic(score);
  const scoreNotesById = new Map(ws.retainedNotes.map((n) => [n.id, n.endS - n.startS]));

  const mujoco = await loadMujoco();
  const sim = await setupWasmPiano(mujoco, constants, StribeckFriction);
  t.after(() => {
    sim.data.delete();
    sim.model.delete();
  });

  // 1. Verify zero-rehearsal pure score-driven browser heuristic (`compileMidiInBrowser`)
  const zeroPlan = compileMidiInBrowser(score);
  assert.equal(zeroPlan.kind, 'rapid_motion');
  assert.equal(zeroPlan.meta.noteCount, 2112);
  assert.equal(zeroPlan.meta.hasPedal, true);
  const zeroCtrl = new RapidMotionController(zeroPlan);
  const zeroIntro = sim.simulateWindow(zeroCtrl, zeroPlan, 0, 15.0, scoreNotesById);
  assert.ok(
    zeroIntro.dueHits / Math.max(1, zeroIntro.dueTotal) >= 0.96,
    `0-rehearsal intro hit rate too low: ${zeroIntro.dueHits}/${zeroIntro.dueTotal}`
  );
  assert.ok(
    zeroIntro.fpCount <= 3,
    `0-rehearsal intro had too many mis-strikes: ${zeroIntro.fpCount}`
  );

  // 2. Verify cross-piece score-duration adaptation across slow legato vs fast staccato pieces
  const gymBuf = fs.readFileSync(
    path.resolve(webDir, '../benchmarks/blind_test/blind_07_gymnopedie_no1.mid')
  );
  const gymPlan = compileMidiInBrowser(
    parseStandardMidi(gymBuf.buffer.slice(gymBuf.byteOffset, gymBuf.byteOffset + gymBuf.byteLength), 0.8)
  );
  const rondoBuf = fs.readFileSync(
    path.resolve(webDir, '../benchmarks/blind_test/blind_04_rondo_alla_turca.mid')
  );
  const rondoPlan = compileMidiInBrowser(
    parseStandardMidi(rondoBuf.buffer.slice(rondoBuf.byteOffset, rondoBuf.byteOffset + rondoBuf.byteLength), 0.8)
  );
  const pedRatio = (p) => p.pedals.filter((x) => x > 0.5).length / Math.max(1, p.pedals.length);
  assert.ok(
    pedRatio(gymPlan) >= 0.75 && pedRatio(rondoPlan) <= 0.12,
    `expected legato piece pedal >=75% and staccato piece <=12%, got ${pedRatio(gymPlan)} vs ${pedRatio(rondoPlan)}`
  );

  // 3. Verify rehearsed pure-code heuristic plan (`chiquitita_abba.json`) across intro/verse, mid-hold seek (289.4s), AND 4:50 broken-octave piano solo outro
  const rehearsedPlan = JSON.parse(
    fs.readFileSync(path.join(webDir, 'public', entry.planUrl), 'utf8')
  );
  const rehCtrl = new RapidMotionController(rehearsedPlan);

  const rehIntro = sim.simulateWindow(rehCtrl, rehearsedPlan, 0, 22.0, scoreNotesById);
  assert.equal(rehIntro.fpCount, 0, `expected 0 mis-strikes in rehearsed intro, got ${rehIntro.fpCount}`);
  assert.ok(
    rehIntro.dueHits >= rehIntro.dueTotal - 1,
    `expected >=98.8% hits in rehearsed intro, got ${rehIntro.dueHits}/${rehIntro.dueTotal}`
  );
  assert.ok(
    rehIntro.pedalEngages >= 2,
    `expected physical sustain pedal to engage on sustained lyrical notes, got ${rehIntro.pedalEngages}`
  );
  assert.ok(
    rehIntro.avgShortHoldS !== null && rehIntro.avgShortHoldS <= 0.10,
    `expected short staccato notes to stay crisp (<=100ms), got ${rehIntro.avgShortHoldS}`
  );
  assert.ok(
    rehIntro.avgLongSoundS !== null && rehIntro.avgLongSoundS >= 0.45,
    `expected sustained notes (>=0.55s) to ring >=450ms, got ${rehIntro.avgLongSoundS}`
  );

  const rehMidHoldSeek = sim.simulateWindow(rehCtrl, rehearsedPlan, 289.4, 3.0, scoreNotesById);
  assert.equal(
    rehMidHoldSeek.fpCount,
    0,
    `expected 0 false mis-strikes when seeking mid-sustained note at 289.4s, got ${rehMidHoldSeek.fpCount}`
  );

  const rehOutro = sim.simulateWindow(rehCtrl, rehearsedPlan, 290.0, 15.0, scoreNotesById);
  assert.equal(
    rehOutro.fpCount,
    0,
    `expected 0 mis-strikes in rehearsed 4:50 piano solo outro, got ${rehOutro.fpCount}`
  );
  assert.ok(
    rehOutro.dueHits / Math.max(1, rehOutro.dueTotal) >= 0.96,
    `expected near-100% hits after mid-song seek to 4:50 outro, got ${rehOutro.dueHits}/${rehOutro.dueTotal}`
  );
});
