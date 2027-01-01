import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import loadMujoco from '@mujoco/mujoco';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, '..');

test('Chiquitita (ABBA) zero-shot raw MIDI compiles and physically plays in MuJoCo WASM without pre-rehearsal', async (t) => {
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
  assert.equal(entry.zeroShot, true);
  assert.equal(entry.midiUrl, 'sim/piano/midis/chiquitita_abba.mid');
  assert.equal(entry.planUrl, undefined, 'zero-shot entry must not depend on a pre-rehearsed planUrl');

  const { parseStandardMidi } = await vite.ssrLoadModule('/src/piano/midiParser.ts');
  const { compileMidiInBrowser } = await vite.ssrLoadModule('/src/piano/browserPlanner.ts');
  const { ClosedLoopPianistController } = await vite.ssrLoadModule('/src/piano/policy.ts');
  const { StribeckFriction } = await vite.ssrLoadModule('/src/mujoco/stribeck.ts');
  const constants = await vite.ssrLoadModule('/src/piano/constants.ts');

  const midiBuf = fs.readFileSync(path.join(webDir, 'public', entry.midiUrl));
  const ab = midiBuf.buffer.slice(midiBuf.byteOffset, midiBuf.byteOffset + midiBuf.byteLength);
  const ikTable = JSON.parse(fs.readFileSync(path.join(webDir, 'public/sim/piano/ik_table.json'), 'utf8'));
  const sysid = JSON.parse(fs.readFileSync(path.join(webDir, 'public/sim/assets/dex5s_sysid_v2.json'), 'utf8'));
  const manifest = JSON.parse(fs.readFileSync(path.join(webDir, 'public/sim/assets/manifest.json'), 'utf8'));
  const pianoXml = fs.readFileSync(path.join(webDir, 'public/sim/scene/dex5s_piano_88.xml'), 'utf8');

  const score = parseStandardMidi(ab, 0.8);
  assert.equal(score.notes.length, 2333);

  const plan = compileMidiInBrowser(score, ikTable);
  assert.equal(plan.actions.length, 1734);
  assert.ok(plan.actions.some((a) => a.hand === 'left'));
  assert.ok(plan.actions.some((a) => a.hand === 'right'));

  // Verify real physical strikes on the iconic 4:49 (289s..300s) piano solo outro via MuJoCo WASM
  const mujoco = await loadMujoco();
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
      mujoco.FS.writeFile(vp, new Uint8Array(fs.readFileSync(path.join(webDir, 'public/sim/assets', rel))));
    }
  }
  ensureDir('/working/scene/dex5s_piano_88.xml');
  mujoco.FS.writeFile('/working/scene/dex5s_piano_88.xml', pianoXml);

  const model = mujoco.MjModel.mj_loadXML('/working/scene/dex5s_piano_88.xml');
  const data = new mujoco.MjData(model);
  const friction = new StribeckFriction(mujoco, model, sysid);
  const controller = new ClosedLoopPianistController(plan, ikTable.safeBounds);

  const OBJ_JNT = mujoco.mjtObj.mjOBJ_JOINT.value;
  const jointQadr = new Map();
  const jointDadr = new Map();
  const actByJoint = new Map();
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
  }
  const keyQadr = new Int32Array(constants.NUM_KEYS);
  for (let i = 0; i < constants.NUM_KEYS; i++) {
    keyQadr[i] = jointQadr.get(`joint_${constants.KEY_METAS[i].name}`) ?? -1;
  }

  // Seek directly to t = 289.0s (iconic piano solo outro) and run 10 seconds
  data.time = 289.0;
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
  setJ('wrist_x', 0.14);
  setJ('wrist_y', 0.02);
  setJ('wrist_z', 0.02);
  setJ('left_wrist_x', 0.15);
  setJ('left_wrist_y', 0.02);
  setJ('left_wrist_z', 0.02);
  mujoco.mj_forward(model, data);

  const keyPressed = new Uint8Array(constants.NUM_KEYS);
  const keyQposBuf = new Float64Array(constants.NUM_KEYS);
  let outroStrikes = 0;

  for (let tick = 0; tick < 500; tick++) {
    const rHand = {};
    for (const jn of Object.keys(constants.FROZEN_IDLE_JOINTS)) rHand[jn] = qpos[jointQadr.get(jn)];
    const lHand = {};
    for (const jn of Object.keys(constants.FROZEN_LEFT_IDLE_JOINTS)) lHand[jn] = qpos[jointQadr.get(jn)];
    for (let i = 0; i < constants.NUM_KEYS; i++) keyQposBuf[i] = qpos[keyQadr[i]];

    const targets = controller.step(data.time, {
      t: data.time,
      wristQpos: [qpos[jointQadr.get('wrist_x')], qpos[jointQadr.get('wrist_y')], qpos[jointQadr.get('wrist_z')]],
      wristQvel: [qvel[jointDadr.get('wrist_x')], qvel[jointDadr.get('wrist_y')], qvel[jointDadr.get('wrist_z')]],
      handQpos: rHand,
      leftWristQpos: [qpos[jointQadr.get('left_wrist_x')], qpos[jointQadr.get('left_wrist_y')], qpos[jointQadr.get('left_wrist_z')]],
      leftWristQvel: [qvel[jointDadr.get('left_wrist_x')], qvel[jointDadr.get('left_wrist_y')], qvel[jointDadr.get('left_wrist_z')]],
      leftHandQpos: lHand,
      keyQpos: keyQposBuf,
    });

    const setAct = (nm, val) => {
      const aid = actByJoint.get(nm);
      if (aid !== undefined) ctrl[aid] = val;
    };
    setAct('wrist_x', targets.wrist[0]);
    setAct('wrist_y', targets.wrist[1]);
    setAct('wrist_z', targets.wrist[2]);
    setAct('left_wrist_x', targets.leftWrist[0]);
    setAct('left_wrist_y', targets.leftWrist[1]);
    setAct('left_wrist_z', targets.leftWrist[2]);
    for (const [k, v] of Object.entries(targets.joints)) setAct(k, v);
    for (const [k, v] of Object.entries(targets.leftJoints)) setAct(k, v);

    for (let s = 0; s < constants.SUBSTEPS_PER_CTRL; s++) {
      friction.stepUpdate(model, data);
      mujoco.mj_step(model, data);
      for (let i = 0; i < constants.NUM_KEYS; i++) {
        const q = qpos[keyQadr[i]];
        if (!keyPressed[i] && q >= constants.PRESS_ANGLE_RAD) {
          keyPressed[i] = 1;
          outroStrikes++;
        } else if (keyPressed[i] && q < constants.RELEASE_ANGLE_RAD) {
          keyPressed[i] = 0;
        }
      }
    }
  }

  assert.ok(outroStrikes >= 30, `expected >=30 physical strikes in 10s outro window, got ${outroStrikes}`);
  data.delete();
  model.delete();
});
