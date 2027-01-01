import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('rapid wrist commands match Python rail() during a jump and at rest', async (t) => {
  const vite = await createServer({
    configFile: false,
    server: { middlewareMode: true, ws: false, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => vite.close());
  const { RapidMotionController } = await vite.ssrLoadModule('/src/piano/rapidPolicy.ts');
  const controller = new RapidMotionController({
    rightRail: [[0.12, 0.01, 0.015]],
    leftRail: [[-0.229, 0.02, 0.01]],
    rightJoints: [[]], leftJoints: [[]], pedals: [0],
  });
  const targets = controller.step(0, {
    wristQpos: [0.1, 0.02, 0.01],
    wristQvel: [0.4, -0.1, 0.2],
    leftWristQpos: [0.1, 0.02, 0.01],
    leftWristQvel: [0, 0, 0],
  });

  // Reference outputs from src/rapid_piano.py with offsets 0 and -0.329 m.
  const expected = [0.18037383177570088, -0.023457943925233645, 0.028584615384615382,
                    0.1, 0.02, 0.0132];
  const actual = [...targets.wrist, ...targets.leftWrist];
  expected.forEach((value, i) => {
    assert.ok(Math.abs(actual[i] - value) < 1e-12, `axis ${i}: ${actual[i]} != ${value}`);
  });
});
