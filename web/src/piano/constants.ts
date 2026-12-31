/**
 * Shared 88-key piano geometry, physical hysteresis thresholds, and Dex5-S neutral poses
 * aligned 1-to-1 with `src/physics.py` and `src/protocol.py`.
 */

export const CONTROL_HZ = 50.0;
export const CONTROL_DT = 1.0 / CONTROL_HZ; // 0.02 s
export const SIM_TIMESTEP_S = 0.002;
export const SUBSTEPS_PER_CTRL = 10;

export const WHITE_PITCH = 0.0235;
export const LEFT_ORIGIN_X_M = -14 * WHITE_PITCH; // -0.3290 m (C2)

export const MIDI_MIN = 21; // A0
export const MIDI_MAX = 108; // C8
export const NUM_KEYS = 88;

export const PRESS_ANGLE_RAD = 0.026;
export const RELEASE_ANGLE_RAD = 0.011;

export const PEDAL_MAX_RAD = 0.20;
export const PEDAL_ENGAGE_RAD = 0.095;
export const PEDAL_RELEASE_RAD = 0.055;

export const MIN_BIMANUAL_WRIST_GAP_M = 0.118;

export const INITIAL_WRIST: [number, number, number] = [0.0, 0.0, 0.01];
export const INITIAL_LEFT_WRIST: [number, number, number] = [0.0, 0.0, 0.01];

export type HandSide = 'right' | 'left';
export type FingerName = 'thumb' | 'index' | 'middle' | 'ring' | 'little';
export const FINGERS: readonly FingerName[] = ['thumb', 'index', 'middle', 'ring', 'little'];

const NOTE_NAMES = ['C', 'Cs', 'D', 'Ds', 'E', 'F', 'Fs', 'G', 'Gs', 'A', 'As', 'B'] as const;
const DISPLAY_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;
const IS_BLACK = [false, true, false, true, false, false, true, false, true, false, true, false] as const;

export interface KeyMeta {
  midi: number;
  name: string; // XML key name e.g. Cs4
  displayName: string; // e.g. C#4
  x: number; // world X in meters (C4 = 0.0)
  isBlack: boolean;
  whiteIndex: number; // 0..51 for white keys, or nearest white index for layout
}

export const KEY_METAS: KeyMeta[] = [];
export const MIDI_TO_META = new Map<number, KeyMeta>();

{
  let wIdx = 0;
  const C4_WHITE_IDX = 23;
  for (let midi = MIDI_MIN; midi <= MIDI_MAX; midi++) {
    const pc = midi % 12;
    const oct = Math.floor(midi / 12) - 1;
    const name = `${NOTE_NAMES[pc]}${oct}`;
    const displayName = `${DISPLAY_NAMES[pc]}${oct}`;
    const isBlack = IS_BLACK[pc];
    const x = isBlack
      ? (wIdx - 0.5 - C4_WHITE_IDX) * WHITE_PITCH
      : (wIdx - C4_WHITE_IDX) * WHITE_PITCH;
    const meta: KeyMeta = { midi, name, displayName, x, isBlack, whiteIndex: wIdx };
    KEY_METAS.push(meta);
    MIDI_TO_META.set(midi, meta);
    if (!isBlack) wIdx++;
  }
}

export function omegaToMidiVelocity(angularVelRadS: number): number {
  const qd = Math.max(0, angularVelRadS);
  const norm = 1.0 - Math.exp(-qd / 0.62);
  const midiV = Math.round(1 + 126 * Math.min(1, Math.max(0, norm * 1.14)));
  return Math.max(1, Math.min(127, midiV));
}

export const FROZEN_IDLE_JOINTS: Record<string, number> = {
  right_thumb_pitch_joint: -0.10,
  right_thumb_roll_joint: -0.25,
  right_thumb_yaw1_joint: 0.45,
  right_thumb_yaw2_joint: -0.10,
  right_thumb_yaw3_joint: -0.10,
  'right_index-finger_roll1_joint': 0.06,
  'right_index-finger_yaw_joint': 0.0,
  'right_index-finger_roll2_joint': -0.52,
  'right_index-finger_roll3_joint': -0.38,
  'right_middle-finger_roll1_joint': 0.06,
  'right_middle-finger_yaw_joint': 0.0,
  'right_middle-finger_roll2_joint': -0.52,
  'right_middle-finger_roll3_joint': -0.38,
  'right_ring-finger_roll1_joint': 0.06,
  'right_ring-finger_yaw_joint': 0.0,
  'right_ring-finger_roll2_joint': -0.52,
  'right_ring-finger_roll3_joint': -0.38,
  'right_little-finger_pitch_joint': -0.08,
  'right_little-finger_roll1_joint': -0.06,
  'right_little-finger_yaw_joint': 0.0,
  'right_little-finger_roll2_joint': -0.52,
  'right_little-finger_roll3_joint': -0.38,
};

export const FROZEN_LEFT_IDLE_JOINTS: Record<string, number> = {
  left_thumb_pitch_joint: -0.10,
  left_thumb_roll_joint: -0.25,
  left_thumb_yaw1_joint: -0.45,
  left_thumb_yaw2_joint: 0.10,
  left_thumb_yaw3_joint: 0.10,
  'left_index-finger_roll1_joint': -0.06,
  'left_index-finger_yaw_joint': 0.0,
  'left_index-finger_roll2_joint': -0.52,
  'left_index-finger_roll3_joint': -0.38,
  'left_middle-finger_roll1_joint': -0.06,
  'left_middle-finger_yaw_joint': 0.0,
  'left_middle-finger_roll2_joint': -0.52,
  'left_middle-finger_roll3_joint': -0.38,
  'left_ring-finger_roll1_joint': -0.06,
  'left_ring-finger_yaw_joint': 0.0,
  'left_ring-finger_roll2_joint': -0.52,
  'left_ring-finger_roll3_joint': -0.38,
  'left_little-finger_pitch_joint': 0.08,
  'left_little-finger_roll1_joint': -0.06,
  'left_little-finger_yaw_joint': 0.0,
  'left_little-finger_roll2_joint': -0.52,
  'left_little-finger_roll3_joint': -0.38,
};

export function fingerJointKeys(hand: HandSide, finger: FingerName): string[] {
  if (finger === 'thumb') {
    return [
      `${hand}_thumb_pitch_joint`,
      `${hand}_thumb_roll_joint`,
      `${hand}_thumb_yaw1_joint`,
      `${hand}_thumb_yaw2_joint`,
      `${hand}_thumb_yaw3_joint`,
    ];
  }
  if (finger === 'little') {
    return [
      `${hand}_little-finger_pitch_joint`,
      `${hand}_little-finger_roll1_joint`,
      `${hand}_little-finger_yaw_joint`,
      `${hand}_little-finger_roll2_joint`,
      `${hand}_little-finger_roll3_joint`,
    ];
  }
  return [
    `${hand}_${finger}-finger_roll1_joint`,
    `${hand}_${finger}-finger_yaw_joint`,
    `${hand}_${finger}-finger_roll2_joint`,
    `${hand}_${finger}-finger_roll3_joint`,
  ];
}
