# Heuristic Rules Registry, Policy Footprint & Interpretability Report

Zero neural networks, zero gradient-trained weights, zero human demonstrations.
Every planning, inverse-kinematics, execution, feedback, and rehearsal rule in `heuristic-dexhand` is deterministic, physically grounded, and mapped to an explicit trigger condition, action, scope, and regression test case.

---

## 1. Explicit Heuristic Rule Registry

### A. Stage 2 & 6 — Bimanual Hand-Splitting & Beam-Search DP Rules (`src/fingering.py`, `src/ik.py`)

| Rule ID | Trigger Condition | Action | Scope | Regression Case |
| :--- | :--- | :--- | :--- | :--- |
| `DP1_BIMANUAL_GAP` | `world_wx_right - world_wx_left < 0.118 m` during simultaneous cluster or unilateral pass | Reject overlapping split in DP; push idle hand outward by `>= 118 mm` | All bimanual pieces & wide leaps | `11_bimanual_accompaniment.mid`, `06_octave_leaps.mid` |
| `DP2_FRONT_APRON_CHORD` | Multi-note chord (`>= 2` notes) on 3-axis translational wrist (`yaw = 0`) | Prioritize co-planar front-apron fingers `2-3-4-5` (`wy <= 22 mm` white, `wy <= 38 mm` mixed W/B) over human `1-3-5` | All 2-to-4 note single-hand chords | `05_dyads_and_triads.mid`, `test_stages2_to_6.py` |
| `DP3_THUMB_BULGE_OFFSET` | Thumb assigned to any white or black key | Shift effective pad contact reference `4.2 mm` toward outer thumb edge so wrist sits `4.2 mm` inward | Right & Left thumb strikes | `02_g_d_major_black_keys.mid`, `03_chromatic_scale.mid` |
| `DP4_BLACK_KEY_ERGONOMICS` | Single-note strike on black key (`is_black == True`) | Prefer long fingers `2/3/4` (`index/middle/ring`); add `+0.70` cost to `thumb/little` | Chromatic & sharp/flat key signatures | `02_g_d_major_black_keys.mid`, `03_chromatic_scale.mid` |
| `DP5_SAME_FINGER_FAST_REPEAT` | Consecutive same-pitch strike (`prev.pitch == cur.pitch`) | Reward keeping identical `(hand, finger)` (`Δwx = 0 mm`, `-0.75` cost) per Stage 0 `125 ms` empirical scan | Rapid repeated notes (`125–250 ms` IOI) | `04_repeated_notes.mid` |
| `DP6_3D_WRIST_TRAVEL_SLACK` | Required 3D rail settling time `0.070 + ||Δw||_{xy}/1.35 > available_dt` | Penalize time-slack deficit (`18.0 * deficit / 0.10 s`) + 3D travel including Y thumb shuttles | Fast scales, leaps, thumb-to-finger transitions | `01_c_major_scale.mid`, `08_twinkle_twinkle.mid` |
| `DP7_SUSTAINED_VOICE_HOLD` | Active note `prev.end_s > cluster_t + 40 ms` on same hand | Lock `prev` `(finger, pitch)` inside DLS chord IK while remaining fingers strike moving voices | Polyphonic 2-voice passages | `test_stages2_to_6.py::test_bimanual_dp_and_adaptive_mode` |

---

### B. Stage 3 & 6 — 50 Hz Trajectory Compilation & Runtime Sensor Feedback (`src/pianist_policy.py`)

| Rule ID | Trigger Condition | Action | Scope | Regression Case |
| :--- | :--- | :--- | :--- | :--- |
| `EX1_LIFT_BEFORE_GLIDE` | Next cluster on same hand requires wrist shift `||Δw|| > 4 mm` | Bound preceding note `release_end_s` before glide window; depart waypoint only at `release_end_s - 8 ms` | All position shifts & thumb transitions | `09_ode_to_joy.mid`, `10_jingle_bells.mid` |
| `EX2_CHORD_CURL_SEQUENCE` | Multi-note chord (`>= 2` simultaneous fingers on one hand) | Pre-shape `yaw` & `roll2/roll3` arch `55 ms` early while holding `roll1` lifted; on release, lift `roll1` before uncurling `roll2/roll3` | Mixed white/black chords | `05_dyads_and_triads.mid` |
| `EX3_VELOCITY_RAMP_CURVE` | Target MIDI `velocity` in `1..127` | Map `v_norm` to `attack_ramp_s ∈ [34, 102] ms` and `press_scale ∈ [0.76, 1.12]`, adjusting actuation lead proportionally | Dynamic `pp` to `ff` phrasing | `07_velocity_dynamics.mid` |
| `EX4_PHYSICAL_PEDAL_LEAD` | CC64 `PedalEvent` (`value >= 64` engage, `< 64` release) | Advance `act_sustain_pedal` target by calibrated `52 ms` mechanical pedal travel time; audio/judge read physical `qpos` only | Sustain-pedaled passages | `12_sustain_pedal_etude.mid` |
| `FB1_WRIST_ARRIVAL_GATE` | `|wx_actual - wx_cmd| + 0.7*|wy_actual - wy_cmd| > 10 mm` during initial `45 ms` of Attack | Clamp downward flexion blend `u <= 0.25` (hovering above black keys) until rail catches up | Multi-octave leaps & perturbations | `06_octave_leaps.mid` (`--perturb`) |
| `FB2_KEY_REBOUND_GATE` | `observation.key_qpos[pitch - 21] > 1.15 * RELEASE_ANGLE_RAD` at Attack onset | Hold finger at `READY` (`u = 0.0`) for up to `32 ms` so spring finishes resetting escapement | Rapid `125 ms` repeats & `-20%` soft spring perturbation | `04_repeated_notes.mid` |
| `FB3_NON_PRESSING_HAND_YIELD` | Live `world_wx_right - world_wx_left < 118 mm` | Yield only the transiting (non-pressing) hand so a depressed finger is never shoved sideways into a neighbor key | Close middle-register bimanual handoffs | `12_sustain_pedal_etude.mid` |

---

### C. Stage 4 — Nominal-Model Automatic Rehearsal Rules (`src/rehearsal.py`)

| Rule ID | Trigger Condition | Action | Scope | Regression Case |
| :--- | :--- | :--- | :--- | :--- |
| `R1_NO_CONTACT` | Missed note with nominal peak hinge angle `< 0.003 rad` | Recenter pad XY (`dy_trim_m +2..3 mm`) and advance onset by `22 ms` | High-speed shifts | `06_octave_leaps.mid` |
| `R2_SUB_THRESHOLD` | Missed note with `0.003 <= peak_angle < 0.026 rad` | Increase `press_scale +0.12` (`<= 1.26`) and lower `dz_trim_m -1.2 mm` | Soft `pp` notes & stiff-key boundary | `07_velocity_dynamics.mid` |
| `R3_TIMING_AND_VEL_TRIM` | Matched note `|e_on| > 10 ms` or `|e_vel| > 16` | Shift `onset_trim_s -= clamp(0.55 * e_on, +-45 ms)` and adjust `attack_ramp_s` / `press_scale` | All matched notes (bounded 3 rounds) | `10_jingle_bells.mid`, `07_velocity_dynamics.mid` |
| `R4_NEIGHBOR_FALSE_TRIGGER` | Unmatched physical Note-On within `+-120 ms` and `+-40 mm` | Nudge active finger `yaw_trim_rad +-0.05 rad` & `dx_trim_m +-1.8 mm` away from grazed neighbor, lift `dz +1.8 mm` | Narrow black keys & triads | `05_dyads_and_triads.mid` |
| `R5_MISSED_REPEAT` | Missed repeat (`IOI <= 320 ms`) where inter-strike min angle `> 0.85 * RELEASE_ANGLE_RAD` | Increase predecessor `early_release_trim_s +32 ms` and shorten `attack_ramp_s` by `16%` | `125 ms` rapid repeats | `04_repeated_notes.mid` |
| `R6_CHORD_DESYNC` | Simultaneous chord (`>= 2` notes) onset spread `> 16 ms` | Apply per-finger `onset_trim_s` offset relative to target chord onset while keeping shared wrist | Multi-finger chords | `05_dyads_and_triads.mid`, `11_bimanual_accompaniment.mid` |
| `R7_LATE_LEAP` | Missed/late note following `> 120 mm` wrist shift on same hand | Advance predecessor `early_release_trim_s +30 ms` for earlier look-ahead wrist departure | Cross-octave leaps | `06_octave_leaps.mid` |

> **Monotonic Safety Invariant**: Every rehearsal round evaluates `(physics_violations, missed + false_triggers, onset_mae_ms, vel_mae)` on an independent nominal `MjModel` within `EVAL_CONFIG.max_rehearsal_sim_steps = 250,000`. Any candidate that fails to strictly improve this lexicographic objective is rolled back immediately. Zero state is carried across pieces.

---

## 2. Policy Code Footprint Breakdown

| Module | Role | Approximate Size |
| :--- | :--- | :--- |
| `src/pianist_policy.py` | 50 Hz 10-finger state machine, velocity curve, pedal compiler & sensor feedback | ~23 KB |
| `src/ik.py` | Damped Least-Squares 3D silicone-pad Jacobian IK & phalanx clearance checker | ~19 KB |
| `src/fingering.py` | Bimanual hand-splitting & Beam-Search (`K=12`) dynamic programming planner | ~21 KB |
| `src/rehearsal.py` | Bounded 7-rule nominal MuJoCo rehearsal engine with monotonic rollback | ~19 KB |
| **Total Strategy Code** | **Readable, commented, zero-neural-net Python (`0 B` neural weights)** | **~82 KB** |

---

## 3. Stage 5 & 6 Empirical Module Ablation (`benchmarks/dev/`, 12 Pieces / 313 Notes)

Reproduced via `make ablation` (`scripts/run_ablation.py` -> `logs/ablation_dev.json`):

| Configuration | Pieces Passed | Note Recall | False Triggers | Mean Onset MAE | Mean Velocity MAE | Solver Warnings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full_policy` (All Modules ON)** | **`11 / 12`** | **`310 / 313 (99.0%)`** | **`2`** | **`7.7 ms`** | **`18.7`** | **`0`** |
| `no_rehearsal` (Disable Stage 4 Rehearsal) | `10 / 12` | `305 / 313 (97.4%)` | `6` | `21.7 ms` | `19.5` | `0` |
| `no_feedback` (Disable Stage 3 50Hz Gates + Rehearsal) | `9 / 12` | `303 / 313 (96.8%)` | `7` | `19.9 ms` | `19.1` | `0` |
| `no_dp_search` (Greedy `K=1` instead of Beam-DP) | `8 / 12` | `304 / 313 (97.1%)` | `7` | `22.9 ms` | `19.5` | `0` |
| `no_calibration` (Un-calibrated Fixed Lead Latency) | `9 / 12` | `297 / 313 (94.9%)` | `8` | `42.5 ms` | `21.3` | `0` |
| `single_hand_only` (Right Hand Only, No Left Hand) | `10 / 12` | `294 / 313 (93.9%)` | `2` | `8.1 ms` | `17.4` | `0` |

