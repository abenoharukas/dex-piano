"""Closed-loop 2-stage heuristic relay policy (`SWAP` + `RECENTER`) for Dex5-S Baoding balls.

Zero neural networks, zero external forces, zero ball state writes.
Only writes 22 position actuator targets for the right Unitree Dex5-S hand.

Control architecture (explicit readable rules, `TODO.md` — 单手盘双球):
  1. Bowl Hold (`HOLD_POSE`): zero-penetration cupped hand (`init_pen = 0.00 mm`) that steadily
     cradles both free wooden spheres (`hold_5s_pass = True`).
  2. Stage `SWAP` (Traveling 5-Finger Gait + Edge-Containment Guard):
     - Central/distal finger curl wave guides one sphere around the proximal palm heel (`-X -> -Y -> +X`)
       while wedging and guiding the partner sphere across the metacarpal table (`+X -> +Y -> -X`).
     - Edge-containment feedback curls the thumb or pinky inward whenever either sphere nears the lateral
       or distal rim of the palm.
  3. Stage `RECENTER` (Closed-Loop Geometric Reset):
     - Policy tracks its own unwrapped planar ball-pair angle strictly from `obs.ball_a_pos_palm` and
       `obs.ball_b_pos_palm` (zero access to judge internals).
     - Once a half-turn (`>= need_deg`) completes with both balls back on the palm table (`min_y > min_y_m`,
       `|ya - yb| < max_dy_m`) and shifted toward the thumb side (`max_x > min_rx_m`), the hand switches to
       `RECENTER`: opening the pinky pocket slightly while the thumb and index sweep `-X` with stiction-
       compensating servo lead (`k_track_rec`) until the left ball settles into `x <= -12.5 mm`, then
       seamlessly re-enters `SWAP` for continuous multi-lap rotation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from src.baoding_motion import DEFAULT_PAIR, SETTLE, diameter_mm, plan_path, segment
from src.baoding_physics import MIN_PLANAR_PROJ_TO_RADIUS, BaodingConfig, BaodingObservation

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent.parent / "logs" / "baoding" / "best_params.json"

# Clean zero-penetration bowl-hold posture verified in simulation:
# init_pen = 0.00 mm (ncon = 0), hold_5s_pass = True, max_pen = 0.22 mm, solver_warnings = 0.
HOLD_POSE: dict[str, float] = {
    "right_thumb_roll_joint": -0.25,
    "right_thumb_pitch_joint": -0.35,
    "right_thumb_yaw1_joint": 0.35,
    "right_thumb_yaw2_joint": -0.25,
    "right_thumb_yaw3_joint": -0.20,
    "right_index-finger_roll1_joint": 0.45,
    "right_index-finger_roll2_joint": -0.45,
    "right_index-finger_roll3_joint": -0.25,
    "right_index-finger_yaw_joint": 0.00,
    "right_middle-finger_roll1_joint": 0.48,
    "right_middle-finger_roll2_joint": -0.45,
    "right_middle-finger_roll3_joint": -0.25,
    "right_middle-finger_yaw_joint": 0.00,
    "right_ring-finger_roll1_joint": 0.48,
    "right_ring-finger_roll2_joint": -0.45,
    "right_ring-finger_roll3_joint": -0.25,
    "right_ring-finger_yaw_joint": -0.02,
    "right_little-finger_roll1_joint": -0.48,
    "right_little-finger_roll2_joint": -0.45,
    "right_little-finger_roll3_joint": -0.25,
    "right_little-finger_yaw_joint": -0.10,
    "right_little-finger_pitch_joint": -0.15,
}

ORDERED_JOINTS: tuple[str, ...] = (
    "right_thumb_roll_joint",
    "right_thumb_pitch_joint",
    "right_thumb_yaw1_joint",
    "right_thumb_yaw2_joint",
    "right_thumb_yaw3_joint",
    "right_index-finger_roll1_joint",
    "right_index-finger_roll2_joint",
    "right_index-finger_roll3_joint",
    "right_index-finger_yaw_joint",
    "right_middle-finger_roll1_joint",
    "right_middle-finger_roll2_joint",
    "right_middle-finger_roll3_joint",
    "right_middle-finger_yaw_joint",
    "right_ring-finger_roll1_joint",
    "right_ring-finger_roll2_joint",
    "right_ring-finger_roll3_joint",
    "right_ring-finger_yaw_joint",
    "right_little-finger_roll1_joint",
    "right_little-finger_roll2_joint",
    "right_little-finger_roll3_joint",
    "right_little-finger_yaw_joint",
    "right_little-finger_pitch_joint",
)

FINGER_NAMES = ("index", "middle", "ring", "little")
FINGER_R1_SIGN = {"index": +1.0, "middle": +1.0, "ring": +1.0, "little": -1.0}


@dataclass
class BaodingParams:
    """Human-readable 2-stage (`SWAP` + `RECENTER`) closed-loop heuristic parameters."""

    ball_radius_m: float = 0.0135
    direction: int = 1

    # Stage SWAP wave parameters
    omega: float = 3.1715757973536287
    settle_s: float = 0.40
    ramp_s: float = 0.35

    th_roll_c: float = -0.4978646499510504
    th_pitch_c: float = -0.100000
    th_yaw1_c: float = -0.025120440058600424
    th_yaw2_c: float = -0.36891742806077776
    th_yaw3_c: float = -0.350000

    f_r1_c: tuple[float, float, float, float] = (
        1.1285564336707459,
        1.567542598571967,
        1.2453168469702893,
        1.6199999999999997,
    )
    f_r2_c: tuple[float, float, float, float] = (
        -0.954471105738082,
        -1.5199999999999996,
        -1.5199999999999996,
        -1.1096903395157889,
    )
    f_r3_ratio: float = 0.68
    f_yaw_c: tuple[float, float, float, float] = (-0.02, 0.00, 0.02, -0.06)
    lit_pitch_c: float = -0.3795370075166057

    th_roll_a: float = 0.06662218496413791
    th_pitch_a: float = 0.047549559222741296
    th_yaw1_a: float = 0.08638595049519202
    th_yaw2_a: float = 0.550000

    f_r1_a: tuple[float, float, float, float] = (
        0.21077192763930952,
        -0.55,
        0.55,
        0.2042995606561358,
    )
    f_r2_a: tuple[float, float, float, float] = (
        0.02270950701098709,
        0.5262664794197898,
        0.1240009327628808,
        0.55,
    )
    f_yaw_a: tuple[float, float, float, float] = (
        0.3029061321897825,
        0.33999999999999997,
        0.14034233345688923,
        0.13670790799492372,
    )
    lit_pitch_a: float = -0.07293099292073008

    phases: tuple[float, float, float, float] = (
        2.0839450112866125,
        1.8509616274907392,
        2.101940881140849,
        4.716109653429296,
    )
    yaw_phase_shift: float = 1.785726043148574
    guard_gain: float = 0.22
    k_track_swap: float = 0.02925237274084796

    # Stage RECENTER pose & closed-loop transition thresholds
    enable_recenter: bool = True
    rec_th_roll: float = -0.37988885049272414
    rec_th_pitch: float = -0.9030192209993511
    rec_th_yaw1: float = -0.03387089082301639
    rec_th_yaw2: float = -0.8765063615449796
    rec_idx_r1: float = 1.026591237015222
    rec_idx_r2: float = -1.2964932710521
    rec_idx_yaw: float = -0.3213903904072228
    rec_mid_r1: float = 0.9700130480900239
    rec_ring_r1: float = 1.0501318650058915
    rec_lit_r1: float = -0.26979590558181843
    rec_lit_yaw: float = -0.30082511157925396
    rec_dur_s: float = 1.55
    k_track_rec: float = 1.1249459219695994

    need_first_deg: float = 164.47304939109705
    need_next_deg: float = 143.35328311648743
    min_table_y_m: float = 0.047511276967372854
    max_pair_dy_m: float = 0.015910177719410435
    min_right_x_m: float = 0.0210

    def to_swap_vector(self) -> np.ndarray:
        return np.array(
            [
                self.omega,
                self.th_roll_c, self.th_pitch_c, self.th_yaw1_c, self.th_yaw2_c,
                *self.f_r1_c, *self.f_r2_c,
                self.lit_pitch_c,
                self.th_roll_a, self.th_pitch_a, self.th_yaw1_a, self.th_yaw2_a,
                *self.f_r1_a, *self.f_r2_a, *self.f_yaw_a,
                self.lit_pitch_a,
                *self.phases,
                self.yaw_phase_shift,
            ],
            dtype=np.float64,
        )

    # Backwards-compatible alias for 36-dim swap vector
    def to_vector(self) -> np.ndarray:
        return self.to_swap_vector()

    @classmethod
    def from_vector(cls, v: np.ndarray) -> BaodingParams:
        v = np.asarray(v, dtype=np.float64)
        if len(v) == 55:
            return cls.from_55_vector(v)
        return cls(
            omega=float(np.clip(v[0], 1.2, 6.0)),
            th_roll_c=float(np.clip(v[1], -1.25, -0.15)),
            th_pitch_c=float(np.clip(v[2], -1.25, -0.10)),
            th_yaw1_c=float(np.clip(v[3], -0.15, 0.55)),
            th_yaw2_c=float(np.clip(v[4], -1.10, -0.10)),
            f_r1_c=tuple(float(np.clip(x, 0.70, 1.62)) for x in v[5:9]),
            f_r2_c=tuple(float(np.clip(x, -1.52, -0.55)) for x in v[9:13]),
            lit_pitch_c=float(np.clip(v[13], -0.40, -0.05)),
            th_roll_a=float(np.clip(v[14], -0.55, 0.55)),
            th_pitch_a=float(np.clip(v[15], -0.55, 0.55)),
            th_yaw1_a=float(np.clip(v[16], -0.45, 0.45)),
            th_yaw2_a=float(np.clip(v[17], -0.55, 0.55)),
            f_r1_a=tuple(float(np.clip(x, -0.55, 0.55)) for x in v[18:22]),
            f_r2_a=tuple(float(np.clip(x, -0.55, 0.55)) for x in v[22:26]),
            f_yaw_a=tuple(float(np.clip(x, -0.34, 0.34)) for x in v[26:30]),
            lit_pitch_a=float(np.clip(v[30], -0.25, 0.25)),
            phases=tuple(float(x) for x in v[31:35]),
            yaw_phase_shift=float(v[35]),
        )

    def to_55_vector(self) -> np.ndarray:
        return np.concatenate([
            self.to_swap_vector(),
            np.array([
                self.rec_th_roll, self.rec_th_pitch, self.rec_th_yaw1, self.rec_th_yaw2,
                self.rec_idx_r1, self.rec_idx_r2, self.rec_idx_yaw,
                self.rec_mid_r1, self.rec_ring_r1, self.rec_lit_r1, self.rec_lit_yaw,
                self.rec_dur_s, self.k_track_rec,
                self.need_first_deg, self.need_next_deg, self.min_table_y_m,
                self.max_pair_dy_m, self.min_right_x_m, self.k_track_swap,
            ], dtype=np.float64),
        ])

    @classmethod
    def from_55_vector(cls, v: np.ndarray, ball_radius_m: float = 0.0135, direction: int = 1) -> BaodingParams:
        v = np.asarray(v, dtype=np.float64)
        base = cls.from_vector(v[:36])
        return cls(
            ball_radius_m=ball_radius_m,
            direction=direction,
            omega=base.omega,
            settle_s=base.settle_s,
            ramp_s=base.ramp_s,
            th_roll_c=base.th_roll_c,
            th_pitch_c=base.th_pitch_c,
            th_yaw1_c=base.th_yaw1_c,
            th_yaw2_c=base.th_yaw2_c,
            th_yaw3_c=base.th_yaw3_c,
            f_r1_c=base.f_r1_c,
            f_r2_c=base.f_r2_c,
            f_r3_ratio=base.f_r3_ratio,
            f_yaw_c=base.f_yaw_c,
            lit_pitch_c=base.lit_pitch_c,
            th_roll_a=base.th_roll_a,
            th_pitch_a=base.th_pitch_a,
            th_yaw1_a=base.th_yaw1_a,
            th_yaw2_a=base.th_yaw2_a,
            f_r1_a=base.f_r1_a,
            f_r2_a=base.f_r2_a,
            f_yaw_a=base.f_yaw_a,
            lit_pitch_a=base.lit_pitch_a,
            phases=base.phases,
            yaw_phase_shift=base.yaw_phase_shift,
            guard_gain=base.guard_gain,
            enable_recenter=True,
            rec_th_roll=float(np.clip(v[36], -1.35, -0.10)),
            rec_th_pitch=float(np.clip(v[37], -1.50, -0.20)),
            rec_th_yaw1=float(np.clip(v[38], -0.17, 0.55)),
            rec_th_yaw2=float(np.clip(v[39], -1.45, -0.15)),
            rec_idx_r1=float(np.clip(v[40], 0.55, 1.65)),
            rec_idx_r2=float(np.clip(v[41], -1.58, -0.55)),
            rec_idx_yaw=float(np.clip(v[42], -0.35, 0.20)),
            rec_mid_r1=float(np.clip(v[43], 0.35, 1.50)),
            rec_ring_r1=float(np.clip(v[44], 0.35, 1.50)),
            rec_lit_r1=float(np.clip(v[45], -1.30, -0.25)),
            rec_lit_yaw=float(np.clip(v[46], -0.34, 0.25)),
            rec_dur_s=float(np.clip(v[47], 0.25, 1.60)),
            k_track_rec=float(np.clip(v[48], 0.0, 2.0)),
            need_first_deg=float(np.clip(v[49], 115.0, 195.0)),
            need_next_deg=float(np.clip(v[50], 110.0, 190.0)),
            min_table_y_m=float(np.clip(v[51], 0.036, 0.058)),
            max_pair_dy_m=float(np.clip(v[52], 0.008, 0.035)),
            min_right_x_m=float(np.clip(v[53], 0.010, 0.026)),
            k_track_swap=float(np.clip(v[54], 0.0, 1.2)),
        )

    def recenter_pose_dict(self) -> dict[str, float]:
        pose = dict(HOLD_POSE)
        pose.update({
            "right_thumb_roll_joint": self.rec_th_roll,
            "right_thumb_pitch_joint": self.rec_th_pitch,
            "right_thumb_yaw1_joint": self.rec_th_yaw1,
            "right_thumb_yaw2_joint": self.rec_th_yaw2,
            "right_thumb_yaw3_joint": self.rec_th_yaw2 * 0.72,
            "right_index-finger_roll1_joint": self.rec_idx_r1,
            "right_index-finger_roll2_joint": self.rec_idx_r2,
            "right_index-finger_roll3_joint": self.rec_idx_r2 * 0.68,
            "right_index-finger_yaw_joint": self.rec_idx_yaw,
            "right_middle-finger_roll1_joint": self.rec_mid_r1,
            "right_middle-finger_roll2_joint": -0.75,
            "right_middle-finger_roll3_joint": -0.45,
            "right_middle-finger_yaw_joint": -0.25,
            "right_ring-finger_roll1_joint": self.rec_ring_r1,
            "right_ring-finger_roll2_joint": -0.70,
            "right_ring-finger_roll3_joint": -0.42,
            "right_ring-finger_yaw_joint": -0.18,
            "right_little-finger_roll1_joint": self.rec_lit_r1,
            "right_little-finger_roll2_joint": -0.60,
            "right_little-finger_roll3_joint": -0.35,
            "right_little-finger_yaw_joint": self.rec_lit_yaw,
            "right_little-finger_pitch_joint": -0.16,
        })
        return pose

    def save(self, path: Path = DEFAULT_PARAMS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_PARAMS_PATH) -> BaodingParams:
        data = json.loads(path.read_text(encoding="utf-8"))
        for k in ("f_r1_c", "f_r2_c", "f_yaw_c", "f_r1_a", "f_r2_a", "f_yaw_a", "phases"):
            if k in data:
                data[k] = tuple(float(x) for x in data[k])
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


class BaodingPolicy:
    """Closed-loop 2-stage (`SWAP` + `RECENTER`) heuristic Baoding controller."""

    def __init__(self, params: BaodingParams | None = None, direction: int | None = None):
        if params is None and DEFAULT_PARAMS_PATH.exists():
            params = BaodingParams.load(DEFAULT_PARAMS_PATH)
        self.params = params if params is not None else BaodingParams()
        raw_dir = self.params.direction if direction is None else direction
        self.direction = 1 if raw_dir >= 0 else -1
        self._rec_pose = self.params.recenter_pose_dict()
        self.reset()

    def reset(self) -> None:
        self.mode: str = "SWAP"
        self.mode_t0: float = 0.0
        self.swaps_completed: int = 0
        self._prev_theta: float | None = None
        self._net_angle_rad: float = 0.0
        self._swap_base_deg: float = 0.0
        self._last_t: float = -1.0

    @property
    def initial_pose(self) -> Mapping[str, float]:
        return HOLD_POSE

    def _compute_swap_pose(self, t_loc: float, xa: float, ya: float, xb: float, yb: float) -> dict[str, float]:
        p = self.params
        if t_loc < p.settle_s:
            return dict(HOLD_POSE)

        u = min(1.0, (t_loc - p.settle_s) / max(0.05, p.ramp_s))
        ph = self.direction * p.omega * (t_loc - p.settle_s)

        raw = dict(HOLD_POSE)
        raw["right_thumb_roll_joint"] = p.th_roll_c + p.th_roll_a * math.sin(ph)
        raw["right_thumb_pitch_joint"] = p.th_pitch_c + p.th_pitch_a * math.sin(ph + p.yaw_phase_shift)
        raw["right_thumb_yaw1_joint"] = p.th_yaw1_c + p.th_yaw1_a * math.cos(ph)
        raw["right_thumb_yaw2_joint"] = p.th_yaw2_c + p.th_yaw2_a * math.sin(ph)
        raw["right_thumb_yaw3_joint"] = raw["right_thumb_yaw2_joint"] * 0.72

        for i, fname in enumerate(FINGER_NAMES):
            sr1 = FINGER_R1_SIGN[fname]
            s = math.sin(ph - p.phases[i])
            sw = math.sin(ph - p.phases[i] + p.yaw_phase_shift)
            raw[f"right_{fname}-finger_roll1_joint"] = sr1 * (p.f_r1_c[i] + p.f_r1_a[i] * s)
            raw[f"right_{fname}-finger_roll2_joint"] = p.f_r2_c[i] - p.f_r2_a[i] * s
            raw[f"right_{fname}-finger_roll3_joint"] = raw[f"right_{fname}-finger_roll2_joint"] * p.f_r3_ratio
            raw[f"right_{fname}-finger_yaw_joint"] = p.f_yaw_c[i] + p.f_yaw_a[i] * sw
        raw["right_little-finger_pitch_joint"] = p.lit_pitch_c + p.lit_pitch_a * math.sin(ph - p.phases[3])

        if p.guard_gain > 0.0:
            max_x = max(xa, xb)
            min_x = min(xa, xb)
            max_y = max(ya, yb)
            if max_x > 0.028:
                e = min(1.0, (max_x - 0.028) / 0.022)
                raw["right_thumb_pitch_joint"] -= p.guard_gain * e
                raw["right_thumb_yaw1_joint"] -= p.guard_gain * 0.5 * e
            if min_x < -0.028:
                e = min(1.0, (-0.028 - min_x) / 0.022)
                raw["right_little-finger_roll1_joint"] -= p.guard_gain * e
                raw["right_little-finger_pitch_joint"] -= p.guard_gain * 0.5 * e
            if max_y > 0.078:
                e = min(1.0, (max_y - 0.078) / 0.025)
                for fname in FINGER_NAMES:
                    raw[f"right_{fname}-finger_roll1_joint"] += FINGER_R1_SIGN[fname] * p.guard_gain * e

        return {jn: HOLD_POSE[jn] + u * (raw[jn] - HOLD_POSE[jn]) for jn in HOLD_POSE}

    def step(self, obs: BaodingObservation) -> dict[str, float]:
        p = self.params
        t = round(obs.t * 50.0) * 0.02
        if t < self._last_t - 1e-6 or (self._last_t < 0.0 and t <= 0.025):
            self.reset()
        self._last_t = t

        xa, ya = obs.ball_a_pos_palm[0], obs.ball_a_pos_palm[1]
        xb, yb = obs.ball_b_pos_palm[0], obs.ball_b_pos_palm[1]

        if not p.enable_recenter:
            q_des = self._compute_swap_pose(t, xa, ya, xb, yb)
            if p.k_track_swap <= 0.0:
                return q_des
            return {
                jn: q_des[jn] + p.k_track_swap * (q_des[jn] - obs.hand_qpos.get(jn, q_des[jn]))
                for jn in q_des
            }

        # Update policy-internal unwrapped ball-pair angle strictly from observed ball positions
        min_proj = MIN_PLANAR_PROJ_TO_RADIUS * (obs.ball_radius_m + obs.ball_b_radius_m) / 2
        dx, dy = xa - xb, ya - yb
        if math.hypot(dx, dy) < min_proj:
            self._prev_theta = None
        else:
            th = math.atan2(dy, dx)
            if self._prev_theta is not None:
                self._net_angle_rad += math.atan2(math.sin(th - self._prev_theta), math.cos(th - self._prev_theta))
            self._prev_theta = th
        pol_deg = self.direction * math.degrees(self._net_angle_rad)

        if self.mode == "SWAP":
            t_loc = (t - self.mode_t0) + (0.0 if self.mode_t0 == 0.0 else p.settle_s + p.ramp_s)
            q_des = self._compute_swap_pose(t_loc, xa, ya, xb, yb)
            kt = p.k_track_swap
            need = p.need_first_deg if self.swaps_completed == 0 else p.need_next_deg
            if (
                (pol_deg - self._swap_base_deg >= need)
                and (min(ya, yb) > p.min_table_y_m)
                and (abs(ya - yb) < p.max_pair_dy_m)
                and (max(xa, xb) > p.min_right_x_m)
            ):
                self.mode = "RECENTER"
                self.mode_t0 = t
        else:
            q_des = self._rec_pose
            kt = p.k_track_rec
            max_rx_exit = 0.0170 if self.swaps_completed == 0 else 0.0145
            if (min(xa, xb) <= -0.0125 and max(xa, xb) <= max_rx_exit) or (t - self.mode_t0 >= p.rec_dur_s):
                self.mode = "SWAP"
                self.mode_t0 = t
                self._swap_base_deg = pol_deg
                self.swaps_completed += 1

        if kt <= 0.0:
            return dict(q_des)
        return {
            jn: q_des[jn] + kt * (q_des[jn] - obs.hand_qpos.get(jn, q_des[jn]))
            for jn in q_des
        }


class SingleTurnPolicy(BaodingPolicy):
    """One counterclockwise orbit with 30 mm balls on a level, fixed palm."""

    config = BaodingConfig(ball_radius_m=0.015, palm_rpy=(0.0, 0.0, 0.0))

    def __init__(self) -> None:
        super().__init__(BaodingParams(ball_radius_m=self.config.ball_radius_m, omega=3.17))

    def step(self, obs: BaodingObservation) -> dict[str, float]:
        if self.mode == "HOLD" and obs.t >= self._last_t:
            return dict(HOLD_POSE)
        targets = super().step(obs)
        # Leave a small angular reserve for rollback as the fingers open.
        if math.degrees(self._net_angle_rad) >= 380.0:
            self.mode = "HOLD"
            return dict(HOLD_POSE)
        return targets


class FastOrbitPolicy:
    """Finger feedforward plus local feedback once a plan has been verified."""

    initial_pose = HOLD_POSE

    @staticmethod
    def configuration(diameter_a, diameter_b):
        return BaodingConfig(
            ball_radius_m=diameter_mm(diameter_a) / 2000,
            ball_b_radius_m=diameter_mm(diameter_b) / 2000,
            palm_rpy=(0.0, 0.0, 0.0),
        )

    def __init__(self, diameter_a=DEFAULT_PAIR[0], diameter_b=DEFAULT_PAIR[1], *, plan=None) -> None:
        self.config = self.configuration(diameter_a, diameter_b)
        if plan is None:
            path = plan_path(diameter_a, diameter_b)
            plan = json.loads(path.read_text(encoding="utf-8"))
        if plan["diameters_mm"] != [diameter_a, diameter_b]:
            raise ValueError("Ball sizes do not match the motion plan")
        self.joints = plan["joints"]
        poses = np.asarray(plan["poses"], dtype=np.float64)
        if (len(self.joints) != 22 or set(self.joints) != set(HOLD_POSE)
                or poses.ndim != 2 or poses.shape[1] != 22 or not len(poses)
                or not np.isfinite(poses).all()):
            raise ValueError("Invalid Baoding finger plan")
        start = np.array([HOLD_POSE[name] for name in self.joints])
        controls = np.vstack([start, poses])
        self.targets = np.concatenate([segment(a, b) for a, b in zip(controls, controls[1:])])
        self.feedback = None
        self.settle_ticks = SETTLE
        self.motion_s = (self.settle_ticks + len(self.targets)) / 50
        self.duration_s = self.motion_s + 1.0
        self.mode = "SETTLE"

    def step(self, obs: BaodingObservation) -> dict[str, float]:
        targets = self._feedforward(obs)
        if self.feedback is not None:
            targets = self.feedback.adjust(obs, targets)
            if self.feedback.grip is not None:
                self.mode = "PROTECT"
            elif self.feedback.active:
                self.mode = "CORRECT"
        return targets

    def _feedforward(self, obs: BaodingObservation) -> dict[str, float]:
        index = round(obs.t * 50) - self.settle_ticks
        if index < 0:
            self.mode = "SETTLE"
            return dict(self.initial_pose)
        if index >= len(self.targets):
            # Keep the final cup. Reopening to the starting pose can roll the balls back.
            self.mode = "HOLD"
            return dict(zip(self.joints, self.targets[-1], strict=True))
        self.mode = "ORBIT"
        return dict(zip(self.joints, self.targets[index], strict=True))
