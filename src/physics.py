"""Shared MuJoCo physics utilities: 88-key geometry, Unitree Stribeck dynamic friction,
model fingerprinting, physical perturbations, and hysteresis key event detection.

Aligned with Unitree Dex5-S SysID v2 (`assets/dex5s_right/dex5s_sysid_v2.json`)
and Trinkle23897's independent evaluation protocol (`unitree/eval.py`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCENE_88_PATH = ROOT / "scene" / "dex5s_piano_88.xml"
SYSID_V2_PATH = ROOT / "assets" / "dex5s_right" / "dex5s_sysid_v2.json"

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
SIM_TIMESTEP_S = 0.002

# Acoustic 88-key geometry constants (meters)
WHITE_W = 0.0225
WHITE_PITCH = 0.0235
WHITE_L = 0.150
WHITE_H = 0.020
KEY_DIP = 0.010
BLACK_W = 0.012
BLACK_L = 0.095
BLACK_H = 0.012

MIDI_MIN = 21   # A0
MIDI_MAX = 108  # C8
NUM_KEYS = 88

# Physical key rear-hinge hysteresis thresholds (radians)
PRESS_ANGLE_RAD = 0.026    # ~3.9 mm front-edge dip (hammer escapement)
RELEASE_ANGLE_RAD = 0.011  # ~1.6 mm front-edge dip (damper return)

# Physical sustain pedal damper hysteresis thresholds (radians; actuator range 0..0.20 rad)
PEDAL_MAX_RAD = 0.20
PEDAL_ENGAGE_RAD = 0.095
PEDAL_RELEASE_RAD = 0.055

# Left hand rail origin offset in world X (-14 white keys = C2 = -0.3290 m)
LEFT_ORIGIN_X_M = -14 * 0.0235

# Frozen physics health thresholds
MAX_PENETRATION_LIMIT_M = 0.0040   # 4.0 mm
JOINT_LIMIT_TOLERANCE_RAD = 0.006  # 0.006 rad solver compliance margin

_NOTE_NAMES = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")
_IS_BLACK = (False, True, False, True, False, False, True, False, True, False, True, False)

# Build 88-key bidirectional lookup tables (Middle C = C4 = MIDI 60 at x = 0.0)
KEY_INFO: dict[str, tuple[int, float, bool]] = {}
MIDI_TO_KEY: dict[int, str] = {}
_w_idx = 0
_C4_WHITE_IDX = 23
for _midi in range(MIDI_MIN, MIDI_MAX + 1):
    _pc = _midi % 12
    _oct = (_midi // 12) - 1
    _name = f"{_NOTE_NAMES[_pc]}{_oct}"
    if _IS_BLACK[_pc]:
        _kx = (_w_idx - 0.5 - _C4_WHITE_IDX) * WHITE_PITCH
        KEY_INFO[_name] = (_midi, _kx, True)
    else:
        _kx = (_w_idx - _C4_WHITE_IDX) * WHITE_PITCH
        KEY_INFO[_name] = (_midi, _kx, False)
        _w_idx += 1
    MIDI_TO_KEY[_midi] = _name

ALL_KEYS: tuple[str, ...] = tuple(KEY_INFO.keys())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_model_fingerprint(
    scene_path: Path = SCENE_88_PATH,
    sysid_path: Path = SYSID_V2_PATH,
    friction_mode: str = "stribeck",
) -> dict[str, object]:
    """Compute versioned cryptographic fingerprint of scene + dynamics model.

    Any change to the MJCF XML, SysID JSON, friction mode, or control rate
    changes `fingerprint_sha256` and invalidates old calibration tables.
    """
    scene_hash = sha256_file(scene_path)
    sysid_hash = sha256_file(sysid_path)
    payload = {
        "scene_file": scene_path.name,
        "scene_sha256": scene_hash,
        "sysid_file": sysid_path.name,
        "sysid_sha256": sysid_hash,
        "friction_mode": friction_mode,
        "control_hz": CONTROL_HZ,
        "sim_timestep_s": SIM_TIMESTEP_S,
        "press_angle_rad": PRESS_ANGLE_RAD,
        "release_angle_rad": RELEASE_ANGLE_RAD,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["fingerprint_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


class StribeckFriction:
    """Unitree Dex5-S Stribeck joint friction updater (`unitree/eval.py` formula).

    Updates `model.dof_frictionloss` before every `mujoco.mj_step`:
        frictionloss = dynamic + (static - dynamic) * exp(-(qvel / speed)^2)
    Supports both `right_*` and `left_*` Dex5-S hand joints.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        sysid_path: Path = SYSID_V2_PATH,
        mode: str = "stribeck",
    ):
        if mode not in ("stribeck", "static", "scaled_static"):
            raise ValueError(f"Unsupported friction mode: {mode}")
        self.mode = mode
        raw = json.loads(sysid_path.read_text(encoding="utf-8"))
        self.speed = float(raw.get("friction_transition_speed", 0.05))

        by_suffix: dict[str, dict[str, float]] = {}
        for entry in raw["joints"]:
            uname = entry["name"]  # e.g. right_index_finger_roll1_joint
            hname = uname.replace("_finger_", "-finger_")
            fitted = entry["fitted"]
            for nm in (uname, hname):
                if nm.startswith("right_"):
                    by_suffix[nm[len("right_"):]] = fitted

        dof_ids: list[int] = []
        statics: list[float] = []
        dynamics: list[float] = []

        for jid in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if not jname:
                continue
            suffix = None
            if jname.startswith("right_"):
                suffix = jname[len("right_"):]
            elif jname.startswith("left_"):
                suffix = jname[len("left_"):]
            if suffix is None or suffix not in by_suffix:
                continue

            fitted = by_suffix[suffix]
            dof_ids.append(int(model.jnt_dofadr[jid]))
            statics.append(float(fitted["friction"]))
            dynamics.append(float(fitted["dynamic_friction"]))

        self.dof_ids = np.array(dof_ids, dtype=np.int32)
        self.static = np.array(statics, dtype=np.float64)
        self.dynamic = np.array(dynamics, dtype=np.float64)
        self.diff = self.static - self.dynamic
        self.apply_initial(model)

    def apply_initial(self, model: mujoco.MjModel) -> None:
        if len(self.dof_ids) == 0:
            return
        if self.mode == "scaled_static":
            model.dof_frictionloss[self.dof_ids] = 0.1 * self.static
        else:
            model.dof_frictionloss[self.dof_ids] = self.static

    def step_update(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if len(self.dof_ids) == 0 or self.mode != "stribeck":
            return
        qvel = data.qvel[self.dof_ids]
        model.dof_frictionloss[self.dof_ids] = self.dynamic + self.diff * np.exp(
            -((qvel / self.speed) ** 2)
        )


def omega_to_midi_velocity(angular_vel_rad_s: float) -> int:
    """Map downward key angular speed (rad/s) at escapement to MIDI velocity 1..127."""
    qd = max(0.0, float(angular_vel_rad_s))
    # Empirical physical dynamic range on 88-key hinged action:
    # ~0.12 rad/s (pp, vel ~22) .. ~0.70 rad/s (mf, vel ~82) .. ~1.30 rad/s (ff, vel 127)
    norm = 1.0 - np.exp(-qd / 0.62)
    midi_v = int(round(1.0 + 126.0 * min(1.0, max(0.0, float(norm) * 1.14))))
    return max(1, min(127, midi_v))


def omega_to_unit_velocity(angular_vel_rad_s: float) -> float:
    return round(omega_to_midi_velocity(angular_vel_rad_s) / 127.0, 4)


@dataclass(frozen=True)
class PerturbationSpec:
    name: str = "nominal"
    stiffness_scale: float = 1.0
    damping_scale: float = 1.0
    keybed_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)


def build_perturbation_suite(seed: int = 20261230) -> list[PerturbationSpec]:
    """Standard Stage 1 physical perturbation suite (analogous to +10% pen diameter).

    Tests +-20% key return spring stiffness and +-1.5 mm 3D keybed shifts.
    """
    rng = np.random.default_rng(seed)
    rand_stiff = float(rng.uniform(0.82, 1.18))
    rand_off = tuple(float(x) for x in rng.uniform(-0.0015, 0.0015, size=3))
    return [
        PerturbationSpec(name="stiffness_plus_20pct", stiffness_scale=1.20),
        PerturbationSpec(name="stiffness_minus_20pct", stiffness_scale=0.80),
        PerturbationSpec(name="keybed_shift_pos_1p5mm", keybed_offset_xyz=(0.0015, 0.0012, 0.0010)),
        PerturbationSpec(name="keybed_shift_neg_1p5mm", keybed_offset_xyz=(-0.0015, -0.0012, -0.0010)),
        PerturbationSpec(
            name=f"combined_seeded_{seed}",
            stiffness_scale=round(rand_stiff, 4),
            damping_scale=round(float(rng.uniform(0.88, 1.12)), 4),
            keybed_offset_xyz=tuple(round(v, 5) for v in rand_off),  # type: ignore[arg-type]
        ),
    ]


def apply_perturbation(model: mujoco.MjModel, spec: PerturbationSpec) -> None:
    """Mutate a freshly loaded judge MjModel in-place with hidden physical perturbations."""
    if spec.name == "nominal":
        return

    # Scale spring stiffness and damping on all piano key joints
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jname and jname.startswith("joint_"):
            model.jnt_stiffness[jid] *= spec.stiffness_scale
            dof = model.jnt_dofadr[jid]
            model.dof_damping[dof] *= spec.damping_scale

    # Shift keybed body in world frame (up to +-1.5 mm)
    kb_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "piano_keybed")
    if kb_id >= 0:
        model.body_pos[kb_id, 0] += spec.keybed_offset_xyz[0]
        model.body_pos[kb_id, 1] += spec.keybed_offset_xyz[1]
        model.body_pos[kb_id, 2] += spec.keybed_offset_xyz[2]


@dataclass
class PhysicalKeyEvent:
    time_s: float
    key: str
    midi: int
    event: str  # "on" or "off"
    angle_rad: float
    angular_vel: float
    midi_velocity: int
    unit_velocity: float
    contact_sources: tuple[str, ...] = ()


@dataclass
class PhysicalPedalEvent:
    time_s: float
    engaged: bool
    angle_rad: float


@dataclass
class PhysicsHealthStats:
    max_penetration_m: float = 0.0
    joint_limit_violations: int = 0
    solver_warnings: int = 0
    silicone_key_contacts: int = 0
    non_silicone_key_contacts: int = 0
    bimanual_hand_collisions: int = 0
    unexpected_contact_pairs: set[str] = field(default_factory=set)

    @property
    def passed(self) -> bool:
        return (
            self.solver_warnings == 0
            and self.joint_limit_violations == 0
            and self.bimanual_hand_collisions == 0
            and self.max_penetration_m <= MAX_PENETRATION_LIMIT_M
        )


class PhysicalPianoMonitor:
    """Substep-level physical key event detector & physics health monitor."""

    def __init__(
        self,
        model: mujoco.MjModel,
        keys: tuple[str, ...] | list[str] = ALL_KEYS,
        press_angle_rad: float = PRESS_ANGLE_RAD,
        release_angle_rad: float = RELEASE_ANGLE_RAD,
    ):
        self.model = model
        self.keys = tuple(keys)
        self.press_angle_rad = press_angle_rad
        self.release_angle_rad = release_angle_rad

        self.key_qadr: dict[str, int] = {}
        self.key_vadr: dict[str, int] = {}
        self.geom_to_key: dict[int, str] = {}
        for k in self.keys:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{k}")
            if jid >= 0:
                self.key_qadr[k] = int(model.jnt_qposadr[jid])
                self.key_vadr[k] = int(model.jnt_dofadr[jid])
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{k}")
            if gid >= 0:
                self.geom_to_key[gid] = k

        self.geom_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
            for g in range(model.ngeom)
        ]

        self.hand_jids = [
            j
            for j in range(model.njnt)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(
                ("right_", "left_")
            )
        ]

        self.key_pressed: dict[str, bool] = {k: False for k in self.key_qadr}
        self.events: list[PhysicalKeyEvent] = []
        self.pedal_events: list[PhysicalPedalEvent] = []
        self.damper_engaged: bool = False
        p_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "sustain_pedal")
        self.pedal_qadr: int | None = int(model.jnt_qposadr[p_jid]) if p_jid >= 0 else None
        self.health = PhysicsHealthStats()
        self._active_key_contacts: dict[str, set[str]] = {k: set() for k in self.key_qadr}
        self.current_key_contacts: tuple[tuple[int, str], ...] = ()

    def observe_substep(
        self,
        data: mujoco.MjData,
        on_event: Callable[[PhysicalKeyEvent], None] | None = None,
    ) -> None:
        m = self.model

        # 1. Solver warnings (any warning -> FAIL in official evaluation)
        for w in data.warning:
            if w.number > 0:
                self.health.solver_warnings += int(w.number)

        # 2. Contact inspection & provenance tracking
        step_contacts_by_key: dict[str, set[str]] = {}
        obs_contacts: list[tuple[int, str]] = []
        for ci in range(data.ncon):
            con = data.contact[ci]
            if con.dist < 0.0:
                pen = float(-con.dist)
                if pen > self.health.max_penetration_m:
                    self.health.max_penetration_m = pen

            g1, g2 = int(con.geom1), int(con.geom2)
            n1, n2 = self.geom_names[g1], self.geom_names[g2]
            if (
                con.dist <= 0.0
                and ((n1.startswith("right_") and n2.startswith("left_"))
                     or (n1.startswith("left_") and n2.startswith("right_")))
            ):
                self.health.bimanual_hand_collisions += 1
                self.health.unexpected_contact_pairs.add(f"{n1}<->{n2}")

            k1 = self.geom_to_key.get(g1)
            k2 = self.geom_to_key.get(g2)
            if k1 is not None or k2 is not None:
                key_name = k1 if k1 is not None else k2  # type: ignore[assignment]
                other_gid = g2 if k1 is not None else g1
                other_name = self.geom_names[other_gid]
                if con.dist <= 1e-5:
                    step_contacts_by_key.setdefault(key_name, set()).add(other_name)
                    self._active_key_contacts[key_name].add(other_name)
                    if key_name in KEY_INFO:
                        obs_contacts.append((KEY_INFO[key_name][0], other_name))
                    if "silicone" in other_name:
                        self.health.silicone_key_contacts += 1
                    else:
                        self.health.non_silicone_key_contacts += 1
                        self.health.unexpected_contact_pairs.add(f"{key_name}<->{other_name}")

        self.current_key_contacts = tuple(sorted(set(obs_contacts)))

        # 3. Hand joint limit check
        for jid in self.hand_jids:
            if m.jnt_limited[jid]:
                lo, hi = m.jnt_range[jid]
                q = float(data.qpos[m.jnt_qposadr[jid]])
                if q < lo - JOINT_LIMIT_TOLERANCE_RAD or q > hi + JOINT_LIMIT_TOLERANCE_RAD:
                    self.health.joint_limit_violations += 1

        # 4. Physical sustain pedal damper hysteresis check (never triggers Note-On)
        t_now = round(float(data.time), 4)
        if self.pedal_qadr is not None:
            qp = float(data.qpos[self.pedal_qadr])
            if not self.damper_engaged and qp >= PEDAL_ENGAGE_RAD:
                self.damper_engaged = True
                self.pedal_events.append(PhysicalPedalEvent(time_s=t_now, engaged=True, angle_rad=round(qp, 5)))
            elif self.damper_engaged and qp <= PEDAL_RELEASE_RAD:
                self.damper_engaged = False
                self.pedal_events.append(PhysicalPedalEvent(time_s=t_now, engaged=False, angle_rad=round(qp, 5)))

        # 5. Key hysteresis Note-On / Note-Off detection
        for k, qadr in self.key_qadr.items():
            q = float(data.qpos[qadr])
            qd = float(data.qvel[self.key_vadr[k]])
            midi = KEY_INFO[k][0] if k in KEY_INFO else -1

            if not self.key_pressed[k] and q >= self.press_angle_rad:
                self.key_pressed[k] = True
                sources = tuple(sorted(
                    step_contacts_by_key.get(k) or self._active_key_contacts[k]
                ))
                mvel = omega_to_midi_velocity(qd)
                uvel = round(mvel / 127.0, 4)
                ev = PhysicalKeyEvent(
                    time_s=t_now,
                    key=k,
                    midi=midi,
                    event="on",
                    angle_rad=round(q, 5),
                    angular_vel=round(qd, 4),
                    midi_velocity=mvel,
                    unit_velocity=uvel,
                    contact_sources=sources,
                )
                self.events.append(ev)
                if on_event is not None:
                    on_event(ev)
            elif self.key_pressed[k] and q <= self.release_angle_rad:
                self.key_pressed[k] = False
                sources = tuple(sorted(self._active_key_contacts[k]))
                self._active_key_contacts[k].clear()
                ev = PhysicalKeyEvent(
                    time_s=t_now,
                    key=k,
                    midi=midi,
                    event="off",
                    angle_rad=round(q, 5),
                    angular_vel=round(qd, 4),
                    midi_velocity=0,
                    unit_velocity=0.0,
                    contact_sources=sources,
                )
                self.events.append(ev)
                if on_event is not None:
                    on_event(ev)
