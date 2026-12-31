"""Independent physical monitor, unwrapped planar lap counter, and observation types
for single-hand Dex5-S Baoding ball rotation (`TODO.md` — 独立小实验：单手盘双球).

Enforces strict physical honesty:
  - Fixed wrist, `nu == 22` finger actuators, `neq == 0` equality constraints.
  - Zero external forces (`qfrc_applied == 0`, `xfrc_applied == 0`), zero ball state writes.
  - Independent lap counter projects fixed-ID `(ball_a - ball_b)` onto the palm plane,
    unwraps signed angle frame-by-frame (reverse motion deducts), pauses and resets
    angle baseline whenever planar projection shrinks below `min_proj_ratio * (2R)`
    (preventing vertical stacking, in-place spin, or back-and-forth oscillation from
    faking swaps or laps).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import mujoco
import numpy as np

from scene.build_baoding_scene import (
    DEFAULT_BALL_RADIUS_M,
    DEFAULT_PALM_POS,
    DEFAULT_PALM_RPY,
    DEFAULT_SHELL_FRICTION,
    DEFAULT_SILICONE_FRICTION,
    DEFAULT_WOOD_DENSITY_KG_M3,
    DEFAULT_WOOD_FRICTION,
    build_baoding_mjcf,
    compute_wood_ball_mass_kg,
    default_ball_initial_positions,
)
from src.physics import (
    CONTROL_DT,
    CONTROL_HZ,
    JOINT_LIMIT_TOLERANCE_RAD,
    SIM_TIMESTEP_S,
    StribeckFriction,
)

SUBSTEPS_PER_CTRL = int(round(CONTROL_DT / SIM_TIMESTEP_S))  # 10 substeps @ 2 ms = 20 ms (50 Hz)

# Planar projection threshold ratio relative to 2R:
# When d_xy < 1.35 * R (i.e. < 0.675 * 2R, vertical tilt > ~47.5 deg), balls are partially stacked;
# angle accumulation pauses and re-anchors baseline once planar separation recovers.
MIN_PLANAR_PROJ_TO_RADIUS = 1.35

# Drop detection bounds in palm-local frame (meters)
DROP_MIN_LOCAL_Z_M = -0.005
DROP_MAX_ABS_LOCAL_X_M = 0.072
DROP_MIN_LOCAL_Y_M = -0.015
DROP_MAX_LOCAL_Y_M = 0.155
MAX_AIRBORNE_NO_CONTACT_S = 0.25


@dataclass(frozen=True)
class BaodingConfig:
    ball_radius_m: float = DEFAULT_BALL_RADIUS_M
    wood_density_kg_m3: float = DEFAULT_WOOD_DENSITY_KG_M3
    wood_friction: tuple[float, float, float] = DEFAULT_WOOD_FRICTION
    silicone_friction: tuple[float, float, float] = DEFAULT_SILICONE_FRICTION
    shell_friction: tuple[float, float, float] = DEFAULT_SHELL_FRICTION
    palm_pos: tuple[float, float, float] = DEFAULT_PALM_POS
    palm_rpy: tuple[float, float, float] = DEFAULT_PALM_RPY
    ball_a_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ball_b_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_direction: int = +1  # +1: CCW in palm-up XY (+X thumb -> +Y finger roots -> -X pinky -> -Y heel)

    ball_b_radius_m: float | None = None

    @property
    def radius_b(self) -> float:
        return self.ball_radius_m if self.ball_b_radius_m is None else self.ball_b_radius_m


@dataclass(frozen=True)
class BaodingObservation:
    """Read-only sensor snapshot passed to policy `step(t, obs)` at 50 Hz."""

    t: float
    ball_radius_m: float
    hand_qpos: Mapping[str, float]
    hand_qvel: Mapping[str, float]
    # Ball positions and linear velocities in palm-local frame (x: +thumb/-pinky, y: +fingers/-heel, z: +up)
    ball_a_pos_palm: tuple[float, float, float]
    ball_b_pos_palm: tuple[float, float, float]
    ball_a_vel_palm: tuple[float, float, float]
    ball_b_vel_palm: tuple[float, float, float]
    # Tactile contact flags per anatomical region for Ball A and Ball B
    ball_a_contacts: tuple[str, ...]
    ball_b_contacts: tuple[str, ...]
    balls_touching: bool
    ball_b_radius_m: float


@dataclass
class BaodingMetrics:
    duration_s: float
    survived_s: float
    dropped: bool
    drop_reason: str
    ball_radius_m: float
    ball_mass_g: float
    ball_b_radius_m: float
    ball_b_mass_g: float
    target_direction: int
    net_angle_deg: float
    signed_progress_deg: float
    max_signed_progress_deg: float
    total_abs_angle_deg: float
    reverse_deducted_deg: float
    stack_pause_steps: int
    ball_ball_contact_steps: int
    hold_5s_pass: bool
    swap_once_pass: bool
    three_laps_pass: bool
    completed_half_turns: int
    completed_full_laps: int
    swap_time_s: float | None
    lap_times_s: list[float] = field(default_factory=list)
    mean_sec_per_lap: float | None = None
    max_penetration_m: float = 0.0
    joint_limit_violations: int = 0
    solver_warnings: int = 0
    cheat_violation: str = ""


def load_baoding_model(cfg: BaodingConfig = BaodingConfig()) -> mujoco.MjModel:
    base_a, _ = default_ball_initial_positions(cfg.ball_radius_m, cfg.palm_pos, cfg.palm_rpy)
    _, base_b = default_ball_initial_positions(cfg.radius_b, cfg.palm_pos, cfg.palm_rpy)
    # Apply local perturbation offsets rotated into world frame
    from scene.build_scene import quat_rot, rpy_to_quat

    p_quat = np.array(rpy_to_quat(list(cfg.palm_rpy)))
    off_a = quat_rot(p_quat, np.array(cfg.ball_a_offset_local, dtype=np.float64))
    off_b = quat_rot(p_quat, np.array(cfg.ball_b_offset_local, dtype=np.float64))
    pos_a = tuple(float(base_a[i] + off_a[i]) for i in range(3))
    pos_b = tuple(float(base_b[i] + off_b[i]) for i in range(3))

    xml = build_baoding_mjcf(
        ball_radius_m=cfg.ball_radius_m,
        ball_b_radius_m=cfg.radius_b,
        wood_density_kg_m3=cfg.wood_density_kg_m3,
        wood_friction=cfg.wood_friction,
        silicone_friction=cfg.silicone_friction,
        shell_friction=cfg.shell_friction,
        palm_pos=cfg.palm_pos,
        palm_rpy=cfg.palm_rpy,
        ball_a_pos=pos_a,
        ball_b_pos=pos_b,
        meshdir="assets",
    )
    return mujoco.MjModel.from_xml_string(xml)


def _classify_hand_geom(gname: str) -> str:
    for region in ("palm", "thumb", "index", "middle", "ring", "little"):
        if region in gname:
            return region
    return "other"


class BaodingLapJudge:
    """Independent physical judge & unwrapped planar phase-angle lap counter."""

    def __init__(self, model: mujoco.MjModel, cfg: BaodingConfig = BaodingConfig()):
        self.model = model
        self.cfg = cfg

        # Structural honesty audit on model itself
        self.cheat_violation = ""
        if model.neq != 0:
            self.cheat_violation = f"Forbidden equality constraints: neq={model.neq}"
        elif model.nu != 22:
            self.cheat_violation = f"Expected exactly 22 finger actuators, got nu={model.nu}"

        self.palm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")
        self.ball_a_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball_a")
        self.ball_b_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball_b")
        self.ball_a_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_a_geom")
        self.ball_b_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_b_geom")
        self.floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        ball_a_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_a_free")
        ball_b_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_b_free")
        self.ball_a_qpos_adr = int(model.jnt_qposadr[ball_a_jnt])
        self.ball_b_qpos_adr = int(model.jnt_qposadr[ball_b_jnt])
        self.ball_a_dof_adr = int(model.jnt_dofadr[ball_a_jnt])
        self.ball_b_dof_adr = int(model.jnt_dofadr[ball_b_jnt])

        self.geom_region: dict[int, str] = {}
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gid not in (self.ball_a_gid, self.ball_b_gid, self.floor_gid):
                self.geom_region[gid] = _classify_hand_geom(gname)

        self.hand_joints: list[tuple[str, int, int, float, float]] = []
        self.act_by_joint: dict[str, int] = {}
        for aid in range(model.nu):
            jid = int(model.actuator_trnid[aid, 0])
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            self.act_by_joint[jname] = aid
            qadr = int(model.jnt_qposadr[jid])
            dadr = int(model.jnt_dofadr[jid])
            lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            self.hand_joints.append((jname, qadr, dadr, lo, hi))

        self.min_proj_dist_m = MIN_PLANAR_PROJ_TO_RADIUS * (cfg.ball_radius_m + cfg.radius_b) / 2

        # Runtime state
        self.prev_theta: float | None = None
        self.net_angle_rad: float = 0.0
        self.total_abs_angle_rad: float = 0.0
        self.reverse_deducted_rad: float = 0.0
        self.max_signed_progress_rad: float = 0.0
        self.stack_pause_steps: int = 0
        self.ball_ball_contact_steps: int = 0

        self.dropped: bool = False
        self.drop_reason: str = ""
        self.survived_s: float = 0.0
        self.no_contact_time_a: float = 0.0
        self.no_contact_time_b: float = 0.0

        self.swap_time_s: float | None = None
        self.lap_times_s: list[float] = []

        self.max_penetration_m: float = 0.0
        self.joint_limit_violations: int = 0
        self.solver_warnings: int = 0

        self.last_contacts_a: tuple[str, ...] = ()
        self.last_contacts_b: tuple[str, ...] = ()
        self.last_balls_touching: bool = False

    def initialize_hand_pose(self, data: mujoco.MjData, init_joints: Mapping[str, float]) -> None:
        """Set initial finger joint angles at t=0 BEFORE dropping/settling the free balls."""
        for jname, qadr, _, lo, hi in self.hand_joints:
            val = float(np.clip(init_joints.get(jname, 0.0), lo, hi))
            data.qpos[qadr] = val
            data.ctrl[self.act_by_joint[jname]] = val
        mujoco.mj_forward(self.model, data)

    def apply_targets(self, data: mujoco.MjData, targets: Mapping[str, float]) -> None:
        for jname, _, _, lo, hi in self.hand_joints:
            if jname in targets:
                aid = self.act_by_joint[jname]
                data.ctrl[aid] = float(np.clip(targets[jname], lo, hi))

    def palm_local_ball_state(
        self, data: mujoco.MjData
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_palm = data.xmat[self.palm_bid].reshape(3, 3)
        p_palm = data.xpos[self.palm_bid]
        rel_a = r_palm.T @ (data.xpos[self.ball_a_bid] - p_palm)
        rel_b = r_palm.T @ (data.xpos[self.ball_b_bid] - p_palm)
        vel_a = r_palm.T @ data.qvel[self.ball_a_dof_adr : self.ball_a_dof_adr + 3]
        vel_b = r_palm.T @ data.qvel[self.ball_b_dof_adr : self.ball_b_dof_adr + 3]
        return rel_a, rel_b, vel_a, vel_b

    def build_observation(self, data: mujoco.MjData) -> BaodingObservation:
        rel_a, rel_b, vel_a, vel_b = self.palm_local_ball_state(data)
        hq = {jn: float(data.qpos[qa]) for jn, qa, _, _, _ in self.hand_joints}
        hv = {jn: float(data.qvel[da]) for jn, _, da, _, _ in self.hand_joints}
        return BaodingObservation(
            t=float(data.time),
            ball_radius_m=self.cfg.ball_radius_m,
            ball_b_radius_m=self.cfg.radius_b,
            hand_qpos=hq,
            hand_qvel=hv,
            ball_a_pos_palm=(float(rel_a[0]), float(rel_a[1]), float(rel_a[2])),
            ball_b_pos_palm=(float(rel_b[0]), float(rel_b[1]), float(rel_b[2])),
            ball_a_vel_palm=(float(vel_a[0]), float(vel_a[1]), float(vel_a[2])),
            ball_b_vel_palm=(float(vel_b[0]), float(vel_b[1]), float(vel_b[2])),
            ball_a_contacts=self.last_contacts_a,
            ball_b_contacts=self.last_contacts_b,
            balls_touching=self.last_balls_touching,
        )

    def observe_substep(self, data: mujoco.MjData, count_rotation: bool = True) -> None:
        t = float(data.time)

        # Runtime anti-cheat checks
        if not self.cheat_violation:
            if np.any(data.qfrc_applied != 0.0) or np.any(data.xfrc_applied != 0.0):
                self.cheat_violation = f"Non-zero external force injected at t={t:.3f}s"

        # Solver warning check
        warns = int(np.sum(data.warning.number))
        if warns > self.solver_warnings:
            self.solver_warnings = warns

        # Joint limit compliance check
        for _, qadr, _, lo, hi in self.hand_joints:
            q = float(data.qpos[qadr])
            if q < lo - JOINT_LIMIT_TOLERANCE_RAD or q > hi + JOINT_LIMIT_TOLERANCE_RAD:
                self.joint_limit_violations += 1

        # Contact inspection
        reg_a: set[str] = set()
        reg_b: set[str] = set()
        balls_touch = False
        floor_hit = ""

        for i in range(data.ncon):
            con = data.contact[i]
            pen = max(0.0, -float(con.dist))
            if pen > self.max_penetration_m:
                self.max_penetration_m = pen
            g1, g2 = int(con.geom1), int(con.geom2)
            pair = {g1, g2}
            if self.ball_a_gid in pair and self.ball_b_gid in pair:
                balls_touch = True
            elif self.ball_a_gid in pair:
                other = g2 if g1 == self.ball_a_gid else g1
                if other == self.floor_gid:
                    floor_hit = "ball_a hit floor"
                elif other in self.geom_region:
                    reg_a.add(self.geom_region[other])
            elif self.ball_b_gid in pair:
                other = g2 if g1 == self.ball_b_gid else g1
                if other == self.floor_gid:
                    floor_hit = "ball_b hit floor"
                elif other in self.geom_region:
                    reg_b.add(self.geom_region[other])

        self.last_contacts_a = tuple(sorted(reg_a))
        self.last_contacts_b = tuple(sorted(reg_b))
        self.last_balls_touching = balls_touch
        if balls_touch:
            self.ball_ball_contact_steps += 1

        if self.dropped:
            return

        rel_a, rel_b, _, _ = self.palm_local_ball_state(data)

        # Update airborne timer (allow initial 0.15 s settle onto palm at t=0)
        if t > 0.15:
            self.no_contact_time_a = 0.0 if (reg_a or balls_touch) else (self.no_contact_time_a + SIM_TIMESTEP_S)
            self.no_contact_time_b = 0.0 if (reg_b or balls_touch) else (self.no_contact_time_b + SIM_TIMESTEP_S)

        # Drop criteria
        reason = ""
        if floor_hit:
            reason = floor_hit
        else:
            for label, rel, nc_t in (
                ("ball_a", rel_a, self.no_contact_time_a),
                ("ball_b", rel_b, self.no_contact_time_b),
            ):
                if rel[2] < DROP_MIN_LOCAL_Z_M:
                    reason = f"{label} fell below palm plane (z={rel[2]*1000:.1f}mm)"
                    break
                if abs(rel[0]) > DROP_MAX_ABS_LOCAL_X_M:
                    side = "thumb(+X)" if rel[0] > 0 else "pinky(-X)"
                    reason = f"{label} rolled off {side} edge (x={rel[0]*1000:.1f}mm)"
                    break
                if rel[1] < DROP_MIN_LOCAL_Y_M:
                    reason = f"{label} rolled off wrist heel (y={rel[1]*1000:.1f}mm)"
                    break
                if rel[1] > DROP_MAX_LOCAL_Y_M:
                    reason = f"{label} rolled off fingertips (y={rel[1]*1000:.1f}mm)"
                    break
                if nc_t > MAX_AIRBORNE_NO_CONTACT_S:
                    reason = f"{label} lost hand contact for >{MAX_AIRBORNE_NO_CONTACT_S:.2f}s"
                    break

        if reason:
            self.dropped = True
            self.drop_reason = reason
            return

        self.survived_s = t
        if not count_rotation:
            return

        # Independent planar projection angle unwrap
        dx = float(rel_a[0] - rel_b[0])
        dy = float(rel_a[1] - rel_b[1])
        d_xy = math.hypot(dx, dy)

        if d_xy < self.min_proj_dist_m:
            # Pause accumulation and reset angle baseline to block vertical-stacking false counts
            self.stack_pause_steps += 1
            self.prev_theta = None
            return

        theta = math.atan2(dy, dx)
        if self.prev_theta is None:
            self.prev_theta = theta
            return

        dtheta = math.atan2(math.sin(theta - self.prev_theta), math.cos(theta - self.prev_theta))
        self.prev_theta = theta
        self.net_angle_rad += dtheta
        self.total_abs_angle_rad += abs(dtheta)

        signed_step = self.cfg.target_direction * dtheta
        if signed_step < 0.0:
            self.reverse_deducted_rad += abs(signed_step)

        signed_prog = self.cfg.target_direction * self.net_angle_rad
        if signed_prog > self.max_signed_progress_rad:
            self.max_signed_progress_rad = signed_prog

        if self.swap_time_s is None and signed_prog >= math.pi:
            self.swap_time_s = t

        next_lap_idx = len(self.lap_times_s) + 1
        if signed_prog >= next_lap_idx * (2.0 * math.pi):
            self.lap_times_s.append(t)

    def summarize(self, duration_s: float) -> BaodingMetrics:
        net_deg = math.degrees(self.net_angle_rad)
        signed_deg = self.cfg.target_direction * net_deg
        max_signed_deg = math.degrees(self.max_signed_progress_rad)
        abs_deg = math.degrees(self.total_abs_angle_rad)
        rev_deg = math.degrees(self.reverse_deducted_rad)

        healthy = (self.solver_warnings == 0) and (self.cheat_violation == "")
        no_drop = (not self.dropped) and healthy

        hold_5s = no_drop and (self.survived_s >= min(5.0, duration_s) - 1e-3) and (duration_s >= 5.0 - 1e-3)
        swap_once = no_drop and (signed_deg >= 180.0)
        three_laps = no_drop and (signed_deg >= 1080.0)

        half_turns = max(0, int(signed_deg // 180.0)) if no_drop else 0
        full_laps = max(0, int(signed_deg // 360.0)) if no_drop else 0

        mean_lap = None
        if self.lap_times_s:
            mean_lap = self.lap_times_s[-1] / len(self.lap_times_s)

        return BaodingMetrics(
            duration_s=duration_s,
            survived_s=self.survived_s,
            dropped=self.dropped,
            drop_reason=self.drop_reason,
            ball_radius_m=self.cfg.ball_radius_m,
            ball_b_radius_m=self.cfg.radius_b,
            ball_b_mass_g=compute_wood_ball_mass_kg(self.cfg.radius_b, self.cfg.wood_density_kg_m3) * 1000.0,
            ball_mass_g=compute_wood_ball_mass_kg(self.cfg.ball_radius_m, self.cfg.wood_density_kg_m3) * 1000.0,
            target_direction=self.cfg.target_direction,
            net_angle_deg=net_deg,
            signed_progress_deg=signed_deg,
            max_signed_progress_deg=max_signed_deg,
            total_abs_angle_deg=abs_deg,
            reverse_deducted_deg=rev_deg,
            stack_pause_steps=self.stack_pause_steps,
            ball_ball_contact_steps=self.ball_ball_contact_steps,
            hold_5s_pass=hold_5s,
            swap_once_pass=swap_once,
            three_laps_pass=three_laps,
            completed_half_turns=half_turns,
            completed_full_laps=full_laps,
            swap_time_s=self.swap_time_s,
            lap_times_s=list(self.lap_times_s),
            mean_sec_per_lap=mean_lap,
            max_penetration_m=self.max_penetration_m,
            joint_limit_violations=self.joint_limit_violations,
            solver_warnings=self.solver_warnings,
            cheat_violation=self.cheat_violation,
        )
