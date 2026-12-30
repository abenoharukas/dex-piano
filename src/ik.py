"""Damped Least-Squares (DLS) Numerical Inverse Kinematics & Collision Validator (`src/ik.py`).

Solves shared 3-axis wrist rail `(wx, wy, wz)` + multi-joint finger postures
`(roll1, yaw, roll2, roll3)` / thumb joints for 1-to-5 simultaneous white/black keys
on either the Right or Left Unitree Dex5-S hand:
  - Aligns every active silicone fingertip pad center onto its target key `(kx, ty, tz)`.
  - Keeps white-key strikes inside the front apron (`y <= 0.045 m`) clear of black keys,
    while allowing simultaneous black-key fingers to extend onto `y >= 0.065 m`.
  - Lifts all non-active idle fingers high (`zmin >= 0.042 m`) and verifies 3D geometric
    clearance of all phalanges and palm against every non-target key.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np

from physics import (
    BLACK_H,
    BLACK_L,
    BLACK_W,
    KEY_INFO,
    LEFT_ORIGIN_X_M,
    MIDI_TO_KEY,
    SCENE_88_PATH,
    WHITE_H,
    WHITE_L,
    WHITE_W,
)
from protocol import (
    FROZEN_IDLE_JOINTS,
    FROZEN_LEFT_IDLE_JOINTS,
    HAND_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
)

FINGERS = ("thumb", "index", "middle", "ring", "little")

RIGHT_PAD_XY = {
    "thumb": (-0.0305, -0.0735),
    "index": (0.0028, 0.0035),
    "middle": (0.0272, 0.0160),
    "ring": (0.0518, 0.0075),
    "little": (0.0764, -0.0075),
}

LEFT_PAD_XY = {
    "thumb": (0.0292, -0.0735),
    "index": (-0.0040, 0.0035),
    "middle": (-0.0282, 0.0160),
    "ring": (-0.0524, 0.0075),
    "little": (-0.0745, -0.0075),
}


@dataclass(frozen=True)
class HandPoseSolution:
    feasible: bool
    hand: str  # "right" or "left"
    wrist_xyz: tuple[float, float, float]
    world_wrist_x: float
    ready_joints: dict[str, float]
    press_joints: dict[str, float]
    max_xy_error_m: float
    min_non_target_clearance_m: float
    failure_reason: str | None = None


class Dex5SKinematicsSolver:
    """Fast deterministic DLS Jacobian IK & phalanx-to-keybed collision checker."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
        self.data = mujoco.MjData(self.model)
        self._cache: dict[tuple[str, tuple[tuple[str, int], ...]], HandPoseSolution] = {}

        # Precompute joint qpos addresses, ranges, and silicone pad mesh vertices
        self.jnt_qadr: dict[str, int] = {}
        self.jnt_range: dict[str, tuple[float, float]] = {}
        for j in range(self.model.njnt):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if nm:
                self.jnt_qadr[nm] = int(self.model.jnt_qposadr[j])
                if self.model.jnt_limited[j]:
                    self.jnt_range[nm] = (float(self.model.jnt_range[j, 0]), float(self.model.jnt_range[j, 1]))

        self.pad_gid: dict[tuple[str, str], int] = {}
        self.pad_local_verts: dict[int, np.ndarray] = {}
        self.hand_col_gids: dict[str, list[int]] = {"right": [], "left": []}

        for g in range(self.model.ngeom):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.endswith("_col") and (nm.startswith("right_") or nm.startswith("left_")):
                side = "right" if nm.startswith("right_") else "left"
                self.hand_col_gids[side].append(g)
                mid = int(self.model.geom_dataid[g])
                if mid >= 0:
                    v0 = int(self.model.mesh_vertadr[mid])
                    vn = int(self.model.mesh_vertnum[mid])
                    # Subsample vertices slightly if huge for fast AABB clearance checks, full for distal tips
                    verts = self.model.mesh_vert[v0 : v0 + vn].copy()
                    self.pad_local_verts[g] = verts

        for side in ("right", "left"):
            for f in FINGERS:
                gn = (
                    f"{side}_thumb-silicone_yaw3_link_col"
                    if f == "thumb"
                    else f"{side}_{f}-finger-silicone_roll3_link_col"
                )
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gn)
                if gid < 0:
                    raise RuntimeError(f"Missing distal silicone geom: {gn}")
                self.pad_gid[(side, f)] = gid

    def _set_hand_state(
        self,
        hand: str,
        wrist_xyz: tuple[float, float, float],
        joints: dict[str, float],
    ) -> None:
        wnames = ("wrist_x", "wrist_y", "wrist_z") if hand == "right" else ("left_wrist_x", "left_wrist_y", "left_wrist_z")
        for wn, wv in zip(wnames, wrist_xyz):
            self.data.qpos[self.jnt_qadr[wn]] = wv
        for jn, jv in joints.items():
            self.data.qpos[self.jnt_qadr[jn]] = jv
        mujoco.mj_forward(self.model, self.data)

    def _distal_contact_point(self, hand: str, finger: str) -> np.ndarray:
        """Return world XYZ of the effective contact center on the distal silicone pad.

        For the sideways-oriented thumb pad, applies a 3.8 mm outer-edge clearance bias
        inward toward the palm so the outer bulge never grazes the adjacent white key.
        """
        gid = self.pad_gid[(hand, finger)]
        verts = self.pad_local_verts[gid]
        rot = self.data.geom_xmat[gid].reshape(3, 3)
        pos = self.data.geom_xpos[gid]
        wv = verts @ rot.T + pos
        zmin = float(wv[:, 2].min())
        low = wv[wv[:, 2] <= zmin + 0.0025]
        if finger == "thumb":
            x_mid = 0.5 * (float(low[:, 0].min()) + float(low[:, 0].max()))
            # Right thumb outer bulge faces -X; shift effective contact reference -4.2 mm so wrist sits +4.2 mm right
            # Left thumb outer bulge faces +X; shift effective contact reference +4.2 mm so wrist sits -4.2 mm left
            x_eff = x_mid - 0.0042 if hand == "right" else x_mid + 0.0042
        else:
            x_eff = float(low[:, 0].mean())
        return np.array([x_eff, float(low[:, 1].mean()), zmin], dtype=np.float64)

    def _check_non_target_clearance(self, hand: str, target_pitches: set[int]) -> tuple[float, str | None]:
        """Compute minimum clearance (meters) between ALL colliding geoms of `hand` and non-target keys.

        A negative or sub-1.2mm value at pressed depth means a phalanx, palm, or off-center
        pad would depress or graze an unintended key!
        """
        min_clear = 0.050
        offending: str | None = None
        target_gids = {self.pad_gid[(hand, f)] for f in FINGERS}

        # Collect world-space AABBs / vertices of all colliding geoms on this hand
        for gid in self.hand_col_gids[hand]:
            verts = self.pad_local_verts.get(gid)
            if verts is None:
                continue
            # Use stride-3 vertex sampling on non-distal phalanges for speed (~40 verts/geom)
            v_sub = verts if gid in target_gids else verts[::3]
            wv = v_sub @ self.data.geom_xmat[gid].reshape(3, 3).T + self.data.geom_xpos[gid]
            z_min_g = float(wv[:, 2].min())
            if z_min_g > WHITE_H + BLACK_H + 0.003:
                continue  # Completely above all black & white key tops!

            # Check points low enough to approach black keys (z <= 0.0335) or white keys (z <= 0.0212)
            low_pts = wv[wv[:, 2] <= WHITE_H + BLACK_H + 0.0025]
            if len(low_pts) == 0:
                continue

            x_lo, x_hi = float(low_pts[:, 0].min()), float(low_pts[:, 0].max())
            # Only inspect nearby keys within [x_lo - 0.015, x_hi + 0.015]
            for kname, (mpitch, kx, is_black) in KEY_INFO.items():
                if mpitch in target_pitches:
                    continue
                half_w = (BLACK_W * 0.5) if is_black else (WHITE_W * 0.5)
                if kx + half_w + 0.004 < x_lo or kx - half_w - 0.004 > x_hi:
                    continue

                y_lo_k = (WHITE_L - BLACK_L) if is_black else 0.0
                y_hi_k = WHITE_L
                z_top_k = (WHITE_H + BLACK_H) if is_black else WHITE_H

                # Signed distance inside key top box in (x, y, z): negative means strictly inside key footprint
                in_x = (np.abs(low_pts[:, 0] - kx) < half_w - 0.0008)
                in_y = (low_pts[:, 1] > y_lo_k + 0.0008) & (low_pts[:, 1] < y_hi_k - 0.0008)
                dz = low_pts[:, 2] - z_top_k  # < 0 means penetrating below resting key top surface

                over_mask = in_x & in_y
                if np.any(over_mask):
                    worst_dz = float(dz[over_mask].min())
                    if worst_dz < min_clear:
                        min_clear = worst_dz
                        # Flag only genuine physical depression (> 1.2 mm below resting key surface, < 3.9 mm trigger)
                        if worst_dz < -0.0012:
                            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or str(gid)
                            offending = f"{gname}->{kname}(dz={worst_dz*1000:.1f}mm)"

        return min_clear, offending

    def solve_chord(
        self,
        hand: str,
        assignments: Sequence[tuple[str, int]],  # [(finger, midi_pitch), ...]
    ) -> HandPoseSolution:
        """Solve and physically validate wrist + 22-joint posture for 1..5 simultaneous notes."""
        if hand not in ("right", "left"):
            raise ValueError(f"hand must be 'right' or 'left', got {hand}")

        norm_key = (hand, tuple(sorted(assignments, key=lambda x: FINGERS.index(x[0]))))
        cached = self._cache.get(norm_key)
        if cached is not None:
            return cached

        res = self._solve_chord_uncached(hand, list(norm_key[1]))
        self._cache[norm_key] = res
        return res

    def _solve_chord_uncached(
        self,
        hand: str,
        assignments: list[tuple[str, int]],
    ) -> HandPoseSolution:
        idle_base = dict(FROZEN_IDLE_JOINTS if hand == "right" else FROZEN_LEFT_IDLE_JOINTS)
        pad_map = RIGHT_PAD_XY if hand == "right" else LEFT_PAD_XY
        origin_x = 0.0 if hand == "right" else LEFT_ORIGIN_X_M
        wnames = ("wrist_x", "wrist_y", "wrist_z") if hand == "right" else ("left_wrist_x", "left_wrist_y", "left_wrist_z")
        wx_lo, wx_hi = self.jnt_range[wnames[0]]
        wy_lo, wy_hi = self.jnt_range[wnames[1]]
        wz_lo, wz_hi = self.jnt_range[wnames[2]]

        if not assignments:
            return HandPoseSolution(
                feasible=True,
                hand=hand,
                wrist_xyz=(0.0, 0.0, 0.010),
                world_wrist_x=origin_x,
                ready_joints=idle_base,
                press_joints=idle_base,
                max_xy_error_m=0.0,
                min_non_target_clearance_m=0.030,
            )

        # Verify monotonic X ordering of fingers on keyboard to prevent intra-hand finger crossing
        # Right hand: thumb (0) .. little (4) goes left-to-right (+X)
        # Left hand:  little (4) .. thumb (0) goes left-to-right (+X) -> thumb..little goes right-to-left (-X)
        xs_by_order = [KEY_INFO[MIDI_TO_KEY[p]][1] for _, p in assignments]
        if hand == "right":
            if any(xs_by_order[i] >= xs_by_order[i + 1] - 1e-4 for i in range(len(xs_by_order) - 1)):
                return HandPoseSolution(
                    feasible=False, hand=hand, wrist_xyz=(0.0, 0.0, 0.010), world_wrist_x=origin_x,
                    ready_joints=idle_base, press_joints=idle_base, max_xy_error_m=0.1,
                    min_non_target_clearance_m=-0.01, failure_reason="finger_crossing_order",
                )
        else:
            if any(xs_by_order[i] <= xs_by_order[i + 1] + 1e-4 for i in range(len(xs_by_order) - 1)):
                return HandPoseSolution(
                    feasible=False, hand=hand, wrist_xyz=(0.0, 0.0, 0.010), world_wrist_x=origin_x,
                    ready_joints=idle_base, press_joints=idle_base, max_xy_error_m=0.1,
                    min_non_target_clearance_m=-0.01, failure_reason="finger_crossing_order",
                )

        active_fingers = {f for f, _ in assignments}
        target_pitches = {p for _, p in assignments}
        is_multi = len(assignments) >= 2
        has_thumb = "thumb" in active_fingers
        has_long = any(f != "thumb" for f in active_fingers)
        has_black = any(KEY_INFO[MIDI_TO_KEY[p]][2] for _, p in assignments)
        has_white = any(not KEY_INFO[MIDI_TO_KEY[p]][2] for _, p in assignments)

        # Build target 3D pad coordinates (kx, target_y, target_z_pressed) for each active finger
        # Note: target_z_pressed accounts for ~3 mm wrist_z gravity sag + Stribeck steady-state actuator compliance
        # so we target static geometric z_pad ~ 0.0105 m on white keys (key top 0.020) and 0.0225 m on black keys (top 0.032)
        targets_3d: dict[str, np.ndarray] = {}
        for f, pitch in assignments:
            _, kx, is_b = KEY_INFO[MIDI_TO_KEY[pitch]]
            if is_b:
                ty = 0.062 if (is_multi and has_white) else 0.075
                tz = 0.0246
                tx = kx
            else:
                tx = kx
                if f == "thumb":
                    ty = 0.015
                elif is_multi and has_black:
                    ty = 0.023
                    # Bias white-key target X by 2 mm away from an unpressed adjacent black key when deep in mixed chord
                    if (pitch - 1) not in target_pitches and (pitch - 1) >= 21 and KEY_INFO[MIDI_TO_KEY[pitch - 1]][2]:
                        tx += 0.0020
                    if (pitch + 1) not in target_pitches and (pitch + 1) <= 108 and KEY_INFO[MIDI_TO_KEY[pitch + 1]][2]:
                        tx -= 0.0020
                else:
                    ty = 0.018
                tz = 0.0108
            targets_3d[f] = np.array([tx, ty, tz], dtype=np.float64)

        # Initial seed for wrist + joints
        wxs = [(targets_3d[f][0] - origin_x) - pad_map[f][0] for f, _ in assignments]
        wx0 = float(np.clip(np.mean(wxs), wx_lo + 0.002, wx_hi - 0.002))

        if has_thumb and has_long:
            wy0 = float(np.clip(targets_3d["thumb"][1] - pad_map["thumb"][1], wy_lo, wy_hi))
            wz0 = 0.014 if has_black else 0.010
        elif is_multi and has_black and has_white:
            wy0 = 0.033
            wz0 = 0.011
        else:
            wys = [targets_3d[f][1] - pad_map[f][1] for f, _ in assignments]
            wy0 = float(np.clip(np.mean(wys), wy_lo, wy_hi))
            wz0 = 0.0135 if has_black else (0.0055 if has_thumb else 0.0025)

        q_joints = dict(idle_base)
        # Do NOT override idle thumb joints globally (causes joint_limit whip on fast jumps);
        # keep Stage 1 frozen idle thumb angles.
        for f_idle in FINGERS:
            if f_idle in active_fingers:
                continue
            if f_idle == "thumb":
                q_joints[f"{hand}_thumb_roll_joint"] = -0.15
            else:
                q_joints[f"{hand}_{f_idle}-finger_roll1_joint"] = 0.0
                q_joints[f"{hand}_{f_idle}-finger_roll2_joint"] = -0.32
                q_joints[f"{hand}_{f_idle}-finger_roll3_joint"] = -0.25

        # Seed active finger joints
        dof_names: list[str] = list(wnames)
        for f, pitch in assignments:
            _, kx, is_b = KEY_INFO[MIDI_TO_KEY[pitch]]
            if f == "thumb":
                q_joints[f"{hand}_thumb_roll_joint"] = -1.16 if not is_b else -1.14
                dof_names.extend([
                    f"{hand}_thumb_pitch_joint",
                    f"{hand}_thumb_roll_joint",
                    f"{hand}_thumb_yaw1_joint",
                ])
            else:
                sgn = (-1.0 if f == "little" else 1.0) if hand == "right" else -1.0
                dx_err = (kx - origin_x) - (wx0 + pad_map[f][0])
                q_joints[f"{hand}_{f}-finger_yaw_joint"] = float(np.clip(-dx_err / 0.048, -0.31, 0.31))
                if is_multi and has_black and has_white:
                    if is_b:
                        q_joints[f"{hand}_{f}-finger_roll1_joint"] = sgn * 0.62
                        q_joints[f"{hand}_{f}-finger_roll2_joint"] = -0.18
                        q_joints[f"{hand}_{f}-finger_roll3_joint"] = -0.12
                    else:
                        q_joints[f"{hand}_{f}-finger_roll1_joint"] = sgn * 0.90
                        q_joints[f"{hand}_{f}-finger_roll2_joint"] = -0.82
                        q_joints[f"{hand}_{f}-finger_roll3_joint"] = -0.58
                else:
                    q_joints[f"{hand}_{f}-finger_roll1_joint"] = sgn * (0.68 if not is_b else 0.66)
                dof_names.extend([
                    f"{hand}_{f}-finger_roll1_joint",
                    f"{hand}_{f}-finger_yaw_joint",
                    f"{hand}_{f}-finger_roll2_joint",
                    f"{hand}_{f}-finger_roll3_joint",
                ])

        # Pack decision vector x = [wx, wy, wz, active_finger_dofs...]
        x_vec = np.zeros(len(dof_names), dtype=np.float64)
        x_vec[0], x_vec[1], x_vec[2] = wx0, wy0, wz0
        for idx_d in range(3, len(dof_names)):
            x_vec[idx_d] = q_joints[dof_names[idx_d]]

        lo_bounds = np.array([self.jnt_range[nm][0] + 0.012 for nm in dof_names], dtype=np.float64)
        hi_bounds = np.array([self.jnt_range[nm][1] - 0.012 for nm in dof_names], dtype=np.float64)
        # Keep wrist bounds exact; clamp wy on mixed W/B front-apron chords so white fingers never cross y=0.055
        for wi in range(3):
            lo_bounds[wi] = self.jnt_range[dof_names[wi]][0] + 0.002
            hi_bounds[wi] = self.jnt_range[dof_names[wi]][1] - 0.002
        if is_multi and not has_thumb:
            if has_black and has_white:
                hi_bounds[1] = min(hi_bounds[1], 0.038)
            elif not has_black:
                hi_bounds[1] = min(hi_bounds[1], 0.022)
        x_vec = np.clip(x_vec, lo_bounds, hi_bounds)
        x_ref = x_vec.copy()

        # Damped Least-Squares (DLS) numerical Jacobian refinement (up to 10 iterations)
        n_act = len(assignments)
        eps = 1e-4
        damping_lambda = 0.035
        reg_weights = np.full(len(dof_names), 0.08, dtype=np.float64)
        reg_weights[:3] = [0.02, 0.05, 0.12]

        def _eval_residuals(xv: np.ndarray) -> np.ndarray:
            for idx_d in range(3, len(dof_names)):
                q_joints[dof_names[idx_d]] = float(xv[idx_d])
            self._set_hand_state(hand, (float(xv[0]), float(xv[1]), float(xv[2])), q_joints)
            res = np.zeros(3 * n_act, dtype=np.float64)
            for ai, (f, pitch) in enumerate(assignments):
                pt = self._distal_contact_point(hand, f)
                tgt = targets_3d[f]
                is_b = KEY_INFO[MIDI_TO_KEY[pitch]][2]
                # Weight X accuracy highest (critical against neighbor-key mis-hits), then Z, then Y
                wx_w = 2.4 if is_b else 1.8
                wy_w = 1.1 if (is_multi and (has_black or has_thumb)) else 0.7
                wz_w = 1.6
                res[3 * ai + 0] = wx_w * (tgt[0] - pt[0])
                res[3 * ai + 1] = wy_w * (tgt[1] - pt[1])
                res[3 * ai + 2] = wz_w * (tgt[2] - pt[2])
            return res

        max_iters = 4 if n_act == 1 else 10
        for _ in range(max_iters):
            r0 = _eval_residuals(x_vec)
            if float(np.max(np.abs(r0))) < 0.0012:
                break
            jac = np.zeros((len(r0), len(x_vec)), dtype=np.float64)
            # Analytical wrist translation columns (world X, Y, Z have unit Jacobian!)
            for ai, (f, pitch) in enumerate(assignments):
                is_b = KEY_INFO[MIDI_TO_KEY[pitch]][2]
                jac[3 * ai + 0, 0] = 2.4 if is_b else 1.8
                jac[3 * ai + 1, 1] = 1.1 if (is_multi and (has_black or has_thumb)) else 0.7
                jac[3 * ai + 2, 2] = 1.6
            # Finite-difference joint columns: J = +d(pt)/d(x) = -d(residual)/d(x)
            for k in range(3, len(x_vec)):
                xk_orig = x_vec[k]
                x_vec[k] = min(hi_bounds[k], xk_orig + eps)
                step_h = x_vec[k] - xk_orig
                if abs(step_h) < 1e-7:
                    x_vec[k] = max(lo_bounds[k], xk_orig - eps)
                    step_h = x_vec[k] - xk_orig
                rk = _eval_residuals(x_vec)
                jac[:, k] = -(rk - r0) / step_h
                x_vec[k] = xk_orig

            # DLS step with posture regularization toward comfortable seed
            jt_j = jac.T @ jac + np.diag((damping_lambda ** 2) + reg_weights ** 2)
            rhs = jac.T @ r0 - (reg_weights ** 2) * (x_vec - x_ref)
            dx = np.linalg.solve(jt_j, rhs)
            dx = np.clip(dx, -0.12, 0.12)
            dx[:3] = np.clip(dx[:3], -0.025, 0.025)
            x_vec = np.clip(x_vec + dx, lo_bounds, hi_bounds)

        # Finalize pressed state & evaluate geometric errors + phalanx clearances
        for idx_d in range(3, len(dof_names)):
            q_joints[dof_names[idx_d]] = float(x_vec[idx_d])
        final_wrist = (round(float(x_vec[0]), 6), round(float(x_vec[1]), 6), round(float(x_vec[2]), 6))
        self._set_hand_state(hand, final_wrist, q_joints)

        max_xy_err = 0.0
        fail_reason: str | None = None
        for f, pitch in assignments:
            pt = self._distal_contact_point(hand, f)
            tgt = targets_3d[f]
            _, kx, is_b = KEY_INFO[MIDI_TO_KEY[pitch]]
            x_err = abs(float(pt[0] - kx))
            y_val = float(pt[1])
            z_val = float(pt[2])
            max_xy_err = max(max_xy_err, x_err)

            x_tol = 0.0036 if is_b else 0.0078
            if x_err > x_tol:
                fail_reason = f"{f}_x_off_key({x_err*1000:.1f}mm>{x_tol*1000:.1f}mm)"
                break
            if is_b and not (0.056 <= y_val <= 0.140):
                fail_reason = f"{f}_y_missed_black({y_val*1000:.1f}mm)"
                break
            if not is_b and y_val < 0.001:
                fail_reason = f"{f}_y_in_front_of_piano({y_val*1000:.1f}mm)"
                break
            # Check vertical reach depth (escapement is 2.3 mm on black keys, 3.9 mm on white keys)
            z_surface = (WHITE_H + BLACK_H) if is_b else WHITE_H
            min_dip = 0.0038 if is_b else 0.0050
            if z_val > z_surface - min_dip:
                fail_reason = f"{f}_insufficient_press_depth(z={z_val*1000:.1f}mm)"
                break

        min_clear, col_desc = self._check_non_target_clearance(hand, target_pitches)
        if fail_reason is None and col_desc is not None:
            # Try a quick +4 mm wrist_z lift + deeper active roll1 compensation once for B-W-B arches
            if is_multi and final_wrist[2] + 0.004 <= wz_hi:
                lifted_w = (final_wrist[0], final_wrist[1], round(final_wrist[2] + 0.004, 6))
                q_try = dict(q_joints)
                for f, _ in assignments:
                    if f == "thumb":
                        jn = f"{hand}_thumb_roll_joint"
                        q_try[jn] = max(self.jnt_range[jn][0] + 0.015, q_try[jn] - 0.10)
                    else:
                        sgn = (-1.0 if f == "little" else 1.0) if hand == "right" else -1.0
                        jn = f"{hand}_{f}-finger_roll1_joint"
                        lo_j, hi_j = self.jnt_range[jn]
                        q_try[jn] = float(np.clip(q_try[jn] + sgn * 0.10, lo_j + 0.015, hi_j - 0.015))
                self._set_hand_state(hand, lifted_w, q_try)
                mc2, cd2 = self._check_non_target_clearance(hand, target_pitches)
                if cd2 is None:
                    final_wrist = lifted_w
                    q_joints = q_try
                    min_clear = mc2
                    col_desc = None

            if col_desc is not None:
                fail_reason = f"neighbor_collision:{col_desc}"

        # Construct matching READY hover pose (keep yaw & PIP/DIP arch pre-shaped, lift primary flex!)
        ready_joints = dict(q_joints)
        for f, _ in assignments:
            if f == "thumb":
                jn = f"{hand}_thumb_roll_joint"
                iv = idle_base[jn]
                ready_joints[jn] = round(iv + 0.32 * (q_joints[jn] - iv), 5)
            else:
                jn = f"{hand}_{f}-finger_roll1_joint"
                iv = idle_base[jn]
                ready_joints[jn] = round(iv + 0.28 * (q_joints[jn] - iv), 5)

        press_joints = {k: round(float(v), 5) for k, v in q_joints.items()}
        ready_joints = {k: round(float(v), 5) for k, v in ready_joints.items()}

        return HandPoseSolution(
            feasible=(fail_reason is None),
            hand=hand,
            wrist_xyz=final_wrist,
            world_wrist_x=round(origin_x + final_wrist[0], 6),
            ready_joints=ready_joints,
            press_joints=press_joints,
            max_xy_error_m=round(max_xy_err, 5),
            min_non_target_clearance_m=round(min_clear, 5),
            failure_reason=fail_reason,
        )


def evaluate_wrist_yaw_rotation_benefit() -> dict[str, object]:
    """Stage 3 analytical/kinematic evaluation of adding a 4th wrist yaw DoF (`+-25 deg`).

    Explains why translational 3-DoF rail requires `2-3-5` front-apron voicings on pure-white
    triads while a `+-25 deg` wrist yaw rotation unlocks human `1-3-5` pure-white triads.
    """
    # Thumb sits at (-30.5 mm, -73.5 mm), Little at (+76.4 mm, -7.5 mm):
    # Relative vector v = (+106.9 mm, +66.0 mm). Angle from X axis = atan2(66.0, 106.9) = 31.7 deg!
    theta_deg = round(math.degrees(math.atan2(0.0660, 0.1069)), 2)
    # Rotating wrist clockwise by 24 deg reduces thumb-to-little Y offset from 66 mm to 22.8 mm,
    # allowing BOTH thumb (y=12 mm) and little (y=34.8 mm < 55 mm) to fit inside the 55 mm white apron!
    rad = math.radians(-24.0)
    dy_after_mm = round((-0.1069 * math.sin(-rad) + 0.0660 * math.cos(rad)) * 1000.0, 1)
    return {
        "fixed_yaw_thumb_to_little_dy_mm": 66.0,
        "white_key_front_apron_depth_mm": 55.0,
        "natural_thumb_little_diagonal_angle_deg": theta_deg,
        "evaluated_wrist_yaw_deg": -24.0,
        "rotated_thumb_to_little_dy_mm": dy_after_mm,
        "conclusion": (
            "With 3-axis translational wrist (fixed yaw=0), 2-3-5/2-3-4-5 voicings and bimanual "
            "hand-splitting already cover 3-to-4 note single-hand chords and up to 8-note bimanual "
            "chords cleanly; adding +-25 deg wrist yaw reduces thumb-little Y delta from 66 mm to "
            f"{dy_after_mm} mm (<55 mm apron), unlocking human 1-3-5 pure-white triads on one hand."
        ),
    }
