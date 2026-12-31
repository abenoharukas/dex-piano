"""Damped Least-Squares (DLS) Numerical Inverse Kinematics & Collision Validator (`src/ik.py`).

Solves shared 3-axis wrist rail `(wx, wy, wz)` + multi-joint finger postures
`(roll1, yaw, roll2, roll3, pitch)` / full 5-DoF thumb joints for 1-to-5 simultaneous
white/black keys (including single-hand black-key octaves, wide abducted single-note
bell reaches, and mixed B/W triads) on either the Right or Left Unitree Dex5-S hand:
  - Aligns every active silicone fingertip pad center onto its target key `(kx, ty, tz)`.
  - Keeps white-key strikes clear of non-target black keys while unlocking full 22-DoF
    thumb + pinky opposition/abduction for wide 7th & octave spans.
  - Lifts all non-active idle fingers safely inside joint limits and verifies 3D geometric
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
    x_extent_rel: tuple[float, float] = (-0.048, 0.086)


class Dex5SKinematicsSolver:
    """Fast deterministic DLS Jacobian IK & vectorized phalanx-to-keybed collision checker."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
        self.data = mujoco.MjData(self.model)
        self._cache: dict[tuple[str, str, tuple[tuple[str, int], ...]], HandPoseSolution] = {}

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
        self.pad_contact_verts: dict[int, np.ndarray] = {}
        self.pad_sub_verts: dict[int, np.ndarray] = {}
        self.geom_bound_r: dict[int, float] = {}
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
                    verts = self.model.mesh_vert[v0 : v0 + vn].copy()
                    self.pad_local_verts[g] = verts
                    step_s = max(1, len(verts) // 160)
                    self.pad_sub_verts[g] = verts[::step_s].copy()
                    self.geom_bound_r[g] = float(np.linalg.norm(verts, axis=1).max()) + 0.002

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
                full_v = self.pad_local_verts[gid]
                step_c = max(1, len(full_v) // 240)
                self.pad_contact_verts[gid] = full_v[::step_c].copy()
                self.pad_sub_verts[gid] = self.pad_contact_verts[gid]

        # Precompute vectorized 88-key geometry arrays for fast clearance & collision checks
        k_names = list(KEY_INFO.keys())
        self._key_names = k_names
        self._key_pitches = np.array([KEY_INFO[k][0] for k in k_names], dtype=np.int32)
        self._key_xs = np.array([KEY_INFO[k][1] for k in k_names], dtype=np.float64)
        self._key_is_black = np.array([KEY_INFO[k][2] for k in k_names], dtype=bool)
        self._key_half_w_in = np.where(self._key_is_black, BLACK_W * 0.5 - 0.0006, WHITE_W * 0.5 - 0.0008)
        self._key_half_w_pad = np.where(self._key_is_black, BLACK_W * 0.5 + 0.004, WHITE_W * 0.5 + 0.004)
        self._key_y_lo = np.where(self._key_is_black, (WHITE_L - BLACK_L) + 0.0006, 0.0008)
        self._key_y_hi = np.full(len(k_names), WHITE_L - 0.0008, dtype=np.float64)
        self._key_z_top = np.where(self._key_is_black, WHITE_H + BLACK_H, WHITE_H)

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
        """Return world XYZ of the effective contact center on the distal silicone pad."""
        gid = self.pad_gid[(hand, finger)]
        verts = self.pad_contact_verts[gid]
        rot = self.data.geom_xmat[gid].reshape(3, 3)
        pos = self.data.geom_xpos[gid]
        wz = verts @ rot[2] + pos[2]
        zmin = float(wz.min())
        mask = wz <= zmin + 0.0025
        v_low = verts[mask]
        wx = v_low @ rot[0] + pos[0]
        wy = v_low @ rot[1] + pos[1]
        if finger == "thumb":
            x_mid = 0.5 * (float(wx.min()) + float(wx.max()))
            x_eff = x_mid - 0.0042 if hand == "right" else x_mid + 0.0042
        else:
            x_eff = float(wx.mean())
        return np.array([x_eff, float(wy.mean()), zmin], dtype=np.float64)

    def _compute_hand_x_extent_rel(self, hand: str, world_wrist_x: float) -> tuple[float, float]:
        """Compute exact world-X min/max silicone envelope relative to `world_wrist_x`."""
        x_min = 999.0
        x_max = -999.0
        for gid in self.hand_col_gids[hand]:
            pos = self.data.geom_xpos[gid]
            r = self.geom_bound_r.get(gid, 0.015)
            v_sub = self.pad_sub_verts.get(gid)
            if v_sub is not None:
                wx = v_sub @ self.data.geom_xmat[gid].reshape(3, 3)[0] + pos[0]
                g_lo = float(wx.min())
                g_hi = float(wx.max())
            else:
                g_lo = float(pos[0] - r)
                g_hi = float(pos[0] + r)
            if g_lo < x_min:
                x_min = g_lo
            if g_hi > x_max:
                x_max = g_hi
        if x_min > x_max:
            return (-0.048, 0.086) if hand == "right" else (-0.086, 0.048)
        return (round(x_min - world_wrist_x, 4), round(x_max - world_wrist_x, 4))

    def _check_non_target_clearance(self, hand: str, target_pitches: set[int]) -> tuple[float, str | None]:
        """Vectorized minimum clearance (meters) between ALL colliding geoms of `hand` and non-target keys."""
        min_clear = 0.050
        offending: str | None = None
        z_ceil = WHITE_H + BLACK_H + 0.0025

        non_tgt_mask = np.ones(len(self._key_pitches), dtype=bool)
        for tp in target_pitches:
            idx_t = tp - 21
            if 0 <= idx_t < len(non_tgt_mask):
                non_tgt_mask[idx_t] = False

        for gid in self.hand_col_gids[hand]:
            pos = self.data.geom_xpos[gid]
            if float(pos[2]) - self.geom_bound_r.get(gid, 0.03) > z_ceil:
                continue
            v_sub = self.pad_sub_verts.get(gid)
            if v_sub is None:
                continue
            rot = self.data.geom_xmat[gid].reshape(3, 3)
            wz = v_sub @ rot[2] + pos[2]
            low_idx = wz <= z_ceil
            if not np.any(low_idx):
                continue

            v_low = v_sub[low_idx]
            wx = v_low @ rot[0] + pos[0]
            wy = v_low @ rot[1] + pos[1]
            wz_low = wz[low_idx]

            x_lo = float(wx.min())
            x_hi = float(wx.max())
            cand_k = np.where(
                non_tgt_mask
                & (self._key_xs + self._key_half_w_pad >= x_lo)
                & (self._key_xs - self._key_half_w_pad <= x_hi)
            )[0]
            if len(cand_k) == 0:
                continue

            for ki in cand_k:
                in_xy = (
                    (np.abs(wx - self._key_xs[ki]) < self._key_half_w_in[ki])
                    & (wy > self._key_y_lo[ki])
                    & (wy < self._key_y_hi[ki])
                )
                if np.any(in_xy):
                    worst_dz = float((wz_low[in_xy] - self._key_z_top[ki]).min())
                    if worst_dz < min_clear:
                        min_clear = worst_dz
                        # Stricter threshold (-0.5 mm on black keys, -1.0 mm on white keys) prevents grazing during descent
                        tol_dz = -0.0005 if self._key_is_black[ki] else -0.0010
                        if worst_dz < tol_dz:
                            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or str(gid)
                            offending = f"{gname}->{self._key_names[ki]}(dz={worst_dz*1000:.1f}mm)"

        return min_clear, offending

    def solve_chord(
        self,
        hand: str,
        assignments: Sequence[tuple[str, int]],  # [(finger, midi_pitch), ...]
        reach_mode: str = "normal",
    ) -> HandPoseSolution:
        """Solve and physically validate wrist + 22-joint posture for 1..5 simultaneous notes."""
        if hand not in ("right", "left"):
            raise ValueError(f"hand must be 'right' or 'left', got {hand}")

        norm_key = (hand, reach_mode, tuple(sorted(assignments, key=lambda x: FINGERS.index(x[0]))))
        cached = self._cache.get(norm_key)
        if cached is not None:
            return cached

        res = self._solve_chord_uncached(hand, list(norm_key[2]), reach_mode=reach_mode)
        self._cache[norm_key] = res
        return res

    def _solve_chord_uncached(
        self,
        hand: str,
        assignments: list[tuple[str, int]],
        reach_mode: str = "normal",
    ) -> HandPoseSolution:
        idle_base = dict(FROZEN_IDLE_JOINTS if hand == "right" else FROZEN_LEFT_IDLE_JOINTS)
        pad_map = RIGHT_PAD_XY if hand == "right" else LEFT_PAD_XY
        origin_x = 0.0 if hand == "right" else LEFT_ORIGIN_X_M
        wnames = ("wrist_x", "wrist_y", "wrist_z") if hand == "right" else ("left_wrist_x", "left_wrist_y", "left_wrist_z")
        wx_lo, wx_hi = self.jnt_range[wnames[0]]
        wy_lo, wy_hi = self.jnt_range[wnames[1]]
        wz_lo, wz_hi = self.jnt_range[wnames[2]]

        default_ext = (-0.048, 0.086) if hand == "right" else (-0.086, 0.048)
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
                x_extent_rel=default_ext,
            )

        # Verify monotonic X ordering of fingers on keyboard to prevent intra-hand finger crossing
        xs_by_order = [KEY_INFO[MIDI_TO_KEY[p]][1] for _, p in assignments]
        if hand == "right":
            if any(xs_by_order[i] >= xs_by_order[i + 1] - 1e-4 for i in range(len(xs_by_order) - 1)):
                return HandPoseSolution(
                    feasible=False, hand=hand, wrist_xyz=(0.0, 0.0, 0.010), world_wrist_x=origin_x,
                    ready_joints=idle_base, press_joints=idle_base, max_xy_error_m=0.1,
                    min_non_target_clearance_m=-0.01, failure_reason="finger_crossing_order",
                    x_extent_rel=default_ext,
                )
        else:
            if any(xs_by_order[i] <= xs_by_order[i + 1] + 1e-4 for i in range(len(xs_by_order) - 1)):
                return HandPoseSolution(
                    feasible=False, hand=hand, wrist_xyz=(0.0, 0.0, 0.010), world_wrist_x=origin_x,
                    ready_joints=idle_base, press_joints=idle_base, max_xy_error_m=0.1,
                    min_non_target_clearance_m=-0.01, failure_reason="finger_crossing_order",
                    x_extent_rel=default_ext,
                )

        active_fingers = {f for f, _ in assignments}
        target_pitches = {p for _, p in assignments}
        is_multi = len(assignments) >= 2
        has_thumb = "thumb" in active_fingers
        has_long = any(f != "thumb" for f in active_fingers)
        has_black = any(KEY_INFO[MIDI_TO_KEY[p]][2] for _, p in assignments)
        has_white = any(not KEY_INFO[MIDI_TO_KEY[p]][2] for _, p in assignments)
        span_x = max(xs_by_order) - min(xs_by_order) if is_multi else 0.0
        thumb_pitch = next((p for f, p in assignments if f == "thumb"), None)
        thumb_is_black = (thumb_pitch is not None and KEY_INFO[MIDI_TO_KEY[thumb_pitch]][2])

        modes_to_try = ["standard"]
        if is_multi and has_black and has_white and span_x <= 0.115:
            modes_to_try.append("extended")

        last_sol: HandPoseSolution | None = None
        for solve_mode in modes_to_try:
            sol = self._solve_chord_mode(
                hand=hand,
                assignments=assignments,
                solve_mode=solve_mode,
                idle_base=idle_base,
                pad_map=pad_map,
                origin_x=origin_x,
                wnames=wnames,
                wx_lo=wx_lo,
                wx_hi=wx_hi,
                wy_lo=wy_lo,
                wy_hi=wy_hi,
                wz_lo=wz_lo,
                wz_hi=wz_hi,
                active_fingers=active_fingers,
                target_pitches=target_pitches,
                is_multi=is_multi,
                has_thumb=has_thumb,
                has_long=has_long,
                has_black=has_black,
                has_white=has_white,
                span_x=span_x,
                thumb_is_black=thumb_is_black,
            )
            if sol.feasible:
                return sol
            if last_sol is None:
                last_sol = sol
        return last_sol  # type: ignore[return-value]

    def _solve_chord_mode(
        self,
        hand: str,
        assignments: list[tuple[str, int]],
        solve_mode: str,
        idle_base: dict[str, float],
        pad_map: dict[str, tuple[float, float]],
        origin_x: float,
        wnames: tuple[str, str, str],
        wx_lo: float,
        wx_hi: float,
        wy_lo: float,
        wy_hi: float,
        wz_lo: float,
        wz_hi: float,
        active_fingers: set[str],
        target_pitches: set[int],
        is_multi: bool,
        has_thumb: bool,
        has_long: bool,
        has_black: bool,
        has_white: bool,
        span_x: float,
        thumb_is_black: bool,
    ) -> HandPoseSolution:
        is_abducted_single = (solve_mode == "abducted_single")
        wide_spread = (solve_mode == "extended" and (span_x > 0.118 or thumb_is_black)) or is_abducted_single
        targets_3d: dict[str, np.ndarray] = {}
        for f, pitch in assignments:
            _, kx, is_b = KEY_INFO[MIDI_TO_KEY[pitch]]
            if is_b:
                if is_abducted_single:
                    ty = 0.068 if f == "thumb" else 0.088
                elif wide_spread and has_thumb and f != "thumb":
                    ty = 0.124 if span_x > 0.135 else 0.104
                elif wide_spread and f == "thumb":
                    ty = 0.065
                else:
                    ty = 0.063 if (is_multi and has_white) else 0.075
                tz = 0.0218 if f == 'little' else 0.0234
                tx = kx
            else:
                tx = kx
                if is_abducted_single:
                    ty = 0.032 if f == "thumb" else 0.040
                elif f == "thumb":
                    ty = 0.026 if wide_spread else 0.015
                elif wide_spread:
                    ty = 0.094 if thumb_is_black else 0.042
                    if (pitch - 1) not in target_pitches and (pitch - 1) >= 21 and KEY_INFO[MIDI_TO_KEY[pitch - 1]][2]:
                        tx += 0.0022
                    if (pitch + 1) not in target_pitches and (pitch + 1) <= 108 and KEY_INFO[MIDI_TO_KEY[pitch + 1]][2]:
                        tx -= 0.0022
                elif is_multi and has_black:
                    ty = 0.032 if solve_mode == "extended" else 0.022
                    if (pitch - 1) not in target_pitches and (pitch - 1) >= 21 and KEY_INFO[MIDI_TO_KEY[pitch - 1]][2]:
                        tx += 0.0022
                    if (pitch + 1) not in target_pitches and (pitch + 1) <= 108 and KEY_INFO[MIDI_TO_KEY[pitch + 1]][2]:
                        tx -= 0.0022
                else:
                    ty = 0.018
                tz = 0.0102
            targets_3d[f] = np.array([tx, ty, tz], dtype=np.float64)

        # Initial seed for wrist + joints
        is_octave_spread = (solve_mode == "extended" and span_x > 0.132)
        if is_abducted_single:
            f_only = assignments[0][0]
            sgn_h = 1.0 if hand == "right" else -1.0
            rel_x_est = (-0.060 * sgn_h) if f_only == "thumb" else (0.082 * sgn_h)
            wx0 = float(np.clip((targets_3d[f_only][0] - origin_x) - rel_x_est, wx_lo + 0.002, wx_hi - 0.002))
            if f_only == "thumb":
                wy0 = float(np.clip(targets_3d[f_only][1] + 0.064, wy_lo, wy_hi - 0.004))
                wz0 = -0.006 if has_black else -0.014
            else:
                wy0 = float(np.clip(targets_3d[f_only][1] - 0.002, wy_lo, wy_hi - 0.004))
                wz0 = 0.011 if has_black else 0.001
        else:
            wxs = [(targets_3d[f][0] - origin_x) - pad_map[f][0] for f, _ in assignments]
            wx0 = float(np.clip(np.mean(wxs), wx_lo + 0.002, wx_hi - 0.002))
            if is_octave_spread and has_thumb and has_long:
                wy0 = 0.134
                wz0 = -0.010
            elif wide_spread and thumb_is_black and has_long:
                wy0 = 0.146
                wz0 = 0.014
            elif has_thumb and has_long:
                wy0 = float(np.clip(targets_3d["thumb"][1] - pad_map["thumb"][1], wy_lo, wy_hi - 0.004))
                wz0 = 0.015 if has_black else 0.010
            elif is_multi and has_black and has_white:
                wy0 = 0.052 if solve_mode == "extended" else 0.032
                wz0 = 0.012
            else:
                wys = [targets_3d[f][1] - pad_map[f][1] for f, _ in assignments]
                wy0 = float(np.clip(np.mean(wys), wy_lo, wy_hi - 0.004))
                wz0 = 0.0135 if has_black else (0.0055 if has_thumb else 0.0025)

        q_joints = dict(idle_base)
        # Center little-finger pitch joint safely away from both [0, 0.43] / [-0.43, 0] stops
        q_joints[f"{hand}_little-finger_pitch_joint"] = -0.18 if hand == "right" else 0.18
        for f_idle in FINGERS:
            if f_idle in active_fingers:
                continue
            if f_idle == "thumb":
                q_joints[f"{hand}_thumb_pitch_joint"] = -0.16
                q_joints[f"{hand}_thumb_roll_joint"] = -0.18
            else:
                # CRITICAL: roll1 = 0.0 lifts idle fingers horizontally UP (+0.050 rad clear of -0.05/+0.05 stops!)
                # Never flex idle roll1 downward (+0.08) or idle middle finger will graze adjacent black keys!
                q_joints[f"{hand}_{f_idle}-finger_roll1_joint"] = 0.0
                q_joints[f"{hand}_{f_idle}-finger_roll2_joint"] = -0.24 if not is_octave_spread else -0.15
                q_joints[f"{hand}_{f_idle}-finger_roll3_joint"] = -0.16 if not is_octave_spread else -0.12

        dof_names: list[str] = list(wnames)
        for f, pitch in assignments:
            _, kx, is_b = KEY_INFO[MIDI_TO_KEY[pitch]]
            if f == "thumb":
                if is_octave_spread or is_abducted_single:
                    sgn_t = 1.0 if hand == "right" else -1.0
                    q_joints[f"{hand}_thumb_pitch_joint"] = -0.38
                    q_joints[f"{hand}_thumb_roll_joint"] = -0.26
                    q_joints[f"{hand}_thumb_yaw1_joint"] = sgn_t * 1.38
                    q_joints[f"{hand}_thumb_yaw2_joint"] = -sgn_t * 0.35
                    q_joints[f"{hand}_thumb_yaw3_joint"] = -sgn_t * 0.88
                    dof_names.extend([
                        f"{hand}_thumb_pitch_joint",
                        f"{hand}_thumb_roll_joint",
                        f"{hand}_thumb_yaw1_joint",
                        f"{hand}_thumb_yaw2_joint",
                        f"{hand}_thumb_yaw3_joint",
                    ])
                elif wide_spread:
                    sgn_t = 1.0 if hand == "right" else -1.0
                    q_joints[f"{hand}_thumb_pitch_joint"] = -0.18
                    q_joints[f"{hand}_thumb_roll_joint"] = -1.12
                    q_joints[f"{hand}_thumb_yaw1_joint"] = sgn_t * 0.22
                    q_joints[f"{hand}_thumb_yaw2_joint"] = -sgn_t * 0.08
                    q_joints[f"{hand}_thumb_yaw3_joint"] = -sgn_t * 0.08
                    dof_names.extend([
                        f"{hand}_thumb_pitch_joint",
                        f"{hand}_thumb_roll_joint",
                        f"{hand}_thumb_yaw1_joint",
                        f"{hand}_thumb_yaw2_joint",
                        f"{hand}_thumb_yaw3_joint",
                    ])
                else:
                    q_joints[f"{hand}_thumb_roll_joint"] = -1.16 if not is_b else -1.14
                    dof_names.extend([
                        f"{hand}_thumb_pitch_joint",
                        f"{hand}_thumb_roll_joint",
                        f"{hand}_thumb_yaw1_joint",
                    ])
            else:
                sgn = (-1.0 if f == "little" else 1.0) if hand == "right" else -1.0
                if is_abducted_single and f == "little":
                    sgn_h = 1.0 if hand == "right" else -1.0
                    q_joints[f"{hand}_little-finger_pitch_joint"] = -0.22 * sgn_h
                    q_joints[f"{hand}_little-finger_yaw_joint"] = -0.28 * sgn_h
                    q_joints[f"{hand}_little-finger_roll1_joint"] = -0.60
                    q_joints[f"{hand}_little-finger_roll2_joint"] = -0.36
                    q_joints[f"{hand}_little-finger_roll3_joint"] = -0.22
                    dof_names.append(f"{hand}_little-finger_pitch_joint")
                else:
                    dx_err = (kx - origin_x) - (wx0 + pad_map[f][0])
                    q_joints[f"{hand}_{f}-finger_yaw_joint"] = float(np.clip(-dx_err / 0.048, -0.30, 0.30))
                    if f == "little" and wide_spread:
                        q_joints[f"{hand}_little-finger_pitch_joint"] = -0.18 if hand == "right" else 0.18
                    if is_octave_spread:
                        q_joints[f"{hand}_{f}-finger_roll1_joint"] = sgn * 0.12
                        q_joints[f"{hand}_{f}-finger_roll2_joint"] = -0.78
                        q_joints[f"{hand}_{f}-finger_roll3_joint"] = -0.36
                    elif is_multi and has_black and has_white and not thumb_is_black:
                        if is_b:
                            q_joints[f"{hand}_{f}-finger_roll1_joint"] = sgn * 0.62
                            q_joints[f"{hand}_{f}-finger_roll2_joint"] = -0.18
                            q_joints[f"{hand}_{f}-finger_roll3_joint"] = -0.12
                        else:
                            q_joints[f"{hand}_{f}-finger_roll1_joint"] = sgn * 0.90
                            q_joints[f"{hand}_{f}-finger_roll2_joint"] = -0.82
                            q_joints[f"{hand}_{f}-finger_roll3_joint"] = -0.58
                    elif wide_spread and thumb_is_black:
                        q_joints[f"{hand}_{f}-finger_roll1_joint"] = sgn * (0.64 if is_b else 0.78)
                        q_joints[f"{hand}_{f}-finger_roll2_joint"] = -0.45 if is_b else -0.62
                        q_joints[f"{hand}_{f}-finger_roll3_joint"] = -0.25 if is_b else -0.42
                    else:
                        q_joints[f"{hand}_{f}-finger_roll1_joint"] = sgn * (0.69 if not is_b else 0.67)
                    if f == "little" and wide_spread:
                        dof_names.append(f"{hand}_little-finger_pitch_joint")
                dof_names.extend([
                    f"{hand}_{f}-finger_roll1_joint",
                    f"{hand}_{f}-finger_yaw_joint",
                    f"{hand}_{f}-finger_roll2_joint",
                    f"{hand}_{f}-finger_roll3_joint",
                ])

        # Pack decision vector x = [wx, wy, wz, active_finger_dofs...] with strict anti-violation safety margins
        x_vec = np.zeros(len(dof_names), dtype=np.float64)
        x_vec[0], x_vec[1], x_vec[2] = wx0, wy0, wz0
        for idx_d in range(3, len(dof_names)):
            x_vec[idx_d] = q_joints[dof_names[idx_d]]

        lo_bounds = np.zeros(len(dof_names), dtype=np.float64)
        hi_bounds = np.zeros(len(dof_names), dtype=np.float64)
        for idx_d, nm in enumerate(dof_names):
            r_lo, r_hi = self.jnt_range[nm]
            if idx_d < 3:
                lo_bounds[idx_d] = r_lo + 0.002
                hi_bounds[idx_d] = r_hi - 0.002
            elif nm.endswith("-finger_yaw_joint"):
                lo_bounds[idx_d] = r_lo + 0.032
                hi_bounds[idx_d] = r_hi - 0.032
            elif nm.endswith("_pitch_joint"):
                lo_bounds[idx_d] = r_lo + 0.068
                hi_bounds[idx_d] = r_hi - 0.068
            else:
                lo_bounds[idx_d] = r_lo + 0.022
                hi_bounds[idx_d] = r_hi - 0.022

        if is_multi and not has_thumb:
            if has_black and has_white:
                hi_bounds[1] = min(hi_bounds[1], 0.062 if solve_mode == "extended" else 0.038)
            elif not has_black:
                hi_bounds[1] = min(hi_bounds[1], 0.022)
        x_vec = np.clip(x_vec, lo_bounds, hi_bounds)
        x_ref = x_vec.copy()

        # Damped Least-Squares (DLS) numerical Jacobian refinement
        n_act = len(assignments)
        eps = 1e-4
        damping_lambda = 0.030 if (solve_mode == "extended") else 0.035
        reg_weights = np.full(len(dof_names), 0.035 if (solve_mode in ("extended", "abducted_single")) else 0.08, dtype=np.float64)
        reg_weights[:3] = [0.045 if is_abducted_single else 0.015, 0.035, 0.10]

        def _eval_residuals(xv: np.ndarray) -> np.ndarray:
            for idx_d in range(3, len(dof_names)):
                q_joints[dof_names[idx_d]] = float(xv[idx_d])
            self._set_hand_state(hand, (float(xv[0]), float(xv[1]), float(xv[2])), q_joints)
            res = np.zeros(3 * n_act, dtype=np.float64)
            for ai, (f, pitch) in enumerate(assignments):
                pt = self._distal_contact_point(hand, f)
                tgt = targets_3d[f]
                is_b = KEY_INFO[MIDI_TO_KEY[pitch]][2]
                wx_w = 2.4 if is_b else 1.9
                if solve_mode == "extended":
                    y_lo_ok = 0.059 if is_b else 0.006
                    y_hi_ok = 0.142 if is_b else (0.136 if thumb_is_black else 0.045)
                    if pt[1] < y_lo_ok:
                        wy_err = 1.6 * (y_lo_ok + 0.003 - pt[1])
                    elif pt[1] > y_hi_ok:
                        wy_err = 1.6 * (y_hi_ok - 0.003 - pt[1])
                    else:
                        wy_err = 0.12 * (tgt[1] - pt[1])
                else:
                    wy_w = 1.1 if (is_multi and (has_black or has_thumb)) else 0.7
                    wy_err = wy_w * (tgt[1] - pt[1])
                wz_w = 1.8
                res[3 * ai + 0] = wx_w * (tgt[0] - pt[0])
                res[3 * ai + 1] = wy_err
                res[3 * ai + 2] = wz_w * (tgt[2] - pt[2])
            return res

        max_iters = 6 if (n_act == 1 and is_abducted_single) else (4 if n_act == 1 else (18 if solve_mode == "extended" else 10))
        for _ in range(max_iters):
            r0 = _eval_residuals(x_vec)
            if float(np.max(np.abs(r0))) < 0.0012:
                break
            jac = np.zeros((len(r0), len(x_vec)), dtype=np.float64)
            jac[0::3, 0] = [2.4 if KEY_INFO[MIDI_TO_KEY[p]][2] else 1.9 for _, p in assignments]
            jac[2::3, 2] = 1.8
            start_fd = 1 if solve_mode == "extended" else 3
            if start_fd == 3:
                jac[1::3, 1] = 1.1 if (is_multi and (has_black or has_thumb)) else 0.7
            for k in range(start_fd, len(x_vec)):
                xk_orig = x_vec[k]
                x_vec[k] = min(hi_bounds[k], xk_orig + eps)
                step_h = x_vec[k] - xk_orig
                if abs(step_h) < 1e-7:
                    x_vec[k] = max(lo_bounds[k], xk_orig - eps)
                    step_h = x_vec[k] - xk_orig
                rk = _eval_residuals(x_vec)
                jac[:, k] = -(rk - r0) / step_h
                x_vec[k] = xk_orig

            jt_j = jac.T @ jac + np.diag((damping_lambda ** 2) + reg_weights ** 2)
            rhs = jac.T @ r0 - (reg_weights ** 2) * (x_vec - x_ref)
            dx = np.linalg.solve(jt_j, rhs)
            dx = np.clip(dx, -0.14, 0.14)
            dx[:3] = np.clip(dx[:3], -0.028, 0.028)
            x_vec = np.clip(x_vec + dx, lo_bounds, hi_bounds)

        for idx_d in range(3, len(dof_names)):
            q_joints[dof_names[idx_d]] = float(x_vec[idx_d])
        final_wrist = (round(float(x_vec[0]), 6), round(float(x_vec[1]), 6), round(float(x_vec[2]), 6))
        self._set_hand_state(hand, final_wrist, q_joints)

        max_xy_err = 0.0
        fail_reason: str | None = None
        for f, pitch in assignments:
            pt = self._distal_contact_point(hand, f)
            _, kx, is_b = KEY_INFO[MIDI_TO_KEY[pitch]]
            x_err = abs(float(pt[0] - kx))
            y_val = float(pt[1])
            z_val = float(pt[2])
            max_xy_err = max(max_xy_err, x_err)

            x_tol = 0.0038 if is_b else 0.0078
            if x_err > x_tol:
                fail_reason = f"{f}_x_off_key({x_err*1000:.1f}mm>{x_tol*1000:.1f}mm)"
                break
            if is_b and not (0.056 <= y_val <= 0.114):
                fail_reason = f"{f}_y_missed_black({y_val*1000:.1f}mm)"
                break
            if not is_b and not (0.001 <= y_val <= 0.114):
                fail_reason = f"{f}_y_in_front_of_piano({y_val*1000:.1f}mm)"
                break
            z_surface = (WHITE_H + BLACK_H) if is_b else WHITE_H
            min_dip = 0.0042 if is_b else 0.0052
            if z_val > z_surface - min_dip:
                fail_reason = f"{f}_insufficient_press_depth(z={z_val*1000:.1f}mm)"
                break

        min_clear, col_desc = self._check_non_target_clearance(hand, target_pitches)
        if fail_reason is None and col_desc is not None:
            if is_multi and final_wrist[2] + 0.004 <= wz_hi:
                lifted_w = (final_wrist[0], final_wrist[1], round(final_wrist[2] + 0.004, 6))
                q_try = dict(q_joints)
                for f, _ in assignments:
                    if f == "thumb":
                        jn = f"{hand}_thumb_roll_joint"
                        q_try[jn] = max(self.jnt_range[jn][0] + 0.024, q_try[jn] - 0.10)
                    else:
                        sgn = (-1.0 if f == "little" else 1.0) if hand == "right" else -1.0
                        jn = f"{hand}_{f}-finger_roll1_joint"
                        lo_j, hi_j = self.jnt_range[jn]
                        q_try[jn] = float(np.clip(q_try[jn] + sgn * 0.10, lo_j + 0.024, hi_j - 0.024))
                self._set_hand_state(hand, lifted_w, q_try)
                mc2, cd2 = self._check_non_target_clearance(hand, target_pitches)
                if cd2 is None:
                    final_wrist = lifted_w
                    q_joints = q_try
                    min_clear = mc2
                    col_desc = None

            if col_desc is not None:
                fail_reason = f"neighbor_collision:{col_desc}"

        ready_joints = dict(q_joints)
        for f, _ in assignments:
            if f == "thumb":
                jn_r = f"{hand}_thumb_roll_joint"
                iv_r = idle_base[jn_r]
                if is_octave_spread or is_abducted_single:
                    jn_p = f"{hand}_thumb_pitch_joint"
                    jn_y3 = f"{hand}_thumb_yaw3_joint"
                    ready_joints[jn_p] = round(min(-0.10, q_joints[jn_p] + 0.22), 5)
                    ready_joints[jn_r] = round(min(0.04, q_joints[jn_r] + 0.18), 5)
                    sgn_t = 1.0 if hand == "right" else -1.0
                    ready_joints[jn_y3] = round(q_joints[jn_y3] + sgn_t * 0.34, 5)
                else:
                    ready_joints[jn_r] = round(iv_r + 0.32 * (q_joints[jn_r] - iv_r), 5)
            else:
                jn1 = f"{hand}_{f}-finger_roll1_joint"
                iv1 = idle_base[jn1]
                if is_octave_spread and abs(q_joints[jn1] - iv1) < 0.28:
                    jn2 = f"{hand}_{f}-finger_roll2_joint"
                    jn3 = f"{hand}_{f}-finger_roll3_joint"
                    ready_joints[jn1] = round(0.0, 5)
                    ready_joints[jn2] = round(min(-0.18, q_joints[jn2] + 0.38), 5)
                    ready_joints[jn3] = round(min(-0.14, q_joints[jn3] + 0.20), 5)
                else:
                    ready_joints[jn1] = round(0.26 * q_joints[jn1], 5)

        press_joints = {k: round(float(v), 5) for k, v in q_joints.items()}
        ready_joints = {k: round(float(v), 5) for k, v in ready_joints.items()}
        w_wx = round(origin_x + final_wrist[0], 6)
        x_ext = self._compute_hand_x_extent_rel(hand, w_wx)

        return HandPoseSolution(
            feasible=(fail_reason is None),
            hand=hand,
            wrist_xyz=final_wrist,
            world_wrist_x=w_wx,
            ready_joints=ready_joints,
            press_joints=press_joints,
            max_xy_error_m=round(max_xy_err, 5),
            min_non_target_clearance_m=round(min_clear, 5),
            failure_reason=fail_reason,
            x_extent_rel=x_ext,
        )


def evaluate_wrist_yaw_rotation_benefit() -> dict[str, object]:
    """Stage 3 analytical/kinematic evaluation of adding a 4th wrist yaw DoF (`+-25 deg`)."""
    theta_deg = round(math.degrees(math.atan2(0.0660, 0.1069)), 2)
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
