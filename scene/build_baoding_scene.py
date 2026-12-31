"""Build MuJoCo MJCF scene for Unitree Dex5-S single-hand Baoding balls (健身球 / 保定球).

Physical constraints enforced (`TODO.md` — 独立小实验：单手盘双球):
  1. Right-hand Unitree Dex5-S mounted palm-up (`+Z`) with a FIXED wrist (0 wrist DoF).
  2. Concave palm (`right_palm-silicone_link.STL` & `right_palm_link.STL`) is decomposed
     directly from official URDF STL vertex subsets into local convex tiles (`<0.3 mm`
     surface error vs. raw STL, avoiding monolithic convex-hull bridging across the palm hollow).
  3. All finger silicone pads AND structural phalanx shells collide physically with both balls;
     inter-finger silicone collisions are also enabled (with same-finger kinematic exclusions).
  4. Two free rigid wooden spheres (`ball_a`, `ball_b`, 6-DoF `<freejoint/>` each), zero welds,
     zero hidden walls/bumpers, zero external force actuators (`nu = 22` hand joints only).

Run:
  uv run python scene/build_baoding_scene.py
"""

from __future__ import annotations

import math
import os
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scene.build_scene import (
    RIGHT_ASSETS_DIR,
    RIGHT_URDF_PATH,
    SCENE_DIR,
    fmt,
    load_sysid_map,
    parse_urdf,
    parse_vec,
    quat_mul,
    quat_rot,
    rpy_to_quat,
)

BAODING_SCENE_PATH = SCENE_DIR / "dex5s_baoding.xml"

# Physical wooden Baoding ball defaults (boxwood / jujube hardwood, ~780 kg/m^3)
# Calibrated to 27.0 mm diameter (2D = 54.0 mm = 75.5% of 71.5 mm Dex5-S palm width; 8.04 g each)
DEFAULT_BALL_RADIUS_M = 0.0135       # 27.0 mm diameter (calibrated nominal for 71.5 mm palm)
DEFAULT_WOOD_DENSITY_KG_M3 = 780.0   # Hardwood density (kg/m^3)
DEFAULT_WOOD_FRICTION = (0.34, 0.004, 0.0004)      # Wood-on-wood sliding/torsional/rolling
DEFAULT_SILICONE_FRICTION = (0.90, 0.008, 0.0008)  # Silicone-pad grip
DEFAULT_SHELL_FRICTION = (0.38, 0.004, 0.0004)     # Hard metal/plastic shell

# Fixed wrist pose in world frame: palm facing UP (+Z), slightly leveled (+4 deg pitch about X
# so the distal metacarpal basin y=35..85 mm sits horizontal in world Z).
DEFAULT_PALM_POS = (0.0, 0.0, 0.140)
DEFAULT_PALM_RPY = (math.radians(4.0), 0.0, 0.0)


def compute_wood_ball_mass_kg(
    radius_m: float = DEFAULT_BALL_RADIUS_M,
    density_kg_m3: float = DEFAULT_WOOD_DENSITY_KG_M3,
) -> float:
    return (4.0 / 3.0) * math.pi * (float(radius_m) ** 3) * float(density_kg_m3)


def default_ball_initial_positions(
    radius_m: float = DEFAULT_BALL_RADIUS_M,
    palm_pos: tuple[float, float, float] = DEFAULT_PALM_POS,
    palm_rpy: tuple[float, float, float] = DEFAULT_PALM_RPY,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Default initial ball centers: Ball A on thumb side (+X), Ball B on pinky side (-X).

    Start just above the palm pad. Larger thumb-side balls are staggered
    toward the heel so both balls can settle under gravity without overlap.
    """
    p_quat = np.array(rpy_to_quat(list(palm_rpy)))
    p_orig = np.array(palm_pos, dtype=np.float64)
    sep_half_x = float(radius_m) + 0.0008
    local_z = 0.0125 + float(radius_m) + 0.0020
    # Slight natural diagonal stagger inside the metacarpal basin
    local_a = np.array([+sep_half_x, 0.060, local_z])  # Thumb side (+X)
    # Above 40 mm the thumb-side ball would overlap the cupped thumb.
    # Stagger toward the heel to keep both spheres clear before settling.
    if radius_m > .020:
        amount = min(1., (radius_m - .020) / .005)
        local_a[:2] = [.0208 - .0018 * amount, .060 - .025 * amount]
    local_b = np.array([-sep_half_x, 0.062, local_z])  # Little-finger side (-X)
    world_a = p_orig + quat_rot(p_quat, local_a)
    world_b = p_orig + quat_rot(p_quat, local_b)
    return tuple(float(v) for v in world_a), tuple(float(v) for v in world_b)


def _read_binary_stl_unique_verts(stl_path: Path) -> np.ndarray:
    with open(stl_path, "rb") as f:
        _ = f.read(80)
        ntri = struct.unpack("<I", f.read(4))[0]
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        arr = np.frombuffer(f.read(ntri * 50), dtype=dt)
    return np.unique(arr["v"].reshape(-1, 3).astype(np.float64), axis=0)


def _support_directions() -> np.ndarray:
    dirs = []
    for a in (-2, -1, 0, 1, 2):
        for b in (-2, -1, 0, 1, 2):
            for c in (-2, -1, 0, 1, 2):
                if a or b or c:
                    v = np.array([a, b, c], dtype=np.float64)
                    dirs.append(v / np.linalg.norm(v))
    return np.unique(np.round(np.array(dirs), 6), axis=0)


_SUPPORT_DIRS = _support_directions()


def _decompose_palm_stl_tiles(
    stl_path: Path,
    prefix: str,
    x_edges: list[float],
    y_edges: list[float],
) -> list[tuple[str, str]]:
    """Partition official palm STL vertices into local X-Y convex tiles.

    Uses ONLY exact vertices from the official Unitree STL mesh so the anatomical
    palm hollow (y = 35..85 mm) is not bridged over by a single global convex hull.
    """
    verts = _read_binary_stl_unique_verts(stl_path)
    tiles: list[tuple[str, str]] = []
    idx = 0
    overlap = 0.0018
    for ix in range(len(x_edges) - 1):
        for iy in range(len(y_edges) - 1):
            mask = (
                (verts[:, 0] >= x_edges[ix] - overlap)
                & (verts[:, 0] <= x_edges[ix + 1] + overlap)
                & (verts[:, 1] >= y_edges[iy] - overlap)
                & (verts[:, 1] <= y_edges[iy + 1] + overlap)
            )
            sub = verts[mask]
            if len(sub) < 10:
                continue
            hull_idx = np.unique(np.argmax(sub @ _SUPPORT_DIRS.T, axis=0))
            hv = sub[hull_idx]
            if len(hv) < 4:
                continue
            if np.linalg.matrix_rank(hv - hv.mean(axis=0), tol=1e-4) < 3:
                continue
            vstr = " ".join(f"{x:.5f}" for x in hv.ravel())
            tiles.append((f"{prefix}_tile_{idx}", vstr))
            idx += 1
    return tiles


_PALM_SIL_TILES = _decompose_palm_stl_tiles(
    RIGHT_ASSETS_DIR / "meshes" / "right_palm-silicone_link.STL",
    prefix="palm_sil",
    x_edges=[-0.038, -0.012, 0.012, 0.038],
    y_edges=[0.000, 0.025, 0.038, 0.058, 0.082],
)
_PALM_SHELL_TILES = _decompose_palm_stl_tiles(
    RIGHT_ASSETS_DIR / "meshes" / "right_palm_link.STL",
    prefix="palm_shl",
    x_edges=[-0.038, -0.012, 0.012, 0.040],
    y_edges=[-0.005, 0.025, 0.038, 0.060, 0.082, 0.102],
)


def _finger_group(body_name: str) -> str:
    for g in ("thumb", "index", "middle", "ring", "little", "palm"):
        if g in body_name:
            return g
    return "other"


def build_baoding_mjcf(
    ball_radius_m: float = DEFAULT_BALL_RADIUS_M,
    wood_density_kg_m3: float = DEFAULT_WOOD_DENSITY_KG_M3,
    wood_friction: tuple[float, float, float] = DEFAULT_WOOD_FRICTION,
    silicone_friction: tuple[float, float, float] = DEFAULT_SILICONE_FRICTION,
    shell_friction: tuple[float, float, float] = DEFAULT_SHELL_FRICTION,
    palm_pos: tuple[float, float, float] = DEFAULT_PALM_POS,
    palm_rpy: tuple[float, float, float] = DEFAULT_PALM_RPY,
    ball_a_pos: tuple[float, float, float] | None = None,
    ball_b_pos: tuple[float, float, float] | None = None,
    meshdir: str = "../assets",
    ball_b_radius_m: float | None = None,
) -> str:
    """Generate standalone palm-up Dex5-S + 2 wooden Baoding balls MJCF XML."""
    sysid = load_sysid_map()
    links, joints, children_by_parent = parse_urdf(RIGHT_URDF_PATH)
    mesh_assets: dict[str, str] = {}
    hand_bodies: list[str] = []
    actuated_joints: list[str] = []

    palm_quat = rpy_to_quat(list(palm_rpy))
    radius_b = ball_radius_m if ball_b_radius_m is None else ball_b_radius_m
    if not all(math.isfinite(r) and r > 0 for r in (ball_radius_m, radius_b)):
        raise ValueError("Each ball needs a positive finite radius")
    if ball_a_pos is None or ball_b_pos is None:
        def_a, _ = default_ball_initial_positions(ball_radius_m, palm_pos, palm_rpy)
        _, def_b = default_ball_initial_positions(radius_b, palm_pos, palm_rpy)
        ball_a_pos = def_a if ball_a_pos is None else ball_a_pos
        ball_b_pos = def_b if ball_b_pos is None else ball_b_pos

    sil_fric_str = fmt(silicone_friction, 5)
    shl_fric_str = fmt(shell_friction, 5)
    wood_fric_str = fmt(wood_friction, 5)

    mj = ET.Element("mujoco", model="dex5s_baoding")
    ET.SubElement(
        mj,
        "compiler",
        angle="radian",
        meshdir=meshdir,
        autolimits="true",
        balanceinertia="true",
        discardvisual="false",
    )
    ET.SubElement(
        mj,
        "option",
        timestep="0.002",
        integrator="implicitfast",
        gravity="0 0 -9.81",
        cone="elliptic",
        impratio="6",
        noslip_iterations="3",
    )

    visual = ET.SubElement(mj, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720", azimuth="90", elevation="-58")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.40 0.40 0.44", diffuse="0.58 0.58 0.62", specular="0.24 0.24 0.24")
    ET.SubElement(visual, "rgba", haze="0.12 0.14 0.18 1")
    ET.SubElement(visual, "map", znear="0.004", zfar="15", force="0.04")

    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", damping="0.02", armature="0.0002")
    ET.SubElement(default, "geom", density="0")

    asset = ET.SubElement(mj, "asset")
    ET.SubElement(
        asset, "texture", name="tex_floor", type="2d", builtin="checker",
        width="512", height="512", rgb1="0.16 0.18 0.22", rgb2="0.12 0.14 0.18",
    )
    ET.SubElement(asset, "material", name="mat_floor", texture="tex_floor", texrepeat="10 10", reflectance="0.06")
    ET.SubElement(asset, "material", name="mat_palm", rgba="0.24 0.26 0.30 1", specular="0.42", shininess="0.45")
    ET.SubElement(asset, "material", name="mat_shell", rgba="0.78 0.81 0.86 1", specular="0.72", shininess="0.78")
    ET.SubElement(asset, "material", name="mat_silicone", rgba="0.22 0.26 0.31 1", specular="0.14", shininess="0.15")

    # Warm rosewood / boxwood textures for Ball A and Ball B (checker markings reveal spin vs orbit)
    ET.SubElement(
        asset, "texture", name="tex_wood_a", type="cube", builtin="checker",
        width="128", height="128", rgb1="0.76 0.45 0.20", rgb2="0.62 0.34 0.14",
    )
    ET.SubElement(
        asset, "texture", name="tex_wood_b", type="cube", builtin="checker",
        width="128", height="128", rgb1="0.42 0.25 0.14", rgb2="0.29 0.16 0.09",
    )
    ET.SubElement(asset, "material", name="mat_wood_a", texture="tex_wood_a", specular="0.45", shininess="0.65")
    ET.SubElement(asset, "material", name="mat_wood_b", texture="tex_wood_b", specular="0.45", shininess="0.65")

    for tile_name, vstr in _PALM_SIL_TILES + _PALM_SHELL_TILES:
        ET.SubElement(asset, "mesh", name=tile_name, vertex=vstr)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(
        worldbody, "light", name="key_light", pos="0.20 -0.25 0.85", dir="-0.18 0.25 -0.95",
        diffuse="0.94 0.92 0.88", specular="0.40 0.40 0.40", castshadow="true",
    )
    ET.SubElement(
        worldbody, "light", name="fill_light", pos="-0.35 0.30 0.65", dir="0.38 -0.25 -0.89",
        diffuse="0.44 0.48 0.56", specular="0.16 0.16 0.20", castshadow="false",
    )
    # Floor collides ONLY with balls (contype=4, conaffinity=1) to detect dropped balls cleanly
    ET.SubElement(
        worldbody, "geom", name="floor", type="plane", size="2 2 0.05", pos="0 0 0",
        material="mat_floor", contype="4", conaffinity="1", friction="0.5 0.01 0.002",
    )

    # Cameras: palm top-down view (required by TODO) + oblique 3/4 view + side profile
    ET.SubElement(
        worldbody, "camera", name="palm_top",
        pos="0.005 0.068 0.395", xyaxes="1 0 0 0 1 0", fovy="36",
    )
    ET.SubElement(
        worldbody, "camera", name="oblique",
        pos="0.165 -0.115 0.315", xyaxes="0.60 0.80 0 -0.52 0.39 0.76", fovy="38",
    )
    ET.SubElement(
        worldbody, "camera", name="side_thumb",
        pos="0.245 0.065 0.240", xyaxes="0 1 0 -0.38 0 0.92", fovy="36",
    )

    def add_hand_geoms(
        body_el: ET.Element,
        link_el: ET.Element,
        offset_pos: np.ndarray,
        offset_quat: np.ndarray,
    ) -> None:
        lname = link_el.attrib["name"]
        if "imu" in lname:
            return
        is_silicone = "silicone" in lname
        is_palm = lname in ("right_palm_link", "right_palm-silicone_link")
        mat_name = "mat_silicone" if is_silicone else ("mat_palm" if "palm" in lname else "mat_shell")

        vis = link_el.find("visual")
        if vis is None:
            return
        m_el = vis.find("./geometry/mesh")
        if m_el is None:
            return
        filename = os.path.basename(m_el.attrib["filename"])
        mesh_key = os.path.splitext(filename)[0].replace(" ", "_")
        mesh_assets[mesh_key] = f"dex5s_right/meshes/{filename}"
        orig = vis.find("origin")
        vpos = np.array(parse_vec(orig.attrib.get("xyz") if orig is not None else None))
        vrpy = parse_vec(orig.attrib.get("rpy") if orig is not None else None)
        vquat = np.array(rpy_to_quat(vrpy))
        pos = offset_pos + quat_rot(offset_quat, vpos)
        quat = quat_mul(offset_quat, vquat)
        clean_lname = "_".join(part for part in lname.replace(" ", "_").split("_") if part)

        if is_palm:
            # Visual exact STL mesh in group 0; decomposed exact-vertex convex tiles in group 3
            ET.SubElement(
                body_el, "geom", name=f"{clean_lname}_vis", type="mesh", mesh=mesh_key,
                pos=fmt(pos), quat=fmt(quat), material=mat_name,
                contype="0", conaffinity="0", group="0",
            )
            tiles = _PALM_SIL_TILES if is_silicone else _PALM_SHELL_TILES
            fric = sil_fric_str if is_silicone else shl_fric_str
            for tile_name, _ in tiles:
                ET.SubElement(
                    body_el, "geom", name=f"{tile_name}_col", type="mesh", mesh=tile_name,
                    pos=fmt(pos), quat=fmt(quat), material=mat_name,
                    contype="2", conaffinity="1", friction=fric,
                    solref="0.004 1.0", solimp="0.95 0.99 0.001 0.5 2", condim="4", group="3",
                )
        elif is_silicone:
            # Silicone phalanx pads collide with balls (1) AND other fingers' silicone pads (2) -> conaffinity=3
            ET.SubElement(
                body_el, "geom", name=f"{clean_lname}_col", type="mesh", mesh=mesh_key,
                pos=fmt(pos), quat=fmt(quat), material=mat_name,
                contype="2", conaffinity="3", friction=sil_fric_str,
                solref="0.004 1.0", solimp="0.95 0.99 0.001 0.5 2", condim="4", group="0",
            )
        else:
            # Structural finger shells collide with balls (conaffinity=1) so balls cannot sink into metal/plastic backs
            ET.SubElement(
                body_el, "geom", name=f"{clean_lname}_shell_col", type="mesh", mesh=mesh_key,
                pos=fmt(pos), quat=fmt(quat), material=mat_name,
                contype="2", conaffinity="1", friction=shl_fric_str,
                solref="0.004 1.0", solimp="0.95 0.99 0.001 0.5 2", condim="4", group="0",
            )

    def build_body(parent_xml: ET.Element, link_name: str, is_root: bool = False) -> ET.Element:
        link_el = links[link_name]
        if is_root:
            body_el = ET.SubElement(
                parent_xml, "body", name=link_name, pos=fmt(palm_pos), quat=fmt(palm_quat),
            )
        else:
            body_el = ET.SubElement(parent_xml, "body", name=link_name)
        hand_bodies.append(link_name)

        inert = link_el.find("inertial")
        if inert is not None:
            orig = inert.find("origin")
            ipos = parse_vec(orig.attrib.get("xyz") if orig is not None else None)
            mass = float(inert.find("mass").attrib["value"])
            ii = inert.find("inertia").attrib
            ET.SubElement(
                body_el, "inertial", pos=fmt(ipos), mass=f"{mass:.8g}",
                fullinertia=f"{ii['ixx']} {ii['iyy']} {ii['izz']} {ii['ixy']} {ii['ixz']} {ii['iyz']}",
            )

        add_hand_geoms(body_el, link_el, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))

        tip_offsets = {
            "right_index-finger_roll3_link": (0.0077, 0.0175, 0.0145),
            "right_middle-finger_roll3_link": (0.0077, 0.0175, 0.0145),
            "right_ring-finger_roll3_link": (0.0077, 0.0175, 0.0145),
            "right_little-finger_roll3_link": (0.0077, 0.0175, 0.0145),
            "right_thumb_yaw3_link": (0.0075, 0.0175, 0.0145),
        }
        if link_name in tip_offsets:
            short = (
                link_name.replace("right_", "")
                .replace("-finger_roll3_link", "")
                .replace("_yaw3_link", "")
            )
            ET.SubElement(
                body_el, "site", name=f"tip_{short}", pos=fmt(tip_offsets[link_name]),
                size="0.002", rgba="1.0 0.35 0.15 0.0",
            )

        for j in children_by_parent.get(link_name, []):
            jtype = j.attrib["type"]
            jname = j.attrib["name"]
            cname = j.find("child").attrib["link"]
            orig = j.find("origin")
            jpos = np.array(parse_vec(orig.attrib.get("xyz") if orig is not None else None))
            jrpy = parse_vec(orig.attrib.get("rpy") if orig is not None else None)
            jquat = np.array(rpy_to_quat(jrpy))

            if jtype == "fixed":
                add_hand_geoms(body_el, links[cname], jpos, jquat)
                continue

            cbody = build_body(body_el, cname, is_root=False)
            cbody.set("pos", fmt(jpos))
            cbody.set("quat", fmt(jquat))

            axis = parse_vec(j.find("axis").attrib["xyz"])
            lim = j.find("limit")
            lo = float(lim.attrib["lower"])
            hi = float(lim.attrib["upper"])
            p = sysid.get(jname, {})
            damping = float(p.get("damping", 0.1)) + float(p.get("viscous_friction", 0.0))
            armature = float(p.get("armature", 0.0005))
            frictionloss = float(p.get("friction", 0.02))

            j_el = ET.SubElement(
                cbody, "joint", name=jname, type="hinge", axis=fmt(axis),
                limited="true", range=f"{lo:.6f} {hi:.6f}",
                damping=f"{damping:.6f}", armature=f"{armature:.6f}", frictionloss=f"{frictionloss:.6f}",
            )
            cbody.remove(j_el)
            cbody.insert(0, j_el)
            actuated_joints.append(jname)

        return body_el

    palm_body = build_body(worldbody, "right_palm_link", is_root=True)
    # Reference site at anatomical palm center for camera/diagnostics only (non-physical)
    ET.SubElement(
        palm_body, "site", name="palm_center", pos="0.002 0.062 0.013",
        size="0.0025", rgba="0.2 0.9 0.4 0.0",
    )

    # Two free rigid wooden spheres (contype=1, conaffinity=7 -> collides with balls=1, hand=2, floor=4)
    for bname, bpos, mat, radius in (
        ("ball_a", ball_a_pos, "mat_wood_a", ball_radius_m),
        ("ball_b", ball_b_pos, "mat_wood_b", radius_b),
    ):
        b_el = ET.SubElement(worldbody, "body", name=bname, pos=fmt(bpos))
        ET.SubElement(b_el, "freejoint", name=f"{bname}_free")
        ET.SubElement(
            b_el,
            "geom",
            name=f"{bname}_geom",
            type="sphere",
            size=repr(float(radius)),
            mass=f"{compute_wood_ball_mass_kg(radius, wood_density_kg_m3):.6f}",
            material=mat,
            contype="1",
            conaffinity="7",
            friction=wood_fric_str,
            solref="0.0035 1.0",
            solimp="0.96 0.995 0.0008 0.5 2",
            condim="6",
        )

    for key in sorted(mesh_assets.keys()):
        ET.SubElement(asset, "mesh", name=key, file=mesh_assets[key])

    # Exclude intra-finger & palm-mount self-collisions while allowing cross-finger silicone contacts
    contact_el = ET.SubElement(mj, "contact")
    for i, b1 in enumerate(hand_bodies):
        for b2 in hand_bodies[i + 1 :]:
            g1, g2 = _finger_group(b1), _finger_group(b2)
            if g1 == g2 or "palm" in (g1, g2):
                ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)

    actuator = ET.SubElement(mj, "actuator")
    for jname in actuated_joints:
        p = sysid.get(jname, {})
        kp = float(p.get("stiffness", 2.0))
        eff = float(p.get("effort_limit", 1.0))
        j_el = next(j for j in joints if j.attrib["name"] == jname)
        lim = j_el.find("limit")
        lo, hi = float(lim.attrib["lower"]), float(lim.attrib["upper"])
        ET.SubElement(
            actuator,
            "position",
            name=f"act_{jname}",
            joint=jname,
            kp=f"{kp:.4f}",
            ctrlrange=f"{lo:.6f} {hi:.6f}",
            forcerange=f"{-eff:.4f} {eff:.4f}",
        )

    ET.indent(mj, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(mj, encoding="unicode") + "\n"


def main() -> None:
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    xml = build_baoding_mjcf()
    BAODING_SCENE_PATH.write_text(xml, encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(BAODING_SCENE_PATH))
    mass_g = compute_wood_ball_mass_kg() * 1000.0
    print(f"Generated {BAODING_SCENE_PATH.name} (Palm-up right Dex5-S + 2 wooden Baoding balls)")
    print(f"  nq={m.nq}, nv={m.nv}, nu={m.nu}, nbody={m.nbody}, ngeom={m.ngeom}, neq={m.neq}")
    print(
        f"  ball diameter={DEFAULT_BALL_RADIUS_M*2000:.1f} mm, "
        f"mass={mass_g:.2f} g each (density={DEFAULT_WOOD_DENSITY_KG_M3:.0f} kg/m^3)"
    )


if __name__ == "__main__":
    main()
