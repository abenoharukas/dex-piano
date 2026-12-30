"""Build MuJoCo MJCF scenes for Unitree Dex5-S hands + piano keybeds + sustain pedal.

Generates:
  - scene/dex5s_hand_only.xml  (Standalone right hand with actuators & cameras)
  - scene/dex5s_piano_mvp.xml  (Stage 1A: C4, C#4, D4, D#4 + fixed-wrist Dex5-S)
  - scene/dex5s_piano_88.xml   (Full 88-key grand piano A0-C8 + Right & Left Dex5-S on
                                3-axis wrist rails + physical damper sustain pedal)

Run:
  make build   (or: uv run python scene/build_scene.py)
"""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RIGHT_ASSETS_DIR = ROOT / "assets" / "dex5s_right"
LEFT_ASSETS_DIR = ROOT / "assets" / "dex5s_left"
RIGHT_URDF_PATH = RIGHT_ASSETS_DIR / "dex5s_right.urdf"
LEFT_URDF_PATH = LEFT_ASSETS_DIR / "dex5s_left.urdf"
SYSID_PATH = RIGHT_ASSETS_DIR / "dex5s_sysid_v2.json"
SCENE_DIR = ROOT / "scene"

# Standard acoustic piano key dimensions (meters)
WHITE_W = 0.0225
WHITE_PITCH = 0.0235
WHITE_L = 0.150
WHITE_H = 0.020
KEY_DIP = 0.010  # 10 mm dip at front edge
BLACK_W = 0.012
BLACK_L = 0.095
BLACK_H = 0.012  # height above white key top

# Default right-hand hovering pose for Stage 1A MVP calibration
HOVER_JOINTS = {
    "right_index-finger_roll1_joint": 0.30,
    "right_index-finger_yaw_joint": 0.0,
    "right_index-finger_roll2_joint": -0.35,
    "right_index-finger_roll3_joint": -0.25,
    "right_middle-finger_roll1_joint": 0.02,
    "right_middle-finger_roll2_joint": -0.10,
    "right_middle-finger_roll3_joint": -0.10,
    "right_ring-finger_roll1_joint": 0.02,
    "right_ring-finger_roll2_joint": -0.10,
    "right_ring-finger_roll3_joint": -0.10,
    "right_little-finger_roll1_joint": -0.02,
    "right_little-finger_roll2_joint": -0.10,
    "right_little-finger_roll3_joint": -0.10,
    "right_thumb_pitch_joint": -0.10,
    "right_thumb_roll_joint": 0.0,
    "right_thumb_yaw1_joint": 0.10,
    "right_thumb_yaw2_joint": -0.10,
    "right_thumb_yaw3_joint": -0.10,
}

# Target hover position of index fingertip pad in world frame (over C4 front-center)
INDEX_HOVER_TARGET = np.array([0.0, 0.028, WHITE_H + 0.012])

# Left hand rail origin offset (-14 white keys = -2 octaves at C2, x = -0.329 m)
LEFT_ORIGIN_X_SHIFT = -14 * WHITE_PITCH  # -0.3290 m

MVP_WHITE = [("C4", 0.0), ("D4", WHITE_PITCH)]
MVP_BLACK = [("Cs4", WHITE_PITCH * 0.5), ("Ds4", WHITE_PITCH * 1.5)]

_NOTE_NAMES = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")
_IS_BLACK = (False, True, False, True, False, False, True, False, True, False, True, False)


def key_layout_88() -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Generate all 88 piano keys (A0 MIDI 21 .. C8 MIDI 108) with Middle C (C4) at x = 0.0."""
    raw_whites: list[tuple[str, int]] = []
    raw_blacks: list[tuple[str, int]] = []
    w_idx = 0
    c4_w_idx = -1
    for midi in range(21, 109):
        pc = midi % 12
        octave = (midi // 12) - 1
        name = f"{_NOTE_NAMES[pc]}{octave}"
        if _IS_BLACK[pc]:
            raw_blacks.append((name, w_idx - 1))
        else:
            if name == "C4":
                c4_w_idx = w_idx
            raw_whites.append((name, w_idx))
            w_idx += 1

    assert len(raw_whites) == 52 and len(raw_blacks) == 36 and c4_w_idx == 23
    whites = [(name, (wi - c4_w_idx) * WHITE_PITCH) for name, wi in raw_whites]
    blacks = [(name, (wi + 0.5 - c4_w_idx) * WHITE_PITCH) for name, wi in raw_blacks]
    return whites, blacks


def load_sysid_map() -> dict[str, dict]:
    with open(SYSID_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for entry in data["joints"]:
        name_underscore = entry["name"]
        name_hyphen = name_underscore.replace("_finger_", "-finger_")
        fitted = entry["fitted"]
        out[name_underscore] = fitted
        out[name_hyphen] = fitted
        if name_underscore.startswith("right_"):
            out["left_" + name_underscore[len("right_"):]] = fitted
        if name_hyphen.startswith("right_"):
            out["left_" + name_hyphen[len("right_"):]] = fitted
    return out


def parse_vec(text: str | None, default: tuple[float, ...] = (0.0, 0.0, 0.0)) -> list[float]:
    if not text:
        return list(default)
    return [float(x) for x in text.split()]


def fmt(vals: list[float] | tuple[float, ...] | np.ndarray, prec: int = 6) -> str:
    return " ".join(f"{float(v):.{prec}g}" for v in vals)


def rpy_to_quat(rpy: list[float]) -> list[float]:
    r, p, y = rpy
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y_ = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return [w, x, y_, z]


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]])
    qc = np.array([q[0], -q[1], -q[2], -q[3]])
    return quat_mul(quat_mul(q, qv), qc)[1:]


def parse_urdf(urdf_path: Path):
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links = {el.attrib["name"]: el for el in root.findall("link")}
    joints = list(root.findall("joint"))
    children_by_parent: dict[str, list[ET.Element]] = {}
    for j in joints:
        p = j.find("parent").attrib["link"]
        children_by_parent.setdefault(p, []).append(j)
    return links, joints, children_by_parent


def add_link_geoms(
    parent_xml: ET.Element,
    link_el: ET.Element,
    offset_pos: np.ndarray,
    offset_quat: np.ndarray,
    mesh_assets: dict[str, str],
    mesh_subdir: str,
    hand_side: str = "right",
    silicone_collides: bool = True,
):
    lname = link_el.attrib["name"]
    is_silicone = "silicone" in lname
    if is_silicone:
        mat_name = "mat_silicone" if hand_side == "right" else "mat_silicone_left"
    else:
        mat_name = "mat_palm" if "palm" in lname else "mat_shell"

    # Bitmask design:
    #   Keys:       contype=1, conaffinity=6 (collides with Right=2 and Left=4)
    #   Right hand: contype=2, conaffinity=5 (collides with Keys=1 and Left=4, no intra-hand jam)
    #   Left hand:  contype=4, conaffinity=3 (collides with Keys=1 and Right=2, no intra-hand jam)
    col_contype = "2" if hand_side == "right" else "4"
    col_conaffinity = "5" if hand_side == "right" else "3"

    vis = link_el.find("visual")
    if vis is not None:
        m = vis.find("./geometry/mesh")
        if m is not None:
            filename = os.path.basename(m.attrib["filename"])
            mesh_key = os.path.splitext(filename)[0].replace(" ", "_")
            mesh_assets[mesh_key] = f"{mesh_subdir}/{filename}"
            orig = vis.find("origin")
            vpos = np.array(parse_vec(orig.attrib.get("xyz") if orig is not None else None))
            vrpy = parse_vec(orig.attrib.get("rpy") if orig is not None else None)
            vquat = np.array(rpy_to_quat(vrpy))
            pos = offset_pos + quat_rot(offset_quat, vpos)
            quat = quat_mul(offset_quat, vquat)

            clean_lname = "_".join(part for part in lname.replace(" ", "_").split("_") if part)
            if is_silicone and silicone_collides:
                ET.SubElement(
                    parent_xml,
                    "geom",
                    name=f"{clean_lname}_col",
                    type="mesh",
                    mesh=mesh_key,
                    pos=fmt(pos),
                    quat=fmt(quat),
                    material=mat_name,
                    contype=col_contype,
                    conaffinity=col_conaffinity,
                    friction="0.85 0.01 0.001",
                    solref="0.004 1.0",
                    solimp="0.95 0.99 0.001 0.5 2",
                    condim="4",
                    group="0",
                )
            else:
                ET.SubElement(
                    parent_xml,
                    "geom",
                    name=f"{lname.replace(' ', '_')}_vis",
                    type="mesh",
                    mesh=mesh_key,
                    pos=fmt(pos),
                    quat=fmt(quat),
                    material=mat_name,
                    contype="0",
                    conaffinity="0",
                    group="1",
                )


def _append_hand_tree(
    mount_parent: ET.Element,
    urdf_path: Path,
    mesh_subdir: str,
    hand_side: str,
    hand_root_pos: tuple[float, float, float],
    palm_quat: tuple[float, float, float, float],
    sysid: dict[str, dict],
    mesh_assets: dict[str, str],
) -> tuple[list[str], list[ET.Element]]:
    links, joints, children_by_parent = parse_urdf(urdf_path)
    actuated_joints: list[str] = []
    sgn_x = 1.0 if hand_side == "right" else -1.0

    def build_body(parent_xml: ET.Element, link_name: str, is_root: bool = False):
        link_el = links[link_name]
        if is_root:
            body_el = ET.SubElement(
                parent_xml, "body", name=link_name, pos=fmt(hand_root_pos), quat=fmt(palm_quat),
            )
        else:
            body_el = ET.SubElement(parent_xml, "body", name=link_name)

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

        add_link_geoms(
            body_el, link_el, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]),
            mesh_assets, mesh_subdir=mesh_subdir, hand_side=hand_side,
        )

        tip_offsets = {
            f"{hand_side}_index-finger_roll3_link": (sgn_x * 0.0077, 0.0175, 0.0145),
            f"{hand_side}_middle-finger_roll3_link": (sgn_x * 0.0077, 0.0175, 0.0145),
            f"{hand_side}_ring-finger_roll3_link": (sgn_x * 0.0077, 0.0175, 0.0145),
            f"{hand_side}_little-finger_roll3_link": (sgn_x * 0.0077, 0.0175, 0.0145),
            f"{hand_side}_thumb_yaw3_link": (sgn_x * 0.0075, 0.0175, 0.0145),
        }
        if link_name in tip_offsets:
            short = (
                link_name.replace(f"{hand_side}_", "")
                .replace("-finger_roll3_link", "")
                .replace("_yaw3_link", "")
            )
            site_name = f"tip_{short}" if hand_side == "right" else f"left_tip_{short}"
            ET.SubElement(
                body_el, "site", name=site_name, pos=fmt(tip_offsets[link_name]),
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
                add_link_geoms(
                    body_el, links[cname], jpos, jquat,
                    mesh_assets, mesh_subdir=mesh_subdir, hand_side=hand_side,
                )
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

    build_body(mount_parent, f"{hand_side}_palm_link", is_root=True)
    return actuated_joints, joints


def build_mjcf(
    mode: str,  # "hand_only", "mvp", "piano88"
    palm_pos: tuple[float, float, float] = (0.0, -0.10, 0.12),
    palm_quat: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.0),
) -> tuple[str, list[str]]:
    sysid = load_sysid_map()
    mesh_assets: dict[str, str] = {}

    model_name = {
        "hand_only": "dex5s_hand_only",
        "mvp": "dex5s_piano_mvp",
        "piano88": "dex5s_piano_88",
    }[mode]

    mj = ET.Element("mujoco", model=model_name)

    ET.SubElement(
        mj,
        "compiler",
        angle="radian",
        meshdir="../assets",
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
        impratio="5",
        noslip_iterations="3",
    )

    visual = ET.SubElement(mj, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720", azimuth="135", elevation="-22")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.38 0.38 0.42", diffuse="0.56 0.56 0.60", specular="0.22 0.22 0.22")
    ET.SubElement(visual, "rgba", haze="0.13 0.15 0.19 1")
    ET.SubElement(visual, "map", znear="0.005", zfar="25", force="0.04")
    ET.SubElement(visual, "scale", forcewidth="0.004", contactwidth="0.008", contactheight="0.004", framelength="0.04")

    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", damping="0.02", armature="0.0002")
    ET.SubElement(default, "geom", density="0")

    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "texture", name="tex_floor", type="2d", builtin="checker", width="512", height="512",
                  rgb1="0.15 0.17 0.21", rgb2="0.11 0.13 0.17")
    ET.SubElement(asset, "material", name="mat_floor", texture="tex_floor", texrepeat="12 12", reflectance="0.08")
    ET.SubElement(asset, "material", name="mat_palm", rgba="0.20 0.22 0.26 1", specular="0.35", shininess="0.4")
    ET.SubElement(asset, "material", name="mat_shell", rgba="0.74 0.77 0.82 1", specular="0.55", shininess="0.6")
    ET.SubElement(asset, "material", name="mat_silicone", rgba="0.18 0.62 0.85 1", specular="0.2", shininess="0.2")
    ET.SubElement(asset, "material", name="mat_silicone_left", rgba="0.20 0.76 0.58 1", specular="0.2", shininess="0.2")
    ET.SubElement(asset, "material", name="mat_white_key", rgba="0.96 0.95 0.92 1", specular="0.45", shininess="0.55")
    ET.SubElement(asset, "material", name="mat_black_key", rgba="0.10 0.10 0.12 1", specular="0.35", shininess="0.5")
    ET.SubElement(asset, "material", name="mat_ebony", rgba="0.08 0.07 0.08 1", specular="0.55", shininess="0.75")
    ET.SubElement(asset, "material", name="mat_gold", rgba="0.82 0.66 0.28 1", specular="0.8", shininess="0.8")
    ET.SubElement(asset, "material", name="mat_felt", rgba="0.62 0.09 0.10 1", specular="0.05", shininess="0.1")

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", name="key_light", pos="0.35 -0.60 0.95", dir="-0.22 0.48 -0.85",
                  diffuse="0.95 0.93 0.88", specular="0.38 0.38 0.38", castshadow="true")
    ET.SubElement(worldbody, "light", name="fill_light", pos="-0.60 0.20 0.65", dir="0.50 -0.15 -0.85",
                  diffuse="0.42 0.46 0.54", specular="0.15 0.15 0.18", castshadow="false")
    ET.SubElement(worldbody, "geom", name="floor", type="plane", size="4 4 0.1", pos="0 0 -0.065",
                  material="mat_floor", contype="0", conaffinity="0")

    if mode == "piano88":
        ET.SubElement(worldbody, "camera", name="full_piano", pos="0.06 -0.95 0.58", xyaxes="1 0 0 0 0.52 0.85", fovy="44")
        ET.SubElement(worldbody, "camera", name="overview", pos="0.32 -0.62 0.42", xyaxes="0.92 0.39 0 -0.22 0.51 0.83", fovy="42")
        ET.SubElement(worldbody, "camera", name="hand_closeup", pos="0.14 -0.28 0.21", xyaxes="0.90 0.43 0 -0.24 0.49 0.84", fovy="38")
        ET.SubElement(worldbody, "camera", name="top_view", pos="0.06 0.06 1.15", xyaxes="1 0 0 0 1 0", fovy="46")
    else:
        ET.SubElement(worldbody, "camera", name="overview", pos="0.16 -0.22 0.20", xyaxes="0.80 0.60 0 -0.32 0.42 0.85", fovy="38")
        ET.SubElement(worldbody, "camera", name="side_closeup", pos="-0.18 0.035 0.065", xyaxes="0 -1 0 0.28 0 0.96", fovy="32")
        ET.SubElement(worldbody, "camera", name="top_view", pos="0.02 0.04 0.36", xyaxes="1 0 0 0 1 0", fovy="36")

    # Piano keybed & physical sustain pedal
    if mode in ("mvp", "piano88"):
        white_keys, black_keys = key_layout_88() if mode == "piano88" else (MVP_WHITE, MVP_BLACK)
        x_min = white_keys[0][1] - WHITE_W / 2 - 0.008
        x_max = white_keys[-1][1] + WHITE_W / 2 + 0.008
        x_mid = 0.5 * (x_min + x_max)
        x_half = 0.5 * (x_max - x_min)

        keybed = ET.SubElement(worldbody, "body", name="piano_keybed", pos="0 0 0")
        ET.SubElement(
            keybed, "geom", name="keybed_base", type="box",
            size=f"{x_half + 0.024:.6f} 0.110 0.016", pos=f"{x_mid:.6f} 0.095 -0.016",
            material="mat_ebony", contype="0", conaffinity="0",
        )
        ET.SubElement(
            keybed, "geom", name="keyslip", type="box",
            size=f"{x_half + 0.024:.6f} 0.007 0.011", pos=f"{x_mid:.6f} -0.009 -0.004",
            material="mat_ebony", contype="0", conaffinity="0",
        )
        ET.SubElement(
            keybed, "geom", name="fallboard", type="box",
            size=f"{x_half + 0.024:.6f} 0.026 0.052", pos=f"{x_mid:.6f} 0.178 0.052",
            material="mat_ebony", contype="0", conaffinity="0",
        )
        if mode == "piano88":
            ET.SubElement(
                keybed, "geom", name="gold_inlay", type="box",
                size="0.110 0.001 0.004", pos=f"{x_mid:.6f} 0.151 0.068",
                material="mat_gold", contype="0", conaffinity="0",
            )
            # Brass sustain (damper) pedal hinged at rear of pedal lyre box
            pedal_housing = ET.SubElement(keybed, "body", name="pedal_lyre", pos=f"{x_mid + 0.045:.6f} 0.060 -0.048")
            ET.SubElement(
                pedal_housing, "geom", name="pedal_box", type="box",
                size="0.095 0.030 0.014", pos="-0.045 0.020 0.0",
                material="mat_ebony", contype="0", conaffinity="0",
            )
            sustain_body = ET.SubElement(pedal_housing, "body", name="sustain_pedal_lever", pos="0 0 0")
            ET.SubElement(
                sustain_body, "joint", name="sustain_pedal", type="hinge", axis="1 0 0",
                limited="true", range="0 0.22",
                stiffness="2.6", springref="-0.02", damping="0.16", armature="0.001",
            )
            ET.SubElement(
                sustain_body, "geom", name="geom_sustain_pedal", type="box",
                size="0.014 0.045 0.004", pos="0 -0.040 0.004", mass="0.080",
                material="mat_gold", contype="0", conaffinity="0",
            )

        ET.SubElement(
            keybed, "geom", name="felt_strip", type="box",
            size=f"{x_half:.6f} 0.0035 0.002", pos=f"{x_mid:.6f} 0.151 0.021",
            material="mat_felt", contype="0", conaffinity="0",
        )
        ET.SubElement(
            keybed, "geom", name="cheek_left", type="box",
            size="0.016 0.105 0.028", pos=f"{x_min - 0.016:.6f} 0.088 0.016",
            material="mat_ebony", contype="0", conaffinity="0",
        )
        ET.SubElement(
            keybed, "geom", name="cheek_right", type="box",
            size="0.016 0.105 0.028", pos=f"{x_max + 0.016:.6f} 0.088 0.016",
            material="mat_ebony", contype="0", conaffinity="0",
        )

        max_angle = math.asin(KEY_DIP / WHITE_L)  # ~0.0667 rad
        key_conaffinity = "6" if mode == "piano88" else "2"
        for kname, kx in white_keys:
            kb = ET.SubElement(keybed, "body", name=f"key_{kname}", pos=f"{kx:.6f} {WHITE_L:.6f} {WHITE_H/2:.6f}")
            ET.SubElement(
                kb, "joint", name=f"joint_{kname}", type="hinge", axis="1 0 0",
                limited="true", range=f"0 {max_angle + 0.005:.6f}",
                stiffness="1.8", springref="-0.035", damping="0.09", armature="0.0005",
                solreflimit="0.003 1.0", solimplimit="0.98 0.995 0.0005",
            )
            ET.SubElement(
                kb, "geom", name=f"geom_{kname}", type="box",
                size=f"{WHITE_W/2:.6f} {WHITE_L/2:.6f} {WHITE_H/2:.6f}",
                pos=f"0 {-WHITE_L/2:.6f} 0", mass="0.050",
                material="mat_white_key", contype="1", conaffinity=key_conaffinity,
                friction="0.7 0.01 0.001", solref="0.004 1.0", solimp="0.95 0.99 0.001 0.5 2", condim="4",
            )

        for kname, kx in black_keys:
            kb = ET.SubElement(keybed, "body", name=f"key_{kname}", pos=f"{kx:.6f} {WHITE_L:.6f} {WHITE_H + BLACK_H/2:.6f}")
            ET.SubElement(
                kb, "joint", name=f"joint_{kname}", type="hinge", axis="1 0 0",
                limited="true", range=f"0 {max_angle + 0.005:.6f}",
                stiffness="1.8", springref="-0.030", damping="0.08", armature="0.0003",
                solreflimit="0.003 1.0", solimplimit="0.98 0.995 0.0005",
            )
            ET.SubElement(
                kb, "geom", name=f"geom_{kname}", type="box",
                size=f"{BLACK_W/2:.6f} {BLACK_L/2:.6f} {BLACK_H/2:.6f}",
                pos=f"0 {-BLACK_L/2:.6f} 0", mass="0.025",
                material="mat_black_key", contype="1", conaffinity=key_conaffinity,
                friction="0.7 0.01 0.001", solref="0.004 1.0", solimp="0.95 0.99 0.001 0.5 2", condim="4",
            )

    # Right hand mount
    if mode == "piano88":
        mount_parent = ET.SubElement(worldbody, "body", name="wrist_mount", pos=fmt(palm_pos))
        ET.SubElement(mount_parent, "inertial", pos="0 0 0", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
        ET.SubElement(mount_parent, "joint", name="wrist_x", type="slide", axis="1 0 0",
                      limited="true", range="-0.64 0.72", damping="60.0", armature="0.05")
        ET.SubElement(mount_parent, "joint", name="wrist_y", type="slide", axis="0 1 0",
                      limited="true", range="-0.10 0.18", damping="60.0", armature="0.05")
        ET.SubElement(mount_parent, "joint", name="wrist_z", type="slide", axis="0 0 1",
                      limited="true", range="-0.04 0.08", damping="85.0", armature="0.05")
        hand_root_pos = (0.0, 0.0, 0.0)
    else:
        mount_parent = worldbody
        hand_root_pos = palm_pos

    right_actuated, right_urdf_joints = _append_hand_tree(
        mount_parent=mount_parent,
        urdf_path=RIGHT_URDF_PATH,
        mesh_subdir="dex5s_right/meshes",
        hand_side="right",
        hand_root_pos=hand_root_pos,
        palm_quat=palm_quat,
        sysid=sysid,
        mesh_assets=mesh_assets,
    )

    left_actuated: list[str] = []
    left_urdf_joints: list[ET.Element] = []
    if mode == "piano88" and LEFT_URDF_PATH.exists():
        # Base origin of left hand sits 2 octaves below Middle C (-0.329 m = C2), mirror X offset (-palm_pos[0])
        left_palm_base = (-palm_pos[0] + LEFT_ORIGIN_X_SHIFT, palm_pos[1], palm_pos[2])
        left_mount = ET.SubElement(worldbody, "body", name="left_wrist_mount", pos=fmt(left_palm_base))
        ET.SubElement(left_mount, "inertial", pos="0 0 0", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
        ET.SubElement(left_mount, "joint", name="left_wrist_x", type="slide", axis="1 0 0",
                      limited="true", range="-0.36 1.00", damping="60.0", armature="0.05")
        ET.SubElement(left_mount, "joint", name="left_wrist_y", type="slide", axis="0 1 0",
                      limited="true", range="-0.10 0.18", damping="60.0", armature="0.05")
        ET.SubElement(left_mount, "joint", name="left_wrist_z", type="slide", axis="0 0 1",
                      limited="true", range="-0.04 0.08", damping="85.0", armature="0.05")
        left_actuated, left_urdf_joints = _append_hand_tree(
            mount_parent=left_mount,
            urdf_path=LEFT_URDF_PATH,
            mesh_subdir="dex5s_left/meshes",
            hand_side="left",
            hand_root_pos=(0.0, 0.0, 0.0),
            palm_quat=palm_quat,
            sysid=sysid,
            mesh_assets=mesh_assets,
        )

    for key in sorted(mesh_assets.keys()):
        ET.SubElement(asset, "mesh", name=key, file=mesh_assets[key])

    actuator = ET.SubElement(mj, "actuator")
    if mode == "piano88":
        ET.SubElement(actuator, "position", name="act_wrist_x", joint="wrist_x", kp="1200", ctrlrange="-0.64 0.72", forcerange="-100 100")
        ET.SubElement(actuator, "position", name="act_wrist_y", joint="wrist_y", kp="1200", ctrlrange="-0.10 0.18", forcerange="-100 100")
        ET.SubElement(actuator, "position", name="act_wrist_z", joint="wrist_z", kp="1800", ctrlrange="-0.04 0.08", forcerange="-120 120")

    for jname in right_actuated:
        p = sysid.get(jname, {})
        kp = float(p.get("stiffness", 2.0))
        eff = float(p.get("effort_limit", 1.0))
        j_el = next(j for j in right_urdf_joints if j.attrib["name"] == jname)
        lim = j_el.find("limit")
        lo, hi = float(lim.attrib["lower"]), float(lim.attrib["upper"])
        ET.SubElement(
            actuator, "position", name=f"act_{jname}", joint=jname,
            kp=f"{kp:.4f}", ctrlrange=f"{lo:.6f} {hi:.6f}", forcerange=f"{-eff:.4f} {eff:.4f}",
        )

    if mode == "piano88" and left_actuated:
        ET.SubElement(actuator, "position", name="act_left_wrist_x", joint="left_wrist_x", kp="1200", ctrlrange="-0.36 1.00", forcerange="-100 100")
        ET.SubElement(actuator, "position", name="act_left_wrist_y", joint="left_wrist_y", kp="1200", ctrlrange="-0.10 0.18", forcerange="-100 100")
        ET.SubElement(actuator, "position", name="act_left_wrist_z", joint="left_wrist_z", kp="1800", ctrlrange="-0.04 0.08", forcerange="-120 120")
        for jname in left_actuated:
            p = sysid.get(jname, {})
            kp = float(p.get("stiffness", 2.0))
            eff = float(p.get("effort_limit", 1.0))
            j_el = next(j for j in left_urdf_joints if j.attrib["name"] == jname)
            lim = j_el.find("limit")
            lo, hi = float(lim.attrib["lower"]), float(lim.attrib["upper"])
            ET.SubElement(
                actuator, "position", name=f"act_{jname}", joint=jname,
                kp=f"{kp:.4f}", ctrlrange=f"{lo:.6f} {hi:.6f}", forcerange=f"{-eff:.4f} {eff:.4f}",
            )
        ET.SubElement(
            actuator, "position", name="act_sustain_pedal", joint="sustain_pedal",
            kp="22.0", ctrlrange="0 0.20", forcerange="-10 10",
        )

    ET.indent(mj, space="  ")
    return ET.tostring(mj, encoding="unicode"), right_actuated + left_actuated


def calibrate_palm_position() -> tuple[tuple[float, float, float], list[str]]:
    tmp_path = SCENE_DIR / "_tmp_cal.xml"
    tmp_xml, actuated = build_mjcf(mode="mvp", palm_pos=(0.0, 0.0, 0.20))
    tmp_path.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + tmp_xml + "\n", encoding="utf-8")
    try:
        model = mujoco.MjModel.from_xml_path(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)
    data = mujoco.MjData(model)
    for jname, val in HOVER_JOINTS.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)

    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_index-finger-silicone_roll3_link_col")
    mid = model.geom_dataid[gid]
    verts = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    wverts = verts @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
    pad_xy = wverts.mean(axis=0)[:2]
    pad_min_z = wverts[:, 2].min()
    pad_ref = np.array([pad_xy[0], pad_xy[1], pad_min_z])

    delta = INDEX_HOVER_TARGET - pad_ref
    return (float(delta[0]), float(delta[1]), float(0.20 + delta[2])), actuated


def main():
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    (SCENE_DIR / "dex5s_piano_24.xml").unlink(missing_ok=True)

    hand_xml, _ = build_mjcf(mode="hand_only", palm_pos=(0.0, -0.05, 0.10))
    (SCENE_DIR / "dex5s_hand_only.xml").write_text('<?xml version="1.0" encoding="utf-8"?>\n' + hand_xml + "\n", encoding="utf-8")

    palm_pos, _ = calibrate_palm_position()
    mvp_xml, _ = build_mjcf(mode="mvp", palm_pos=palm_pos)
    (SCENE_DIR / "dex5s_piano_mvp.xml").write_text('<?xml version="1.0" encoding="utf-8"?>\n' + mvp_xml + "\n", encoding="utf-8")

    piano88_palm = (palm_pos[0], palm_pos[1], palm_pos[2] + 0.004)
    p88_xml, _ = build_mjcf(mode="piano88", palm_pos=piano88_palm)
    p88_path = SCENE_DIR / "dex5s_piano_88.xml"
    p88_path.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + p88_xml + "\n", encoding="utf-8")

    m88 = mujoco.MjModel.from_xml_path(str(p88_path))
    print(f"Generated dex5s_hand_only.xml, dex5s_piano_mvp.xml, and {p88_path.name} (Bimanual 88 keys + Sustain Pedal)")
    print(f"  piano88: nq={m88.nq}, nv={m88.nv}, nu={m88.nu}, nbody={m88.nbody}, ngeom={m88.ngeom}")
    print(f"  right palm origin (C4): ({piano88_palm[0]:+.4f}, {piano88_palm[1]:+.4f}, {piano88_palm[2]:+.4f})")
    print(f"  left  palm origin (C2): ({-piano88_palm[0] + LEFT_ORIGIN_X_SHIFT:+.4f}, {piano88_palm[1]:+.4f}, {piano88_palm[2]:+.4f})")


if __name__ == "__main__":
    main()
