"""Shared visual material preset matching real Unitree Dex5-S hardware appearance.

Applies non-physical visual overrides at viewer/renderer load time so sealed
MJCF files (`scene/dex5s_piano_88.xml` in `capabilities.json` / `FREEZE_MANIFEST.json`)
retain their exact SHA-256 fingerprints while rendering like the physical hand:
  - Matte dark charcoal silicone pads (`mat_silicone`, `mat_silicone_left`)
  - Anodized gunmetal palm frame (`mat_palm`)
  - Brushed silver aluminum phalanx shells (`mat_shell`)
  - Optional keys-only display (`hide_piano_housing`) hiding cabinet/fallboard/etc.
"""

from __future__ import annotations

import mujoco

UNITREE_DEX5S_MATERIALS: dict[str, dict[str, object]] = {
    "mat_palm": {
        "rgba": (0.24, 0.26, 0.30, 1.0),
        "specular": 0.42,
        "shininess": 0.45,
    },
    "mat_shell": {
        "rgba": (0.78, 0.81, 0.86, 1.0),
        "specular": 0.72,
        "shininess": 0.78,
    },
    "mat_silicone": {
        "rgba": (0.22, 0.26, 0.31, 1.0),
        "specular": 0.14,
        "shininess": 0.15,
    },
    "mat_silicone_left": {
        "rgba": (0.19, 0.24, 0.30, 1.0),
        "specular": 0.14,
        "shininess": 0.15,
    },
}

PIANO_HOUSING_GEOMS: tuple[str, ...] = (
    "keybed_base",
    "keyslip",
    "fallboard",
    "gold_inlay",
    "felt_strip",
    "cheek_left",
    "cheek_right",
    "pedal_box",
    "geom_sustain_pedal",
)


def apply_unitree_dex5s_appearance(model: mujoco.MjModel) -> None:
    """Apply real-hardware Unitree Dex5-S visual material colors in-memory."""
    for name, props in UNITREE_DEX5S_MATERIALS.items():
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
        if mid < 0:
            continue
        model.mat_rgba[mid] = props["rgba"]
        model.mat_specular[mid] = float(props["specular"])
        model.mat_shininess[mid] = float(props["shininess"])


def hide_piano_housing(model: mujoco.MjModel) -> None:
    """Hide all non-key piano cabinet/housing geoms in-memory (leaves physics untouched)."""
    for name in PIANO_HOUSING_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            continue
        model.geom_matid[gid] = -1
        model.geom_rgba[gid, 3] = 0.0
        model.geom_group[gid] = 5


def highlight_baoding_balls(model: mujoco.MjModel) -> None:
    """Give the darker ball a blue finish while preserving its spin markings."""
    tid = model.texture("tex_wood_b").id
    start = model.tex_adr[tid]
    size = model.tex_width[tid] * model.tex_height[tid] * model.tex_nchannel[tid]
    pixels = model.tex_data[start:start + size].reshape(-1, 3)
    light = pixels[:, 0] > 90
    pixels[light] = (15, 157, 226)
    pixels[~light] = (8, 104, 193)


def translucent_fingers(model: mujoco.MjModel) -> list[int]:
    """Return finger geometry IDs for a see-through view of the palm."""
    return [
        i for i in range(model.ngeom)
        if model.geom(i).name.startswith("right_") and "palm" not in model.geom(i).name
    ]
