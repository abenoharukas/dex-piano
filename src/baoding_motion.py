"""Continuous finger trajectories for independent wooden ball diameters."""
from pathlib import Path

import numpy as np

PLAN_DIR = Path(__file__).resolve().parents[1] / "assets" / "baoding"
TICKS = 5
SETTLE = 10
MIN_MM, MAX_MM = 20., 50.
DEFAULT_PAIR = (40, 50)
GRID_MM = (26, 28, 30)  # Regression cases only, independent of slider resolution.


def diameter_mm(value):
    value = float(value)
    if not MIN_MM <= value <= MAX_MM:
        raise ValueError(f"Diameter must be between {MIN_MM:g} and {MAX_MM:g} mm")
    return value


def diameter_label(value):
    return str(float(value)).removesuffix(".0")

_T = np.arange(1, TICKS + 1, dtype=float)[:, None] / TICKS
_BLEND = _T**2 * (3 - 2 * _T)


def segment(start, end):
    """Cubic easing with zero velocity at each control knot."""
    return start + _BLEND * (end - start)


def plan_path(a, b):
    return PLAN_DIR / f"{diameter_label(a)}x{diameter_label(b)}.json"
