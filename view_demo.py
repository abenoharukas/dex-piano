"""Interactive MuJoCo viewer for Unitree Dex5-S single-finger C4 press demo.

Launch directly on macOS/Linux:
  .venv/bin/python view_demo.py

On macOS, this script automatically resolves the uv/standalone Python
libpython path and re-execs under `mjpython` so the Cocoa GUI window opens
cleanly without manual DYLD_FALLBACK_LIBRARY_PATH setup.

Controls:
  - Left-drag: orbit | Right-drag: pan | Scroll: zoom
  - Press '[' or ']' to cycle cameras (Free / overview / side_closeup / top_view)
  - Space: pause / resume | Backspace: reset
"""

from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path


def _ensure_mjpython_on_macos() -> None:
    """Re-exec through mjpython with real libpython directory on macOS."""
    if platform.system() != "Darwin":
        return
    if os.environ.get("MJPYTHON_BIN"):
        return

    venv_bin = Path(sys.executable).resolve(strict=False).parent
    # Note: Path(sys.executable).parent preserves .venv/bin before resolving symlink
    mjpython_bin = Path(sys.executable).parent / "mjpython"
    if not mjpython_bin.exists():
        mjpython_bin = venv_bin / "mjpython"
    if not mjpython_bin.exists():
        raise RuntimeError(f"mjpython not found next to {sys.executable}")

    real_python = Path(os.path.realpath(sys.executable))
    real_lib_dir = real_python.parent.parent / "lib"

    existing = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    parts = [str(real_lib_dir)]
    if existing:
        parts.extend(existing.split(":"))
    else:
        parts.extend(["/usr/local/lib", "/usr/lib"])
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(parts)

    os.execv(str(mjpython_bin), [str(mjpython_bin), *sys.argv])


_ensure_mjpython_on_macos()

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from press_demo import (  # noqa: E402
    CONTROL_DT,
    HOVER_JOINTS,
    SCENE_PATH,
    _set_initial_pose,
    policy_target,
)
from visual_style import apply_unitree_dex5s_appearance  # noqa: E402


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    apply_unitree_dex5s_appearance(model)
    data = mujoco.MjData(model)
    _set_initial_pose(model, data)

    act_ids = {}
    for jname in HOVER_JOINTS:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        if aid >= 0:
            act_ids[jname] = aid

    sim_dt = float(model.opt.timestep)
    substeps = max(1, int(round(CONTROL_DT / sim_dt)))
    period_s = 0.80

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Show contact points & forces by default
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True

        # Start in Free camera framed on the hand + keys so mouse orbit/zoom works immediately.
        # Press '[' / ']' to jump to fixed cameras: overview / side_closeup / top_view.
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.015, 0.04, 0.045]
        viewer.cam.distance = 0.34
        viewer.cam.azimuth = 142.0
        viewer.cam.elevation = -24.0

        next_wall = time.perf_counter()
        while viewer.is_running():
            targets = policy_target(data.time, period_s=period_s, n_presses=100000, hover_only=False)
            for jname, val in targets.items():
                aid = act_ids.get(jname)
                if aid is not None:
                    data.ctrl[aid] = val

            for _ in range(substeps):
                mujoco.mj_step(model, data)

            viewer.sync()
            next_wall += CONTROL_DT
            sleep_s = next_wall - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_wall = time.perf_counter()


if __name__ == "__main__":
    main()
