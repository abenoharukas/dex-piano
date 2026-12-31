"""Live 3D MuJoCo viewer for Unitree Dex5-S single-hand Baoding balls (单手盘双球).

Launch directly on macOS / Linux:
  make baoding
  uv run python view_baoding.py --fast --diameters 40 50
  uv run python view_baoding.py
  uv run python view_baoding.py --camera palm_top
  uv run python view_baoding.py --hold-only

On macOS, automatically resolves `uv` standalone `libpython3.12.dylib` and
re-execs under `mjpython` so the native Cocoa 3D window opens cleanly.

Controls in 3D Window:
  - Left-drag: orbit | Right-drag: pan | Scroll: zoom
  - '[' / ']': cycle cameras (Free / palm_top / oblique / side_thumb)
  - Space: pause / resume | Close window to stop
"""

from __future__ import annotations

import argparse
import math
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

    mjpython_bin = Path(sys.executable).parent / "mjpython"
    if not mjpython_bin.exists():
        mjpython_bin = Path(sys.executable).resolve(strict=False).parent / "mjpython"
    if not mjpython_bin.exists():
        raise RuntimeError(f"mjpython not found next to {sys.executable}")

    real_python = Path(os.path.realpath(sys.executable))
    real_lib_dir = real_python.parent.parent / "lib"
    existing = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    parts = [str(real_lib_dir)]
    parts.extend(existing.split(":") if existing else ["/usr/local/lib", "/usr/lib"])
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(parts)
    os.execv(str(mjpython_bin), [str(mjpython_bin), *sys.argv])


if "--fast" not in sys.argv:
    _ensure_mjpython_on_macos()

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baoding_physics import (  # noqa: E402
    SUBSTEPS_PER_CTRL,
    BaodingConfig,
    BaodingLapJudge,
    load_baoding_model,
)
from src.baoding_policy import BaodingParams, BaodingPolicy, DEFAULT_PARAMS_PATH, SingleTurnPolicy  # noqa: E402
from src.physics import StribeckFriction  # noqa: E402
from src.visual_style import apply_unitree_dex5s_appearance, highlight_baoding_balls, translucent_fingers  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Live 3D viewer for Dex5-S Baoding ball rotation")
    ap.add_argument(
        "--camera",
        choices=("free", "palm_top", "oblique", "side_thumb", "orbit"),
        default=None,
        help="Initial camera (--fast defaults to a slow orbit, O toggles it)",
    )
    preset = ap.add_mutually_exclusive_group()
    preset.add_argument("--fast", action="store_true", help="Run the planned continuous orbit at real speed")
    preset.add_argument("--single-turn", action="store_true", help="Orbit two 30 mm balls once, then hold")
    from src.baoding_motion import DEFAULT_PAIR, diameter_mm
    ap.add_argument("--diameters", nargs=2, type=diameter_mm, metavar=("A", "B"),
                    help="Initial orange and blue diameters from 20 to 50 mm for --fast")
    ap.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0 = until window closed)")
    ap.add_argument("--radius", type=float, default=None, help="Override ball radius in meters (default: from params)")
    ap.add_argument("--hold-only", action="store_true", help="Hold the two balls steadily without rotating")
    ap.add_argument("--params", type=str, default=str(DEFAULT_PARAMS_PATH), help="Path to params JSON")
    ap.add_argument("--direction", type=int, choices=(1, -1), default=None)
    args = ap.parse_args()

    if args.diameters and not args.fast:
        ap.error("--diameters requires --fast")
    if args.camera == "orbit" and not args.fast:
        ap.error("--camera orbit requires --fast")
    args.camera = args.camera or ("orbit" if args.fast else "palm_top" if args.single_turn else "free")
    if args.single_turn or args.fast:
        if args.hold_only or args.radius is not None or args.direction is not None or args.params != str(DEFAULT_PARAMS_PATH):
            ap.error("Fixed presets cannot take other policy options")
        if args.fast:
            from src.baoding_panel import run_panel
            run_panel(args.diameters or DEFAULT_PAIR, args.camera, args.duration)
            return
        policy = SingleTurnPolicy()
        cfg = policy.config
    else:
        params_path = Path(args.params)
        params = BaodingParams.load(params_path) if params_path.exists() else BaodingParams()
        radius_m = args.radius if args.radius is not None else params.ball_radius_m
        direction = args.direction if args.direction is not None else params.direction
        cfg = BaodingConfig(ball_radius_m=radius_m, target_direction=direction)
        policy = BaodingPolicy(params=params, direction=direction)
        if params_path.exists() and not args.hold_only:
            print(f"  Loaded params: {params_path}")
    model = load_baoding_model(cfg)
    apply_unitree_dex5s_appearance(model)
    if args.single_turn:
        highlight_baoding_balls(model)
        if args.camera == "palm_top":
            for gid in translucent_fingers(model):
                model.geom_rgba[gid] = model.mat_rgba[model.geom_matid[gid]]
                model.geom_rgba[gid, 3] = 0.23
    data = mujoco.MjData(model)
    judge = BaodingLapJudge(model, cfg)
    stribeck = StribeckFriction(model)

    judge.initialize_hand_pose(data, policy.initial_pose)

    print(
        f"Dex5-S Baoding Balls Viewer | mode={'HOLD' if args.hold_only else 'ROTATE'} "
        f"| D={cfg.ball_radius_m*2000:.1f}mm | camera={args.camera}"
    )
    print("  Controls: Left-drag orbit | Scroll zoom | '[' / ']' switch camera | Space pause | Close window to stop.")

    last_print = -1.0
    t_wall_start = time.perf_counter()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        if args.camera == "free":
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.004, 0.060, 0.165]
            viewer.cam.distance = 0.245
            viewer.cam.azimuth = 108.0
            viewer.cam.elevation = -54.0
        else:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
            if cam_id >= 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = cam_id

        while viewer.is_running():
            t = float(data.time)
            if args.duration > 0.0 and t >= args.duration:
                break

            obs = judge.build_observation(data)
            targets = dict(policy.initial_pose) if args.hold_only else policy.step(obs)
            judge.apply_targets(data, targets)

            for _ in range(SUBSTEPS_PER_CTRL):
                stribeck.step_update(model, data)
                mujoco.mj_step(model, data)
                judge.observe_substep(data, count_rotation=True)

            viewer.sync()

            if t - last_print >= 1.0:
                last_print = t
                signed_deg = cfg.target_direction * math.degrees(judge.net_angle_rad)
                laps = signed_deg / 360.0
                status = (
                    f"DROPPED ({judge.drop_reason})"
                    if judge.dropped
                    else f"OK [{policy.mode} swaps={int(signed_deg // 180)}]"
                )
                print(
                    f"  t={t:5.1f}s | angle={signed_deg:+7.1f} deg ({laps:+.2f} laps) "
                    f"| pen={judge.max_penetration_m*1000:.2f}mm | {status}"
                )

            target_wall = t_wall_start + float(data.time)
            slack = target_wall - time.perf_counter()
            if slack > 0.0:
                time.sleep(slack)

    res = judge.summarize(float(data.time))
    print("\n=== Summary ===")
    print(f"  survived: {res.survived_s:.2f}s / {res.duration_s:.2f}s | dropped={res.dropped} {res.drop_reason}")
    print(f"  signed_progress: {res.signed_progress_deg:+.1f} deg | full_laps={res.completed_full_laps}")
    print(f"  hold_5s={res.hold_5s_pass} | swap_once={res.swap_once_pass} | three_laps={res.three_laps_pass}")
    print(f"  max_pen={res.max_penetration_m*1000:.2f}mm | solver_warnings={res.solver_warnings}")


if __name__ == "__main__":
    main()
