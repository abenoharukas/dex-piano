"""Offline HD `.mp4` palm top-down + oblique PiP replay exporter for Dex5-S Baoding balls.

Renders a 1280x720 @ 50 fps video from the `palm_top` camera (with an `oblique` 3/4 view
inset in the corner and an unobtrusive lap progress bar) driven strictly by physical simulation.

Usage:
  .venv/bin/python scripts/render_baoding_video.py --out logs/baoding/baoding_topdown.mp4
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.plan_baoding import verified_policy
from src.baoding_motion import DEFAULT_PAIR, diameter_mm, diameter_label
from src.baoding_physics import BaodingConfig
from src.baoding_trial import Simulation
from src.baoding_policy import BaodingParams, BaodingPolicy, DEFAULT_PARAMS_PATH, SingleTurnPolicy
from src.visual_style import apply_unitree_dex5s_appearance, highlight_baoding_balls, translucent_fingers


def render_baoding_mp4(
    out_path: Path,
    duration_s: float | None = None,
    params_path: Path = DEFAULT_PARAMS_PATH,
    width: int = 1280,
    height: int = 720,
    fps: int = 50,
    single_turn: bool = False,
    fast: bool = False,
    diameters: tuple[float, float] = DEFAULT_PAIR,
) -> dict[str, object]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH")

    if fast or single_turn:
        policy = verified_policy(*diameters) if fast else SingleTurnPolicy()
        if duration_s is None:
            duration_s = policy.duration_s if fast else 26.0
        cfg = policy.config
    else:
        if duration_s is None:
            duration_s = 125.0
        params = BaodingParams() if params_path == DEFAULT_PARAMS_PATH and not params_path.exists() else BaodingParams.load(params_path)
        cfg = BaodingConfig(ball_radius_m=params.ball_radius_m, target_direction=params.direction)
        policy = BaodingPolicy(params=params)
    if fps <= 0 or 50 % fps:
        raise ValueError("fps must divide the 50 Hz control rate")
    sim = Simulation(cfg)
    model, data, judge = sim.model, sim.data, sim.judge
    apply_unitree_dex5s_appearance(model)
    highlight_baoding_balls(model)
    fingers = set(translucent_fingers(model))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    main_renderer = mujoco.Renderer(model, height=height, width=width)
    pip_w, pip_h = 384, 240
    pip_renderer = mujoco.Renderer(model, height=pip_h, width=pip_w)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "18",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    nsteps = int(round(duration_s * 50))
    try:
        for tick in range(nsteps):
            sim.step(policy)

            if (tick + 1) % (50 // fps):
                continue
            main_renderer.update_scene(data, camera="palm_top")
            # Only the overhead view sees through fingers. The inset stays opaque.
            scene = main_renderer.scene
            for geom in scene.geoms[:scene.ngeom]:
                if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in fingers:
                    geom.rgba[3] = 0.23
            frame = main_renderer.render().copy()

            pip_renderer.update_scene(data, camera="oblique")
            pip = pip_renderer.render()

            # Composite oblique inset at bottom-right with thin border
            y0 = height - pip_h - 18
            x0 = width - pip_w - 18
            frame[y0 - 2 : y0 + pip_h + 2, x0 - 2 : x0 + pip_w + 2] = (230, 200, 140)
            frame[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip

            laps = 2 if fast else 1 if single_turn else 3
            signed_deg = cfg.target_direction * math.degrees(judge.net_angle_rad)
            prog = max(0.0, min(1.0, signed_deg / (360 * laps)))
            bar_w = int(round((width - 40) * prog))
            frame[12:22, 20 : width - 20] = (38, 42, 52)
            if bar_w > 0:
                color = (60, 215, 120) if signed_deg >= 360 * laps else (240, 175, 65)
                frame[12:22, 20 : 20 + bar_w] = color
            for lap_i in range(1, laps + 1):
                tx = 20 + int(round((width - 40) * (lap_i / laps)))
                frame[10:24, max(0, tx - 1) : min(width, tx + 2)] = (245, 245, 250)

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        main_renderer.close()
        pip_renderer.close()

    if proc.returncode:
        raise RuntimeError(f"ffmpeg exited with code {proc.returncode}")
    res = judge.summarize(duration_s)
    return {
        "video_path": str(out_path),
        "signed_progress_deg": res.signed_progress_deg,
        "completed_full_laps": res.completed_full_laps,
        "three_laps_pass": res.three_laps_pass,
        "dropped": res.dropped,
        "max_penetration_mm": res.max_penetration_m * 1000.0,
        "solver_warnings": res.solver_warnings,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=str, default=str(DEFAULT_PARAMS_PATH))
    ap.add_argument("--diameters", nargs=2, type=diameter_mm, metavar=("A", "B"))
    ap.add_argument("--duration", type=float)
    preset = ap.add_mutually_exclusive_group()
    preset.add_argument("--fast", action="store_true")
    preset.add_argument("--single-turn", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.diameters and not args.fast:
        ap.error("--diameters requires --fast")
    name = "two_laps" if args.fast else "single_turn" if args.single_turn else "baoding_topdown"
    if args.diameters:
        name += "_" + "x".join(map(diameter_label, args.diameters))
    summary = render_baoding_mp4(
        out_path=Path(args.out or f"logs/baoding/{name}.mp4"),
        duration_s=args.duration,
        fast=args.fast,
        diameters=tuple(args.diameters or DEFAULT_PAIR),
        single_turn=args.single_turn,
        fps=25 if args.single_turn else 50,
        params_path=Path(args.params),
    )
    print(
        f"Exported {summary['video_path']} | angle={summary['signed_progress_deg']:+.1f} deg "
        f"| laps={summary['completed_full_laps']} | 3laps={summary['three_laps_pass']} "
        f"| drop={summary['dropped']} | pen={summary['max_penetration_mm']:.2f}mm"
    )


if __name__ == "__main__":
    main()
