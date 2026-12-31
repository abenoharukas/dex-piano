"""Independent MuJoCo physical verification for the 574-byte CP850 Baoding controller (`baoding_574b.py`).

Uses the exact same frozen `BaodingLapJudge` (nu==22, neq==0, Stribeck dynamic friction,
zero external forces, zero ball state writes) as `scripts/eval_baoding.py`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baoding_physics import BaodingConfig
from src.baoding_trial import Simulation
from src.physics import CONTROL_DT


def load_golf_module(path: Path):
    spec = importlib.util.spec_from_file_location("baoding_574b", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_case(mod, cfg: BaodingConfig, duration_s: float):
    sim = Simulation(cfg)
    names = [x[0] for x in sim.judge.hand_joints]

    class _Adapter:
        def step(self, obs):
            q = np.array([obs.hand_qpos[jn] for jn in names], dtype=np.float64)
            out = mod.step(obs.t, q, obs.ball_a_pos_palm, obs.ball_b_pos_palm)
            return dict(zip(names, out, strict=True))

    policy = _Adapter()
    for _ in range(round(duration_s / CONTROL_DT)):
        sim.step(policy)
        if sim.judge.dropped:
            break
    return sim.judge.summarize(duration_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=ROOT / "baoding_574b.py")
    ap.add_argument("--duration", type=float, default=125.0)
    ap.add_argument("--all", action="store_true", help="Run 125s nominal, 240s endurance, and all 7 perturbations")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    n_bytes = args.file.stat().st_size
    mod = load_golf_module(args.file)
    print(f"File: {args.file.name} | Exact size: {n_bytes} bytes (CP850)")
    print("=" * 94)

    base = BaodingConfig()
    cases: list[tuple[str, BaodingConfig, float]] = [("nominal_125s", base, args.duration)]
    if args.all:
        cases.extend([
            ("nominal_240s", base, 240.0),
            ("dia_minus_1mm", BaodingConfig(ball_radius_m=0.013), args.duration),
            ("dia_plus_1mm", BaodingConfig(ball_radius_m=0.014), args.duration),
            ("dia_plus_2mm", BaodingConfig(ball_radius_m=0.0145), args.duration),
            (
                "fric_low",
                BaodingConfig(wood_friction=(0.26, 0.003, 0.0003), silicone_friction=(0.72, 0.006, 0.0006)),
                args.duration,
            ),
            (
                "fric_high",
                BaodingConfig(wood_friction=(0.44, 0.005, 0.0005), silicone_friction=(1.12, 0.010, 0.0010)),
                args.duration,
            ),
            (
                "pos_shift_x",
                BaodingConfig(ball_a_offset_local=(0.0015, 0.0, 0.0), ball_b_offset_local=(-0.0015, 0.0, 0.0)),
                args.duration,
            ),
            (
                "pos_shift_y",
                BaodingConfig(ball_a_offset_local=(0.0, 0.0015, 0.0), ball_b_offset_local=(0.0, -0.0015, 0.0)),
                args.duration,
            ),
        ])

    results = {}
    for label, cfg, dur in cases:
        m = run_case(mod, cfg, dur)
        results[label] = asdict(m)
        spl = f"{m.mean_sec_per_lap:5.1f}s/lap" if m.mean_sec_per_lap else "   N/A    "
        print(
            f"[{label:13s}] ang={m.signed_progress_deg:+7.1f} deg | laps={m.completed_full_laps} ({spl}) "
            f"| swap={str(m.swap_once_pass):5s} | 3laps={str(m.three_laps_pass):5s} "
            f"| drop={str(m.dropped):5s} | pen={m.max_penetration_m*1000:4.2f}mm | warn={m.solver_warnings} "
            f"| cheat={m.cheat_violation!r}",
            flush=True,
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"file": str(args.file.name), "bytes": n_bytes, "results": results}, indent=2) + "\n")
        print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
