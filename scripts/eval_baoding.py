"""Comprehensive evaluation & perturbation benchmark for Dex5-S Baoding balls.

Verifies `TODO.md` grading criteria:
  - Stage 1: Hold steady for 5s without dropping (`hold_5s_pass`)
  - Stage 2: Half-turn swap >= 180 deg (`swap_once_pass`)
  - Stage 3: Continuous 3 laps >= 1080 deg same direction (`three_laps_pass`)
  - Perturbations: ball diameter, wood/silicone friction, initial XY offsets
  - Reports pass rates, mean seconds per lap, lap timestamps, and failure reasons.

Enforces strict physical honesty (neq == 0, nu == 22, zero external forces, zero solver warnings).
"""

from __future__ import annotations

import argparse
import json
from itertools import product
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.plan_baoding import verified_policy, valid_orbit
from src.baoding_motion import DEFAULT_PAIR, GRID_MM, diameter_mm
from src.baoding_physics import BaodingConfig
from src.baoding_policy import BaodingParams, DEFAULT_PARAMS_PATH, FastOrbitPolicy
from src.baoding_trial import run_trial


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=str, default=str(DEFAULT_PARAMS_PATH))
    ap.add_argument("--radius", type=float, default=None)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--fast", action="store_true", help="Measure the nominal two-lap finger plan")
    ap.add_argument("--grid", action="store_true", help="Verify the nine reference pairs")
    ap.add_argument("--diameters", nargs=2, type=diameter_mm, metavar=("A", "B"))
    ap.add_argument("--direction", type=int, choices=(1, -1), default=None)
    ap.add_argument("--out", type=str)
    args = ap.parse_args()

    if args.grid:
        if args.diameters or args.radius or args.duration or args.direction or args.params != str(DEFAULT_PARAMS_PATH):
            ap.error("--grid runs all panel presets for their planned durations")
        cases = []
        for a, b in product(GRID_MM, repeat=2):
            policy = FastOrbitPolicy(a, b)
            result = run_trial(policy.config, policy, policy.duration_s)
            passed = valid_orbit(result)
            cases.append(dict(diameters_mm=[a, b], passed=passed, **asdict(result)))
            print(f"{a} x {b} mm | {result.signed_progress_deg:.1f} deg | pass={passed}", flush=True)
        path = Path(args.out or "logs/baoding/grid_report.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
        if not all(case["passed"] for case in cases):
            raise SystemExit("A panel preset failed validation")
        return
    if args.diameters and not args.fast:
        ap.error("--diameters requires --fast")
    if args.fast:
        if args.radius is not None or args.direction is not None or args.params != str(DEFAULT_PARAMS_PATH):
            ap.error("--fast uses a fixed configuration")
        policy = verified_policy(*(args.diameters or DEFAULT_PAIR))
        result = run_trial(policy.config, policy, args.duration or policy.duration_s)
        path = Path(args.out or "logs/baoding/fast_report.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
        print(f"{result.completed_full_laps} laps, {result.signed_progress_deg:.1f} degrees, "
              f"dropped={result.dropped}, warnings={result.solver_warnings} | {path}")
        if args.duration is None and not valid_orbit(result):
            raise SystemExit("Two-lap replay failed validation")
        return

    args.duration = args.duration or 125.0
    args.out = args.out or "logs/baoding/eval_report.json"
    params_path = Path(args.params)
    params = BaodingParams.load(params_path) if params_path.exists() else BaodingParams()
    radius_m = float(args.radius) if args.radius is not None else float(params.ball_radius_m)
    direction = int(args.direction) if args.direction is not None else int(params.direction)

    report: dict[str, object] = {
        "params_path": str(params_path),
        "radius_m": radius_m,
        "diameter_mm": radius_m * 2000.0,
        "duration_s": args.duration,
        "cases": [],
    }
    print(f"Evaluating Dex5-S Baoding policy | D={radius_m*2000:.1f}mm | dur={args.duration:.1f}s")
    print("=" * 94)

    base_cfg = BaodingConfig(ball_radius_m=radius_m, target_direction=direction)
    m_hold = run_trial(base_cfg, params, duration_s=5.0, hold_only=True)
    print(
        f"[Hold 5s]       pass={str(m_hold.hold_5s_pass):5s} | survived={m_hold.survived_s:5.2f}s "
        f"| pen={m_hold.max_penetration_m*1000:4.2f}mm | warn={m_hold.solver_warnings}"
    )
    report["hold_5s"] = asdict(m_hold)

    m_nom = run_trial(base_cfg, params, duration_s=args.duration, hold_only=False)
    sec_per_lap_str = f"{m_nom.mean_sec_per_lap:.2f}s/lap" if m_nom.mean_sec_per_lap else "N/A"
    print(
        f"[Nominal]       ang={m_nom.signed_progress_deg:+7.1f} deg | laps={m_nom.completed_full_laps} "
        f"({sec_per_lap_str}) | swap={str(m_nom.swap_once_pass):5s} | 3laps={str(m_nom.three_laps_pass):5s} "
        f"| drop={str(m_nom.dropped):5s} | pen={m_nom.max_penetration_m*1000:4.2f}mm | warn={m_nom.solver_warnings}"
    )
    report["nominal"] = asdict(m_nom)

    cases = [
        ("dia_minus_1mm", BaodingConfig(ball_radius_m=radius_m - 0.0005, target_direction=direction)),
        ("dia_plus_1mm", BaodingConfig(ball_radius_m=radius_m + 0.0005, target_direction=direction)),
        ("dia_plus_2mm", BaodingConfig(ball_radius_m=radius_m + 0.0010, target_direction=direction)),
        (
            "fric_low",
            BaodingConfig(
                ball_radius_m=radius_m,
                wood_friction=(0.26, 0.003, 0.0003),
                silicone_friction=(0.72, 0.006, 0.0006),
                target_direction=direction,
            ),
        ),
        (
            "fric_high",
            BaodingConfig(
                ball_radius_m=radius_m,
                wood_friction=(0.44, 0.005, 0.0005),
                silicone_friction=(1.12, 0.010, 0.0010),
                target_direction=direction,
            ),
        ),
        (
            "pos_shift_x",
            BaodingConfig(
                ball_radius_m=radius_m,
                ball_a_offset_local=(0.0015, 0.0, 0.0),
                ball_b_offset_local=(-0.0015, 0.0, 0.0),
                target_direction=direction,
            ),
        ),
        (
            "pos_shift_y",
            BaodingConfig(
                ball_radius_m=radius_m,
                ball_a_offset_local=(0.0, 0.0015, 0.0),
                ball_b_offset_local=(0.0, -0.0015, 0.0),
                target_direction=direction,
            ),
        ),
    ]

    print("-" * 94)
    case_rows = []
    no_drop_cnt = 0
    swap_cnt = 0
    three_lap_cnt = 0
    for label, cfg in cases:
        mc = run_trial(cfg, params, duration_s=args.duration, hold_only=False)
        if not mc.dropped and mc.solver_warnings == 0:
            no_drop_cnt += 1
        if mc.swap_once_pass:
            swap_cnt += 1
        if mc.three_laps_pass:
            three_lap_cnt += 1
        spl = f"{mc.mean_sec_per_lap:5.1f}s/lap" if mc.mean_sec_per_lap else "   N/A    "
        fail_note = mc.drop_reason if mc.dropped else ("stalled <1080°" if not mc.three_laps_pass else "")
        case_rows.append({"label": label, **asdict(mc)})
        print(
            f"[{label:13s}] ang={mc.signed_progress_deg:+7.1f} deg | laps={mc.completed_full_laps} ({spl}) "
            f"| swap={str(mc.swap_once_pass):5s} | 3laps={str(mc.three_laps_pass):5s} "
            f"| drop={str(mc.dropped):5s} | pen={mc.max_penetration_m*1000:4.2f}mm {fail_note}"
        )

    n_cases = len(cases)
    report["cases"] = case_rows
    report["perturbation_summary"] = {
        "total_cases": n_cases,
        "no_drop_rate": no_drop_cnt / n_cases,
        "swap_once_rate": swap_cnt / n_cases,
        "three_laps_rate": three_lap_cnt / n_cases,
    }
    print("-" * 94)
    print(
        f"Perturbation summary ({n_cases} cases): no-drop={no_drop_cnt}/{n_cases} "
        f"| swap_once={swap_cnt}/{n_cases} | three_laps={three_lap_cnt}/{n_cases}"
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=" * 94)
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
