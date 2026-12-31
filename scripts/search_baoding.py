"""Heuristic CEM / CMA-ES parameter search for 2-stage (`SWAP` + `RECENTER`) Baoding rotation.

Optimizes the human-readable `BaodingParams` 2-stage closed-loop controller in MuJoCo
with Unitree Stribeck dynamic friction and strict physical honesty (zero neural nets,
zero external forces, zero ball state writes). Saves best parameters to `logs/baoding/best_params.json`.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baoding_physics import (
    SUBSTEPS_PER_CTRL,
    BaodingConfig,
    BaodingLapJudge,
    load_baoding_model,
)
from src.baoding_policy import BaodingParams, BaodingPolicy, DEFAULT_PARAMS_PATH
from src.physics import StribeckFriction

_WORKER_MODEL: mujoco.MjModel | None = None
_WORKER_CFG: BaodingConfig | None = None
_WORKER_DUR: float = 90.0


def _eval_55(vec: np.ndarray) -> tuple[float, float, int, bool, float, int]:
    model = _WORKER_MODEL
    cfg = _WORKER_CFG
    assert model is not None and cfg is not None

    params = BaodingParams.from_55_vector(vec, ball_radius_m=cfg.ball_radius_m, direction=cfg.target_direction)
    policy = BaodingPolicy(params=params, direction=cfg.target_direction)
    data = mujoco.MjData(model)
    judge = BaodingLapJudge(model, cfg)
    stribeck = StribeckFriction(model)
    judge.initialize_hand_pose(data, policy.initial_pose)

    nsteps = int(round(_WORKER_DUR / 0.02))
    for _ in range(nsteps):
        obs = judge.build_observation(data)
        targets = policy.step(obs)
        judge.apply_targets(data, targets)
        for _ in range(SUBSTEPS_PER_CTRL):
            stribeck.step_update(model, data)
            mujoco.mj_step(model, data)
            judge.observe_substep(data, count_rotation=True)
        if judge.dropped:
            break

    res = judge.summarize(_WORKER_DUR)
    score = res.signed_progress_deg + 0.25 * res.max_signed_progress_deg + 30.0 * policy.swaps_completed
    if not res.dropped:
        if res.signed_progress_deg >= 360.0:
            score += 250.0
        if res.signed_progress_deg >= 720.0:
            score += 500.0
        if res.signed_progress_deg >= 1080.0:
            score += 1800.0
    else:
        score -= 700.0 * (1.0 - res.survived_s / max(0.1, _WORKER_DUR)) + 400.0
    if res.solver_warnings > 0:
        score -= 1000.0
    if res.max_penetration_m > 0.004:
        score -= 120.0 * (res.max_penetration_m * 1000.0 - 4.0)
    return (
        float(score),
        float(res.signed_progress_deg),
        int(res.completed_full_laps),
        bool(res.dropped),
        float(res.max_penetration_m * 1000.0),
        int(res.solver_warnings),
    )


def main() -> None:
    global _WORKER_MODEL, _WORKER_CFG, _WORKER_DUR
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--elite", type=int, default=6)
    ap.add_argument("--duration", type=float, default=90.0)
    ap.add_argument("--radius", type=float, default=0.0135)
    ap.add_argument("--direction", type=int, choices=(1, -1), default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4))))
    ap.add_argument("--out", type=str, default=str(DEFAULT_PARAMS_PATH))
    ap.add_argument("--recenter-only", action="store_true", help="Freeze SWAP wave and refine RECENTER + triggers")
    args = ap.parse_args()

    _WORKER_DUR = args.duration
    _WORKER_CFG = BaodingConfig(ball_radius_m=args.radius, target_direction=args.direction)
    _WORKER_MODEL = load_baoding_model(_WORKER_CFG)

    out_path = Path(args.out)
    base_params = BaodingParams.load(out_path) if out_path.exists() else BaodingParams()
    mean = base_params.to_55_vector()
    std = np.full(len(mean), 0.12, dtype=np.float64)
    if args.recenter_only:
        std[:36] = 0.0
        std[0] = 0.12
        std[36:47] = 0.18
        std[47:49] = 0.22
    std[49:51] = 12.0
    std[51:54] = 0.004
    std[54] = 0.10

    rng = np.random.default_rng(args.seed)
    best_vec = mean.copy()
    best_deg = -1e9
    w = np.log(args.elite + 0.5) - np.log(np.arange(1, args.elite + 1))
    w /= w.sum()
    t0 = time.perf_counter()

    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for gen in range(1, args.generations + 1):
            cands = mean + std * rng.standard_normal((args.pop, len(mean)))
            cands[0] = best_vec
            if args.recenter_only:
                cands[1 : args.pop // 2, 0] = best_vec[0]
            evals = pool.map(_eval_55, [cands[i] for i in range(args.pop)])
            scores = np.array([e[0] for e in evals])
            order = np.argsort(scores)[::-1]
            elites = cands[order[: args.elite]]

            new_mean = elites.T @ w
            new_std = np.sqrt(((elites - mean) ** 2).T @ w)
            mean = 0.72 * new_mean + 0.28 * mean
            std = np.maximum(std * 0.25, 0.65 * new_std + 0.35 * std)
            if args.recenter_only:
                std[1:36] = 0.0

            for idx_cand in order:
                sc, deg, laps, drop, pen, warn = evals[int(idx_cand)]
                if not drop and warn == 0 and pen <= 4.0 and deg > best_deg:
                    best_deg = deg
                    best_vec = cands[int(idx_cand)].copy()
                    BaodingParams.from_55_vector(best_vec, ball_radius_m=args.radius, direction=args.direction).save(out_path)
                    break

            ti = int(order[0])
            sc, deg, laps, drop, pen, warn = evals[ti]
            print(
                f"gen {gen:2d}/{args.generations} | top={deg:+7.1f} deg (laps={laps}, drop={str(drop):5s}, pen={pen:4.2f}mm) "
                f"| best={best_deg:+7.1f} deg | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )
            if best_deg >= 1180.0:
                print(f"Target >= 3 continuous laps achieved ({best_deg:+.1f} deg)!", flush=True)
                break


if __name__ == "__main__":
    main()
