"""Compare the same Baoding commands with and without observation feedback."""
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plan_baoding import valid_orbit, verified_policy
from src.baoding_motion import DEFAULT_PAIR
from src.baoding_trial import Simulation
from src.physics import CONTROL_DT


def evaluate(policy, config, miss_at=None):
    sim = Simulation(config)
    missed = None if miss_at is None else round(miss_at / CONTROL_DT)
    start = time.perf_counter()
    for tick in range(round(policy.duration_s / CONTROL_DT)):
        sim.step(policy, miss_command=tick == missed)
        if sim.judge.dropped:
            break
    step_ms = (time.perf_counter() - start) * 1000 / (tick + 1)
    result = sim.judge.summarize(sim.data.time)
    fb = policy.feedback
    return dict(closed_loop=fb is not None, retained=not result.dropped,
                two_laps=valid_orbit(result), degrees=result.signed_progress_deg,
                drop_reason=result.drop_reason, joint_violations=result.joint_limit_violations,
                warnings=result.solver_warnings, violation=result.cheat_violation,
                penetration_mm=result.max_penetration_m * 1000, mean_step_ms=step_ms,
                corrected_ticks=fb.corrections if fb else 0,
                protective_hold_s=fb.brake_time if fb else None)


def main():
    closed = verified_policy(*DEFAULT_PAIR)
    baseline = copy(closed)
    baseline.feedback = None
    cases = [("nominal", closed.config, None)]
    for sec in (2, 4, 6, 8, 8.7, 9.3):
        cases.append((f"miss_{sec}s", closed.config, sec))
    for mm in (-.5, -.1, .1, .5):
        config = replace(closed.config, ball_a_offset_local=(mm / 1000, 0., 0.))
        cases.append((f"initial_x_{mm}mm", config, None))

    report = {}
    for label, config, miss_at in cases:
        rows = [evaluate(policy, config, miss_at) for policy in (baseline, closed)]
        report[label] = rows
        for row in rows:
            print(label, "closed" if row["closed_loop"] else "open",
                  f'{row["degrees"]:.1f} deg', "retained" if row["retained"] else "dropped",
                  f'valid={row["two_laps"]}', flush=True)
    path = Path("logs/baoding/feedback_report.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
