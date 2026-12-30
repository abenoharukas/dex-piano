"""Stage 5 & Stage 6 Module Ablation Study on `benchmarks/dev/` (`scripts/run_ablation.py`).

Quantifies the contribution of each heuristic module by toggling `pianist_policy.POLICY_FLAGS`:
  1. `full_policy`       (All modules ON)
  2. `no_rehearsal`      (Disable Stage 4 nominal rehearsal)
  3. `no_feedback`       (Disable Stage 3 50 Hz runtime sensor feedback)
  4. `no_dp_search`      (Disable Stage 2 Beam-Search DP -> greedy K=1)
  5. `no_calibration`    (Disable Stage 0 calibrated per-finger latency table)
  6. `single_hand_only`  (Disable Stage 6 left hand -> right hand only)

Saves structured results to `logs/ablation_dev.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pianist_policy  # noqa: E402
from eval import EVAL_CONFIG, _resolve_suite_files, evaluate_score_in_sim  # noqa: E402
from midi_io import load_midi_score  # noqa: E402

ABLATION_CONFIGS: list[tuple[str, dict[str, bool]]] = [
    ("full_policy", {"use_calibration": True, "use_dp_search": True, "use_rehearsal": True, "use_feedback": True, "single_hand_only": False}),
    ("no_rehearsal", {"use_calibration": True, "use_dp_search": True, "use_rehearsal": False, "use_feedback": True, "single_hand_only": False}),
    ("no_feedback", {"use_calibration": True, "use_dp_search": True, "use_rehearsal": False, "use_feedback": False, "single_hand_only": False}),
    ("no_dp_search", {"use_calibration": True, "use_dp_search": False, "use_rehearsal": False, "use_feedback": True, "single_hand_only": False}),
    ("no_calibration", {"use_calibration": False, "use_dp_search": True, "use_rehearsal": False, "use_feedback": True, "single_hand_only": False}),
    ("single_hand_only", {"use_calibration": True, "use_dp_search": True, "use_rehearsal": True, "use_feedback": True, "single_hand_only": True}),
]


def main() -> None:
    dev_files = _resolve_suite_files("dev")
    scores = [(f.stem, load_midi_score(f, prep_time_s=EVAL_CONFIG.prep_time_s, strict=True)[0]) for f in dev_files]
    code_bytes = (ROOT / "src" / "pianist_policy.py").stat().st_size

    summary_rows: list[dict[str, object]] = []
    print("=" * 98)
    print(f"{'Configuration':<20} {'Pass':>8} {'Recall':>15} {'FalseTrig':>11} {'OnMAE':>9} {'VelMAE':>8} {'Warn':>6}")
    print("-" * 98)

    for label, flags in ABLATION_CONFIGS:
        pianist_policy.POLICY_FLAGS.update(flags)
        pianist_policy.POLICY_FLAGS["adaptive_mode"] = False

        tot_notes = 0
        tot_hits = 0
        tot_ft = 0
        tot_warn = 0
        passes = 0
        maes: list[float] = []
        vmaes: list[float] = []

        for pname, sc in scores:
            res = evaluate_score_in_sim(
                policy_mod=pianist_policy,
                score=sc,
                piece_name=pname,
                policy_code_bytes=code_bytes,
                policy_data_bytes=0,
                cfg=EVAL_CONFIG,
            )
            tot_notes += res.total_notes
            tot_hits += res.matched_notes
            tot_ft += res.false_triggers.total
            tot_warn += res.solver_warnings
            passes += int(res.passed)
            if res.onset_mae_ms is not None:
                maes.append(res.onset_mae_ms)
            if res.velocity_mae_midi is not None:
                vmaes.append(res.velocity_mae_midi)

        rec_pct = round(tot_hits / max(1, tot_notes) * 100.0, 2)
        mean_mae = round(float(np.mean(maes)), 2) if maes else None
        mean_vmae = round(float(np.mean(vmaes)), 2) if vmaes else None
        print(
            f"{label:<20} {f'{passes}/{len(scores)}':>8} {f'{tot_hits}/{tot_notes}({rec_pct:5.1f}%)':>15} "
            f"{tot_ft:>11d} {f'{mean_mae:.1f}ms' if mean_mae else 'N/A':>9} "
            f"{f'{mean_vmae:.1f}' if mean_vmae else 'N/A':>8} {tot_warn:>6d}"
        )
        summary_rows.append({
            "config": label,
            "flags": dict(pianist_policy.POLICY_FLAGS),
            "pieces_passed": passes,
            "pieces_total": len(scores),
            "matched_notes": tot_hits,
            "total_notes": tot_notes,
            "recall_pct": rec_pct,
            "false_triggers": tot_ft,
            "mean_onset_mae_ms": mean_mae,
            "mean_velocity_mae": mean_vmae,
            "solver_warnings": tot_warn,
        })

    # Restore default full policy flags
    pianist_policy.POLICY_FLAGS.update(ABLATION_CONFIGS[0][1])

    out_path = ROOT / "logs" / "ablation_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"suite": "dev", "ablations": summary_rows}, indent=2), encoding="utf-8")
    print("=" * 98)
    print(f"Saved ablation summary to {out_path}")


if __name__ == "__main__":
    main()
