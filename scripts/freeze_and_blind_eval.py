"""Stage 7 Policy Freeze & One-Time Blind Evaluation Runner (`scripts/freeze_and_blind_eval.py`).

1. Locks SHA-256 hashes of all frozen policy, IK, DP, rehearsal, calibration, scene,
   SysID, dependency, and judge files into `FREEZE_MANIFEST.json` BEFORE touching `blind_test/`.
2. Runs Strict Mode (primary leaderboard) on `benchmarks/blind_test/` -> `logs/stage7_blind_strict.json`.
3. Runs Physical Perturbation Robustness (`+-20%` stiffness, `+-1.5 mm` keybed) reusing the
   identical blind `plan(score)` output -> `logs/stage7_blind_perturb.json`.
4. Runs Adaptive Mode (separate single-column audit) -> `logs/stage7_blind_adaptive.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pianist_policy  # noqa: E402
from eval import (  # noqa: E402
    EVAL_CONFIG,
    _print_report_table,
    _resolve_suite_files,
    evaluate_score_in_sim,
)
from midi_io import load_midi_score  # noqa: E402
from physics import (  # noqa: E402
    PerturbationSpec,
    compute_model_fingerprint,
    sha256_file,
)

FROZEN_FILES = (
    "src/pianist_policy.py",
    "src/ik.py",
    "src/fingering.py",
    "src/rehearsal.py",
    "src/physics.py",
    "src/protocol.py",
    "src/midi_io.py",
    "capabilities.json",
    "scene/dex5s_piano_88.xml",
    "assets/dex5s_right/dex5s_sysid_v2.json",
    "eval.py",
    "pyproject.toml",
    "uv.lock",
)


class _DeterministicPlanAdapter:
    """Thin audit wrapper around `pianist_policy` so `plan(score)` (which is 100% blind to
    hidden judge perturbations) is computed once per `(score, adaptive_mode)` and audited cleanly."""

    def __init__(self) -> None:
        self._cache: dict[tuple[int, bool], tuple[Any, float]] = {}
        self.last_plan: Any = None
        self.last_wall_ms: float = 0.0

    def plan(self, score: Any) -> Any:
        key = (id(score), bool(pianist_policy.POLICY_FLAGS["adaptive_mode"]))
        if key not in self._cache:
            t0 = time.perf_counter()
            pl = pianist_policy.plan(score)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._cache[key] = (pl, dt_ms)
        pl, dt_ms = self._cache[key]
        if hasattr(pl, "reset_runtime_state"):
            pl.reset_runtime_state()
        self.last_plan = pl
        self.last_wall_ms = dt_ms
        return pl

    def step(self, plan_obj: Any, t: float, obs: Any) -> Any:
        return pianist_policy.step(plan_obj, t, obs)


def create_freeze_manifest() -> dict[str, object]:
    file_hashes: dict[str, dict[str, object]] = {}
    h_bundle = hashlib.sha256()
    strategy_code_bytes = 0
    for rel in FROZEN_FILES:
        p = ROOT / rel
        digest = sha256_file(p)
        sz = p.stat().st_size
        file_hashes[rel] = {"sha256": digest, "bytes": sz}
        h_bundle.update(f"{rel}:{digest}\n".encode("utf-8"))
        if rel in ("src/pianist_policy.py", "src/ik.py", "src/fingering.py", "src/rehearsal.py"):
            strategy_code_bytes += sz

    manifest = {
        "freeze_version": "dex_piano_stage7_freeze_v1",
        "frozen_at_epoch_s": round(time.time(), 3),
        "bundle_sha256": h_bundle.hexdigest(),
        "strategy_total_code_bytes": strategy_code_bytes,
        "eval_config": asdict(EVAL_CONFIG),
        "model_fingerprint": compute_model_fingerprint(),
        "files": file_hashes,
    }
    out = ROOT / "FREEZE_MANIFEST.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Freeze] Wrote {out.name} | bundle_sha256={manifest['bundle_sha256'][:16]} | strategy_bytes={strategy_code_bytes}", flush=True)
    return manifest


def main() -> None:
    manifest = create_freeze_manifest()
    blind_files = _resolve_suite_files("blind")
    policy_path = ROOT / "src" / "pianist_policy.py"
    policy_sha = sha256_file(policy_path)
    code_bytes = int(manifest["strategy_total_code_bytes"])  # type: ignore[arg-type]
    adapter = _DeterministicPlanAdapter()

    loaded_scores = [
        (bf, *load_midi_score(bf, prep_time_s=EVAL_CONFIG.prep_time_s, strict=True))
        for bf in blind_files
    ]

    # 1. Primary Leaderboard: STRICT Mode on Nominal Physics
    print("\n[Stage 7 - 1/3] Running Frozen STRICT Blind Evaluation (12 unseen classical works)...", flush=True)
    pianist_policy.POLICY_FLAGS.update({
        "use_calibration": True,
        "use_dp_search": True,
        "use_rehearsal": True,
        "use_feedback": True,
        "single_hand_only": False,
        "adaptive_mode": False,
    })
    strict_results = []
    strict_plan_meta = []
    for bf, sc, diag in loaded_scores:
        res = evaluate_score_in_sim(
            policy_mod=adapter,
            score=sc,
            piece_name=bf.stem,
            policy_code_bytes=code_bytes,
            policy_data_bytes=0,
            perturbation=PerturbationSpec(),
            cfg=EVAL_CONFIG,
        )
        res.plan_wall_ms = round(adapter.last_wall_ms, 2)
        pl_audit = adapter.last_plan
        reh_steps = pl_audit.rehearsal_summary.get("sim_steps_used", 0)
        print(
            f"  [Strict] {bf.stem:<34} Recall={res.matched_notes}/{res.total_notes} ({res.recall*100:5.1f}%) "
            f"FT={res.false_triggers.total} MAE={res.onset_mae_ms}ms RehSteps={reh_steps} {'PASS' if res.passed else 'FAIL'}",
            flush=True,
        )
        strict_results.append(res)
        strict_plan_meta.append({
            "piece": bf.stem,
            "plan_wall_ms": res.plan_wall_ms,
            "rehearsal_steps_used": reh_steps,
            "rehearsal_rounds": pl_audit.rehearsal_summary.get("rounds_run", 0),
            "unresolved_note_ids": pl_audit.fingering_unresolved_ids,
            "out_of_range_notes": len(diag.out_of_range_note_ids),
        })

    _print_report_table(strict_results, policy_path, policy_sha)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs" / "stage7_blind_strict.json").write_text(
        json.dumps({
            "mode": "strict",
            "freeze_bundle_sha256": manifest["bundle_sha256"],
            "results": [asdict(r) for r in strict_results],
            "planning_audit": strict_plan_meta,
        }, indent=2),
        encoding="utf-8",
    )

    # 2. Physical Perturbation Robustness on Blind Suite (reuses exact blind plans, 0 re-planning)
    print("\n[Stage 7 - 2/3] Running Frozen Physical Perturbation Blind Evaluation (+-20% stiffness / +-1.5mm keybed)...", flush=True)
    p_specs = [
        PerturbationSpec(name="stiffness_plus_20pct", stiffness_scale=1.20),
        PerturbationSpec(name="stiffness_minus_20pct", stiffness_scale=0.80),
        PerturbationSpec(name="keybed_shift_pos_1p5mm", keybed_offset_xyz=(0.0015, 0.0012, 0.0010)),
        PerturbationSpec(name="keybed_shift_neg_1p5mm", keybed_offset_xyz=(-0.0015, -0.0012, -0.0010)),
    ]
    perturb_results = []
    for bf, sc, _diag in loaded_scores:
        for ps in p_specs:
            res_p = evaluate_score_in_sim(
                policy_mod=adapter,
                score=sc,
                piece_name=bf.stem,
                policy_code_bytes=code_bytes,
                policy_data_bytes=0,
                perturbation=ps,
                cfg=EVAL_CONFIG,
            )
            perturb_results.append(res_p)

    tot_p_notes = sum(r.total_notes for r in perturb_results)
    tot_p_hits = sum(r.matched_notes for r in perturb_results)
    tot_p_ft = sum(r.false_triggers.total for r in perturb_results)
    tot_p_warn = sum(r.solver_warnings for r in perturb_results)
    p_passes = sum(1 for r in perturb_results if r.passed)
    p_maes = [r.onset_mae_ms for r in perturb_results if r.onset_mae_ms is not None]
    print(
        f"[Perturb Summary] {p_passes}/{len(perturb_results)} runs PASS | "
        f"Recall: {tot_p_hits}/{tot_p_notes} ({tot_p_hits/max(1,tot_p_notes)*100:.1f}%) | "
        f"False Triggers: {tot_p_ft} | Mean Onset MAE: {np.mean(p_maes):.1f}ms | Solver Warnings: {tot_p_warn}",
        flush=True,
    )
    (ROOT / "logs" / "stage7_blind_perturb.json").write_text(
        json.dumps({
            "mode": "strict_perturbed",
            "freeze_bundle_sha256": manifest["bundle_sha256"],
            "results": [asdict(r) for r in perturb_results],
        }, indent=2),
        encoding="utf-8",
    )

    # 3. Separate Column: ADAPTIVE Mode Audit (only re-runs pieces where adaptation actually triggered!)
    print("\n[Stage 7 - 3/3] Auditing Frozen ADAPTIVE Mode on Blind Suite...", flush=True)
    pianist_policy.POLICY_FLAGS["adaptive_mode"] = True
    adaptive_results = []
    adaptive_audits = []
    for idx_b, (bf, sc, _diag) in enumerate(loaded_scores):
        from fingering import adapt_score_for_playability
        _ad_sc, ad_rep = adapt_score_for_playability(sc)
        if not ad_rep.modifications:
            # Identical to Strict score -> reuse Strict result directly without redundant sim
            res_ad = strict_results[idx_b]
        else:
            res_ad = evaluate_score_in_sim(
                policy_mod=adapter,
                score=sc,
                piece_name=bf.stem,
                policy_code_bytes=code_bytes,
                policy_data_bytes=0,
                perturbation=PerturbationSpec(),
                cfg=EVAL_CONFIG,
            )
        adaptive_results.append(res_ad)
        adaptive_audits.append({
            "piece": bf.stem,
            "adaptation": asdict(ad_rep),
            "adapted_recall": res_ad.recall,
            "adapted_false_triggers": res_ad.false_triggers.total,
        })
    pianist_policy.POLICY_FLAGS["adaptive_mode"] = False
    (ROOT / "logs" / "stage7_blind_adaptive.json").write_text(
        json.dumps({
            "mode": "adaptive",
            "freeze_bundle_sha256": manifest["bundle_sha256"],
            "results": [asdict(r) for r in adaptive_results],
            "adaptation_audits": adaptive_audits,
        }, indent=2),
        encoding="utf-8",
    )
    print("\n[Stage 7] Frozen Blind Evaluation Complete!", flush=True)


if __name__ == "__main__":
    main()
