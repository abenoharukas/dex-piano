"""Evaluate a MusicXML excerpt against physical key events with the frozen judge."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from eval import evaluate_score_in_sim, load_policy_module
from midi_io import load_musicxml_score
from protocol import EVAL_CONFIG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    score, _ = load_musicxml_score(args.score, EVAL_CONFIG.prep_time_s, args.max_seconds)
    module, size, data_size, _ = load_policy_module(ROOT / "src" / "pianist_policy.py")
    result = evaluate_score_in_sim(module, score, args.score.stem, size, data_size)
    report = json.dumps(asdict(result), indent=2)
    print(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(report + "\n")
    # A healthy simulation alone cannot detect musical regressions.
    if (
        not result.passed
        or result.matched_notes != len(score.notes)
        or result.false_triggers.total
        or result.onset_p95_ms is None
        or result.onset_p95_ms > 20
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
