# Sealed Blind-Test Benchmark Suite (`benchmarks/blind_test/`)

This directory holds the **sealed black-box evaluation suite** (`blind_test_v1`) maintained by the **Independent Blind-Test Custodian (`独立保管方`)** to enforce strict **Development vs. Exam Isolation (`开发和考试隔离`)**.

## Isolation Rules

1. **Zero Development Leakage**:
   - All iterative engineering, calibration, fingering search, and hyperparameter tuning (Stages 1–6) must use **only** `benchmarks/dev/` (`--suite dev`).
   - Do **not** inspect, parse, plot, or run `eval.py --suite blind` during policy development.
   - `SEALED_MANIFEST.json` intentionally records only `file`, `work_id`, `composer_and_work`, and `sha256`—never note arrays, pitch ranges, or onset timestamps.
2. **Work-Level Separation (`work_id`)**:
   - Each of the 12 sealed public-domain classical & traditional `.mid` files has a unique `work_id` and zero work-level (or transposed) overlap with `benchmarks/dev/` (`Twinkle Twinkle`, `Ode to Joy`, `Jingle Bells`, and the dev technical drills).
3. **Metadata-Free Judge Interface**:
   - At runtime, `eval.py` parses `.mid` files via `load_midi_score(..., strict=True)` and passes only `Score(notes, pedals)` (with all filenames, track names, and text meta-messages stripped) into `policy.plan(score)`.

## Adding Custom Black-Box `.mid` Files

Before running the final Stage 7 blind evaluation, users or external evaluators may drop any additional standard Format 0 or Format 1 `.mid` files directly into `benchmarks/blind_test/` (e.g., `custom_99_unseen_piece.mid`):

- `eval.py --suite blind` automatically discovers every `*.mid` file in `benchmarks/blind_test/` in sorted filename order.
- In strict mode (`strict=True`), `load_midi_score` preserves all notes and CC64 sustain pedal (`control=64`) events verbatim without silent dropping or stretching. Pitches outside the 88-key acoustic piano range (`MIDI 21..108`, `A0..C8`) remain in `Score` and are accounted for in `eval.py` diagnostics.

## Stage 7 Freeze Evaluation Commands

Run the blind suite **only after freezing the candidate policy** at Stage 7:

```bash
# Nominal frozen blind-test evaluation
UV_CACHE_DIR=.uv-cache uv run python eval.py --policy <path/to/frozen_policy.py> --suite blind

# Blind-test evaluation with hidden physical perturbations (+-20% key stiffness, +-1.5 mm keybed shift)
UV_CACHE_DIR=.uv-cache uv run python eval.py --policy <path/to/frozen_policy.py> --suite blind --perturb

# Save full structured report JSON
UV_CACHE_DIR=.uv-cache uv run python eval.py --policy <path/to/frozen_policy.py> --suite blind --json logs/stage7_blind_report.json
```

To verify file integrity against `SEALED_MANIFEST.json` without inspecting musical content:

```bash
shasum -a 256 benchmarks/blind_test/blind_*.mid
```
