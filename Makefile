.PHONY: help setup build calibrate eval eval-perturb eval-blind ablation render play demo test clean-logs

UV ?= UV_CACHE_DIR=.uv-cache uv
POLICY ?= src/pianist_policy.py
MIDI ?=
OUT ?= logs/performance.mp4

help: ## Show available commands
	@echo "dex-piano — Unitree Dex5-S Bimanual 88-Key MuJoCo Piano (Zero Neural Nets)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-14s %s\n", $$1, $$2}'

setup: ## Sync Python 3.12 environment and dependencies with uv
	$(UV) sync --python 3.12

build: ## Generate MuJoCo MJCF scenes (standalone hand, 4-key MVP, bimanual 88-key + pedal)
	$(UV) run python scene/build_scene.py

calibrate: ## Run Stage 0/6 empirical physics scan -> capabilities.json
	$(UV) run python src/calibrate.py

eval: ## Run frozen judge on dev benchmark suite (override POLICY=... or SUITE=...)
	$(UV) run python eval.py --policy $(POLICY) --suite $(or $(SUITE),dev)

eval-perturb: ## Run frozen judge on dev suite with physical perturbations
	$(UV) run python eval.py --policy $(POLICY) --suite $(or $(SUITE),dev) --perturb

eval-blind: ## Run frozen judge on sealed blind-test suite (ONLY after freeze!)
	$(UV) run python eval.py --policy $(POLICY) --suite blind

ablation: ## Run Stage 5/6 module ablation study on dev suite
	$(UV) run python scripts/run_ablation.py

render: ## Export offline 1280x720 50fps .mp4 with physical contact audio (MIDI=... OUT=...)
	$(UV) run python scripts/render_video.py --policy $(POLICY) --midi $(or $(MIDI),benchmarks/dev/11_bimanual_accompaniment.mid) --out $(OUT)

play: ## Open live 3D bimanual viewer with audio (default showcase playlist, or MIDI=path/to/any.mid)
	@if [ -n "$(MIDI)" ]; then \
		$(UV) run python view_piano.py "$(MIDI)"; \
	else \
		$(UV) run python view_piano.py; \
	fi

demo: ## Run Stage 1A single-finger C4 contact demo in 3D viewer
	$(UV) run python view_demo.py

test: ## Run all headless physics, judge, calibration, IK/DP/pedal/rehearsal regression tests
	$(UV) run python tests/test_stage1a.py
	$(UV) run python tests/test_jingle_bells.py
	$(UV) run python tests/test_eval_judge.py
	$(UV) run python tests/test_stage0_stage1.py
	$(UV) run python tests/test_stages2_to_6.py

clean-logs: ## Remove generated simulation logs
	rm -rf logs/
