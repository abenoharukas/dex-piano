.PHONY: help setup build calibrate eval eval-perturb eval-blind ablation render play demo baoding baoding-fast eval-baoding render-baoding test clean-logs web-assets web-install web-dev web-build web-preview

UV ?= UV_CACHE_DIR=.uv-cache uv
POLICY ?= src/pianist_policy.py
MIDI ?=
OUT ?= logs/performance.mp4

help: ## Show available commands
	@echo "heuristic-dexhand (启发式灵巧手) — Unitree Dex5-S MuJoCo Dexterous Manipulation (Zero Neural Nets)"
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

baoding-fast: ## Two laps with independent diameter sliders
	$(UV) run python view_baoding.py --fast $(BAODING_ARGS)

baoding: baoding-fast ## Open the interactive Dex5-S Baoding viewer

eval-baoding: ## Run nominal + perturbation benchmark for Dex5-S Baoding balls
	$(UV) run python scripts/eval_baoding.py

render-baoding: ## Export offline 1280x720 50fps palm top-down + oblique PiP .mp4
	$(UV) run python scripts/render_baoding_video.py

test: ## Run all headless physics, judge, calibration, IK/DP/pedal/rehearsal regression tests
	$(UV) run python tests/test_stage1a.py
	$(UV) run python tests/test_jingle_bells.py
	$(UV) run python tests/test_eval_judge.py
	$(UV) run python tests/test_rapid_piano.py
	$(UV) run python tests/test_stage0_stage1.py
	$(UV) run python tests/test_stages2_to_6.py
	$(UV) run python tests/test_baoding.py

clean-logs: ## Remove generated simulation logs
	rm -rf logs/

# Local two-staff score used for the rapid-leap regression.
LISZT_SCORE ?= logs/la_campanella_sheet.mxl
LISZT_SECONDS ?= 40
export LISZT_SCORE LISZT_SECONDS
.PHONY: play-liszt eval-liszt render-liszt

play-liszt: ## Play the local La Campanella MusicXML excerpt once
	$(UV) run python view_piano.py "$(LISZT_SCORE)" --max-seconds $(LISZT_SECONDS) --once

eval-liszt: ## Check every physical onset in the local La Campanella excerpt
	$(UV) run python scripts/check_piano.py "$(LISZT_SCORE)" --max-seconds $(LISZT_SECONDS) --json logs/liszt_physical.json

render-liszt: ## Render the same La Campanella excerpt with physical audio
	$(UV) run python scripts/render_video.py --midi "$(LISZT_SCORE)" --max-seconds $(LISZT_SECONDS) --out logs/liszt_physical.mp4

web-assets: ## Export static MuJoCo WASM meshes, rehearsed piano plans, IK table & Baoding catalog
	$(UV) run python scripts/export_web_assets.py

web-install: ## Install frontend dependencies for the browser MuJoCo WASM playground
	cd web && npm install

web-dev: ## Start local Vite dev server for the MuJoCo WASM web playground (http://localhost:5173)
	cd web && npm run dev

web-build: ## Type-check and build static production bundle into web/dist/
	cd web && npm run build

web-preview: ## Preview the built static web/dist/ production bundle locally (http://localhost:4173)
	cd web && npm run preview
