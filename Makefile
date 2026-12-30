.PHONY: help setup build play demo test clean-logs

UV ?= UV_CACHE_DIR=.uv-cache uv

help: ## Show available commands
	@echo "dex-piano — Unitree Dex5-S + 88-Key MuJoCo Piano"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-12s %s\n", $$1, $$2}'

setup: ## Sync Python 3.12 environment and dependencies with uv
	$(UV) sync --python 3.12

build: ## Generate MuJoCo MJCF scenes (standalone hand, 4-key MVP, full 88-key piano)
	$(UV) run python scene/build_scene.py

play: ## Play Jingle Bells on the 88-key MuJoCo piano with live 3D viewer & audio
	$(UV) run python view_jingle_bells.py

demo: ## Run Stage 1A single-finger C4 contact demo in 3D viewer
	$(UV) run python view_demo.py

test: ## Run all headless physics & accuracy regression tests (Stage 1A + 88-key Jingle Bells)
	$(UV) run python tests/test_stage1a.py
	$(UV) run python tests/test_jingle_bells.py

clean-logs: ## Remove generated simulation logs
	rm -rf logs/
