"""Opt-in GLFW integration check. Run with uv run python tests/baoding_window.py."""
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import glfw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baoding_motion import plan_path
from src.baoding_panel import PANEL, ROWS, Panel, handle_at, run_panel, valid_orbit


def drag(panel, index, diameter):
    edge = glfw.get_window_size(panel.window)[0] - PANEL
    row = ROWS[index]
    panel.press(edge + handle_at(panel.sizes[index]), row)
    for value in (22, 34, diameter):
        panel.move(panel.window, edge + handle_at(value), row)
    panel.release()


def main():
    draw = Panel.draw
    # Send slider events through the panel while the actual render loop runs.
    cases = [(40, 50), (30.25, 26.25), (30.25, 26.25), (27.75, 29.25), (40, 50)]
    start = time.monotonic()
    cold = cases[3]

    def check(panel):
        draw(panel)
        trial = panel.trial
        assert time.monotonic() - start < 300, panel.message
        assert not panel.error, panel.message
        assert tuple(panel.sizes) == cases[0]
        if not trial.done:
            return
        result = trial.judge.summarize(trial.data.time)
        print(cases[0], result.lap_times_s, result.signed_progress_deg, result.dropped, flush=True)
        assert valid_orbit(result), result
        assert result.ball_radius_m == cases[0][0] / 2000
        assert result.ball_b_radius_m == cases[0][1] / 2000
        previous = cases.pop(0)
        if not cases:
            glfw.set_window_should_close(panel.window, True)
        elif cases[0] == previous:
            panel.key(panel.window, glfw.KEY_R, 0, glfw.PRESS, 0)
        elif cases[0] == (40, 50):
            panel.press(glfw.get_window_size(panel.window)[0] - PANEL / 2, 470)
        else:
            for index, diameter in enumerate(cases[0]):
                drag(panel, index, diameter)
        if cases:
            assert panel.trial.data.time == 0

    # Always exercise a cold search, even when this pair is already cached.
    with TemporaryDirectory() as tmp, patch.object(Panel, "draw", check):
        def isolated_path(a, b):
            path = plan_path(a, b)
            if (a, b) == cold:
                return Path(tmp) / "assets" / "baoding" / path.name
            return path

        with patch("scripts.plan_baoding.plan_path", isolated_path):
            run_panel(cases[0], "palm_top", 0)
        assert (Path(tmp) / "logs" / "baoding" / "plans" / plan_path(*cold).name).is_file()
    assert not cases, "Window closed before all trials finished"


if __name__ == "__main__":
    main()
