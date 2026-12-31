"""Live Bimanual 3D MuJoCo + Real-Time Physical Contact Audio Showcase (`view_piano.py`).

Opens the full native MuJoCo 3D viewer (with left/right panels for Joint, Control,
Rendering, Simulation, etc.) plus a compact floating **Play** control bar.
Playback does NOT start automatically on launch — click **Play** (or press `Space`)
to begin the performance.

Controls:
  - Play / Pause / Resume button (or `Space`)
  - Orbit [O] button (slow 360° camera orbit around the two hands' center, 90 s/rev)
  - Replay button (or `R`) | Next button (or `N`, when playlist has multiple pieces)
  - Right panel: live `Joint` angles & `Control` actuator commands
  - Left-drag: orbit | Right-drag: pan | Scroll: zoom
  - '[' / ']': switch cameras | Close window to stop
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


def _ensure_mjpython_on_macos() -> None:
    if platform.system() != "Darwin":
        return
    if os.environ.get("MJPYTHON_BIN"):
        return
    # Remember the real python executable so the companion Tkinter control bar
    # doesn't try to launch under mjpython.
    os.environ.setdefault("PIANO_CTRL_PYTHON", sys.executable)

    mjpython_bin = Path(sys.executable).parent / "mjpython"
    if not mjpython_bin.exists():
        mjpython_bin = Path(sys.executable).resolve(strict=False).parent / "mjpython"
    if not mjpython_bin.exists():
        raise RuntimeError(f"mjpython not found next to {sys.executable}")

    real_python = Path(os.path.realpath(sys.executable))
    real_lib_dir = real_python.parent.parent / "lib"
    existing = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    parts = [str(real_lib_dir)]
    parts.extend(existing.split(":") if existing else ["/usr/local/lib", "/usr/lib"])
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(parts)
    os.execv(str(mjpython_bin), [str(mjpython_bin), *sys.argv])


_ensure_mjpython_on_macos()

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pianist_policy  # noqa: E402
from eval import _reset_to_frozen_initial_state, score_physical_events  # noqa: E402
from midi_io import load_midi_score, load_musicxml_score  # noqa: E402
from piano_audio import PianoSynth  # noqa: E402
from physics import (  # noqa: E402
    ALL_KEYS,
    KEY_INFO,
    MIDI_MAX,
    MIDI_MIN,
    MIDI_TO_KEY,
    PEDAL_MAX_RAD,
    PhysicalKeyEvent,
    PhysicalPianoMonitor,
    SCENE_88_PATH,
    StribeckFriction,
)
from protocol import (  # noqa: E402
    EVAL_CONFIG,
    FROZEN_IDLE_JOINTS,
    FROZEN_LEFT_IDLE_JOINTS,
    HAND_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
    Observation,
    Targets,
)
from visual_style import apply_unitree_dex5s_appearance, hide_piano_housing  # noqa: E402

WHITE_RGBA = (0.96, 0.95, 0.92, 1.0)
BLACK_RGBA = (0.11, 0.11, 0.13, 1.0)
ACTIVE_WHITE_RGBA = (1.00, 0.72, 0.20, 1.0)
ACTIVE_BLACK_RGBA = (0.95, 0.50, 0.12, 1.0)

# Match src/baoding_panel.py slow 360° orbit rate (90 seconds per full turn)
ORBIT_SECONDS = 90.0

DEFAULT_PLAYLIST = (
    ROOT / "benchmarks" / "dev" / "11_bimanual_accompaniment.mid",
    ROOT / "benchmarks" / "blind_test" / "blind_01_fur_elise.mid",
    ROOT / "benchmarks" / "dev" / "12_sustain_pedal_etude.mid",
    ROOT / "benchmarks" / "dev" / "09_ode_to_joy.mid",
)


class _ControlBarClient:
    """Manages the companion Tkinter Play/Pause/Replay subprocess."""

    def __init__(self, cmd_queue: queue.Queue[str]) -> None:
        self._cmd_queue = cmd_queue
        self._proc: subprocess.Popen[str] | None = None

    def start(self) -> bool:
        py = os.environ.get("PIANO_CTRL_PYTHON")
        if not py or not Path(py).exists():
            sibling = Path(sys.executable).parent / "python3"
            py = str(sibling) if sibling.exists() else sys.executable
        script = str(ROOT / "src" / "piano_control_bar.py")
        try:
            self._proc = subprocess.Popen(
                [py, script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            print(f"Control bar unavailable ({exc}); use Space/R/N keys.", flush=True)
            self._proc = None
            return False

        proc = self._proc

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    cmd = json.loads(line).get("cmd")
                except json.JSONDecodeError:
                    continue
                if isinstance(cmd, str):
                    self._cmd_queue.put(cmd)

        threading.Thread(target=_reader, daemon=True).start()
        return True

    def send_state(self, payload: dict) -> None:
        if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
            return
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None


class PianoSession:
    """Playback state machine driving the native MuJoCo passive viewer."""

    def __init__(self, prepared: list[tuple], *, once: bool = False) -> None:
        self.prepared = prepared
        self.once = once

        self.model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
        apply_unitree_dex5s_appearance(self.model)
        hide_piano_housing(self.model)
        self.data = mujoco.MjData(self.model)
        self.display = mujoco.MjData(self.model)
        self.stribeck = StribeckFriction(self.model, mode="stribeck")

        self.key_gid = {}
        for k in ALL_KEYS:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{k}")
            self.key_gid[k] = gid
            self.model.geom_matid[gid] = -1
            self.model.geom_rgba[gid] = BLACK_RGBA if KEY_INFO[k][2] else WHITE_RGBA

        self.wrist_names = ("wrist_x", "wrist_y", "wrist_z")
        self.left_wrist_names = ("left_wrist_x", "left_wrist_y", "left_wrist_z")
        pedal_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sustain_pedal")
        self.pedal_qadr = int(self.model.jnt_qposadr[pedal_jid])
        self.pedal_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_sustain_pedal")

        self.wrist_qadr = [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in self.wrist_names]
        self.wrist_vadr = [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in self.wrist_names]
        self.hand_qadr = {n: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}
        self.hand_vadr = {n: int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}
        self.left_wrist_qadr = [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in self.left_wrist_names]
        self.left_wrist_vadr = [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in self.left_wrist_names]
        self.left_hand_qadr = {n: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES}
        self.left_hand_vadr = {n: int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES}

        all_ctrl = [*self.wrist_names, *HAND_JOINT_NAMES, *self.left_wrist_names, *LEFT_HAND_JOINT_NAMES]
        self.act_ids = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in all_ctrl}
        self.act_limits = {n: tuple(float(x) for x in self.model.actuator_ctrlrange[aid]) for n, aid in self.act_ids.items()}

        self.substeps = max(1, int(round(EVAL_CONFIG.control_dt / float(self.model.opt.timestep))))
        self.buffer_ticks = 12
        self.frames = [mujoco.MjData(self.model) for _ in range(self.buffer_ticks)]
        self.colors = [self.model.geom_rgba.copy() for _ in self.frames]

        self.synth = PianoSynth(master_gain=0.30)
        self.synth.set_paused(True)
        self.audio_ok = self.synth.start()

        self.idx_piece = 0
        self.state = "ready"  # ready | playing | paused | finished
        self.orbit = True
        self.right_palm_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")
        self.left_palm_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_palm_link")
        self.sim_tick = 0
        self.display_frame = 0
        self.total_ticks = 0
        self.start_wall = 0.0
        self.pause_started = 0.0
        self.monitor: PhysicalPianoMonitor | None = None
        self.key_qadr_arr: np.ndarray | None = None
        self.key_vadr_arr: np.ndarray | None = None
        self.current_colors = self.model.geom_rgba.copy()

        self._load_piece(0, auto_start=False)

    def _reset_colors(self) -> None:
        for k in ALL_KEYS:
            self.model.geom_rgba[self.key_gid[k]] = BLACK_RGBA if KEY_INFO[k][2] else WHITE_RGBA
        self.current_colors[:] = self.model.geom_rgba

    def _load_piece(self, idx: int, *, auto_start: bool) -> None:
        self.idx_piece = idx % len(self.prepared)
        title, sc, plan_obj, dur = self.prepared[self.idx_piece]
        _reset_to_frozen_initial_state(self.model, self.data, EVAL_CONFIG)
        self.stribeck.apply_initial(self.model)
        plan_obj.reset_runtime_state()
        self._reset_colors()

        self.monitor = PhysicalPianoMonitor(self.model, keys=ALL_KEYS)
        self.key_qadr_arr = np.array(
            [self.monitor.key_qadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)],
            dtype=np.int32,
        )
        self.key_vadr_arr = np.array(
            [self.monitor.key_vadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)],
            dtype=np.int32,
        )
        self.total_ticks = int(math.ceil(dur / EVAL_CONFIG.control_dt))
        self.sim_tick = 0
        self.display_frame = 0
        mujoco.mj_copyData(self.display, self.model, self.data)

        if auto_start:
            self.synth.begin_piece(self.buffer_ticks * EVAL_CONFIG.control_dt)
            self.synth.set_paused(False)
            self.start_wall = time.perf_counter() + self.buffer_ticks * EVAL_CONFIG.control_dt
            self.state = "playing"
            print(f"Now Playing: {title} ({len(sc.notes)} notes)", flush=True)
        else:
            self.synth.set_paused(True)
            self.state = "ready"
            print(f"Ready: {title} ({len(sc.notes)} notes) — click Play or press Space to start.", flush=True)

    def _on_live_ev(self, ev: PhysicalKeyEvent) -> None:
        is_b = KEY_INFO[ev.key][2]
        if ev.event == "on":
            self.synth.schedule(ev.time_s, self.synth.note_on, ev.midi, max(0.25, ev.unit_velocity))
            self.current_colors[self.key_gid[ev.key]] = ACTIVE_BLACK_RGBA if is_b else ACTIVE_WHITE_RGBA
        else:
            self.synth.schedule(ev.time_s, self.synth.note_off, ev.midi)
            self.current_colors[self.key_gid[ev.key]] = BLACK_RGBA if is_b else WHITE_RGBA

    def toggle_play(self) -> None:
        if self.state in ("ready", "finished"):
            self._load_piece(self.idx_piece, auto_start=True)
        elif self.state == "playing":
            self.synth.set_paused(True)
            self.pause_started = time.perf_counter()
            self.state = "paused"
            print("Paused.", flush=True)
        elif self.state == "paused":
            self.start_wall += time.perf_counter() - self.pause_started
            self.synth.set_paused(False)
            self.state = "playing"
            print("Resumed.", flush=True)

    def replay(self) -> None:
        self._load_piece(self.idx_piece, auto_start=True)

    def next_piece(self) -> None:
        if len(self.prepared) <= 1:
            return
        self._load_piece(self.idx_piece + 1, auto_start=(self.state == "playing"))

    def toggle_orbit(self) -> None:
        self.orbit = not self.orbit
        print(f"Orbit camera: {'ON' if self.orbit else 'OFF'}", flush=True)

    def hand_center_target(self) -> np.ndarray:
        """Compute orbit lookat target centered between both hands and the keys."""
        rp = self.display.xpos[self.right_palm_bid]
        lp = self.display.xpos[self.left_palm_bid]
        mid = 0.5 * (rp + lp)
        return np.array([mid[0], mid[1] + 0.14, mid[2] - 0.05], dtype=np.float64)

    def advance_camera(self, cam: mujoco.MjvCamera, elapsed: float) -> bool:
        """Slowly orbit 360° around the smoothed center of both hands while playing."""
        if not self.orbit or self.state != "playing" or elapsed <= 0.0:
            return False
        target = self.hand_center_target()
        alpha = min(1.0, elapsed * 1.5)
        cam.lookat[:] = (1.0 - alpha) * cam.lookat + alpha * target
        cam.azimuth = (cam.azimuth + elapsed * 360.0 / ORBIT_SECONDS) % 360.0
        return True

    def ui_state(self) -> dict:
        title, _, _, dur = self.prepared[self.idx_piece]
        return {
            "state": self.state,
            "title": title,
            "cur_t": self.display_frame * EVAL_CONFIG.control_dt,
            "dur": dur,
            "audio": self.audio_ok,
            "has_next": len(self.prepared) > 1,
            "orbit": self.orbit,
        }

    def _step_one_tick(self) -> None:
        _, _, plan_obj, _ = self.prepared[self.idx_piece]
        data = self.data
        assert self.monitor is not None and self.key_qadr_arr is not None and self.key_vadr_arr is not None

        kq = data.qpos[self.key_qadr_arr].copy()
        kv = data.qvel[self.key_vadr_arr].copy()
        kq.flags.writeable = False
        kv.flags.writeable = False
        obs = Observation(
            t=float(data.time),
            wrist_qpos=(float(data.qpos[self.wrist_qadr[0]]), float(data.qpos[self.wrist_qadr[1]]), float(data.qpos[self.wrist_qadr[2]])),
            wrist_qvel=(float(data.qvel[self.wrist_vadr[0]]), float(data.qvel[self.wrist_vadr[1]]), float(data.qvel[self.wrist_vadr[2]])),
            hand_qpos={jn: float(data.qpos[adr]) for jn, adr in self.hand_qadr.items()},
            hand_qvel={jn: float(data.qvel[adr]) for jn, adr in self.hand_vadr.items()},
            key_qpos=kq,
            key_qvel=kv,
            key_contacts=self.monitor.current_key_contacts,
            pedal_pos=float(data.qpos[self.pedal_qadr]) / PEDAL_MAX_RAD,
            left_wrist_qpos=(float(data.qpos[self.left_wrist_qadr[0]]), float(data.qpos[self.left_wrist_qadr[1]]), float(data.qpos[self.left_wrist_qadr[2]])),
            left_wrist_qvel=(float(data.qvel[self.left_wrist_vadr[0]]), float(data.qvel[self.left_wrist_vadr[1]]), float(data.qvel[self.left_wrist_vadr[2]])),
            left_hand_qpos={jn: float(data.qpos[adr]) for jn, adr in self.left_hand_qadr.items()},
            left_hand_qvel={jn: float(data.qvel[adr]) for jn, adr in self.left_hand_vadr.items()},
        )

        targets: Targets = pianist_policy.step(plan_obj, float(data.time), obs)
        for i_w, wn in enumerate(self.wrist_names):
            lo, hi = self.act_limits[wn]
            data.ctrl[self.act_ids[wn]] = max(lo, min(hi, float(targets.wrist[i_w])))
        for jn in HAND_JOINT_NAMES:
            lo, hi = self.act_limits[jn]
            data.ctrl[self.act_ids[jn]] = max(lo, min(hi, float(targets.joints.get(jn, FROZEN_IDLE_JOINTS[jn]))))

        lw_t = targets.left_wrist if targets.left_wrist is not None else EVAL_CONFIG.initial_left_wrist
        for i_w, wn in enumerate(self.left_wrist_names):
            lo, hi = self.act_limits[wn]
            data.ctrl[self.act_ids[wn]] = max(lo, min(hi, float(lw_t[i_w])))
        lj_t = targets.left_joints if targets.left_joints is not None else FROZEN_LEFT_IDLE_JOINTS
        for jn in LEFT_HAND_JOINT_NAMES:
            lo, hi = self.act_limits[jn]
            data.ctrl[self.act_ids[jn]] = max(lo, min(hi, float(lj_t.get(jn, FROZEN_LEFT_IDLE_JOINTS[jn]))))
        data.ctrl[self.pedal_aid] = max(0.0, min(1.0, float(targets.pedal))) * PEDAL_MAX_RAD

        for _ in range(self.substeps):
            self.stribeck.step_update(self.model, data)
            mujoco.mj_step(self.model, data)
            prev_d = self.monitor.damper_engaged
            self.monitor.observe_substep(data, on_event=self._on_live_ev)
            if self.monitor.damper_engaged != prev_d:
                self.synth.schedule(float(data.time), self.synth.set_sustain, self.monitor.damper_engaged)

        slot = self.sim_tick % self.buffer_ticks
        mujoco.mj_copyData(self.frames[slot], self.model, data)
        self.colors[slot][:] = self.current_colors
        self.sim_tick += 1

    def _finish_piece(self) -> None:
        _, sc, _, _ = self.prepared[self.idx_piece]
        assert self.monitor is not None
        result = score_physical_events(sc, self.monitor.events, self.monitor.health, physical_pedal_events=self.monitor.pedal_events)
        print(
            f"Physical playback {result.matched_notes}/{result.total_notes} notes, "
            f"{result.false_triggers.total} extras, mean onset error {result.onset_mae_ms} ms, "
            f"P95 {result.onset_p95_ms} ms, health {self.monitor.health.passed}, "
            f"late audio events {self.synth.late_events if self.audio_ok else 'audio off'}",
            flush=True,
        )
        if self.once and self.idx_piece + 1 >= len(self.prepared):
            self.synth.set_paused(True)
            self.state = "finished"
        else:
            self._load_piece(self.idx_piece + 1, auto_start=True)

    def advance(self) -> bool:
        """Advance simulation if playing; returns True if display frame updated."""
        if self.state != "playing":
            return False

        budget_end = time.perf_counter() + 0.012
        while (
            self.sim_tick < self.total_ticks
            and self.sim_tick < self.display_frame + self.buffer_ticks
            and time.perf_counter() < budget_end
        ):
            self._step_one_tick()

        now = time.perf_counter()
        dt = EVAL_CONFIG.control_dt
        presented_slot = None
        while self.display_frame < self.sim_tick:
            deadline = self.start_wall + (self.display_frame + 1) * dt
            if now >= deadline or self.display_frame == self.total_ticks - 1:
                presented_slot = self.display_frame % self.buffer_ticks
                self.display_frame += 1
            else:
                break

        updated = False
        if presented_slot is not None:
            mujoco.mj_copyData(self.display, self.model, self.frames[presented_slot])
            self.model.geom_rgba[:] = self.colors[presented_slot]
            updated = True

        if self.display_frame >= self.total_ticks:
            self._finish_piece()
            updated = True

        return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midis", nargs="*", type=Path, help="Optional .mid files to play (defaults to showcase playlist)")
    parser.add_argument("--once", action="store_true", help="Stop after playing the playlist once instead of looping")
    parser.add_argument("--max-seconds", type=float, help="Limit MusicXML input to this many score seconds")
    args = parser.parse_args()

    playlist = [p for p in (args.midis or DEFAULT_PLAYLIST) if p.exists()]
    if not playlist:
        raise FileNotFoundError("No valid .mid files found for playback.")

    print("Pre-planning physical trajectories & nominal rehearsals...", flush=True)
    prepared = []
    for mp in playlist:
        if args.max_seconds is not None:
            if mp.suffix.lower() not in (".mxl", ".musicxml", ".xml") or args.max_seconds <= 0:
                parser.error("--max-seconds requires MusicXML and a positive duration")
            sc, _ = load_musicxml_score(mp, prep_time_s=EVAL_CONFIG.prep_time_s, max_seconds=args.max_seconds)
        else:
            sc, _ = load_midi_score(mp, prep_time_s=EVAL_CONFIG.prep_time_s, strict=True)
        pl = pianist_policy.plan(sc)
        dur = max([*(n.end_s for n in sc.notes), *(p.time_s for p in sc.pedals), 1.0]) + 0.8
        prepared.append((mp.stem, sc, pl, dur))
        print(f"  Ready: {mp.stem} ({len(sc.notes)} notes, {dur:.1f}s)", flush=True)

    session = PianoSession(prepared, once=args.once)
    cmd_queue: queue.Queue[str] = queue.Queue()
    control_bar = _ControlBarClient(cmd_queue)

    def _on_key(keycode: int) -> None:
        if keycode == 32:  # Space
            cmd_queue.put("toggle_play")
        elif keycode in (82, 114):  # R / r
            cmd_queue.put("replay")
        elif keycode in (78, 110):  # N / n
            cmd_queue.put("next")
        elif keycode in (79, 111):  # O / o
            cmd_queue.put("toggle_orbit")

    try:
        with mujoco.viewer.launch_passive(
            session.model,
            session.display,
            key_callback=_on_key,
            show_left_ui=True,
            show_right_ui=True,
        ) as viewer:
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            xs = [
                KEY_INFO[MIDI_TO_KEY[n.pitch]][1]
                for _, score, _, _ in prepared
                for n in score.notes
                if n.pitch in MIDI_TO_KEY
            ]
            center = (min(xs) + max(xs)) / 2 if xs else -0.08
            span = max(xs) - min(xs) if xs else 0.0
            viewer.cam.lookat[:] = session.hand_center_target()
            viewer.cam.distance = max(0.72, 0.68 + (span - 0.48) * 0.52)
            viewer.cam.azimuth = -123.0
            viewer.cam.elevation = -48.5

            viewer.sync()
            control_bar.start()
            control_bar.send_state(session.ui_state())
            last_ui_push = time.perf_counter()
            last_cam_t = last_ui_push

            print(
                f"\nLive 3D Bimanual Showcase ready! Audio: {'ON' if session.audio_ok else 'OFF'} "
                f"(click Play in the control bar or press Space to start)",
                flush=True,
            )

            while viewer.is_running():
                state_changed = False
                while True:
                    try:
                        cmd = cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    if cmd == "toggle_play":
                        session.toggle_play()
                        state_changed = True
                    elif cmd == "replay":
                        session.replay()
                        state_changed = True
                    elif cmd == "next":
                        session.next_piece()
                        state_changed = True
                    elif cmd == "toggle_orbit":
                        session.toggle_orbit()
                        state_changed = True
                    elif cmd == "close":
                        viewer.close()
                        break

                if not viewer.is_running():
                    break

                prev_state = session.state
                updated = session.advance()
                if session.state != prev_state:
                    state_changed = True

                now = time.perf_counter()
                elapsed = min(0.1, now - last_cam_t)
                last_cam_t = now
                with viewer.lock():
                    cam_moved = session.advance_camera(viewer.cam, elapsed)

                if updated or state_changed or cam_moved:
                    viewer.sync()

                if state_changed or now - last_ui_push >= 0.1:
                    control_bar.send_state(session.ui_state())
                    last_ui_push = now

                if session.state != "playing":
                    time.sleep(0.02)
                elif not updated:
                    time.sleep(0.002)
    finally:
        control_bar.close()
        session.synth.stop()


if __name__ == "__main__":
    main()
