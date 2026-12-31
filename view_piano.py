"""Live Bimanual 3D MuJoCo + Real-Time Physical Contact Audio Showcase (`view_piano.py`).

Opens a persistent 3D MuJoCo viewer with 44.1 kHz contact-triggered piano audio,
playing a continuous showcase (or any `--midi` files passed on the command line)
using the frozen bimanual heuristic policy (`src/pianist_policy.py`):
  1. Bimanual Two-Hand Accompaniment + Melody (`11_bimanual_accompaniment.mid`)
  2. Beethoven — Für Elise (`blind_01_fur_elise.mid`)
  3. Sustain Pedal Damper Etude (`12_sustain_pedal_etude.mid`)
  4. Beethoven — Ode to Joy (`09_ode_to_joy.mid`)

Controls in 3D Window:
  - Left-drag: orbit | Right-drag: pan | Scroll: zoom
  - '[' / ']': switch cameras (Free / full_piano / overview / hand_closeup / top_view)
  - Space: pause / resume | Close window to stop
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import time
from pathlib import Path


def _ensure_mjpython_on_macos() -> None:
    if platform.system() != "Darwin":
        return
    if os.environ.get("MJPYTHON_BIN"):
        return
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
from eval import _reset_to_frozen_initial_state  # noqa: E402
from midi_io import load_midi_score  # noqa: E402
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

DEFAULT_PLAYLIST = (
    ROOT / "benchmarks" / "dev" / "11_bimanual_accompaniment.mid",
    ROOT / "benchmarks" / "blind_test" / "blind_01_fur_elise.mid",
    ROOT / "benchmarks" / "dev" / "12_sustain_pedal_etude.mid",
    ROOT / "benchmarks" / "dev" / "09_ode_to_joy.mid",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midis", nargs="*", type=Path, help="Optional .mid files to play (defaults to showcase playlist)")
    parser.add_argument("--once", action="store_true", help="Exit after playing the playlist once instead of looping")
    args = parser.parse_args()

    playlist = [p for p in (args.midis or DEFAULT_PLAYLIST) if p.exists()]
    if not playlist:
        raise FileNotFoundError("No valid .mid files found for playback.")

    print("Pre-planning physical trajectories & nominal rehearsals...", flush=True)
    prepared = []
    for mp in playlist:
        sc, _ = load_midi_score(mp, prep_time_s=EVAL_CONFIG.prep_time_s, strict=True)
        pl = pianist_policy.plan(sc)
        dur = max([*(n.end_s for n in sc.notes), *(p.time_s for p in sc.pedals), 1.0]) + 0.8
        prepared.append((mp.stem, sc, pl, dur))
        print(f"  Ready: {mp.stem} ({len(sc.notes)} notes, {dur:.1f}s)", flush=True)

    model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
    apply_unitree_dex5s_appearance(model)
    hide_piano_housing(model)
    data = mujoco.MjData(model)
    stribeck = StribeckFriction(model, mode="stribeck")

    key_gid = {}
    for k in ALL_KEYS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{k}")
        key_gid[k] = gid
        model.geom_matid[gid] = -1
        model.geom_rgba[gid] = BLACK_RGBA if KEY_INFO[k][2] else WHITE_RGBA

    wrist_names = ("wrist_x", "wrist_y", "wrist_z")
    left_wrist_names = ("left_wrist_x", "left_wrist_y", "left_wrist_z")
    pedal_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "sustain_pedal")
    pedal_qadr = int(model.jnt_qposadr[pedal_jid])
    pedal_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_sustain_pedal")

    wrist_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in wrist_names]
    wrist_vadr = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in wrist_names]
    hand_qadr = {n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}
    hand_vadr = {n: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}
    left_wrist_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in left_wrist_names]
    left_wrist_vadr = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in left_wrist_names]
    left_hand_qadr = {n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES}
    left_hand_vadr = {n: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES}

    all_ctrl = [*wrist_names, *HAND_JOINT_NAMES, *left_wrist_names, *LEFT_HAND_JOINT_NAMES]
    act_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in all_ctrl}
    act_limits = {n: tuple(float(x) for x in model.actuator_ctrlrange[aid]) for n, aid in act_ids.items()}

    synth = PianoSynth(master_gain=0.30)
    audio_ok = synth.start()
    print(f"\nLive 3D Bimanual Showcase started! Audio: {'ON' if audio_ok else 'OFF'}", flush=True)

    substeps = max(1, int(round(EVAL_CONFIG.control_dt / float(model.opt.timestep))))

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [-0.08, 0.068, 0.021]
            viewer.cam.distance = 0.72
            viewer.cam.azimuth = -123.0
            viewer.cam.elevation = -48.5

            idx_piece = 0
            while viewer.is_running():
                title, sc, plan_obj, dur = prepared[idx_piece]
                print(f"Now Playing: {title} ({len(sc.notes)} notes)", flush=True)

                _reset_to_frozen_initial_state(model, data, EVAL_CONFIG)
                stribeck.apply_initial(model)
                plan_obj.reset_runtime_state()
                synth.set_sustain(False)
                for k in ALL_KEYS:
                    model.geom_rgba[key_gid[k]] = BLACK_RGBA if KEY_INFO[k][2] else WHITE_RGBA

                monitor = PhysicalPianoMonitor(model, keys=ALL_KEYS)
                key_qadr_arr = np.array([monitor.key_qadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)], dtype=np.int32)
                key_vadr_arr = np.array([monitor.key_vadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)], dtype=np.int32)

                def _on_live_ev(ev: PhysicalKeyEvent) -> None:
                    is_b = KEY_INFO[ev.key][2]
                    if ev.event == "on":
                        synth.note_on(ev.midi, max(0.25, ev.unit_velocity))
                        model.geom_rgba[key_gid[ev.key]] = ACTIVE_BLACK_RGBA if is_b else ACTIVE_WHITE_RGBA
                    else:
                        synth.note_off(ev.midi)
                        model.geom_rgba[key_gid[ev.key]] = BLACK_RGBA if is_b else WHITE_RGBA

                total_ticks = int(math.ceil(dur / EVAL_CONFIG.control_dt))
                next_wall = time.perf_counter()

                for _ in range(total_ticks):
                    if not viewer.is_running():
                        break

                    kq = data.qpos[key_qadr_arr].copy()
                    kv = data.qvel[key_vadr_arr].copy()
                    kq.flags.writeable = False
                    kv.flags.writeable = False
                    obs = Observation(
                        t=float(data.time),
                        wrist_qpos=(float(data.qpos[wrist_qadr[0]]), float(data.qpos[wrist_qadr[1]]), float(data.qpos[wrist_qadr[2]])),
                        wrist_qvel=(float(data.qvel[wrist_vadr[0]]), float(data.qvel[wrist_vadr[1]]), float(data.qvel[wrist_vadr[2]])),
                        hand_qpos={jn: float(data.qpos[adr]) for jn, adr in hand_qadr.items()},
                        hand_qvel={jn: float(data.qvel[adr]) for jn, adr in hand_vadr.items()},
                        key_qpos=kq,
                        key_qvel=kv,
                        key_contacts=monitor.current_key_contacts,
                        pedal_pos=float(data.qpos[pedal_qadr]) / PEDAL_MAX_RAD,
                        left_wrist_qpos=(float(data.qpos[left_wrist_qadr[0]]), float(data.qpos[left_wrist_qadr[1]]), float(data.qpos[left_wrist_qadr[2]])),
                        left_wrist_qvel=(float(data.qvel[left_wrist_vadr[0]]), float(data.qvel[left_wrist_vadr[1]]), float(data.qvel[left_wrist_vadr[2]])),
                        left_hand_qpos={jn: float(data.qpos[adr]) for jn, adr in left_hand_qadr.items()},
                        left_hand_qvel={jn: float(data.qvel[adr]) for jn, adr in left_hand_vadr.items()},
                    )

                    targets: Targets = pianist_policy.step(plan_obj, float(data.time), obs)
                    for i_w, wn in enumerate(wrist_names):
                        lo, hi = act_limits[wn]
                        data.ctrl[act_ids[wn]] = max(lo, min(hi, float(targets.wrist[i_w])))
                    for jn in HAND_JOINT_NAMES:
                        lo, hi = act_limits[jn]
                        data.ctrl[act_ids[jn]] = max(lo, min(hi, float(targets.joints.get(jn, FROZEN_IDLE_JOINTS[jn]))))

                    lw_t = targets.left_wrist if targets.left_wrist is not None else EVAL_CONFIG.initial_left_wrist
                    for i_w, wn in enumerate(left_wrist_names):
                        lo, hi = act_limits[wn]
                        data.ctrl[act_ids[wn]] = max(lo, min(hi, float(lw_t[i_w])))
                    lj_t = targets.left_joints if targets.left_joints is not None else FROZEN_LEFT_IDLE_JOINTS
                    for jn in LEFT_HAND_JOINT_NAMES:
                        lo, hi = act_limits[jn]
                        data.ctrl[act_ids[jn]] = max(lo, min(hi, float(lj_t.get(jn, FROZEN_LEFT_IDLE_JOINTS[jn]))))
                    data.ctrl[pedal_aid] = max(0.0, min(1.0, float(targets.pedal))) * PEDAL_MAX_RAD

                    for _ in range(substeps):
                        stribeck.step_update(model, data)
                        mujoco.mj_step(model, data)
                        prev_d = monitor.damper_engaged
                        monitor.observe_substep(data, on_event=_on_live_ev)
                        if monitor.damper_engaged != prev_d:
                            synth.set_sustain(monitor.damper_engaged)

                    viewer.sync()
                    next_wall += EVAL_CONFIG.control_dt
                    sleep_s = next_wall - time.perf_counter()
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    else:
                        next_wall = time.perf_counter()

                idx_piece += 1
                if idx_piece >= len(prepared):
                    if args.once:
                        break
                    idx_piece = 0
    finally:
        synth.stop()


if __name__ == "__main__":
    main()
