"""Live 3D MuJoCo + real-time contact-triggered audio performance of Jingle Bells!

Run directly on macOS/Linux:
  .venv/bin/python view_jingle_bells.py

Every piano note you hear is triggered strictly by physical silicone-finger-pad
collision pressing a hinged MuJoCo piano key past its actuation threshold.

Controls:
  - Left-drag: orbit | Right-drag: pan | Scroll: zoom
  - '[' / ']': switch cameras (Free / overview / front_keys / side_closeup / top_view)
  - Space: pause / resume
"""

from __future__ import annotations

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
    if existing:
        parts.extend(existing.split(":"))
    else:
        parts.extend(["/usr/local/lib", "/usr/lib"])
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(parts)

    os.execv(str(mjpython_bin), [str(mjpython_bin), *sys.argv])


_ensure_mjpython_on_macos()

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from jingle_bells import (  # noqa: E402
    ALL_KEYS,
    CONTROL_DT,
    IDLE_JOINTS,
    KEY_INFO,
    PRESS_ANGLE_RAD,
    RELEASE_ANGLE_RAD,
    SCENE_88_PATH,
    HeuristicPianistPolicy,
    build_jingle_bells_score,
    init_piano88_state,
)
from piano_audio import PianoSynth  # noqa: E402
from physics import StribeckFriction  # noqa: E402
from visual_style import apply_unitree_dex5s_appearance  # noqa: E402

WHITE_RGBA = (0.96, 0.95, 0.92, 1.0)
BLACK_RGBA = (0.11, 0.11, 0.13, 1.0)
ACTIVE_WHITE_RGBA = (1.00, 0.72, 0.20, 1.0)
ACTIVE_BLACK_RGBA = (0.95, 0.50, 0.12, 1.0)


def main():
    bpm = 112.0
    score = build_jingle_bells_score(bpm=bpm, lead_in_s=0.9)
    policy = HeuristicPianistPolicy(score)
    song_total_s = score[-1].start_s + score[-1].duration_s + 2.2

    model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
    apply_unitree_dex5s_appearance(model)
    data = mujoco.MjData(model)
    stribeck = StribeckFriction(model)
    init_piano88_state(model, data, score)

    key_qadr = {k: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{k}")]) for k in ALL_KEYS}
    key_vadr = {k: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{k}")]) for k in ALL_KEYS}
    key_gid = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{k}") for k in ALL_KEYS}
    key_pressed = {k: False for k in ALL_KEYS}

    # Allow per-geom color glow on key press by detaching key geoms from shared material
    for k in ALL_KEYS:
        gid = key_gid[k]
        model.geom_matid[gid] = -1
        model.geom_rgba[gid] = BLACK_RGBA if KEY_INFO[k][2] else WHITE_RGBA

    act_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{name}")
        for name in ("wrist_x", "wrist_y", "wrist_z", *IDLE_JOINTS.keys())
    }

    synth = PianoSynth(master_gain=0.30)
    audio_ok = synth.start()
    print(f"Jingle Bells live on 88-key grand piano! Audio: {'ON (sounddevice)' if audio_ok else 'OFF'} | 51 notes @ {bpm:.0f} BPM")

    sim_dt = float(model.opt.timestep)
    substeps = max(1, int(round(CONTROL_DT / sim_dt)))

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False

            # Wide pianist view so the full 88-key grand piano is clearly visible while the hand plays in the center.
            # Press '[' / ']' to switch cameras: full_piano / overview / hand_closeup / top_view.
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.06, 0.05, 0.04]
            viewer.cam.distance = 0.92
            viewer.cam.azimuth = 108.0
            viewer.cam.elevation = -30.0

            song_t = 0.0
            next_wall = time.perf_counter()

            while viewer.is_running():
                # Loop smoothly after song finishes
                if song_t >= song_total_s:
                    song_t = 0.0

                (wx, wy, wz), jtargets = policy.compute_targets(song_t)
                data.ctrl[act_ids["wrist_x"]] = wx
                data.ctrl[act_ids["wrist_y"]] = wy
                data.ctrl[act_ids["wrist_z"]] = wz
                for jn, val in jtargets.items():
                    data.ctrl[act_ids[jn]] = val

                for _ in range(substeps):
                    stribeck.step_update(model, data)
                    mujoco.mj_step(model, data)
                    for k in ALL_KEYS:
                        q = float(data.qpos[key_qadr[k]])
                        qd = float(data.qvel[key_vadr[k]])
                        midi, _, is_black = KEY_INFO[k]
                        if not key_pressed[k] and q >= PRESS_ANGLE_RAD:
                            key_pressed[k] = True
                            vel = max(0.30, min(1.0, qd / 1.1))
                            synth.note_on(midi, vel)
                            model.geom_rgba[key_gid[k]] = ACTIVE_BLACK_RGBA if is_black else ACTIVE_WHITE_RGBA
                        elif key_pressed[k] and q <= RELEASE_ANGLE_RAD:
                            key_pressed[k] = False
                            synth.note_off(midi)
                            model.geom_rgba[key_gid[k]] = BLACK_RGBA if is_black else WHITE_RGBA

                song_t += CONTROL_DT
                viewer.sync()

                next_wall += CONTROL_DT
                sleep_s = next_wall - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                else:
                    next_wall = time.perf_counter()
    finally:
        synth.stop()


if __name__ == "__main__":
    main()
