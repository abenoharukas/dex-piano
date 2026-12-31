"""Offline HD `.mp4` Video + Synchronized Physical Contact Audio Exporter (`scripts/render_video.py`).

Renders a 1280x720 @ 50 fps MuJoCo piano performance video using the front-oblique
over-fallboard close-up camera (`azimuth=-123.0, elevation=-48.5`, viewing all 10
fingers and glowing keys unobscured from the front) and muxes sample-accurate 44.1 kHz
stereo audio synthesized strictly from physical key & damper pedal events via `ffmpeg`.

Supports both standard MIDI (`.mid`) and two-staff MusicXML sheet music (`.mxl`/`.musicxml`).

Usage:
  uv run python scripts/render_video.py --midi logs/la_campanella_sheet.mxl --max-seconds 40 --out logs/la_campanella_front_40s.mp4
  make render MIDI=benchmarks/dev/11_bimanual_accompaniment.mid OUT=logs/bimanual_demo.mp4
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eval import _reset_to_frozen_initial_state, load_policy_module  # noqa: E402
from midi_io import load_midi_score, load_musicxml_score  # noqa: E402
from piano_audio import SAMPLE_RATE, PianoSynth  # noqa: E402
from physics import (  # noqa: E402
    ALL_KEYS,
    KEY_INFO,
    LEFT_ORIGIN_X_M,
    MIDI_MAX,
    MIDI_MIN,
    MIDI_TO_KEY,
    PEDAL_MAX_RAD,
    PhysicalKeyEvent,
    PhysicalPedalEvent,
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

# Canonical front-oblique over-fallboard camera matching user reference framing
FRONT_OBLIQUE_AZIMUTH_DEG = -123.0
FRONT_OBLIQUE_ELEVATION_DEG = -48.5
FRONT_OBLIQUE_FOVY_DEG = 40.0


def _build_front_oblique_camera(active_pitches: list[int]) -> tuple[mujoco.MjvCamera, float]:
    """Construct stationary `MjvCamera` at the exact `-123 deg / -48.5 deg` reference angle,
    centered on the piece's active two-hand keyboard register so both hands stay in frame."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = FRONT_OBLIQUE_AZIMUTH_DEG
    cam.elevation = FRONT_OBLIQUE_ELEVATION_DEG

    if active_pitches:
        xs = [KEY_INFO[MIDI_TO_KEY[p]][1] for p in active_pitches if MIDI_MIN <= p <= MIDI_MAX]
        x_lo = min(xs) if xs else LEFT_ORIGIN_X_M
        x_hi = max(xs) if xs else 0.15
        span = max(0.35, x_hi - x_lo)
        look_x = float(np.clip(0.5 * (x_lo + x_hi) - 0.015, -0.20, 0.24))
        dist = float(np.clip(0.68 + max(0.0, span - 0.48) * 0.42, 0.70, 0.84))
    else:
        look_x = -0.08
        dist = 0.72

    cam.distance = dist
    cam.lookat[:] = [look_x, 0.068, 0.021]
    return cam, FRONT_OBLIQUE_FOVY_DEG


def _synthesize_offline_wav(
    wav_path: Path,
    duration_s: float,
    key_events: list[PhysicalKeyEvent],
    pedal_events: list[PhysicalPedalEvent],
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Render sample-accurate 16-bit stereo WAV driven solely by physical key & damper events."""
    synth = PianoSynth(sample_rate=sample_rate, master_gain=0.30)
    total_samples = int(math.ceil(duration_s * sample_rate))

    timeline: list[tuple[int, str, object]] = []
    for ev in key_events:
        s_idx = max(0, min(total_samples, int(round(ev.time_s * sample_rate))))
        timeline.append((s_idx, "key", ev))
    for pev in pedal_events:
        s_idx = max(0, min(total_samples, int(round(pev.time_s * sample_rate))))
        timeline.append((s_idx, "pedal", pev))
    timeline.sort(key=lambda x: x[0])

    audio = np.zeros((total_samples, 2), dtype=np.float32)
    cur = 0
    ev_ptr = 0
    block = 512

    while cur < total_samples:
        nxt = min(total_samples, cur + block)
        while ev_ptr < len(timeline) and timeline[ev_ptr][0] <= cur:
            _, kind, obj = timeline[ev_ptr]
            if kind == "key":
                kev: PhysicalKeyEvent = obj  # type: ignore[assignment]
                if kev.event == "on":
                    synth.note_on(kev.midi, max(0.25, kev.unit_velocity))
                else:
                    synth.note_off(kev.midi)
            else:
                pev2: PhysicalPedalEvent = obj  # type: ignore[assignment]
                synth.set_sustain(pev2.engaged)
            ev_ptr += 1

        if ev_ptr < len(timeline) and timeline[ev_ptr][0] < nxt:
            nxt = timeline[ev_ptr][0]

        frames = nxt - cur
        if frames > 0:
            synth._callback(audio[cur:nxt], frames, None, None)
            cur = nxt

    pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def render_performance_mp4(
    midi_path: Path,
    out_mp4: Path,
    policy_path: Path = ROOT / "src" / "pianist_policy.py",
    camera: str = "front_oblique",
    pip_corner: str = "bottom_left",
    width: int = 1280,
    height: int = 720,
    max_seconds: float | None = None,
) -> dict[str, object]:
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not Path(ffmpeg_bin).exists():
        raise RuntimeError("ffmpeg binary not found; install ffmpeg to export .mp4 videos.")

    policy_mod, _, _, _ = load_policy_module(policy_path)
    if midi_path.suffix.lower() in (".mxl", ".musicxml", ".xml"):
        score, _ = load_musicxml_score(midi_path, prep_time_s=EVAL_CONFIG.prep_time_s, max_seconds=max_seconds)
    else:
        score, _ = load_midi_score(midi_path, prep_time_s=EVAL_CONFIG.prep_time_s, strict=True)

    model = mujoco.MjModel.from_xml_path(str(SCENE_88_PATH))
    apply_unitree_dex5s_appearance(model)
    hide_piano_housing(model)
    data = mujoco.MjData(model)
    stribeck = StribeckFriction(model, mode="stribeck")
    _reset_to_frozen_initial_state(model, data, EVAL_CONFIG)

    key_gid = {}
    for k in ALL_KEYS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{k}")
        key_gid[k] = gid
        model.geom_matid[gid] = -1
        model.geom_rgba[gid] = BLACK_RGBA if KEY_INFO[k][2] else WHITE_RGBA

    monitor = PhysicalPianoMonitor(model, keys=ALL_KEYS)
    plan_obj = policy_mod.plan(score)

    wrist_names = ("wrist_x", "wrist_y", "wrist_z")
    left_wrist_names = ("left_wrist_x", "left_wrist_y", "left_wrist_z")
    has_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_wrist_x") >= 0
    pedal_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "sustain_pedal")
    pedal_qadr = int(model.jnt_qposadr[pedal_jid]) if pedal_jid >= 0 else -1
    pedal_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_sustain_pedal")

    wrist_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in wrist_names]
    wrist_vadr = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in wrist_names]
    hand_qadr = {n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}
    hand_vadr = {n: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in HAND_JOINT_NAMES}
    left_wrist_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in left_wrist_names] if has_left else []
    left_wrist_vadr = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in left_wrist_names] if has_left else []
    left_hand_qadr = {n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES} if has_left else {}
    left_hand_vadr = {n: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEFT_HAND_JOINT_NAMES} if has_left else {}

    key_qadr_arr = np.array([monitor.key_qadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)], dtype=np.int32)
    key_vadr_arr = np.array([monitor.key_vadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)], dtype=np.int32)

    all_ctrl = [*wrist_names, *HAND_JOINT_NAMES, *([*left_wrist_names, *LEFT_HAND_JOINT_NAMES] if has_left else [])]
    act_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in all_ctrl}
    act_limits = {n: tuple(float(x) for x in model.actuator_ctrlrange[aid]) for n, aid in act_ids.items() if aid >= 0}

    last_end_s = max(
        [*(n.end_s for n in score.notes), *(p.time_s for p in score.pedals), 1.0]
    ) + EVAL_CONFIG.tail_time_s
    if max_seconds is not None:
        last_end_s = min(last_end_s, max_seconds + EVAL_CONFIG.prep_time_s + EVAL_CONFIG.tail_time_s)
    fps = int(round(EVAL_CONFIG.control_hz))
    substeps = max(1, int(round(EVAL_CONFIG.control_dt / float(model.opt.timestep))))
    total_ticks = int(math.ceil(last_end_s / EVAL_CONFIG.control_dt))

    def _on_key_color(ev: PhysicalKeyEvent) -> None:
        is_b = KEY_INFO[ev.key][2]
        if ev.event == "on":
            model.geom_rgba[key_gid[ev.key]] = ACTIVE_BLACK_RGBA if is_b else ACTIVE_WHITE_RGBA
        else:
            model.geom_rgba[key_gid[ev.key]] = BLACK_RGBA if is_b else WHITE_RGBA

    active_pitches = [n.pitch for n in score.notes if n.start_s <= last_end_s]
    front_cam_obj: mujoco.MjvCamera | None = None
    if camera in ("front_oblique", "pip"):
        front_cam_obj, fovy_deg = _build_front_oblique_camera(active_pitches)
        model.vis.global_.fovy = fovy_deg

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    renderer_main = mujoco.Renderer(model, height=height, width=width)
    pip_w, pip_h = width // 3, height // 3
    renderer_pip = mujoco.Renderer(model, height=pip_h, width=pip_w) if camera == "pip" else None

    main_cam: str | mujoco.MjvCamera = front_cam_obj if front_cam_obj is not None else camera

    with tempfile.TemporaryDirectory() as td:
        raw_vid = Path(td) / "video_only.mp4"
        wav_file = Path(td) / "physical_audio.wav"

        ff_video_cmd = [
            ffmpeg_bin, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "fast",
            "-crf", "19",
            str(raw_vid),
        ]
        proc = subprocess.Popen(ff_video_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None

        try:
            for _ in range(total_ticks):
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
                    pedal_pos=float(data.qpos[pedal_qadr]) / PEDAL_MAX_RAD if pedal_qadr >= 0 else 0.0,
                    left_wrist_qpos=(float(data.qpos[left_wrist_qadr[0]]), float(data.qpos[left_wrist_qadr[1]]), float(data.qpos[left_wrist_qadr[2]])) if has_left else (0.0, 0.0, 0.010),
                    left_wrist_qvel=(float(data.qvel[left_wrist_vadr[0]]), float(data.qvel[left_wrist_vadr[1]]), float(data.qvel[left_wrist_vadr[2]])) if has_left else (0.0, 0.0, 0.0),
                    left_hand_qpos={jn: float(data.qpos[adr]) for jn, adr in left_hand_qadr.items()} if has_left else {},
                    left_hand_qvel={jn: float(data.qvel[adr]) for jn, adr in left_hand_vadr.items()} if has_left else {},
                )

                targets: Targets = policy_mod.step(plan_obj, float(data.time), obs)
                for i_w, wn in enumerate(wrist_names):
                    lo, hi = act_limits[wn]
                    data.ctrl[act_ids[wn]] = max(lo, min(hi, float(targets.wrist[i_w])))
                for jn in HAND_JOINT_NAMES:
                    lo, hi = act_limits[jn]
                    data.ctrl[act_ids[jn]] = max(lo, min(hi, float(targets.joints.get(jn, FROZEN_IDLE_JOINTS[jn]))))
                if has_left:
                    lw_t = targets.left_wrist if targets.left_wrist is not None else EVAL_CONFIG.initial_left_wrist
                    for i_w, wn in enumerate(left_wrist_names):
                        lo, hi = act_limits[wn]
                        data.ctrl[act_ids[wn]] = max(lo, min(hi, float(lw_t[i_w])))
                    lj_t = targets.left_joints if targets.left_joints is not None else FROZEN_LEFT_IDLE_JOINTS
                    for jn in LEFT_HAND_JOINT_NAMES:
                        lo, hi = act_limits[jn]
                        data.ctrl[act_ids[jn]] = max(lo, min(hi, float(lj_t.get(jn, FROZEN_LEFT_IDLE_JOINTS[jn]))))
                if pedal_aid >= 0:
                    data.ctrl[pedal_aid] = max(0.0, min(1.0, float(targets.pedal))) * PEDAL_MAX_RAD

                for _ in range(substeps):
                    stribeck.step_update(model, data)
                    mujoco.mj_step(model, data)
                    monitor.observe_substep(data, on_event=_on_key_color)

                renderer_main.update_scene(data, camera=main_cam)
                frame = renderer_main.render()
                if renderer_pip is not None:
                    frame = frame.copy()
                    renderer_pip.update_scene(data, camera="top_view")
                    inset = renderer_pip.render()
                    margin = 18
                    if pip_corner == "bottom_right":
                        y0, y1 = height - pip_h - margin, height - margin
                        x0, x1 = width - pip_w - margin, width - margin
                    elif pip_corner == "top_left":
                        y0, y1 = margin, margin + pip_h
                        x0, x1 = margin, margin + pip_w
                    elif pip_corner == "top_right":
                        y0, y1 = margin, margin + pip_h
                        x0, x1 = width - pip_w - margin, width - margin
                    else:
                        y0, y1 = height - pip_h - margin, height - margin
                        x0, x1 = margin, margin + pip_w
                    frame[y0 - 2 : y1 + 2, x0 - 2 : x1 + 2] = (210, 170, 75)
                    frame[y0:y1, x0:x1] = inset

                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
            proc.wait()
            renderer_main.close()
            if renderer_pip is not None:
                renderer_pip.close()

        _synthesize_offline_wav(
            wav_path=wav_file,
            duration_s=float(data.time),
            key_events=monitor.events,
            pedal_events=monitor.pedal_events,
        )

        mux_cmd = [
            ffmpeg_bin, "-y",
            "-i", str(raw_vid),
            "-i", str(wav_file),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(out_mp4),
        ]
        subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    on_cnt = sum(1 for e in monitor.events if e.event == "on")
    print(
        f"Exported {out_mp4} ({out_mp4.stat().st_size / 1024:.1f} KB | {total_ticks} frames @ {fps} fps | "
        f"{on_cnt} physical Note-Ons | {len(monitor.pedal_events)} damper events)"
    )
    return {
        "out_mp4": str(out_mp4),
        "bytes": out_mp4.stat().st_size,
        "frames": total_ticks,
        "physical_note_ons": on_cnt,
        "damper_events": len(monitor.pedal_events),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midi", type=Path, default=ROOT / "benchmarks" / "dev" / "11_bimanual_accompaniment.mid")
    parser.add_argument("--policy", type=Path, default=ROOT / "src" / "pianist_policy.py")
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / "performance.mp4")
    parser.add_argument(
        "--camera",
        type=str,
        default="front_oblique",
        choices=("front_oblique", "pip", "full_piano", "overview", "hand_closeup", "top_view"),
    )
    parser.add_argument("--pip-corner", type=str, default="bottom_right", choices=("bottom_left", "bottom_right", "top_left", "top_right"))
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args()

    render_performance_mp4(
        midi_path=args.midi,
        out_mp4=args.out,
        policy_path=args.policy,
        camera=args.camera,
        pip_corner=args.pip_corner,
        max_seconds=args.max_seconds,
    )


if __name__ == "__main__":
    main()
