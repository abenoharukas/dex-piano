"""Offline HD `.mp4` Video Exporter with Expanded `Control` Panel + Orbit Camera + Physical Audio.

Renders a 1600x900 @ 50 fps video:
  - Left (1220x900): 3D MuJoCo bimanual Dex5-S piano view with slow 360° camera orbit
    around the smoothed midpoint of both hands (matching `view_piano.py` & `baoding_panel.py`).
  - Right (380x900): Expanded MuJoCo-style `CONTROL` panel displaying ALL 51 live
    actuator commands (`data.ctrl`) as sliders + exact numeric values.
  - Audio: Sample-accurate 44.1 kHz stereo piano audio synthesized strictly from
    physical key & sustain pedal events, muxed via `ffmpeg`.

Usage:
  uv run python scripts/render_control_video.py --midi logs/la_campanella_sheet.mxl --max-seconds 20 --out logs/piano_control_orbit.mp4
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from eval import _reset_to_frozen_initial_state, load_policy_module  # noqa: E402
from midi_io import load_midi_score, load_musicxml_score  # noqa: E402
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
from scripts.render_video import (  # noqa: E402
    ACTIVE_BLACK_RGBA,
    ACTIVE_WHITE_RGBA,
    BLACK_RGBA,
    FRONT_OBLIQUE_AZIMUTH_DEG,
    FRONT_OBLIQUE_ELEVATION_DEG,
    FRONT_OBLIQUE_FOVY_DEG,
    WHITE_RGBA,
    _synthesize_offline_wav,
)
from visual_style import apply_unitree_dex5s_appearance, hide_piano_housing  # noqa: E402

ORBIT_SECONDS = 90.0

WIDTH = 1920
HEIGHT = 1080
PANEL_W = 440
VIEW_W = WIDTH - PANEL_W

BG = (0.065, 0.085, 0.12)
SECTION_BG = (0.10, 0.13, 0.18)
TRACK_BG = (0.16, 0.20, 0.27)
MINT = (0.35, 0.89, 0.74)
AMBER = (1.00, 0.72, 0.20)
BLUE = (0.30, 0.68, 0.98)
INK = (0.91, 0.94, 0.98)
DIM = (0.61, 0.70, 0.80)


def _short_act_name(raw: str) -> str:
    s = raw.removeprefix("act_")
    s = s.replace("right_", "R_").replace("left_", "L_")
    s = s.replace("-finger", "").replace("_joint", "")
    return s


def _draw_control_panel(
    ctx: mujoco.MjrContext,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    act_names: list[str],
    note_ons: int,
    damper_engaged: bool,
    cam_azimuth: float,
    orbit_on: bool,
) -> None:
    """Render expanded right-side `CONTROL` panel with all 51 live actuator commands."""
    x0 = VIEW_W

    def rect_px(x: int, y_top: int, w: int, h: int, color: tuple[float, float, float]) -> None:
        r = mujoco.MjrRect(x, HEIGHT - (y_top + h), max(1, w), max(1, h))
        mujoco.mjr_rectangle(r, *color, 1.0)

    def label_px(
        x: int,
        y_top: int,
        w: int,
        h: int,
        text: str,
        bg: tuple[float, float, float],
        fg: tuple[float, float, float],
        font=mujoco.mjtFont.mjFONT_NORMAL,
    ) -> None:
        r = mujoco.MjrRect(x, HEIGHT - (y_top + h), max(1, w), max(1, h))
        mujoco.mjr_label(r, font, text, *bg, 1.0, *fg, ctx)

    def text_px(
        x: int,
        y_top: int,
        text: str,
        fg: tuple[float, float, float],
        font=mujoco.mjtFont.mjFONT_NORMAL,
    ) -> None:
        # mjr_text expects normalized [0..1] coordinates inside the full viewport
        nx = x / WIDTH
        ny = 1.0 - (y_top + 12) / HEIGHT
        mujoco.mjr_text(font, text, ctx, nx, ny, *fg)

    # Panel background & divider
    rect_px(x0, 0, PANEL_W, HEIGHT, BG)
    rect_px(x0, 0, 2, HEIGHT, (0.20, 0.26, 0.34))

    # Header
    label_px(x0 + 8, 8, PANEL_W - 16, 28, "CONTROL   (51 Actuators Live)", SECTION_BG, MINT)
    orbit_tag = f"Orbit {cam_azimuth:5.1f} deg" if orbit_on else "Orbit OFF"
    pedal_tag = "Sustain ON" if damper_engaged else "Sustain OFF"
    label_px(
        x0 + 8,
        38,
        PANEL_W - 16,
        22,
        f"t={data.time:5.2f}s  |  Notes:{note_ons:3d}  |  {pedal_tag}  |  {orbit_tag}",
        BG,
        DIM,
    )

    # Group rows cleanly so all 51 actuators fit vertically with crisp text
    nu = model.nu
    y_start = 66
    usable_h = HEIGHT - y_start - 14
    row_h = max(16, min(20, usable_h // max(1, nu)))

    for i in range(nu):
        y = y_start + i * row_h
        name = act_names[i]
        val = float(data.ctrl[i])
        lo, hi = float(model.actuator_ctrlrange[i, 0]), float(model.actuator_ctrlrange[i, 1])
        span = max(1e-6, hi - lo)
        frac = max(0.0, min(1.0, (val - lo) / span))

        # Section color coding: right hand (mint), left hand (blue), pedal (amber)
        if name == "sustain_pedal":
            bar_color = AMBER
        elif name.startswith("L_"):
            bar_color = BLUE
        else:
            bar_color = MINT

        # Subtle alternating row tint for readability
        row_bg = (0.08, 0.10, 0.14) if i % 2 == 1 else BG
        if i % 2 == 1:
            rect_px(x0 + 4, y, PANEL_W - 8, row_h, row_bg)

        # Left label
        label_px(x0 + 8, y, 156, row_h, name, row_bg, INK)

        # Slider track + active fill + marker
        tx = x0 + 168
        tw = 194
        ty = y + 5
        th = max(8, row_h - 10)
        rect_px(tx, ty, tw, th, TRACK_BG)
        fill_w = max(2, int(round(tw * frac)))
        rect_px(tx, ty, fill_w, th, bar_color)
        mx = tx + max(0, min(tw - 3, fill_w - 1))
        rect_px(mx, ty - 1, 3, th + 2, INK)

        # Numeric readout
        label_px(x0 + 368, y, 64, row_h, f"{val:+5.2f}", row_bg, INK)


def render_control_video(
    midi_path: Path,
    out_mp4: Path,
    policy_path: Path = ROOT / "src" / "pianist_policy.py",
    max_seconds: float | None = 20.0,
    orbit: bool = True,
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
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    model.vis.global_.fovy = FRONT_OBLIQUE_FOVY_DEG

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

    right_palm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")
    left_palm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_palm_link")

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

    key_qadr_arr = np.array([monitor.key_qadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)], dtype=np.int32)
    key_vadr_arr = np.array([monitor.key_vadr[MIDI_TO_KEY[m]] for m in range(MIDI_MIN, MIDI_MAX + 1)], dtype=np.int32)

    all_ctrl = [*wrist_names, *HAND_JOINT_NAMES, *left_wrist_names, *LEFT_HAND_JOINT_NAMES]
    act_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in all_ctrl}
    act_limits = {n: tuple(float(x) for x in model.actuator_ctrlrange[aid]) for n, aid in act_ids.items()}
    act_names = [_short_act_name(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)) for i in range(model.nu)]

    last_end_s = max([*(n.end_s for n in score.notes), *(p.time_s for p in score.pedals), 1.0]) + EVAL_CONFIG.tail_time_s
    if max_seconds is not None:
        last_end_s = min(last_end_s, max_seconds + EVAL_CONFIG.prep_time_s + EVAL_CONFIG.tail_time_s)
    fps = int(round(EVAL_CONFIG.control_hz))
    dt = EVAL_CONFIG.control_dt
    substeps = max(1, int(round(dt / float(model.opt.timestep))))
    total_ticks = int(math.ceil(last_end_s / dt))

    note_ons = 0

    def _on_key_ev(ev: PhysicalKeyEvent) -> None:
        nonlocal note_ons
        is_b = KEY_INFO[ev.key][2]
        if ev.event == "on":
            note_ons += 1
            model.geom_rgba[key_gid[ev.key]] = ACTIVE_BLACK_RGBA if is_b else ACTIVE_WHITE_RGBA
        else:
            model.geom_rgba[key_gid[ev.key]] = BLACK_RGBA if is_b else WHITE_RGBA

    mujoco.mj_forward(model, data)

    def _hand_center() -> np.ndarray:
        rp = data.xpos[right_palm_bid]
        lp = data.xpos[left_palm_bid]
        mid = 0.5 * (rp + lp)
        return np.array([mid[0], mid[1] + 0.14, mid[2] - 0.05], dtype=np.float64)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = FRONT_OBLIQUE_AZIMUTH_DEG
    cam.elevation = FRONT_OBLIQUE_ELEVATION_DEG
    cam.distance = 0.80
    cam.lookat[:] = _hand_center()

    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True

    gl_ctx = mujoco.GLContext(WIDTH, HEIGHT)
    gl_ctx.make_current()
    mjr_ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
    scene = mujoco.MjvScene(model, maxgeom=2000)
    rgb = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    view_rect = mujoco.MjrRect(0, 0, VIEW_W, HEIGHT)
    full_rect = mujoco.MjrRect(0, 0, WIDTH, HEIGHT)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        raw_vid = Path(td) / "video_only.mp4"
        wav_file = Path(td) / "physical_audio.wav"

        ff_video_cmd = [
            ffmpeg_bin, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{WIDTH}x{HEIGHT}",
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
                    pedal_pos=float(data.qpos[pedal_qadr]) / PEDAL_MAX_RAD,
                    left_wrist_qpos=(float(data.qpos[left_wrist_qadr[0]]), float(data.qpos[left_wrist_qadr[1]]), float(data.qpos[left_wrist_qadr[2]])),
                    left_wrist_qvel=(float(data.qvel[left_wrist_vadr[0]]), float(data.qvel[left_wrist_vadr[1]]), float(data.qvel[left_wrist_vadr[2]])),
                    left_hand_qpos={jn: float(data.qpos[adr]) for jn, adr in left_hand_qadr.items()},
                    left_hand_qvel={jn: float(data.qvel[adr]) for jn, adr in left_hand_vadr.items()},
                )

                targets: Targets = policy_mod.step(plan_obj, float(data.time), obs)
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
                    monitor.observe_substep(data, on_event=_on_key_ev)

                if orbit:
                    target = _hand_center()
                    alpha = min(1.0, dt * 1.5)
                    cam.lookat[:] = (1.0 - alpha) * cam.lookat + alpha * target
                    cam.azimuth = (cam.azimuth + dt * 360.0 / ORBIT_SECONDS) % 360.0

                mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, mjr_ctx)
                mujoco.mjr_render(view_rect, scene, mjr_ctx)
                _draw_control_panel(
                    mjr_ctx,
                    model,
                    data,
                    act_names,
                    note_ons,
                    monitor.damper_engaged,
                    cam.azimuth % 360.0,
                    orbit,
                )
                mujoco.mjr_readPixels(rgb, None, full_rect, mjr_ctx)
                proc.stdin.write(np.flipud(rgb).tobytes())
        finally:
            proc.stdin.close()
            proc.wait()
            mjr_ctx.free()
            gl_ctx.free()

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

    size_kb = out_mp4.stat().st_size / 1024
    print(
        f"Exported {out_mp4} ({size_kb:.1f} KB | {total_ticks} frames @ {fps} fps | "
        f"{note_ons} physical Note-Ons | {len(monitor.pedal_events)} damper events | orbit={'ON' if orbit else 'OFF'})",
        flush=True,
    )
    return {
        "out_mp4": str(out_mp4),
        "bytes": out_mp4.stat().st_size,
        "frames": total_ticks,
        "physical_note_ons": note_ons,
        "damper_events": len(monitor.pedal_events),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midi", type=Path, default=ROOT / "logs" / "la_campanella_sheet.mxl")
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / "la_campanella_control_orbit.mp4")
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--no-orbit", action="store_true")
    args = parser.parse_args()

    render_control_video(
        midi_path=args.midi,
        out_mp4=args.out,
        max_seconds=args.max_seconds,
        orbit=not args.no_orbit,
    )


if __name__ == "__main__":
    main()
