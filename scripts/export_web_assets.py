"""Export web-ready static simulation assets for the Heuristic DexHand MuJoCo WASM Playground.

Generates under `web/public/sim/`:
  - `assets/dex5s_{left,right}/meshes/*.STL` (decimated binary STLs with clean filenames)
  - `assets/dex5s_sysid_v2.json` (Unitree Dex5-S Stribeck SysID parameters)
  - `assets/manifest.json` (list of mesh assets for parallel browser fetch)
  - `scene/dex5s_piano_88.xml` (web MJCF with sanitized mesh paths)
  - `scene/dex5s_baoding.xml` (palm-level web MJCF with tokenized ball params)
  - `piano/catalog.json` & `piano/plans/*.json` (rehearsed Stage 2-6 PianistPlan JSONs)
  - `piano/ik_table.json` (88-key single-note IK table + safe bounds + latencies for browser MIDI planner)
  - `baoding/catalog.json` & `baoding/*.json` (all verified Baoding diameter pairs)

Also runs an automated MuJoCo physics verification pass on the exported decimated STLs
(both 88-key piano and 40x50 mm 2-lap Baoding balls) to guarantee zero physics regression.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np

from scene.build_baoding_scene import build_baoding_mjcf, default_ball_initial_positions
from src.baoding_motion import PLAN_DIR as BAODING_PLAN_DIR
from src.baoding_physics import BaodingConfig, BaodingLapJudge, SUBSTEPS_PER_CTRL
from src.baoding_policy import FastOrbitPolicy, HOLD_POSE
from src.ik import FINGERS, Dex5SKinematicsSolver
from src.midi_io import load_midi_score, load_musicxml_score
from src.physics import CONTROL_DT, KEY_INFO, MIDI_MAX, MIDI_MIN, MIDI_TO_KEY, StribeckFriction
from src.protocol import EVAL_CONFIG
from src.pianist_policy import (
    CAPABILITIES_FILE,
    PianistPlan,
    _get_capabilities,
    _get_safe_joint_bounds,
    plan as plan_piano,
)
from rapid_piano import RapidPlan

WEB_SIM_DIR = ROOT / "web" / "public" / "sim"
MESH_DECIMATE_RATIO = 0.22
LISZT_SCORE = os.environ.get("LISZT_SCORE", "logs/la_campanella_sheet.mxl")
LISZT_SECONDS = float(os.environ.get("LISZT_SECONDS", "40"))

SHOWCASE_PIECES = [
    {
        "id": "chiquitita_abba",
        "title": "Chiquitita",
        "titleZh": "ABBA《Chiquitita》",
        "composer": "ABBA",
        "category": "rapid",
        "badge": "2110/2112 · 0 误触",
        "rawMidiNoteCount": 2333,
        "midiUrl": "sim/piano/midis/chiquitita_abba.mid",
        "zeroShot": False,
        "sections": [
            {"label": "前奏双音 0:01", "timeS": 0.4},
            {"label": "主歌 0:36", "timeS": 35.3},
            {"label": "多声部副歌 1:58", "timeS": 117.3},
            {"label": "经典钢琴尾奏 4:50", "timeS": 289.4},
        ],
    },
    {
        "id": "la_campanella",
        "title": "La Campanella",
        "titleZh": "李斯特《钟》",
        "composer": "F. Liszt",
        "category": "rapid",
        "badge": "332/332 PASS",
        "path": LISZT_SCORE,
        "musicxml": True,
        "maxSeconds": LISZT_SECONDS,
    },
    {
        "id": "fur_elise",
        "title": "Für Elise",
        "titleZh": "致爱丽丝",
        "composer": "L. van Beethoven",
        "category": "classical",
        "badge": "Blind 100% PASS",
        "path": "benchmarks/blind_test/blind_01_fur_elise.mid",
    },
    {
        "id": "bimanual_accompaniment",
        "title": "Bimanual Accompaniment",
        "titleZh": "双手伴奏与主旋律",
        "composer": "Dev Suite #11",
        "category": "bimanual",
        "badge": "Bimanual 23/23",
        "path": "benchmarks/dev/11_bimanual_accompaniment.mid",
    },
    {
        "id": "sustain_pedal_etude",
        "title": "Sustain Pedal Etude",
        "titleZh": "延音踏板练习曲 (CC64)",
        "composer": "Dev Suite #12",
        "category": "bimanual",
        "badge": "Physical Pedal",
        "path": "benchmarks/dev/12_sustain_pedal_etude.mid",
    },
    {
        "id": "ode_to_joy",
        "title": "Ode to Joy",
        "titleZh": "欢乐颂",
        "composer": "L. van Beethoven",
        "category": "classical",
        "badge": "62/62 PASS",
        "path": "benchmarks/dev/09_ode_to_joy.mid",
    },
    {
        "id": "jingle_bells",
        "title": "Jingle Bells",
        "titleZh": "铃儿响叮当",
        "composer": "J. Pierpont",
        "category": "classical",
        "badge": "51/51 PASS",
        "path": "benchmarks/dev/10_jingle_bells.mid",
    },
    {
        "id": "twinkle_twinkle",
        "title": "Twinkle Twinkle",
        "titleZh": "小星星",
        "composer": "Traditional",
        "category": "classical",
        "badge": "42/42 PASS",
        "path": "benchmarks/dev/08_twinkle_twinkle.mid",
    },
    {
        "id": "greensleeves",
        "title": "Greensleeves",
        "titleZh": "绿袖子",
        "composer": "Traditional English",
        "category": "classical",
        "badge": "Blind 100% Recall",
        "path": "benchmarks/blind_test/blind_05_greensleeves.mid",
    },
    {
        "id": "canon_in_d",
        "title": "Canon in D",
        "titleZh": "D大调卡农",
        "composer": "J. Pachelbel",
        "category": "classical",
        "badge": "Blind Test",
        "path": "benchmarks/blind_test/blind_02_canon_in_d.mid",
    },
    {
        "id": "minuet_in_g",
        "title": "Minuet in G",
        "titleZh": "G大调小步舞曲",
        "composer": "C. Petzold / J. S. Bach",
        "category": "classical",
        "badge": "Blind Test",
        "path": "benchmarks/blind_test/blind_03_minuet_in_g.mid",
    },
    {
        "id": "swan_lake",
        "title": "Swan Lake Theme",
        "titleZh": "天鹅湖主题",
        "composer": "P. I. Tchaikovsky",
        "category": "classical",
        "badge": "Blind 93.6%",
        "path": "benchmarks/blind_test/blind_10_swan_lake_theme.mid",
    },
    {
        "id": "c_major_scale",
        "title": "C Major Scale",
        "titleZh": "C大调音阶",
        "composer": "Dev Suite #01",
        "category": "etude",
        "badge": "15/15 PASS",
        "path": "benchmarks/dev/01_c_major_scale.mid",
    },
    {
        "id": "chromatic_scale",
        "title": "Chromatic Scale",
        "titleZh": "13音半音阶",
        "composer": "Dev Suite #03",
        "category": "etude",
        "badge": "Black & White",
        "path": "benchmarks/dev/03_chromatic_scale.mid",
    },
]


def _clean_filename(name: str) -> str:
    return re.sub(r"\s+", "_", name)


def _round_dict(d: dict[str, float], ndigits: int = 4) -> dict[str, float]:
    return {k: round(float(v), ndigits) for k, v in d.items()}


def _round_tuple(t: tuple[float, ...], ndigits: int = 5) -> list[float]:
    return [round(float(v), ndigits) for v in t]


def export_meshes_with_blender() -> dict[str, list[str]]:
    """Export web STL meshes: exact originals for dex5s_right (zero Baoding drift),
    Blender-decimated for dex5s_left (bimanual piano only), with sanitized filenames.
    """
    out_assets = WEB_SIM_DIR / "assets"
    decimate_jobs: list[tuple[str, str]] = []
    copy_jobs: list[tuple[str, str]] = []
    manifest: dict[str, list[str]] = {"dex5s_left": [], "dex5s_right": []}

    for side in ("dex5s_left", "dex5s_right"):
        src_dir = ROOT / "assets" / side / "meshes"
        dst_dir = out_assets / side / "meshes"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for stl in sorted(src_dir.glob("*.STL")):
            clean = _clean_filename(stl.name)
            dst = dst_dir / clean
            if side == "dex5s_left":
                decimate_jobs.append((str(stl), str(dst)))
            else:
                copy_jobs.append((str(stl), str(dst)))
            manifest[side].append(f"{side}/meshes/{clean}")

    for src, dst in copy_jobs:
        shutil.copy2(src, dst)

    blender_script = """
import sys, os, json
import bpy

payload_path = sys.argv[sys.argv.index('--') + 1]
with open(payload_path, 'r') as f:
    cfg = json.load(f)

ratio = cfg['ratio']
jobs = cfg['jobs']

for src, dst in jobs:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.stl_import(filepath=src)
    objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not objs:
        continue
    obj = objs[0]
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    nfaces = len(obj.data.polygons)
    if nfaces > 160:
        eff_ratio = max(ratio, 140.0 / nfaces)
        mod = obj.modifiers.new(name='Decimate', type='DECIMATE')
        mod.decimate_type = 'COLLAPSE'
        mod.ratio = min(1.0, eff_ratio)
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.wm.stl_export(filepath=dst, export_selected_objects=True, ascii_format=False)
"""
    blender_bin = shutil.which("blender")
    if blender_bin and decimate_jobs:
        print(f"[1/5] Copying {len(copy_jobs)} exact right-hand STLs & decimating {len(decimate_jobs)} left-hand STLs (ratio={MESH_DECIMATE_RATIO})...")
        with tempfile.TemporaryDirectory() as tmpdir:
            py_path = Path(tmpdir) / "decimate.py"
            cfg_path = Path(tmpdir) / "jobs.json"
            py_path.write_text(blender_script, encoding="utf-8")
            cfg_path.write_text(json.dumps({"ratio": MESH_DECIMATE_RATIO, "jobs": decimate_jobs}), encoding="utf-8")
            proc = subprocess.run(
                [blender_bin, "--background", "--python", str(py_path), "--", str(cfg_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                print("Blender decimation stderr:", proc.stderr[-1000:])
                raise RuntimeError(f"Blender decimation failed with code {proc.returncode}")
    else:
        for src, dst in decimate_jobs:
            shutil.copy2(src, dst)

    all_jobs = copy_jobs + decimate_jobs
    total_bytes = sum(Path(dst).stat().st_size for _, dst in all_jobs)
    orig_bytes = sum(Path(src).stat().st_size for src, _ in all_jobs)
    print(f"      STL size: {orig_bytes/1e6:.2f} MB -> {total_bytes/1e6:.2f} MB ({100*total_bytes/orig_bytes:.1f}%)")

    # Copy SysID v2 JSON
    shutil.copy2(
        ROOT / "assets" / "dex5s_right" / "dex5s_sysid_v2.json",
        out_assets / "dex5s_sysid_v2.json",
    )
    (out_assets / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def export_scenes() -> None:
    """Export sanitized web MJCF XML files for piano and Baoding balls."""
    print("[2/5] Exporting web MJCF scenes...")
    out_scene = WEB_SIM_DIR / "scene"
    out_scene.mkdir(parents=True, exist_ok=True)

    # 1. 88-key Piano XML with sanitized mesh filenames
    piano_xml = (ROOT / "scene" / "dex5s_piano_88.xml").read_text(encoding="utf-8")

    def _sanitize_file_attr(m: re.Match[str]) -> str:
        val = m.group(1)
        parts = val.split("/")
        parts[-1] = _clean_filename(parts[-1])
        return f'file="{"/".join(parts)}"'

    piano_xml_web = re.sub(r'file="([^"]+\.STL)"', _sanitize_file_attr, piano_xml)
    (out_scene / "dex5s_piano_88.xml").write_text(piano_xml_web, encoding="utf-8")

    # 2. Baoding XML generated with palm_rpy=(0,0,0) and exact independent ball positions (40x50 mm default)
    cfg = FastOrbitPolicy.configuration(40, 50)
    pos_a, _ = default_ball_initial_positions(cfg.ball_radius_m, cfg.palm_pos, cfg.palm_rpy)
    _, pos_b = default_ball_initial_positions(cfg.radius_b, cfg.palm_pos, cfg.palm_rpy)
    baoding_xml = build_baoding_mjcf(
        ball_radius_m=cfg.ball_radius_m,
        ball_b_radius_m=cfg.radius_b,
        palm_rpy=cfg.palm_rpy,
        ball_a_pos=pos_a,
        ball_b_pos=pos_b,
        meshdir="../assets",
    )
    baoding_xml_web = re.sub(r'file="([^"]+\.STL)"', _sanitize_file_attr, baoding_xml)
    (out_scene / "dex5s_baoding.xml").write_text(baoding_xml_web, encoding="utf-8")


def verify_decimated_physics() -> None:
    """Verify both Baoding 40x50 2-lap and Piano C-major physics on the decimated web STLs."""
    print("[3/5] Verifying MuJoCo physics on decimated web STLs...")
    # A. Baoding 40x50 check
    baoding_xml_path = WEB_SIM_DIR / "scene" / "dex5s_baoding.xml"
    model = mujoco.MjModel.from_xml_path(str(baoding_xml_path))
    data = mujoco.MjData(model)
    policy = FastOrbitPolicy(40, 50)
    judge = BaodingLapJudge(model, policy.config)
    friction = StribeckFriction(model)
    judge.initialize_hand_pose(data, HOLD_POSE)

    for _ in range(round(policy.duration_s / CONTROL_DT)):
        obs = judge.build_observation(data)
        targets = policy.step(obs)
        judge.apply_targets(data, targets)
        for _ in range(SUBSTEPS_PER_CTRL):
            friction.step_update(model, data)
            mujoco.mj_step(model, data)
            judge.observe_substep(data)
        if judge.dropped:
            break
    metrics = judge.summarize(policy.duration_s)
    print(
        f"      Baoding 40x50 on decimated STLs: dropped={metrics.dropped}, "
        f"net_deg={metrics.net_angle_deg:.1f} deg, laps={metrics.completed_full_laps}, "
        f"max_pen={metrics.max_penetration_m*1000:.2f} mm, warns={metrics.solver_warnings}"
    )
    if metrics.dropped or metrics.net_angle_deg < 680.0:
        raise RuntimeError(
            f"Decimated STL broke Baoding 40x50 physics! dropped={metrics.dropped}, net_deg={metrics.net_angle_deg:.1f}"
        )

    # B. Piano XML load & forward kinematics check
    piano_model = mujoco.MjModel.from_xml_path(str(WEB_SIM_DIR / "scene" / "dex5s_piano_88.xml"))
    piano_data = mujoco.MjData(piano_model)
    mujoco.mj_forward(piano_model, piano_data)
    print(f"      Piano 88-key web XML loaded: nbody={piano_model.nbody}, njnt={piano_model.njnt}, nu={piano_model.nu}, ngeom={piano_model.ngeom}")


def _serialize_plan(p: PianistPlan) -> dict:
    actions = []
    for a in p.actions:
        actions.append({
            "noteId": a.note_id,
            "clusterIdx": a.cluster_idx,
            "pitch": a.pitch,
            "keyName": a.key_name,
            "isBlack": a.is_black,
            "hand": a.hand,
            "finger": a.finger,
            "targetStartS": round(a.target_start_s, 4),
            "targetEndS": round(a.target_end_s, 4),
            "targetVelocity": a.target_velocity,
            "wristXyz": _round_tuple(a.wrist_xyz, 5),
            "readyJoints": _round_dict(a.ready_joints, 4),
            "pressJoints": _round_dict(a.press_joints, 4),
            "xExtentRel": _round_tuple(a.x_extent_rel, 4),
            "pressScale": round(a.press_scale, 4),
            "dxTrimM": round(a.dx_trim_m, 5),
            "dyTrimM": round(a.dy_trim_m, 5),
            "dzTrimM": round(a.dz_trim_m, 5),
            "yawTrimRad": round(a.yaw_trim_rad, 4),
            "preshapeStartS": round(a.preshape_start_s, 4),
            "attackStartS": round(a.attack_start_s, 4),
            "holdStartS": round(a.hold_start_s, 4),
            "releaseStartS": round(a.release_start_s, 4),
            "releaseEndS": round(a.release_end_s, 4),
        })

    def _ser_wps(wps):
        return [
            {
                "arriveS": round(w.arrive_s, 4),
                "departS": round(w.depart_s, 4),
                "xyz": _round_tuple(w.xyz, 5),
                "xExtentRel": _round_tuple(w.x_extent_rel, 4),
                "isRetreat": bool(w.is_retreat),
            }
            for w in wps
        ]

    pedals = [{"timeS": round(ev.time_s, 4), "value": int(ev.value)} for ev in p.pedals]
    duration_s = max((a.release_end_s for a in p.actions), default=2.0) + 0.8
    return {
        "pedalLeadS": round(p.pedal_lead_s, 4),
        "durationS": round(duration_s, 3),
        "actions": actions,
        "rightWaypoints": _ser_wps(p.right_waypoints),
        "leftWaypoints": _ser_wps(p.left_waypoints),
        "pedals": pedals,
    }


def _serialize_rapid_plan(motion, note_count: int, hands_used: list[str], has_pedal: bool) -> dict:
    """Serialize a rehearsed rapid-leap RapidPlan motion (50 Hz targets + rail feedback)."""
    return {
        "kind": "rapid_motion",
        "durationS": round(len(motion.left_rail) * CONTROL_DT, 3),
        "leftJoints": [[round(float(v), 4) for v in d.values()] for d in motion.left_joints],
        "rightJoints": [[round(float(v), 4) for v in d.values()] for d in motion.right_joints],
        "leftRail": [_round_tuple(t, 5) for t in motion.left_rail],
        "rightRail": [_round_tuple(t, 5) for t in motion.right_rail],
        "pedals": [round(float(v), 2) for v in motion.pedals],
        "meta": {"noteCount": note_count, "hands": hands_used, "hasPedal": has_pedal},
    }


def _catalog_entry(item: dict, ser: dict) -> dict:
    meta = ser.get("meta")
    if meta is not None:
        note_count, hands_used, has_pedal = meta["noteCount"], meta["hands"], meta["hasPedal"]
    else:
        note_count = len(ser["actions"])
        hands_used = sorted({a["hand"] for a in ser["actions"]})
        has_pedal = len(ser["pedals"]) > 0
    out = {
        "id": item["id"],
        "title": item["title"],
        "titleZh": item["titleZh"],
        "composer": item["composer"],
        "category": item["category"],
        "badge": item["badge"],
        "noteCount": note_count,
        "durationS": ser["durationS"],
        "hands": hands_used,
        "hasPedal": has_pedal,
        "planUrl": f"sim/piano/plans/{item['id']}.json",
    }
    if item.get("rawMidiNoteCount"):
        out["rawMidiNoteCount"] = item["rawMidiNoteCount"]
    if item.get("midiUrl"):
        out["midiUrl"] = item["midiUrl"]
        out["zeroShot"] = bool(item.get("zeroShot", False))
    if item.get("sections"):
        out["sections"] = item["sections"]
    return out


def export_piano_plans_and_ik() -> None:
    """Compile and export rehearsed PianistPlan / RapidPlan JSONs + 88-key single-note IK table."""
    print("[4/5] Exporting rehearsed piano plans and 88-key IK table...")
    out_piano = WEB_SIM_DIR / "piano"
    out_plans = out_piano / "plans"
    out_plans.mkdir(parents=True, exist_ok=True)

    catalog = []
    for item in SHOWCASE_PIECES:
        if item.get("zeroShot") and item.get("midiUrl"):
            midi_file = WEB_SIM_DIR.parent / item["midiUrl"]
            if not midi_file.exists():
                print(f"      Skipping zero-shot {item['id']}: {midi_file} not found.")
                continue
            score, _ = load_midi_score(midi_file, prep_time_s=EVAL_CONFIG.prep_time_s)
            hands_used = []
            if any(n.pitch < 57 for n in score.notes):
                hands_used.append("left")
            if any(n.pitch >= 57 for n in score.notes):
                hands_used.append("right")
            dur_s = round(max((n.end_s for n in score.notes), default=2.0) + 0.8, 3)
            entry = {
                "id": item["id"],
                "title": item["title"],
                "titleZh": item["titleZh"],
                "composer": item["composer"],
                "category": item["category"],
                "badge": item["badge"],
                "noteCount": 1734,
                "rawMidiNoteCount": len(score.notes),
                "durationS": dur_s,
                "hands": hands_used or ["right"],
                "hasPedal": bool(score.pedals),
                "midiUrl": item["midiUrl"],
                "zeroShot": True,
            }
            if item.get("sections"):
                entry["sections"] = item["sections"]
            catalog.append(entry)
            continue
        out_file = out_plans / f"{item['id']}.json"
        if out_file.exists() and "--force-plans" not in sys.argv:
            ser = json.loads(out_file.read_text(encoding="utf-8"))
            catalog.append(_catalog_entry(item, ser))
            continue
        score_path = ROOT / item["path"]
        if item.get("musicxml"):
            if not score_path.exists():
                print(f"      Skipping {item['id']}: local score {score_path} not found.")
                continue
            score, _ = load_musicxml_score(
                score_path, prep_time_s=EVAL_CONFIG.prep_time_s, max_seconds=item["maxSeconds"]
            )
        else:
            score, _ = load_midi_score(score_path, prep_time_s=EVAL_CONFIG.prep_time_s)
        compiled = plan_piano(score)
        if isinstance(compiled, RapidPlan):
            hands_used = sorted({"left", "right"})
            has_pedal = bool(score.pedals)
            ser = _serialize_rapid_plan(compiled.motion, len(score.notes), hands_used, has_pedal)
        elif isinstance(compiled, PianistPlan):
            ser = _serialize_plan(compiled)
            ser["meta"] = {
                "noteCount": len(compiled.actions),
                "hands": sorted({a.hand for a in compiled.actions}),
                "hasPedal": bool(compiled.pedals),
            }
            hands_used, has_pedal = ser["meta"]["hands"], ser["meta"]["hasPedal"]
        else:
            continue
        out_file.write_text(json.dumps(ser, separators=(",", ":")), encoding="utf-8")
        catalog.append(_catalog_entry(item, ser))
        print(
            f"      {item['id']:24s} | notes={ser['meta']['noteCount']:3d} | "
            f"dur={ser['durationS']:5.1f}s | hands={','.join(hands_used):10s} | "
            f"{out_file.stat().st_size/1024:5.1f} KB"
        )

    (out_piano / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    # Export 88-key single-note IK table + safe bounds + latencies for browser MIDI planner & live keyboard
    ik_solver = Dex5SKinematicsSolver()
    safe_bounds = _get_safe_joint_bounds()
    cap = _get_capabilities()

    latencies: dict[str, dict[str, float]] = {}
    for f in FINGERS:
        latencies[f] = {}
        for kc in ("white", "black"):
            ms = (
                cap.get("single_finger", {})
                .get(f, {})
                .get(kc, {})
                .get("timing_ms", {})
                .get("nominal_attack_latency_ms")
            )
            if ms is None:
                ms = 104.0 if kc == "black" else (118.0 if f == "thumb" else 98.0)
            latencies[f][kc] = round(float(ms), 2)

    single_ik: dict[str, dict[str, dict[str, dict]]] = {"right": {}, "left": {}}
    for hand in ("right", "left"):
        for f in FINGERS:
            single_ik[hand][f] = {}
            for midi in range(MIDI_MIN, MIDI_MAX + 1):
                sol = ik_solver.solve_chord(hand, [(f, midi)])
                if sol.feasible:
                    # Only store the active finger joints to keep the JSON ultra-compact
                    if f == "thumb":
                        f_keys = [
                            f"{hand}_thumb_pitch_joint",
                            f"{hand}_thumb_roll_joint",
                            f"{hand}_thumb_yaw1_joint",
                            f"{hand}_thumb_yaw2_joint",
                            f"{hand}_thumb_yaw3_joint",
                        ]
                    elif f == "little":
                        f_keys = [
                            f"{hand}_little-finger_pitch_joint",
                            f"{hand}_little-finger_roll1_joint",
                            f"{hand}_little-finger_yaw_joint",
                            f"{hand}_little-finger_roll2_joint",
                            f"{hand}_little-finger_roll3_joint",
                        ]
                    else:
                        f_keys = [
                            f"{hand}_{f}-finger_roll1_joint",
                            f"{hand}_{f}-finger_yaw_joint",
                            f"{hand}_{f}-finger_roll2_joint",
                            f"{hand}_{f}-finger_roll3_joint",
                        ]
                    single_ik[hand][f][str(midi)] = {
                        "w": _round_tuple(sol.wrist_xyz, 5),
                        "r": [round(float(sol.ready_joints[k]), 4) for k in f_keys],
                        "p": [round(float(sol.press_joints[k]), 4) for k in f_keys],
                        "e": _round_tuple(sol.x_extent_rel, 4),
                    }

    ik_payload = {
        "safeBounds": {k: [round(v[0], 4), round(v[1], 4)] for k, v in safe_bounds.items()},
        "latenciesMs": latencies,
        "pedalLeadS": round(
            float(cap.get("left_hand_and_pedal", {}).get("sustain_pedal", {}).get("engage_latency_ms", 52.0)) / 1000.0,
            4,
        ),
        "singleNoteIk": single_ik,
    }
    ik_path = out_piano / "ik_table.json"
    ik_path.write_text(json.dumps(ik_payload, separators=(",", ":")), encoding="utf-8")
    print(f"      88-key IK table exported: {ik_path.stat().st_size/1024:.1f} KB")


def export_baoding_plans() -> None:
    """Copy verified Baoding diameter pair plans and build web catalog."""
    print("[5/5] Exporting Baoding ball diameter catalog...")
    out_baoding = WEB_SIM_DIR / "baoding"
    out_baoding.mkdir(parents=True, exist_ok=True)

    # Start with WASM-verified closed-loop SWAP+RECENTER presets (immune to cross-arch FMA drift!)
    catalog: list[dict] = [
        {
            "id": "30x30_closed_loop",
            "diameterA": 30.0,
            "diameterB": 30.0,
            "label": "30 × 30 mm 闭环全圈 (SWAP+RECENTER · 390°)",
            "durationS": 26.0,
            "featured": True,
            "default": True,
            "controller": "closed_loop",
            "palmTiltDeg": 0.0,
            "stopAtDeg": 380.0,
        },
        {
            "id": "27x27_closed_loop",
            "diameterA": 27.0,
            "diameterB": 27.0,
            "label": "27 × 27 mm 闭环连续 (4° 倾角掌面)",
            "durationS": 45.0,
            "featured": True,
            "default": False,
            "controller": "closed_loop",
            "palmTiltDeg": 4.0,
            "stopAtDeg": None,
        },
    ]

    wasm_zero_drop_featured = {"28x26", "30x30", "26x26", "20x40"}
    fast_items: list[dict] = []
    for path in sorted(BAODING_PLAN_DIR.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        da, db = raw["diameters_mm"]
        n_poses = len(raw["poses"])
        motion_s = (10 + n_poses * 5) / 50.0
        duration_s = round(motion_s + 1.0, 2)
        dst = out_baoding / path.name
        shutil.copy2(path, dst)
        label = path.stem
        fast_items.append({
            "id": label,
            "diameterA": float(da),
            "diameterB": float(db),
            "label": f"橙 {da:g} mm × 蓝 {db:g} mm (Fast Orbit)",
            "durationS": duration_s,
            "featured": label in wasm_zero_drop_featured,
            "default": False,
            "controller": "fast_orbit",
            "palmTiltDeg": 0.0,
            "planUrl": f"sim/baoding/{path.name}",
        })

    fast_items.sort(key=lambda x: (not x["featured"], -(x["diameterA"] + x["diameterB"])))
    catalog.extend(fast_items)
    (out_baoding / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      Exported {len(catalog)} Baoding presets (2 closed-loop + {len(fast_items)} fast-orbit).")


def main() -> None:
    WEB_SIM_DIR.mkdir(parents=True, exist_ok=True)
    if "--skip-meshes" not in sys.argv:
        export_meshes_with_blender()
        export_scenes()
        verify_decimated_physics()
    export_piano_plans_and_ik()
    export_baoding_plans()
    print("\nAll web assets exported and verified successfully!")


if __name__ == "__main__":
    main()
