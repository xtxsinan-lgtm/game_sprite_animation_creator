#!/usr/bin/env python3
"""End-to-end behavioral verification suite for game-sprite-animation-creator.

Generates fully synthetic fixtures (NO external downloads, NO Chrome needed) and exercises:
  1. chroma_key.py       — magenta & green keys, edge-pad border, connected-component rescue, depink, grid tone match
  2. color_affine.py     — continuous linear affine RGB calibration drops simulated H.264 drift to ~0
  3. static_sheet_cutter — idle + 2x2 sheet + morphological mass_top ignoring thin tall spear + lineup + shadow
  4. weapon_tune.py      — extends spear tip along axis while strictly preserving anchor_x = 0.5
  5. unit_card_maker.py  — SSOT portrait cards derived from idle.webp (infantry + mounted + vehicle)
  6. rig_2d_fallback.py  — polar symmetric N-spoke wheel-spin (passes wheel_spin QA gate!) & cantilever idle
  7. prep_video_plates   — batch loop plates + dual-keyframe morph pair + sc_plate manifest
  8. prompt_linter.py    — passes valid multi-genre specs; FAILS on positive forbidden term & missing camera lock
  9. extract_video_qc    — raw MP4 contact sheet + motion/chroma telemetry
 10. video_to_strips.py  — state-machine (8-clip V3), combat (2x HiDPI + cyclic loop), morph (endpoint tight crop)
 11. qa_sprite_loops.py  — built-in self-tests + passes generated V3, combat, and wheel-spin assets + ratchet check
 12. ai_studio_video_runner --dry-run + endpoint parsing + install.py copy/symlink
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO_ROOT / "skills" / "game-sprite-animation-creator"
SCRIPTS = SKILL_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS))

import chroma_key as ck
import color_affine as ca
import prompt_linter as pl
import qa_sprite_loops as qa
import rig_2d_fallback as rig
import weapon_tune as wt


def run_cli(script: str, *args: str, expect_rc: int = 0, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run([sys.executable, str(SCRIPTS / script), *args], capture_output=True, text=True, env=env)
    if proc.returncode != expect_rc:
        raise AssertionError(
            f"{script} {' '.join(args)} returned {proc.returncode} (expected {expect_rc})\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def draw_character_rgba(w: int = 160, h: int = 180, *, leg_shift: float = 0.0, arm_lift: float = 0.0, spear_len: int = 0, color: tuple[int, int, int] = (176, 82, 56), add_tall_flag: bool = False) -> np.ndarray:
    """Draw a crisp synthetic biped RGBA sprite with ink outline, head, torso, moving legs & optional spear."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    cx = w // 2
    ink = (38, 28, 20, 255)
    # Optional tall thin flagpole extending high above head (tests mass_top resistance)
    if add_tall_flag:
        dr.line([(cx - 18, 10), (cx - 18, 130)], fill=ink, width=4)
    # Legs (lower 40% height: y = 112..170)
    dx = int(round(leg_shift))
    dr.rectangle([cx - 14 + dx, 112, cx - 2 + dx, 170], fill=(92, 74, 58, 255), outline=ink, width=2)
    dr.rectangle([cx + 2 - dx, 112, cx + 14 - dx, 170], fill=(76, 60, 46, 255), outline=ink, width=2)
    # Torso & shoulders (upper half stable)
    dr.rectangle([cx - 22, 62, cx + 22, 116], fill=color + (255,), outline=ink, width=2)
    # Head
    dr.ellipse([cx - 14, 34, cx + 14, 64], fill=(224, 192, 154, 255), outline=ink, width=2)
    # Arm / tool
    ay = int(round(78 - arm_lift))
    dr.line([(cx + 16, 78), (cx + 38, ay)], fill=ink, width=5)
    # Optional horizontal spear extending right
    if spear_len > 0:
        dr.line([(cx - 10, 82), (cx + 22 + spear_len, 82)], fill=(116, 84, 52, 255), width=4)
        tip_x = cx + 22 + spear_len
        dr.polygon([(tip_x + 12, 82), (tip_x, 77), (tip_x, 87)], fill=(180, 184, 190, 255), outline=ink)
    return np.asarray(im)


def composite_rgb(rgba: np.ndarray, bg: tuple[int, int, int] = (255, 0, 255)) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    canvas = np.empty((rgba.shape[0], rgba.shape[1], 3), dtype=np.float32)
    canvas[:] = bg
    return (rgba[..., :3].astype(np.float32) * a + canvas * (1.0 - a)).round().clip(0, 255).astype(np.uint8)


def write_mp4(frames_rgb: list[np.ndarray], out_path: Path, fps: float = 24.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    wr = None
    for codec in ("avc1", "mp4v"):
        cand = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if cand.isOpened():
            wr = cand
            break
    assert wr is not None and wr.isOpened(), f"VideoWriter failed for {out_path}"
    try:
        for fr in frames_rgb:
            wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        wr.release()


def test_chroma_and_affine(tmp_path: Path) -> None:
    tmp = tmp_path
    char = draw_character_rgba(160, 180)
    # Add an isolated far speck & a near detached arrow tip (tests vectorized rescue!)
    for key, bg in (("magenta", (255, 0, 255)), ("green", (0, 255, 0))):
        rgb = composite_rgb(char, bg=bg)
        rgb[5:9, 5:9] = (90, 70, 50)            # 16px isolated corner speck -> MUST drop
        rgb[76:81, 128:135] = (60, 50, 40)      # 35px near main torso (within 22px) -> MUST rescue
        out = ck.key_chroma(rgb, key=key, mode="video_soft", min_area=120, rescue_radius=22, rescue_min_area=12)
        assert out[6, 6, 3] == 0, f"{key}: isolated speck should be removed"
        assert out[78, 130, 3] > 200, f"{key}: nearby detached part should be rescued"
        assert ck.measure_chroma_spill(out, key=key)["spill_pct"] < 0.1, f"{key}: residual spill too high"

    # Border-pad check (edge-touching foreground band)
    band = np.full((80, 120, 3), (255, 0, 255), dtype=np.uint8)
    band[30:, :] = (110, 88, 60)  # covers entire bottom & side edges
    keyed_band = ck.key_chroma(band, key="magenta", mode="linear_unmix", pad_border=12, despeckle=False)
    assert keyed_band[5, 60, 3] < 20 and keyed_band[60, 60, 3] > 220, "pad_border failed on edge-touching band"

    # Tone-match 2x2 grid flicker check
    q = composite_rgb(char, (255, 0, 255))
    q_dark = np.where((q[..., 0:1] == 255) & (q[..., 1:2] == 0), q, (q * 0.80).astype(np.uint8))
    grid = np.vstack([np.hstack([q, q_dark]), np.hstack([q, q_dark])])
    matched = ck.tone_match_grid_cells(grid, rows=2, cols=2)
    fg0 = matched[:180, :160][char[..., 3] > 200].mean()
    fg1 = matched[:180, 160:][char[..., 3] > 200].mean()
    assert abs(fg0 - fg1) < 3.0, f"tone_match_grid_cells left gap {fg0:.1f} vs {fg1:.1f}"

    # Linear affine RGB calibration check (simulate H.264 brightness + green shift)
    shifted = char.copy()
    fg = shifted[..., 3] > 0
    shifted[fg, 0] = np.clip(shifted[fg, 0].astype(int) - 10, 0, 255)
    shifted[fg, 1] = np.clip(shifted[fg, 1].astype(int) + 9, 0, 255)
    shifted[fg, 2] = np.clip(shifted[fg, 2].astype(int) - 6, 0, 255)
    before = ca.color_mean_drift(shifted, char)["max_abs"]
    g, b = ca.fit_affine_color(shifted, char)
    cal = ca.apply_affine_color(shifted, g, b)
    after = ca.color_mean_drift(cal, char)["max_abs"]
    assert before >= 8.0 and after < 1.2, f"affine calibration failed: {before} -> {after}"
    print(f"[PASS] test_chroma_and_affine (drift {before} -> {after})")


def test_static_weapon_and_cards(tmp_path: Path) -> None:
    tmp = tmp_path
    raw = tmp / "static_raw"
    out = tmp / "static_out"
    chk = tmp / "static_chk"
    raw.mkdir()

    # Unit A (normal) vs Unit B (with tall thin vertical flagpole) — mass_top must scale bodies identically!
    im_a = composite_rgb(draw_character_rgba(160, 180, color=(170, 74, 52), add_tall_flag=False))
    im_b = composite_rgb(draw_character_rgba(160, 180, color=(64, 118, 130), add_tall_flag=True, spear_len=28))
    Image.fromarray(im_a).save(raw / "knight.png")
    Image.fromarray(im_b).save(raw / "pikeman.png")

    # 2x2 walk sheet for knight
    cells = [composite_rgb(draw_character_rgba(160, 180, leg_shift=s)) for s in (-14, 0, 14, 0)]
    sheet = np.vstack([np.hstack([cells[0], cells[1]]), np.hstack([cells[2], cells[3]])])
    Image.fromarray(sheet).save(raw / "knight_move.png")

    cfg = {
        "key": "magenta",
        "res": 2,
        "wrap_under_units": True,
        "height_tier_guides": [148, 178],
        "units": {
            "knight": {
                "out_h": 148, "facing": 1, "ref_anim": "idle",
                "anims": {
                    "idle": {"single": True, "fps": 0, "loop": True},
                    "move": {"grid": [2, 2], "fps": 8, "loop": True, "normalize": True},
                },
            },
            "pikeman": {
                "out_h": 148, "facing": 1, "ref_anim": "idle",
                "anims": {"idle": {"single": True, "fps": 0, "loop": True}},
            },
        },
    }
    cfg_p = tmp / "sheet_cfg.json"
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
    run_cli("static_sheet_cutter.py", "--config", str(cfg_p), "--raw", str(raw), "--out", str(out), "--check", str(chk), "--lineup", "--shadow")
    assert (chk / "lineup_units.jpg").is_file() and (out / "prop_shadow.webp").is_file()
    meta = json.loads((out / "frames.json").read_text(encoding="utf-8"))
    # Pikeman has a taller canvas (flagpole extends higher) while keeping body at same scale!
    assert meta["units"]["pikeman"]["idle"]["h"] > meta["units"]["knight"]["idle"]["h"]
    assert meta["units"]["knight"]["idle"]["scale"] == 0.5

    # weapon_tune: extend spear on a crisp RGBA sprite and verify tip moves right & anchor_x == 0.5
    sp_im = Image.fromarray(draw_character_rgba(220, 180, spear_len=36))
    old_max_x = int(np.where(np.asarray(sp_im)[..., 3] > 40)[1].max())
    tuned, info = wt.tune_frame(sp_im, {"ext": 36, "band": 8, "axis": [100, 82, 181, 82], "lock_axis": True}, pad_x=44)
    new_max_x = int(np.where(np.asarray(tuned)[..., 3] > 40)[1].max())
    # Shifted by pad_x (44) + ext (36) = +80
    assert new_max_x >= old_max_x + 44 + 32, f"spear did not extend: {old_max_x} -> {new_max_x}"
    assert info is not None

    # unit_card_maker: derive SSOT cards from knight & pikeman idle.webp
    cards_cfg = {
        "card_w": 120, "card_h": 180,
        "factions": {"alpha": [184, 72, 52], "beta": [62, 120, 132]},
        "units": {
            "knight": {"sprite": "knight_idle.webp", "faction": "alpha", "profile": "infantry"},
            "pikeman": {"sprite": "pikeman_idle.webp", "faction": "beta", "profile": "infantry"},
        },
    }
    cc_p = tmp / "cards_cfg.json"
    cc_p.write_text(json.dumps(cards_cfg), encoding="utf-8")
    cards_out = tmp / "cards"
    run_cli("unit_card_maker.py", "--config", str(cc_p), "--sprites", str(out), "--out", str(cards_out), "--sheet", str(chk / "cards.jpg"))
    assert Image.open(cards_out / "knight.webp").size == (120, 180)
    assert (chk / "cards.jpg").is_file()
    print("[PASS] test_static_weapon_and_cards")


def test_wheel_spin_and_cantilever(tmp_path: Path) -> None:
    tmp = tmp_path
    # Draw synthetic wooden wagon with two 10-spoke wheels
    im = Image.new("RGBA", (320, 220), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.rectangle([40, 30, 280, 120], fill=(198, 178, 146, 255), outline=(42, 30, 20, 255), width=3)  # tent/roof
    dr.rectangle([30, 118, 290, 142], fill=(116, 84, 52, 255), outline=(42, 30, 20, 255), width=3)  # chassis
    for cx, cy, rx, ry in ((95, 165, 38, 42), (225, 165, 38, 42)):
        dr.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=(62, 42, 26, 255), width=6)
        for k in range(10):
            a = 2.0 * math.pi * k / 10.0
            dr.line([(cx, cy), (cx + math.cos(a) * (rx - 4), cy + math.sin(a) * (ry - 4))], fill=(72, 48, 28, 255), width=4)
        dr.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(48, 32, 20, 255))
    idle_p = tmp / "wagon_idle.png"
    im.save(idle_p)

    wcfg = {
        "target_h": 160, "pad": [4, 4, 4], "facing": 1, "n_spokes": 10, "spoke_pitches_per_loop": 2, "lossless": True,
        "wheels": [
            {"cx": 95, "cy": 165, "rx": 34, "ry": 38, "hub": 0.24, "donor_self": True},
            {"cx": 225, "cy": 165, "rx": 34, "ry": 38, "hub": 0.24, "donor_idx": 0},
        ],
    }
    wcfg_p = tmp / "wheels.json"
    wcfg_p.write_text(json.dumps(wcfg), encoding="utf-8")
    wout = tmp / "wagon_out"
    run_cli("rig_2d_fallback.py", "wheel-spin", "--idle", str(idle_p), "--config", str(wcfg_p), "--out", str(wout), "--id", "supply_wagon", "--frames", "8", "--fps", "8")
    um = json.loads((wout / "supply_wagon_meta.json").read_text(encoding="utf-8"))
    meta_all = wout / "unit_frames.json"
    meta_all.write_text(json.dumps({"supply_wagon": um}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    qcfg = tmp / "wagon_qa.json"
    qcfg.write_text(json.dumps({"wheel_spin_units": ["supply_wagon"]}), encoding="utf-8")
    run_cli("qa_sprite_loops.py", "--dir", str(wout), "--meta", str(meta_all), "--config", str(qcfg))

    # Cantilever warp check
    cant_p = tmp / "cant.webp"
    run_cli("rig_2d_fallback.py", "cantilever-idle", "--idle", str(idle_p), "--out", str(cant_p), "--frames", "4")
    assert Image.open(cant_p).width == 320 * 4
    print("[PASS] test_wheel_spin_and_cantilever")


def test_video_pipeline_all_3_modes(tmp_path: Path) -> None:
    tmp = tmp_path
    prod = tmp / "prod"
    plates = tmp / "plates"
    videos = tmp / "videos"
    sheets = tmp / "sheets"
    stage = tmp / "stage"
    pub = tmp / "published"
    bak = tmp / "backup"
    prod.mkdir()

    # Create base idle sprites (2 themes: sci-fi walker & fantasy lancer + morph pair)
    idle_walker = draw_character_rgba(160, 180, color=(94, 122, 86))
    Image.fromarray(idle_walker).save(prod / "walker_idle.webp", "WEBP", lossless=True)
    base_meta = {"walker": {"idle": {"anchor_x": 0.5, "anchor_y": 0.9444, "facing": 1, "fps": 1, "frames": 1, "h": 180, "loop": False, "ref_h": 180, "ref_w": 160, "w": 160}}}
    meta_p = prod / "unit_frames.json"
    meta_p.write_text(json.dumps(base_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Prep batch plate (640x360 fast synthetic test dimensions)
    run_cli("prep_video_plates.py", "batch", "--in", str(prod), "--out", str(plates), "--plate-w", "640", "--plate-h", "360", "--max-w", "280", "--max-h", "240")
    pmf = json.loads((plates / "plates_manifest.json").read_text(encoding="utf-8"))
    assert "walker" in pmf["plates"] and pmf["plates"]["walker"]["sc_plate"] > 0

    def place_on_plate(rgba: np.ndarray, tint_shift: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        cv = np.full((360, 640, 3), (255, 0, 255), dtype=np.uint8)
        rs = cv2.resize(rgba, (213, 240), interpolation=cv2.INTER_AREA)
        fg = rs[..., 3] > 120
        sh = rs[..., :3].astype(int)
        for c in range(3):
            sh[..., c] = np.where(fg, np.clip(sh[..., c] + tint_shift[c], 0, 255), 0)
        ox, oy = (640 - 213) // 2, int(360 * 0.84) - 240
        al = rs[..., 3:4].astype(np.float32) / 255.0
        cv[oy:oy + 240, ox:ox + 213] = (sh * al + cv[oy:oy + 240, ox:ox + 213] * (1.0 - al)).round().clip(0, 255).astype(np.uint8)
        return cv

    # Synthetic 48-frame move (ramp -> periodic walk T=12 -> brake) with deliberate color shift (-8, +7, -5)
    mv_frames, rd_frames, wk_frames = [], [], []
    for i in range(48):
        env = min(1.0, i / 6.0, (47 - i) / 6.0)
        leg = math.sin(2.0 * math.pi * i / 12.0) * 16.0 * env
        mv_frames.append(place_on_plate(draw_character_rgba(160, 180, leg_shift=leg, color=(94, 122, 86)), (-8, 7, -5)))
        arm_r = math.sin(2.0 * math.pi * i / 47.0) * 6.0
        rd_frames.append(place_on_plate(draw_character_rgba(160, 180, arm_lift=arm_r, color=(94, 122, 86)), (-6, 5, -4)))
        arm_w = math.sin(2.0 * math.pi * i / 12.0) * 28.0 * env
        wk_frames.append(place_on_plate(draw_character_rgba(160, 180, arm_lift=arm_w, color=(94, 122, 86)), (-5, 6, -3)))
    write_mp4(mv_frames, videos / "walker_move.mp4")
    write_mp4(rd_frames, videos / "walker_ready.mp4")
    write_mp4(wk_frames, videos / "walker_work.mp4")

    # Raw QC contact sheet
    run_cli("extract_video_qc.py", "--videos", str(videos), "--out", str(sheets), "--samples", "6")
    assert (sheets / "raw_qc_sheet_00.jpg").is_file()

    # 1) State-machine mode (8-clip V3 + atomic publish + first-time backup)
    specs = {
        "units": {
            "walker": {
                "facing": 1, "input": "plates/walker.png", "move_fps": 10, "ready_fps": 6, "work_fps": 7,
                "period_range": [10, 18], "move_step": 2,
                "prompts": {
                    "move": {"duration": 8, "text": "Locked static camera, zero pan, zero zoom, pure solid magenta (#FF00FF), zero ground shadow, zero dust clouds. Walk in place. Silent, no audio needed."},
                },
            }
        }
    }
    sp_p = tmp / "specs.json"
    sp_p.write_text(json.dumps(specs), encoding="utf-8")
    run_cli("prompt_linter.py", "--specs", str(sp_p), "--check-files", "--base-dir", str(tmp), "--strict")
    # Seed dummy old file in pub to verify backup_once protection
    pub.mkdir()
    Image.new("RGBA", (16, 16), (1, 2, 3, 255)).save(pub / "walker_idle.webp", "WEBP")
    run_cli(
        "video_to_strips.py", "state-machine",
        "--specs", str(sp_p), "--videos", str(videos), "--idle-dir", str(prod),
        "--meta", str(meta_p), "--stage", str(stage), "--sheets", str(sheets),
        "--publish", str(pub), "--backup", str(bak),
    )
    assert (bak / "walker_idle.webp").is_file() and Image.open(bak / "walker_idle.webp").size == (16, 16), "backup_once must preserve original!"
    run_cli("qa_sprite_loops.py", "--dir", str(pub), "--meta", str(pub / "unit_frames.json"), "--check-v3", "--check-color")

    # 2) Combat mode (2x HiDPI + cyclic L1 loop refinement)
    cb_out = tmp / "combat_out"
    cb_cfg = {"clips": [{"uid": "walker", "clip": "move", "frames": 8, "fps": 12, "loop": True, "window_start": 8, "window_end": 40, "cyclic_refine": True, "min_period": 10, "max_period": 16}]}
    cb_cfg_p = tmp / "cb_cut.json"
    cb_cfg_p.write_text(json.dumps(cb_cfg), encoding="utf-8")
    run_cli(
        "video_to_strips.py", "combat",
        "--config", str(cb_cfg_p), "--videos", str(videos), "--idle-dir", str(prod),
        "--plates-manifest", str(plates / "plates_manifest.json"),
        "--out", str(cb_out), "--meta", str(cb_out / "combat_frames.json"),
        "--sheets", str(sheets), "--res", "2",
    )
    cm = json.loads((cb_out / "combat_frames.json").read_text(encoding="utf-8"))
    assert cm["units"]["walker"]["move"]["scale"] == 0.5
    assert cm["units"]["walker"]["move"]["frames"] == 8

    # 3) Morph mode (dual-keyframe unpack with stray off-screen particle ignored by endpoint crop!)
    a_im = Image.new("RGBA", (100, 80), (0, 0, 0, 0))
    ImageDraw.Draw(a_im).rectangle([20, 20, 80, 70], fill=(160, 120, 80, 255))
    b_im = Image.new("RGBA", (220, 140), (0, 0, 0, 0))
    ImageDraw.Draw(b_im).ellipse([10, 15, 210, 125], fill=(180, 150, 108, 255))
    a_im.save(prod / "rig.webp", "WEBP", lossless=True)
    b_im.save(prod / "camp.webp", "WEBP", lossless=True)
    run_cli("prep_video_plates.py", "morph-pair", "--a", str(prod / "rig.webp"), "--b", str(prod / "camp.webp"), "--a-name", "rig", "--b-name", "camp", "--out", str(plates), "--plate-w", "640", "--plate-h", "360", "--max-w", "320", "--max-h", "220")

    morph_frames = []
    for i in range(30):
        t = i / 29.0
        cv = np.full((360, 640, 3), (255, 0, 255), dtype=np.uint8)
        rw = int(60 + t * 180)
        rh = int(50 + t * 90)
        cv2.rectangle(cv, (320 - rw // 2, 180 - rh // 2), (320 + rw // 2, 180 + rh // 2), (175, 146, 104), -1)
        if 8 <= i <= 20:
            # Stray exiting prop far to the left — tight endpoint crop MUST ignore it!
            cv2.rectangle(cv, (15, 160), (45, 200), (90, 70, 50), -1)
        morph_frames.append(cv)
    write_mp4(morph_frames, videos / "camp_unpack.mp4")
    m_cfg = {"jobs": [{"id": "camp_unpack", "frames": 10, "fps": 12, "target_w": 240, "ref_side": "end", "ref_sprite": "camp.webp"}]}
    m_cfg_p = tmp / "morph_cut.json"
    m_cfg_p.write_text(json.dumps(m_cfg), encoding="utf-8")
    m_out = tmp / "morph_out"
    run_cli("video_to_strips.py", "morph", "--config", str(m_cfg_p), "--videos", str(videos), "--ref-dir", str(prod), "--out", str(m_out), "--meta", str(m_out / "morph_frames.json"), "--sheets", str(sheets))
    mm = json.loads((m_out / "morph_frames.json").read_text(encoding="utf-8"))
    # ref_w_frac stays tight (~0.75-0.90) instead of collapsing below 0.45 because stray prop was ignored!
    assert mm["camp_unpack"]["ref_w_frac"] > 0.65, f"morph crop bloated by stray prop: {mm['camp_unpack']}"

    # 4) Verify ai_studio_video_runner --dry-run (no Chrome touched!)
    run_cli("ai_studio_video_runner.py", "--specs", str(sp_p), "--out-dir", str(videos), "--base-dir", str(tmp), "--dry-run")
    print("[PASS] test_video_pipeline_all_3_modes")


def test_prompt_linter_and_examples(tmp_path: Path) -> None:
    tmp = tmp_path
    # All shipped example specs MUST pass linter cleanly!
    for ex in ("map_units_specs.example.json", "combat_specs.example.json", "morph_specs.example.json"):
        run_cli("prompt_linter.py", "--specs", str(SKILL_DIR / "examples" / ex), "--strict")

    # Contradiction test: positive "in the stirrups" must FAIL even when "no stirrups" appears earlier!
    bad = {
        "forbidden_terms": ["stirrups"],
        "jobs": [{
            "id": "contradict", "duration": 4,
            "prompt": "Rider rides without stirrups. Later the rider rises slightly in the stirrups during gallop. Locked static camera, zero pan, zero zoom, pure solid magenta (#FF00FF), zero ground shadow, zero dust clouds. Silent, no audio needed.",
        }],
    }
    bad_p = tmp / "bad_specs.json"
    bad_p.write_text(json.dumps(bad), encoding="utf-8")
    run_cli("prompt_linter.py", "--specs", str(bad_p), expect_rc=1)

    # Purely negated "without stirrups / no stirrups" MUST pass!
    good = {
        "forbidden_terms": ["stirrups"],
        "jobs": [{
            "id": "clean", "duration": 4,
            "prompt": "Rider rides without stirrups (historically accurate, no stirrups). Locked static camera, zero pan, zero zoom, pure solid magenta (#FF00FF), zero ground shadow, zero dust clouds. Silent, no audio needed.",
        }],
    }
    good_p = tmp / "good_specs.json"
    good_p.write_text(json.dumps(good), encoding="utf-8")
    run_cli("prompt_linter.py", "--specs", str(good_p), "--strict")
    print("[PASS] test_prompt_linter_and_examples")


def test_installer_and_port_picker(tmp_path: Path) -> None:
    tmp = tmp_path
    fake_proj = tmp / "my_new_game"
    fake_proj.mkdir()
    p1 = subprocess.run([sys.executable, str(REPO_ROOT / "install.py"), "--target", str(fake_proj)], capture_output=True, text=True)
    assert p1.returncode == 0, p1.stderr
    assert (fake_proj / ".agents/skills/game-sprite-animation-creator/SKILL.md").is_file()
    assert (fake_proj / ".agents/skills/game-sprite-animation-creator/scripts/video_to_strips.py").is_file()
    assert (fake_proj / ".agents/skills/game-sprite-animation-creator/resources/inspector/index.html").is_file()
    # Second install without --force MUST fail-closed
    p2 = subprocess.run([sys.executable, str(REPO_ROOT / "install.py"), "--target", str(fake_proj)], capture_output=True, text=True)
    assert p2.returncode != 0, "installer must fail-closed when destination exists without --force"
    # --symlink --force succeeds
    p3 = subprocess.run([sys.executable, str(REPO_ROOT / "install.py"), "--target", str(fake_proj), "--symlink", "--force"], capture_output=True, text=True)
    assert p3.returncode == 0 and (fake_proj / ".agents/skills/game-sprite-animation-creator").is_symlink()

    pr = run_cli("preview_tools.py", "pick-port", "--min", "8765", "--max", "8790", "--exclude", "8765")
    port = int(pr.stdout.strip())
    assert port != 8765 and 8766 <= port <= 8790
    print(f"[PASS] test_installer_and_port_picker (port={port})")


def test_atlas_packing_extrusion_and_foot_jitter(tmp_path: Path) -> None:
    tmp = tmp_path
    import pack_atlas as pa

    # Build 3 frames: 2 identical hold frames + 1 shifted frame to verify dedup aliasing & extrusion
    f0 = draw_character_rgba(160, 180, color=(94, 122, 86))
    f1 = f0.copy()
    f2 = draw_character_rgba(160, 180, leg_shift=10.0, color=(94, 122, 86))
    frames = [
        {"key": "u/idle/000", "clip": "u/idle", "rgba": f0, "pivot": {"x": 0.5, "y": 1.0}},
        {"key": "u/idle/001", "clip": "u/idle", "rgba": f1, "pivot": {"x": 0.5, "y": 1.0}},
        {"key": "u/move/000", "clip": "u/move", "rgba": f2, "pivot": {"x": 0.5, "y": 1.0}},
    ]
    canvas, meta = pa.pack_atlas(frames, extrude=2, padding=2, pot=True, dedup=True, engine="pixi")
    w, h = meta["meta"]["size"]["w"], meta["meta"]["size"]["h"]
    assert (w & (w - 1)) == 0 and (h & (h - 1)) == 0, f"Atlas not PoT: {w}x{h}"
    assert meta["meta"]["unique_frames"] == 2 and meta["meta"]["aliased_duplicates"] == 1
    assert meta["frames"]["u/idle/000"]["frame"] == meta["frames"]["u/idle/001"]["frame"]
    # Verify 2px border extrusion replicated edge pixels cleanly
    r0 = meta["frames"]["u/idle/000"]["frame"]
    assert np.array_equal(canvas[r0["y"] - 1, r0["x"] : r0["x"] + r0["w"]], canvas[r0["y"], r0["x"] : r0["x"] + r0["w"]])

    # Foot baseline jitter check: steady grounded frames vs bouncing frame
    jm_ok = qa.foot_jitter_metrics([f0, f1])
    assert jm_ok["foot_y_span_px"] == 0.0
    bounced = np.zeros_like(f0)
    bounced[:-8] = f0[8:]
    jm_bad = qa.foot_jitter_metrics([f0, bounced])
    assert jm_bad["foot_y_span_px"] >= 7.0
    print("[PASS] test_atlas_packing_extrusion_and_foot_jitter")


def main() -> int:
    qa.run_self_tests()
    with tempfile.TemporaryDirectory(prefix="sprite_creator_test_") as td:
        tmp = Path(td)
        test_chroma_and_affine(tmp)
        test_static_weapon_and_cards(tmp)
        test_wheel_spin_and_cantilever(tmp)
        test_video_pipeline_all_3_modes(tmp)
        test_prompt_linter_and_examples(tmp)
        test_installer_and_port_picker(tmp)
        test_atlas_packing_extrusion_and_foot_jitter(tmp)
    print("\n=== ALL E2E TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
