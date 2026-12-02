#!/usr/bin/env python3
"""Static idle sprite & multi-cell sprite-sheet cutter (2x2, 3x2, 1xN) + lineup generator.

Encodes every hard-won lesson from early static & sheet-based sprite iteration:
- Morphological opening (`mass_top`) strips thin spears/banners/antennas before measuring body
  height, preventing tall-weapon characters from shrinking into dwarves.
- Supports `2x2` (4-frame), auto-detected `3x2` (6-frame registered gait sheets, kept
  un-normalized so bob and aerial gallop suspension rise are preserved!), and `1xN` gap-sliced rows.
- Supports `gallop_single` virtual ground baseline (`mass_top + max_span + leap_offset`).
- Supports `base_anchor` (bottom chassis/wheel band centroid for catapults/turrets with swinging arms),
  `torso_anchor` (upper 70% centroid for bipeds/cavalry), `centroid`, `tip`, and `pole` anchors.
- Supports optional `tone_match` per-cell color equalization & `pack_transplant` elliptical patch copy
  (kills per-frame cargo/shield color flicker in AI 2x2 sheets).
- Generates side-by-side `lineup.jpg` on a shared ground line with reference height-tier lines.
- Generates soft radial contact shadow (`prop_shadow.webp`).

Config schema (`--config units_sheet.json`):
  {
    "key": "magenta",
    "res": 2,
    "quality": 90,
    "height_tier_guides": [148, 164, 178, 194],
    "units": {
      "knight": {
        "out_h": 178,
        "facing": 1,
        "measure": "mass",        // "mass" | "bbox"
        "anchor": "torso",        // "torso" | "base"
        "gallop_single": false,
        "tone_match": false,
        "ref_anim": "move",
        "scale_fix": {"hit": 1.15},
        "anims": {
          "idle":  {"fps": 0, "loop": true,  "single": true},
          "move":  {"fps": 8, "loop": true,  "grid": [2, 2], "normalize": true},
          "clash": {"fps": 8, "loop": true,  "grid": [2, 2]},
          "hit":   {"fps": 6, "loop": false, "grid": [2, 2], "ref_scaled": true}
        }
      }
    }
  }

CLI usage:
  python3 static_sheet_cutter.py --config sheet_cfg.json --raw raw/ --out out/ [--check chk/]
                                 [--only id1,id2] [--lineup] [--shadow] [--weapon-tune wt.json]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from _common import (
    atomic_save_image,
    find_image,
    load_json,
    resize_premult,
    save_checker_and_gif,
    save_json_atomic,
    smoothstep,
)
from chroma_key import depink_translucent, despeckle_with_rescue, key_chroma, tone_match_grid_cells
import weapon_tune as wt_mod


def mass_top(alpha01: np.ndarray, x0: int, x1: int, y0: int, foot_y: float, frac: float = 0.035) -> float:
    """Measure solid body top y after stripping thin weapons/poles via morphological opening."""
    y1 = max(y0 + 1, int(np.ceil(foot_y)))
    sub = (alpha01[y0:y1, x0:x1] > 0.5).astype(np.uint8) * 255
    h, w = sub.shape
    if h < 8 or w < 8:
        return float(y0)
    sc = 256.0 / h
    sw = max(1, int(round(w * sc)))
    small = cv2.resize(sub, (sw, 256), interpolation=cv2.INTER_LINEAR)
    ks = max(3, int(round(256.0 * frac)) | 1)
    opened = cv2.morphologyEx(small, cv2.MORPH_OPEN, np.ones((ks, ks), np.uint8))
    rows = np.where((opened > 127).any(axis=1))[0]
    if rows.size == 0:
        return float(y0)
    return float(y0 + rows.min() / sc)


def largest_projection_box(alpha01: np.ndarray, thr: float = 0.30, gap_px: int = 15) -> tuple[tuple[int, int], tuple[int, int]]:
    """Find largest contiguous x/y run after bridging small gaps (eliminates adjacent-cell bleed)."""
    m = alpha01 > thr
    k = np.ones(max(1, gap_px), dtype=int)
    cols = np.convolve(m.any(axis=0).astype(int), k, "same") > 0
    rows = np.convolve(m.any(axis=1).astype(int), k, "same") > 0

    def best_run(vec: np.ndarray) -> tuple[int, int]:
        best, cur, st, bounds = 0, 0, 0, (0, len(vec))
        for i, v in enumerate(list(vec) + [False]):
            if v:
                if cur == 0:
                    st = i
                cur += 1
            else:
                if cur > best:
                    best, bounds = cur, (st, i)
                cur = 0
        return bounds

    return best_run(cols), best_run(rows)


def segment_row_gaps(alpha01: np.ndarray, n: int, thr: float = 0.05) -> list[tuple[int, int]]:
    """Split a 1xN horizontal sprite row into n segments using vertical alpha-projection gaps."""
    prof = (alpha01 > thr).sum(axis=0)
    on = prof > max(2, float(prof.max()) * 0.01)
    runs: list[list[int]] = []
    cur: int | None = None
    for i, v in enumerate(list(on) + [False]):
        if v and cur is None:
            cur = i
        elif not v and cur is not None:
            runs.append([cur, i])
            cur = None
    while len(runs) > n:
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        j = int(np.argmin(gaps))
        runs[j][1] = runs[j + 1][1]
        del runs[j + 1]
    L = len(on)
    if len(runs) == n:
        bounds = [0] + [(runs[i][1] + runs[i + 1][0]) // 2 for i in range(n - 1)] + [L]
        return [(bounds[i], bounds[i + 1]) for i in range(n)]
    return [(i * L // n, (i + 1) * L // n) for i in range(n)]


def extract_cell(rgba: np.ndarray, min_area_frac: float = 0.02, clip_edge: int = 3) -> tuple[np.ndarray, int, int, int, float] | None:
    """Clean one cell RGBA and return (rgba, x0, x1, y0, foot_y), or None if empty."""
    cell = rgba.copy()
    al = cell[..., 3].astype(np.float32) / 255.0
    if clip_edge > 0 and min(al.shape) > clip_edge * 2:
        al[:clip_edge] = 0.0
        al[-clip_edge:] = 0.0
        al[:, :clip_edge] = 0.0
        al[:, -clip_edge:] = 0.0
    if min_area_frac > 0.0:
        (bx0, bx1), (by0, by1) = largest_projection_box(al)
        box_m = np.zeros_like(al)
        box_m[by0:by1, bx0:bx1] = 1.0
        al = al * box_m
        al = despeckle_with_rescue(
            al,
            alpha_thr=0.20,
            min_area=24,
            min_area_frac=min_area_frac,
            rescue_radius=12,
            rescue_min_area=10,
            pad_radius=1,
        )
    ys, xs = np.where(al > 0.05)
    if xs.size == 0:
        return None
    solid_rows = np.where((al > 0.5).any(axis=1))[0]
    foot_y = float((solid_rows.max() if solid_rows.size else ys.max()) + 1)
    cell[..., 3] = np.clip(al * 255.0, 0, 255).astype(np.uint8)
    return (cell, int(xs.min()), int(xs.max()) + 1, int(ys.min()), foot_y)


def slice_sheet(
    rgb: np.ndarray,
    *,
    key: str = "magenta",
    key_mode: str = "linear_unmix",
    ink_edge: tuple[float, float, float] | None = (38.0, 30.0, 22.0),
    grid: tuple[int, int] | None = (2, 2),
    row_n: int | None = None,
    min_area_frac: float = 0.02,
    tone_match: bool = False,
) -> list[tuple[np.ndarray, int, int, int, float]]:
    """Key and slice an RGB sprite sheet into cleaned cell tuples."""
    H, W = rgb.shape[:2]
    src = rgb
    if row_n is not None:
        rgba = key_chroma(src, key=key, mode=key_mode, ink_edge_rgb=ink_edge, despeckle=False)
        al = rgba[..., 3].astype(np.float32) / 255.0
        out = []
        for x0, x1 in segment_row_gaps(al, row_n):
            cf = extract_cell(rgba[:, x0:x1], min_area_frac=min_area_frac, clip_edge=2)
            if cf is not None:
                out.append(cf)
        return out

    rows_n, cols_n = grid if grid is not None else (2, 2)
    # Auto-detect 3:2 wide sheets (e.g. 1536x1024) as 3x2 six-frame gait sheets when default (2, 2)
    if grid == (2, 2) and W >= H * 1.35:
        cols_n = 3
    if tone_match and rows_n * cols_n > 1:
        src = tone_match_grid_cells(src, rows=rows_n, cols=cols_n)
    rgba = key_chroma(src, key=key, mode=key_mode, ink_edge_rgb=ink_edge, despeckle=False)
    out = []
    for r in range(rows_n):
        for c in range(cols_n):
            y0, y1 = r * H // rows_n, (r + 1) * H // rows_n
            x0, x1 = c * W // cols_n, (c + 1) * W // cols_n
            cf = extract_cell(rgba[y0:y1, x0:x1], min_area_frac=min_area_frac, clip_edge=3)
            if cf is not None:
                out.append(cf)
    return out


def cell_body_height(cell: tuple[np.ndarray, int, int, int, float], bbox_mode: bool = False) -> float:
    rgba, x0, x1, y0, fy = cell
    if bbox_mode:
        return max(1.0, fy - y0)
    al = rgba[..., 3].astype(np.float32) / 255.0
    return max(1.0, fy - mass_top(al, x0, x1, y0, fy))


def normalize_cells_height(
    cells: list[tuple[np.ndarray, int, int, int, float]],
    bbox_mode: bool = False,
    clamp_ratio: tuple[float, float] | None = None,
) -> list[tuple[np.ndarray, int, int, int, float]]:
    """Rescale each cell so its body height equals the median across the sheet."""
    bodies = [cell_body_height(c, bbox_mode) for c in cells]
    med = float(np.median(bodies))
    out = []
    for (rgba, x0, x1, y0, fy), bh in zip(cells, bodies):
        y1 = max(y0 + 1, int(np.ceil(fy)))
        crop = rgba[y0:y1, x0:x1]
        s = med / max(1.0, bh)
        if clamp_ratio is not None:
            s = float(np.clip(s, clamp_ratio[0], clamp_ratio[1]))
        nw = max(1, int(round(crop.shape[1] * s)))
        nh = max(1, int(round(crop.shape[0] * s)))
        rs = resize_premult(crop, nw, nh)
        out.append((rs, 0, nw, 0, float(nh)))
    return out


def compute_anchors(cells: list[tuple[np.ndarray, int, int, int, float]], mode: str = "torso", ref_h: float | None = None) -> list[float]:
    """Compute per-cell horizontal anchor x coordinate."""
    res: list[float] = []
    if mode == "base":
        rh = ref_h if ref_h is not None else float(np.median([fy - y0 for _, _, _, y0, fy in cells]))
        band_h = max(1, int(round(rh * 0.38)))
        for rgba, x0, x1, _y0, fy in cells:
            al = rgba[..., 3].astype(np.float32) / 255.0
            by1 = min(al.shape[0], int(np.ceil(fy)))
            by0 = max(0, by1 - band_h)
            ws = al[by0:by1, x0:x1].sum(axis=0)
            xr = np.arange(x0, x1, dtype=np.float32)
            res.append(float((ws * xr).sum() / max(float(ws.sum()), 1e-5)))
    elif mode == "single_balanced":
        for rgba, x0, x1, y0, fy in cells:
            al = rgba[..., 3].astype(np.float32) / 255.0
            xr = np.arange(x0, x1, dtype=np.float32)
            y_lo = min(al.shape[0] - 1, int(y0 + (fy - y0) * 0.6))
            y_hi = min(al.shape[0], max(y_lo + 1, int(fy)))
            wl = al[y_lo:y_hi, x0:x1].sum(axis=0)
            wa = al[y0:y_hi, x0:x1].sum(axis=0)
            cl = float((wl * xr).sum() / max(float(wl.sum()), 1e-5))
            ca = float((wa * xr).sum() / max(float(wa.sum()), 1e-5))
            res.append(0.5 * (cl + ca))
    elif mode == "pole":
        for rgba, x0, x1, y0, fy in cells:
            al = rgba[..., 3].astype(np.float32) / 255.0
            low = al[max(0, int(fy - (fy - y0) * 0.30)):min(al.shape[0], int(fy)), :]
            res.append(float(np.argmax(low.sum(axis=0))) if low.size else 0.5 * (x0 + x1))
    elif mode == "tip":
        for rgba, x0, x1, _y0, fy in cells:
            al = rgba[..., 3].astype(np.float32) / 255.0
            row = al[min(al.shape[0] - 1, max(0, int(fy) - 1))]
            xs = np.where(row > 0.3)[0]
            res.append(float(xs.mean()) if xs.size else 0.5 * (x0 + x1))
    else:  # "torso" (upper 70% centroid — unaffected by leg swing)
        for rgba, x0, x1, y0, fy in cells:
            al = rgba[..., 3].astype(np.float32) / 255.0
            top_end = min(al.shape[0], y0 + max(1, int((fy - y0) * 0.70)))
            ws = al[y0:top_end, x0:x1].sum(axis=0)
            xr = np.arange(x0, x1, dtype=np.float32)
            res.append(float((ws * xr).sum() / max(float(ws.sum()), 1e-5)))
    return res


def transplant_ellipse_patch(frames: list[np.ndarray], src_idx: int, rect_frac: tuple[float, float, float, float]) -> list[np.ndarray]:
    """Copy a feathered elliptical region (e.g., cargo pack) from one frame onto all frames to stop flicker."""
    if not frames or not (0 <= src_idx < len(frames)):
        return frames
    h, w = frames[0].shape[:2]
    px0, px1, py0, py1 = rect_frac
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (px0 + px1) * 0.5 * w, (py0 + py1) * 0.5 * h
    rx, ry = max(1.0, (px1 - px0) * 0.5 * w), max(1.0, (py1 - py0) * 0.5 * h)
    dist = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2)
    m = smoothstep(1.0 - dist, 0.0, 0.18)[..., None]
    src = frames[src_idx].astype(np.float32)
    return [
        f if i == src_idx else (f.astype(np.float32) * (1.0 - m) + src * m).round().clip(0, 255).astype(np.uint8)
        for i, f in enumerate(frames)
    ]


def compose_strip(
    cells: list[tuple[np.ndarray, int, int, int, float]],
    anchors: list[float],
    scale_k: float,
    *,
    pad: int = 4,
    pack_transplant: dict[str, Any] | None = None,
) -> tuple[Image.Image, list[Image.Image], dict[str, Any]]:
    """Center horizontally on each cell's anchor (anchor_x=0.5), align foot baseline, resize in premult space."""
    L = max(ax - x0 for ax, (_, x0, _, _, _) in zip(anchors, cells)) + pad
    R = max(x1 - ax for ax, (_, _, x1, _, _) in zip(anchors, cells)) + pad
    U = max(fy - y0 for (_, _, _, y0, fy) in cells) + pad
    fw = int(np.ceil(2.0 * max(L, R)))
    fh = int(np.ceil(U)) + pad
    hi_frames: list[np.ndarray] = []
    for (rgba, *_rest, fy), ax in zip(cells, anchors):
        ox = int(round(ax - fw * 0.5))
        oy = int(round(fy - U))
        canvas = np.zeros((fh, fw, 4), dtype=np.uint8)
        h, w = rgba.shape[:2]
        sx0, sy0 = max(0, ox), max(0, oy)
        sx1, sy1 = min(w, ox + fw), min(h, oy + fh)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox] = rgba[sy0:sy1, sx0:sx1]
        hi_frames.append(canvas)

    if pack_transplant:
        hi_frames = transplant_ellipse_patch(
            hi_frames,
            int(pack_transplant["src_frame"]),
            tuple(float(v) for v in pack_transplant["rect_frac"]),
        )

    tw = max(1, int(round(fw * scale_k)))
    th = max(1, int(round(fh * scale_k)))
    pil_frames = [Image.fromarray(resize_premult(f, tw, th), "RGBA") for f in hi_frames]
    strip = Image.new("RGBA", (tw * len(pil_frames), th), (0, 0, 0, 0))
    for i, fr in enumerate(pil_frames):
        strip.paste(fr, (i * tw, 0))
    return strip, pil_frames, {"w": tw, "h": th, "anchor_x": 0.5, "anchor_y": round((fh - pad) / fh, 4)}


def build_contact_shadow(out_path: Path, width: int = 128, height: int = 40, peak_alpha: float = 0.35, color: tuple[int, int, int] = (70, 46, 24)) -> dict[str, Any]:
    """Generate a soft elliptical ground-contact shadow sprite."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    r = np.sqrt(((xs + 0.5 - width * 0.5) / (width * 0.5)) ** 2 + ((ys + 0.5 - height * 0.5) / (height * 0.5)) ** 2)
    a = np.clip((np.clip(1.0 - r, 0.0, 1.0) ** 0.8) * 1.6, 0.0, 1.0) * peak_alpha
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = (a * 255.0).round().clip(0, 255).astype(np.uint8)
    atomic_save_image(Image.fromarray(rgba, "RGBA"), out_path, lossless=True)
    return {"frames": 1, "w": width, "h": height, "anchor_x": 0.5, "anchor_y": 0.5, "facing": 1, "fps": 0, "loop": False, "alpha": peak_alpha}


def build_lineup_chart(
    meta_units: dict[str, dict[str, Any]],
    units_dir: Path,
    out_jpg: Path,
    *,
    tier_guides: list[int] | None = None,
    display_scale: float = 1.0,
    bg_rgb: tuple[int, int, int] = (226, 214, 186),
) -> Path | None:
    """Render side-by-side scale lineup of all units on a shared baseline with height-tier guide lines."""
    picks: list[tuple[str, str, Image.Image, dict[str, Any]]] = []
    for uid in sorted(meta_units.keys()):
        anims = meta_units[uid]
        alt = next((a for a in ("charge", "skirmish", "move", "clash") if a in anims), None)
        for an in ("idle", alt):
            if not an or an not in anims:
                continue
            p = units_dir / f"{uid}_{an}.webp"
            if not p.is_file():
                continue
            m = anims[an]
            im = Image.open(p).convert("RGBA").crop((0, 0, m["w"], m["h"]))
            sm = display_scale * float(m.get("scale", 1.0))
            nw = max(1, int(round(m["w"] * sm)))
            nh = max(1, int(round(m["h"] * sm)))
            rs = Image.fromarray(resize_premult(np.asarray(im), nw, nh), "RGBA")
            picks.append((uid, an, rs, m))
    if not picks:
        return None
    gap = 16
    W = sum(fr.width for _, _, fr, _ in picks) + gap * (len(picks) + 1)
    top = max(int(round(fr.height * m["anchor_y"])) for _, _, fr, m in picks) + 40
    Hc = top + 64
    canvas = Image.new("RGBA", (W, Hc), bg_rgb + (255,))
    draw = ImageDraw.Draw(canvas)
    palette = [(90, 60, 40), (60, 110, 60), (150, 50, 40), (40, 70, 140), (120, 60, 130)]
    for idx, hh in enumerate(tier_guides or []):
        col = palette[idx % len(palette)]
        y = top - int(round(hh * 0.99 * display_scale))
        if 4 < y < top:
            draw.line([(0, y), (W, y)], fill=col + (255,), width=1)
            draw.text((4, y - 12), f"tier {hh}", fill=col + (255,))
    draw.line([(0, top), (W, top)], fill=(40, 30, 20, 255), width=2)
    x = gap
    for uid, an, fr, m in picks:
        canvas.alpha_composite(fr, (x, int(round(top - fr.height * m["anchor_y"]))))
        draw.text((x, top + 8), uid[:20], fill=(30, 20, 10, 255))
        draw.text((x, top + 24), an, fill=(85, 65, 45, 255))
        x += fr.width + gap
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_jpg, "JPEG", quality=90)
    return out_jpg


def run_build(
    cfg: dict[str, Any],
    raw_dir: Path,
    out_dir: Path,
    *,
    meta_path: Path | None = None,
    check_dir: Path | None = None,
    backup_dir: Path | None = None,
    only: set[str] | None = None,
    weapon_conf: dict[str, Any] | None = None,
    make_lineup: bool = False,
    make_shadow: bool = False,
) -> dict[str, Any]:
    """Process all configured static sprites & multi-cell sheets deterministically."""
    key = cfg.get("key", "magenta")
    key_mode = cfg.get("key_mode", "linear_unmix")
    res = int(cfg.get("res", 1))
    quality = int(cfg.get("quality", 90))
    ink_raw = cfg.get("ink_edge_rgb", [38, 30, 22])
    ink_edge = tuple(float(v) for v in ink_raw) if ink_raw is not None else None
    mp = meta_path or (out_dir / "frames.json")
    meta = load_json(mp) if mp.is_file() else {}
    units_out = meta.setdefault("units", {}) if cfg.get("wrap_under_units", False) else meta
    units_cfg = cfg.get("units") or {}
    if not isinstance(units_cfg, dict) or not units_cfg:
        raise ValueError("Config missing non-empty 'units' mapping")

    for uid in sorted(units_cfg.keys()):
        if only and uid not in only:
            continue
        ucfg = units_cfg[uid]
        out_h = float(ucfg["out_h"]) * res
        bbox = ucfg.get("measure", "mass") == "bbox"
        anchor_mode = ucfg.get("anchor", "torso")
        facing = int(ucfg.get("facing", 1))
        gallop_single = bool(ucfg.get("gallop_single", False))
        tone_match = bool(ucfg.get("tone_match", False))
        ref_anim = ucfg.get("ref_anim", "idle")
        scale_fix = ucfg.get("scale_fix") or {}
        anims_cfg = ucfg.get("anims") or {}

        ref_stem = uid if ref_anim == "idle" else f"{uid}_{ref_anim}"
        ref_path = find_image(raw_dir, ref_stem) or find_image(raw_dir, f"{uid}_{ref_anim}")
        if ref_path is None:
            print(f"  [skip] {uid}: missing reference image for {ref_anim!r} in {raw_dir}")
            continue
        ref_rgb = np.asarray(Image.open(ref_path).convert("RGB"))
        if anims_cfg.get(ref_anim, {}).get("single", ref_anim == "idle"):
            ref_rgba = key_chroma(ref_rgb, key=key, mode=key_mode, ink_edge_rgb=ink_edge, despeckle=False)
            rc = extract_cell(ref_rgba, min_area_frac=float(ucfg.get("min_part_frac", 0.08)), clip_edge=0)
            if rc is None:
                raise RuntimeError(f"{uid}: empty keyed reference frame {ref_path}")
            ref_body = cell_body_height(rc, bbox)
        else:
            rc_list = slice_sheet(
                ref_rgb,
                key=key,
                key_mode=key_mode,
                ink_edge=ink_edge,
                grid=tuple(anims_cfg.get(ref_anim, {}).get("grid", (2, 2))),
                row_n=anims_cfg.get(ref_anim, {}).get("row_n"),
            )
            if not rc_list:
                raise RuntimeError(f"{uid}: empty reference sheet {ref_path}")
            ref_body = float(np.median([cell_body_height(c, bbox) for c in rc_list]))
        k_sheet = out_h * 0.99 / max(1.0, ref_body)
        idle_w: float | None = None

        for an in sorted(anims_cfg.keys()):
            acfg = anims_cfg[an]
            is_single = bool(acfg.get("single", an in ("idle", "dmg")))
            p = find_image(raw_dir, f"{uid}_{an}")
            if p is None and an == "idle":
                p = find_image(raw_dir, uid)
            if p is None:
                print(f"  [skip] {uid}/{an}: missing raw image")
                continue
            rgb = np.asarray(Image.open(p).convert("RGB"))
            if is_single:
                rgba = key_chroma(rgb, key=key, mode=key_mode, ink_edge_rgb=ink_edge, despeckle=False)
                cell = extract_cell(rgba, min_area_frac=float(acfg.get("min_part_frac", 0.08)), clip_edge=0)
                if cell is None:
                    raise RuntimeError(f"{uid}/{an}: empty sprite after chroma-key ({p})")
                cells = [cell]
                k = k_sheet if anims_cfg.get(ref_anim, {}).get("single", ref_anim == "idle") else (out_h * 0.99 / cell_body_height(cell, bbox))
                if an == "dmg" and not bbox and idle_w is not None:
                    k = idle_w / max(1.0, float(cell[2] - cell[1]))
                if an == "idle":
                    idle_w = float(cell[2] - cell[1]) * k
                anchors = compute_anchors(cells, "base" if anchor_mode == "base" else "single_balanced")
            else:
                grid_t = tuple(acfg["grid"]) if "grid" in acfg else (2, 2)
                row_n = acfg.get("row_n")
                cells = slice_sheet(
                    rgb,
                    key=key,
                    key_mode=key_mode,
                    ink_edge=ink_edge,
                    grid=grid_t,
                    row_n=row_n,
                    min_area_frac=float(acfg.get("min_part_frac", 0.02)),
                    tone_match=bool(acfg.get("tone_match", tone_match)),
                )
                if not cells:
                    raise RuntimeError(f"{uid}/{an}: no non-empty cells sliced from {p}")
                registered = bool(acfg.get("registered", acfg.get("normalize", False) and len(cells) == 6))
                if gallop_single and an == "move":
                    mts = [mass_top(c[0][..., 3].astype(np.float32) / 255.0, c[1], c[2], c[3], c[4]) for c in cells]
                    span = max(c[4] - mt for c, mt in zip(cells, mts))
                    leaps = acfg.get("leap_offsets", [0.0, 0.0, 6.0, 2.0])
                    cells = [
                        (rgba_c, x0, x1, y0, float(mt + span + float(leaps[i % len(leaps)])))
                        for i, ((rgba_c, x0, x1, y0, _fy), mt) in enumerate(zip(cells, mts))
                    ]
                    k = out_h * 0.99 / max(1.0, float(np.median([c[4] - c[3] for c in cells])))
                elif registered:
                    # Keep pixel-registered 6-frame sheets un-normalized to preserve bob & aerial suspension.
                    k = out_h * 0.99 / max(1.0, float(np.median([cell_body_height(c, bbox) for c in cells])))
                    base_fy = max(c[4] for c in cells)
                    cells = [(rgba_c, x0, x1, y0, base_fy) for (rgba_c, x0, x1, y0, _fy) in cells]
                elif acfg.get("normalize", False):
                    clamp_r = tuple(acfg["clamp_ratio"]) if "clamp_ratio" in acfg else None
                    cells = normalize_cells_height(cells, bbox_mode=bbox, clamp_ratio=clamp_r)
                    k = out_h * 0.99 / max(1.0, float(np.median([cell_body_height(c, bbox) for c in cells])))
                elif acfg.get("first_frame_scale", anchor_mode == "base" and an == "shoot"):
                    k = out_h * 0.99 / cell_body_height(cells[0], bbox)
                elif bbox:
                    k = k_sheet
                elif acfg.get("ref_scaled", False):
                    k0 = out_h * 0.99 / cell_body_height(cells[0], False)
                    k = float(np.clip(k0, k_sheet * 0.80, k_sheet * 1.25))
                else:
                    k = out_h * 0.99 / max(cell_body_height(c, bbox) for c in cells)
                a_mode = acfg.get("anchor", anchor_mode)
                anchors = compute_anchors(cells, a_mode, ref_h=cell_body_height(cells[0], bbox))

            k *= float(scale_fix.get(an, 1.0))
            strip, frames, m = compose_strip(cells, anchors, k, pack_transplant=acfg.get("pack_transplant"))
            if acfg.get("depink") and key == "magenta":
                tint = tuple(float(v) for v in acfg.get("depink_tint", [214, 178, 118]))
                frames = [Image.fromarray(depink_translucent(np.asarray(f), tint=tint), "RGBA") for f in frames]
                strip = Image.new("RGBA", strip.size, (0, 0, 0, 0))
                for i, f in enumerate(frames):
                    strip.paste(f, (i * f.width, 0))
            if weapon_conf:
                strip, frames, m = wt_mod.apply(uid, an, strip, frames, m, conf=weapon_conf)

            fps = int(acfg.get("fps", 0 if is_single else 8))
            loop = bool(acfg.get("loop", not is_single))
            dst_webp = out_dir / f"{uid}_{an}.webp"
            atomic_save_image(strip, dst_webp, backup_dir=backup_dir, quality=quality, method=4)
            if check_dir is not None:
                save_checker_and_gif(strip, frames, check_dir, f"{uid}_{an}", fps=max(1, fps))
            entry: dict[str, Any] = {
                "anchor_x": m["anchor_x"],
                "anchor_y": m["anchor_y"],
                "facing": facing,
                "fps": fps,
                "frames": len(frames),
                "h": m["h"],
                "loop": loop,
                "w": m["w"],
            }
            if res > 1:
                entry["scale"] = round(1.0 / res, 4)
            units_out.setdefault(uid, {})[an] = entry
            print(f"[OK] {uid}_{an}.webp: {len(frames)}f {m['w']}x{m['h']} ay={m['anchor_y']} fps={fps} k={k:.3f}")

    if make_shadow:
        sh_meta = build_contact_shadow(out_dir / "prop_shadow.webp")
        if cfg.get("wrap_under_units", False):
            meta.setdefault("fx", {})["prop_shadow"] = sh_meta
        print(f"[OK] prop_shadow.webp: {sh_meta['w']}x{sh_meta['h']}")

    save_json_atomic(mp, meta)
    if make_lineup:
        lineup_out = (check_dir or out_dir) / "lineup_units.jpg"
        res_p = build_lineup_chart(
            units_out,
            out_dir,
            lineup_out,
            tier_guides=cfg.get("height_tier_guides"),
            display_scale=float(cfg.get("lineup_scale", 1.0)),
        )
        if res_p:
            print(f"[OK] Lineup chart -> {res_p}")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Static idle & multi-cell sprite-sheet cutter")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True, help="Directory of raw chroma-keyed PNG/JPG images")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for WebP strips")
    ap.add_argument("--meta", type=Path, default=None, help="Output metadata JSON path (default <out>/frames.json)")
    ap.add_argument("--check", type=Path, default=None, help="Optional directory for checkerboard JPEGs & preview GIFs")
    ap.add_argument("--backup", type=Path, default=None, help="Optional legacy backup dir before overwriting WebPs")
    ap.add_argument("--only", default="", help="Comma-separated subset of unit IDs")
    ap.add_argument("--weapon-tune", type=Path, default=None, help="Optional weapon_tune.json config")
    ap.add_argument("--lineup", action="store_true", help="Generate side-by-side scale lineup chart")
    ap.add_argument("--shadow", action="store_true", help="Also generate soft radial prop_shadow.webp")
    args = ap.parse_args()

    cfg = load_json(args.config)
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    wconf = wt_mod.load_conf(args.weapon_tune) if args.weapon_tune else None
    run_build(
        cfg,
        args.raw,
        args.out,
        meta_path=args.meta,
        check_dir=args.check,
        backup_dir=args.backup,
        only=only,
        weapon_conf=wconf,
        make_lineup=args.lineup,
        make_shadow=args.shadow,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
