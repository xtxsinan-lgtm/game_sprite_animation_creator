#!/usr/bin/env python3
"""Vectorized chroma-key extraction (magenta #FF00FF or green #00FF00) for sprites & AI videos.

Two production-proven modes:
  1. `linear_unmix` — Border-median background estimation + Euclidean RGB & chroma dual ramp +
     linear foreground color unmixing + spill suppression + optional outline-ink fringe pull.
     Ideal for crisp hand-drawn static sprites, 2x2/3x2 sprite sheets, and high-contrast ink video.
  2. `video_soft` — Saturation + chroma soft transition ramp with dark/neutral pixel protection,
     fast O(H*W) connected-component despeckle, vectorized single-dilate near-component rescue
     (keeps flying arrows, hooves, lance tips, sparks while deleting random H.264 noise),
     and semi-transparent edge despill.

CLI usage:
  python3 chroma_key.py input.png output.webp [--key magenta|green] [--mode video_soft|linear_unmix]
                        [--pad-border 0] [--depink] [--ink-edge 38,30,22]
  python3 chroma_key.py --tone-match-grid sheet_2x2.png sheet_matched.png [--rows 2 --cols 2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from _common import atomic_save_image, parse_hex_color, smoothstep


def _chroma_excess(rgb: np.ndarray, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (key_excess, sat, neutral_guard) for 'magenta' (#FF00FF) or 'green' (#00FF00)."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = cmax - cmin
    if key == "magenta":
        mn_rb = np.minimum(r, b)
        excess = mn_rb - g
        neutral = (r < 92.0) | (b < 92.0) | (sat < 40.0) | (g > 0.72 * mn_rb)
    elif key == "green":
        mx_rb = np.maximum(r, b)
        excess = g - mx_rb
        neutral = (g < 92.0) | (sat < 40.0) | (mx_rb > 0.72 * g)
    else:
        raise ValueError(f"Unsupported chroma key {key!r}; choose 'magenta' or 'green'")
    return excess, sat, neutral


def despeckle_with_rescue(
    alpha: np.ndarray,
    *,
    alpha_thr: float = 0.25,
    min_area: int = 120,
    min_area_frac: float = 0.0,
    rescue_radius: int = 22,
    rescue_min_area: int = 12,
    pad_radius: int = 0,
    max_hops: int = 1,
) -> np.ndarray:
    """O(H*W) vectorized connected-component filter with multi-hop small-part rescue.

    Drops isolated chroma-video speckles while preserving valid detached features near the
    subject (e.g., thin spear tips, flying arrows, lifted hooves, embers, small companion units).
    Setting `max_hops > 1` (e.g. 3) rescues weapon heads separated from the main body by a thin
    keyed-out shaft binding without resurrecting far-away stray debris.
    Never uses per-component Python image scans.
    """
    mask_u8 = (alpha > alpha_thr).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return alpha
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
    if areas.size == 0:
        return alpha
    thr = max(float(min_area), float(min_area_frac) * float(areas.max()))
    keep = np.zeros(num, dtype=bool)
    keep[1:] = areas >= thr
    if not keep.any():
        # Never wipe out a tiny valid FX sprite completely; keep the largest component.
        keep[1 + int(np.argmax(areas))] = True
    if rescue_radius > 0 and rescue_min_area > 0:
        ks = max(3, int(rescue_radius) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        hops = max(1, int(max_hops))
        for _ in range(hops):
            big_u8 = keep[labels].astype(np.uint8)
            near = cv2.dilate(big_u8, kernel, iterations=1) > 0
            touch_ids = np.unique(labels[near & (labels > 0)])
            changed = False
            for cid in touch_ids:
                if not keep[cid] and stats[cid, cv2.CC_STAT_AREA] >= rescue_min_area:
                    keep[cid] = True
                    changed = True
            if not changed:
                break
    keep_mask = keep[labels]
    if pad_radius > 0:
        kp = max(3, int(pad_radius) * 2 + 1)
        k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kp, kp))
        keep_mask = cv2.dilate(keep_mask.astype(np.uint8), k_pad, iterations=1) > 0
    return np.where(keep_mask, alpha, 0.0)


def strip_chroma_smears(
    rgba: np.ndarray,
    *,
    key: str = "magenta",
    protect_thin_metal: bool = True,
) -> np.ndarray:
    """Strip broad semi-transparent chroma-tinted motion smears while protecting thin metal rims.

    Broad (>= 5px eroded core) white-pink/pale-green AI slash smears are removed along with their
    2px fringe. When `protect_thin_metal=True`, thin 1-2px lavender/green chroma-bleed rims hugging
    opaque neutral metal blades/polearm heads have their chroma cast neutralized to grey instead of
    deleting the blade alpha.
    """
    if key not in ("magenta", "green"):
        raise ValueError(f"Unsupported chroma key {key!r}; choose 'magenta' or 'green'")
    out = rgba.copy()
    r = out[..., 0].astype(np.float32)
    g = out[..., 1].astype(np.float32)
    b = out[..., 2].astype(np.float32)
    al = out[..., 3]
    if key == "magenta":
        excess = np.minimum(r, b) - g
        smear = (al > 0) & (r > 150.0) & (b > 135.0) & (excess > 22.0)
    else:
        excess = g - np.maximum(r, b)
        smear = (al > 0) & (g > 150.0) & (excess > 22.0)
    if not np.any(smear):
        return out

    if protect_thin_metal:
        sm_u8 = smear.astype(np.uint8)
        broad_core = cv2.erode(sm_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        broad = np.zeros_like(smear)
        if np.any(broad_core):
            _, lab = cv2.connectedComponents(sm_u8, connectivity=8)
            ids = np.unique(lab[broad_core])
            broad = np.isin(lab, ids[ids > 0])
        thin_rim = smear & ~broad
        support = (al >= 200) & ~smear
        thin_rim &= cv2.dilate(support.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        broad = smear & ~thin_rim
        if np.any(thin_rim):
            near_rim = cv2.dilate(thin_rim.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
            if key == "magenta":
                thin_rim = thin_rim | (near_rim & (al > 0) & (al < 235) & (r > 125.0) & (b > 125.0) & (excess > 5.0))
                cap = np.clip(g + 4.0, 0.0, 255.0)
                out[..., 0] = np.where(thin_rim, np.minimum(r, cap), r).round().astype(np.uint8)
                out[..., 2] = np.where(thin_rim, np.minimum(b, cap), b).round().astype(np.uint8)
                r = out[..., 0].astype(np.float32)
                b = out[..., 2].astype(np.float32)
                excess = np.minimum(r, b) - g
            else:
                thin_rim = thin_rim | (near_rim & (al > 0) & (al < 235) & (g > 125.0) & (excess > 5.0))
                cap = np.clip(np.maximum(r, b) + 4.0, 0.0, 255.0)
                out[..., 1] = np.where(thin_rim, np.minimum(g, cap), g).round().astype(np.uint8)
                g = out[..., 1].astype(np.float32)
                excess = g - np.maximum(r, b)
        smear = broad

    if np.any(smear):
        if key == "magenta":
            rim_cand = (al > 0) & (al < 235) & (r > 125.0) & (b > 125.0) & (excess > 5.0)
        else:
            rim_cand = (al > 0) & (al < 235) & (g > 125.0) & (excess > 5.0)
        dil = cv2.dilate(smear.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        kill = smear | (dil & rim_cand)
        out[kill, 3] = 0
        out[kill, :3] = 0
    return out


def rescue_thin_dark_strokes(
    rgb: np.ndarray,
    rgba: np.ndarray,
    *,
    key: str = "magenta",
    max_w: int = 7,
    pale_w: int = 13,
    hop_px: int = 5,
    tint: tuple[float, float, float] = (78.0, 58.0, 42.0),
    tint_w: float = 0.40,
    floating_min_area: int = 300,
    floating_min_alpha: float = 0.65,
    roi: np.ndarray | None = None,
) -> np.ndarray:
    """Recover 2-4px thin shafts, bowstrings, cords, or pale metal tips eaten by H.264 chroma keying.

    Restricted strictly to:
      1. Thin structures that do not survive morphological opening at `max_w` (dark strokes) or
         `pale_w` (pale metal extensions growing from already-kept steel or rescued dark outlines),
         so solid body outlines are never thickened;
      2. Fragments tethered within <= 2 hops of `hop_px` to the kept silhouette (preventing detached
         released projectiles from being resurrected), dropping faint floating dashes;
      3. Filling enclosed <= 6px pinholes inside rescued strokes from kept neighbors.
    """
    if key != "magenta":
        return rgba
    pre_keep = rgba[..., 3] > 36
    if not np.any(pre_keep):
        return rgba
    a_f = rgb.astype(np.float32)
    h, w, _ = a_f.shape
    b_px = max(1, min(8, h // 4, w // 4))
    border = np.concatenate([
        a_f[:b_px].reshape(-1, 3), a_f[-b_px:].reshape(-1, 3),
        a_f[:, :b_px].reshape(-1, 3), a_f[:, -b_px:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    bg_ex = float(min(bg[0], bg[2]) - bg[1])
    if bg_ex < 60.0:
        return rgba
    r, g, b = a_f[..., 0], a_f[..., 1], a_f[..., 2]
    ex = np.minimum(r, b) - g
    dist_rb = (bg[0] - r) + (bg[2] - b)
    dark = (rgba[..., 3] < 200) & (ex < min(150.0, bg_ex * 0.68)) & (dist_rb > 75.0) & (r < 215.0) & (b < 195.0) & (g < 125.0)
    pale = (rgba[..., 3] < 200) & ~dark & (g >= 85.0) & (ex < bg_ex * 0.62)
    if roi is not None:
        dark &= roi
        pale &= roi
    if not np.any(dark | pale):
        return rgba

    u_d = (pre_keep | dark).astype(np.uint8)
    thin_d = dark & (cv2.morphologyEx(u_d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_w, max_w))) == 0)
    if np.any(pale):
        kr, kg, kb = rgba[..., 0].astype(np.float32), rgba[..., 1].astype(np.float32), rgba[..., 2].astype(np.float32)
        steel = (
            (rgba[..., 3] >= 200) & (kg >= 100.0)
            & (np.minimum(kr, kb) >= kg - 10.0) & (np.maximum(kr, kb) - kg < 90.0) & (np.abs(kr - kb) < 30.0)
        )
        seed = steel | thin_d
        for _ in range(3):
            seed = seed | (pale & (cv2.dilate(seed.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0))
        pale &= seed
    u_p = (pre_keep | dark | pale).astype(np.uint8)
    thin_p = pale & (cv2.morphologyEx(u_p, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pale_w, pale_w))) == 0)
    cand = thin_d | thin_p
    if not np.any(cand):
        return rgba

    al_c = np.clip((min(155.0, bg_ex * 0.70) - ex) / 85.0, 0.0, 1.0)
    al_c = np.where(cand, np.clip(al_c * 1.15, 0.0, 0.96), 0.0)
    am = np.maximum(al_c, 0.30)[..., None]
    unm = np.clip((a_f - (1.0 - am) * bg[None, None, :]) / am, 0.0, 255.0)
    spill = np.clip(np.minimum(unm[..., 0], unm[..., 2]) - unm[..., 1] - 2.0, 0.0, None)
    unm[..., 0] = np.clip(unm[..., 0] - spill * 0.85, 0.0, 255.0)
    unm[..., 2] = np.clip(unm[..., 2] - spill * 1.00, 0.0, 255.0)
    tw = np.where(thin_p, 0.0, tint_w)[..., None]
    stroke_rgb = np.clip(unm * (1.0 - tw) + np.array(tint, dtype=np.float32) * tw, 0.0, 255.0)
    cur_a = rgba[..., 3].astype(np.float32) / 255.0
    use = cand & (al_c > cur_a) & (al_c > 0.14)
    if not np.any(use):
        return rgba

    out = rgba.copy()
    out[..., :3] = np.where(use[..., None], stroke_rgb.round().astype(np.uint8), out[..., :3])
    out[..., 3] = np.where(use, np.clip(al_c * 255.0, 0, 255).round().astype(np.uint8), out[..., 3])
    new_mask = out[..., 3] > 36
    num, lab = cv2.connectedComponents(new_mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(num, dtype=bool)
    keep[np.unique(lab[pre_keep & new_mask])] = True
    keep[0] = False
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hop_px * 2 + 1, hop_px * 2 + 1))
    for _ in range(2):
        near = cv2.dilate(keep[lab].astype(np.uint8), ker, iterations=1) > 0
        ids = np.unique(lab[near & (lab > 0)])
        ids = ids[~keep[ids]]
        if ids.size == 0:
            break
        keep[ids] = True
    drop = use & ~keep[lab]

    un, ulab, ust, _ = cv2.connectedComponentsWithStats((use & ~drop).astype(np.uint8), connectivity=8)
    if un > 1:
        touch = np.zeros(un, dtype=bool)
        touch[np.unique(ulab[cv2.dilate(pre_keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0])] = True
        mean_a = np.bincount(ulab.ravel(), weights=al_c.ravel(), minlength=un) / np.maximum(ust[:, cv2.CC_STAT_AREA], 1)
        weak = ~touch & (ust[:, cv2.CC_STAT_AREA] < floating_min_area) & (mean_a < floating_min_alpha)
        weak[0] = False
        drop |= weak[ulab]
    out[drop] = rgba[drop]

    kept_use = use & ~drop
    if np.any(kept_use):
        solid = out[..., 3] > 40
        hn, hlab, hst, _ = cv2.connectedComponentsWithStats((~solid).astype(np.uint8), connectivity=4)
        small = np.zeros(hn, dtype=bool)
        small[1:] = hst[1:, cv2.CC_STAT_AREA] <= 6
        near_use = cv2.dilate(kept_use.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        hole = small[hlab] & ~solid & near_use
        if np.any(hole):
            wgt = solid.astype(np.float32)
            den = np.maximum(cv2.blur(wgt, (3, 3)), 1e-4)
            fill = np.stack([cv2.blur(out[..., c].astype(np.float32) * wgt, (3, 3)) / den for c in range(3)], axis=-1)
            out[..., :3] = np.where(hole[..., None], np.clip(fill, 0, 255).round().astype(np.uint8), out[..., :3])
            out[..., 3] = np.where(hole, 224, out[..., 3])
    return out


def key_linear_unmix(
    rgb: np.ndarray,
    *,
    key: str = "magenta",
    border_px: int = 6,
    ink_edge_rgb: tuple[float, float, float] | None = (38.0, 30.0, 22.0),
    ink_edge_strength: float = 0.45,
    erode_blur: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Border-estimated linear color unmixing chroma key. Returns float32 (rgb 0..255, alpha 0..1)."""
    a = rgb.astype(np.float32)
    h, w, _ = a.shape
    b = max(1, min(border_px, h // 4, w // 4))
    border = np.concatenate([
        a[:b].reshape(-1, 3),
        a[-b:].reshape(-1, 3),
        a[:, :b].reshape(-1, 3),
        a[:, -b:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    dist = np.sqrt(((a - bg) ** 2).sum(axis=-1))
    alpha = smoothstep(dist, 48.0, 122.0)

    if key == "magenta":
        excess = np.minimum(a[..., 0], a[..., 2]) - a[..., 1]
        bg_excess = float(min(bg[0], bg[2]) - bg[1])
    elif key == "green":
        excess = a[..., 1] - np.maximum(a[..., 0], a[..., 2])
        bg_excess = float(bg[1] - max(bg[0], bg[2]))
    else:
        raise ValueError(f"Unsupported chroma key {key!r}")

    if bg_excess > 110.0:
        alpha_u = np.clip(1.0 - (excess - 6.0) / (bg_excess - 6.0) * 1.16, 0.0, 1.0)
        alpha = np.minimum(alpha, alpha_u)

    alpha_raw = alpha.copy()
    if erode_blur:
        al_im = Image.fromarray((alpha * 255.0).clip(0, 255).astype(np.uint8))
        al_im = al_im.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.6))
        alpha = np.asarray(al_im, dtype=np.float32) / 255.0

    # Unmix using pre-erosion blend fraction to avoid over-subtracting key color into opposite tint.
    am = np.maximum(alpha_raw, 0.18)[..., None]
    out_rgb = np.clip((a - (1.0 - am) * bg[None, None, :]) / am, 0.0, 255.0)

    if key == "magenta":
        spill = np.clip(np.minimum(out_rgb[..., 0], out_rgb[..., 2]) - out_rgb[..., 1] - 4.0, 0.0, None)
        out_rgb[..., 0] -= spill * 0.82
        out_rgb[..., 2] -= spill * 0.96
    else:
        spill = np.clip(out_rgb[..., 1] - np.maximum(out_rgb[..., 0], out_rgb[..., 2]) - 4.0, 0.0, None)
        out_rgb[..., 1] -= spill * 0.92

    if ink_edge_rgb is not None and ink_edge_strength > 0.0:
        edge = np.clip((0.88 - alpha) / 0.88, 0.0, 1.0)[..., None]
        ink = np.asarray(ink_edge_rgb, dtype=np.float32)[None, None, :]
        out_rgb = out_rgb * (1.0 - ink_edge_strength * edge) + ink * (ink_edge_strength * edge)

    return np.clip(out_rgb, 0.0, 255.0), np.clip(alpha, 0.0, 1.0)


def key_video_soft(
    rgb: np.ndarray,
    *,
    key: str = "magenta",
    bg_excess_thr: float = 36.0,
    bg_sat_thr: float = 52.0,
    ramp_hi: float = 50.0,
    ramp_span: float = 34.0,
    despeckle: bool = True,
    min_area: int = 120,
    rescue_radius: int = 22,
    rescue_min_area: int = 12,
) -> np.ndarray:
    """Vectorized soft chroma key tuned for H.264/MP4 AI video frames. Returns uint8 HxWx4 RGBA."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    excess, sat, neutral = _chroma_excess(rgb, key)

    if key == "magenta":
        is_bg = (excess > bg_excess_thr) & (sat > bg_sat_thr) & (r > 105.0) & (b > 105.0)
    else:
        is_bg = (excess > bg_excess_thr) & (sat > bg_sat_thr) & (g > 105.0)

    alpha = np.clip((ramp_hi - excess) / max(1.0, ramp_span), 0.0, 1.0)
    alpha = np.where(is_bg, 0.0, alpha)
    alpha = np.where(neutral, 1.0, alpha)

    if despeckle:
        alpha = despeckle_with_rescue(
            alpha,
            alpha_thr=0.15,
            min_area=min_area,
            rescue_radius=rescue_radius,
            rescue_min_area=rescue_min_area,
        )

    # Despill semi-transparent fringe AND a 2px outer boundary of the opaque mask
    # (eliminates YUV 4:2:0 H.264/MP4 chroma subsampling bleed onto dark ink outlines
    # while keeping interior unit colors completely untouched).
    opaque_u8 = (alpha >= 0.98).astype(np.uint8)
    inner_u8 = cv2.erode(opaque_u8, np.ones((5, 5), np.uint8), iterations=1)
    fringe = (alpha > 0.0) & (inner_u8 == 0)
    r_out, g_out, b_out = r, g, b
    if key == "magenta":
        cap = g + 14.0
        hit = fringe & (r > cap) & (b > cap)
        r_out = np.where(hit, np.minimum(r, cap + 0.18 * (r - cap)), r)
        b_out = np.where(hit, np.minimum(b, cap + 0.18 * (b - cap)), b)
    else:
        cap = np.maximum(r, b) + 14.0
        hit = fringe & (g > cap)
        g_out = np.where(hit, np.minimum(g, cap + 0.18 * (g - cap)), g)

    alpha = np.where(alpha < 0.04, 0.0, alpha)
    out = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    fg = alpha > 0.0
    out[..., 0] = np.where(fg, np.clip(r_out, 0, 255), 0).astype(np.uint8)
    out[..., 1] = np.where(fg, np.clip(g_out, 0, 255), 0).astype(np.uint8)
    out[..., 2] = np.where(fg, np.clip(b_out, 0, 255), 0).astype(np.uint8)
    out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return out


def key_chroma(
    rgb: np.ndarray,
    *,
    key: str = "magenta",
    mode: str = "video_soft",
    pad_border: int = 0,
    min_area: int = 120,
    min_area_frac: float = 0.0,
    rescue_radius: int = 22,
    rescue_min_area: int = 12,
    rescue_hops: int = 1,
    ink_edge_rgb: tuple[float, float, float] | None = None,
    ink_edge_strength: float = 0.45,
    erode_blur: bool = True,
    despeckle: bool = True,
    strip_smears: bool = False,
    protect_thin_metal: bool = True,
    rescue_thin_dark: bool = False,
    thin_stroke_tint: tuple[float, float, float] = (78.0, 58.0, 42.0),
) -> np.ndarray:
    """Unified chroma-key entry point returning uint8 HxWx4 RGBA.

    Set `pad_border > 0` (e.g. 12) for foreground covers or wide banners that touch the bottom
    or side edges of the image, preventing wrong border-median background estimation.
    Optional thin-weapon safeguards (`strip_smears`, `protect_thin_metal`, `rescue_thin_dark`,
    `rescue_hops=3`) preserve 2-4px polearm/bow/spear shafts and pale steel heads under H.264 4:2:0.
    """
    src = rgb
    if pad_border > 0:
        top_c = np.median(rgb[:max(1, min(4, rgb.shape[0]))].reshape(-1, 3), axis=0)
        padded = np.empty((rgb.shape[0] + 2 * pad_border, rgb.shape[1] + 2 * pad_border, 3), dtype=rgb.dtype)
        padded[:] = top_c
        padded[pad_border:-pad_border, pad_border:-pad_border] = rgb
        src = padded

    if mode == "video_soft":
        out = key_video_soft(
            src,
            key=key,
            despeckle=despeckle and (rescue_hops <= 1),
            min_area=min_area,
            rescue_radius=rescue_radius,
            rescue_min_area=rescue_min_area,
        )
        if strip_smears:
            out = strip_chroma_smears(out, key=key, protect_thin_metal=protect_thin_metal)
        if despeckle and rescue_hops > 1:
            al = despeckle_with_rescue(
                out[..., 3].astype(np.float32) / 255.0,
                alpha_thr=0.15,
                min_area=min_area,
                min_area_frac=min_area_frac,
                rescue_radius=rescue_radius,
                rescue_min_area=rescue_min_area,
                pad_radius=1,
                max_hops=rescue_hops,
            )
            fg = al > 0.04
            out = out.copy()
            out[..., 3] = np.where(fg, np.clip(al * 255.0, 0, 255), 0).astype(np.uint8)
            out[..., :3] = np.where(fg[..., None], out[..., :3], 0)
        if rescue_thin_dark:
            out = rescue_thin_dark_strokes(src, out, key=key, tint=thin_stroke_tint)
    elif mode == "linear_unmix":
        out_rgb, alpha = key_linear_unmix(
            src,
            key=key,
            ink_edge_rgb=ink_edge_rgb,
            ink_edge_strength=ink_edge_strength,
            erode_blur=erode_blur,
        )
        if despeckle:
            alpha = despeckle_with_rescue(
                alpha,
                alpha_thr=0.36,
                min_area=min_area,
                min_area_frac=min_area_frac,
                rescue_radius=rescue_radius,
                rescue_min_area=rescue_min_area,
                pad_radius=2,
                max_hops=rescue_hops,
            )
        alpha = np.where(alpha < 0.08, 0.0, alpha)
        out = np.zeros((src.shape[0], src.shape[1], 4), dtype=np.uint8)
        fg = alpha > 0.0
        out[..., :3] = np.where(fg[..., None], np.clip(out_rgb, 0, 255), 0).astype(np.uint8)
        out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        if strip_smears:
            out = strip_chroma_smears(out, key=key, protect_thin_metal=protect_thin_metal)
        if rescue_thin_dark:
            out = rescue_thin_dark_strokes(src, out, key=key, tint=thin_stroke_tint)
    else:
        raise ValueError(f"Unknown key mode {mode!r}; choose 'video_soft' or 'linear_unmix'")

    if pad_border > 0:
        out = out[pad_border:-pad_border, pad_border:-pad_border].copy()
        e = min(3, out.shape[0] // 4, out.shape[1] // 4)
        if e > 0:
            out[-e:] = out[-e - 1:-e]
            out[:, :e] = out[:, e:e + 1]
            out[:, -e:] = out[:, -e - 1:-e]
    return out


def depink_translucent(
    rgba: np.ndarray,
    *,
    tint: tuple[float, float, float] = (214.0, 178.0, 118.0),
    fade: float = 0.45,
    max_alpha: float = 1.0,
) -> np.ndarray:
    """Recolor pink-contaminated translucent FX (dust/smoke/foliage haze) from magenta sheets."""
    a = rgba.astype(np.float32)
    rgb, al = a[..., :3], a[..., 3] / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    p = (
        np.clip((b - g + 40.0) / 30.0, 0.0, 1.0)
        * np.clip((r - g - 30.0) / 20.0, 0.0, 1.0)
        * (al <= max_alpha)
    )
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    t = np.asarray(tint, dtype=np.float32)
    t_lum = max(1e-3, float(0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]))
    rec = np.clip(t[None, None, :] * (lum / t_lum)[..., None], 0.0, 255.0)
    rgb_out = rgb * (1.0 - p[..., None]) + rec * p[..., None]
    al_out = al * (1.0 - fade * p)
    return np.dstack([rgb_out, al_out * 255.0]).round().clip(0, 255).astype(np.uint8)


def tone_match_grid_cells(rgb: np.ndarray, rows: int = 2, cols: int = 2, fg_dist: float = 150.0) -> np.ndarray:
    """Equalize foreground RGB mean across cells of an AI sprite sheet to kill frame-to-frame flicker."""
    a = rgb.astype(np.float32)
    h, w, _ = a.shape
    bg = np.median(np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3)], axis=0), axis=0)
    dist = np.sqrt(((a - bg) ** 2).sum(axis=-1))
    fg = dist > fg_dist
    cells = [
        (slice(r * h // rows, (r + 1) * h // rows), slice(c * w // cols, (c + 1) * w // cols))
        for r in range(rows)
        for c in range(cols)
    ]
    means = []
    valid = []
    for ys, xs in cells:
        m_fg = fg[ys, xs]
        if int(m_fg.sum()) >= 20:
            means.append(a[ys, xs][m_fg].mean(axis=0))
            valid.append(True)
        else:
            means.append(np.ones(3, dtype=np.float32))
            valid.append(False)
    valid_means = [m for m, ok in zip(means, valid) if ok]
    if len(valid_means) < 2:
        return rgb.copy()
    target = np.mean(valid_means, axis=0)
    out = a.copy()
    for (ys, xs), m, ok in zip(cells, means, valid):
        if not ok:
            continue
        gain = np.clip(target / np.maximum(m, 1.0), 0.78, 1.28)
        wgt = np.clip((dist[ys, xs] - 60.0) / 90.0, 0.0, 1.0)[..., None]
        out[ys, xs] = a[ys, xs] * (1.0 - wgt) + np.clip(a[ys, xs] * gain, 0.0, 255.0) * wgt
    return out.round().clip(0, 255).astype(np.uint8)


def measure_chroma_spill(rgba: np.ndarray, key: str = "magenta", excess_thr: float = 55.0) -> dict[str, float]:
    """Return semi-transparent fraction (%) and residual chroma-spill pixel fraction (%) on visible fg."""
    al = rgba[..., 3]
    semi_pct = float(((al > 0) & (al < 240)).mean() * 100.0)
    vis = al > 128
    if not vis.any():
        return {"semi_pct": semi_pct, "spill_pct": 0.0, "opaque_pct": 0.0}
    r = rgba[..., 0][vis].astype(np.float32)
    g = rgba[..., 1][vis].astype(np.float32)
    b = rgba[..., 2][vis].astype(np.float32)
    excess = (np.minimum(r, b) - g) if key == "magenta" else (g - np.maximum(r, b))
    spill_pct = float((excess > excess_thr).mean() * 100.0)
    opaque_pct = float((al >= 240).mean() * 100.0)
    return {"semi_pct": round(semi_pct, 3), "spill_pct": round(spill_pct, 4), "opaque_pct": round(opaque_pct, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Vectorized chroma-key & sheet tone-matching CLI")
    ap.add_argument("src", type=Path, help="Input RGB image")
    ap.add_argument("dst", type=Path, help="Output RGBA image (or tone-matched RGB sheet)")
    ap.add_argument("--key", choices=["magenta", "green"], default="magenta")
    ap.add_argument("--mode", choices=["video_soft", "linear_unmix"], default="video_soft")
    ap.add_argument("--pad-border", type=int, default=0, help="Pad border px before key (for edge-touching art)")
    ap.add_argument("--min-area", type=int, default=120)
    ap.add_argument("--rescue-radius", type=int, default=22)
    ap.add_argument("--no-despeckle", action="store_true")
    ap.add_argument("--ink-edge", default="", help="Optional edge tint '#RRGGBB' or 'R,G,B' for linear_unmix")
    ap.add_argument("--depink", action="store_true", help="Recolor pink-mixed translucent dust/smoke pixels")
    ap.add_argument("--depink-tint", default="#D6B276")
    ap.add_argument("--tone-match-grid", action="store_true", help="Equalize per-cell tones in a grid sheet instead of keying")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()

    rgb = np.asarray(Image.open(args.src).convert("RGB"))
    if args.tone_match_grid:
        out = tone_match_grid_cells(rgb, rows=args.rows, cols=args.cols)
        atomic_save_image(Image.fromarray(out, "RGB"), args.dst)
        print(f"[OK] Tone-matched {args.rows}x{args.cols} grid -> {args.dst}")
        return 0

    ink = parse_hex_color(args.ink_edge) if args.ink_edge else None
    rgba = key_chroma(
        rgb,
        key=args.key,
        mode=args.mode,
        pad_border=args.pad_border,
        min_area=args.min_area,
        rescue_radius=args.rescue_radius,
        ink_edge_rgb=ink,
        despeckle=not args.no_despeckle,
    )
    if args.depink and args.key == "magenta":
        rgba = depink_translucent(rgba, tint=parse_hex_color(args.depink_tint))
    save_kw = {"quality": args.quality, "method": 4} if args.dst.suffix.lower() == ".webp" else {}
    atomic_save_image(Image.fromarray(rgba, "RGBA"), args.dst, **save_kw)
    stats = measure_chroma_spill(rgba, key=args.key)
    print(f"[OK] Keyed {args.src.name} -> {args.dst} {rgba.shape[1]}x{rgba.shape[0]} {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
