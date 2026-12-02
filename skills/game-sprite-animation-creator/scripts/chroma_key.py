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
) -> np.ndarray:
    """O(H*W) vectorized connected-component filter with single-dilate small-part rescue.

    Drops isolated chroma-video speckles while preserving valid detached features near the
    subject (e.g., thin spear tips, flying arrows, lifted hooves, embers, small companion units).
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
        big_u8 = keep[labels].astype(np.uint8)
        near = cv2.dilate(big_u8, kernel, iterations=1) > 0
        touch_ids = np.unique(labels[near & (labels > 0)])
        for cid in touch_ids:
            if not keep[cid] and stats[cid, cv2.CC_STAT_AREA] >= rescue_min_area:
                keep[cid] = True
    keep_mask = keep[labels]
    if pad_radius > 0:
        kp = max(3, int(pad_radius) * 2 + 1)
        k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kp, kp))
        keep_mask = cv2.dilate(keep_mask.astype(np.uint8), k_pad, iterations=1) > 0
    return np.where(keep_mask, alpha, 0.0)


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
    ink_edge_rgb: tuple[float, float, float] | None = None,
    ink_edge_strength: float = 0.45,
    erode_blur: bool = True,
    despeckle: bool = True,
) -> np.ndarray:
    """Unified chroma-key entry point returning uint8 HxWx4 RGBA.

    Set `pad_border > 0` (e.g. 12) for foreground covers or wide banners that touch the bottom
    or side edges of the image, preventing wrong border-median background estimation.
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
            despeckle=despeckle,
            min_area=min_area,
            rescue_radius=rescue_radius,
            rescue_min_area=rescue_min_area,
        )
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
            )
        alpha = np.where(alpha < 0.08, 0.0, alpha)
        out = np.zeros((src.shape[0], src.shape[1], 4), dtype=np.uint8)
        fg = alpha > 0.0
        out[..., :3] = np.where(fg[..., None], np.clip(out_rgb, 0, 255), 0).astype(np.uint8)
        out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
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
