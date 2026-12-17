#!/usr/bin/env python3
"""Continuous per-channel linear affine RGB calibration (c_out = gain * c + bias).

Eliminates brightness and green/magenta tint shifts introduced by H.264/YUV420 video compression
and chroma despill so video-sliced strips blend seamlessly into static shipped `idle.webp` sprites
(typically reducing RGB mean drift from ~8-15 down to ~0.0-1.2).

No piecewise kinks or LUT discontinuities — strictly smooth linear affine mapping per channel.

CLI usage:
  python3 color_affine.py src.webp ref_idle.webp out.webp [--gain-range 0.85,1.15] [--bias-range -18,18]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from _common import atomic_save_image


def fit_affine_color(
    src_rgba: np.ndarray,
    ref_rgba: np.ndarray,
    *,
    offset_xy: tuple[int, int] | None = None,
    alpha_thr: int = 200,
    min_pixels: int = 80,
    min_std: float = 6.0,
    gain_bounds: tuple[float, float] = (0.85, 1.15),
    bias_bounds: tuple[float, float] = (-18.0, 18.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel (gain, bias) mapping src_rgba foreground statistics to ref_rgba.

    If `offset_xy=(ox, oy)` is provided (position of src top-left inside ref frame), fits on
    spatially overlapping opaque pixels; otherwise fits on global opaque foreground distributions.
    """
    gains = np.ones(3, dtype=np.float32)
    biases = np.zeros(3, dtype=np.float32)
    g_lo, g_hi = float(gain_bounds[0]), float(gain_bounds[1])
    b_lo, b_hi = float(bias_bounds[0]), float(bias_bounds[1])

    if offset_xy is not None:
        ox, oy = int(offset_xy[0]), int(offset_xy[1])
        rh, rw = src_rgba.shape[:2]
        H, W = ref_rgba.shape[:2]
        sx0, sy0 = max(0, -ox), max(0, -oy)
        dx0, dy0 = max(0, ox), max(0, oy)
        cw = min(rw - sx0, W - dx0)
        ch = min(rh - sy0, H - dy0)
        if cw <= 4 or ch <= 4:
            return gains, biases
        sc = src_rgba[sy0:sy0 + ch, sx0:sx0 + cw]
        rc = ref_rgba[dy0:dy0 + ch, dx0:dx0 + cw]
        mask = (sc[..., 3] > alpha_thr) & (rc[..., 3] > alpha_thr)
        if int(mask.sum()) < min_pixels:
            return gains, biases
        sp = sc[mask, :3].astype(np.float32)
        rp = rc[mask, :3].astype(np.float32)
    else:
        sm = src_rgba[..., 3] > alpha_thr
        rm = ref_rgba[..., 3] > alpha_thr
        if int(sm.sum()) < min_pixels or int(rm.sum()) < min_pixels:
            return gains, biases
        sp = src_rgba[sm, :3].astype(np.float32)
        rp = ref_rgba[rm, :3].astype(np.float32)

    for c in range(3):
        s_mu, s_sd = float(sp[:, c].mean()), float(sp[:, c].std())
        r_mu, r_sd = float(rp[:, c].mean()), float(rp[:, c].std())
        g = (r_sd / s_sd) if s_sd > min_std else 1.0
        g = float(np.clip(g, g_lo, g_hi))
        b = float(np.clip(r_mu - g * s_mu, b_lo, b_hi))
        gains[c] = g
        biases[c] = b
    return gains, biases


def apply_affine_color(rgba: np.ndarray, gains: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """Apply continuous per-channel linear affine transform to opaque/semi-transparent pixels."""
    out = rgba.astype(np.float32)
    fg = out[..., 3:4] > 0.0
    rgb = np.clip(out[..., :3] * gains[None, None, :] + biases[None, None, :], 0.0, 255.0)
    out[..., :3] = np.where(fg, rgb, 0.0)
    return out.round().clip(0, 255).astype(np.uint8)


def interpolate_affine(
    gain_a: np.ndarray,
    bias_a: np.ndarray,
    gain_b: np.ndarray,
    bias_b: np.ndarray,
    u: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuously interpolate dual-endpoint linear affine RGB transforms at progress u in [0, 1].

    Used for A -> B state transition and morph strips so frame 0 matches source sprite A and the
    final frame matches target sprite B with zero piecewise color kinks.
    """
    t = float(np.clip(u, 0.0, 1.0))
    ga = np.asarray(gain_a, dtype=np.float32)
    ba = np.asarray(bias_a, dtype=np.float32)
    gb = np.asarray(gain_b, dtype=np.float32)
    bb = np.asarray(bias_b, dtype=np.float32)
    return (1.0 - t) * ga + t * gb, (1.0 - t) * ba + t * bb


def color_mean_drift(
    src_rgba: np.ndarray,
    ref_rgba: np.ndarray,
    alpha_thr: int = 200,
    overlap_only: bool = False,
    min_pixels: int = 80,
) -> dict[str, float]:
    """Measure per-channel & max absolute RGB mean difference on opaque foreground pixels.

    When `overlap_only=True` and shapes match, restricts measurement to spatially overlapping
    opaque pixels so thin eroded outlines or moving props (e.g., an unrolled scroll) do not
    skew the true color-calibration residual.
    """
    sm = src_rgba[..., 3] > alpha_thr
    rm = ref_rgba[..., 3] > alpha_thr
    if overlap_only and src_rgba.shape[:2] == ref_rgba.shape[:2]:
        both = sm & rm
        if int(both.sum()) >= min_pixels:
            diff = src_rgba[both, :3].astype(np.float32).mean(axis=0) - ref_rgba[both, :3].astype(np.float32).mean(axis=0)
            return {
                "dr": round(float(diff[0]), 2),
                "dg": round(float(diff[1]), 2),
                "db": round(float(diff[2]), 2),
                "max_abs": round(float(np.abs(diff).max()), 2),
            }
    if not sm.any() or not rm.any():
        return {"dr": 0.0, "dg": 0.0, "db": 0.0, "max_abs": 0.0}
    diff = src_rgba[sm, :3].astype(np.float32).mean(axis=0) - ref_rgba[rm, :3].astype(np.float32).mean(axis=0)
    return {
        "dr": round(float(diff[0]), 2),
        "dg": round(float(diff[1]), 2),
        "db": round(float(diff[2]), 2),
        "max_abs": round(float(np.abs(diff).max()), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Continuous linear affine RGB calibration CLI")
    ap.add_argument("src", type=Path, help="Input RGBA image or sprite strip")
    ap.add_argument("ref", type=Path, help="Reference idle RGBA image")
    ap.add_argument("dst", type=Path, help="Output calibrated RGBA image")
    ap.add_argument("--gain-range", default="0.85,1.15")
    ap.add_argument("--bias-range", default="-18,18")
    ap.add_argument("--alpha-thr", type=int, default=200)
    ap.add_argument("--quality", type=int, default=88)
    args = ap.parse_args()

    g_lo, g_hi = (float(x) for x in args.gain_range.split(","))
    b_lo, b_hi = (float(x) for x in args.bias_range.split(","))
    src = np.asarray(Image.open(args.src).convert("RGBA"))
    ref = np.asarray(Image.open(args.ref).convert("RGBA"))
    before = color_mean_drift(src, ref, alpha_thr=args.alpha_thr)
    gains, biases = fit_affine_color(
        src, ref, alpha_thr=args.alpha_thr, gain_bounds=(g_lo, g_hi), bias_bounds=(b_lo, b_hi)
    )
    cal = apply_affine_color(src, gains, biases)
    after = color_mean_drift(cal, ref, alpha_thr=args.alpha_thr)
    save_kw = {"quality": args.quality, "method": 4} if args.dst.suffix.lower() == ".webp" else {}
    atomic_save_image(Image.fromarray(cal, "RGBA"), args.dst, **save_kw)
    print(
        f"[OK] {args.src.name} -> {args.dst} "
        f"gain={np.round(gains, 4).tolist()} bias={np.round(biases, 2).tolist()} "
        f"drift_max {before['max_abs']} -> {after['max_abs']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
