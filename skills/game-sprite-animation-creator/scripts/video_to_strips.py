#!/usr/bin/env python3
"""Unified AI-video-to-WebP sprite strip slicer & atomic publisher (SSOT).

Supports all 4 production animation architectures using shared `chroma_key`, `color_affine`,
and `qa_sprite_loops` modules:

  1. `state-machine` (V3 8-clip Map Token):
       3 videos per unit (`<uid>_move.mp4`, `<uid>_ready.mp4`, `<uid>_work.mp4`) ->
       `idle` (exact crisp shipped S0 padded to union canvas!), `ready`,
       `ready_to_move`, `move`, `move_to_idle`, `ready_to_work`, `work`, `work_to_idle`.
       Features pixel-exact frame-0 registration (±3px alpha L1), closed-loop pose+velocity
       search ranked by the locomotion QA gate, phase-matched stop exit frame, motion-weighted
       transition sampling (60% time + 40% arc length), continuous affine RGB calibration,
       and keyed `.npz` caching.

  2. `combat` (2x HiDPI Battlefield Loops & Actions):
       Restores exact `1.0 / sc_plate` resolution (from `plates_manifest.json` or explicit scale),
       optional L1 cyclic gallop period search (`endpoint=False`, zero duplicate wrap frame),
       ground baseline `(anchor_x, anchor_y)` anchored to frame 0 (`idle`), affine RGB calibration,
       optional thin-weapon protection & `release` metadata, multi-row WebP `cols` wrap (>16383 px),
       and `scale: 0.5` (configurable `--res`).

  3. `transition` (Active-Window A->B Combat Transitions & Fall Clips):
       Foreground-union L1 energy active motion window detection (skips frozen head/tail padding),
       thin metal/polearm shaft protection + broad chroma-smear stripping, dual-endpoint continuous
       linear affine RGB calibration (`g(u) = (1-u)*g_A + u*g_B`), multi-row WebP auto-wrapping,
       and built-in offline QA telemetry (endpoint RGB drift, chroma spill, dead-frame run).

  4. `morph` (Dual-Keyframe State-Transition Strips, e.g. unpack/pack, deploy/stow):
       Auto-detects active motion span (or honors manual `[start, end]`), calibrates RGB to the
       static start or end sprite, crops tightly around ONLY the `[first, last]` endpoint union
       (ignoring stray exiting particles/creatures), and exports `{cx, cy, ref_w_frac}` for exact
       1:1 runtime alignment onto the static target sprite.

CLI usage:
  python3 video_to_strips.py state-machine --specs specs.json --videos videos/ --idle-dir prod/
      --meta prod/unit_frames.json --stage stage/ [--sheets sheets/ --cache rgba/ --publish dst/ --backup bak/]
  python3 video_to_strips.py combat --config combat_cut.json --videos videos/ --idle-dir prod/
      --plates-manifest plates/plates_manifest.json --out prod/ --meta prod/combat_frames.json
  python3 video_to_strips.py morph --config morph_cut.json --videos videos/ --ref-dir prod/
      --out prod/ --meta prod/morph_frames.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from _common import (
    atomic_copy_file,
    atomic_save_image,
    load_json,
    make_contact_grid,
    read_video_rgb,
    resize_premult,
    save_json_atomic,
)
from chroma_key import key_chroma, measure_chroma_spill
from color_affine import apply_affine_color, color_mean_drift, fit_affine_color, interpolate_affine
import qa_sprite_loops as qa

WEBP_MAX_W = 16383


def _chroma_fg_mask_small(rgb: np.ndarray, key: str = "magenta") -> np.ndarray:
    """Fast foreground mask on downscaled RGB video frames for active-window detection."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if key == "magenta":
        return (r < 178.0) | (b < 178.0) | (np.minimum(r, b) - g < 48.0)
    if key == "green":
        return (g < 178.0) | (g - np.maximum(r, b) < 48.0)
    raise ValueError(f"Unsupported chroma key {key!r}; choose 'magenta' or 'green'")


def detect_transition_window(
    frames_rgb: list[np.ndarray],
    n_frames: int,
    *,
    key: str = "magenta",
) -> tuple[int, int]:
    """Locate active motion window [f_start, f_end] for short A->B transitions via foreground L1 energy.

    Skips static frozen head/tail frames where AI video lingers on the first/last plate so the
    extracted strip starts moving immediately and settles crisply on the target pose.
    """
    n = len(frames_rgb)
    if n <= n_frames + 2:
        return (0, max(0, n - 1))
    sm = [cv2.resize(f, (320, 180)).astype(np.float32) for f in frames_rgb]
    fg_union = np.zeros((180, 320), dtype=bool)
    for rgb in sm:
        fg_union |= _chroma_fg_mask_small(rgb, key=key)
    if int(fg_union.sum()) < 80:
        return (0, n - 1)

    diffs = np.zeros(n, dtype=np.float32)
    for k in range(1, n):
        diffs[k] = float(np.abs(sm[k][fg_union] - sm[k - 1][fg_union]).mean())
    d_max = float(diffs.max())
    if d_max < 1.0:
        return (0, n - 1)

    thr = max(1.2, 0.08 * d_max)
    active = np.where(diffs >= thr)[0]
    if active.size == 0:
        return (0, n - 1)
    # Include 1 frame before onset (exact source pose) and 1 frame after settling (exact target pose)
    sa = max(0, int(active[0]) - 1)
    sb = min(n - 1, int(active[-1]) + 1)
    if sb - sa < n_frames - 1:
        mid = (sa + sb) // 2
        half = (n_frames - 1) // 2
        sa = max(0, min(n - n_frames, mid - half))
        sb = min(n - 1, sa + n_frames - 1)
    return (sa, sb)


def detect_fall_window(
    frames_rgb: list[np.ndarray],
    n_frames: int,
    *,
    key: str = "magenta",
) -> tuple[int, int]:
    """Locate active foreground span [f_start, f_end] for one-shot fall / death clips."""
    n = len(frames_rgb)
    if n <= n_frames + 2:
        return (0, max(0, n - 1))
    sm = [cv2.resize(f, (320, 180)).astype(np.float32) for f in frames_rgb]
    fg_union = np.zeros((180, 320), dtype=bool)
    for rgb in sm:
        fg_union |= _chroma_fg_mask_small(rgb, key=key)
    if int(fg_union.sum()) < 80:
        return (0, max(0, n - 2))
    end_ref = sm[n - 2]
    se = n - 2
    for k in range(n - 3, int(n * 0.28), -1):
        if float(np.abs(sm[k][fg_union] - end_ref[fg_union]).mean()) > 4.0:
            se = min(n - 1, k + 3)
            break
    st_ref = sm[0]
    sa = 0
    for k in range(1, min(int(n * 0.25), max(1, se - n_frames))):
        if float(np.abs(sm[k][fg_union] - st_ref[fg_union]).mean()) > 4.0:
            sa = max(0, k - 2)
            break
    return (sa, min(n - 1, max(sa + n_frames - 1, se)))


def count_dead_frames(frames_rgba: list[np.ndarray], diff_thr: float = 0.8) -> int:
    """Count maximum consecutive near-identical frames (foreground RGB L1 diff < diff_thr)."""
    max_run = 0
    cur = 0
    for k in range(1, len(frames_rgba)):
        a0, a1 = frames_rgba[k - 1], frames_rgba[k]
        m = (a0[..., 3] > 32) | (a1[..., 3] > 32)
        if not np.any(m):
            continue
        diff = float(np.abs(a1[m, :3].astype(np.float32) - a0[m, :3].astype(np.float32)).mean())
        if diff < diff_thr:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 0
    return max_run


def build_release_meta(
    release_cfg: dict[str, Any] | None,
    cx_on_plate: float,
    foot_y_on_plate: float,
    sc_plate: float,
    n_frames: int,
) -> dict[str, Any] | None:
    """Convert raw video plate release coords {frame, at:[x,y], deg} to anchor-relative strip px."""
    if not release_cfg:
        return None
    frame = int(release_cfg["frame"])
    if not (0 <= frame < n_frames):
        raise ValueError(f"release.frame={frame} outside valid strip range 0..{n_frames - 1}")
    at = release_cfg["at"]
    return {
        "deg": float(release_cfg.get("deg", 0.0)),
        "frame": frame,
        "x": round((float(at[0]) - float(cx_on_plate)) / float(sc_plate), 1),
        "y": round((float(foot_y_on_plate) - float(at[1])) / float(sc_plate), 1),
    }


def pack_frames_grid(
    frames_rgba: list[np.ndarray],
    *,
    max_strip_w: int = WEBP_MAX_W,
    wrap_cols: int = 6,
) -> tuple[np.ndarray, int]:
    """Pack equal-sized RGBA frames into 1xN strip or multi-row grid when width exceeds max_strip_w."""
    n = len(frames_rgba)
    if n == 0:
        raise ValueError("pack_frames_grid requires at least 1 frame")
    fh, fw = frames_rgba[0].shape[:2]
    cols = 0
    if fw * n > max_strip_w:
        cols = max(1, min(int(wrap_cols), max(1, max_strip_w // max(1, fw))))
        rows = (n + cols - 1) // cols
        canvas = np.zeros((fh * rows, fw * cols, 4), dtype=np.uint8)
        for i, fr in enumerate(frames_rgba):
            c, r = i % cols, i // cols
            canvas[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw] = fr
    else:
        canvas = np.zeros((fh, fw * n, 4), dtype=np.uint8)
        for i, fr in enumerate(frames_rgba):
            canvas[:, i * fw:(i + 1) * fw] = fr
    return canvas, cols


def alpha_diff(a: np.ndarray, b: np.ndarray) -> float:
    aa = a[..., 3].astype(np.float32) / 255.0
    ba = b[..., 3].astype(np.float32) / 255.0
    denom = max(1.0, float(np.maximum(aa, ba).sum()))
    return float(np.abs(aa - ba).sum() / denom)


def premult_diff(a: np.ndarray, b: np.ndarray) -> float:
    aa = a[..., 3:4].astype(np.float32) / 255.0
    ba = b[..., 3:4].astype(np.float32) / 255.0
    pa = a[..., :3].astype(np.float32) * aa / 255.0
    pb = b[..., :3].astype(np.float32) * ba / 255.0
    union = max(1.0, float(np.maximum(aa, ba).sum()))
    ad = float(np.abs(aa - ba).sum() / union)
    cd = float(np.abs(pa - pb).sum() / max(1.0, union * 3.0))
    return ad + 0.8 * cd


def active_bounds_alpha(small: np.ndarray, thr: float = 0.015) -> tuple[int, int]:
    """Skip leading/trailing near-identical padding frames inside a keyed RGBA clip."""
    n = len(small)
    t0 = next((i for i in range(1, max(2, n // 2)) if alpha_diff(small[0], small[i]) > thr), min(2, n - 1))
    t1 = next((i for i in range(n - 2, max(0, n // 2), -1) if alpha_diff(small[-1], small[i]) > thr), max(0, n - 3))
    lo, hi = max(1, t0 - 1), min(n - 2, t1 + 1)
    return (lo, hi) if hi > lo + 4 else (0, n - 1)


def active_bounds_rgb(frames_rgb: list[np.ndarray], step_thr: float = 0.35, end_thr: float = 0.80) -> tuple[int, int]:
    """Find active motion span [start, end] on raw RGB video frames for morph clips."""
    n = len(frames_rgb)
    small = [cv2.resize(f, (320, 180)).astype(np.float32) for f in frames_rgb]
    diffs = np.array([float(np.abs(small[i + 1] - small[i]).mean()) for i in range(n - 1)])
    d0 = np.array([float(np.abs(small[i] - small[0]).mean()) for i in range(n)])
    dn = np.array([float(np.abs(small[i] - small[-1]).mean()) for i in range(n)])
    s_idx = 0
    for i in range(n - 1):
        if diffs[i] > step_thr or d0[i] > end_thr:
            s_idx = max(0, i - 2)
            break
    e_idx = n - 1
    for i in range(n - 1, 0, -1):
        if diffs[i - 1] > step_thr or dn[i] > end_thr:
            e_idx = min(n - 1, i + 2)
            break
    return (s_idx, e_idx) if (e_idx - s_idx) >= 12 else (0, n - 1)


def sample_transition(
    i_start: int, i_end: int, target_n: int, motion: list[float], mode: str = "mid"
) -> list[int]:
    """Sample target_n strictly increasing indices in [i_start, i_end), blending 60% time + 40% motion.

    mode:
      - 'mid'  : interior midpoints ((k + 0.5) / n)
      - 'start': anchored at i_start (k / n) for idle -> loop entry (r2m / r2w)
      - 'both' : anchored at both i_start and i_end-1 (k / (n - 1)) for loop -> settled idle exit (m2i / w2i)
    """
    if i_end <= i_start:
        return [max(0, i_start)]
    avail = i_end - i_start
    if avail <= target_n:
        return list(range(i_start, i_end))
    segs = [0.6 + 0.4 * (motion[min(k, len(motion) - 1)] * 12.0) for k in range(i_start, i_end)]
    cum = np.cumsum([0.0] + segs)
    total = float(cum[-1])
    picks: list[int] = []
    for k in range(target_n):
        if mode == "start":
            frac = k / float(target_n)
        elif mode == "both":
            frac = (k / float(target_n - 1)) if target_n > 1 else 0.0
        else:
            frac = (k + 0.5) / float(target_n)
        target_c = frac * total
        idx = int(np.searchsorted(cum, target_c, side="left")) - 1
        idx = max(0, min(avail - 1, idx))
        picks.append(i_start + idx)
    if mode == "both":
        picks[0] = i_start
        picks[-1] = i_end - 1
        for k in range(1, len(picks)):
            if picks[k] <= picks[k - 1]:
                picks[k] = picks[k - 1] + 1
        for k in range(len(picks) - 2, -1, -1):
            if picks[k] >= picks[k + 1]:
                picks[k] = picks[k + 1] - 1
        return [max(i_start, min(i_end - 1, p)) for p in picks]
    out: list[int] = []
    for p in picks:
        if out and p <= out[-1]:
            p = out[-1] + 1
        if p < i_end:
            out.append(p)
    return out or [i_start]


def find_best_cyclic_span_rgb(frames_rgb: list[np.ndarray], s0: int, e0: int, min_p: int = 12, max_p: int = 32) -> tuple[int, int]:
    """Find sharpest cyclic gallop/loop period [a, b] inside [s0, e0] using pose+velocity L1."""
    small = [cv2.resize(f, (256, 144)).astype(np.float32) for f in frames_rgb]
    n = len(small)
    e0 = min(e0, n - 1)
    p_hi = min(max_p, max(min_p, e0 - s0 - 1))
    best = (1e18, s0, min(e0, s0 + min(20, max(4, e0 - s0))))
    for a in range(s0, max(s0 + 1, e0 - min_p)):
        for p in range(min_p, p_hi + 1):
            b = a + p
            if b > e0:
                break
            d = float(np.abs(small[a] - small[b]).mean())
            if a + 1 < n and b + 1 < n:
                d += 0.6 * float(np.abs(small[a + 1] - small[b + 1]).mean())
            if d < best[0]:
                best = (d, a, b)
    return (best[1], best[2])


def key_video_cached(
    mp4_path: Path,
    *,
    cache_npz: Path | None = None,
    key: str = "magenta",
    key_mode: str = "linear_unmix",
    min_frames: int = 16,
    min_area: int = 140,
    min_area_frac: float = 0.003,
    rescue_radius: int = 14,
    rescue_min_area: int = 18,
    ink_edge_rgb: tuple[float, float, float] | None = (38.0, 30.0, 22.0),
    rekey: bool = False,
) -> np.ndarray:
    """Decode & key every frame of mp4_path, returning cropped union TxHxWx4 uint8 RGBA."""
    if cache_npz is not None and cache_npz.is_file() and not rekey:
        return np.load(cache_npz)["A"]
    frames = read_video_rgb(mp4_path, min_frames=min_frames)
    keyed = [
        key_chroma(
            f,
            key=key,
            mode=key_mode,
            min_area=min_area,
            min_area_frac=min_area_frac,
            rescue_radius=rescue_radius,
            rescue_min_area=rescue_min_area,
            ink_edge_rgb=ink_edge_rgb if key_mode == "linear_unmix" else None,
        )
        for f in frames
    ]
    A = np.stack(keyed, axis=0)
    union = (A[..., 3] > 32).any(axis=0)
    ys, xs = np.where(union)
    if xs.size == 0:
        raise RuntimeError(f"{mp4_path}: empty foreground across all {len(frames)} keyed frames")
    x0, x1 = max(0, int(xs.min()) - 4), min(A.shape[2], int(xs.max()) + 5)
    y0, y1 = max(0, int(ys.min()) - 4), min(A.shape[1], int(ys.max()) + 5)
    A_crop = A[:, y0:y1, x0:x1]
    if cache_npz is not None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, A=A_crop, crop=np.array([x0, y0, x1, y1], dtype=np.int32))
    return A_crop


def register_f0_to_idle(f0: np.ndarray, idle_rgba: np.ndarray, refine_px: int = 3) -> tuple[float, int, int]:
    """Find scale `s` and integer offset `(ox, oy)` aligning video frame 0 onto idle_rgba pixel-for-pixel.

    Evaluates multiple scale hypotheses (width, height, mean, hard/soft area ratios + coarse/fine bracket)
    and both bbox-bottom and alpha-centroid initial anchors against exact union alpha L1 error, so thin
    eroded spear/banner tips cannot corrupt scale or offset.
    """
    pys, pxs = np.where(idle_rgba[..., 3] > 127)
    vys, vxs = np.where(f0[..., 3] > 127)
    if pxs.size == 0 or vxs.size == 0:
        raise RuntimeError("register_f0_to_idle: empty opaque mask in idle or video frame 0")
    ph, pw = int(pys.max() - pys.min() + 1), int(pxs.max() - pxs.min() + 1)
    vh, vw = int(vys.max() - vys.min() + 1), int(vxs.max() - vxs.min() + 1)
    s_h, s_w = ph / max(1.0, vh), pw / max(1.0, vw)
    s_a = float(np.sqrt(pxs.size / max(1.0, vxs.size)))
    s_as = float(np.sqrt(idle_rgba[..., 3].astype(np.float64).sum() / max(1.0, f0[..., 3].astype(np.float64).sum())))

    H, W = idle_rgba.shape[:2]
    pa_f = idle_rgba[..., 3].astype(np.float32)
    pa_sum = float(pa_f.sum())
    px_mid, py_bot = (pxs.min() + pxs.max()) * 0.5, float(pys.max())
    px_mean, py_mean = float(pxs.mean()), float(pys.mean())

    def eval_scale(s: float, rpx: int, ds: int = 1) -> tuple[float, int, int]:
        rw, rh = max(1, int(round(f0.shape[1] * s))), max(1, int(round(f0.shape[0] * s)))
        rf0 = resize_premult(f0, rw, rh)
        ra_f = rf0[..., 3].astype(np.float32)
        ry, rx = np.where(ra_f > 127)
        if rx.size == 0:
            return (1e18, 0, 0)
        anchors = {
            (int(round(px_mid - (rx.min() + rx.max()) * 0.5)), int(round(py_bot - ry.max()))),
            (int(round(px_mean - float(rx.mean()))), int(round(py_mean - float(ry.mean())))),
        }
        if ds > 1:
            pa_d = pa_f[::ds, ::ds]
            ra_d = ra_f[::ds, ::ds]
            pa_ds = float(pa_d.sum())
            ra_ds = float(ra_d.sum())
            Hd, Wd = pa_d.shape
            rhd, rwd = ra_d.shape
            best = (1e18, 0, 0)
            tested: set[tuple[int, int]] = set()
            for ox0, oy0 in anchors:
                oxd0, oyd0 = int(round(ox0 / ds)), int(round(oy0 / ds))
                for dy in range(-rpx, rpx + 1):
                    for dx in range(-rpx, rpx + 1):
                        oxd, oyd = oxd0 + dx, oyd0 + dy
                        if (oxd, oyd) in tested:
                            continue
                        tested.add((oxd, oyd))
                        sx0, sy0 = max(0, -oxd), max(0, -oyd)
                        dx0, dy0 = max(0, oxd), max(0, oyd)
                        cw, ch = min(rwd - sx0, Wd - dx0), min(rhd - sy0, Hd - dy0)
                        if cw <= 0 or ch <= 0:
                            continue
                        sub_p = pa_d[dy0:dy0 + ch, dx0:dx0 + cw]
                        sub_r = ra_d[sy0:sy0 + ch, sx0:sx0 + cw]
                        err = float(np.abs(sub_r - sub_p).sum() + (pa_ds - sub_p.sum()) + (ra_ds - sub_r.sum()))
                        if err < best[0]:
                            best = (err, oxd * ds, oyd * ds)
            return best
        ra_sum = float(ra_f.sum())
        best = (1e18, 0, 0)
        tested = set()
        for ox0, oy0 in anchors:
            for dy in range(-rpx, rpx + 1):
                for dx in range(-rpx, rpx + 1):
                    ox, oy = ox0 + dx, oy0 + dy
                    if (ox, oy) in tested:
                        continue
                    tested.add((ox, oy))
                    sx0, sy0 = max(0, -ox), max(0, -oy)
                    dx0, dy0 = max(0, ox), max(0, oy)
                    cw, ch = min(rw - sx0, W - dx0), min(rh - sy0, H - dy0)
                    if cw <= 0 or ch <= 0:
                        continue
                    sub_p = pa_f[dy0:dy0 + ch, dx0:dx0 + cw]
                    sub_r = ra_f[sy0:sy0 + ch, sx0:sx0 + cw]
                    err = float(np.abs(sub_r - sub_p).sum() + (pa_sum - sub_p.sum()) + (ra_sum - sub_r.sum()))
                    if err < best[0]:
                        best = (err, ox, oy)
        return best

    seeds = [s_w, s_h, 0.5 * (s_w + s_h), s_a, s_as]
    lo, hi = min(seeds) * 0.97, max(seeds) * 1.03
    coarse_cands = sorted({round(x, 5) for x in seeds + list(np.linspace(lo, hi, 11))})
    ds_coarse = 2 if max(H, W) >= 240 else 1
    best_coarse = (1e18, s_h)
    for sc in coarse_cands:
        e, _, _ = eval_scale(sc, rpx=max(2, refine_px), ds=ds_coarse)
        if e < best_coarse[0]:
            best_coarse = (e, sc)

    sb = best_coarse[1]
    fine_cands = sorted({round(x, 5) for x in [sb, s_w, s_h] if abs(x - sb) / max(1e-6, sb) < 0.03} | {
        round(float(x), 5) for x in np.linspace(sb * 0.985, sb * 1.015, 11)
    })
    best = (1e18, sb, 0, 0)
    for sf in fine_cands:
        e, ox, oy = eval_scale(sf, rpx=max(3, refine_px), ds=1)
        if e < best[0]:
            best = (e, sf, ox, oy)
    return (float(best[1]), int(best[2]), int(best[3]))


def pick_move_indices(A: np.ndarray, spec: dict[str, Any]) -> dict[str, Any]:
    """Extract ready_to_move + closed seamless move loop + phase-matched move_to_idle."""
    n = len(A)
    ds = 4 if min(A.shape[1], A.shape[2]) >= 160 else 2
    small = A[:, ::ds, ::ds]
    mot = [alpha_diff(small[i], small[i + 1]) for i in range(n - 1)]
    t0, t1 = active_bounds_alpha(small, thr=0.018)

    span = max(12, t1 - t0)
    w0 = min(max(t0 + 1, n - 18), t0 + max(4, int(span * 0.20)))
    w1 = max(w0 + 8, t1 - max(4, int(span * 0.20)))
    w1 = min(w1, n - 2)
    pmin_cfg, pmax_cfg = spec.get("period_range", [12, 36])
    pmax = min(int(pmax_cfg), max(6, w1 - w0 - 1))
    pmin = min(int(pmin_cfg), max(4, pmax - 2))
    lower_from = float(spec.get("lower_from", qa.DEFAULT_LOWER_FROM))
    is_gallop = bool(spec.get("gallop_exempt", False))
    move_step = max(1.0, float(spec.get("move_step", 2.5)))
    fixed_n = spec.get("move_frames")

    cands = []
    step_i = 2 if (w1 - w0) > 28 else 1
    for i in range(w0, max(w0 + 1, w1 - pmin), step_i):
        for j in range(i + pmin, min(i + pmax, w1) + 1):
            sc = premult_diff(small[i], small[j]) + 0.7 * premult_diff(small[min(i + 1, n - 1)], small[min(j + 1, n - 1)])
            mid = (i + j) // 2
            if alpha_diff(small[i], small[mid]) < 0.03:
                continue
            cands.append((sc, i, j))
    if not cands:
        # Fallback to widest center slice if motion is unusually subtle
        cands.append((0.0, w0, max(w0 + 4, min(w1, w0 + pmin))))
    cands.sort(key=lambda x: x[0])

    best_pick = None
    for sc, li, lj in cands[:12]:
        period = max(2, lj - li)
        if fixed_n:
            nloop = int(fixed_n)
        else:
            nloop = int(np.clip(round(period / move_step), 8, 11))
            if period < 14:
                nloop = max(6, min(8, period))
        lidx = [int(round(li + k * period / nloop)) for k in range(nloop)]
        alphas = [small[min(k, n - 1), ..., 3].astype(np.float32) / 255.0 for k in lidx]
        m = qa.loop_metrics(alphas, lower_from=lower_from)
        v = qa.loop_violations(m, check_height=not is_gallop)
        pen = 0.0 if not v else (1.0 + max(0.0, qa.DEFAULT_LEGS_MIN - min(m["legs"])) * 4.0)
        key = (pen, sc + 0.0005 * abs(li - (w0 + 10)))
        if best_pick is None or key < best_pick[0]:
            best_pick = (key, li, lj, lidx, sc, m, v)
            if pen == 0.0:
                break

    assert best_pick is not None
    _, li, lj, lidx, loop_sc, m, v = best_pick
    period = lj - li
    exit_lo = max(lj, w1 - period - 6)
    exit_hi = min(t1 - 4, w1 + 10)
    if exit_hi <= exit_lo:
        ks = lj
    else:
        ks = min(
            range(exit_lo, exit_hi + 1),
            key=lambda k: premult_diff(small[lidx[0]], small[k]) + 0.6 * premult_diff(small[min(lidx[0] + 1, n - 1)], small[min(k + 1, n - 1)]),
        )

    fps = int(spec.get("move_fps", 10))
    n_r2m = int(spec.get("r2m_frames", 7 if fps >= 12 else (6 if fps >= 10 else 5)))
    n_m2i = int(spec.get("m2i_frames", 6 if fps >= 12 else 5))
    return {
        "ready_to_move": {"fps": fps, "loop": False, "src": sample_transition(t0, li, n_r2m, mot, mode="start")},
        "move": {"fps": fps, "loop": True, "src": lidx},
        "move_to_idle": {"fps": fps, "loop": False, "src": sample_transition(ks, min(n, t1 + 1), n_m2i, mot, mode="both")},
        "_debug": {
            "h_spread": round(m["height_spread"], 3),
            "ks": ks,
            "legs_min": round(min(m["legs"]), 3),
            "loop": [li, lj],
            "loop_sc": round(loop_sc, 3),
            "t0": t0,
            "t1": t1,
            "upper_max": round(max(m["upper"]), 3),
            "violations": v,
        },
    }


def pick_ready_indices(A: np.ndarray, spec: dict[str, Any]) -> dict[str, Any]:
    """Sample gentle full-cycle living-idle loop starting and ending seamlessly on S0."""
    n = len(A)
    ds = 4 if min(A.shape[1], A.shape[2]) >= 160 else 2
    small = A[:, ::ds, ::ds]
    t0, t1 = active_bounds_alpha(small, thr=0.004)
    if t1 - t0 < max(8, n // 3):
        t0, t1 = 0, n - 1
    n_fr = int(spec.get("ready_frames", 8))
    idx = [int(round(t0 + k * (t1 - t0) / n_fr)) for k in range(n_fr)]
    return {
        "ready": {"fps": int(spec.get("ready_fps", 6)), "loop": True, "src": idx},
        "_debug": {"close": round(premult_diff(small[idx[-1]], small[idx[0]]), 3), "t0": t0, "t1": t1},
    }


def pick_work_indices(A: np.ndarray, spec: dict[str, Any]) -> dict[str, Any]:
    """Extract ready_to_work + closed work loop + phase-matched work_to_idle."""
    n = len(A)
    ds = 4 if min(A.shape[1], A.shape[2]) >= 160 else 2
    small = A[:, ::ds, ::ds]
    mot = [alpha_diff(small[i], small[i + 1]) for i in range(n - 1)]
    t0, t1 = active_bounds_alpha(small, thr=0.014)
    # Restrict search to the genuinely active non-idle span (prevents locking onto a long resting tail).
    dev0 = [alpha_diff(small[0], small[k]) for k in range(n)]
    peak = max(dev0) if dev0 else 0.0
    act = [k for k, d in enumerate(dev0) if d >= max(0.015, 0.25 * peak)]
    if len(act) >= 14:
        a0, a1 = act[0], act[-1]
        t0 = max(t0, max(0, a0 - 6))
        t1 = min(t1, min(n - 1, a1 + 10))
        w0, w1 = a0, min(a1, n - 2)
    else:
        span = max(12, t1 - t0)
        w0 = min(max(t0 + 1, n - 18), t0 + max(4, int(span * 0.20)))
        w1 = max(w0 + 8, t1 - max(4, int(span * 0.20)))
        w1 = min(w1, n - 2)
    pmin = min(18, max(4, (w1 - w0) // 2))
    pmax = min(60, max(pmin + 1, w1 - w0))
    min_mid = max(0.02, 0.15 * peak)
    # Opt-in (spec "work_min_cover", 0..1): for one-shot "performance" work videos, force the loop to span
    # at least that fraction of the active action instead of latching onto a short quiet sub-cycle.
    cover = float(spec.get("work_min_cover", 0) or 0)
    if cover > 0 and len(act) >= 14:
        w0, w1 = t0, min(t1, n - 2)
        pmin = max(pmin, min(int(cover * (act[-1] - act[0])), w1 - w0 - 2))
        pmax = max(pmax, w1 - w0)

    best = None
    best_fallback = None
    for i in range(w0, max(w0 + 1, w1 - pmin)):
        for j in range(i + pmin, min(i + pmax, w1) + 1):
            sc = premult_diff(small[i], small[j]) + 0.6 * premult_diff(small[min(i + 1, n - 1)], small[min(j + 1, n - 1)])
            if best_fallback is None or sc < best_fallback[0]:
                best_fallback = (sc, i, j)
            step = max(1, (j - i) // 6)
            mid_max = max(alpha_diff(small[i], small[k]) for k in range(i + 1, j, step))
            if mid_max < min_mid:
                continue
            if best is None or sc < best[0]:
                best = (sc, i, j)
    chosen = best if best is not None else best_fallback
    loop_sc, li, lj = chosen if chosen is not None else (0.0, w0, w1)
    n_work = int(spec.get("work_frames", (12 if cover > 0 else (8 if (lj - li) <= 34 else 10))))
    w_idx = [int(round(li + k * max(1, lj - li) / n_work)) for k in range(n_work)]
    exit_lo = max(lj, w1 - (lj - li) - 6)
    exit_hi = min(t1 - 4, w1 + 10)
    ks = lj if exit_hi <= exit_lo else min(range(exit_lo, exit_hi + 1), key=lambda k: premult_diff(small[w_idx[0]], small[k]))
    fps = int(spec.get("work_fps", 6))
    return {
        "ready_to_work": {"fps": fps, "loop": False, "src": sample_transition(t0, li, 5, mot, mode="start")},
        "work": {"fps": fps, "loop": True, "src": w_idx},
        "work_to_idle": {"fps": fps, "loop": False, "src": sample_transition(ks, min(n, t1 + 1), 5, mot, mode="both")},
        "_debug": {"ks": ks, "loop": [li, lj], "loop_sc": round(loop_sc, 3), "t0": t0, "t1": t1},
    }


def save_strip_row_qc(uid: str, kind: str, strips_dir: Path, u_meta: dict[str, Any], out_jpg: Path) -> None:
    clips = ["ready_to_move", "move", "move_to_idle"] if kind == "move" else (
        ["ready"] if kind == "ready" else ["ready_to_work", "work", "work_to_idle"]
    )
    rows_im = []
    for c in clips:
        if c not in u_meta:
            continue
        p = strips_dir / f"{uid}_{c}.webp"
        if not p.is_file():
            continue
        st = Image.open(p).convert("RGBA")
        comp = Image.alpha_composite(Image.new("RGBA", st.size, (226, 214, 186, 255)), st).convert("RGB")
        dr = ImageDraw.Draw(comp)
        w, h, nf = u_meta[c]["w"], u_meta[c]["h"], u_meta[c]["frames"]
        for i in range(nf):
            dr.line([(i * w, 0), (i * w, h)], fill=(150, 130, 100), width=1)
            dr.text((i * w + 3, 2), f"{c[:3]}{i}", fill=(40, 28, 16))
        rows_im.append((f"{c} ({nf}f@{u_meta[c]['fps']}fps)", comp))
    if not rows_im:
        return
    mw = max(im.width for _, im in rows_im)
    th = sum(im.height + 18 for _, im in rows_im)
    canvas = Image.new("RGB", (mw, th), (42, 34, 26))
    dr = ImageDraw.Draw(canvas)
    y = 0
    for lbl, im in rows_im:
        dr.text((6, y + 2), f"{uid} | {lbl}", fill=(242, 230, 200))
        canvas.paste(im, (0, y + 18))
        y += im.height + 18
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, "JPEG", quality=88)


def cmd_state_machine(args: argparse.Namespace) -> int:
    raw_specs = load_json(args.specs)
    specs = raw_specs["units"] if isinstance(raw_specs.get("units"), dict) else {k: v for k, v in raw_specs.items() if not k.startswith("_")}
    prod_meta = load_json(args.meta) if args.meta.is_file() else {}
    uids = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else sorted(specs.keys())
    kinds = ["move", "ready", "work"] if args.kind == "all" else [args.kind]
    args.stage.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    stage_meta: dict[str, Any] = {}

    for uid in uids:
        if uid not in specs:
            raise KeyError(f"Unknown unit ID {uid!r} not in {args.specs}")
        spec = specs[uid]
        idle_p = args.idle_dir / f"{uid}_idle.webp"
        if not idle_p.is_file():
            raise FileNotFoundError(f"Missing shipped idle sprite: {idle_p}")
        idle_im = np.asarray(Image.open(idle_p).convert("RGBA"))
        im_meta = (prod_meta.get(uid) or {}).get("idle") or {
            "w": idle_im.shape[1], "h": idle_im.shape[0], "anchor_x": 0.5, "anchor_y": 0.98, "facing": int(spec.get("facing", 1)),
        }
        W0, H0 = int(im_meta["w"]), int(im_meta["h"])
        idle_f0 = idle_im[:, :W0, :]

        use_kinds = ["move", "ready", "work"] if args.publish else kinds
        loaded, reg, picks = {}, {}, {}
        pad_l = pad_t = pad_r = pad_b = 0

        for kind in use_kinds:
            mp4 = args.videos / f"{uid}_{kind}.mp4"
            if not mp4.is_file():
                continue
            cache_p = (args.cache / f"{uid}_{kind}.npz") if args.cache else None
            A = key_video_cached(
                mp4, cache_npz=cache_p, key=args.key, key_mode=args.key_mode,
                min_frames=args.min_frames, rekey=args.rekey,
            )
            s, ox, oy = register_f0_to_idle(A[0], idle_f0)
            rw, rh = max(1, int(round(A.shape[2] * s))), max(1, int(round(A.shape[1] * s)))
            pk = pick_move_indices(A, spec) if kind == "move" else (pick_ready_indices(A, spec) if kind == "ready" else pick_work_indices(A, spec))
            rf0 = resize_premult(A[0], rw, rh)
            gain, bias = fit_affine_color(rf0, idle_f0, offset_xy=(ox, oy), alpha_thr=210, gain_bounds=(0.82, 1.22), bias_bounds=(-24.0, 24.0))
            loaded[kind] = A
            reg[kind] = (s, ox, oy, rw, rh, gain, bias)
            picks[kind] = pk

            picked_set: set[int] = set()
            for cname, cinfo in pk.items():
                if not cname.startswith("_"):
                    picked_set.update(cinfo["src"])
            for si in sorted(picked_set):
                rf = resize_premult(A[si], rw, rh)
                ys, xs = np.where(rf[..., 3] > 28)
                if xs.size:
                    pad_l = max(pad_l, -(ox + int(xs.min())) + 1)
                    pad_t = max(pad_t, -(oy + int(ys.min())) + 1)
                    pad_r = max(pad_r, (ox + int(xs.max()) + 1) - W0 + 1)
                    pad_b = max(pad_b, (oy + int(ys.max()) + 1) - H0 + 1)

        if not loaded:
            print(f"[SKIP] {uid}: no videos found in {args.videos}")
            continue

        pad_l = min(pad_l, args.max_pad_xy)
        pad_t = min(pad_t, args.max_pad_xy)
        pad_r = min(pad_r, args.max_pad_xy)
        pad_b = min(pad_b, args.max_pad_bottom)
        Wn, Hn = W0 + pad_l + pad_r, H0 + pad_t + pad_b
        ax_n = round((float(im_meta["anchor_x"]) * W0 + pad_l) / Wn, 4)
        ay_n = round((float(im_meta["anchor_y"]) * H0 + pad_t) / Hn, 4)
        facing = int(im_meta.get("facing", 1))
        ref_w, ref_h = int(im_meta.get("ref_w", W0)), int(im_meta.get("ref_h", H0))

        u_meta: dict[str, Any] = {}
        # Always preserve exact crisp original S0 idle padded into unified canvas!
        idle_cv = np.zeros((Hn, Wn, 4), dtype=np.uint8)
        idle_cv[pad_t:pad_t + H0, pad_l:pad_l + W0] = idle_f0
        atomic_save_image(Image.fromarray(idle_cv, "RGBA"), args.stage / f"{uid}_idle.webp", quality=92, method=4)
        u_meta["idle"] = {
            "anchor_x": ax_n, "anchor_y": ay_n, "facing": facing, "fps": 1,
            "frames": 1, "h": Hn, "loop": False, "ref_h": ref_h, "ref_w": ref_w, "w": Wn,
        }

        # Preserve any un-regenerated clips padded onto the new union canvas
        for cname, cm in sorted((prod_meta.get(uid) or {}).items()):
            if not isinstance(cm, dict) or cname == "idle" or any(cname in picks[k] for k in loaded):
                continue
            old_p = args.idle_dir / f"{uid}_{cname}.webp"
            if not old_p.is_file() or (int(cm["w"]), int(cm["h"])) != (W0, H0):
                continue
            old_st = np.asarray(Image.open(old_p).convert("RGBA"))
            on = int(cm["frames"])
            new_st = np.zeros((Hn, Wn * on, 4), dtype=np.uint8)
            for fi in range(on):
                new_st[pad_t:pad_t + H0, fi * Wn + pad_l:fi * Wn + pad_l + W0] = old_st[:, fi * W0:(fi + 1) * W0]
            atomic_save_image(Image.fromarray(new_st, "RGBA"), args.stage / f"{uid}_{cname}.webp", quality=90, method=4)
            u_meta[cname] = {**cm, "anchor_x": ax_n, "anchor_y": ay_n, "h": Hn, "w": Wn}

        dbg_all: dict[str, Any] = {}
        for kind in sorted(loaded.keys()):
            A = loaded[kind]
            s, ox, oy, rw, rh, gain, bias = reg[kind]
            pk = picks[kind]
            dbg_all[kind] = {**pk.get("_debug", {}), "color_gain": np.round(gain, 4).tolist(), "color_bias": np.round(bias, 2).tolist()}
            for cname in sorted(pk.keys()):
                if cname.startswith("_"):
                    continue
                cinfo = pk[cname]
                src_ids = cinfo["src"]
                strip = np.zeros((Hn, Wn * len(src_ids), 4), dtype=np.uint8)
                for fi, si in enumerate(src_ids):
                    rf = apply_affine_color(resize_premult(A[si], rw, rh), gain, bias)
                    px, py = ox + pad_l, oy + pad_t
                    sx0, sy0 = max(0, -px), max(0, -py)
                    dx0, dy0 = max(0, px), max(0, py)
                    cw, ch = min(rw - sx0, Wn - dx0), min(rh - sy0, Hn - dy0)
                    if cw > 0 and ch > 0:
                        strip[dy0:dy0 + ch, fi * Wn + dx0:fi * Wn + dx0 + cw] = rf[sy0:sy0 + ch, sx0:sx0 + cw]
                atomic_save_image(Image.fromarray(strip, "RGBA"), args.stage / f"{uid}_{cname}.webp", quality=args.quality, method=4)
                entry = {
                    "anchor_x": ax_n, "anchor_y": ay_n, "facing": facing,
                    "fps": int(cinfo["fps"]), "frames": len(src_ids), "h": Hn,
                    "loop": bool(cinfo["loop"]), "w": Wn,
                }
                if cname == "ready":
                    entry["ref_h"], entry["ref_w"] = ref_h, ref_w
                u_meta[cname] = entry
            if args.sheets:
                save_strip_row_qc(uid, kind, args.stage, u_meta, args.sheets / f"{uid}_{kind}_qc.jpg")

        stage_meta[uid] = u_meta
        total_kb = sum((args.stage / f"{uid}_{c}.webp").stat().st_size for c in u_meta) / 1024.0
        report[uid] = {"canvas": [Wn, Hn], "debug": dbg_all, "old_canvas": [W0, H0], "pad": [pad_l, pad_t, pad_r, pad_b], "total_kb": round(total_kb, 1)}
        print(f"[OK] {uid}: {W0}x{H0}->{Wn}x{Hn} clips={sorted(u_meta.keys())} {total_kb:.0f}KB")

    save_json_atomic(args.stage / "unit_frames.json", stage_meta)
    save_json_atomic(args.stage / "build_report.json", report)

    if args.publish:
        dst_dir: Path = args.publish
        dst_meta_p = args.publish_meta or (dst_dir / "unit_frames.json")
        dst_meta = load_json(dst_meta_p) if dst_meta_p.is_file() else {}
        for uid in sorted(stage_meta.keys()):
            for cname in sorted(stage_meta[uid].keys()):
                fn = f"{uid}_{cname}.webp"
                atomic_copy_file(args.stage / fn, dst_dir / fn, backup_dir=args.backup)
            dst_meta[uid] = stage_meta[uid]
        if args.backup and dst_meta_p.is_file():
            from _common import backup_once
            backup_once(dst_meta_p, args.backup)
        save_json_atomic(dst_meta_p, dst_meta)
        print(f"[PUBLISHED] {len(stage_meta)} unit(s) atomically -> {dst_dir}")
    return 0


def cmd_combat(args: argparse.Namespace) -> int:
    cfg = load_json(args.config)
    clips = cfg["clips"] if isinstance(cfg, dict) and "clips" in cfg else cfg
    plates_mf = load_json(args.plates_manifest).get("plates", {}) if (args.plates_manifest and args.plates_manifest.is_file()) else {}
    meta = load_json(args.meta) if args.meta.is_file() else {"units": {}}
    units_m = meta["units"] if "units" in meta and isinstance(meta["units"], dict) else meta
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    qc_rows = []

    for item in clips:
        uid, clip = str(item["uid"]), str(item["clip"])
        cid = f"{uid}_{clip}"
        if only and uid not in only and cid not in only:
            continue
        mp4 = args.videos / item.get("video", f"{cid}.mp4")
        if not mp4.is_file():
            print(f"[SKIP] missing {mp4}")
            continue
        raw = read_video_rgb(mp4, min_frames=args.min_frames)
        idle_p = args.idle_dir / f"{uid}_idle.webp"
        idle_im = Image.open(idle_p).convert("RGBA")
        idle_rgba = np.asarray(idle_im)
        if "sc_plate" in item:
            sc_plate = float(item["sc_plate"])
        elif uid in plates_mf:
            sc_plate = float(plates_mf[uid]["sc_plate"])
        else:
            sc_plate = min(float(args.fallback_max_w) / idle_im.width, float(args.fallback_max_h) / idle_im.height)

        n_frames = int(item.get("frames", 10))
        fps = int(item.get("fps", 12))
        loop = bool(item.get("loop", True))
        cyclic = bool(item.get("cyclic_refine", False))
        s0 = max(0, int(item.get("window_start", max(0, len(raw) // 6))))
        e0 = min(len(raw) - 1, int(item.get("window_end", len(raw) - max(1, len(raw) // 8))))
        overrides = item.get("frame_overrides")
        if overrides and len(overrides) == n_frames and max(overrides) < len(raw):
            sa, sb = int(min(overrides)), int(max(overrides))
            idxs = [int(i) for i in overrides]
        elif cyclic:
            sa, sb = find_best_cyclic_span_rgb(raw, s0, e0, min_p=int(item.get("min_period", 12)), max_p=int(item.get("max_period", 30)))
            idxs = np.linspace(sa, sb, n_frames, endpoint=False).round().astype(int).tolist()
        else:
            sa, sb = s0, e0
            idxs = np.linspace(sa, sb, n_frames, endpoint=not loop).round().astype(int).tolist()

        key_kw = {
            "key": args.key,
            "mode": args.key_mode,
            "strip_smears": bool(item.get("strip_smears", False)),
            "protect_thin_metal": bool(item.get("protect_thin_metal", True)),
            "rescue_thin_dark": bool(item.get("rescue_thin_dark", False)),
            "rescue_hops": int(item.get("rescue_hops", 3 if item.get("protect_thin_metal") and item.get("strip_smears") else 1)),
        }
        k0 = key_chroma(raw[0], **key_kw)
        gains, biases = fit_affine_color(k0, idle_rgba, alpha_thr=200, gain_bounds=(0.85, 1.15), bias_bounds=(-18.0, 18.0))
        ys0, xs0 = np.where(k0[..., 3] > 30)
        if xs0.size == 0:
            raise RuntimeError(f"{cid}: frame 0 empty after chroma-key")
        ref_cx = float(item.get("cx_on_plate", (xs0.min() + xs0.max()) * 0.5))
        ref_by = float(item.get("foot_y_on_plate", ys0.max()))

        keyed = [apply_affine_color(key_chroma(raw[i], **key_kw), gains, biases) for i in idxs]
        xs_all, ys_all = [], []
        for fr in keyed:
            ys, xs = np.where(fr[..., 3] > 20)
            if xs.size:
                xs_all.extend([int(xs.min()), int(xs.max())])
                ys_all.extend([int(ys.min()), int(ys.max())])
        x0 = max(0, min(xs_all) - 8)
        x1 = min(raw[0].shape[1], max(xs_all) + 9)
        y0 = max(0, min(ys_all) - 8)
        y1 = min(raw[0].shape[0], max(max(ys_all), int(ref_by)) + 6)
        cw, ch = x1 - x0, y1 - y0
        fw, fh = max(1, int(round(cw / sc_plate))), max(1, int(round(ch / sc_plate)))
        ax, ay = round((ref_cx - x0) / cw, 4), round((ref_by - y0) / ch, 4)

        resized_frames = [resize_premult(fr[y0:y1, x0:x1], fw, fh) for fr in keyed]
        strip_arr, cols = pack_frames_grid(resized_frames)
        strip = Image.fromarray(strip_arr, "RGBA")
        sample_show = set(np.linspace(0, n_frames - 1, min(6, n_frames)).round().astype(int).tolist())
        thumbs = [(f"#{i}", Image.fromarray(rs, "RGBA")) for i, rs in enumerate(resized_frames) if i in sample_show]

        out_webp = args.out / f"{cid}.webp"
        atomic_save_image(strip, out_webp, backup_dir=args.backup, quality=args.quality, method=4)
        u_entry = units_m.setdefault(uid, {})
        old_m = u_entry.get(clip, {})
        entry: dict[str, Any] = {
            "anchor_x": ax, "anchor_y": ay, "facing": int(item.get("facing", old_m.get("facing", 1))),
            "fps": fps, "frames": n_frames, "h": fh, "loop": loop,
            "scale": round(1.0 / max(1, args.res), 4), "w": fw,
        }
        if cols:
            entry["cols"] = cols
        rel = build_release_meta(item.get("release"), ref_cx, ref_by, sc_plate, n_frames)
        if rel is not None:
            entry["release"] = rel
        u_entry[clip] = entry
        drift = color_mean_drift(apply_affine_color(k0, gains, biases), idle_rgba)
        print(f"[OK] {cid}.webp: {n_frames}f@{fps} {fw}x{fh} cols={cols} span=[{sa},{sb}] sc={sc_plate:.3f} drift={drift['max_abs']}")
        qc_rows.append((cid, thumbs))

    save_json_atomic(args.meta, meta)
    if args.sheets and qc_rows:
        qc_p = args.sheets / "combat_strips_keyed_qc.jpg"
        make_contact_grid(qc_rows, qc_p, cell_w=260, cell_h=210)
        print(f"[OK] QC sheet -> {qc_p}")
    return 0


def cmd_morph(args: argparse.Namespace) -> int:
    cfg = load_json(args.config)
    jobs = cfg["jobs"] if isinstance(cfg, dict) and "jobs" in cfg else cfg
    meta = load_json(args.meta) if args.meta.is_file() else {}
    qc_rows = []

    for item in jobs:
        name = str(item["id"])
        mp4 = args.videos / item.get("video", f"{name}.mp4")
        if not mp4.is_file():
            print(f"[SKIP] missing {mp4}")
            continue
        raw = read_video_rgb(mp4, min_frames=args.min_frames)
        n_frames = int(item.get("frames", 16))
        target_w = int(item.get("target_w", 320))
        fps = int(item.get("fps", 12))
        ref_side = str(item.get("ref_side", "end"))  # "end" for unpack/deploy, "start" for pack/stow
        win = item.get("window")
        s_idx, e_idx = (int(win[0]), min(int(win[1]), len(raw) - 1)) if win else active_bounds_rgb(raw)
        idxs = np.linspace(s_idx, e_idx, n_frames).round().astype(int).tolist()
        keyed = [key_chroma(raw[i], key=args.key, mode=args.key_mode) for i in idxs]

        ref_file = item.get("ref_sprite")
        if ref_file:
            ref_rgba = np.asarray(Image.open(args.ref_dir / ref_file).convert("RGBA"))
            cal_fr = keyed[-1] if ref_side == "end" else keyed[0]
            gains, biases = fit_affine_color(cal_fr, ref_rgba, alpha_thr=200, gain_bounds=(0.85, 1.15), bias_bounds=(-18.0, 18.0))
            keyed = [apply_affine_color(fr, gains, biases) for fr in keyed]

        # Tight crop anchored strictly to [start, end] endpoint union (ignores exiting animals/particles!)
        ref_fr = keyed[-1] if ref_side == "end" else keyed[0]
        other_fr = keyed[0] if ref_side == "end" else keyed[-1]
        rys, rxs = np.where(ref_fr[..., 3] > 25)
        oys, oxs = np.where(other_fr[..., 3] > 25)
        if rxs.size == 0 or oxs.size == 0:
            raise RuntimeError(f"{name}: empty endpoint frame after keying")
        bx0, bx1 = min(int(rxs.min()), int(oxs.min())), max(int(rxs.max()), int(oxs.max()))
        by0, by1 = min(int(rys.min()), int(oys.min())), max(int(rys.max()), int(oys.max()))
        pad_x, pad_y = int((bx1 - bx0) * 0.08) + 12, int((by1 - by0) * 0.08) + 12
        x0, x1 = max(0, bx0 - pad_x), min(raw[0].shape[1], bx1 + pad_x)
        y0, y1 = max(0, by0 - pad_y), min(raw[0].shape[0], by1 + pad_y)
        cw, ch = x1 - x0, y1 - y0
        fw = target_w
        fh = max(1, int(round(ch * (target_w / max(1.0, cw)))))
        cx_frac = round(float(((rxs.min() + rxs.max()) * 0.5 - x0) / cw), 4)
        cy_frac = round(float(((rys.min() + rys.max()) * 0.5 - y0) / ch), 4)
        ref_w_frac = round(float((rxs.max() - rxs.min()) / cw), 4)

        strip = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
        show_set = set(np.linspace(0, n_frames - 1, min(7, n_frames)).round().astype(int).tolist())
        thumbs = []
        for i, fr in enumerate(keyed):
            crop = Image.fromarray(resize_premult(fr[y0:y1, x0:x1], fw, fh), "RGBA")
            strip.paste(crop, (i * fw, 0))
            if i in show_set:
                thumbs.append((f"#{i}", crop))

        out_name = item.get("out_file", f"morph_{name}.webp")
        out_webp = args.out / out_name
        atomic_save_image(strip, out_webp, backup_dir=args.backup, quality=args.quality, method=4)
        meta[name] = {
            "cx": cx_frac, "cy": cy_frac, "file": out_name, "fps": fps, "frames": n_frames,
            "h": fh, "loop": False, "ref_w_frac": ref_w_frac, "w": fw, "window": [s_idx, e_idx],
        }
        print(f"[OK] {out_name}: {n_frames}f@{fps} {fw}x{fh} win=[{s_idx},{e_idx}] cx={cx_frac} cy={cy_frac} ref_w_frac={ref_w_frac}")
        qc_rows.append((name, thumbs))

    save_json_atomic(args.meta, meta)
    if args.sheets and qc_rows:
        qc_p = args.sheets / "morph_strips_keyed_qc.jpg"
        make_contact_grid(qc_rows, qc_p, cell_w=250, cell_h=185)
        print(f"[OK] QC sheet -> {qc_p}")
    return 0


def _resolve_plate_path(spec_val: str | None, plates_dir: Path | None) -> Path | None:
    if not spec_val:
        return None
    p = Path(spec_val)
    if p.is_file():
        return p
    if plates_dir is not None:
        cand = plates_dir / spec_val
        if cand.is_file():
            return cand
    return None


def cmd_transition(args: argparse.Namespace) -> int:
    """Slice combat state-transition (tr_*) & fall (hit_*) clips with active-window detection,
    thin-weapon protection, dual-endpoint continuous linear affine RGB calibration, and QA checks.
    """
    cfg = load_json(args.config)
    jobs = cfg["jobs"] if isinstance(cfg, dict) and "jobs" in cfg else cfg
    plates_mf = load_json(args.plates_manifest).get("plates", {}) if (args.plates_manifest and args.plates_manifest.is_file()) else {}
    meta = load_json(args.meta) if args.meta.is_file() else {"units": {}}
    units_m = meta["units"] if "units" in meta and isinstance(meta["units"], dict) else meta
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    qc_rows = []
    report: dict[str, Any] = {}
    qa_warnings: list[str] = []

    for item in jobs:
        uid, clip = str(item["uid"]), str(item["clip"])
        jid = str(item.get("id", f"{uid}_{clip}"))
        if only and uid not in only and jid not in only:
            continue
        mp4 = args.videos / item.get("video", f"{jid}.mp4")
        if not mp4.is_file():
            print(f"[SKIP] missing {mp4}")
            continue

        raw = read_video_rgb(mp4, min_frames=args.min_frames)
        nf_vid = len(raw)
        n_frames = int(item.get("frames", item.get("target_frames", 8)))
        fps = int(item.get("fps", item.get("target_fps", 14)))
        loop = bool(item.get("loop", False))
        mode = str(item.get("mode", "transition"))

        overrides = item.get("frame_overrides")
        if overrides and len(overrides) == n_frames and max(overrides) < nf_vid:
            sa, sb = int(min(overrides)), int(max(overrides))
            idxs = [int(i) for i in overrides]
        elif mode == "fall":
            sa, sb = detect_fall_window(raw, n_frames, key=args.key)
            idxs = np.linspace(sa, sb, n_frames).round().astype(int).tolist()
        else:
            sa, sb = detect_transition_window(raw, n_frames, key=args.key)
            idxs = np.linspace(sa, sb, n_frames).round().astype(int).tolist()

        protect_thin = bool(item.get("protect_thin_metal", True))
        strip_smears = bool(item.get("strip_smears", True))
        rescue_thin = bool(item.get("rescue_thin_dark", False))
        rescue_hops = int(item.get("rescue_hops", 3 if protect_thin else 1))
        rescue_radius = int(item.get("rescue_radius", 60 if mode == "fall" else 18))
        key_kw = {
            "key": args.key,
            "mode": args.key_mode,
            "min_area": int(item.get("min_area", 120)),
            "rescue_radius": rescue_radius,
            "rescue_min_area": int(item.get("rescue_min_area", 8)),
            "rescue_hops": rescue_hops,
            "strip_smears": strip_smears,
            "protect_thin_metal": protect_thin,
            "rescue_thin_dark": rescue_thin,
        }

        raw_keyed = [key_chroma(raw[fi], **key_kw) for fi in idxs]

        # Dual-endpoint continuous linear affine RGB calibration: g(u)=(1-u)g_a+u*g_b
        p_first = _resolve_plate_path(item.get("first_plate", item.get("first")), args.plates_dir)
        p_last = _resolve_plate_path(item.get("last_plate", item.get("last")), args.plates_dir)
        ref_a = ref_b = None
        if p_first is not None:
            ref_a = key_chroma(np.asarray(Image.open(p_first).convert("RGB")), **key_kw)
        elif args.idle_dir and (args.idle_dir / f"{uid}_idle.webp").is_file():
            ref_a = np.asarray(Image.open(args.idle_dir / f"{uid}_idle.webp").convert("RGBA"))
        if p_last is not None:
            ref_b = ref_a if (p_first is not None and p_last == p_first) else key_chroma(np.asarray(Image.open(p_last).convert("RGB")), **key_kw)
        else:
            ref_b = ref_a

        if ref_a is not None and ref_b is not None:
            g_a, b_a = fit_affine_color(raw_keyed[0], ref_a, alpha_thr=200, gain_bounds=(0.85, 1.15), bias_bounds=(-18.0, 18.0))
            g_b, b_b = fit_affine_color(raw_keyed[-1], ref_b, alpha_thr=200, gain_bounds=(0.85, 1.15), bias_bounds=(-18.0, 18.0))
            denom = max(1, len(raw_keyed) - 1)
            keyed = []
            for k, fr in enumerate(raw_keyed):
                g_u, b_u = interpolate_affine(g_a, b_a, g_b, b_b, k / float(denom))
                keyed.append(apply_affine_color(fr, g_u, b_u))
            drift_a = float(color_mean_drift(keyed[0], ref_a)["max_abs"])
            drift_b = float(color_mean_drift(keyed[-1], ref_b)["max_abs"])
        else:
            g_a = g_b = np.ones(3, dtype=np.float32)
            b_a = b_b = np.zeros(3, dtype=np.float32)
            keyed = raw_keyed
            drift_a = drift_b = 0.0

        dead_run = count_dead_frames(keyed)

        ys0, xs0 = np.where(keyed[0][..., 3] > 24)
        if xs0.size == 0:
            raise RuntimeError(f"{jid}: frame 0 empty after chroma-key")
        pm = plates_mf.get(uid, {})
        sc_plate = float(item.get("sc_plate", pm.get("sc_plate", 1.0)))
        cx = float(item.get("cx_on_plate", pm.get("fg_cx", (xs0.min() + xs0.max()) * 0.5)))
        fy = float(item.get("foot_y_on_plate", pm.get("fg_by", ys0.max())))

        xs_all, ys_all = [], []
        for fr in keyed:
            ys, xs = np.where(fr[..., 3] > 24)
            if xs.size:
                xs_all.extend([int(xs.min()), int(xs.max())])
                ys_all.extend([int(ys.min()), int(ys.max())])
        if not xs_all:
            raise RuntimeError(f"{jid}: empty foreground across all selected frames")

        pad = int(item.get("pad", 8))
        H_v, W_v = raw[0].shape[:2]
        x0 = max(0, min(xs_all) - pad)
        x1 = min(W_v, max(xs_all) + pad + 1)
        y0 = max(0, min(ys_all) - pad)
        y1 = min(H_v, max(max(ys_all), int(round(fy))) + pad)
        cw, ch = x1 - x0, y1 - y0
        fw = max(1, int(round(cw / sc_plate)))
        fh = max(1, int(round(ch / sc_plate)))
        ax = round(float((cx - x0) / cw), 4)
        ay = round(float((fy - y0) / ch), 4)

        resized = [resize_premult(fr[y0:y1, x0:x1], fw, fh) for fr in keyed]
        max_spill = max((measure_chroma_spill(rs, key=args.key)["spill_pct"] for rs in resized), default=0.0)
        strip_arr, cols = pack_frames_grid(resized)
        strip_w = int(strip_arr.shape[1])

        out_webp = args.out / f"{jid}.webp"
        atomic_save_image(Image.fromarray(strip_arr, "RGBA"), out_webp, backup_dir=args.backup, quality=args.quality, method=4)

        u_entry = units_m.setdefault(uid, {})
        old_m = u_entry.get(clip, {})
        entry: dict[str, Any] = {
            "anchor_x": ax, "anchor_y": ay, "facing": int(item.get("facing", old_m.get("facing", 1))),
            "fps": fps, "frames": n_frames, "h": fh, "loop": loop,
            "scale": round(1.0 / max(1, args.res), 4), "w": fw,
        }
        if cols:
            entry["cols"] = cols
        rel = build_release_meta(item.get("release"), cx, fy, sc_plate, n_frames)
        if rel is not None:
            entry["release"] = rel
        u_entry[clip] = entry

        qa_flags: list[str] = []
        if strip_w > WEBP_MAX_W:
            qa_flags.append(f"strip_w={strip_w}>{WEBP_MAX_W}")
        if max_spill > 0.05:
            qa_flags.append(f"spill={max_spill:.4f}%")
        if drift_a > 2.5 or drift_b > 2.5:
            qa_flags.append(f"rgb_drift=({drift_a:.2f},{drift_b:.2f})")
        if mode != "fall" and dead_run > 1:
            qa_flags.append(f"dead_run={dead_run}")
        if qa_flags:
            qa_warnings.append(f"{jid}: {', '.join(qa_flags)}")

        report[jid] = {
            "clip": clip, "cols": cols, "dead_run": dead_run,
            "drift_a": round(drift_a, 2), "drift_b": round(drift_b, 2),
            "gain_a": np.round(g_a, 4).tolist(), "bias_a": np.round(b_a, 2).tolist(),
            "gain_b": np.round(g_b, 4).tolist(), "bias_b": np.round(b_b, 2).tolist(),
            "idxs": idxs, "max_spill_pct": round(max_spill, 4), "qa_flags": qa_flags,
            "uid": uid, "window": [sa, sb],
        }
        sample_show = set(np.linspace(0, n_frames - 1, min(8, n_frames)).round().astype(int).tolist())
        thumbs = [(f"#{i}", Image.fromarray(rs, "RGBA")) for i, rs in enumerate(resized) if i in sample_show]
        qc_rows.append((f"{jid} ({n_frames}f@{fps})", thumbs))
        print(
            f"[OK] {jid}.webp: {n_frames}f@{fps} {fw}x{fh} cols={cols} win=[{sa},{sb}] "
            f"drift=({drift_a:.2f},{drift_b:.2f}) dead={dead_run} spill={max_spill:.4f}%"
        )

    save_json_atomic(args.meta, meta)
    save_json_atomic(args.out / "transition_report.json", report)
    if args.sheets and qc_rows:
        qc_p = args.sheets / "transition_strips_keyed_qc.jpg"
        make_contact_grid(qc_rows, qc_p, cell_w=240, cell_h=190)
        print(f"[OK] QC sheet -> {qc_p}")
    if qa_warnings and args.fail_on_qa:
        for w in qa_warnings:
            print(f"[QA-FAIL] {w}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified AI-video-to-WebP sprite strip slicer")
    sub = ap.add_subparsers(dest="mode", required=True)

    sm = sub.add_parser("state-machine", help="3 videos -> 8-clip V3 map token state machine")
    sm.add_argument("--specs", type=Path, required=True)
    sm.add_argument("--videos", type=Path, required=True)
    sm.add_argument("--idle-dir", type=Path, required=True)
    sm.add_argument("--meta", type=Path, required=True, help="Baseline unit_frames.json")
    sm.add_argument("--stage", type=Path, required=True, help="Staging output dir")
    sm.add_argument("--sheets", type=Path, default=None)
    sm.add_argument("--cache", type=Path, default=None, help="Optional keyed .npz cache dir")
    sm.add_argument("--kind", choices=["move", "ready", "work", "all"], default="all")
    sm.add_argument("--only", default="")
    sm.add_argument("--key", choices=["magenta", "green"], default="magenta")
    sm.add_argument("--key-mode", choices=["linear_unmix", "video_soft"], default="linear_unmix")
    sm.add_argument("--rekey", action="store_true")
    sm.add_argument("--min-frames", type=int, default=16)
    sm.add_argument("--max-pad-xy", type=int, default=48)
    sm.add_argument("--max-pad-bottom", type=int, default=20)
    sm.add_argument("--quality", type=int, default=88)
    sm.add_argument("--publish", type=Path, default=None, help="Atomically publish staged strips to this target dir")
    sm.add_argument("--publish-meta", type=Path, default=None)
    sm.add_argument("--backup", type=Path, default=None, help="First-time backup dir before publishing")

    cb = sub.add_parser("combat", help="2x HiDPI combat unit strips restored via 1/sc_plate")
    cb.add_argument("--config", type=Path, required=True)
    cb.add_argument("--videos", type=Path, required=True)
    cb.add_argument("--idle-dir", type=Path, required=True)
    cb.add_argument("--plates-manifest", type=Path, default=None)
    cb.add_argument("--out", type=Path, required=True)
    cb.add_argument("--meta", type=Path, required=True)
    cb.add_argument("--sheets", type=Path, default=None)
    cb.add_argument("--backup", type=Path, default=None)
    cb.add_argument("--only", default="")
    cb.add_argument("--key", choices=["magenta", "green"], default="magenta")
    cb.add_argument("--key-mode", choices=["video_soft", "linear_unmix"], default="video_soft")
    cb.add_argument("--res", type=int, default=2, help="HiDPI factor (2 -> meta scale: 0.5)")
    cb.add_argument("--fallback-max-w", type=int, default=680)
    cb.add_argument("--fallback-max-h", type=int, default=460)
    cb.add_argument("--min-frames", type=int, default=16)
    cb.add_argument("--quality", type=int, default=86)

    tr = sub.add_parser("transition", help="Active-window A->B combat transitions & fall clips with dual-endpoint affine calibration")
    tr.add_argument("--config", type=Path, required=True)
    tr.add_argument("--videos", type=Path, required=True)
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--meta", type=Path, required=True)
    tr.add_argument("--plates-dir", type=Path, default=None)
    tr.add_argument("--idle-dir", type=Path, default=None)
    tr.add_argument("--plates-manifest", type=Path, default=None)
    tr.add_argument("--sheets", type=Path, default=None)
    tr.add_argument("--backup", type=Path, default=None)
    tr.add_argument("--only", default="")
    tr.add_argument("--key", choices=["magenta", "green"], default="magenta")
    tr.add_argument("--key-mode", choices=["video_soft", "linear_unmix"], default="video_soft")
    tr.add_argument("--res", type=int, default=2, help="HiDPI factor (2 -> meta scale: 0.5)")
    tr.add_argument("--min-frames", type=int, default=16)
    tr.add_argument("--quality", type=int, default=86)
    tr.add_argument("--fail-on-qa", action="store_true", help="Exit non-zero if any strip triggers QA flags")

    mp = sub.add_parser("morph", help="Dual-keyframe one-shot state-morph strips (unpack/pack)")
    mp.add_argument("--config", type=Path, required=True)
    mp.add_argument("--videos", type=Path, required=True)
    mp.add_argument("--ref-dir", type=Path, required=True)
    mp.add_argument("--out", type=Path, required=True)
    mp.add_argument("--meta", type=Path, required=True)
    mp.add_argument("--sheets", type=Path, default=None)
    mp.add_argument("--backup", type=Path, default=None)
    mp.add_argument("--key", choices=["magenta", "green"], default="magenta")
    mp.add_argument("--key-mode", choices=["video_soft", "linear_unmix"], default="video_soft")
    mp.add_argument("--min-frames", type=int, default=16)
    mp.add_argument("--quality", type=int, default=86)

    args = ap.parse_args()
    if args.mode == "state-machine":
        return cmd_state_machine(args)
    if args.mode == "combat":
        return cmd_combat(args)
    if args.mode == "transition":
        return cmd_transition(args)
    return cmd_morph(args)


if __name__ == "__main__":
    sys.exit(main())
