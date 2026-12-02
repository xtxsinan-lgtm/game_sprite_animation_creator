#!/usr/bin/env python3
"""Procedural 2D rigging & fallback animation library + polar symmetric wheel-spin CLI.

When to use this module instead of AI video:
  1. **Rigid wheeled vehicles** (wagons, carts, siege rams, artillery carriages, wheeled drones):
     Polar-unwarping the unobstructed lower semicircle of hand-painted spoked wheels into a
     symmetric N-spoke disk and rotating by exact integer spoke pitches produces 100% crisp,
     lossless, zero-wobble rolling — STRICTLY SUPERIOR to AI video!
  2. **Rapid prototyping / zero-quota fallback**:
     - `cantilever_warp`: diffeomorphic global displacement field (|grad d| < 0.10), ground pinned
       strictly at v=1.0 (dx=dy=0), zero seam tears.
     - `apply_banner_wave`: traveling cloth wave inside a bbox pinned at `pole_x`.
     - `ArticulatedLeg` + `solve_2bone_ik`: rigid 2-bone (3-piece) leg rig with Muybridge gait
       phase presets (quadruped lateral walk, camel pace, biped walk).

Wheel-spin CLI usage:
  python3 rig_2d_fallback.py wheel-spin --idle wagon_idle.png --config wheels.json
                                        --out out_dir/ --id my_wagon [--frames 8 --fps 8]

`wheels.json` example:
  {
    "target_h": 178,
    "pad": [4, 6, 4],
    "facing": 1,
    "n_spokes": 10,
    "spoke_pitches_per_loop": 2,
    "lossless": true,
    "wheels": [
      {"cx": 144, "cy": 527, "rx": 81, "ry": 108, "hub": 0.24, "donor_self": true},
      {"cx": 364, "cy": 505, "rx": 68, "ry": 88,  "hub": 0.25, "donor_idx": 0, "darken": 0.72}
    ]
  }
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from _common import atomic_save_image, load_json, premult_rgba, resize_premult, save_json_atomic, smoothstep, unpremult_rgba

# Validated Muybridge locomotion phase presets (normalized phase in [0, 1))
GAIT_PHASES: dict[str, dict[str, float]] = {
    "horse_walk_4beat": {"near_hind": 0.00, "near_fore": 0.25, "far_hind": 0.50, "far_fore": 0.75},
    "camel_pace":       {"near_hind": 0.00, "near_fore": 0.06, "far_hind": 0.50, "far_fore": 0.56},
    "biped_walk":       {"near_leg":  0.00, "far_leg":   0.50},
}


def alpha_over_pm(dst_pm: np.ndarray, src_pm: np.ndarray) -> np.ndarray:
    """Porter-Duff OVER in float32 premultiplied RGBA (0..255)."""
    sa = src_pm[..., 3:4] / 255.0
    return src_pm + dst_pm * (1.0 - sa)


def poly_mask(h: int, w: int, pts: list[tuple[float, float]], blur: float = 0.0) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.float32)
    arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(m, [arr], 1.0)
    if blur > 0.0:
        k = max(3, int(round(blur * 4.0)) | 1)
        m = cv2.GaussianBlur(m, (k, k), blur)
    return m


def capsule_mask(h: int, w: int, p0: tuple[float, float], p1: tuple[float, float], r0: float, r1: float, ext0: float = 0.0, ext1: float = 0.0) -> np.ndarray:
    """Smooth tapered capsule mask between p0 and p1 with endpoint extensions (prevents V-cracks at joints)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = max(1e-3, math.hypot(dx, dy))
    ux, uy = dx / L, dy / L
    ax, ay = p0[0] - ux * ext0, p0[1] - uy * ext0
    bx, by = p1[0] + ux * ext1, p1[1] + uy * ext1
    L2 = max(1e-3, math.hypot(bx - ax, by - ay))
    ux2, uy2 = (bx - ax) / L2, (by - ay) / L2
    rmax = max(r0, r1) + 4.0
    ix0, ix1 = max(0, int(min(ax, bx) - rmax)), min(w, int(max(ax, bx) + rmax) + 1)
    iy0, iy1 = max(0, int(min(ay, by) - rmax)), min(h, int(max(ay, by) + rmax) + 1)
    out = np.zeros((h, w), dtype=np.float32)
    if ix1 <= ix0 or iy1 <= iy0:
        return out
    yy, xx = np.mgrid[iy0:iy1, ix0:ix1].astype(np.float32)
    t = np.clip(((xx - ax) * ux2 + (yy - ay) * uy2) / L2, 0.0, 1.0)
    d = np.hypot(xx - (ax + t * (bx - ax)), yy - (ay + t * (by - ay)))
    rad = r0 * (1.0 - t) + r1 * t
    out[iy0:iy1, ix0:ix1] = np.clip((rad - d) / 2.2, 0.0, 1.0)
    return out


def warp_rigid_patch(src_pm: np.ndarray, mask: np.ndarray, p0_src: tuple[float, float], p1_src: tuple[float, float], p0_dst: tuple[float, float], p1_dst: tuple[float, float], allow_scale: bool = False) -> np.ndarray:
    """Rigidly transform a masked premultiplied patch aligning p0->p0 and direction(p0->p1)."""
    h, w = src_pm.shape[:2]
    if not ((mask > 0.01) & (src_pm[..., 3] > 1.0)).any():
        return np.zeros_like(src_pm)
    dx_s, dy_s = p1_src[0] - p0_src[0], p1_src[1] - p0_src[1]
    dx_d, dy_d = p1_dst[0] - p0_dst[0], p1_dst[1] - p0_dst[1]
    Ls, Ld = max(1e-3, math.hypot(dx_s, dy_s)), max(1e-3, math.hypot(dx_d, dy_d))
    ang = math.atan2(dy_d, dx_d) - math.atan2(dy_s, dx_s)
    sc = (Ld / Ls) if allow_scale else 1.0
    ca, sa = math.cos(ang) * sc, math.sin(ang) * sc
    M = np.array([
        [ca, -sa, p0_dst[0] - ca * p0_src[0] + sa * p0_src[1]],
        [sa,  ca, p0_dst[1] - sa * p0_src[0] - ca * p0_src[1]],
    ], dtype=np.float32)
    return cv2.warpAffine(src_pm * mask[..., None], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def solve_2bone_ik(hip: tuple[float, float], target: tuple[float, float], L1: float, L2: float, bend_dir_x: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Analytic 2-bone IK in image coords (+y down). bend_dir_x >= 0 bends knee right, < 0 left."""
    hx, hy = hip
    tx, ty = target
    dx, dy = tx - hx, ty - hy
    dist = math.hypot(dx, dy)
    max_d = (L1 + L2) * 0.996
    min_d = abs(L1 - L2) + 1.0
    if dist > max_d:
        s = max_d / max(1e-3, dist)
        tx, ty, dx, dy, dist = hx + dx * s, hy + dy * s, dx * s, dy * s, max_d
    elif dist < min_d:
        s = min_d / max(1e-3, dist)
        tx, ty, dx, dy, dist = hx + dx * s, hy + dy * s, dx * s, dy * s, min_d
    a = (L1 * L1 - L2 * L2 + dist * dist) / (2.0 * max(1e-3, dist))
    hh = math.sqrt(max(0.0, L1 * L1 - a * a))
    mx, my = hx + a * dx / dist, hy + a * dy / dist
    px, py = -dy / dist * hh, dx / dist * hh
    c1, c2 = (mx + px, my + py), (mx - px, my - py)
    knee = (c1 if c1[0] >= c2[0] else c2) if bend_dir_x >= 0 else (c1 if c1[0] <= c2[0] else c2)
    return knee, (tx, ty)


def foot_cycle_offset(phase: float, stride: float, lift: float, duty: float = 0.62, forward_bias: float = 0.0) -> tuple[float, float, float]:
    """Return (dx, dy, swing_t) for normalized gait phase in [0, 1). Stance pinned at dy=0."""
    p = phase % 1.0
    if p < duty:
        u = p / duty
        return ((0.5 - u) * stride + forward_bias, 0.0, 0.0)
    u = (p - duty) / (1.0 - duty)
    su = u * u * (3.0 - 2.0 * u)
    st = math.sin(math.pi * u) ** 0.9
    return ((-0.5 + su) * stride + forward_bias, -lift * st, st)


class ArticulatedLeg:
    """2-bone (3-piece: upper, lower, optional foot/hoof) rigid leg patch extracted from RGBA idle."""

    def __init__(self, name: str, hip, knee, foot, poly, bend_dir_x: float, phase: float, stride: float, lift: float, *, duty: float = 0.62, z: int = 0, ankle=None, cap_r: float = 16.0, hip_ext: float = 18.0, toe_tilt_deg: float = 18.0):
        self.name = name
        self.hip = tuple(map(float, hip))
        self.knee = tuple(map(float, knee))
        self.foot = tuple(map(float, foot))
        self.ankle = tuple(map(float, ankle)) if ankle is not None else self.foot
        self.poly = poly
        self.bend_dir_x = float(bend_dir_x)
        self.phase = float(phase)
        self.stride = float(stride)
        self.lift = float(lift)
        self.duty = float(duty)
        self.z = int(z)
        self.cap_r = float(cap_r)
        self.hip_ext = float(hip_ext)
        self.toe_tilt_deg = float(toe_tilt_deg)
        self.L1 = math.hypot(self.knee[0] - self.hip[0], self.knee[1] - self.hip[1])
        self.L2 = math.hypot(self.ankle[0] - self.knee[0], self.ankle[1] - self.knee[1])
        self.ankle_to_foot = (self.foot[0] - self.ankle[0], self.foot[1] - self.ankle[1])

    def prepare(self, h: int, w: int) -> None:
        base_m = poly_mask(h, w, self.poly, blur=0.8)
        self.m_up = base_m * capsule_mask(h, w, self.hip, self.knee, self.cap_r * 2.2, self.cap_r * 1.4, ext0=self.hip_ext, ext1=self.cap_r * 0.72)
        if self.ankle != self.foot:
            self.m_lo = base_m * capsule_mask(h, w, self.knee, self.ankle, self.cap_r * 1.35, self.cap_r * 1.15, ext0=self.cap_r * 0.65, ext1=self.cap_r * 0.55)
            self.m_ft = base_m * capsule_mask(h, w, self.ankle, self.foot, self.cap_r * 1.25, self.cap_r * 1.9, ext0=self.cap_r * 0.45, ext1=self.cap_r * 1.4)
        else:
            self.m_lo = base_m * capsule_mask(h, w, self.knee, self.foot, self.cap_r * 1.45, self.cap_r * 2.2, ext0=self.cap_r * 0.65, ext1=self.cap_r * 1.6)
            self.m_ft = None
        self.m_cut = base_m

    def render(self, src_pm: np.ndarray, t_cycle: float, amp: float = 1.0, hip_offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        dx, dy, st = (0.0, 0.0, 0.0) if amp <= 1e-4 else foot_cycle_offset(t_cycle + self.phase, self.stride, self.lift, self.duty)
        hip_d = (self.hip[0] + hip_offset[0], self.hip[1] + hip_offset[1])
        knee_d, ank_d = solve_2bone_ik(hip_d, (self.ankle[0] + dx * amp, self.ankle[1] + dy * amp), self.L1, self.L2, self.bend_dir_x)
        out = np.zeros_like(src_pm)
        if self.m_ft is not None:
            ang = math.radians(self.toe_tilt_deg * st * amp)
            vx, vy = self.ankle_to_foot
            ft_d = (ank_d[0] + vx * math.cos(ang) - vy * math.sin(ang), ank_d[1] + vx * math.sin(ang) + vy * math.cos(ang))
            out = alpha_over_pm(out, warp_rigid_patch(src_pm, self.m_ft, self.ankle, self.foot, ank_d, ft_d))
        out = alpha_over_pm(out, warp_rigid_patch(src_pm, self.m_lo, self.knee, self.ankle, knee_d, ank_d))
        out = alpha_over_pm(out, warp_rigid_patch(src_pm, self.m_up, self.hip, self.knee, hip_d, knee_d))
        return out


def warp_field_pm(src_pm: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Inverse remap a float32 premultiplied RGBA array using smooth (dx, dy) displacement fields."""
    h, w = src_pm.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = np.clip(xs - dx, 0.0, w - 1.001)
    sy = np.clip(ys - dy, 0.0, h - 1.001)
    return cv2.remap(src_pm, sx, sy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def synth_cantilever_idle(rgba: np.ndarray, n_frames: int = 8, amp_px: float = 2.6) -> list[np.ndarray]:
    """Generate a gentle ground-locked breathing/breeze loop via diffeomorphic cantilever warp."""
    pm = premult_rgba(rgba)
    h, w = rgba.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xs / max(1.0, w - 1.0)
    v = ys / max(1.0, h - 1.0)
    h_cant = np.clip(1.0 - v, 0.0, 1.0) ** 1.45  # strictly 0 with zero slope at v=1.0 (ground)
    scale = (h / 180.0) * (amp_px / 2.6)
    frames = []
    for i in range(n_frames):
        ph = 2.0 * math.pi * i / n_frames
        wave = np.sin((u * 1.8 + v * 1.4) * math.pi - ph)
        dx = (math.sin(ph) * 2.4 * h_cant + wave * 2.0 * (h_cant ** 1.2)) * scale
        dy = (-math.cos(ph) * 1.8 * h_cant + np.cos(u * 2.0 * math.pi - ph) * 1.2 * (h_cant ** 1.3)) * scale
        frames.append(unpremult_rgba(warp_field_pm(pm, dx, dy)).round().clip(0, 255).astype(np.uint8))
    return frames


def apply_banner_wave(src_pm: np.ndarray, bbox: tuple[int, int, int, int], pole_x: float, phase: float, amp_y: float = 8.0, amp_x: float = 4.0, freq: float = 1.6) -> np.ndarray:
    """Gentle traveling wave inside a flag/cloth bbox pinned strictly at pole_x."""
    h, w = src_pm.shape[:2]
    x0, y0, x1, y1 = bbox
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    span = max(1.0, max(abs(x1 - pole_x), abs(pole_x - x0)))
    dist = np.abs(xx - pole_x) / span
    pin = np.clip(dist, 0.0, 1.0) ** 1.3
    vy = smoothstep(yy, y0, y0 + 14.0) * (1.0 - smoothstep(yy, y1 - 14.0, y1))
    dy[y0:y1, x0:x1] = np.sin(dist * freq * 2.0 * math.pi - phase) * amp_y * pin * vy
    dx[y0:y1, x0:x1] = np.cos(dist * freq * 2.0 * math.pi - phase) * amp_x * pin * vy
    return warp_field_pm(src_pm, dx, dy)


def make_clean_spoke_disk(src_pm: np.ndarray, cx: float, cy: float, rx: float, ry: float, size: int = 256, n_spokes: int = 10) -> np.ndarray:
    """Build a symmetric N-spoke hand-painted wheel disk from the unobstructed lower semicircle.

    Avoids flatbed timber beams or overhanging fenders rotating into the open lower wedges!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx - size * 0.5) / (size * 0.5)
    ny = (yy - size * 0.5) / (size * 0.5)
    r = np.hypot(nx, ny)
    th = np.arctan2(ny, nx)
    sx = (cx + nx * rx).astype(np.float32)
    sy = (cy + ny * ry).astype(np.float32)
    circ = cv2.remap(src_pm, sx, sy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # Detect local alpha maxima (spokes) inside the clean lower arc [27 deg, 153 deg]
    angs = np.linspace(0.15 * math.pi, 0.85 * math.pi, 360)
    px = np.clip((size * 0.5 + np.cos(angs) * size * 0.31).astype(int), 0, size - 1)
    py = np.clip((size * 0.5 + np.sin(angs) * size * 0.31).astype(int), 0, size - 1)
    prof = circ[py, px, 3]
    peaks: list[float] = []
    min_gap = (2.0 * math.pi / max(3, n_spokes)) * 0.55
    for i in range(4, len(angs) - 4):
        if prof[i] > 160.0 and prof[i] >= prof[i - 4:i + 5].max():
            if not peaks or (float(angs[i]) - peaks[-1]) > min_gap:
                peaks.append(float(angs[i]))

    period = 2.0 * math.pi / max(3, n_spokes)
    ref_ang = peaks[len(peaks) // 2] if peaks else 0.5 * math.pi
    dth = ((th - ref_ang + 0.5 * period) % period) - 0.5 * period
    if len(peaks) >= 3:
        w_idx = np.floor((th - ref_ang + 0.5 * period) / period).astype(np.int32)
        base_a = np.where((w_idx % 2) == 0, peaks[len(peaks) // 2], peaks[len(peaks) // 2 - 1])
    else:
        base_a = ref_ang
    src_a = base_a + dth
    ux = (size * 0.5 + np.cos(src_a) * r * (size * 0.5)).astype(np.float32)
    uy = (size * 0.5 + np.sin(src_a) * r * (size * 0.5)).astype(np.float32)
    return cv2.remap(circ, ux, uy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def composite_spoke_disk(fr_pm: np.ndarray, disk_pm: np.ndarray, cx: float, cy: float, rx: float, ry: float, hub_frac: float, angle_rad: float, *, darken: float = 1.0, occ_mask: np.ndarray | None = None, bg_behind_pm: np.ndarray | None = None) -> None:
    """Composite a rotated spoke disk inside an elliptical perspective wheel annulus in-place."""
    h, w = fr_pm.shape[:2]
    ds = disk_pm.shape[0]
    x0, x1 = max(0, int(cx - rx - 3)), min(w, int(cx + rx + 4))
    y0, y1 = max(0, int(cy - ry - 3)), min(h, int(cy + ry + 4))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx, ny = (xx - cx) / max(1.0, rx), (yy - cy) / max(1.0, ry)
    r = np.hypot(nx, ny)
    m = np.clip((1.0 - r) / 0.06, 0.0, 1.0) * np.clip((r - hub_frac) / 0.07, 0.0, 1.0)
    if occ_mask is not None:
        m = m * (1.0 - occ_mask[y0:y1, x0:x1])
    ca, sa = math.cos(-angle_rad), math.sin(-angle_rad)
    sx = (ds * 0.5 + (nx * ca - ny * sa) * (ds * 0.5)).astype(np.float32)
    sy = (ds * 0.5 + (nx * sa + ny * ca) * (ds * 0.5)).astype(np.float32)
    rot = cv2.remap(disk_pm, sx, sy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if darken != 1.0:
        rot[..., :3] *= darken
    if bg_behind_pm is not None:
        bg = bg_behind_pm[y0:y1, x0:x1]
        ra = rot[..., 3:4] / 255.0
        rot = rot + bg * (1.0 - ra)
    m3 = m[..., None]
    fr_pm[y0:y1, x0:x1] = fr_pm[y0:y1, x0:x1] * (1.0 - m3) + rot * m3


def build_wheel_spin_unit(
    idle_rgba: np.ndarray,
    cfg: dict[str, Any],
    out_dir: Path,
    uid: str,
    *,
    n_frames: int = 8,
    fps: int = 8,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Build crisp static-body + pure polar wheel-spin strips (idle/select/work/move)."""
    H, W = idle_rgba.shape[:2]
    src_pm = premult_rgba(idle_rgba)
    n_spokes = int(cfg.get("n_spokes", 10))
    pitches = int(cfg.get("spoke_pitches_per_loop", 2))
    step_deg = (360.0 / n_spokes) * pitches / max(1, n_frames)
    direction = float(cfg.get("direction", 1.0))  # +1 clockwise forward when facing right
    wheels = cfg["wheels"]
    disks: dict[int, np.ndarray] = {}
    for idx, wcfg in enumerate(wheels):
        if "donor_idx" not in wcfg or wcfg.get("donor_self"):
            disks[idx] = make_clean_spoke_disk(src_pm, wcfg["cx"], wcfg["cy"], wcfg["rx"], wcfg["ry"], n_spokes=n_spokes)

    frames_hi: list[np.ndarray] = []
    for k in range(n_frames):
        ang = math.radians(direction * k * step_deg)
        fr = src_pm.copy()
        for idx, wcfg in enumerate(wheels):
            d_idx = int(wcfg.get("donor_idx", idx))
            occ = poly_mask(H, W, wcfg["occ_poly"], blur=1.2) if "occ_poly" in wcfg else None
            composite_spoke_disk(
                fr, disks[d_idx], float(wcfg["cx"]), float(wcfg["cy"]),
                float(wcfg["rx"]), float(wcfg["ry"]), float(wcfg.get("hub", 0.24)),
                ang, darken=float(wcfg.get("darken", 1.0)), occ_mask=occ,
            )
        frames_hi.append(unpremult_rgba(fr).round().clip(0, 255).astype(np.uint8))

    target_h = int(cfg.get("target_h", H))
    sc = target_h / max(1.0, float(H))
    tw = max(1, int(round(W * sc)))
    pad_x, pad_top, pad_bot = (int(v) for v in cfg.get("pad", [4, 6, 4]))
    cw, ch = tw + pad_x * 2, target_h + pad_top + pad_bot
    wheel_cx_mean = float(np.mean([float(w["cx"]) for w in wheels]))
    ax = round((pad_x + wheel_cx_mean * sc) / cw, 4)
    ay = round((pad_top + target_h) / ch, 4)
    facing = int(cfg.get("facing", 1))
    lossless = bool(cfg.get("lossless", True))
    save_kw = {"lossless": True, "method": 4} if lossless else {"quality": 92, "method": 4}

    lo_frames = []
    for f in frames_hi:
        cv = np.zeros((ch, cw, 4), dtype=np.uint8)
        cv[pad_top:pad_top + target_h, pad_x:pad_x + tw] = resize_premult(f, tw, target_h)
        lo_frames.append(cv)

    # Identical frame 0 for idle/select/work guarantees 0.00px transition into move[0]!
    s0 = Image.fromarray(lo_frames[0], "RGBA")
    for an in ("idle", "select", "work"):
        atomic_save_image(s0, out_dir / f"{uid}_{an}.webp", backup_dir=backup_dir, **save_kw)
    strip = Image.new("RGBA", (cw * n_frames, ch), (0, 0, 0, 0))
    for i, fl in enumerate(lo_frames):
        strip.paste(Image.fromarray(fl, "RGBA"), (i * cw, 0))
    atomic_save_image(strip, out_dir / f"{uid}_move.webp", backup_dir=backup_dir, **save_kw)

    u_meta = {
        "idle":   {"anchor_x": ax, "anchor_y": ay, "facing": facing, "fps": 1,   "frames": 1,        "h": ch, "loop": False, "w": cw},
        "move":   {"anchor_x": ax, "anchor_y": ay, "facing": facing, "fps": fps, "frames": n_frames, "h": ch, "loop": True,  "w": cw},
        "select": {"anchor_x": ax, "anchor_y": ay, "facing": facing, "fps": 1,   "frames": 1,        "h": ch, "loop": False, "w": cw},
        "work":   {"anchor_x": ax, "anchor_y": ay, "facing": facing, "fps": 1,   "frames": 1,        "h": ch, "loop": False, "w": cw},
    }
    save_json_atomic(out_dir / f"{uid}_meta.json", u_meta)
    print(f"[OK] wheel-spin {uid}: {n_frames}f@{fps}fps {cw}x{ch} step={step_deg:.2f}deg/f lossless={lossless}")
    return u_meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Procedural 2D rig & wheel-spin animation builder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ws = sub.add_parser("wheel-spin", help="Build lossless rigid-body rotating-wheel sprite strips")
    ws.add_argument("--idle", type=Path, required=True)
    ws.add_argument("--config", type=Path, required=True)
    ws.add_argument("--out", type=Path, required=True)
    ws.add_argument("--id", required=True)
    ws.add_argument("--frames", type=int, default=8)
    ws.add_argument("--fps", type=int, default=8)
    ws.add_argument("--backup", type=Path, default=None)

    ci = sub.add_parser("cantilever-idle", help="Synthesize gentle ground-locked breathing loop")
    ci.add_argument("--idle", type=Path, required=True)
    ci.add_argument("--out", type=Path, required=True)
    ci.add_argument("--frames", type=int, default=8)
    ci.add_argument("--amp", type=float, default=2.6)

    args = ap.parse_args()
    if args.cmd == "wheel-spin":
        idle = np.asarray(Image.open(args.idle).convert("RGBA"))
        build_wheel_spin_unit(idle, load_json(args.config), args.out, args.id, n_frames=args.frames, fps=args.fps, backup_dir=args.backup)
        return 0
    if args.cmd == "cantilever-idle":
        idle = np.asarray(Image.open(args.idle).convert("RGBA"))
        frs = synth_cantilever_idle(idle, n_frames=args.frames, amp_px=args.amp)
        h, w = idle.shape[:2]
        st = Image.new("RGBA", (w * len(frs), h), (0, 0, 0, 0))
        for i, f in enumerate(frs):
            st.paste(Image.fromarray(f, "RGBA"), (i * w, 0))
        atomic_save_image(st, args.out, quality=90, method=4)
        print(f"[OK] cantilever-idle -> {args.out} ({len(frs)}f {w}x{h})")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
