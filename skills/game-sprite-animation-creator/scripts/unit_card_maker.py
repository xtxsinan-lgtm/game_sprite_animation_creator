#!/usr/bin/env python3
"""SSOT Unit Card generator: derives portrait cards directly from shipped `*_idle.webp` sprites.

Never generate UI unit cards independently from battle sprites — doing so causes visual mismatches
(weapons, helmets, colors drifting apart). This script automatically frames each idle sprite by
erosion-based solid body mass (ignoring long spears/antennas), blends a faction ink-wash halo over
a textured card background, applies a feathered organic lower fade, and outputs crisp HiDPI WebPs.

Config JSON example:
  {
    "card_w": 160,
    "card_h": 240,
    "paper_rgb": [236, 228, 210],
    "ink_up": true,
    "factions": {"alpha": [184, 72, 52], "beta": [62, 120, 132], "default": [120, 108, 88]},
    "framing": {
      "infantry": {"crop_h": 0.80, "head_pad": 0.07, "cx_bias": 0.06, "fade": 0.30},
      "mounted":  {"crop_h": 0.74, "head_pad": 0.06, "include_mount_head": true, "fade": 0.26},
      "vehicle":  {"fit_w": 0.78, "cx_shift": 0.0, "fade": 0.22}
    },
    "units": {
      "swordsman": {"sprite": "cb_swordsman_idle.webp", "faction": "alpha", "profile": "infantry"},
      "lancer":    {"sprite": "cb_lancer_idle.webp",    "faction": "beta",  "profile": "mounted"}
    }
  }

CLI usage:
  python3 unit_card_maker.py --config cards_cfg.json --sprites units/ --out cards/ [--sheet sheet.jpg]
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFilter

from _common import atomic_save_image, load_json

DEFAULT_FRAMING: dict[str, dict[str, Any]] = {
    "infantry": {"crop_h": 0.80, "head_pad": 0.07, "cx_bias": 0.06, "fade": 0.30},
    "mounted":  {"crop_h": 0.74, "head_pad": 0.06, "include_mount_head": True, "fade": 0.26},
    "vehicle":  {"fit_w": 0.80, "cx_shift": 0.00, "fade": 0.22},
}


def body_mass_mask(fig: Image.Image) -> np.ndarray:
    """Erode/open alpha to drop thin spears/poles and return the largest solid body component."""
    ks = 11 if fig.height >= 280 else 5
    a = (np.asarray(fig.getchannel("A")) > 110).astype(np.uint8) * 255
    opened = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((ks, ks), np.uint8)) > 0
    if not opened.any():
        opened = a > 0
    n_cc, lab, st, _ = cv2.connectedComponentsWithStats(opened.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return opened
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return lab == best


def head_anchor(mass: np.ndarray) -> tuple[float, int, int, int, int]:
    ys, xs = np.where(mass)
    if ys.size == 0:
        h, w = mass.shape
        return (w * 0.5, 0, h - 1, 0, w - 1)
    top, bot = int(ys.min()), int(ys.max())
    band = mass[top:top + max(6, int((bot - top) * 0.10))]
    _, bx = np.where(band)
    hx = float(bx.mean()) if bx.size else float(xs.mean())
    return (hx, top, bot, int(xs.min()), int(xs.max()))


def crop_window(fig: Image.Image, fr: dict[str, Any], card_w: int, card_h: int) -> tuple[float, float, float, float]:
    """Compute source-coordinate framing box (x0, y0, x1, y1)."""
    mass = body_mass_mask(fig)
    hx, top, bot, left, right = head_anchor(mass)
    aspect = card_w / float(card_h)
    if "fit_w" in fr:
        w = max(8.0, (right - left) * float(fr["fit_w"]))
        h = w / aspect
        cx = (left + right) * 0.5 + (right - left) * float(fr.get("cx_shift", 0.0))
        y1 = bot + h * 0.04
        y0 = y1 - h
        if y0 > top - h * 0.06:
            y0 = top - h * 0.06
            y1 = y0 + h
        return (cx - w * 0.5, y0, cx + w * 0.5, y1)

    h = max(8.0, (bot - top) * float(fr.get("crop_h", 0.80)))
    w = h * aspect
    head_pad = float(fr.get("head_pad", 0.07))
    if fr.get("include_mount_head"):
        rows = mass[int(top + (bot - top) * 0.25):max(top + 1, int(top + (bot - top) * 0.55))]
        _, xs = np.where(rows)
        front_x = float(np.percentile(xs, 98)) if xs.size else float(right)
        w = max(w, (front_x - hx) / 0.72)
        h = w / aspect
        y0 = top - h * head_pad
        cx = hx + w * 0.20
        return (cx - w * 0.5, y0, cx + w * 0.5, y0 + h)

    y0 = top - h * head_pad
    cx = hx + w * float(fr.get("cx_bias", 0.06))
    return (cx - w * 0.5, y0, cx + w * 0.5, y0 + h)


def extract_box(fig: Image.Image, box: tuple[float, float, float, float], card_w: int, card_h: int) -> Image.Image:
    x0, y0, x1, y1 = box
    pad = max(64, int(max(-x0, -y0, x1 - fig.width, y1 - fig.height)) + 32)
    big = Image.new("RGBA", (fig.width + pad * 2, fig.height + pad * 2), (0, 0, 0, 0))
    big.alpha_composite(fig, (pad, pad))
    return big.resize((card_w, card_h), Image.LANCZOS, box=(x0 + pad, y0 + pad, x1 + pad, y1 + pad))


def ink_up(img: Image.Image) -> Image.Image:
    """Subtle line darkening + unsharp mask compensating upscale softening on ink art."""
    rgb = img.convert("RGB")
    a = img.getchannel("A")
    sharp = rgb.filter(ImageFilter.UnsharpMask(radius=1.6, percent=90, threshold=1))
    arr = np.asarray(sharp, dtype=np.float32) / 255.0
    lum = arr.mean(axis=-1)
    edge = np.asarray(Image.fromarray((lum * 255.0).astype(np.uint8)).filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    edge = np.clip((edge - 0.10) * 2.2, 0.0, 1.0) * (lum < 0.55)
    arr = arr * (1.0 - edge[..., None] * 0.35)
    out = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))
    return Image.merge("RGBA", (*out.split(), a))


def smooth_noise(h: int, w: int, seed: int, blur: float, up: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = rng.random((max(2, h // up), max(2, w // up))).astype(np.float32)
    img = Image.fromarray((n * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))
    if up > 1:
        img = img.resize((w, h), Image.BICUBIC)
    v = np.asarray(img, dtype=np.float32) / 255.0
    return (v - float(v.min())) / max(1e-6, float(v.max() - v.min()))


def make_card(
    sprite_path: Path,
    *,
    card_id: str,
    wash_rgb: tuple[int, int, int],
    paper_rgb: tuple[int, int, int] = (236, 228, 210),
    framing: dict[str, Any] | None = None,
    card_w: int = 160,
    card_h: int = 240,
    do_ink_up: bool = True,
    flip_x: bool = False,
) -> Image.Image:
    """Render one SSOT unit portrait card from a transparent idle sprite."""
    fr = framing or DEFAULT_FRAMING["infantry"]
    fig = Image.open(sprite_path).convert("RGBA")
    if flip_x:
        fig = fig.transpose(Image.FLIP_LEFT_RIGHT)
    seed = zlib.crc32(card_id.encode("utf-8")) & 0xFFFFFFFF

    cropped = extract_box(fig, crop_window(fig, fr, card_w, card_h), card_w, card_h)
    if do_ink_up:
        cropped = ink_up(cropped)
    f = np.asarray(cropped, dtype=np.float32) / 255.0

    fade = max(0.01, float(fr.get("fade", 0.28)))
    yy = np.linspace(0.0, 1.0, card_h, dtype=np.float32)[:, None]
    rough = smooth_noise(card_h, card_w, seed + 3, 1.0, up=2)
    t = np.clip((1.0 - yy - rough * 0.08) / fade, 0.0, 1.0) ** 1.4
    alpha = f[..., 3] * t

    _, xs = np.where(alpha > 0.3)
    cx_frac = float(xs.mean() / card_w) if xs.size else 0.5

    yy2, xx2 = np.mgrid[0:card_h, 0:card_w].astype(np.float32)
    paper = np.asarray(paper_rgb, dtype=np.float32) / 255.0
    base = np.broadcast_to(paper, (card_h, card_w, 3)).copy()
    fib = smooth_noise(card_h, card_w, seed, 0.7) - 0.5
    cloud = smooth_noise(card_h, card_w, seed + 1, 2.5, up=4)
    base = base * (0.96 + cloud[..., None] * 0.05) + fib[..., None] * 0.035

    wc = np.asarray(wash_rgb, dtype=np.float32) / 255.0
    d = np.sqrt(((xx2 - card_w * cx_frac) / (card_w * 0.48)) ** 2 + ((yy2 - card_h * 0.40) / (card_h * 0.36)) ** 2)
    blot_n = smooth_noise(card_h, card_w, seed + 2, 1.2, up=3)
    blot = (np.clip(1.15 - d - blot_n * 0.35, 0.0, 1.0) ** 1.3) * 0.42
    bg = np.clip(base * (1.0 - blot[..., None]) + (base * wc * 1.25) * blot[..., None], 0.0, 1.0)

    sh = Image.fromarray((alpha * 255.0).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))
    sh_a = np.roll(np.roll(np.asarray(sh, dtype=np.float32) / 255.0, 3, axis=0), 2, axis=1) * 0.22
    bg = bg * (1.0 - sh_a[..., None])

    out = bg * (1.0 - alpha[..., None]) + f[..., :3] * alpha[..., None]
    edge = np.maximum(np.abs((xx2 / card_w - 0.5) * 2.0), np.abs((yy2 / card_h - 0.5) * 2.0))
    out = out * (1.0 - np.clip(edge - 0.82, 0.0, 1.0)[..., None] * 0.6)
    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate SSOT unit cards from idle sprites")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sprites", type=Path, required=True, help="Directory containing idle sprite images")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for card WebPs")
    ap.add_argument("--sheet", type=Path, default=None, help="Optional contact sheet JPEG path")
    ap.add_argument("--backup", type=Path, default=None, help="Optional backup dir before overwrite")
    ap.add_argument("--only", default="", help="Comma-separated card IDs")
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()

    cfg = load_json(args.config)
    cw, ch = int(cfg.get("card_w", 160)), int(cfg.get("card_h", 240))
    paper = tuple(int(v) for v in cfg.get("paper_rgb", [236, 228, 210]))
    do_ink = bool(cfg.get("ink_up", True))
    factions = cfg.get("factions") or {"default": [120, 108, 88]}
    framing_tbl = {**DEFAULT_FRAMING, **(cfg.get("framing") or {})}
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None

    rendered: list[Image.Image] = []
    for cid in sorted((cfg.get("units") or {}).keys()):
        if only and cid not in only:
            continue
        ucfg = cfg["units"][cid]
        sp_path = args.sprites / ucfg.get("sprite", f"{cid}_idle.webp")
        if not sp_path.is_file():
            raise FileNotFoundError(f"Card {cid!r}: missing idle sprite {sp_path}")
        fac = ucfg.get("faction", "default")
        wash = tuple(int(v) for v in factions.get(fac, factions.get("default", [120, 108, 88])))
        prof_name = ucfg.get("profile", "infantry")
        fr = {**framing_tbl.get(prof_name, DEFAULT_FRAMING["infantry"]), **(ucfg.get("framing_override") or {})}
        card = make_card(
            sp_path,
            card_id=cid,
            wash_rgb=wash,
            paper_rgb=paper,
            framing=fr,
            card_w=cw,
            card_h=ch,
            do_ink_up=bool(ucfg.get("ink_up", do_ink)),
            flip_x=bool(ucfg.get("flip_x", False)),
        )
        dst = args.out / f"{cid}.webp"
        atomic_save_image(card, dst, backup_dir=args.backup, quality=args.quality, method=4)
        rendered.append(card)
        print(f"[OK] {dst} ({cw}x{ch})")

    if args.sheet and rendered:
        cols = min(7, len(rendered))
        rows = (len(rendered) + cols - 1) // cols
        sh = Image.new("RGB", (cols * (cw + 8), rows * (ch + 8)), (24, 18, 14))
        for i, im in enumerate(rendered):
            sh.paste(im, ((i % cols) * (cw + 8) + 4, (i // cols) * (ch + 8) + 4))
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        sh.save(args.sheet, "JPEG", quality=92)
        print(f"[OK] Contact sheet -> {args.sheet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
