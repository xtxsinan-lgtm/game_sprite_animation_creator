#!/usr/bin/env python3
"""Build lossless 16:9 solid chroma-key input plates (default 1280x720 #FF00FF) for AI video models.

Always saves plates as lossless PNG (never pre-compressed JPEG, which drifts border RGB away from
exact (255,0,255)). Records exact `sc_plate` (sprite-to-plate scale factor) and subject bounding
box / ground baseline inside `plates_manifest.json` so `video_to_strips.py` can restore exact
1:1 pixel density (e.g., 2x HiDPI `scale: 0.5` for combat units).

Modes:
  1. Batch directory of `*_idle.webp` / `*.png` sprites (loop plates):
       python3 prep_video_plates.py batch --in units/ --out work/plates/
                                          [--max-w 680 --max-h 460 --bottom-frac 0.84 --key magenta]
  2. Dual-keyframe morph pair (anchor-aligned State A <-> State B on identical 16:9 canvas):
       python3 prep_video_plates.py morph-pair --a wagon.webp --b camp.webp --out work/plates/
                                               --a-name wagon --b-name camp [--a-scale-rel 0.52]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from _common import IMAGE_EXTS, atomic_save_image, parse_hex_color, resize_premult, save_json_atomic

KEY_COLORS: dict[str, tuple[int, int, int]] = {
    "magenta": (255, 0, 255),
    "green": (0, 255, 0),
}


def composite_on_chroma(
    rgba: np.ndarray,
    *,
    plate_w: int = 1280,
    plate_h: int = 720,
    max_w: int = 680,
    max_h: int = 460,
    bottom_frac: float = 0.84,
    center_x_frac: float = 0.50,
    bg_rgb: tuple[int, int, int] = (255, 0, 255),
    alpha_tight_crop: bool = False,
    explicit_scale: float | None = None,
    align_mode: str = "bottom",
    center_y_frac: float = 0.52,
) -> tuple[Image.Image, dict[str, Any]]:
    """Place an RGBA sprite cleanly onto a solid RGB chroma plate and return (PIL RGB, metadata)."""
    src = rgba
    crop_off = (0, 0)
    if alpha_tight_crop:
        ys, xs = np.where(src[..., 3] > 16)
        if xs.size == 0:
            raise ValueError("Input sprite has no visible foreground pixels (alpha > 16)")
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        src = src[y0:y1, x0:x1]
        crop_off = (x0, y0)

    sh, sw = src.shape[:2]
    sc = float(explicit_scale) if explicit_scale is not None else min(max_w / max(1, sw), max_h / max(1, sh))
    rw = max(1, int(round(sw * sc)))
    rh = max(1, int(round(sh * sc)))
    rs = resize_premult(src, rw, rh)

    px = int(round(plate_w * center_x_frac - rw * 0.5))
    if align_mode == "center":
        py = int(round(plate_h * center_y_frac - rh * 0.5))
    else:
        py = int(round(plate_h * bottom_frac - rh))

    # Clamp inside canvas cleanly so foreground is never truncated by plate border
    px = max(8, min(plate_w - rw - 8, px)) if rw <= plate_w - 16 else max(0, (plate_w - rw) // 2)
    py = max(8, min(plate_h - rh - 8, py)) if rh <= plate_h - 16 else max(0, (plate_h - rh) // 2)

    canvas = np.empty((plate_h, plate_w, 3), dtype=np.float32)
    canvas[:] = np.asarray(bg_rgb, dtype=np.float32)

    sx0, sy0 = max(0, -px), max(0, -py)
    dx0, dy0 = max(0, px), max(0, py)
    cw = min(rw - sx0, plate_w - dx0)
    ch = min(rh - sy0, plate_h - dy0)
    if cw <= 0 or ch <= 0:
        raise ValueError("Sprite falls completely outside chroma plate bounds")

    patch = rs[sy0:sy0 + ch, sx0:sx0 + cw].astype(np.float32)
    al = patch[..., 3:4] / 255.0
    # Composite straight over pure chroma background (smooth anti-aliased transition)
    canvas[dy0:dy0 + ch, dx0:dx0 + cw] = patch[..., :3] * al + canvas[dy0:dy0 + ch, dx0:dx0 + cw] * (1.0 - al)
    plate_im = Image.fromarray(canvas.round().clip(0, 255).astype(np.uint8), "RGB")

    # Record visible foreground baseline on plate
    vis_y, vis_x = np.where(rs[..., 3] > 30)
    fg_cx = float(px + (vis_x.min() + vis_x.max()) * 0.5) if vis_x.size else float(px + rw * 0.5)
    fg_by = float(py + vis_y.max()) if vis_y.size else float(py + rh)

    info = {
        "align_mode": align_mode,
        "bg_rgb": list(bg_rgb),
        "crop_off": list(crop_off),
        "fg_by": round(fg_by, 2),
        "fg_cx": round(fg_cx, 2),
        "paste_xy": [px, py],
        "plate_h": plate_h,
        "plate_w": plate_w,
        "resized_wh": [rw, rh],
        "sc_plate": round(sc, 6),
        "src_wh": [int(rgba.shape[1]), int(rgba.shape[0])],
    }
    return plate_im, info


def cmd_batch(args: argparse.Namespace) -> int:
    bg_rgb = parse_hex_color(args.bg_hex) if args.bg_hex else KEY_COLORS[args.key]
    in_dir: Path = args.in_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None

    files = sorted(
        p for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.name.endswith(args.suffix_filter)
    ) if args.suffix_filter else sorted(
        p for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No matching sprite files found in {in_dir}")

    manifest: dict[str, Any] = {}
    for p in files:
        stem = p.stem
        uid = stem[:-len(args.strip_suffix)] if (args.strip_suffix and stem.endswith(args.strip_suffix)) else stem
        if only and uid not in only:
            continue
        im = Image.open(p).convert("RGBA")
        if args.frame_width > 0:
            im = im.crop((0, 0, min(args.frame_width, im.width), im.height))
        rgba = np.asarray(im)
        plate, info = composite_on_chroma(
            rgba,
            plate_w=args.plate_w,
            plate_h=args.plate_h,
            max_w=args.max_w,
            max_h=args.max_h,
            bottom_frac=args.bottom_frac,
            center_x_frac=args.center_x_frac,
            bg_rgb=bg_rgb,
            alpha_tight_crop=args.tight_crop,
            align_mode=args.align,
        )
        out_name = f"{uid}{args.out_suffix}.png"
        out_p = out_dir / out_name
        atomic_save_image(plate, out_p, fmt="PNG")
        info["plate_file"] = out_name
        info["src_file"] = p.name
        manifest[uid] = info
        print(f"[OK] {uid}: {rgba.shape[1]}x{rgba.shape[0]} -> {out_name} (sc_plate={info['sc_plate']:.4f})")

    mf_path = out_dir / "plates_manifest.json"
    save_json_atomic(mf_path, {"bg_rgb": list(bg_rgb), "key": args.key, "plates": manifest})
    print(f"[OK] Wrote {mf_path} ({len(manifest)} plates)")
    return 0


def cmd_morph_pair(args: argparse.Namespace) -> int:
    bg_rgb = parse_hex_color(args.bg_hex) if args.bg_hex else KEY_COLORS[args.key]
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    im_a = np.asarray(Image.open(args.a).convert("RGBA"))
    im_b = np.asarray(Image.open(args.b).convert("RGBA"))

    # Anchor B (typically larger target state, e.g. deployed camp/fortress) at center;
    # scale A relative to B's rendered width so transitions match in-game scale ratio.
    plate_b, info_b = composite_on_chroma(
        im_b,
        plate_w=args.plate_w,
        plate_h=args.plate_h,
        max_w=args.max_w,
        max_h=args.max_h,
        bg_rgb=bg_rgb,
        alpha_tight_crop=True,
        align_mode="center",
        center_y_frac=args.center_y_frac,
    )
    b_rw = info_b["resized_wh"][0]
    ys_a, xs_a = np.where(im_a[..., 3] > 16)
    a_trim_w = max(1, int(xs_a.max() - xs_a.min() + 1)) if xs_a.size else im_a.shape[1]
    sc_a = (b_rw * args.a_scale_rel) / a_trim_w
    plate_a, info_a = composite_on_chroma(
        im_a,
        plate_w=args.plate_w,
        plate_h=args.plate_h,
        bg_rgb=bg_rgb,
        alpha_tight_crop=True,
        explicit_scale=sc_a,
        align_mode="center",
        center_x_frac=args.a_cx_frac,
        center_y_frac=args.a_cy_frac,
    )
    pa = out_dir / f"{args.a_name}.png"
    pb = out_dir / f"{args.b_name}.png"
    atomic_save_image(plate_a, pa, fmt="PNG")
    atomic_save_image(plate_b, pb, fmt="PNG")
    info_a["plate_file"], info_a["src_file"] = pa.name, args.a.name
    info_b["plate_file"], info_b["src_file"] = pb.name, args.b.name

    mf_path = out_dir / "plates_manifest.json"
    existing = {}
    if mf_path.is_file():
        import json
        existing = json.loads(mf_path.read_text(encoding="utf-8")).get("plates", {})
    existing[args.a_name] = info_a
    existing[args.b_name] = info_b
    save_json_atomic(mf_path, {"bg_rgb": list(bg_rgb), "key": args.key, "plates": existing})
    print(f"[OK] Morph pair: {pa.name} (sc={info_a['sc_plate']:.4f}) <-> {pb.name} (sc={info_b['sc_plate']:.4f})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 16:9 lossless solid chroma-key plates for AI video")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("batch", help="Build loop plates for a directory of idle sprites")
    b.add_argument("--in", dest="in_dir", type=Path, required=True)
    b.add_argument("--out", dest="out_dir", type=Path, required=True)
    b.add_argument("--suffix-filter", default="_idle.webp", help="Only read filenames ending with this (empty=all)")
    b.add_argument("--strip-suffix", default="_idle", help="Suffix stripped from stem to form unit ID")
    b.add_argument("--out-suffix", default="", help="Optional suffix appended before .png (e.g. _S0_16x9)")
    b.add_argument("--only", default="", help="Comma-separated unit IDs")
    b.add_argument("--frame-width", type=int, default=0, help="If >0, crop first frame [0:W] from multi-frame strip")
    b.add_argument("--plate-w", type=int, default=1280)
    b.add_argument("--plate-h", type=int, default=720)
    b.add_argument("--max-w", type=int, default=680, help="Max subject width leaving generous swing/gallop headroom")
    b.add_argument("--max-h", type=int, default=460, help="Max subject height leaving headroom for jumps/weapons")
    b.add_argument("--bottom-frac", type=float, default=0.84, help="Baseline vertical fraction (0.82-0.86 recommended)")
    b.add_argument("--center-x-frac", type=float, default=0.50)
    b.add_argument("--align", choices=["bottom", "center"], default="bottom")
    b.add_argument("--tight-crop", action="store_true", help="Tight-crop transparent border before computing scale")
    b.add_argument("--key", choices=["magenta", "green"], default="magenta")
    b.add_argument("--bg-hex", default="", help="Optional explicit '#RRGGBB' override")

    mp = sub.add_parser("morph-pair", help="Build anchor-aligned dual-keyframe plates [A, B]")
    mp.add_argument("--a", type=Path, required=True, help="State A sprite (e.g. packed wagon)")
    mp.add_argument("--b", type=Path, required=True, help="State B sprite (e.g. unpacked camp)")
    mp.add_argument("--a-name", required=True)
    mp.add_argument("--b-name", required=True)
    mp.add_argument("--out", dest="out_dir", type=Path, required=True)
    mp.add_argument("--plate-w", type=int, default=1280)
    mp.add_argument("--plate-h", type=int, default=720)
    mp.add_argument("--max-w", type=int, default=820)
    mp.add_argument("--max-h", type=int, default=540)
    mp.add_argument("--a-scale-rel", type=float, default=0.48, help="Rendered width of A as fraction of B width")
    mp.add_argument("--center-y-frac", type=float, default=0.52)
    mp.add_argument("--a-cx-frac", type=float, default=0.50)
    mp.add_argument("--a-cy-frac", type=float, default=0.54)
    mp.add_argument("--key", choices=["magenta", "green"], default="magenta")
    mp.add_argument("--bg-hex", default="")

    args = ap.parse_args()
    return cmd_batch(args) if args.cmd == "batch" else cmd_morph_pair(args)


if __name__ == "__main__":
    sys.exit(main())
