#!/usr/bin/env python3
"""Shared deterministic utilities for the sprite animation pipeline (SSOT).

Provides:
- Atomic file writes & first-time backup protection (never delete live assets first)
- Deterministic sorted JSON read/write
- Premultiplied alpha LANCZOS resizing (eliminates dark/magenta edge halos)
- Checkerboard & parchment QC contact-sheet rendering
- Video decode & integrity validation
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTS = (".png", ".webp", ".jpg", ".jpeg")


def smoothstep(x: np.ndarray | float, edge0: float, edge1: float) -> np.ndarray:
    """Standard C1 smoothstep ramp mapped to [0, 1]."""
    t = np.clip((np.asarray(x, dtype=np.float32) - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def find_image(directory: Path, stem: str, exts: Sequence[str] = IMAGE_EXTS) -> Path | None:
    """Find first existing image file matching <directory>/<stem><ext>."""
    for ext in exts:
        p = directory / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def load_json(path: Path) -> Any:
    """Fail-loud UTF-8 JSON loader."""
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_atomic(path: Path, data: Any, indent: int = 2) -> None:
    """Atomically write deterministically key-sorted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    payload = json.dumps(data, ensure_ascii=False, indent=indent, sort_keys=True) + "\n"
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def backup_once(live_path: Path, backup_dir: Path, backup_name: str | None = None) -> Path | None:
    """Copy a live asset to backup_dir ONLY if not already backed up (preserves original baseline)."""
    if not live_path.is_file():
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / (backup_name or live_path.name)
    if not dst.exists():
        shutil.copy2(live_path, dst)
    return dst


def atomic_save_image(
    img: Image.Image,
    dst: Path,
    *,
    fmt: str | None = None,
    backup_dir: Path | None = None,
    verify: bool = True,
    **save_kwargs: Any,
) -> Path:
    """Write image via temp file + optional Pillow verify + atomic os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if backup_dir is not None:
        backup_once(dst, backup_dir)
    suffix = dst.suffix or ".webp"
    tmp = dst.parent / f".{dst.stem}.tmp{suffix}"
    if fmt is None:
        ext = suffix.lower()
        fmt = {".webp": "WEBP", ".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}.get(ext, "PNG")
    try:
        img.save(tmp, format=fmt, **save_kwargs)
        if verify:
            with Image.open(tmp) as chk:
                chk.verify()
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return dst


def atomic_copy_file(src: Path, dst: Path, backup_dir: Path | None = None) -> Path:
    """Copy src to dst atomically with optional first-time backup of existing dst."""
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if backup_dir is not None:
        backup_once(dst, backup_dir)
    tmp = dst.parent / f".{dst.name}.tmp"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return dst


def resize_premult(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize uint8/float32 RGBA array in premultiplied alpha space via LANCZOS.

    Prevents dark or chroma-colored halo bleeding around anti-aliased edges.
    """
    tw = max(1, int(width))
    th = max(1, int(height))
    if rgba.shape[1] == tw and rgba.shape[0] == th:
        return np.clip(rgba, 0, 255).astype(np.uint8)
    arr = rgba.astype(np.float32)
    al = arr[..., 3:4] / 255.0
    pm = np.concatenate([arr[..., :3] * al, arr[..., 3:4]], axis=2).clip(0, 255).astype(np.uint8)
    resized = np.asarray(Image.fromarray(pm, "RGBA").resize((tw, th), Image.LANCZOS)).astype(np.float32)
    ra = np.maximum(resized[..., 3:4], 1.0)
    rgb = np.where(resized[..., 3:4] > 4.0, np.clip(resized[..., :3] * 255.0 / ra, 0.0, 255.0), 0.0)
    out = np.concatenate([rgb, resized[..., 3:4]], axis=2).clip(0, 255).astype(np.uint8)
    return out


def premult_rgba(rgba: np.ndarray) -> np.ndarray:
    """Convert straight RGBA (0..255) to float32 premultiplied RGBA (0..255)."""
    out = rgba.astype(np.float32).copy()
    out[..., :3] *= out[..., 3:4] / 255.0
    return out


def unpremult_rgba(pm: np.ndarray, min_alpha: float = 1e-3) -> np.ndarray:
    """Convert float32 premultiplied RGBA (0..255) back to straight RGBA (0..255)."""
    a = pm[..., 3:4] / 255.0
    rgb = np.where(a > min_alpha, pm[..., :3] / np.maximum(a, min_alpha), 0.0)
    return np.concatenate([np.clip(rgb, 0.0, 255.0), np.clip(pm[..., 3:4], 0.0, 255.0)], axis=2)


def checker_bg(width: int, height: int, cell: int = 8, c0: int = 200, c1: int = 240) -> np.ndarray:
    """Return HxWx3 float32 checkerboard RGB image for transparent sprite inspection."""
    ys, xs = np.mgrid[0:height, 0:width]
    pat = (((xs // max(1, cell)) + (ys // max(1, cell))) % 2).astype(np.float32)
    return (c0 + pat[..., None] * (c1 - c0)).repeat(3, axis=-1)


def parse_hex_color(color_str: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or 'R,G,B' into an (R, G, B) uint8 tuple."""
    s = color_str.strip()
    if s.startswith("#"):
        h = s[1:]
        if len(h) != 6:
            raise ValueError(f"Expected 6-digit hex color '#RRGGBB', got {color_str!r}")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    parts = [int(p.strip()) for p in s.split(",")]
    if len(parts) != 3 or any(not (0 <= v <= 255) for v in parts):
        raise ValueError(f"Expected RGB color 'R,G,B' with values 0..255, got {color_str!r}")
    return (parts[0], parts[1], parts[2])


def save_checker_and_gif(
    strip: Image.Image,
    frames: Sequence[Image.Image],
    out_dir: Path,
    stem: str,
    fps: int = 8,
    gif_bg: tuple[int, int, int] = (226, 214, 186),
    checker_cell: int = 8,
) -> tuple[Path, Path | None]:
    """Save checkerboard JPEG + optional animated preview GIF for a sprite strip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sa = np.asarray(strip.convert("RGBA")).astype(np.float32)
    cb = checker_bg(strip.width, strip.height, cell=checker_cell)
    al = sa[..., 3:4] / 255.0
    chk_path = out_dir / f"check_{stem}.jpg"
    Image.fromarray((sa[..., :3] * al + cb * (1.0 - al)).clip(0, 255).astype(np.uint8)).save(
        chk_path, "JPEG", quality=90
    )
    gif_path: Path | None = None
    if len(frames) > 1:
        gif_frames = []
        for fr in frames:
            bg = Image.new("RGBA", fr.size, gif_bg + (255,))
            bg.alpha_composite(fr.convert("RGBA"))
            gif_frames.append(bg.convert("RGB"))
        gif_path = out_dir / f"anim_{stem}.gif"
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=max(20, int(round(1000.0 / max(1, fps)))),
            loop=0,
        )
    return chk_path, gif_path


def make_contact_grid(
    rows: Sequence[tuple[str, Sequence[tuple[str, Image.Image]]]],
    out_path: Path,
    *,
    cell_w: int = 240,
    cell_h: int = 180,
    bg_rgb: tuple[int, int, int] = (226, 214, 186),
    header_h: int = 22,
    quality: int = 90,
) -> Path | None:
    """Render a labelled multi-row visual QC contact sheet JPEG."""
    if not rows:
        return None
    max_cols = max((len(items) for _, items in rows), default=0)
    if max_cols == 0:
        return None
    canvas = Image.new("RGB", (cell_w * max_cols, cell_h * len(rows)), bg_rgb)
    draw = ImageDraw.Draw(canvas)
    for r_idx, (row_label, items) in enumerate(rows):
        y_top = r_idx * cell_h
        for c_idx, (cell_label, im) in enumerate(items):
            x_left = c_idx * cell_w
            rgba = im.convert("RGBA")
            sc = min((cell_w - 10) / max(1, rgba.width), (cell_h - header_h - 6) / max(1, rgba.height))
            nw = max(1, int(round(rgba.width * sc)))
            nh = max(1, int(round(rgba.height * sc)))
            rs = Image.fromarray(resize_premult(np.asarray(rgba), nw, nh), "RGBA")
            px = x_left + (cell_w - nw) // 2
            py = y_top + header_h + (cell_h - header_h - nh) // 2
            canvas.paste(rs, (px, py), rs)
            draw.rectangle([x_left, y_top, x_left + cell_w - 1, y_top + cell_h - 1], outline=(160, 146, 120))
            title = f"{row_label} {cell_label}" if c_idx == 0 else cell_label
            draw.text((x_left + 5, y_top + 4), title[:36], fill=(38, 28, 18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "JPEG", quality=quality)
    return out_path


def validate_video(
    path: Path,
    *,
    min_frames: int = 40,
    min_w: int = 640,
    min_h: int = 360,
    min_bytes: int = 100_000,
) -> tuple[bool, int, int, int]:
    """Check whether an MP4/video file is decodable and meets minimum resolution/length gates."""
    import cv2

    if not path.is_file() or path.stat().st_size < min_bytes:
        return (False, 0, 0, 0)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return (False, 0, 0, 0)
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
    finally:
        cap.release()
    return (bool(ok and n >= min_frames and w >= min_w and h >= min_h), n, w, h)


def read_video_rgb(path: Path, min_frames: int = 1) -> list[np.ndarray]:
    """Decode all frames of a video file as HxWx3 uint8 RGB numpy arrays."""
    import cv2

    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < min_frames:
        raise RuntimeError(f"Video {path} decoded only {len(frames)} frames (required >= {min_frames})")
    return frames


def sorted_unique(items: Iterable[str]) -> list[str]:
    """Return deterministically sorted unique strings."""
    return sorted(set(items))
