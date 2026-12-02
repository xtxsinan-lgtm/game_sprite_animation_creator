#!/usr/bin/env python3
"""Extract raw video contact sheets (6-8 evenly spaced frames + telemetry) BEFORE slicing strips.

Always visually inspect raw contact sheets (`sheets/*.jpg`) before slicing into production assets!
Checks per clip:
  - Frame count, resolution, file size
  - Mean inter-frame motion L1 (flags frozen videos immediately!)
  - Border chroma flatness (flags lighting flicker / background fade-to-black / vignettes!)
  - Start-to-end L1 diff (for loop clips, checks whether model returned cleanly to exact first frame)

CLI usage:
  python3 extract_video_qc.py --videos work/videos/ --out work/sheets/ [--samples 8 --key magenta]
                              [--only id1,id2] [--per-sheet 8]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from _common import make_contact_grid, read_video_rgb, save_json_atomic


def video_telemetry(frames: list[np.ndarray], key: str = "magenta") -> dict[str, Any]:
    small = [cv2.resize(f, (256, 144)).astype(np.float32) for f in frames]
    step_l1 = [float(np.abs(small[i + 1] - small[i]).mean()) for i in range(len(small) - 1)]
    loop_l1 = float(np.abs(small[0] - small[-1]).mean())
    target = np.array([255.0, 0.0, 255.0] if key == "magenta" else [0.0, 255.0, 0.0], dtype=np.float32)
    border_errs = []
    for s in small[::max(1, len(small) // 12)]:
        b = np.concatenate([s[:4].reshape(-1, 3), s[-4:].reshape(-1, 3), s[:, :4].reshape(-1, 3), s[:, -4:].reshape(-1, 3)], axis=0)
        border_errs.append(float(np.abs(b - target).mean()))
    return {
        "border_chroma_err_max": round(max(border_errs), 2),
        "frames": len(frames),
        "height": int(frames[0].shape[0]),
        "loop_endpoint_l1": round(loop_l1, 2),
        "motion_mean_l1": round(float(np.mean(step_l1)) if step_l1 else 0.0, 2),
        "motion_peak_l1": round(float(np.max(step_l1)) if step_l1 else 0.0, 2),
        "width": int(frames[0].shape[1]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build raw-video visual QC contact sheets")
    ap.add_argument("--videos", type=Path, required=True, help="Directory of .mp4 files")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for contact sheet JPEGs")
    ap.add_argument("--samples", type=int, default=8, help="Sampled frames per video row (6-8 recommended)")
    ap.add_argument("--per-sheet", type=int, default=8, help="Max video rows per JPEG sheet")
    ap.add_argument("--cell-w", type=int, default=240)
    ap.add_argument("--cell-h", type=int, default=156)
    ap.add_argument("--key", choices=["magenta", "green"], default="magenta")
    ap.add_argument("--only", default="", help="Comma-separated video stems")
    args = ap.parse_args()

    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    mp4s = sorted(p for p in args.videos.glob("*.mp4") if not only or p.stem in only)
    if not mp4s:
        raise FileNotFoundError(f"No matching .mp4 files found in {args.videos}")

    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    rows: list[tuple[str, list[tuple[str, Image.Image]]]] = []

    for mp4 in mp4s:
        frames = read_video_rgb(mp4, min_frames=2)
        tel = video_telemetry(frames, key=args.key)
        tel["kb"] = int(round(mp4.stat().st_size / 1024.0))
        flags = []
        if tel["motion_mean_l1"] < 0.15:
            flags.append("LOW_MOTION")
        if tel["border_chroma_err_max"] > 35.0:
            flags.append("BG_DRIFT")
        tel["flags"] = flags
        report[mp4.stem] = tel

        idxs = np.linspace(0, len(frames) - 1, min(args.samples, len(frames))).round().astype(int).tolist()
        thumbs = [(f"f{i}", Image.fromarray(frames[i], "RGB")) for i in idxs]
        rows.append((mp4.stem, thumbs))
        tag = f" FLAGS={flags}" if flags else ""
        print(
            f"[QC] {mp4.stem:28s} {tel['frames']:3d}f {tel['width']}x{tel['height']} "
            f"mot={tel['motion_mean_l1']:4.2f} endL1={tel['loop_endpoint_l1']:4.2f} "
            f"bgErr={tel['border_chroma_err_max']:4.1f}{tag}"
        )

    sheet_idx = 0
    for i in range(0, len(rows), max(1, args.per_sheet)):
        batch = rows[i:i + max(1, args.per_sheet)]
        out_jpg = args.out / f"raw_qc_sheet_{sheet_idx:02d}.jpg"
        make_contact_grid(batch, out_jpg, cell_w=args.cell_w, cell_h=args.cell_h, bg_rgb=(42, 34, 26))
        print(f"[OK] Saved {out_jpg} ({len(batch)} rows)")
        sheet_idx += 1

    save_json_atomic(args.out / "raw_qc_report.json", report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
