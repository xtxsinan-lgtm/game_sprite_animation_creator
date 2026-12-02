#!/usr/bin/env python3
"""Deterministic long-weapon / polearm / barrel length post-processor for RGBA sprite strips.

AI generators struggle to maintain exact polearm/spear/staff/rifle proportions across poses.
This module adjusts shaft length along the detected (or explicit) shaft axis:
  - `ext > 0`: slice tip, translate forward along axis, fill gap with cleanest shaft cross-section.
  - `ext < 0`: pull tip back along axis, erase excess shaft (never touching solid body).
  - `trim > 0`: shorten overhanging rear tail past grip and restore butt cap.
  - `trim < 0`: extend rear tail backward along axis and fill with shaft cross-section.
  - Overlapped body pixels exposed by erasing are restored via OpenCV Telea inpainting.
  - Horizontal padding is strictly symmetric so `anchor_x = 0.5` is preserved; vertical padding
    recalculates `anchor_y` to keep the ground contact line locked to the pixel.

CLI usage:
  python3 weapon_tune.py --in unit_clash.webp --out unit_clash_tuned.webp --frames 4 --opt '{"ext": 48}'
  python3 weapon_tune.py --config weapon_tune.json --dir units/ --meta frames.json [--only id1,id2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from _common import atomic_save_image, load_json, save_json_atomic


def load_conf(path: Path) -> dict[str, Any]:
    """Load weapon_tune JSON ignoring documentation keys prefixed with '_'."""
    raw = load_json(path)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def _detect_axis(a: np.ndarray, body: np.ndarray, fw: int, angle: tuple[float, float]) -> tuple[float, float, float, float]:
    thin = (a & ~body).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(thin, 1, np.pi / 360.0, 20, minLineLength=max(12, fw * 0.10), maxLineGap=60)
    if lines is None:
        raise RuntimeError("weapon_tune: failed to detect shaft axis; specify explicit 'axis': [x1,y1,x2,y2]")
    lo, hi = float(angle[0]), float(angle[1])
    best, best_len = None, -1.0
    for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        ln = float(np.hypot(x2 - x1, y2 - y1))
        if lo <= ang <= hi and ln > best_len:
            best, best_len = (x1, y1, x2, y2), ln
    if best is None:
        raise RuntimeError(f"weapon_tune: no shaft line found within angle range {angle}; specify explicit 'axis'")
    return best


def _refine_axis(
    a: np.ndarray,
    body: np.ndarray,
    ax: tuple[float, float, float, float],
    tol: float,
    lock_ends: bool = False,
) -> tuple[float, float, float, float]:
    """Iteratively re-fit shaft centerline via SVD inside ±tol band (rejecting reins/cloth outliers)."""
    x1, y1, x2, y2 = map(float, ax)
    d = np.array([x2 - x1, y2 - y1], dtype=float)
    nrm_len = float(np.linalg.norm(d))
    if nrm_len < 1e-5:
        return (x1, y1, x2, y2)
    d /= nrm_len
    nrm = np.array([-d[1], d[0]], dtype=float)
    ys, xs = np.nonzero(a & ~body)
    if xs.size == 0:
        return (x1, y1, x2, y2)
    s = (xs - x1) * nrm[0] + (ys - y1) * nrm[1]
    t0 = (xs - x1) * d[0] + (ys - y1) * d[1]
    pad_t = 4.0 if lock_ends else 25.0
    m = (np.abs(s) < tol) & (t0 >= -pad_t) & (t0 <= nrm_len + pad_t)
    if int(m.sum()) < 15:
        return (x1, y1, x2, y2)
    P = np.stack([xs[m], ys[m]], axis=1).astype(float)
    v = d
    for keep in (4.0, 2.5, 1.8):
        c = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        v = vt[0] if float(np.dot(vt[0], d)) >= 0 else -vt[0]
        r = np.abs((P[:, 0] - c[0]) * (-v[1]) + (P[:, 1] - c[1]) * v[0])
        if int((r < keep).sum()) < 15:
            break
        P = P[r < keep]
    c = P.mean(axis=0)
    if lock_ends:
        t_start = (x1 - c[0]) * v[0] + (y1 - c[1]) * v[1]
        t_end = (x2 - c[0]) * v[0] + (y2 - c[1]) * v[1]
        p1, p2 = c + v * t_start, c + v * t_end
    else:
        tt = (P[:, 0] - c[0]) * v[0] + (P[:, 1] - c[1]) * v[1]
        p1, p2 = c + v * float(tt.min()), c + v * float(tt.max())
    return (float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]))


def _auto_tcut(tb: np.ndarray, tmax: float, gap: int = 4, head_reach: float = 15.0) -> float:
    """Pick cut station right past the last body/hand/shield segment along the shaft."""
    if tb.size == 0:
        return tmax * 0.6
    vals = np.unique(np.floor(tb).astype(int))
    segs: list[tuple[int, int]] = []
    st = int(vals[0])
    for p, q in zip(vals[:-1], vals[1:]):
        if int(q) - int(p) > gap:
            segs.append((st, int(p)))
            st = int(q)
    segs.append((st, int(vals[-1])))
    if len(segs) >= 2 and segs[-1][1] >= tmax - head_reach:
        return float(segs[-2][1]) + 6.0
    return float(segs[-1][1]) + 6.0


def tune_frame(
    frame: Image.Image,
    opt: dict[str, Any],
    pad_x: int,
    pad_top: int = 0,
    pad_bot: int = 0,
) -> tuple[Image.Image, dict[str, Any] | None]:
    """Adjust one PIL RGBA frame, symmetrically expanding X by pad_x and Y by pad_top/pad_bot."""
    f = np.asarray(frame.convert("RGBA")).copy()
    H, fw = f.shape[:2]
    H2, W2 = H + pad_top + pad_bot, fw + 2 * pad_x
    g = np.zeros((H2, W2, 4), dtype=np.uint8)
    g[pad_top:pad_top + H, pad_x:pad_x + fw] = f
    ext = float(opt.get("ext", 0.0))
    trim = float(opt.get("trim", 0.0))
    if opt.get("skip") or (ext == 0.0 and trim == 0.0):
        return Image.fromarray(g, "RGBA"), None

    bw = float(opt.get("band", 9.0))
    a = f[..., 3] > 40
    kb = int(opt.get("body_k", 15))
    body = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, np.ones((kb, kb), np.uint8)) > 0
    ax = opt.get("axis")
    x1, y1, x2, y2 = tuple(map(float, ax)) if ax else _detect_axis(a, body, fw, tuple(opt.get("angle", (-50.0, 50.0))))
    if not opt.get("no_refine", bool(opt.get("lock_axis"))):
        x1, y1, x2, y2 = _refine_axis(a, body, (x1, y1, x2, y2), float(opt.get("refine", 7.0)), lock_ends=bool(opt.get("lock_axis")))
    if not ax and x2 < x1:
        x1, y1, x2, y2 = x2, y2, x1, y1

    d = np.array([x2 - x1, y2 - y1], dtype=float)
    ax_len = float(np.linalg.norm(d))
    if ax_len < 1e-5:
        raise RuntimeError("weapon_tune: degenerate zero-length shaft axis")
    d /= ax_len
    nrm = np.array([-d[1], d[0]], dtype=float)
    yy, xx = np.mgrid[0:H, 0:fw]
    rx, ry = (xx - x1).astype(float), (yy - y1).astype(float)
    t = rx * d[0] + ry * d[1]
    s = rx * nrm[0] + ry * nrm[1]

    band = a & (np.abs(s) < bw)
    band_e = (f[..., 3] > 0) & (np.abs(s) < bw + 4.0)
    if opt.get("lock_axis"):
        t_lo = float(opt.get("tstart", -2.0))
        t_hi = float(opt.get("tend", ax_len + 2.0))
        band &= (t >= t_lo) & (t <= t_hi)
        band_e &= (t >= t_lo) & (t <= t_hi)
    if not band.any():
        raise RuntimeError("weapon_tune: no opaque pixels inside shaft band; check 'axis' and 'band'")

    on_body = body & (np.abs(s) < bw + 5.0)
    tmax = float(t[band].max())
    if "tcut" in opt:
        tcut = float(opt["tcut"])
    elif opt.get("lock_axis") and "head_len" in opt:
        tcut = tmax - float(opt["head_len"]) - max(0.0, -ext)
    else:
        kc = int(opt.get("cut_k", kb))
        body_c = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, np.ones((kc, kc), np.uint8)) > 0
        tcut = _auto_tcut(t[body_c & (np.abs(s) < bw + 5.0)], tmax)

    if "tend" in opt:
        tend = float(opt["tend"])
    elif opt.get("lock_axis"):
        tend = ax_len + 2.0
    else:
        v = np.unique(np.floor(t[band & (t > tcut)]).astype(int))
        tend = tmax
        if v.size:
            br = np.nonzero(np.diff(v) > 3)[0]
            tend = float(v[br[0]] if br.size else v[-1]) + 1.0

    band &= t <= tend + 2.0
    band_e &= t <= tend + 2.0

    def padm(mask: np.ndarray) -> np.ndarray:
        return np.pad(mask, ((pad_top, pad_bot), (pad_x, pad_x)))

    erased = np.zeros((H2, W2), dtype=bool)
    hw = float(opt.get("head_w", bw))
    hs_lo, hs_hi = opt.get("head_s", [-(hw + 4.0), hw + 4.0])

    if ext != 0.0:
        src_cut = tcut + max(0.0, -ext)
        cand = ((f[..., 3] > 0) & (t > src_cut) & (t <= tend + 2.0) & (s > hs_lo) & (s < hs_hi)).astype(np.uint8)
        _, lab = cv2.connectedComponents(cand, connectivity=8)
        seed = np.unique(lab[band & (t > src_cut) & (t < src_cut + 10.0)])
        tip = np.isin(lab, seed[seed > 0])
        tip = (cv2.dilate(tip.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (cand > 0)
        er = tip if ext > 0.0 else (tip | (band_e & (t > tcut) & ~on_body))
        tipm = padm(tip)
        src = np.where(tipm[..., None], g, 0).astype(np.uint8)
        erased |= padm(er)
        g[padm(er)] = 0

        if ext > 0.0:
            sw = min(bw, 6.0)
            ref_m = band & ~body & (t < tcut) & (np.abs(s) < 3.0)
            ref = np.median(f[ref_m][:, :3].astype(float), axis=0) if int(ref_m.sum()) > 10 else None
            best = None
            for so_c in np.arange(3, 41, 2):
                m_ = band & (np.abs(t - (tcut + so_c)) < 1.0) & (np.abs(s) < sw)
                n_ = int(m_.sum())
                if n_ < 2:
                    continue
                sc = n_ * 3.0 + (float(np.abs(np.median(f[m_][:, :3].astype(float), axis=0) - ref).sum()) if ref is not None else 0.0)
                if best is None or sc < best[0]:
                    best = (sc, float(so_c))
            so = float(opt.get("sec_off", best[1] if best else 6.0))
            sec = band & (np.abs(t - (tcut + so)) < 1.5) & (np.abs(s) < sw)
            ys, xs = np.nonzero(sec)
            end_k = ext + (float(opt.get("taper_len", 0.0)) if opt.get("taper_tip") else 1.0)
            for k in np.arange(-so, end_k, 0.5):
                if opt.get("taper_tip") and k > ext - 12.0:
                    frac = max(0.12, (end_k - k) / max(1.0, end_k - (ext - 12.0)))
                    keep = np.abs(s[ys, xs]) <= max(0.8, sw * 0.55 * frac)
                    ys_k, xs_k = ys[keep], xs[keep]
                else:
                    ys_k, xs_k = ys, xs
                px = np.round(xs_k + pad_x + d[0] * k).astype(int)
                py = np.round(ys_k + pad_top + d[1] * k).astype(int)
                ok = (px >= 0) & (px < W2) & (py >= 0) & (py < H2)
                g[py[ok], px[ok]] = f[ys_k[ok], xs_k[ok]]

        if not opt.get("taper_tip"):
            M = np.float32([[1.0, 0.0, d[0] * ext], [0.0, 1.0, d[1] * ext]])
            moved = cv2.warpAffine(src, M, (W2, H2), flags=cv2.INTER_LINEAR)
            al = moved[..., 3:4].astype(np.float32) / 255.0
            out = moved.astype(np.float32) * al + g.astype(np.float32) * (1.0 - al)
            out[..., 3] = np.maximum(g[..., 3], moved[..., 3])
            g = out.round().clip(0, 255).astype(np.uint8)
            erased &= moved[..., 3] < 128

    tmin = float(t[band].min())
    if trim > 0.0:
        cut = band_e & (t < tmin + trim) & ~on_body
        g[padm(cut)] = 0
        erased |= padm(cut)
        cap = band & (t < tmin + 14.0)
        ys, xs = np.nonzero(cap)
        px = np.round(xs + pad_x + d[0] * trim).astype(int)
        py = np.round(ys + pad_top + d[1] * trim).astype(int)
        ok = (px >= 0) & (px < W2) & (py >= 0) & (py < H2)
        g[py[ok], px[ok]] = f[ys[ok], xs[ok]]
    elif trim < 0.0:
        tail_ext = -trim
        cap = (f[..., 3] > 0) & (t >= tmin - 2.0) & (t < tmin + 12.0) & (np.abs(s) < bw + 3.0)
        src_cap = np.where(padm(cap)[..., None], g, 0).astype(np.uint8)
        er_c = cap & ~on_body
        g[padm(er_c)] = 0
        erased |= padm(er_c)
        sw = min(bw, 6.0)
        sec_t = float(opt.get("tail_sec_off", 14.0))
        sec = band & (np.abs(t - (tmin + sec_t)) < 1.5) & (np.abs(s) < sw)
        if int(sec.sum()) < 2:
            sec = band & (t >= tmin + 4.0) & (t <= tmin + 12.0) & (np.abs(s) < sw)
        ys, xs = np.nonzero(sec)
        for k in np.arange(-tail_ext - 2.0, sec_t, 0.5):
            px = np.round(xs + pad_x + d[0] * (k - sec_t + 8.0)).astype(int)
            py = np.round(ys + pad_top + d[1] * (k - sec_t + 8.0)).astype(int)
            ok = (px >= 0) & (px < W2) & (py >= 0) & (py < H2)
            g[py[ok], px[ok]] = f[ys[ok], xs[ok]]
        M = np.float32([[1.0, 0.0, -d[0] * tail_ext], [0.0, 1.0, -d[1] * tail_ext]])
        moved_c = cv2.warpAffine(src_cap, M, (W2, H2), flags=cv2.INTER_LINEAR)
        al = moved_c[..., 3:4].astype(np.float32) / 255.0
        out = moved_c.astype(np.float32) * al + g.astype(np.float32) * (1.0 - al)
        out[..., 3] = np.maximum(g[..., 3], moved_c[..., 3])
        g = out.round().clip(0, 255).astype(np.uint8)
        erased &= moved_c[..., 3] < 128

    kh = int(2 * (bw + 4) + 5)
    under = (f[..., 3] > 128) & ~((s > hs_lo) & (s < hs_hi) & (t > tcut - 2.0))
    if trim > 0.0:
        under &= ~((np.abs(s) < bw + 4.0) & (t < tmin + trim))
    closed = padm(cv2.morphologyEx(under.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kh, kh), np.uint8)) > 0)
    hole = erased & closed & (g[..., 3] < 128)
    if hole.any():
        rgb_inp = cv2.inpaint(np.ascontiguousarray(g[..., :3]), hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        g[hole, :3] = rgb_inp[hole]
        g[hole, 3] = 255

    # Vectorized cleanup of isolated tiny specks adjacent to the erased region
    num, lab, st, _ = cv2.connectedComponentsWithStats((g[..., 3] > 0).astype(np.uint8), connectivity=8)
    if num > 1 and erased.any():
        near = cv2.dilate(erased.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        speck_max = int(opt.get("speck", 150))
        touch = np.unique(lab[near & (lab > 0)])
        drop = [int(cid) for cid in touch if st[cid, cv2.CC_STAT_AREA] < speck_max]
        if drop:
            g[np.isin(lab, drop)] = 0

    info = {"axis": [round(float(v), 1) for v in (x1, y1, x2, y2)], "tcut": round(tcut, 1), "holes": int(hole.sum())}
    return Image.fromarray(g, "RGBA"), info


def needed_pads(opt: dict[str, Any], n: int) -> tuple[int, int, int]:
    """Compute required symmetric horizontal pad and top/bottom vertical pads across frames."""
    h_vals = [0.0]
    top_vals = [int(opt.get("pad_top", 0))]
    bot_vals = [int(opt.get("pad_bot", 0))]
    for i in range(n):
        fo = (opt.get("frames") or {}).get(str(i)) or {}
        if fo.get("skip", opt.get("skip", False)):
            continue
        ext = float(fo.get("ext", opt.get("ext", 0.0)))
        trim = float(fo.get("trim", opt.get("trim", 0.0)))
        h_vals.append(max(0.0, ext, -trim))
        top_vals.append(int(fo.get("pad_top", opt.get("pad_top", 0))))
        bot_vals.append(int(fo.get("pad_bot", opt.get("pad_bot", 0))))
    mx = max(h_vals)
    pad_x = int(np.ceil(mx)) + (8 if mx > 0 else 0)
    return pad_x, max(top_vals), max(bot_vals)


def tighten_symmetric_x(frames: list[Image.Image], margin: int = 6) -> list[Image.Image]:
    """Trim transparent horizontal margin symmetrically around w/2 to preserve anchor_x = 0.5."""
    if not frames:
        return frames
    W = frames[0].width
    cx = W * 0.5
    max_half = 16.0
    for fr in frames:
        xs = np.where((np.asarray(fr)[..., 3] > 8).any(axis=0))[0]
        if xs.size:
            max_half = max(max_half, cx - float(xs.min()), float(xs.max() + 1) - cx)
    hw = int(np.ceil(max_half)) + margin
    if 2 * hw >= W - 2:
        return frames
    x0 = int(round(cx - hw))
    x1 = x0 + 2 * hw
    if x0 < 0 or x1 > W:
        return frames
    return [fr.crop((x0, 0, x1, fr.height)) for fr in frames]


def tune_frames(frames: list[Image.Image], opt: dict[str, Any]) -> tuple[list[Image.Image], list[dict[str, Any] | None], int, int]:
    pad_x, pad_top, pad_bot = needed_pads(opt, len(frames))
    res, infos = [], []
    for i, fr in enumerate(frames):
        o = {k: v for k, v in opt.items() if k != "frames"}
        o.update((opt.get("frames") or {}).get(str(i), {}))
        nf, info = tune_frame(fr, o, pad_x, pad_top, pad_bot)
        res.append(nf)
        infos.append(info)
    if opt.get("tight_x", False):
        res = tighten_symmetric_x(res)
    return res, infos, pad_top, pad_bot


def apply(
    uid: str,
    anim: str,
    strip: Image.Image,
    frames: list[Image.Image],
    meta: dict[str, Any],
    *,
    conf: dict[str, Any],
) -> tuple[Image.Image, list[Image.Image], dict[str, Any]]:
    """Hook for strip builders: tune weapon lengths if (uid, anim) exists in conf."""
    opt = (conf.get(uid) or {}).get(anim)
    if not opt:
        return strip, frames, meta
    old_h = int(meta["h"])
    out_frames, infos, pad_top, pad_bot = tune_frames(frames, opt)
    new_w, new_h = out_frames[0].width, out_frames[0].height
    new_ay = round((pad_top + float(meta["anchor_y"]) * old_h) / new_h, 4) if (pad_top or pad_bot) else meta["anchor_y"]
    out_meta = dict(meta, w=new_w, h=new_h, anchor_y=new_ay)
    out_strip = Image.new("RGBA", (new_w * len(out_frames), new_h), (0, 0, 0, 0))
    for i, f in enumerate(out_frames):
        out_strip.paste(f, (i * new_w, 0))
    summary = "; ".join("skip" if t is None else f"tcut={t['tcut']}" for t in infos)
    print(f"  [weapon_tune] {uid}_{anim}: {summary}")
    return out_strip, out_frames, out_meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Long-weapon length post-processor for sprite strips")
    ap.add_argument("--in", dest="src", type=Path, help="Single input strip image")
    ap.add_argument("--out", dest="dst", type=Path, help="Single output strip image")
    ap.add_argument("--frames", type=int, default=1, help="Frame count in single strip")
    ap.add_argument("--opt", default="", help="JSON option dict for single-strip mode")
    ap.add_argument("--config", type=Path, help="Batch weapon_tune.json path")
    ap.add_argument("--dir", type=Path, help="Batch strip directory")
    ap.add_argument("--meta", type=Path, help="Batch metadata JSON path")
    ap.add_argument("--backup", type=Path, default=None, help="Optional backup dir before overwrite")
    ap.add_argument("--only", default="", help="Comma-separated unit IDs")
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()

    if args.src and args.dst:
        opt = json.loads(args.opt) if args.opt else {}
        st = Image.open(args.src).convert("RGBA")
        fw = st.width // max(1, args.frames)
        frs = [st.crop((i * fw, 0, (i + 1) * fw, st.height)) for i in range(args.frames)]
        out_s, _, out_m = apply("unit", "clip", st, frs, {"w": fw, "h": st.height, "anchor_x": 0.5, "anchor_y": 0.99}, conf={"unit": {"clip": opt}})
        kw = {"quality": args.quality, "method": 4} if args.dst.suffix.lower() == ".webp" else {}
        atomic_save_image(out_s, args.dst, backup_dir=args.backup, **kw)
        print(f"[OK] Saved {args.dst} ({args.frames}f {out_m['w']}x{out_m['h']})")
        return 0

    if not (args.config and args.dir and args.meta):
        ap.error("Provide either (--in and --out) or (--config, --dir, and --meta)")

    conf = load_conf(args.config)
    meta = load_json(args.meta)
    units_m = meta["units"] if "units" in meta and isinstance(meta["units"], dict) else meta
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    for uid in sorted(conf.keys()):
        if only and uid not in only or uid not in units_m:
            continue
        for anim in sorted(conf[uid].keys()):
            if anim not in units_m[uid]:
                continue
            p = args.dir / f"{uid}_{anim}.webp"
            if not p.is_file():
                continue
            m = units_m[uid][anim]
            st = Image.open(p).convert("RGBA")
            frs = [st.crop((i * m["w"], 0, (i + 1) * m["w"], m["h"])) for i in range(m["frames"])]
            out_s, _, out_m = apply(uid, anim, st, frs, m, conf=conf)
            atomic_save_image(out_s, p, backup_dir=args.backup, quality=args.quality, method=4)
            units_m[uid][anim] = out_m
    save_json_atomic(args.meta, meta)
    print(f"[OK] Updated metadata -> {args.meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
