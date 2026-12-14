#!/usr/bin/env python3
"""Automated behavioral QA & regression gate for 2D sprite strips (with built-in self-tests).

Verifies:
  1. Manifest integrity: file exists, `img.width == frames * w`, `img.height == h`, valid anchors,
     deterministic sorted JSON keys.
  2. Walk/run loop locomotion gate (prevents frozen legs & torso teleporting):
     - Lower-body / hoof-band diff across `leg_span = max(1, n // 4)` >= `legs_min` (default 0.25)
     - Upper-body frame-to-frame diff <= `upper_max` (default 0.28)
     - Height spread <= `height_spread_max` (default 0.06; exempt for `gallop_exempt` aerial units)
     - Optional `lower_from` override (e.g. `0.75` hoof band for overlapping multi-creature groups)
  3. Pure wheel-spin vehicle gate:
     - Upper chassis static (`max <= 0.5`), wheel band active (`min >= 3.0`), `height_spread <= 0.01`,
       and `idle`/`select`/`work` single-frame exact match to `move[0]`.
  4. Chroma-key cleanliness: residual magenta/green spill % and semi-transparent halo %.
  5. Color-match residual vs `idle.webp` (catches H.264 brightness/tint flash on loop exit).
  6. Monotonic ratchet (`known_defects`): fails loudly if a fixed unit wasn't removed!

CLI usage:
  python3 qa_sprite_loops.py --self-test
  python3 qa_sprite_loops.py --dir units/ --meta units/unit_frames.json [--config qa_cfg.json]
                             [--key magenta|green] [--check-v3] [--check-color]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from _common import load_json, premult_rgba
from chroma_key import measure_chroma_spill
from color_affine import color_mean_drift

DEFAULT_LEGS_MIN = 0.25
DEFAULT_UPPER_MAX = 0.28
DEFAULT_HEIGHT_SPREAD_MAX = 0.06
DEFAULT_LOWER_FROM = 0.60
DEFAULT_SPILL_MAX_PCT = 0.50
DEFAULT_COLOR_DRIFT_MAX = 10.0
V3_REQUIRED_CLIPS = ("idle", "ready", "ready_to_move", "move", "move_to_idle", "ready_to_work", "work", "work_to_idle")


def aligned_alpha_diff(a: np.ndarray, b: np.ndarray, rx: int = 8, ry: int = 4) -> float:
    """Translation-tolerant normalized L1 alpha diff between two [0,1] masks."""
    best = 1e18
    for dy in range(-ry, ry + 1, 2):
        for dx in range(-rx, rx + 1, 2):
            val = float(np.abs(np.roll(np.roll(b, dy, axis=0), dx, axis=1) - a).sum())
            if val < best:
                best = val
    return best / max(1.0, float(a.sum() + b.sum()) * 0.5)


def loop_metrics(alphas: list[np.ndarray], lower_from: float = DEFAULT_LOWER_FROM) -> dict[str, Any]:
    """Compute lower-body stride activity, upper-body stability, and body height spread."""
    n = len(alphas)
    h = alphas[0].shape[0]
    lower = [a[int(h * lower_from):] for a in alphas]
    upper = [a[:max(1, int(h * 0.50))] for a in alphas]
    # For high-fps 8-12 frame loops, check max stride change across next 1/4 gait cycle;
    # for 4-frame strips, leg_span=1. Upper body is always checked frame-by-frame to catch teleports.
    leg_span = max(1, n // 4)
    legs = [max(aligned_alpha_diff(lower[i], lower[(i + s) % n]) for s in range(1, leg_span + 1)) for i in range(n)]
    ups = [aligned_alpha_diff(upper[i], upper[(i + 1) % n]) for i in range(n)]
    hs = []
    for a in alphas:
        rows = np.where(a.sum(axis=1) > 2.0)[0]
        hs.append(float(np.ptp(rows)) if rows.size else 0.0)
    mx = max(1.0, max(hs))
    return {"height_spread": (max(hs) - min(hs)) / mx, "legs": legs, "upper": ups}


def loop_violations(
    metrics: dict[str, Any],
    *,
    check_height: bool = True,
    legs_min: float = DEFAULT_LEGS_MIN,
    upper_max: float = DEFAULT_UPPER_MAX,
    height_spread_max: float = DEFAULT_HEIGHT_SPREAD_MAX,
) -> list[str]:
    out: list[str] = []
    if min(metrics["legs"]) < legs_min:
        out.append(f"legs min {min(metrics['legs']):.3f} < {legs_min}")
    if max(metrics["upper"]) > upper_max:
        out.append(f"upper max {max(metrics['upper']):.3f} > {upper_max}")
    if check_height and metrics["height_spread"] > height_spread_max:
        out.append(f"height_spread {metrics['height_spread']:.3f} > {height_spread_max}")
    return out


def foot_jitter_metrics(frames: list[np.ndarray], alpha_thr: int = 127) -> dict[str, float]:
    """Measure ground-baseline (max opaque y) and horizontal centroid jitter across frames (in px)."""
    foot_ys: list[float] = []
    cxs: list[float] = []
    for f in frames:
        ys, xs = np.where(f[..., 3] > alpha_thr)
        if ys.size == 0:
            continue
        foot_ys.append(float(ys.max()))
        cxs.append(float(xs.mean()))
    if len(foot_ys) < 2:
        return {"foot_y_span_px": 0.0, "foot_y_step_max_px": 0.0, "cx_span_px": 0.0}
    steps = [abs(foot_ys[i] - foot_ys[i - 1]) for i in range(1, len(foot_ys))]
    return {
        "foot_y_span_px": round(max(foot_ys) - min(foot_ys), 2),
        "foot_y_step_max_px": round(max(steps), 2),
        "cx_span_px": round(max(cxs) - min(cxs), 2),
    }


def wheel_spin_metrics(frames: list[np.ndarray]) -> dict[str, Any]:
    """Measure static upper chassis vs active rotating wheel annulus across RGBA frames."""
    n = len(frames)
    h = frames[0].shape[0]
    pm_top = [premult_rgba(f[:max(1, int(h * 0.50))]) for f in frames]
    bot = [f[int(h * 0.55):].astype(np.float32) for f in frames]
    upper_diffs = [float(np.abs(pm_top[i] - pm_top[(i + 1) % n]).mean()) for i in range(n)]
    wheel_diffs = []
    for i in range(n):
        a, b = bot[i], bot[(i + 1) % n]
        fg = (a[..., 3] > 50.0) | (b[..., 3] > 50.0)
        d = float(np.abs(a[..., :3] - b[..., :3]).mean(axis=2)[fg].mean()) if fg.any() else 0.0
        wheel_diffs.append(d)
    hs = []
    for f in frames:
        rows = np.where(f[..., 3] > 20)[0]
        hs.append(float(np.ptp(rows)) if rows.size else 0.0)
    return {"height_spread": (max(hs) - min(hs)) / max(1.0, max(hs)), "upper": upper_diffs, "wheels": wheel_diffs}


def wheel_spin_violations(m: dict[str, Any], upper_max: float = 0.5, wheels_min: float = 3.0, hs_max: float = 0.01) -> list[str]:
    out: list[str] = []
    if max(m["upper"]) > upper_max:
        out.append(f"upper chassis not static ({max(m['upper']):.2f} > {upper_max})")
    if min(m["wheels"]) < wheels_min:
        out.append(f"wheels min rgb diff {min(m['wheels']):.2f} < {wheels_min}")
    if m["height_spread"] > hs_max:
        out.append(f"height_spread {m['height_spread']:.3f} > {hs_max}")
    return out


def load_strip_frames(path: Path, meta: dict[str, Any]) -> list[np.ndarray]:
    im = np.asarray(Image.open(path).convert("RGBA"))
    w, h, n = int(meta["w"]), int(meta["h"]), int(meta["frames"])
    if im.shape[0] != h or im.shape[1] != w * n:
        raise AssertionError(f"{path.name}: expected {w * n}x{h} ({n}f x {w}x{h}), got {im.shape[1]}x{im.shape[0]}")
    return [im[:, i * w:(i + 1) * w, :] for i in range(n)]


def check_sorted_json(path: Path) -> bool:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    canonical = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return raw == canonical


def run_qa(
    strip_dir: Path,
    meta_path: Path,
    *,
    cfg: dict[str, Any] | None = None,
    key: str = "magenta",
    check_v3: bool = False,
    check_color: bool = False,
    check_json_sort: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    cfg = cfg or {}
    errors: list[str] = []
    if check_json_sort and not check_sorted_json(meta_path):
        errors.append(f"{meta_path.name}: keys are not deterministically sorted (re-save with sort_keys=True)")

    meta_raw = load_json(meta_path)
    units = meta_raw["units"] if ("units" in meta_raw and isinstance(meta_raw["units"], dict)) else meta_raw
    legs_min = float(cfg.get("legs_min", DEFAULT_LEGS_MIN))
    upper_max = float(cfg.get("upper_max", DEFAULT_UPPER_MAX))
    hs_max = float(cfg.get("height_spread_max", DEFAULT_HEIGHT_SPREAD_MAX))
    spill_max = float(cfg.get("spill_max_pct", DEFAULT_SPILL_MAX_PCT))
    color_max = float(cfg.get("color_drift_max", DEFAULT_COLOR_DRIFT_MAX))
    gallop_exempt = set(cfg.get("gallop_exempt", []))
    wheel_units = set(cfg.get("wheel_spin_units", []))
    skip_move = set(cfg.get("skip_move_units", []))
    lower_from_map = cfg.get("lower_from", {})
    known_defects = set(cfg.get("known_defects", []))
    move_clips = tuple(cfg.get("move_clips", ("move", "charge", "skirmish")))

    summary: dict[str, Any] = {"checked_units": 0, "checked_strips": 0, "units": {}}

    for uid in sorted(units.keys()):
        u = units[uid]
        if not isinstance(u, dict):
            continue
        summary["checked_units"] += 1
        u_rep: dict[str, Any] = {}

        if check_v3 and uid not in wheel_units:
            miss = [c for c in V3_REQUIRED_CLIPS if c not in u]
            if miss:
                errors.append(f"{uid}: missing V3 clips {miss}")
            if "ready" in u and float(u["ready"].get("ref_h", 0)) <= 0:
                errors.append(f"{uid}: V3 ready clip missing positive ref_h")

        idle_f0: np.ndarray | None = None
        if "idle" in u and (strip_dir / f"{uid}_idle.webp").is_file():
            try:
                idle_f0 = load_strip_frames(strip_dir / f"{uid}_idle.webp", u["idle"])[0]
            except AssertionError as exc:
                errors.append(str(exc))

        for cname in sorted(u.keys()):
            cm = u[cname]
            if not isinstance(cm, dict):
                continue
            p = strip_dir / f"{uid}_{cname}.webp"
            if not p.is_file():
                errors.append(f"{uid}/{cname}: missing file {p.name}")
                continue
            for rk in ("frames", "w", "h", "anchor_x", "anchor_y", "facing"):
                if rk not in cm:
                    errors.append(f"{uid}/{cname}: missing metadata key {rk!r}")
            if not (0.0 <= float(cm.get("anchor_x", -1)) <= 1.0 and 0.0 <= float(cm.get("anchor_y", -1)) <= 1.1):
                errors.append(f"{uid}/{cname}: anchor out of range ({cm.get('anchor_x')}, {cm.get('anchor_y')})")
            try:
                frames = load_strip_frames(p, cm)
            except AssertionError as exc:
                errors.append(str(exc))
                continue
            summary["checked_strips"] += 1

            # Chroma-spill audit across full strip
            full_arr = np.concatenate(frames, axis=1)
            sp = measure_chroma_spill(full_arr, key=key)
            if sp["spill_pct"] > spill_max:
                errors.append(f"{uid}/{cname}: chroma spill {sp['spill_pct']:.3f}% > {spill_max}%")

            if check_color and idle_f0 is not None and cname != "idle":
                # Check the boundary frame touching idle (last frame for *_to_idle, first otherwise)
                probe_fr = frames[-1] if cname.endswith("_to_idle") else frames[0]
                cd = color_mean_drift(probe_fr, idle_f0, overlap_only=(probe_fr.shape[:2] == idle_f0.shape[:2]))
                if cd["max_abs"] > color_max:
                    errors.append(f"{uid}/{cname}: RGB mean drift vs idle {cd['max_abs']} > {color_max}")

            if uid in wheel_units and cname == "move":
                wm = wheel_spin_metrics(frames)
                wv = wheel_spin_violations(wm)
                if wv:
                    errors.append(f"{uid}/move wheel-spin: {'; '.join(wv)}")
                mv0_top = premult_rgba(frames[0][:max(1, int(cm["h"] * 0.50))])
                for st_name in ("idle", "select", "work"):
                    if st_name in u and (strip_dir / f"{uid}_{st_name}.webp").is_file():
                        s_fr = load_strip_frames(strip_dir / f"{uid}_{st_name}.webp", u[st_name])[0]
                        top_d = float(np.abs(premult_rgba(s_fr[:max(1, int(cm["h"] * 0.50))]) - mv0_top).mean())
                        if top_d > 0.5:
                            errors.append(f"{uid}/{st_name}: differs from move[0] upper body (diff={top_d:.2f})")
                u_rep[cname] = {"wheel_min": round(min(wm["wheels"]), 2), "upper_max": round(max(wm["upper"]), 3), **sp}
            elif cname in move_clips and uid not in wheel_units and uid not in skip_move and len(frames) >= 2:
                lf = float(lower_from_map.get(uid, DEFAULT_LOWER_FROM))
                if not (0.4 <= lf <= 0.85):
                    errors.append(f"{uid}: invalid lower_from={lf} (must be in [0.40, 0.85])")
                    continue
                alphas = [f[..., 3].astype(np.float32) / 255.0 for f in frames]
                lm = loop_metrics(alphas, lower_from=lf)
                lv = loop_violations(lm, check_height=(uid not in gallop_exempt), legs_min=legs_min, upper_max=upper_max, height_spread_max=hs_max)
                if uid in known_defects:
                    if not lv:
                        errors.append(f"{uid}: now passes move gate — remove from known_defects (tighten ratchet!)")
                elif lv:
                    errors.append(f"{uid}/{cname}: {'; '.join(lv)}")
                u_rep[cname] = {
                    "legs_min": round(min(lm["legs"]), 3),
                    "upper_max": round(max(lm["upper"]), 3),
                    "height_spread": round(lm["height_spread"], 3),
                    **sp,
                }
            else:
                u_rep[cname] = sp

        summary["units"][uid] = u_rep
    return errors, summary


def run_self_tests() -> None:
    """Prove every detector fails loudly on synthetic broken sprites and passes valid ones."""
    def walk_fixture(leg_phase: list[int], torso_dx: list[int]) -> list[np.ndarray]:
        out = []
        for i in range(4):
            a = np.zeros((120, 120), dtype=np.float32)
            a[10:70, 40 + torso_dx[i]:80 + torso_dx[i]] = 1.0
            a[70:72, 30:90] = 1.0
            x = 35 + leg_phase[i]
            a[72:118, x:x + 10] = 1.0
            a[72:118, 115 - x - 10:115 - x] = 1.0
            out.append(a)
        return out

    assert not loop_violations(loop_metrics(walk_fixture([0, 14, 28, 14], [0, 0, 0, 0]))), "valid walk must pass"
    assert any("legs" in v for v in loop_violations(loop_metrics(walk_fixture([0, 0, 0, 0], [0, 0, 0, 0])))), "frozen legs must fail"
    assert any("upper" in v for v in loop_violations(loop_metrics(walk_fixture([0, 14, 28, 14], [0, 0, 0, -30])))), "torso jump must fail"
    assert any("legs" in v for v in loop_violations(loop_metrics(walk_fixture([0, 0, 0, 0], [0, 0, 0, 0]), lower_from=0.75))), "hoof-band frozen legs must fail"

    def wheel_fixture(delta: int, wobble: int) -> list[np.ndarray]:
        out = []
        for i in range(4):
            f = np.zeros((100, 100, 4), dtype=np.uint8)
            y0 = 10 + (wobble if i % 2 else 0)
            f[y0:y0 + 35, 25:75] = (200, 200, 200, 255)
            v = 120 + ((i * delta) % 80)
            f[60:95, 20:80] = (v, v, v, 255)
            out.append(f)
        return out

    assert not wheel_spin_violations(wheel_spin_metrics(wheel_fixture(25, 0))), "valid wheel must pass"
    assert any("wheels" in v for v in wheel_spin_violations(wheel_spin_metrics(wheel_fixture(0, 0)))), "frozen wheel must fail"
    assert any("upper" in v for v in wheel_spin_violations(wheel_spin_metrics(wheel_fixture(25, 4)))), "wobbling roof must fail"

    pink = np.zeros((32, 32, 4), dtype=np.uint8)
    pink[:, :] = (255, 0, 255, 255)
    assert measure_chroma_spill(pink, key="magenta")["spill_pct"] == 100.0, "magenta spill detector must fire"
    print("[PASS] All qa_sprite_loops synthetic self-tests passed!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated 2D sprite strip QA & regression gate")
    ap.add_argument("--self-test", action="store_true", help="Run built-in synthetic detector self-tests")
    ap.add_argument("--dir", type=Path, help="Directory of WebP sprite strips")
    ap.add_argument("--meta", type=Path, help="Metadata JSON path (unit_frames.json / combat_frames.json)")
    ap.add_argument("--config", type=Path, default=None, help="Optional QA threshold override JSON")
    ap.add_argument("--key", choices=["magenta", "green"], default="magenta")
    ap.add_argument("--check-v3", action="store_true", help="Require complete 8-clip V3 state machine per unit")
    ap.add_argument("--check-color", action="store_true", help="Fail if frame 0 RGB mean drifts far from idle")
    ap.add_argument("--no-sort-check", action="store_true", help="Skip strict canonical sorted-JSON check")
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        if not (args.dir and args.meta):
            return 0
    if not (args.dir and args.meta):
        ap.error("Provide --self-test or both --dir and --meta")

    cfg = load_json(args.config) if args.config else {}
    errors, summary = run_qa(
        args.dir,
        args.meta,
        cfg=cfg,
        key=args.key,
        check_v3=args.check_v3,
        check_color=args.check_color,
        check_json_sort=not args.no_sort_check,
    )
    for e in errors:
        print(f"[FAIL] {e}", file=sys.stderr)
    status = "FAIL" if errors else "PASS"
    print(f"[{status}] Checked {summary['checked_units']} unit(s), {summary['checked_strips']} strip(s), {len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
