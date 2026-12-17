# Canonical Metadata & Specification Schemas

All emitted metadata JSON files MUST be UTF-8 encoded, indented by 2 spaces, terminated with a trailing newline, and **deterministically sorted by key (`sort_keys=True`)** to guarantee zero noisy git diffs across machines.

---

## 1. Horizontal Sprite Strip Convention (`1 × N` RGBA WebP)

- Every animated clip is stored as a **single horizontal row** of `frames` equal-sized cells:
  - Image width = `frames * w`
  - Image height = `h`
  - Frame `i` (0-indexed) occupies pixel rect `(i * w, 0, w, h)`.
- Recommended encoding:
  - Lossy RGBA WebP: `quality=86..92, method=4..6` (typically 60–90% smaller than PNG with clean alpha).
  - Lossless RGBA WebP: `lossless=True, method=4..6` for small UI props, contact shadows, and pixel-crisp pure wheel-spin vehicles.

---

## 2. V3 8-Clip Map Token Manifest (`unit_frames.json`)

All 8 clips of a single V3 unit share the **exact same `(w, h, anchor_x, anchor_y, facing)`** unified canvas so switching between clips causes **0.00 px alignment jump**.

```json
{
  "unit_knight": {
    "idle": {
      "anchor_x": 0.4704,
      "anchor_y": 0.9701,
      "facing": 1,
      "fps": 1,
      "frames": 1,
      "h": 204,
      "loop": false,
      "ref_h": 190,
      "ref_w": 195,
      "w": 290
    },
    "move":          { "anchor_x": 0.4704, "anchor_y": 0.9701, "facing": 1, "fps": 10, "frames": 10, "h": 204, "loop": true,  "w": 290 },
    "move_to_idle":  { "anchor_x": 0.4704, "anchor_y": 0.9701, "facing": 1, "fps": 10, "frames": 5,  "h": 204, "loop": false, "w": 290 },
    "ready":         { "anchor_x": 0.4704, "anchor_y": 0.9701, "facing": 1, "fps": 6,  "frames": 8,  "h": 204, "loop": true,  "ref_h": 190, "ref_w": 195, "w": 290 },
    "ready_to_move": { "anchor_x": 0.4704, "anchor_y": 0.9701, "facing": 1, "fps": 10, "frames": 6,  "h": 204, "loop": false, "w": 290 },
    "ready_to_work": { "anchor_x": 0.4704, "anchor_y": 0.9701, "facing": 1, "fps": 6,  "frames": 5,  "h": 204, "loop": false, "w": 290 },
    "work":          { "anchor_x": 0.4704, "anchor_y": 0.9701, "facing": 1, "fps": 6,  "frames": 8,  "h": 204, "loop": true,  "w": 290 },
    "work_to_idle":  { "anchor_x": 0.4704, "anchor_y": 0.9701, "facing": 1, "fps": 6,  "frames": 5,  "h": 204, "loop": false, "w": 290 }
  }
}
```

### Why `ref_w` / `ref_h` Matter!
When a `work` clip raises a hammer/banner 40px higher than `idle`, the unified canvas grows (`h: 190 → 230`). If your renderer scaled using `displayH / meta.h`, the character would **shrink** on screen! Scaling by `px = targetRefH / idle.ref_h` and drawing `W = meta.w * px, H = meta.h * px` keeps character height **100% locked** regardless of padding!

### Field Reference
- `frames` (`int >= 1`): Number of horizontal cells in `<uid>_<clip>.webp`.
- `w`, `h` (`int >= 1`): Pixel dimensions of a single frame.
- `anchor_x`, `anchor_y` (`float` in `[0, 1]`): Normalized ground-contact foot/wheel pivot inside the frame (`drawX = x - anchor_x * W`, `drawY = y - anchor_y * H`).
- `facing` (`1 | -1`): Native horizontal direction drawn in source art (`1` = facing right, `-1` = facing left). Runtime flips via `ctx.scale(desiredDir * facing, 1)`.
- `fps` (`int >= 0`): Playback framerate (`0` or `1` for static frames).
- `loop` (`bool`): `true` for continuous cycles (`ready`, `move`, `work`), `false` for one-shot transitions & death clips.
- `ref_w`, `ref_h` (`int`, optional): Unpadded base `idle` silhouette box size used for constant on-screen scaling.
- **6-Direction Overworld Naming**: For flat-top hex grids, store optional rear/cardinal directional packs under sibling keys `<uid>` (front SE/SW, default idle & `work` fallback), `<uid>_back` (rear NE/NW), `<uid>_south` (pure South, `flipX = 1`), and `<uid>_north` (pure North, `flipX = 1`), all sharing consistent `px_per_m` / `world_scale`. Missing `_south`/`_north` keys fall back gracefully to 4-direction (`diag` + `_back`).

---

## 3. HiDPI Combat Manifest (`combat_frames.json`)

Combat units are typically authored at `2×` HiDPI (`scale: 0.5`) so deep battlefield zooms (up to `4×`) stay crisp. Unlike V3 map tokens, individual combat actions may have tighter per-action bounding widths (`w`, `h`) anchored cleanly at `(anchor_x, anchor_y)`.

```json
{
  "bg": {
    "bg_desert_far": { "h": 600, "opaque": true, "top_feather": 0, "w": 1920 }
  },
  "fx": {
    "prop_shadow": { "alpha": 0.35, "anchor_x": 0.5, "anchor_y": 0.5, "facing": 1, "fps": 0, "frames": 1, "h": 40, "loop": false, "w": 128 }
  },
  "units": {
    "cb_lancer": {
      "charge":    { "anchor_x": 0.5012, "anchor_y": 0.985, "facing": 1, "fps": 13, "frames": 10, "h": 380, "loop": true,  "scale": 0.5, "w": 592 },
      "clash":     { "anchor_x": 0.4920, "anchor_y": 0.988, "facing": 1, "fps": 12, "frames": 10, "h": 374, "loop": true,  "scale": 0.5, "w": 616 },
      "hit_melee": { "anchor_x": 0.5000, "anchor_y": 0.989, "facing": 1, "fps": 6,  "frames": 4,  "h": 388, "loop": false, "scale": 0.5, "w": 542 },
      "hit_shoot": { "anchor_x": 0.5000, "anchor_y": 0.990, "facing": 1, "fps": 6,  "frames": 4,  "h": 408, "loop": false, "scale": 0.5, "w": 513 },
      "idle":      { "anchor_x": 0.5000, "anchor_y": 0.990, "facing": 1, "fps": 0,  "frames": 1,  "h": 411, "loop": true,  "scale": 0.5, "w": 323 },
      "shoot":     { "anchor_x": 0.5000, "anchor_y": 0.990, "facing": 1, "fps": 5,  "frames": 4,  "h": 423, "loop": true,  "scale": 0.5, "w": 511 }
    }
  }
}
```

> **Tip — Dual Death Animations (`hit_shoot` / `hit_melee`) & Multi-Row `cols`:**
> - For hybrid ranged+melee units, store separate fall strips (`hit_shoot`, `hit_melee`, `hit`, `hitDmg`) and select at runtime by real-time pose (`resolveCombatDeathClip`, including mid-transition `u < 0.5`).
> - When a high-frame-count HiDPI strip (e.g., `24f@20fps` fall) would exceed WebP's `16383 px` width limit, `video_to_strips.py` wraps cells into a multi-row grid and writes `"cols": 6` (read frame `i` at `(i % cols) * w, floor(i / cols) * h`).
> - Ranged attack clips (`shoot`, `skirmish`, `move_shoot`, `charge_shoot`) can carry `"release": { "frame": 3, "x": 42.5, "y": 118.0, "deg": 18.0 }` giving the first empty-weapon strip frame, anchor-relative launch offset (toward facing, upward positive), and measured elevation angle.

---

## 4. Dual-Keyframe Morph Manifest (`morph_frames.json`)

```json
{
  "nomad_unpack": {
    "cx": 0.4717,
    "cy": 0.5000,
    "file": "morph_nomad_unpack.webp",
    "fps": 12,
    "frames": 16,
    "h": 244,
    "loop": false,
    "ref_w_frac": 0.7793,
    "w": 320,
    "window": [12, 74]
  }
}
```

- `cx`, `cy`: Normalized center of the **reference static sprite** (e.g. settled camp) inside the cropped morph frame.
- `ref_w_frac`: Width of the reference static sprite divided by frame width `w`. At runtime:
  ```js
  const drawW = baseStaticTargetWidth / spec.ref_w_frac;
  const drawH = drawW * spec.h / spec.w;
  ctx.drawImage(img, fi * spec.w, 0, spec.w, spec.h, -drawW * spec.cx, -drawH * spec.cy, drawW, drawH);
  ```
  Guarantees pixel-exact scale alignment between the final morph frame and the static map sprite!

---

## 5. Plates Manifest (`plates_manifest.json`)

Generated automatically by `prep_video_plates.py`:

```json
{
  "bg_rgb": [255, 0, 255],
  "key": "magenta",
  "plates": {
    "cb_lancer": {
      "align_mode": "bottom",
      "bg_rgb": [255, 0, 255],
      "crop_off": [0, 0],
      "fg_by": 604.0,
      "fg_cx": 640.0,
      "paste_xy": [459, 145],
      "plate_file": "cb_lancer.png",
      "plate_h": 720,
      "plate_w": 1280,
      "resized_wh": [362, 460],
      "sc_plate": 1.119221,
      "src_file": "cb_lancer_idle.webp",
      "src_wh": [323, 411]
    }
  }
}
```

`video_to_strips.py combat` reads `sc_plate` directly from this manifest and exports frames at `cw / sc_plate` × `ch / sc_plate`, preserving exact `2×` HiDPI pixel density with `idle.webp`.
