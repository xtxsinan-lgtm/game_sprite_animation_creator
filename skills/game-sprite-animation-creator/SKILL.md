---
name: game-sprite-animation-creator
description: >-
  End-to-end, theme-agnostic production pipeline for creating 2D game sprites
  and frame-by-frame animations (static idle masters, map tokens with V3 8-clip
  state machines, 2x HiDPI combat units, dual-keyframe morph transitions, rigid
  wheel-spin vehicles, FX sheets, and SSOT unit cards) using AI image generation
  and AI image-to-video extraction. Use whenever designing, generating, keying,
  color-calibrating, slicing, auditing, or upgrading 2D animated sprites for any
  game genre or art style.
---

# Game Sprite Animation Creator (End-to-End SOP)

> **Pipeline Repo**: `game_sprite_animation_creator`
> - **Sync-before-use**: Sync from upstream `game_sprite_animation_creator` (or install via `install.py --symlink`) before running sprite production in any downstream game repo.
> - **Upstream-only iteration**: All generic pipeline upgrades, keying/slicing fixes, runtime FSM helpers, and QA improvements MUST land in `game_sprite_animation_creator` first — never fork ad-hoc copies in downstream game repos.

This self-contained skill packages a battle-tested **5-generation sprite & animation pipeline** (verified across 26-family 6-direction overworld map tokens, 4/4 dual-keyframe morph transitions, 26-unit 35° oblique 2× HiDPI combat rosters with 100+ pose-anchor transitions, caravans, siege engines, and SSOT unit cards) so new games reach production quality on the **first pass**.

> **Deep-dive manuals (read on demand):**
> - Full historical iteration & root-cause pitfalls (Gen 0 → Gen 5): [`references/evolution_and_pitfalls.md`](./references/evolution_and_pitfalls.md)
> - 6-direction hex facing, 35° oblique combat FSM, transition slicing & readability calibration: [`references/combat_fsm_and_facing.md`](./references/combat_fsm_and_facing.md)
> - Prompt engineering formulas & physics recipes: [`references/prompt_engineering.md`](./references/prompt_engineering.md)
> - Canonical JSON metadata schemas: [`references/metadata_schemas.md`](./references/metadata_schemas.md)
> - Google AI Studio macOS Chrome JXA guide & Google Flow fallback: [`references/ai_studio_chrome_jxa.md`](./references/ai_studio_chrome_jxa.md)

---

## 0. Hard Scope Boundary & Method Selection Matrix

> **CRITICAL RULE:** Solid chroma-key (`#FF00FF` / `#00FF00`) is **ONLY for mobile or detachable sprites** (units, soldiers, creatures, vehicles, mechs, relocatable camps, flying FX). Ground-rooted fixed buildings/cities MUST be painted in-context on their real map/scene background with difference matting — never pasted as chroma-keyed stickers with baked fake ground.

Choose the right method **per asset class** before generating anything:

| Asset Class | Best Method (Shipped Quality) | Output Format | Script |
| :--- | :--- | :--- | :--- |
| **Static `idle` (`S0`) master** | AI image gen on `#FF00FF` (or `#00FF00`) + benchmark ref images | `1×1` RGBA WebP (grounded neutral pose!) | [`static_sheet_cutter.py`](./scripts/static_sheet_cutter.py) |
| **Map tokens (living units, 4/6-dir)** | **AI Video I2V** (3 clips: `move`, `ready`, `work`; optional `_south`/`_north` cardinal packs) | **V3 8-clip state machine** + 6-dir `resolveHexFacing6` (`flipX=1` on S/N, 4-dir fallback) | [`video_to_strips.py`](./scripts/video_to_strips.py) `state-machine` |
| **Combat units (35° oblique HiDPI 2×)** | **AI Video I2V** (4s treadmill loops, decoupled `move`/`charge`/`shoot`/`move_shoot`) | `1×N` WebP @ `2×` res (`scale: 0.5`), `endpoint=False` for gallops + `release` meta | [`video_to_strips.py`](./scripts/video_to_strips.py) `combat` |
| **Combat transitions (`tr_*`) & falls (`hit_*`)** | **AI Video I2V** dual-plate A→B + active-window L1 slicer + thin-weapon protection | One-shot WebP (auto `cols=6` wrap if `>16383px`) + dual-endpoint affine RGB | [`video_to_strips.py`](./scripts/video_to_strips.py) `transition` |
| **State morphs** (`wagon↔camp`, `deploy↔stow`) | **AI Video I2V** dual-keyframe (`[A,B]` forward & `[B,A]` reverse — **never reverse-play!**) | One-shot `1×16` WebP + `{cx, cy, ref_w_frac}` | [`video_to_strips.py`](./scripts/video_to_strips.py) `morph` |
| **Overworld contrast / readability** | Hue-preserving power-law `L' = white · L^gamma` + gray-axis sat lift (exact alpha) | Calibrated WebP (`q=92`, `exact=True`) + SHA-256 idempotency ledger | [`contrast_calibrate.py`](./scripts/contrast_calibrate.py) |
| **Rigid wheeled vehicles** (no legs/animals) | **Polar symmetric N-spoke wheel-spin** (beats AI video: 0 wobble, lossless!) | Static `S0` + `1×8` wheel-spin WebP | [`rig_2d_fallback.py`](./scripts/rig_2d_fallback.py) `wheel-spin` |
| **Simple FX / small ambient loops / fallback** | AI `2×2` or `1×N` sheet + optional cell tone-match & `depink` | `1×N` WebP (`centroid`/`pole`/`tip` anchor) | [`static_sheet_cutter.py`](./scripts/static_sheet_cutter.py) |
| **UI Unit Portrait Cards** | **Derived directly from shipped `*_idle.webp` (SSOT!)** | Portrait WebP (e.g. `160×240`) | [`unit_card_maker.py`](./scripts/unit_card_maker.py) |
| **Out-of-spec long weapons** | Post-process along shaft axis (cut tip + fill shaft + Telea inpaint) | Updated strip + preserved `anchor_x=0.5` | [`weapon_tune.py`](./scripts/weapon_tune.py) |

**Choose your chroma-key color once:**
- Default: **Magenta `#FF00FF`** (`RGB(255,0,255)`) — safe for historical, fantasy, parchment, foliage greens, skin tones, earth browns, and warm metals.
- Switch to **Green `#00FF00`** (`--key green`) ONLY if your theme relies heavily on neon pink/purple/magenta costumes or VFX (e.g., cyberpunk).

---

## 1. Stage 0 — Lock Style Charter & Static `idle` (`S0`) Masters FIRST

**Do NOT animate a single frame until all `idle` (`S0`) sprites pass style, proportion, and era/genre review.** Fixing a style mismatch *after* generating 60 videos wastes weeks.

1. **Fill in a Style Charter** from [`examples/style_charter.template.md`](./examples/style_charter.template.md):
   - Medium & lineweight (e.g., thin brush ink vs pixel vs cel-shaded — never mix glossy 3D oil renders with thick-outline flat cartoons in the same roster!).
   - Global 7:2:1 palette + distinct faction accent colors.
   - Explicit **Forbidden Style & Era/Genre Checklist** (anachronisms, unwanted shading, modern accessories).
   - Discrete height-tier table `out_h` (e.g., `foot 148 < pony 164 < warhorse 178 < heavy mount 194`).
2. **Generate 2–3 Benchmark `idle` Sprites & Lock Them**:
   - Feed those exact benchmark PNGs as visual references into **every subsequent unit generation call** to eliminate batch-to-batch style drift.
   - **Rule:** Every `idle` (`S0`) MUST be a **grounded, neutral standing pose** (all feet/wheels on the ground — never an airborne leap!), unified facing (typically right `+1`), zero ground shadow, zero baked terrain base, zero labels.
   - Reserve **2× HiDPI** (`res: 2`, `scale: 0.5`) for zoomed combat units, or **4–5× display height** for map tokens.
3. **Cut, Scale-Normalize & Verify Lineup**:
   ```sh
   python3 scripts/static_sheet_cutter.py \
     --config work/static_cfg.json --raw work/raw_idle/ --out work/prod_idle/ \
     --check work/check/ --lineup --shadow
   ```
   - Morphological `mass_top` strips thin spears/banners/antennas before scaling so tall weapons never shrink characters. Use `"measure": "bbox"` only for thin-frame machinery (catapults, ladders).
   - **Open `work/check/lineup_units.jpg` with `read_file`** and inspect all units side by side against the height-tier guide lines.
4. **Fix Polearm / Barrel Lengths (If Needed)**:
   - See [`examples/weapon_tune.example.json`](./examples/weapon_tune.example.json) and pass `--weapon-tune weapon_tune.json` (or run [`weapon_tune.py`](./scripts/weapon_tune.py) standalone).
5. **Generate SSOT Unit Cards Directly from Approved `idle.webp`**:
   ```sh
   python3 scripts/unit_card_maker.py \
     --config work/cards_cfg.json --sprites work/prod_idle/ \
     --out work/cards/ --sheet work/check/cards_sheet.jpg
   ```
   - Never generate unit cards with a separate prompt; re-run `unit_card_maker.py` whenever an `idle.webp` changes.

---

## 2. Stage 1 — Prepare Lossless 16:9 Chroma Plates

Isolate all intermediate artifacts outside shipped game folders (e.g., `_workbench/intermediate/<batch>/{plates,videos,rgba,sheets,stage}/`, all `.gitignore`d).

- **Loop plates** (map tokens & combat units):
  ```sh
  python3 scripts/prep_video_plates.py batch \
    --in work/prod_idle/ --out work/plates/ \
    --suffix-filter _idle.webp --strip-suffix _idle \
    --max-w 680 --max-h 460 --bottom-frac 0.84 --key magenta
  ```
  - Always save plates as **lossless PNG** (never pre-compress to JPEG, which drifts corner RGB off pure `#FF00FF`).
  - Leave generous margins around the sprite for full gallop reach, spear thrusts, weapon swings, and billowing capes.
  - `plates_manifest.json` records exact `sc_plate` so slicing restores 1:1 pixel density.
- **Dual-keyframe morph pairs** (`wagon ↔ camp`, `stowed ↔ deployed`):
  ```sh
  python3 scripts/prep_video_plates.py morph-pair \
    --a wagon_idle.webp --b camp_idle.webp \
    --a-name faction_wagon --b-name faction_camp \
    --a-scale-rel 0.48 --out work/plates/
  ```
  - Always generate **forward `[A, B]` AND reverse `[B, A]` as separate videos**. Never reverse-play a video (smoke sucks backwards, creatures walk backwards).

---

## 3. Stage 2 — Write & Lint Structured Video Prompt Specs

Start from [`examples/map_units_specs.example.json`](./examples/map_units_specs.example.json), [`examples/combat_specs.example.json`](./examples/combat_specs.example.json), or [`examples/morph_specs.example.json`](./examples/morph_specs.example.json). Follow [`references/prompt_engineering.md`](./references/prompt_engineering.md) for:
- Exact entity-count locks (`"Exactly one horse with four legs and three soldiers at all times"`).
- Distinct gait tiers (`7 fps` heavy cart → `8–9 fps` walk/march → `10 fps` trot → `11–12 fps` canter → `13–14 fps` flying gallop).
- Multi-joint secondary-motion physics (prevents stiff hinged tilting on riders & banners).
- Recommended video durations: `move` `7–8s` (captures start ramp + steady cycles + stop brake), `ready` `4–5s`, `work` `6–7s`, combat treadmill / morph `4s`.

**Mandatory pre-flight lint (catches missing camera locks & contradictory forbidden terms BEFORE burning quota):**
```sh
python3 scripts/prompt_linter.py \
  --specs work/specs.json --key magenta --check-files --base-dir work/ \
  --forbid "stirrups,curved scimitar,lace-up boots"
```

---

## 4. Stage 3 — Generate Videos (Any Model or Automated AI Studio JXA)

- **Model-agnostic path:** Put MP4s from any image-to-video tool (Veo API, Runway, Kling, Wan, ComfyUI, etc.) into `work/videos/<id>.mp4` (using `first = last = plate` for loops, `first = A, last = B` for morphs).
- **Automated Google AI Studio path (macOS external Chrome JXA):**
  - **NEVER** use an isolated headless/webview browser for AI Studio SSO; control the user's already-signed-in main Chrome (`View → Developer → Allow JavaScript from Apple Events`).
  - Copy [`examples/endpoints.example.json`](./examples/endpoints.example.json) to `endpoints.local.json` (gitignored) or set `SPRITE_VIDEO_ENDPOINTS="host1:model1,host2:model2"`.
  - Test queue first with `--dry-run`, then run:
    ```sh
    python3 scripts/ai_studio_video_runner.py \
      --specs work/specs.json --out-dir work/videos/ \
      --endpoints endpoints.local.json --delay 10 --min-frames 40
    ```
  - Exit code `0` = all done; `42` = all endpoints hit daily quota (resets `00:00 PST`, ~40–45 clips/day — re-run seamlessly to resume via idempotent `[SKIP]`); `2` = Fail-Closed stop on SSO redirect or compliance dialog (ask user to handle manually in Chrome).
  - **Dual-backend fallback (Google Flow)**: When free AI Studio endpoints exhaust daily quota during large batches (e.g., 100+ combat transition strips), obtain explicit user approval before switching remaining clips to Google Flow (`Omni 1.2 Flash`, `720p x1`) with strict first/last plate binding and a credit-usage guard.
  - See [`references/ai_studio_chrome_jxa.md`](./references/ai_studio_chrome_jxa.md) for troubleshooting.

---

## 5. Stage 4 — Mandatory Raw Video Contact-Sheet Visual QC

**Never slice uninspected videos directly into production!**
```sh
python3 scripts/extract_video_qc.py \
  --videos work/videos/ --out work/sheets/ --samples 8 --key magenta
```
- **Inspect `work/sheets/raw_qc_sheet_*.jpg` with `read_file`** (plus check `LOW_MOTION` / `BG_DRIFT` flags in `raw_qc_report.json`).
- Verify: exact facing, intact weapons, consistent entity/limb count, organic joint follow-through (no stiff rigid leaning), flat solid chroma background, clean return to start pose.
- Log rejects in `work/reroll_notes.txt`, refine prompts, delete only rejected `.mp4`s, and re-run Step 4 with `--only <id>`.

---

## 6. Stage 5 — Key, Affine-Calibrate, Register, Loop-Search & Pack WebP Strips

All 4 modes share vectorized chroma keying ([`chroma_key.py`](./scripts/chroma_key.py), with optional thin metal rim protection & multi-hop polearm shaft rescue), continuous linear affine RGB calibration (`gain * c + bias`, [`color_affine.py`](./scripts/color_affine.py)), and premultiplied LANCZOS resizing (`_common.py`).

- **Mode A · V3 8-Clip State Machine (Map Tokens, 4-dir or 6-dir):**
  ```sh
  python3 scripts/video_to_strips.py state-machine \
    --specs work/specs.json --videos work/videos/ \
    --idle-dir game/assets/units/ --meta game/assets/units/unit_frames.json \
    --stage work/stage/ --sheets work/sheets/ --cache work/rgba/ --key magenta
  ```
- **Mode B · 35° Oblique 2× HiDPI Combat Loops & Actions:**
  ```sh
  python3 scripts/video_to_strips.py combat \
    --config work/combat_cut.json --videos work/videos/ \
    --idle-dir game/assets/combat/ --plates-manifest work/plates/plates_manifest.json \
    --out work/stage_combat/ --meta work/stage_combat/combat_frames.json \
    --sheets work/sheets/ --res 2 --key magenta
  ```
- **Mode C · Active-Window Combat Transitions (`tr_*`) & Fall Clips (`hit_*`):**
  ```sh
  python3 scripts/video_to_strips.py transition \
    --config work/transition_specs.json --videos work/videos/ \
    --plates-dir work/plates/ --out work/stage_tr/ \
    --meta work/stage_tr/combat_frames.json --sheets work/sheets/ --res 2 --key magenta
  ```
  - Auto-strips static frozen head/tail frames via foreground L1 energy, protects thin polearm/metal rims (`protect_thin_metal`), interpolates dual-endpoint linear affine RGB (`g(u) = (1-u)*g_A + u*g_B`), auto-wraps strips exceeding WebP's `16383 px` limit (`cols: 6`), and reports dead-frame / spill / RGB-drift QA telemetry.
- **Mode D · Dual-Keyframe Morph Transitions:**
  ```sh
  python3 scripts/video_to_strips.py morph \
    --config work/morph_cut.json --videos work/videos/ \
    --ref-dir game/assets/sprites/ --out work/stage_morph/ \
    --meta work/stage_morph/morph_frames.json --sheets work/sheets/ --key magenta
  ```
- **Overworld Readability / Contrast Calibration (Hue-Preserving, Idempotent):**
  ```sh
  python3 scripts/contrast_calibrate.py --dir game/assets/units/ \
    --config work/contrast.json --ledger work/contrast_done.json --dry-run
  python3 scripts/contrast_calibrate.py --dir game/assets/units/ \
    --config work/contrast.json --ledger work/contrast_done.json --apply
  ```
  - Applies `L' = white · L^gamma` luminance compression + gray-axis saturation lift while leaving alpha pixel-exact (`WebP exact=True`) and logging per-file SHA-256 hashes so retries never double-darken.
- **Rigid Wheeled Vehicles (instead of AI video):**
  ```sh
  python3 scripts/rig_2d_fallback.py wheel-spin \
    --idle wagon_idle.png --config work/wheels.json \
    --out work/stage/ --id my_wagon --frames 8 --fps 8
  ```
- **GPU Texture Atlas Packing, Extrusion & Multi-Engine Export (PixiJS / Phaser / Godot / Unity):**
  ```sh
  python3 scripts/pack_atlas.py \
    --dir work/stage/ --meta work/stage/unit_frames.json \
    --out-img work/atlas/units_atlas.webp --out-json work/atlas/units_atlas.json \
    --extrude 2 --padding 2 --engine pixi
  ```
  - Applies **2 px edge pixel extrusion** + transparent guttering to eliminate GPU bilinear sub-pixel texture bleed, sizes to **Power-of-Two (PoT)**, deduplicates identical hold frames via content hash (saving VRAM), and supports optional `--palette-colors N` quantization for pixel-art games.
  - **2.5D Pre-Rendered Hybrid Fallback**: When a complex multi-angle mech/vehicle/creature exhibits persistent AI video structural drift, consider generating a 3D mesh (Image-to-3D) + auto-rigging + headless orthographic Blender/Unity batch render into clean 2D strips with zero pivot jitter.
  - **Steam 2026 AI Disclosure**: Log model & prompt provenance for all shipped player-facing AI sprite sheets so Steamworks pre-generated AI disclosure stays accurate.

---

## 7. Stage 6 — Automated QA Gate & Interactive HTML Preview

1. **Run the automated QA gate** (plus built-in synthetic self-tests):
   ```sh
   python3 scripts/qa_sprite_loops.py --self-test \
     --dir work/stage/ --meta work/stage/unit_frames.json \
     --key magenta --check-v3 --check-color
   ```
2. **Launch the standalone HTML Inspector** on a free port (never colliding with main dev server):
   ```sh
   PORT=$(python3 scripts/preview_tools.py pick-port --exclude 8765)
   python3 scripts/preview_tools.py serve --root /path/to/serving_root --port "$PORT"
   ```
   Open `resources/inspector/index.html?meta=.../unit_frames.json&base=.../stage/&before=.../legacy_bak/` (or load folders directly via the file picker). Check:
   - Live loop cadence & speed (`0.25×` slow-mo catches subtle glitches!).
   - Foot anchor crosshair & `footY` drift readout.
   - Surface switch (`Parchment` / `Dark` / `Checker`) to expose hidden halo fringes.
   - **V3 FSM Sim** button (`Idle S0 → Select → Move → Idle`, `Work → Idle`) verifying zero flash or scale jump on clip return!
   - Always keep `<canvas>` aspect-ratio locked (`style.aspectRatio = w/h` + `height: auto`).
3. **Capture silent 1920×1080 screenshot** (always muted via `--mute-audio`) and visually inspect with `read_file`:
   ```sh
   python3 scripts/preview_tools.py screenshot \
     --url "http://127.0.0.1:${PORT}/..." --out work/sheets/preview_1080p.png
   ```

---

## 8. Stage 7 — Atomic Backup, Publish & Runtime Integration

1. **Never delete live assets before replacements pass QC.** Always publish into an isolated `git worktree` (never directly over a dirty main checkout) with first-time backup:
   ```sh
   python3 scripts/video_to_strips.py state-machine \
     ... --publish /path/to/worktree/assets/units/ \
     --backup _workbench/legacy_images/batch_pre/
   ```
2. Rebuild your game's asset data bundle (if any), run project gates/tests, get user approval on the dual-track preview (screenshots + live preview URL), commit only the task's files, push, and clean up the temporary port & worktree.
3. **Runtime integration:** Drop [`resources/runtime/sprite_state_machine.js`](./resources/runtime/sprite_state_machine.js) into any Canvas 2D project for zero-dependency V3 8-clip state stepping, 6-direction hex facing (`resolveHexFacing6` with 60/120° Voronoi hysteresis + `resolveFacing6Sprite` with `flipX=1` on `_south`/`_north` and 4-dir fallback), pure-presentation Combat Pose-Anchor FSM (`stepCombatPoseFsm`, `resolveCombatDeathClip` with zero-delay death preemption and dedicated reverse-clip turnaround), anti-jitter static `S0` idle lock, smooth exponential `rigidSelectPose`, 1px contour silhouette caching, multi-row `cols` frame rendering, and pure presentation-layer morph snapshot diffing (`syncMorphTransitions`).

---

## Golden Near-First-Try Checklist

- [ ] Style charter + forbidden era/genre terms written; 2–3 benchmark `idle` PNGs locked.
- [ ] Every `idle` (`S0`) is grounded, same facing, zero ground shadow, lineup-checked with `mass_top`.
- [ ] Unit cards generated from `idle.webp` via `unit_card_maker.py` (never separately prompted).
- [ ] Plates saved as lossless `1280×720` PNG on exact `#FF00FF` (or `#00FF00`); `plates_manifest.json` saved.
- [ ] `prompt_linter.py` passes with 0 errors (zero contradictory forbidden terms).
- [ ] Raw video contact sheets visually inspected via `read_file` BEFORE slicing.
- [ ] Forward `[A,B]` & reverse `[B,A]` morph videos generated separately (no reversed playback).
- [ ] Affine RGB calibration enabled (`drift_max ~ 0–1.5 RGB` vs `idle`).
- [ ] Rigid wheeled vehicles use polar `wheel-spin` (lossless, zero roof wobble).
- [ ] `qa_sprite_loops.py` passes (0 failures, sorted JSON keys, low chroma spill).
- [ ] Old production assets backed up via `backup_once` + replaced atomically via `.tmp` → `os.replace`.
