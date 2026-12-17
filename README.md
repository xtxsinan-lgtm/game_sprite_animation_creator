# Game Sprite Animation Creator

A complete, theme-agnostic **AI Agent Skill + Python CLI + JS Runtime + Interactive HTML Inspector** for producing crisp, grounded, flicker-free **2D sprite sheets and animations** (map tokens, combat units, vehicles/mechs, dual-keyframe morph transitions, FX, and unit cards) with **near first-try success**.

Battle-tested through 5 generations of production iteration on a full 2D strategy game (57/57 animated map tokens with 8-clip state machines, 4/4 dual-keyframe camp pack/unpack morphs, 24 HiDPI 2× battlefield combat units, caravans, siege engines, and SSOT unit cards) — distilled here so any new game (fantasy, sci-fi, historical, anime, watercolor, pixel/ink) skips all early failure modes from Day 1.

## Why This Pipeline Works

| Problem in Naive AI Sprite Workflows | How This Toolkit Solves It |
| :--- | :--- |
| Style drift & anachronisms across batches | **Style Charter + 2–3 benchmark `idle` references + `prompt_linter.py`** |
| Tall spears/antennas shrink character height | **Morphological `_mass_top` body-height scaling** + discrete height tiers + lineup sheet |
| Unit cards don't match in-game sprites | **`unit_card_maker.py`** derives cards directly from shipped `idle.webp` (SSOT) |
| Idle units jitter/twitch on screen | **Static frame-0 `S0` idle lock** + rigid exponential select hop + **V3 8-clip state machine** |
| AI `2×2` sheets have frozen legs & teleporting heads | **AI Video Image-to-Video** (same plate as first & last frame) + **closed-loop pose+velocity search** |
| Color/brightness flash returning to `idle` | **Continuous linear affine RGB calibration** (`gain * c + bias`, drops H.264 drift to ~0–1 RGB) |
| Pink/green halo fringes & tiny floating specks | **Vectorized chroma keying** (`#FF00FF` or `#00FF00`) + single-dilate small-part rescue + premult LANCZOS |
| Reversed morph videos have backwards physics | **Dual-keyframe forward `[A,B]` & reverse `[B,A]` video generation** + tight endpoint-union cropping |
| Rigid wheeled vehicles wobble in AI video | **Polar symmetric N-spoke wheel-spin builder** (`rig_2d_fallback.py`) for lossless 0-wobble rolling |
| Regressions sneak into production | **`qa_sprite_loops.py`** automated behavioral gate + built-in synthetic self-tests |
| Pastels blend into warm map terrain | **`contrast_calibrate.py`** hue-preserving `L'=white·L^gamma` + SHA-256 idempotency ledger |
| Hard 1-frame combat weapon teleports & blade erasure | **`video_to_strips.py transition`** active-window dual-endpoint affine slicer + thin-metal protection + **Pose-Anchor Combat FSM** |
| Curved hex-path direction chatter | **`resolveHexFacing6`** 60°/120° Voronoi hysteresis + `flipX=1` `_south`/`_north` with 4-dir fallback |
| Blindly shipping uninspected animations | **Raw contact-sheet QC** + **standalone HTML frame/drift/state-machine inspector** + headless screenshotter |

## Quickstart

### 1. Install Python Dependencies

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+ (`numpy`, `pillow`, `opencv-python`, `scipy`). Optional: Node.js or macOS `jsc` to run JS runtime tests; Google Chrome on macOS for automated AI Studio JXA batch generation and headless preview screenshots.

### 2. Install as an Agent Skill in Any Game Project

```sh
# Copy self-contained skill into a target game repo (.agents/skills/)
python3 install.py --target /path/to/your-game

# Or symlink so updates propagate automatically
python3 install.py --target /path/to/your-game --symlink

# Or install globally for Antigravity (~/.gemini/config/skills/)
python3 install.py --global --symlink
```

Everything required by the agent — `SKILL.md`, all Python scripts, reference docs, prompt templates, JS runtime, and HTML inspector — lives inside [`skills/game-sprite-animation-creator/`](skills/game-sprite-animation-creator/).

### 3. Run the Automated End-to-End Verification Suite

```sh
python3 -m pytest -v
python3 tests/test_pipeline_e2e.py
python3 skills/game-sprite-animation-creator/scripts/qa_sprite_loops.py --self-test
# Optional JS runtime test (Node.js or macOS JavaScriptCore):
node tests/test_runtime_js.mjs
```

## End-to-End Workflow at a Glance

```mermaid
flowchart LR
    S0["0. Style Charter\n& Static idle S0"] --> S1["1. Static Cutter,\nLineup & Weapon Tune"]
    S1 --> S2["2. Prep 16:9\nChroma Plates"]
    S2 --> S3["3. Lint Prompts\n& Generate Videos"]
    S3 --> S4["4. Raw Video\nContact-Sheet QC"]
    S4 --> S5["5. Key + Affine Color\n+ Loop Search + Pack"]
    S5 --> S6["6. Automated QA Gate\n& HTML Inspector"]
    S6 --> S7["7. Atomic Backup\n& Publish"]
    S1 -.-> UC["SSOT Unit Cards"]
    S1 -.-> WS["Rigid Wheel-Spin\n(Vehicles)"]
```

## Repository Structure

```text
skills/game-sprite-animation-creator/
├── SKILL.md                          # Master Agent Skill runbook (entry point)
├── references/
│   ├── evolution_and_pitfalls.md     # 5-generation iteration history & root-cause lessons
│   ├── combat_fsm_and_facing.md      # 6-dir hex facing, 35° combat FSM, transition slicer & contrast
│   ├── prompt_engineering.md         # Theme-agnostic prompt formulas & physics recipes
│   ├── metadata_schemas.md           # Canonical JSON schemas (V3 8-clip, 6-dir, combat, morph)
│   └── ai_studio_chrome_jxa.md       # macOS Chrome JXA automation & Google Flow fallback
├── scripts/
│   ├── _common.py                    # Atomic save/backup, sorted JSON, premult resize, QC grids
│   ├── chroma_key.py                 # Vectorized magenta/green keying, smear strip, thin-stroke rescue
│   ├── color_affine.py               # Continuous linear & dual-endpoint interpolated affine RGB
│   ├── contrast_calibrate.py         # Hue-preserving power-law contrast calibration + SHA-256 ledger
│   ├── static_sheet_cutter.py        # Static idle + 2x2/3x2/1xN sheet cutter + lineup chart
│   ├── weapon_tune.py                # Along-shaft long-weapon length post-processor
│   ├── unit_card_maker.py            # SSOT portrait/unit cards from idle.webp
│   ├── rig_2d_fallback.py            # 2-bone IK rig, cantilever warp & polar wheel-spin
│   ├── prep_video_plates.py          # 16:9 solid chroma-key plate builder (loop & morph)
│   ├── prompt_linter.py              # Audits prompt specs against forbidden/required terms
│   ├── ai_studio_video_runner.py     # Resumable macOS Chrome JXA AI Studio batch runner
│   ├── extract_video_qc.py           # Raw video contact-sheet generator for pre-slice QC
│   ├── video_to_strips.py            # Unified packer: state-machine / combat / transition / morph
│   ├── pack_atlas.py                 # PoT texture atlas packer with extrusion & dedup aliasing
│   ├── qa_sprite_loops.py            # Automated loop, spill, seam & color QA gate
│   └── preview_tools.py              # No-cache HTTP server, port picker, silent screenshotter
├── resources/
│   ├── runtime/sprite_state_machine.js  # Zero-dep ES runtime: V3 FSM, 6-dir facing, combat pose FSM, morphs
│   └── inspector/index.html             # Standalone interactive HTML sprite inspector
└── examples/
    ├── style_charter.template.md
    ├── contrast_calibrate.example.json
    ├── endpoints.example.json
    ├── map_units_specs.example.json
    ├── combat_specs.example.json
    ├── morph_specs.example.json
    └── weapon_tune.example.json
tests/
├── test_pipeline_e2e.py              # Full synthetic Python E2E verification suite
├── test_synced_features.py           # Unit tests for transition slicer, thin-weapon key & contrast calibration
└── test_runtime_js.mjs               # JS V3 FSM, 6-dir facing, combat pose FSM & morph test suite
```

## Notes on Video Backends

`video_to_strips.py`, `chroma_key.py`, `color_affine.py`, `prep_video_plates.py`, `extract_video_qc.py`, and `qa_sprite_loops.py` are **100% video-model agnostic** — drop MP4 files from **any** image-to-video backend (Google AI Studio, Veo API, Runway, Kling, Wan, ComfyUI, etc.) into `videos/` and run the extraction pipeline.

For Google AI Studio users on macOS, `ai_studio_video_runner.py` automates batch submission, multi-endpoint quota rotation, and background-polite video download via JXA (`osascript -l JavaScript`). Custom/preprod hosts can be configured via `--endpoints` JSON, `--endpoint host:model`, or the `SPRITE_VIDEO_ENDPOINTS` environment variable (never hardcode private endpoints into tracked files; `*.local.json` is `.gitignore`d).
