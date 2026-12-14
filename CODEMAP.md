# CODEMAP.md — `game_sprite_animation_creator` (≤60 lines)

> 产出模型：Gemini 4 Neon（Effort: High）

- `README.md` — Overview, 5-generation pipeline summary, quickstart.
- `install.py` — Symlink/copy installer & verifier for `skills/game-sprite-animation-creator/`.
- `skills/game-sprite-animation-creator/`
  - `SKILL.md` — Master end-to-end 2D sprite & animation SOP.
  - `references/` — `evolution_and_pitfalls.md`, `prompt_engineering.md`, `metadata_schemas.md`, `ai_studio_chrome_jxa.md`.
  - `scripts/`
    - `_common.py` — Atomic writes, premultiplied LANCZOS resize, sorted JSON.
    - `chroma_key.py` / `color_affine.py` — Vectorized `#FF00FF`/`#00FF00` keying + continuous linear affine RGB calibration.
    - `static_sheet_cutter.py` / `weapon_tune.py` / `unit_card_maker.py` — Static `idle` S0 cutter (`mass_top`), polearm tuning, SSOT unit cards.
    - `prep_video_plates.py` / `prompt_linter.py` / `ai_studio_video_runner.py` / `extract_video_qc.py` — 16:9 chroma plate prep, pre-flight linter, JXA runner, raw contact-sheet QC.
    - `video_to_strips.py` / `rig_2d_fallback.py` — V3 8-clip state machine, 2× HiDPI combat strips, dual-KF morphs, polar wheel-spin vehicles.
    - `pack_atlas.py` — **PoT Texture Atlas Packer** with 1–2 px edge extrusion, content-hash duplicate-frame aliasing, optional pixel-art quantization, and PixiJS/Godot/Unity JSON export.
    - `qa_sprite_loops.py` — Behavioral locomotion/wheel-spin/spill/color/foot-jitter QA gate + monotonic ratchet + synthetic self-tests.
    - `preview_tools.py` — Port picker, no-cache preview server, silent screenshotter.
  - `resources/inspector/` & `resources/runtime/sprite_state_machine.js` — Standalone HTML5 inspector & zero-dep Canvas 2D V3 FSM runtime.
- `tests/test_pipeline_e2e.py` / `tests/test_runtime_js.mjs` — Offline E2E Python & JS runtime tests.
