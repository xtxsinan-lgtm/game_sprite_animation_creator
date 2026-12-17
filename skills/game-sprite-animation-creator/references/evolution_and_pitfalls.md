# Evolution & Hard-Won Pitfalls (5 Generations of Production Iteration)

This document summarizes the complete sprite & animation engineering history distilled from building a full 2D historical 4X strategy game (20 map tokens, 24 HiDPI 2× battlefield combat units & siege engines, 4 caravan trains, 6 relocatable nomad camps + 4 morph transitions, and SSOT unit cards) — so future projects **start directly at Gen 5** without repeating months of rework.

---

## 1. Early Static Sprite Iteration (`idle` / `S0`)

Before animating anything, static sprites went through **4 full style pivots**:
1. `v1_cartoon` — thick uniform black outlines + hard two-tone cel shading; looked like a mobile sticker glued onto a hand-painted map.
2. `s1_dunhuang` — warm mural tones, but inconsistent figure proportions and weak silhouette contrast at small zoom.
3. `s3_lacquer` — overly dark, heavy contrast that fought the bright parchment ground.
4. **`s2_han_tomb` (final master style)** — fine calligraphic ink linework (`#3B2B1E`, varied brush weight) + low-saturation matte mineral watercolor wash + zero glossy specular highlights.

### Six Static-Stage Traps & Solutions

| Trap Encountered | Root Cause | Permanent Solution |
| :--- | :--- | :--- |
| **Severe style drift across batches** | Generating units individually from text prompts without attaching visual reference PNGs split the roster into two extremes: *dark glossy realistic oil renders* vs *thick black-outline flat woodcuts* vs *modern cross-hatched ink sketches*. | Lock **2–3 best `idle` sprites as mandatory benchmark reference images** attached to every generation call (`style_charter.template.md`). |
| **Hidden era / genre anachronisms** | AI defaults to famous later-era tropes (stirrups in 119 BCE, curved Islamic/Mongol scimitars, Viking helmets, modern lace-up boots, stupas, Turkic wolf-head banners, Conestoga wagons). | Maintain an explicit **Forbidden Checklist** in the Style Charter AND run `prompt_linter.py` to catch contradictions inside boilerplate prompts. |
| **Tall weapons shrink soldiers into dwarves** | Naive bbox-height scaling normalized a spearman holding a 4m vertical polearm down to the same pixel height as an unarmed envoy. | **`mass_top()` morphological opening** (3.5–4.5% of height) strips thin shafts/banners/antennas before measuring solid body height. Verify with `lineup_units.jpg` across discrete height tiers! |
| **Machinery eaten by `mass_top`** | Thin wooden trusses of catapults/ladders are thinner than 3.5% opening kernels, causing wild scale jumps. | Set `"measure": "bbox"` explicitly for truss/frame machinery and anchor swinging-arm machines (trebuchets/turrets) by their **bottom 38% wheel/chassis band** (`base` anchor). |
| **Airborne `idle` pose (`unit_xiongnu_scout`)** | Single-image AI prompt produced a dramatic mid-air leaping horse as the `idle` sprite; looked absurd when parked on a map tile. | Every `idle` (`S0`) MUST be a **grounded neutral standing pose**. If an existing single sprite is airborne, pick a grounded frame or regenerate before animating. |
| **Unit cards mismatched battle sprites** | Generating UI cards separately caused helmets/weapons to diverge whenever a battle sprite was repainted. | **`unit_card_maker.py` (SSOT)**: always crop & style UI cards directly from shipped `*_idle.webp`. |
| **Wrong long-weapon lengths** | AI generators rarely hit exact spear/lance/rifle lengths consistently across 4–6 actions. | **`weapon_tune.py`**: along-shaft tip slice/translate + cleanest shaft cross-section fill + rear tail trim + Telea inpaint for exposed body overlap + symmetric X padding keeping `anchor_x = 0.5`. |
| **Chroma-keyed stickers for fixed buildings** | Fixed cities generated on `#FF00FF` carried fake baked lawns/rivers ("double rivers" on map tiles) and hard cutout borders. | **Hard boundary rule:** `#FF00FF` is strictly for **mobile/detachable sprites**. Ground-rooted fixed cities & slot buildings must use in-context real-background painting + difference matting. |
| **Edge-touching foreground breaks border median** | Foreground terrain covers (`fg_*_cover`) filled the bottom and side borders, poisoning naive border-median background color estimation. | **`pad_border=12`** (pad canvas with top-row pure chroma before keying, then crop & replicate outer 3px). |

---

## 2. Five Generations of Sprite Animation

| Gen | Technique | Strengths | Fatal Defects Exposed | Verdict |
| :---: | :--- | :--- | :--- | :--- |
| **Gen 1** | Single static `idle` + runtime procedural bob / tilt / squash | Zero art cost | Looks like hopping cardboard; violates physical grounding | **Retired** (only keep smooth **rigid** exponential select hop `rigidSelectPose` — zero stretch!) |
| **Gen 2** | AI `2×2` (4f) & `3×2` (6f) sprite sheets | Fast for simple FX (`dust`, `spark`), waving flags, tiny ambient caravans | Frozen legs (`min` diff `0.02`); frame-4 upper-body teleports (`0.42–0.59`); per-cell color flicker; cross-action scale drift requiring manual `SCALE_FIX` up to `1.534×`; adjacent-cell bleed | **Fallback only** (FX, banners, static cutouts) |
| **Gen 3** | Diffeomorphic cantilever warp (`unit_anim_synth.py`) | Zero seam tear (`|∇d|<0.10`), ground pinned strictly at `v=1.0` | Rubber-like sway; cannot articulate real walking/galloping limbs | **Prototype / subtle cloth sway only** |
| **Gen 4** | Manual 2-bone IK rigid-segment leg rigging + polar wheel-spin | Exact Muybridge 4-beat gait control; **lossless perfection for rigid wheeled vehicles** | High manual joint-labeling labor; naive IK swing arcs look stiff (unbent wrists/splays); rectangular layer cuts slice leg slivers onto tools (`PFT-057`) | **Best-in-class ONLY for rigid wheeled vehicles (`wheel-spin`)** |
| **Gen 5** | **AI Video Image-to-Video → Key → Affine Color → Register → Loop Search → Pack** | **Natural anatomy, organic follow-through (capes, tails, equestrian shock absorption), 0 manual rigging, 31–69s/clip (median 38s)** | H.264 brightness/tint drift (~8–15 RGB), occasional stiff prompt physics, daily endpoint quotas (~40–45 clips/day) | **PRIMARY PRODUCTION PIPELINE** (all weaknesses solved by `color_affine.py`, `prompt_linter.py`, `ai_studio_video_runner.py`!) |

---

## 3. Specific Failure Case Studies (Real Pitfall Ledger)

### Case A · Idle Twitching & Selection Snap (`PFT-020`)
- **Symptom:** Stationary units constantly wobbled/morphed on the map; clicking a unit snapped to a differently sized `select` strip (`204px` vs `190px`).
- **Fix:**
  1. Unselected stationary units **ALWAYS lock strictly to frame 0 (`S0`)** of crisp static `idle.webp`.
  2. In V3 8-clip state machine, selecting a unit smoothly runs the `ready` loop (registered pixel-exact to `S0` with shared canvas & `ref_h`/`ref_w`), and deselecting lets the current cycle return cleanly to `S0`.
  3. On non-V3 units, selection feedback uses `rigidSelectPose` (damped exponential jump + ground ripple — never rescaling the sprite!).

### Case B · Frozen Legs & Frame-4 Teleports (`PFT-050`)
- **Symptom:** A 3-horse `2×2` move sheet had nearly identical legs (`min` diff `0.02`); two army sheets rearranged soldiers on frame 4 (`upper` diff `0.59` / `0.42`).
- **Fix:** Automated `qa_sprite_loops.py` checking `legs_min >= 0.25`, `upper_max <= 0.28`, `height_spread <= 0.06` (with `leg_span = max(1, n // 4)` for 8–12 frame high-FPS video loops) + built-in synthetic fixtures proving fail-loud detection.

### Case C · Overlapping Multi-Creature Gait Gate Gaming (`PFT-055`)
- **Symptom:** On a 3-horse overlapping group, the foreground horse's barrel occupied most of the lower 40% (`y >= 0.60*H`), diluting realistic walk leg diff to `0.21–0.24`. An earlier agent stretched stride length `×2.3` just to pass `0.25`, creating grotesque splits!
- **Fix:** Never exaggerate physics to game a metric. Override `lower_from: 0.75` (hoof band only) for approved multi-creature stacks, and assert in a fixture that frozen legs STILL fail in the hoof band.

### Case D · Rectangular Layer Cut Leaving a Frozen Leg Sliver (`PFT-057`)
- **Symptom:** In manual 2D rigging, a vertical rect mask (`x >= 866`) for a raised tool accidentally included the front edge of a worker's leg (`x ≈ 887`), leaving a floating frozen sliver in mid-air while the leg walked away. Also the front toe was occluded behind the tool in `S0`.
- **Fix:** Switch to **Gen 5 AI Video** (which synthesizes occluded toes & coherent overlapping limbs naturally!). When manual 2D rigging is unavoidable, always use tight polygon masks and borrow donor pixels for occluded feet.

### Case E · Re-Saving Plates as JPEG Drifts Chroma Key
- **Symptom:** Inspecting intermediate plates showed corner RGB drifted from `(255, 0, 255)` to `(254, 31, 251)`.
- **Fix:** Always save input plates as **lossless PNG**. Convert to high-quality JPEG (`quality=96, subsampling=0`) in memory ONLY during browser upload if JPEG is required.

### Case F · Prompt Boilerplate Re-Introducing Forbidden Terms
- **Symptom:** While fixing stiff cavalry leaning via an `"CRITICAL EQUESTRIAN PHYSICS"` addendum, the phrase `"the rider rises slightly in the stirrups"` slipped into a 119 BCE unit spec whose charter mandated **no stirrups**!
- **Fix:** `prompt_linter.py` detects **positive (non-negated)** occurrences of every project `forbidden_terms` entry across all prompts before any video is submitted.

### Case G · H.264 Video Brightness / Green-Tint Flash on Return to `idle`
- **Symptom:** Video frame 0 looked slightly dimmer or greener (`~8–12 RGB` bias) than crisp static `idle.webp`, causing a visible "blink" when `move_to_idle` handed off to `S0`.
- **Fix:** Continuous per-channel linear affine RGB calibration (`color_affine.py`: `c_out = gain * c + bias`, fitted on overlapping opaque pixels `alpha > 200`, clamped to `gain ∈ [0.82, 1.22]`, `bias ∈ [-24, 24]`). Empirical data across 19 map units showed `gain ∈ [0.95, 1.08]` and `bias ∈ [-11.7, +8.4]`, eliminating visible flash completely with zero piecewise kinks.

### Case H · Reversing Unpack Videos & Off-Screen Exiting Props
- **Symptom:** (1) Reversing an `unpack` video to fake `pack` caused campfire smoke to suck down into logs and horses to walk backwards; (2) computing the union crop box over *all* morph frames bloated the frame width when horses walked off-screen mid-clip.
- **Fix:** (1) Generate `[A, B]` and `[B, A]` as **two separate videos**; (2) anchor the morph crop box strictly to the union of `[first_frame, last_frame]` + 8% pad, exporting `{cx, cy, ref_w_frac}` for exact 1:1 runtime sizing!

### Case I · Registered 3×2 Gait Sheets Ruined by Per-Cell Normalization
- **Symptom:** Running per-cell height normalization and foot pinning on a 6-frame aerial gallop flattened the suspension rise and shrunk straight-legged passing frames, making the torso pulse up and down in size.
- **Fix:** Detect registered 6-frame sheets (`registered: true`) and preserve shared cell height & ground baseline `base_fy = max(foot_y)`. For `2×2` single-rider gallops (`gallop_single: true`), define virtual ground line from `mass_top + max_span + leap_offset`.

### Case J · Headless Chrome Grabbing `Application("Google Chrome")`
- **Symptom:** Running `osascript` with `Application("Google Chrome")` accidentally hijacked a headless screenshot Chrome subprocess instead of the user's signed-in GUI Chrome.
- **Fix:** Pin exact PID via `pgrep -f "MacOS/Google Chrome$"` (`Application(pid)`). Also never raise Chrome during polling; only restore/focus briefly to mount virtual-scrolled `<video>` DOM and switch back to `frontmost` app in `finally`.

### Case K · Real-Time World Models (`genie-4`) Are Not Sprite Video Generators
- **Symptom:** Navigating AI Studio to `model=genie-4` redirected to `/live?model=genie-4` (an interactive streaming world session), not an offline deterministic first/last-frame MP4 endpoint.
- **Fix:** `ai_studio_video_runner.py` fails fast on `/live` redirects; use dedicated image-to-video endpoints (e.g., `gemini-omni-1.2-flash`, `gemini-omni-1.1-flash`).

### Case L · Overworld Figure-Ground Luminance Collision
- **Symptom:** Pastel/mineral-wash overworld units blended into parchment/grassland terrain (`lum ~149 / sat 0.33` vs terrain `lum ~156 / sat 0.36`), while adding artificial thick paper outlines looked sticker-like.
- **Fix:** `contrast_calibrate.py` applies hue-preserving power-law luminance darkening (`L' = white · L^gamma`) + gray-axis saturation lift while leaving alpha pixel-exact (`WebP exact=True`) and logging SHA-256 hashes in a ledger so retries never double-apply. At runtime, pair with soft silhouette-blurred local terrain desaturation + deepened foot contact shadows instead of hard outlines.

### Case M · Thin Metal Polearm Heads Eaten by Chroma Smear Removal & Frozen Transition Padding
- **Symptom:** (1) Under H.264 4:2:0, thin `3–6 px` steel spear/halberd blades picked up a `1–2 px` lavender rim that naive slash-smear killers dilated and deleted; (2) short A→B combat transitions lingered motionless on frame 0 and the final plate, creating visible dead-frame stalls; (3) mounted archers using a single `skirmish` clip shot into thin air while advancing out of range or routing.
- **Fix:** (1) `strip_chroma_smears(..., protect_thin_metal=True)` neutralizes thin lavender rims hugging opaque metal to grey while deleting broad `>= 5 px` slash smears, paired with `rescue_hops=3` and `rescue_thin_dark_strokes`; (2) `video_to_strips.py transition` trims frozen head/tail frames via foreground L1 energy and interpolates dual-endpoint linear affine RGB (`g(u) = (1-u)*g_A + u*g_B`); (3) decouple `move`, `charge`, `skirmish`/`shoot`, and `move_shoot` behind the Pose-Anchor FSM (`stepCombatPoseFsm` + `resolveCombatDeathClip`).

---

## 4. Empirical Production Benchmarks (Reference Telemetry)

From the completed 57-clip V3 map-unit batch (`unit_video_v4`):
- **Generation speed (per clip):** min `31.3s`, median `38.0s`, mean `39.0s`, max `69.4s`.
- **Daily quota across endpoints:** ~`40–45` clips/day resetting at `00:00 PST` (`60` ok clips across 2 models with only 5 rate-limit hits when rotated cleanly).
- **Shipped disk footprint (all 8 V3 WebP strips combined, `quality=88`):**
  - Single foot unit (`~120×188`): `376–455 KB`
  - Single cavalry (`~225×203`): `591–700 KB`
  - 3-figure group / army / convoy (`~260×205`): `688–1,215 KB`
- **Measured QA metrics after loop search:** `legs_min = 0.25–0.52`, `upper_max = 0.03–0.26`, `height_spread = 0.019–0.044` (aerial gallops up to `0.124`, exempted).
- **Important note on slow robed walkers:** Single robed characters with ankle-length gowns (`envoy`) hide their legs behind long robes, yielding naturally smaller lower-body alpha diffs (`0.11–0.14`). Exempt long-robed floaters/envoys in `qa_cfg.json` (`skip_move_units`) or evaluate on RGB flow instead of alpha mask.
