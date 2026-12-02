# Project Sprite Style Charter (Template)

> Copy this file into your game repository (e.g. `docs/sprite_style_charter.md`) and fill in EVERY field **before generating your first sprite**. Attach the locked benchmark PNGs to every AI image generation prompt!

## 1. Setting & Era / Tech Anchor
- **Project Title:** `<Your Game Name>`
- **Genre & Theme:** `<e.g. Low-fantasy medieval tactics / 119 BCE Han-Steppe 4X / Dieselpunk mecha RPG>`
- **Camera Perspective:** `<e.g. Strict side profile for combat; slight 3/4 side profile for map tokens>`
- **Default Native Facing:** `right` (`facing: 1`) for ALL sprites (zero mixed-direction drift!)
- **Chroma-Key Color:** `#FF00FF` (`magenta` — default) | `#00FF00` (`green` — only if palette uses bright pink/magenta)

## 2. Locked Benchmark Reference Sprites (SSOT — NEVER Generate Without These!)
- **Foot Unit Benchmark:** `assets/sprites/<id_1>_idle.webp`
- **Mounted / Heavy / Vehicle Benchmark:** `assets/sprites/<id_2>_idle.webp`
- **Group / Complex Token Benchmark:** `assets/sprites/<id_3>_idle.webp`

## 3. Medium, Linework & Shading
- **Outline Style:** `<e.g. Fine tapered sepia-ink brush line #3B2B1E, NO thick uniform digital black outline>`
- **Color Fill / Shading:** `<e.g. Low-saturation flat matte watercolor wash, subtle volume tint only>`
- **Surface Texture:** `<e.g. Subtle warm parchment grain, matte finish>`
- **Readability Target Height:** Map tokens `<32–82 px>` display (`4–5×` authored `out_h`); Combat `<75–110 px>` display (`2×` HiDPI authored, `scale: 0.5`).

## 4. Global 7 : 2 : 1 Palette & Faction Accents
- **Dominant Neutral Grounds (60–70%):** `<#hex1, #hex2, #hex3>`
- **Secondary Supporting Tones (20%):** `<#hex4, #hex5>`
- **Accent Highlights (≤ 10%):** `<#hex6, #hex7>`
- **Faction Readability Colors (small-zoom silhouette contrast):**
  - `faction_a`: `<#hex>` (e.g. matte vermilion / steel blue)
  - `faction_b`: `<#hex>` (e.g. warm ochre / olive drab)
  - `faction_c`: `<#hex>` (e.g. muted slate teal / burnished brass)

## 5. Discrete Height-Tier Table (`out_h` Logical Pixels)
*(Measured by `mass_top` solid body height — excluding thin vertical spears/banners/antennas!)*

| Tier | Archetype | `out_h` (1× logical) | `out_h` (2× HiDPI) | Measure Mode |
| :---: | :--- | :---: | :---: | :--- |
| 1 | Light / Heavy Infantry | `146–150` | `292–300` | `mass` |
| 2 | Small Mount / Light Bike | `164–166` | `328–332` | `mass` |
| 3 | Medium Mount / Exo-Suit | `178–182` | `356–364` | `mass` |
| 4 | Heavy Charger / Tall Mech | `192–194` | `384–388` | `mass` |
| 5 | Artillery / Siege Truss | `184–224` | `368–448` | `bbox` (`base` anchor if swinging arm) |

## 6. Hard Forbidden List (Pass to `prompt_linter.py --forbid`)
- **Forbidden Art Styles:** `3D glossy render`, `specular metal reflections`, `neon glow`, `thick uniform cartoon black outline`, `cross-hatched ballpoint sketch`, `chibi big-head proportions`, `soft airbrush cast shadows`, `baked ground base`.
- **Forbidden Era / Lore Anachronisms:** `<comma-separated list, e.g. stirrups, curved scimitar, lace-up boots, medieval plate visor, modern backpack>`
- **Do-NOT-Use Legacy Reference Files:** `<list any outdated sprites containing anachronisms so agents never accidentally pass them as visual references!>`

## 7. Grounding & Animation Rules
- Every `idle` (`S0`) is **grounded & calm** (zero mid-air leaps).
- Unselected stationary tokens lock strictly to frame 0 of `idle` (`S0`) — zero ambient twitching.
- Rigid wheeled vehicles (no legs/animals) use **polar symmetric `wheel-spin`**, NOT AI video.
- State-morph transitions (`A ↔ B`) generate **both** `[A, B]` and `[B, A]` as independent videos (never reverse-play).
- Unit portrait cards are derived strictly from shipped `*_idle.webp` via `unit_card_maker.py`.
