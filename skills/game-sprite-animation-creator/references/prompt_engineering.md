# Theme-Agnostic Prompt Engineering Guide

Use these structured formulas for **any** 2D game genre (historical, fantasy, sci-fi mecha, steampunk, anime, dark Gothic, cozy watercolor, crisp vector/ink). Every slot in `[BRACKETS]` swaps cleanly from your project's Style Charter.

---

## 1. Static `idle` (`S0`) Master Image Formula

Always attach **2–3 locked benchmark `idle` PNGs** as visual references alongside this prompt:

```text
Match the EXACT art style, lineweight, shading flatness, and color saturation of the attached reference sprite(s).
[MEDIUM & LINEWORK]: e.g. "2D hand-painted fine sepia-ink brush outline with soft flat matte mineral watercolor wash, subtle paper grain."
[SUBJECT & EQUIPMENT]: Describe exact silhouette, faction color accents, headgear, torso gear, footwear, and weapon(s) held in natural resting guard.
[POSE CONTRACT]: Grounded, calm neutral standing idle pose. All feet/hooves/wheels planted firmly on a flat horizontal ground line (NO jumping, NO airborne poses, NO mid-swing blur).
[VIEW & ORIENTATION]: Strict side-profile (or slight 3/4 side view), facing RIGHT, centered with generous clean margin on all four sides (nothing cropped at edges).
[PROPORTION ANCHOR]: e.g. "Adult realistic 7-head proportion (NOT chibi); mount shoulder height = medium warhorse (~1.5m)."
[BACKGROUND & NEGATIVES]: Perfectly flat solid pure magenta (#FF00FF) chroma-key background. ZERO ground plane, ZERO floor patch, ZERO cast shadow, ZERO dust/smoke, ZERO vignette, ZERO text, ZERO frame/border, ZERO extra props.
[STYLE/ERA FORBIDDEN]: e.g. "NO glossy 3D shading, NO thick uniform black cartoon outlines, NO specular highlights, NO [era/genre anachronisms]."
```

---

## 2. Looping Video Prompt Formula (Same Plate as First & Last Frame)

Upload the **exact same `1280×720` PNG plate twice** (`_first.jpg` and `_last.jpg`).

```text
The first image is the exact first frame and the second image is the exact last frame of the video ([CONCISE SUBJECT INVENTORY: armor, colors, weapon shape locks e.g. "keep tapered narrow pennant, do NOT widen into square flag"], standing still facing [right/left]).

[STYLE CHARTER]: 2D [medium/linework/palette] game sprite animation matching the input image identically: no shading changes, no glossy highlights, no lighting shift.

[CAMERA LOCK]: Strict [side / 3/4 isometric] view, completely locked static camera, zero pan, zero zoom, zero tilt, no cuts, no motion blur.

[BACKGROUND LOCK]: The background stays a perfectly flat solid [magenta (#FF00FF) / green (#00FF00)] chroma-key background throughout every single frame: zero ground, zero floor shadow, zero dust clouds, zero particles, zero vignette, zero fade-to-black, zero extra props, zero text.

[ACTION BLOCK — see recipes below].

[ERA / IDENTITY / COUNT LOCK]: [Era guardrails, e.g. "rides WITHOUT stirrups"]. Keep every face, costume, weapon, ornament, color, outline weight, and all proportions identical to the input image in every frame. Exactly [EXACT ENTITY & LIMB COUNT, e.g. "one brown horse with four legs, one rider, and one straight spear"] at all times. Silent, no audio needed.
```

---

## 3. Proven Action Recipes (Copy & Adapt)

### A. 6-Tier Speed / Gait Hierarchy (Map Tokens & Multi-Unit Rosters)
Differentiate unit mobility immediately at a glance by pairing prompt wording with **both** `fps` and `period_range` (at ~24 fps source video):

| Tier | Archetype Examples | Recommended `move_fps` | `period_range` (video frames) | `move_step` | Prompt Gait Keywords |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **0** | Heavy oxcart, siege wagon, cargo walker | `7` | `[24, 48]` | `3` | Heavy deliberate plodding steps; spoked wheels rotate smoothly forward; chassis steady |
| **1** | Pack train, slow caravan, robed diplomat | `7–8` | `[24, 48]` | `3` | Unhurried measured walk; gentle pack sway; soft cloth swing |
| **2** | Mixed army (foot + officer), standard infantry | `8–9` | `[22, 42]` | `3` | Measured in-step march; alternating natural strides; low heel lift (NOT exaggerated goose-step/high-knee!) |
| **3** | Medium cavalry, hover-skiff, skirmisher squad | `10` | `[18, 34]` | `2` | Brisk rhythmic two-beat diagonal trot; energetic spring |
| **4** | Fast nomad cavalry, assault troopers | `11` | `[14, 28]` | `2` | Rolling three-beat canter; forward momentum; flowing capes/pennants |
| **5** | Hunter, interceptor, pursuit rider | `12` | `[12, 24]` | `2` | Driving fast hand-gallop; athletic reach; taut bow/weapon readiness |
| **6** | Elite scout, courier, blitz charger | `13–14` | `[10, 20]` | `2` | Explosive flat-out four-beat rotary flying gallop alternating extended reach & tucked 4-hoof aerial suspension! |

### B. `move` Clip (V3 State Machine — `7–8s` Duration)
Because `video_to_strips.py state-machine` extracts `ready_to_move` + seamless `move` loop + `move_to_idle` from ONE video, always script **Start → Steady Treadmill → Brake**:
> *"Action: starts [moving/marching/galloping] toward the right IN PLACE (treadmill style, centered at constant size, unchanged spacing between figures): [describe gait + weapon/banner posture]. After 4–6 smooth steady strides, slows down cleanly and halts back in the exact starting standing pose."*

### C. `ready` Clip (Living Idle While Selected — `4–5s` Duration)
> *"Action: subtle living watchful idle standing IN PLACE without stepping away: gentle chest breathing, natural blink, [subtle weapon/pennant breeze ripple, mount ear flick & tail swish]. All feet/hooves/wheels remain firmly planted at the exact same spot. Smoothly return to the exact starting pose."*

### D. `work` Clip (Active Map Command — `6–7s` Duration)
> *"Action: [command / build / scout / trade / scan] action standing IN PLACE: raises [tool/weapon/scroll/scanner] smoothly, performs 2 crisp clear action cycles ([e.g., hammering/digging / horizon scanning shading eyes / firing bow / waving signal flag]), then lowers back cleanly into the exact starting standing pose."*

### E. Combat Treadmill Loops (`4s` Duration)
- **Charge / Move:** Pure steady treadmill right from the start (`no need for long standstill ramp`), `cyclic_refine: true`, sampled with `endpoint=False`.
- **Melee Clash:** Braces firmly (or mount shifts/rears slightly in place), executes crisp forward strike with exact weapon, brief follow-through, returns cleanly to guard.
- **Ranged Shoot / Skirmish:** Smoothly draws/aims toward right, fires with crisp recoil & brief follow-through, reloads/nocks smoothly in rhythm.
- **Hit / Flinch / Death:**
  - *Stagger/flinch reaction* (`first = last = idle`): flinches slightly backward from a hit on the right, braces, recovers to idle.
  - *Lethal fall (`hit` / `hit_shoot` / `hit_melee`)*: **do NOT upload `idle` as the last frame** if you want the unit to stay lying down! Either use a dedicated fallen-pose `last` plate, or cut only frames `[start .. fallen_settle]` with `loop: false`.

---

## 4. Secondary-Motion Physics Addenda (Fixes Stiff AI Motion!)

### Mounted Rider / Equestrian Physics
> *"CRITICAL PHYSICS: Do NOT rotate the rider's torso, head, and weapon together as one stiff rigid hinge! Use independent joint motion and delayed follow-through: the rider's hips and knees flex organically to absorb each stride bound; head and neck stay LEVEL looking straight ahead horizontally (never pitched face-down with the torso); long lance/weapon pivots slightly AFTER the torso leans, angled clearly at ~30° upward-forward (keep tip & pennant visible ABOVE the mount's head and ears); shoulders, elbows, quiver, and cloak show elastic shock absorption lagging slightly behind the mount's rocking barrel."*
> *(WARNING: Never write "in the stirrups" for ancient/bareback eras — check your `forbidden_terms` with `prompt_linter.py`!)*

### Biped / Infantry Physics
> *"Natural low-lift human stride (feet clear ground slightly — do NOT do high-knee marching or goose-stepping). Counter-rotating shoulders and hips, slight vertical bob highest at mid-stance passing phase, relaxed trailing cloak/tunic wave."*

### Sci-Fi Mecha / Heavy Walker Physics
> *"Heavy mechanical hydraulic walk cycle with brief deceleration pause on each footplant; crisp piston recoil in ankle and knee actuators; upper torso/turret gyro-stabilized nearly level with subtle damped sway; zero rubbery limb bending (rigid armored plates pivot strictly at mechanical joints)."*

---

## 5. Dual-Keyframe Morph Formula (`first = A`, `last = B`, `4s` Duration)

Generate **both** `A → B` (e.g. `unpack`/`deploy`) and `B → A` (e.g. `pack`/`stow`) as independent videos with physically logical verbs!

- **Forward (`unpack` / `deploy`):** Describe step-by-step expansion: wheels retract / chassis locks → core structure settles → companion modules unfold outward → perimeter fence/shield assembles → final small life details activate (campfire/beacon/props). End with: *"Smoothly transition from the exact first frame to the exact last frame."*
- **Reverse (`pack` / `stow`):** Describe physical teardown in reverse order: fire dies out / beacon powers down → loose props pack away → perimeter folds inward → side modules collapse into bundles loaded onto core → core mounts onto chassis/wheels/thrusters arriving at the exact final frame.

---

## 6. Common Re-Roll Diagnostics (`reroll_notes.txt`)

| Visual Defect on Raw Contact Sheet | Targeted Prompt Fix |
| :--- | :--- |
| Stiff hinged rider leaning like a wooden peg | Add Equestrian Physics block (independent head/torso/elbow lag) |
| Long weapon drops across face/horse ears | Specify explicit angle & clearance (`"30-degree upward slant, tip clearly above head"`) |
| Narrow pennant morphs into wide square flag | Add inline shape lock next to first mention (`"keep narrow tapered shape, do NOT turn into a wide square flag"`) |
| Exaggerated high-knee comedy walk | Add `"normal low-clearance stride, feet skim close to ground, NO high-knee march"` |
| Extra horse leg or disappearing soldier | Add explicit count lock (`"Exactly one horse with four legs and three men in every frame"`) |
| Magenta background shifts darker / adds shadow | Repeat `"pure flat solid #FF00FF, ZERO floor shadow, ZERO vignette, ZERO dust"` at start & end |
| Weapon swaps style mid-swing (straight → curved) | Re-state exact weapon geometry right inside the Action sentence |
