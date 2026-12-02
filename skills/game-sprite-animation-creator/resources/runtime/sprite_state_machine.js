/**
 * Zero-dependency ES Module runtime for 2D sprite-strip animations produced by
 * `game-sprite-animation-creator`.
 *
 * Includes:
 *   - `stepUnitAnimState`: V3 8-clip state machine (`idle`, `ready`, `ready_to_move`, `move`,
 *     `move_to_idle`, `ready_to_work`, `work`, `work_to_idle`) with graceful fallback when
 *     optional transition clips are omitted.
 *   - `pickStaticOrMoveFrame`: 4-state anti-jitter selector (locks frame 0 whenever idle/static).
 *   - `rigidSelectPose`: Smooth exponential-decay rigid hop + ground ripple + marker drop
 *     (zero sprite squash/stretch distortion, zero piecewise discontinuities).
 *   - `createSpriteSilhouetteCache`: 1px solid backing silhouette cached via `WeakMap` for
 *     crisp readability when sprites stand over busy terrain/settlements.
 *   - `syncMorphTransitions` & `drawMorphTransition`: Pure presentation-layer snapshot differ
 *     for one-shot dual-keyframe morph transitions (unpack/pack, deploy/stow) with zero
 *     game-engine coupling.
 *   - `drawSpriteFrame`: Ground-anchored Canvas 2D renderer supporting `ref_h`/`ref_w`,
 *     HiDPI `scale`, `facing` horizontal flip, optional contour backing, and radial shadow.
 */

/**
 * Create a fresh per-unit animation state object.
 */
export function createAnimState() {
  return { clip: null, frame: 0, acc: 0, lastTime: null };
}

/**
 * 4-state fallback selector: locks frame 0 when static so idle sprites never jitter/twitch.
 */
export function pickStaticOrMoveFrame({
  sliding = false,
  working = false,
  actAnim = null,
  frames = 1,
  fps = 6,
  timeSec = 0,
  phase = 0,
} = {}) {
  if (sliding) {
    const n = Math.max(1, frames | 0);
    return { anim: 'move', frame: n > 1 ? Math.floor(timeSec * fps + Math.abs(phase)) % n : 0 };
  }
  return { anim: actAnim || (working ? 'work' : 'idle'), frame: 0 };
}

/**
 * Step the V3 8-clip sprite state machine forward to `timeSec`.
 *
 * Behavior:
 *   - Unselected & stationary -> locked strictly to static `idle` frame 0 (`S0`, zero twitch).
 *   - Selected & stationary   -> plays looping `ready` (finishes current loop back to `S0` on deselect).
 *   - Moving (`sliding=true`) -> `ready_to_move` -> looping `move` -> `move_to_idle` -> `S0`.
 *   - Acting (`working=true`) -> `ready_to_work` -> looping `work` -> `work_to_idle` -> `S0`.
 *   - Gracefully skips any transition clip absent from `byAnim`.
 */
export function stepUnitAnimState(
  sm,
  { byAnim, sliding = false, working = false, isSel = false, timeSec = 0 } = {},
) {
  const dt = sm.lastTime == null ? 0 : Math.max(0, Math.min(0.15, timeSec - sm.lastTime));
  sm.lastTime = timeSec;
  const want = sliding ? 'move' : (working ? 'work' : (isSel ? 'ready' : 'idle'));

  const start = (name) => {
    if (!byAnim || !byAnim[name]) return false;
    sm.clip = name;
    sm.frame = 0;
    sm.acc = 0;
    return true;
  };
  const stop = () => {
    sm.clip = null;
    sm.frame = 0;
    sm.acc = 0;
  };

  if (want === 'move') {
    if (sm.clip !== 'move' && sm.clip !== 'ready_to_move') {
      if ((sm.clip === null || sm.clip === 'ready') && start('ready_to_move')) {
        // transition started
      } else if (!start('move')) {
        stop();
      }
    }
  } else if (want === 'work') {
    if (sm.clip !== 'work' && sm.clip !== 'ready_to_work') {
      if (sm.clip === 'move' || sm.clip === 'ready_to_move') {
        if (!start('move_to_idle') && !start('ready_to_work') && !start('work')) stop();
      } else if (sm.clip !== 'move_to_idle') {
        if (!start('ready_to_work') && !start('work')) stop();
      }
    }
  } else if (want === 'ready') {
    if (sm.clip === null) {
      start('ready');
    } else if (sm.clip === 'move' || sm.clip === 'ready_to_move') {
      if (!start('move_to_idle')) start('ready');
    } else if (sm.clip === 'work' || sm.clip === 'ready_to_work') {
      if (!start('work_to_idle')) start('ready');
    }
  } else {
    if (sm.clip === 'move' || sm.clip === 'ready_to_move') {
      if (!start('move_to_idle')) stop();
    } else if (sm.clip === 'work' || sm.clip === 'ready_to_work') {
      if (!start('work_to_idle')) stop();
    }
  }

  let guard = 0;
  while (sm.clip && byAnim && byAnim[sm.clip] && guard++ < 32) {
    const m = byAnim[sm.clip];
    const step = 1 / Math.max(1, m.fps || 8);
    if (guard === 1) sm.acc += dt;
    if (sm.acc < step) break;
    sm.acc -= step;
    sm.frame += 1;
    if (sm.frame >= Math.max(1, m.frames || 1)) {
      sm.frame = 0;
      const prev = sm.clip;
      if (prev === 'ready_to_move') {
        if (want === 'move') start('move');
        else if (!start('move_to_idle')) stop();
      } else if (prev === 'ready_to_work') {
        if (want === 'work') start('work');
        else if (!start('work_to_idle')) stop();
      } else if (prev === 'move_to_idle' || prev === 'work_to_idle') {
        if (want === 'move') {
          if (!start('ready_to_move')) start('move');
        } else if (want === 'work') {
          if (!start('ready_to_work')) start('work');
        } else if (want === 'ready') {
          start('ready');
        } else {
          stop();
        }
      } else if (prev === 'ready' && want === 'idle') {
        stop();
      }
    }
  }

  const fallback = byAnim && byAnim.idle ? 'idle' : 'ready';
  return { anim: sm.clip || fallback, frame: sm.clip ? sm.frame : 0 };
}

/**
 * Smooth exponential-decay selection bounce & ripple (never scales/stretches the sprite!).
 * @param {number} dt Seconds elapsed since selection click.
 */
export function rigidSelectPose(dt, { liftAmp = 10, markerAmp = 14 } = {}) {
  const t = Math.max(0, Number(dt) || 0);
  return {
    lift: liftAmp * Math.exp(-5 * t) * Math.abs(Math.sin(9 * t)),
    ripple: 1 - Math.exp(-7 * t),
    rippleAlpha: Math.exp(-4.5 * t),
    markerDrop: markerAmp * Math.exp(-9 * t),
  };
}

/**
 * Build a WeakMap-backed solid silhouette cache for crisp 1px contour paper/rim edges.
 */
export function createSpriteSilhouetteCache(color = '#F2E8D0') {
  const cache = new WeakMap();
  return function getSilhouette(img) {
    if (!img || typeof document === 'undefined' || !document.createElement) return null;
    if (cache.has(img)) return cache.get(img);
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    if (!w || !h) return null;
    let cv = null;
    try {
      cv = document.createElement('canvas');
      cv.width = w;
      cv.height = h;
      const c = cv.getContext('2d');
      c.drawImage(img, 0, 0);
      c.globalCompositeOperation = 'source-in';
      c.fillStyle = color;
      c.fillRect(0, 0, w, h);
    } catch {
      cv = null;
    }
    cache.set(img, cv);
    return cv;
  };
}

/**
 * Pure presentation-layer snapshot differ for one-shot dual-keyframe morph transitions
 * (e.g., packed mobile wagon <-> deployed settled camp, stowed turret <-> active turret).
 *
 * Pass two Maps keyed by tile/cell ID:
 *   - `stateA`: Map<cellId, { style: string }> (e.g., mobile/packed entities)
 *   - `stateB`: Map<cellId, { style: string }> (e.g., deployed/settled entities)
 * Automatically triggers `${style}_unpack` (A -> B) or `${style}_pack` (B -> A).
 */
export function syncMorphTransitions(
  host,
  stateA,
  stateB,
  specs,
  timeSec,
  sessionToken = null,
  { forwardSuffix = 'unpack', reverseSuffix = 'pack' } = {},
) {
  if (!host._morphTransitions) host._morphTransitions = [];
  if (host._morphPrevInit && host._morphSession === sessionToken) {
    const prevA = host._morphPrevA;
    const prevB = host._morphPrevB;
    for (const [cell, itemB] of stateB.entries()) {
      if (prevA.has(cell) && !prevB.has(cell) && !stateA.has(cell)) {
        const key = `${itemB.style}_${forwardSuffix}`;
        const sp = specs && specs[key];
        if (sp) {
          host._morphTransitions = host._morphTransitions.filter((t) => t.cell !== cell);
          host._morphTransitions.push({
            cell, kind: forwardSuffix, style: itemB.style, key, t0: timeSec,
            dur: sp.frames / Math.max(1, sp.fps || 12),
          });
        }
      }
    }
    for (const [cell, itemA] of stateA.entries()) {
      if (prevB.has(cell) && !prevA.has(cell) && !stateB.has(cell)) {
        const key = `${itemA.style}_${reverseSuffix}`;
        const sp = specs && specs[key];
        if (sp) {
          host._morphTransitions = host._morphTransitions.filter((t) => t.cell !== cell);
          host._morphTransitions.push({
            cell, kind: reverseSuffix, style: itemA.style, key, t0: timeSec,
            dur: sp.frames / Math.max(1, sp.fps || 12),
          });
        }
      }
    }
  } else {
    host._morphTransitions = [];
  }
  host._morphPrevInit = true;
  host._morphSession = sessionToken;
  host._morphPrevA = new Map(stateA);
  host._morphPrevB = new Map(stateB);
  host._morphTransitions = host._morphTransitions.filter((t) => (timeSec - t.t0) < t.dur);
  return host._morphTransitions;
}

/**
 * Draw one active morph transition strip aligned 1:1 to `baseTargetWidth`.
 */
export function drawMorphTransition(ctx, img, spec, x, y, elapsedSec, baseTargetWidth, { shadow = true } = {}) {
  if (!img || !spec) return;
  const fi = Math.max(0, Math.min(spec.frames - 1, Math.floor(elapsedSec * (spec.fps || 12))));
  const refFrac = spec.ref_w_frac || spec.campWFrac || 1.0;
  const drawW = baseTargetWidth / Math.max(0.05, refFrac);
  const drawH = (drawW * spec.h) / Math.max(1, spec.w);
  ctx.save();
  ctx.translate(x, y);
  if (shadow && ctx.createRadialGradient) {
    ctx.save();
    ctx.scale(1, 0.5);
    ctx.globalCompositeOperation = 'multiply';
    const r = baseTargetWidth * 0.46;
    const g = ctx.createRadialGradient(0, 6, r * 0.2, 0, 6, r);
    g.addColorStop(0, 'rgba(118, 84, 52, 0.24)');
    g.addColorStop(0.65, 'rgba(118, 84, 52, 0.10)');
    g.addColorStop(1, 'rgba(118, 84, 52, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 6, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  ctx.drawImage(img, fi * spec.w, 0, spec.w, spec.h, -drawW * spec.cx, -drawH * spec.cy, drawW, drawH);
  ctx.restore();
}

/**
 * Compute pixel-exact grounded draw size using `ref_h` / `ref_w` (prevents size jump when canvas grows).
 */
export function drawSpriteFrame(
  ctx,
  img,
  meta,
  frameIndex,
  x,
  y,
  {
    idleMeta = null,
    targetRefH = null,
    maxRefW = Infinity,
    dir = 1,
    lift = 0,
    silhouette = null,
    silhouetteAlpha = 0.68,
    zoom = 1,
  } = {},
) {
  const base = idleMeta || meta;
  const refH = base.ref_h || base.h;
  const refW = base.ref_w || base.w;
  const scaleMeta = meta.scale != null ? meta.scale : 1;
  let px = targetRefH != null ? targetRefH / Math.max(1, refH) : scaleMeta;
  if (Number.isFinite(maxRefW) && refW * px > maxRefW) {
    px = maxRefW / Math.max(1, refW);
  }
  const W = meta.w * px;
  const H = meta.h * px;
  const fi = ((frameIndex | 0) % Math.max(1, meta.frames || 1) + Math.max(1, meta.frames || 1)) % Math.max(1, meta.frames || 1);
  const flip = (dir || 1) * (meta.facing || 1);

  ctx.save();
  ctx.translate(x, y - lift);
  ctx.scale(flip, 1);
  if (silhouette) {
    const e = 1.15 / Math.max(zoom || 1, 0.6);
    ctx.save();
    ctx.globalAlpha = silhouetteAlpha;
    for (const [ex, ey] of [[-e, 0], [e, 0], [0, -e], [0, e]]) {
      ctx.drawImage(silhouette, fi * meta.w, 0, meta.w, meta.h, -meta.anchor_x * W + ex, -meta.anchor_y * H + ey, W, H);
    }
    ctx.restore();
  }
  ctx.drawImage(img, fi * meta.w, 0, meta.w, meta.h, -meta.anchor_x * W, -meta.anchor_y * H, W, H);
  ctx.restore();
  return { W, H, px };
}
