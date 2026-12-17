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
  const cols = meta.cols > 0 ? (meta.cols | 0) : 0;
  const srcX = cols ? (fi % cols) * meta.w : fi * meta.w;
  const srcY = cols ? Math.floor(fi / cols) * meta.h : 0;
  const flip = (dir || 1) * (meta.facing || 1);

  ctx.save();
  ctx.translate(x, y - lift);
  ctx.scale(flip, 1);
  if (silhouette) {
    const e = 1.15 / Math.max(zoom || 1, 0.6);
    ctx.save();
    ctx.globalAlpha = silhouetteAlpha;
    for (const [ex, ey] of [[-e, 0], [e, 0], [0, -e], [0, e]]) {
      ctx.drawImage(silhouette, srcX, srcY, meta.w, meta.h, -meta.anchor_x * W + ex, -meta.anchor_y * H + ey, W, H);
    }
    ctx.restore();
  }
  ctx.drawImage(img, srcX, srcY, meta.w, meta.h, -meta.anchor_x * W, -meta.anchor_y * H, W, H);
  ctx.restore();
  return { W, H, px };
}

// ============================================================================
// 6-Direction Flat-Top Hex Facing SSOT (Voronoi 60/120 deg + Hysteresis)
// ============================================================================

export const HEX_CARDINAL_ENTER_AX = 0.45;
export const HEX_CARDINAL_EXIT_AX = 0.55;

/**
 * Pure 6-direction facing resolver for flat-top odd-q hex grids.
 *
 * Neighbor bearings are +-30 deg (SE/NE), +-150 deg (SW/NW), and +-90 deg (S/N), with Voronoi
 * boundaries at +-60 / +-120 deg (|dx|/dist = 0.50). A narrow 0.45/0.55 hysteresis band prevents
 * 1-2 frame chatter on curved turns. Cardinal S/N preserves the prior horizontal `dir` so units
 * missing `_south`/`_north` sheets fall back smoothly to 4-direction (`diag` + `_back`).
 */
export function resolveHexFacing6(dx, dy, prev = null, minDist = 1e-4) {
  let dir = (prev && (prev.dir === 1 || prev.dir === -1)) ? prev.dir : 1;
  let dirY = (prev && (prev.dirY === 1 || prev.dirY === -1)) ? prev.dirY : 1;
  let dirMode = (prev && (prev.dirMode === 'south' || prev.dirMode === 'north' || prev.dirMode === 'diag'))
    ? prev.dirMode
    : 'diag';
  const dist = Math.hypot(dx, dy);
  if (dist > minDist) {
    const ax = Math.abs(dx) / dist;
    const ay = Math.abs(dy) / dist;
    const wasCardinal = dirMode === 'south' || dirMode === 'north';
    const isCardinal = wasCardinal ? (ax < HEX_CARDINAL_EXIT_AX) : (ax < HEX_CARDINAL_ENTER_AX);
    if (isCardinal) {
      if (dy !== 0) dirY = dy < 0 ? -1 : 1;
      dirMode = dirY < 0 ? 'north' : 'south';
    } else {
      dirMode = 'diag';
      if (ax > 0.35) dir = dx > 0 ? 1 : -1;
      if (ay > 0.25) dirY = dy < 0 ? -1 : 1;
    }
  }
  const facing6 = dirMode === 'south'
    ? 's'
    : (dirMode === 'north' ? 'n' : `${dirY < 0 ? 'n' : 's'}${dir > 0 ? 'e' : 'w'}`);
  return { dir, dirY, dirMode, facing6 };
}

/**
 * Route a 6-direction facing state to the best available sprite ID & horizontal flip (`flipX`).
 * Cardinal `_south`/`_north` sheets always use `flipX = 1`; missing sheets gracefully fall back
 * to `_back` (when dirY < 0) or the base front diagonal sheet.
 */
export function resolveFacing6Sprite(
  baseId,
  facingState,
  metaMap,
  { allowCardinal = true, defaultFacing = 1 } = {},
) {
  const f = facingState || { dir: 1, dirY: 1, dirMode: 'diag' };
  let drawId = baseId;
  let isCardinal = false;
  if (allowCardinal && metaMap) {
    if (f.dirMode === 'south' && metaMap[`${baseId}_south`]) {
      drawId = `${baseId}_south`;
      isCardinal = true;
    } else if (f.dirMode === 'north' && metaMap[`${baseId}_north`]) {
      drawId = `${baseId}_north`;
      isCardinal = true;
    } else if (f.dirY < 0 && metaMap[`${baseId}_back`]) {
      drawId = `${baseId}_back`;
    }
  }
  const byAnim = metaMap ? metaMap[drawId] : null;
  const baseMeta = (byAnim && (byAnim.idle || byAnim.move || Object.values(byAnim)[0])) || null;
  const nativeFacing = (baseMeta && baseMeta.facing) || defaultFacing;
  const flipX = isCardinal ? 1 : ((f.dir || 1) * nativeFacing);
  return { drawId, isCardinal, flipX };
}

// ============================================================================
// Pure-Presentation Combat Pose-Anchor FSM (6 Iron Rules)
// ============================================================================

export const COMBAT_FSM_DEFAULTS = Object.freeze({
  maxPhaseWait: 0.12,
  minDwellSec: 0.20,
  reverseHandoffU: 0.75,
});

export function combatPoseOf(spec, slot) {
  if (spec && spec.poses && slot && Object.prototype.hasOwnProperty.call(spec.poses, slot)) {
    return spec.poses[slot];
  }
  if (slot === 'melee') return 'melee';
  if (slot === 'dmg') return 'dmg';
  return 'idle';
}

export function combatTransitionKeyOf(spec, fromSlot, fromPose, toSlot, toPose) {
  if (!spec) return null;
  if (fromSlot !== toSlot && spec.slotTransitions) {
    const k = spec.slotTransitions[`${fromSlot}->${toSlot}`];
    if (k) return k;
  }
  if (fromPose !== toPose && spec.transitions) {
    const k = spec.transitions[`${fromPose}->${toPose}`];
    if (k) return k;
  }
  return null;
}

export function createCombatPoseFsmState(spec, initialSlot = 'idle') {
  return {
    anim: initialSlot,
    pose: combatPoseOf(spec, initialSlot),
    animT: 0,
    phase: 0,
    jitter: 1,
    stayT: 0,
    trKey: null,
    trFromPose: null,
    trToPose: null,
    trFromSlot: null,
    trTarget: null,
    trT: 0,
    trDur: 0,
    pendingAnim: null,
    pendingWait: 0,
    dmgTriggered: false,
  };
}

function _timeToLoopAnchor(meta, st) {
  if (!meta || meta.frames <= 1 || !(meta.fps > 0) || meta.loop === false || meta.once) return 0;
  const rate = meta.fps * (st.jitter || 1);
  const raw = (st.animT * rate + (st.phase || 0) * meta.frames) % meta.frames;
  const pos = raw < 0 ? raw + meta.frames : raw;
  if (pos < 0.05 || pos > meta.frames - 0.05) return 0;
  return (meta.frames - pos) / rate;
}

function _clearCombatTransition(st) {
  st.trKey = null;
  st.trFromPose = null;
  st.trToPose = null;
  st.trFromSlot = null;
  st.trTarget = null;
  st.trT = 0;
  st.trDur = 0;
  st.pendingAnim = null;
  st.pendingWait = 0;
}

/**
 * Step a combat unit's pose-anchor FSM (pure presentation layer, zero gameplay-state mutation):
 *   1. Exit-phase alignment capped at `maxPhaseWait` (default 0.12s);
 *   2. Dedicated reverse-clip turnaround at `(1 - u) * revDur` when `u < reverseHandoffU` (never reverse-play);
 *   3. One-shot `onDmg` transition trigger & persistent `dmgTriggered` lock;
 *   4. Deterministic `bypass` (high speed >= 4x / fast-forward) leaving zero stale transition state;
 *   5. Graceful fallback to direct steady-state switch whenever a transition clip is missing/unloaded.
 */
export function stepCombatPoseFsm(
  st,
  {
    spec,
    targetSlot = 'idle',
    dt = 0,
    getClip = null,
    bypass = false,
    triggerDmg = false,
    urgentSlots = ['melee', 'dmg'],
    maxPhaseWait = COMBAT_FSM_DEFAULTS.maxPhaseWait,
    minDwellSec = COMBAT_FSM_DEFAULTS.minDwellSec,
    reverseHandoffU = COMBAT_FSM_DEFAULTS.reverseHandoffU,
  } = {},
) {
  if (!st || !spec) return st;
  const lookup = (clipKey) => (clipKey && getClip ? getClip(clipKey) : null);
  const lookupTr = (fromSlot, fromPose, toSlot, toPose) => {
    const k = combatTransitionKeyOf(spec, fromSlot, fromPose, toSlot, toPose);
    const hit = lookup(k);
    return (hit && hit.frames > 1 && hit.fps > 0) ? { key: k, meta: hit } : null;
  };

  if (triggerDmg && !st.dmgTriggered) {
    st.dmgTriggered = true;
    if (!bypass && spec.onDmg) {
      const dm = lookup(spec.onDmg);
      if (dm && dm.frames > 1 && dm.fps > 0) {
        st.pendingAnim = null;
        st.pendingWait = 0;
        st.trKey = spec.onDmg;
        st.trFromPose = st.pose || combatPoseOf(spec, st.anim);
        st.trToPose = combatPoseOf(spec, targetSlot);
        st.trFromSlot = st.anim;
        st.trTarget = targetSlot;
        st.trT = 0;
        st.trDur = dm.frames / dm.fps;
        return st;
      }
    }
  }

  if (bypass) {
    if (st.trKey || st.pendingAnim) _clearCombatTransition(st);
    if (st.anim !== targetSlot) {
      st.anim = targetSlot;
      st.pose = combatPoseOf(spec, targetSlot);
      st.animT = 0;
      st.stayT = 0;
    }
    return st;
  }

  if (st.trKey) {
    st.trT += dt;
    const dur = Math.max(1e-4, st.trDur || 0.01);
    if (st.trT >= dur) {
      const settledSlot = st.trTarget || targetSlot;
      const settledPose = st.trToPose || combatPoseOf(spec, settledSlot);
      _clearCombatTransition(st);
      st.anim = settledSlot;
      st.pose = settledPose;
      st.animT = 0;
      st.stayT = 0;
      return st;
    }
    if (targetSlot !== st.trTarget && st.trKey !== spec.onDmg) {
      const u = Math.max(0, Math.min(1, st.trT / dur));
      const wantPose = combatPoseOf(spec, targetSlot);
      if (wantPose === st.trToPose && targetSlot !== st.trFromSlot) {
        st.trTarget = targetSlot;
      } else if ((targetSlot === st.trFromSlot || wantPose === st.trFromPose) && u < reverseHandoffU) {
        const rev = lookupTr(st.trTarget, st.trToPose, targetSlot, wantPose);
        if (rev && rev.key !== st.trKey) {
          const revDur = rev.meta.frames / rev.meta.fps;
          const prevToPose = st.trToPose;
          const prevTarget = st.trTarget;
          st.trKey = rev.key;
          st.trFromPose = prevToPose;
          st.trToPose = wantPose;
          st.trFromSlot = prevTarget;
          st.trTarget = targetSlot;
          st.trDur = revDur;
          st.trT = (1 - u) * revDur;
        }
      }
    }
    return st;
  }

  st.animT += dt;
  st.stayT = (st.stayT || 0) + dt;
  if (st.anim === targetSlot) {
    st.pendingAnim = null;
    st.pendingWait = 0;
    return st;
  }

  const urgent = urgentSlots.includes(targetSlot);
  if (!urgent && st.stayT < minDwellSec && st.pendingAnim == null) {
    return st;
  }

  const curClipKey = (spec.anims && spec.anims[st.anim]) || st.anim;
  const curMeta = lookup(curClipKey);
  const rem = _timeToLoopAnchor(curMeta, st);
  if (!urgent && rem > 0.001 && rem <= maxPhaseWait && (st.pendingWait || 0) < maxPhaseWait) {
    st.pendingAnim = targetSlot;
    st.pendingWait = (st.pendingWait || 0) + dt;
    return st;
  }

  const curSlot = st.anim || 'idle';
  const curPose = st.pose || combatPoseOf(spec, curSlot);
  const nextPose = combatPoseOf(spec, targetSlot);
  st.pendingAnim = null;
  st.pendingWait = 0;
  const tr = lookupTr(curSlot, curPose, targetSlot, nextPose);
  if (tr) {
    st.trKey = tr.key;
    st.trFromPose = curPose;
    st.trToPose = nextPose;
    st.trFromSlot = curSlot;
    st.trTarget = targetSlot;
    st.trT = 0;
    st.trDur = tr.meta.frames / tr.meta.fps;
    return st;
  }
  st.anim = targetSlot;
  st.pose = nextPose;
  st.animT = 0;
  st.stayT = 0;
  return st;
}

/**
 * Zero-delay death preemption resolver: selects the best matching death clip (`hitDmg`, `hitMelee`,
 * `hitShoot`, or `hit`) based on real-time pose — including mid-transition progress (`u < 0.5`).
 */
export function resolveCombatDeathClip(spec, st, isReady = () => true) {
  if (!spec) return null;
  const an = spec.anims || {};
  const ok = (k) => Boolean(k && isReady(k));
  const anim = st ? st.anim : 'idle';
  if (anim === 'dmg' || (st && st.dmgTriggered && st.trKey && st.trKey === spec.onDmg)) {
    return ok(an.hitDmg) ? an.hitDmg : null;
  }
  if (!an.hitShoot && !an.hitMelee) return ok(an.hit) ? an.hit : null;

  let curPose;
  if (st && st.trKey && st.trDur > 0) {
    curPose = (st.trT / st.trDur) < 0.5 ? st.trFromPose : st.trToPose;
  } else if (st && st.pose) {
    curPose = st.pose;
  } else {
    curPose = combatPoseOf(spec, anim);
  }

  let mode;
  if (curPose === 'melee' || anim === 'melee') mode = 'melee';
  else if (curPose === 'shoot' || anim === 'attack' || anim === 'moveShoot') mode = 'shoot';
  else mode = spec.carry || 'shoot';

  const order = mode === 'melee' ? [an.hitMelee, an.hit, an.hitShoot] : [an.hitShoot, an.hit, an.hitMelee];
  return order.find(ok) || null;
}
