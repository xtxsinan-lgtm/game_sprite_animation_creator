/**
 * Behavioral tests for `resources/runtime/sprite_state_machine.js`.
 * Compatible with BOTH Node.js (`node tests/test_runtime_js.mjs`) and
 * macOS JavaScriptCore (`jsc -m tests/test_runtime_js.mjs`).
 */
import {
  createAnimState,
  createCombatPoseFsmState,
  drawMorphTransition,
  drawSpriteFrame,
  pickStaticOrMoveFrame,
  resolveCombatDeathClip,
  resolveFacing6Sprite,
  resolveHexFacing6,
  rigidSelectPose,
  stepCombatPoseFsm,
  stepUnitAnimState,
  syncMorphTransitions,
} from '../skills/game-sprite-animation-creator/resources/runtime/sprite_state_machine.js';

const log = typeof console !== 'undefined' ? (...a) => console.log(...a) : (...a) => print(a.join(' '));
let pass = 0;
let fail = 0;
function check(cond, msg) {
  if (cond) { pass += 1; log(`[PASS] ${msg}`); }
  else { fail += 1; log(`[FAIL] ${msg}`); }
}

// 1) 4-state static lock (zero idle twitching)
{
  const times = [0, 0.2, 0.55, 1.3, 4.9];
  const idleF = new Set(times.map((t) => pickStaticOrMoveFrame({ frames: 4, fps: 4, timeSec: t }).frame));
  check(idleF.size === 1 && idleF.has(0), '4-state idle locks strictly to frame 0');
  const workF = times.every((t) => pickStaticOrMoveFrame({ working: true, frames: 4, fps: 5, timeSec: t }).frame === 0);
  check(workF, '4-state static work locks strictly to frame 0');
  const mvF = new Set(times.map((t) => pickStaticOrMoveFrame({ sliding: true, frames: 4, fps: 6, timeSec: t }).frame));
  check(mvF.size > 1, '4-state move cycles frames when sliding');
}

// 2) Rigid selection bounce continuity & smooth decay
{
  const p0 = rigidSelectPose(0);
  const pMid = rigidSelectPose(0.15);
  const pEnd = rigidSelectPose(1.6);
  check(p0.lift === 0 && pMid.lift > 3 && pEnd.lift < 0.01, 'rigidSelectPose rises cleanly and settles to 0');
  let maxStep = 0;
  for (let t = 0; t < 1.5; t += 1 / 120) {
    maxStep = Math.max(maxStep, Math.abs(rigidSelectPose(t + 1 / 120).lift - rigidSelectPose(t).lift));
  }
  check(maxStep < 1.0, `rigidSelectPose is smooth at 120Hz (max jump=${maxStep.toFixed(3)}px)`);
}

// 3) Full V3 8-clip state machine transitions
{
  const m = (frames, fps, loop = true) => ({ frames, fps, w: 200, h: 200, ref_w: 160, ref_h: 168, anchor_x: 0.5, anchor_y: 0.98, facing: 1, loop });
  const v3 = {
    idle: m(1, 1, false), ready: m(4, 8, true),
    ready_to_move: m(2, 8, false), move: m(4, 8, true), move_to_idle: m(2, 8, false),
    ready_to_work: m(2, 8, false), work: m(4, 8, true), work_to_idle: m(2, 8, false),
  };
  const sm = createAnimState();
  let t = 0;
  const step = (dt, opts) => { t += dt; return stepUnitAnimState(sm, { byAnim: v3, timeSec: t, ...opts }); };
  check(step(0, {}).anim === 'idle' && sm.frame === 0, 'V3 unselected stationary -> static idle S0');
  check(step(0.05, { isSel: true }).anim === 'ready', 'V3 selected -> ready loop');
  check(step(0.05, { sliding: true }).anim === 'ready_to_move', 'V3 move starts with ready_to_move');
  step(0.14, { sliding: true });
  check(step(0.14, { sliding: true }).anim === 'move', 'V3 ready_to_move advances into move');
  check(step(0.05, { sliding: false }).anim === 'move_to_idle', 'V3 stop triggers move_to_idle');
  step(0.14, { sliding: false });
  check(step(0.14, { sliding: false }).anim === 'idle', 'V3 move_to_idle returns to static idle S0');
  check(step(0.05, { working: true }).anim === 'ready_to_work', 'V3 work starts with ready_to_work');
  step(0.14, { working: true });
  check(step(0.14, { working: true }).anim === 'work', 'V3 ready_to_work advances into work');
  check(step(0.05, { working: false }).anim === 'work_to_idle', 'V3 work stop triggers work_to_idle');
  step(0.14, { working: false });
  check(step(0.14, { working: false }).anim === 'idle', 'V3 work_to_idle returns to idle S0');
}

// 4) Graceful fallback when transition clips are omitted
{
  const m = (frames, fps) => ({ frames, fps, w: 120, h: 120, anchor_x: 0.5, anchor_y: 0.98, facing: 1 });
  const lite = { idle: m(1, 1), ready: m(4, 8), move: m(4, 8), work: m(4, 6) };
  const sm = createAnimState();
  check(stepUnitAnimState(sm, { byAnim: lite, sliding: true, timeSec: 0.1 }).anim === 'move', 'fallback enters move without ready_to_move');
  check(stepUnitAnimState(sm, { byAnim: lite, sliding: false, timeSec: 0.2 }).anim === 'idle', 'fallback returns to idle without move_to_idle');
}

// 5) Pure presentation-layer morph snapshot diffing & scale-aligned drawing
{
  const host = {};
  const specs = {
    nomad_unpack: { frames: 12, w: 320, h: 200, fps: 12, cx: 0.5, cy: 0.5, ref_w_frac: 0.8 },
    nomad_pack:   { frames: 12, w: 320, h: 200, fps: 12, cx: 0.5, cy: 0.5, ref_w_frac: 0.8 },
  };
  const a1 = new Map([['10_5', { style: 'nomad' }]]);
  const b1 = new Map();
  syncMorphTransitions(host, a1, b1, specs, 0.0, 'game1');
  check(host._morphTransitions.length === 0, 'initial snapshot emits zero spurious morphs');
  const active = syncMorphTransitions(host, new Map(), new Map([['10_5', { style: 'nomad' }]]), specs, 0.5, 'game1');
  check(active.length === 1 && active[0].key === 'nomad_unpack', 'A->B snapshot diff triggers unpack morph');
  const calls = [];
  const fakeCtx = {
    save() {}, restore() {}, translate() {}, scale() {},
    drawImage(_img, sx, _sy, sw, sh, dx, dy, dw, dh) { calls.push({ sx, sw, sh, dx, dy, dw, dh }); },
  };
  drawMorphTransition(fakeCtx, {}, specs.nomad_unpack, 100, 100, 0.5, 160, { shadow: false });
  check(calls.length === 1 && calls[0].sx === 6 * 320 && Math.abs(calls[0].dw - 200) < 1e-6, 'drawMorphTransition aligns scale by 1/ref_w_frac');
  const pack = syncMorphTransitions(host, new Map([['10_5', { style: 'nomad' }]]), new Map(), specs, 2.0, 'game1');
  check(pack.length === 1 && pack[0].key === 'nomad_pack', 'B->A snapshot diff triggers pack morph');

  // drawSpriteFrame preserves ref_h scale even when padded canvas grows!
  const c2 = [];
  const ctx2 = { save() {}, restore() {}, translate() {}, scale() {}, drawImage(...a) { c2.push(a); } };
  const sz = drawSpriteFrame(ctx2, {}, { frames: 4, w: 280, h: 240, anchor_x: 0.5, anchor_y: 0.9, facing: 1 }, 2, 50, 80, {
    idleMeta: { w: 280, h: 240, ref_w: 160, ref_h: 200 },
    targetRefH: 100,
  });
  check(Math.abs(sz.px - 0.5) < 1e-6 && Math.abs(sz.H - 120) < 1e-6 && c2[0][1] === 560, 'drawSpriteFrame scales by ref_h rather than padded h');

  // drawSpriteFrame supports multi-row cols wrapping (>16383px WebP strips)
  const c3 = [];
  const ctx3 = { save() {}, restore() {}, translate() {}, scale() {}, drawImage(...a) { c3.push(a); } };
  drawSpriteFrame(ctx3, {}, { frames: 12, cols: 6, w: 100, h: 80, anchor_x: 0.5, anchor_y: 1.0, facing: 1 }, 8, 0, 0);
  check(c3[0][1] === 200 && c3[0][2] === 80, 'drawSpriteFrame maps frame 8 in cols=6 grid to (col=2, row=1)');
}

// 6) 6-direction hex facing Voronoi hysteresis & graceful 4-dir fallback
{
  const se = resolveHexFacing6(Math.cos(Math.PI / 6), Math.sin(Math.PI / 6));
  const sw = resolveHexFacing6(-Math.cos(Math.PI / 6), Math.sin(Math.PI / 6));
  const ne = resolveHexFacing6(Math.cos(Math.PI / 6), -Math.sin(Math.PI / 6));
  const nw = resolveHexFacing6(-Math.cos(Math.PI / 6), -Math.sin(Math.PI / 6));
  const s = resolveHexFacing6(0, 10, sw);
  const n = resolveHexFacing6(0, -10, se);
  check(se.facing6 === 'se' && sw.facing6 === 'sw' && ne.facing6 === 'ne' && nw.facing6 === 'nw', 'resolveHexFacing6 resolves all 4 diagonal hex sectors');
  check(s.facing6 === 's' && s.dir === -1 && n.facing6 === 'n' && n.dir === 1, 'resolveHexFacing6 resolves S/N cardinals while preserving prior horizontal dir');

  // Hysteresis at exact 60-deg Voronoi boundary (|dx|/dist = 0.50)
  const stayDiag = resolveHexFacing6(0.50, 0.866, se);
  const staySouth = resolveHexFacing6(0.50, 0.866, s);
  check(stayDiag.dirMode === 'diag' && staySouth.dirMode === 'south', 'resolveHexFacing6 0.45/0.55 hysteresis prevents chatter at 60-deg boundary');

  // Sprite routing: _south/_north force flipX=1; missing cardinal falls back to 4-dir
  const metaFull = {
    u: { idle: { facing: 1 } }, u_back: { idle: { facing: 1 } },
    u_south: { idle: { facing: 1 } }, u_north: { idle: { facing: 1 } },
  };
  const rS = resolveFacing6Sprite('u', s, metaFull);
  const rN = resolveFacing6Sprite('u', n, metaFull);
  check(rS.drawId === 'u_south' && rS.flipX === 1 && rS.isCardinal, 'resolveFacing6Sprite routes south with flipX=1');
  check(rN.drawId === 'u_north' && rN.flipX === 1 && rN.isCardinal, 'resolveFacing6Sprite routes north with flipX=1');
  const rWork = resolveFacing6Sprite('u', s, metaFull, { allowCardinal: false });
  check(rWork.drawId === 'u' && !rWork.isCardinal && rWork.flipX === -1, 'resolveFacing6Sprite falls back to front diagonal when allowCardinal=false');
  const meta4 = { u: { idle: { facing: 1 } }, u_back: { idle: { facing: 1 } } };
  const rFbN = resolveFacing6Sprite('u', n, meta4);
  check(rFbN.drawId === 'u_back' && !rFbN.isCardinal && rFbN.flipX === 1, 'resolveFacing6Sprite gracefully falls back to 4-dir _back when _north missing');
}

// 7) Pure-presentation Combat Pose-Anchor FSM (6 iron rules)
{
  const clips = {
    idle: { frames: 1, fps: 1, loop: true },
    move: { frames: 8, fps: 10, loop: true },
    shoot: { frames: 8, fps: 10, loop: true },
    clash: { frames: 8, fps: 10, loop: true },
    dmg: { frames: 1, fps: 1, loop: true },
    tr_shoot_to_melee: { frames: 8, fps: 16, loop: false },
    tr_melee_to_shoot: { frames: 8, fps: 16, loop: false },
    tr_to_dmg: { frames: 6, fps: 12, loop: false },
    hit_shoot: { frames: 12, fps: 20, loop: false },
    hit_melee: { frames: 12, fps: 20, loop: false },
  };
  const spec = {
    carry: 'shoot',
    poses: { idle: 'shoot', attack: 'shoot', moveShoot: 'shoot', melee: 'melee', dmg: 'dmg' },
    anims: { idle: 'idle', attack: 'shoot', melee: 'clash', dmg: 'dmg', hitShoot: 'hit_shoot', hitMelee: 'hit_melee' },
    transitions: { 'shoot->melee': 'tr_shoot_to_melee', 'melee->shoot': 'tr_melee_to_shoot' },
    onDmg: 'tr_to_dmg',
  };
  const getClip = (k) => clips[k] || null;
  const isReady = (k) => Boolean(clips[k]);

  // Rule 1 & Rule 3: mid-transition death pose split (u<0.5 vs u>=0.5) & reverse-clip turnaround
  const st = createCombatPoseFsmState(spec, 'attack');
  stepCombatPoseFsm(st, { spec, targetSlot: 'melee', dt: 0.05, getClip });
  check(st.trKey === 'tr_shoot_to_melee', 'Combat FSM starts shoot->melee transition immediately for urgent melee');
  stepCombatPoseFsm(st, { spec, targetSlot: 'melee', dt: 0.15, getClip }); // u = 0.15/0.5 = 0.30 (< 0.5)
  check(resolveCombatDeathClip(spec, st, isReady) === 'hit_shoot', 'Death at u=0.30 (<0.5) preempts with trFromPose hit_shoot');
  // Turnaround back to attack at u=0.30 (<0.75) -> hands off to dedicated reverse clip at (1-u)*revDur
  stepCombatPoseFsm(st, { spec, targetSlot: 'attack', dt: 0.05, getClip }); // u = 0.20/0.5 = 0.40 -> revT = 0.60*0.5 = 0.30
  check(st.trKey === 'tr_melee_to_shoot' && Math.abs(st.trT - 0.30) < 1e-6, 'Mid-transition turnaround switches to dedicated reverse clip at (1-u)*revDur');
  check(resolveCombatDeathClip(spec, st, isReady) === 'hit_shoot', 'Death at u=0.60 (>=0.5) on melee->shoot preempts with trToPose hit_shoot');

  // Rule 5: bypass clears transition cleanly
  stepCombatPoseFsm(st, { spec, targetSlot: 'melee', dt: 0.05, getClip, bypass: true });
  check(st.trKey === null && st.anim === 'melee' && st.pose === 'melee', 'Combat FSM bypass clears active transition with zero stale state');
  check(resolveCombatDeathClip(spec, st, isReady) === 'hit_melee', 'Death in melee steady state preempts with hit_melee');

  // Rule 4: one-shot dmg trigger & missing hitDmg returns null (no flash back to intact!)
  stepCombatPoseFsm(st, { spec, targetSlot: 'dmg', dt: 0.05, getClip, triggerDmg: true });
  check(st.dmgTriggered === true && st.trKey === 'tr_to_dmg', 'Combat FSM triggers one-shot onDmg transition');
  check(resolveCombatDeathClip(spec, st, isReady) === null, 'Missing hitDmg during dmg returns null instead of flashing intact death');
}

log(`=== Runtime JS tests: ${pass} passed, ${fail} failed ===`);
if (fail > 0) throw new Error('Runtime JS tests failed');
