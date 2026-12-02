/**
 * Behavioral tests for `resources/runtime/sprite_state_machine.js`.
 * Compatible with BOTH Node.js (`node tests/test_runtime_js.mjs`) and
 * macOS JavaScriptCore (`jsc -m tests/test_runtime_js.mjs`).
 */
import {
  createAnimState,
  drawMorphTransition,
  drawSpriteFrame,
  pickStaticOrMoveFrame,
  rigidSelectPose,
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
}

log(`=== Runtime JS tests: ${pass} passed, ${fail} failed ===`);
if (fail > 0) throw new Error('Runtime JS tests failed');
