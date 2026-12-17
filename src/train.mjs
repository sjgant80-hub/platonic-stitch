// train.mjs — the training loops. One function trains one encoder under one VIEW REGIME on one modality, from scratch:
//   image / text  ×  good (two observations of one scene) | bad (two corruptions of one observation) | prefix (prefix → continuation,
//   a JEPA with next-token's positives) | nt (a causal next-token model with a tied softmax head: the paper's LLM-objective baseline).
// Deterministic given its seed. The `be` backend supplies gemm (CPU here, WebGPU in the page) — the maths is identical.
import { mulberry32 } from './kernel.mjs';
import * as W from './world.mjs';
import * as N from './nn.mjs';
import * as J from './jepa.mjs';

export const SEQ = W.MAX_LEN;

// ---- evaluation sets: fixed per world seed, identical for every regime ----------------------------------------------
function evalSet(states, worldSeed, salt) {
  const rngI = mulberry32(worldSeed * 31 + salt * 7 + 1), rngT = mulberry32(worldSeed * 31 + salt * 7 + 2);
  const n = states.length, images = new Float32Array(n * W.IMG_DIM), caps = new Int32Array(n * SEQ);
  states.forEach((s, i) => { images.set(W.renderImage(s, rngI), i * W.IMG_DIM); caps.set(W.captionTokens(s, rngT), i * SEQ); });
  return { states: Int32Array.from(states), images, caps, n };
}
function makeWorld(worldSeed, nVal = 300, nTest = 300) {
  const sp = W.splitStates(worldSeed, nVal, nTest);
  return { worldSeed, split: sp, val: evalSet(sp.val, worldSeed, 1), test: evalSet(sp.test, worldSeed, 2) };
}

// ---- item sources ---------------------------------------------------------------------------------------------------
// A text source gives, per training item, a fresh caption (world: new phrasing each time; own data: a member of the item's group).
function worldTextSource(trainStates) { return { n: trainStates.length, caption: (i, rng) => W.captionTokens(trainStates[i], rng), distinct: false }; }
function groupsTextSource(groups) {
  return { n: groups.length, distinct: true, caption(i, rng, avoid) {
    const g = groups[i], pool = avoid && g.length > 1 ? g.filter((x) => x !== avoid) : g;
    return pool[Math.floor(rng() * pool.length)];
  } };
}

// ---- batch construction ---------------------------------------------------------------------------------------------
export function imageBatch(regime, states, B, rng) {
  const X = new Float32Array(2 * B * W.IMG_DIM);
  for (let b = 0; b < B; b++) {
    const s = states[Math.floor(rng() * states.length)];
    if (regime === 'good') { X.set(W.renderImage(s, rng), b * W.IMG_DIM); X.set(W.renderImage(s, rng), (B + b) * W.IMG_DIM); }
    else { const r = W.renderImage(s, rng); X.set(W.corruptImage(r, rng), b * W.IMG_DIM); X.set(W.corruptImage(r, rng), (B + b) * W.IMG_DIM); }
  }
  return X;
}
export function textBatch(regime, src, B, rng) {
  const X = new Int32Array(2 * B * SEQ);
  for (let b = 0; b < B; b++) {
    const i = Math.floor(rng() * src.n);
    let v1, v2;
    if (regime === 'good') { v1 = src.caption(i, rng); v2 = src.caption(i, rng, v1); }
    else if (regime === 'bad') { const c = src.caption(i, rng); v1 = W.maskedSpan(c, rng); v2 = W.maskedSpan(c, rng); }
    else { [v1, v2] = W.prefixContinuation(src.caption(i, rng), rng); }
    X.set(v1, b * SEQ); X.set(v2, (B + b) * SEQ);
  }
  return X;
}
// next-token batch: B captions × P random cut points → prefix inputs and the next token as target
export function ntBatch(src, B, P, rng) {
  const X = new Int32Array(B * P * SEQ), y = new Int32Array(B * P);
  for (let b = 0; b < B; b++) {
    const c = src.caption(Math.floor(rng() * src.n), rng), n = W.captionLength(c);
    for (let p = 0; p < P; p++) { const t = Math.floor(rng() * (n + 1)); X.set(W.prefixOf(c, t), (b * P + p) * SEQ); y[b * P + p] = t < n ? c[t] : W.EOS; }
  }
  return { X, y };
}

// ---- encoders -------------------------------------------------------------------------------------------------------
export function newEncoder(modality, regime, seed, vocab = W.V, cfg = {}) {
  const spec = modality === 'image' ? { kind: 'image', inDim: W.IMG_DIM, ...cfg } : { kind: 'text', vocab, seqLen: SEQ, ...cfg };
  const enc = N.makeEncoder(spec, seed);
  if (regime === 'nt') {   // tied softmax head: logits = (h · Wh + b) · Eᵀ
    const rng = mulberry32(seed * 3 + 11);
    enc.head = N.initLinear(rng, enc.spec.feat, enc.spec.embDim);
  }
  return enc;
}
async function embedFeatures(be, enc, set, modality) {
  const out = new Float32Array(set.n * enc.spec.feat), chunk = 256, inDim = modality === 'image' ? W.IMG_DIM : SEQ;
  for (let s = 0; s < set.n; s += chunk) {
    const m = Math.min(chunk, set.n - s), x = modality === 'image' ? set.images.subarray(s * inDim, (s + m) * inDim) : set.caps.subarray(s * inDim, (s + m) * inDim);
    const { h } = await N.encoderForward(be, enc, x, m, false);
    out.set(h, s * enc.spec.feat);
  }
  return out;
}

// One training run. cfg: { modality, regime, seed, steps, batch, lr, lambda, slices, evalAt:[steps], worldTrain (states) | textSource, evalSets:{val,test} }
// onCheckpoint(ck) receives { step, samples, items, observations, loss, val:Float32Array, test:Float32Array, feat }.
export async function trainRun(be, cfg, hooks = {}) {
  const c = { batch: 128, lr: 1e-3, lambda: 0.02, slices: 64, k: 32, ntPositions: 4, ...cfg };
  const rng = mulberry32(c.seed * 7919 + 13), enc = newEncoder(c.modality, c.regime, c.seed, c.vocab || W.V, c.encoderCfg || {});
  const params = N.encoderParams(enc), grid = J.epGrid(), checkpoints = [], B = c.batch, V = 2;
  const evalAt = new Set(c.evalAt || []);
  const text = c.modality === 'text' ? (c.textSource || worldTextSource(c.worldTrain)) : null;
  const obsPerItem = c.regime === 'good' ? 2 : 1;
  let lastLoss = 0;
  const snapshot = async (step) => {
    const val = await embedFeatures(be, enc, c.evalSets.val, c.modality), test = await embedFeatures(be, enc, c.evalSets.test, c.modality);
    const ck = { step, samples: step * B, observations: step * B * obsPerItem, loss: lastLoss, val, test, feat: enc.spec.feat };
    checkpoints.push(ck); if (hooks.onCheckpoint) await hooks.onCheckpoint(ck);
  };
  if (evalAt.has(0)) await snapshot(0);
  for (let step = 1; step <= c.steps; step++) {
    if (hooks.shouldStop && hooks.shouldStop()) break;
    N.zeroGrads(params);
    const lr = N.lrAt(step - 1, c.steps, c.lr);
    if (c.regime === 'nt') {
      const P = c.ntPositions, R = B * P, { X, y } = ntBatch(text, B, P, rng);
      const f = await N.encoderForward(be, enc, X, R, false), E = enc.emb;
      const u = await N.linearForward(be, enc.head, f.h, R);
      const logits = await be.gemm(u, E.E, R, E.d, E.V, false, true);
      const { loss, dlogits } = J.softmaxCE(logits, y, R, E.V);
      const du = await be.gemm(dlogits, E.E, R, E.V, E.d, false, false);
      const gE = await be.gemm(dlogits, u, E.V, R, E.d, true, false);
      for (let i = 0; i < gE.length; i++) E.gE[i] += gE[i];
      const dh = await N.linearBackward(be, enc.head, f.h, du, R, true);
      await N.encoderBackward(be, enc, X, f, null, dh, R);
      lastLoss = loss;
    } else {
      const X = c.modality === 'image' ? imageBatch(c.regime, c.worldTrain, B, rng) : textBatch(c.regime, text, B, rng);
      const f = await N.encoderForward(be, enc, X, V * B, true);
      const { loss, grad } = J.lejepa(f.z, B, V, enc.spec.k, { lambda: c.lambda, rng, slices: c.slices, grid });
      await N.encoderBackward(be, enc, X, f, grad, null, V * B);
      lastLoss = loss;
    }
    N.adamStep(params, step, { lr, wd: 0.05, clip: 1 });
    if (hooks.onStep) await hooks.onStep(step, lastLoss, lr);
    if (evalAt.has(step)) await snapshot(step);
  }
  return { enc, checkpoints };
}

// ---- save / load: an encoder as plain JSON (float32 weights as base64), so a trained model can be exported and used elsewhere ------
const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function bytesToB64(u8) {
  let out = '';
  for (let i = 0; i < u8.length; i += 3) {
    const a = u8[i], b = i + 1 < u8.length ? u8[i + 1] : 0, c = i + 2 < u8.length ? u8[i + 2] : 0, n = (a << 16) | (b << 8) | c;
    out += B64[(n >> 18) & 63] + B64[(n >> 12) & 63] + (i + 1 < u8.length ? B64[(n >> 6) & 63] : '=') + (i + 2 < u8.length ? B64[n & 63] : '=');
  }
  return out;
}
export function b64ToBytes(s) {
  const str = typeof s === 'string' ? s.replace(/=+$/, '') : '', out = new Uint8Array(Math.floor(str.length * 3 / 4));
  let o = 0, buf = 0, bits = 0;
  for (let i = 0; i < str.length; i++) {
    const v = B64.indexOf(str[i]); if (v < 0) return new Uint8Array(0);
    buf = (buf << 6) | v; bits += 6;
    if (bits >= 8) { bits -= 8; out[o++] = (buf >> bits) & 255; }
  }
  return out.subarray(0, o);
}
function f32ToB64(f) { return bytesToB64(new Uint8Array(f.buffer, f.byteOffset, f.byteLength)); }
export function b64ToF32(s) { const u = b64ToBytes(s), f = new Float32Array(u.length >> 2); new Uint8Array(f.buffer).set(u.subarray(0, f.length * 4)); return f; }
function encoderToJSON(enc, vocab) {
  return { format: 'platonic-stitch-encoder/1', spec: enc.spec, vocab: vocab || null, hasHead: !!enc.head, weights: N.encoderParams(enc).map((p) => f32ToB64(p.w)) };
}
export function encoderFromJSON(j) {
  if (!j || j.format !== 'platonic-stitch-encoder/1' || !j.spec || !Array.isArray(j.weights)) return null;
  const enc = N.makeEncoder(j.spec, 1);
  if (j.hasHead) enc.head = N.initLinear(mulberry32(1), enc.spec.feat, enc.spec.embDim);
  const ps = N.encoderParams(enc);
  if (ps.length !== j.weights.length) return null;
  for (let i = 0; i < ps.length; i++) { const w = b64ToF32(j.weights[i]); if (w.length !== ps[i].w.length) return null; ps[i].w.set(w); }
  return enc;
}

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const bytesToB64Safe = safe(bytesToB64);
const embedFeaturesSafe = safe(embedFeatures);
const encoderToJSONSafe = safe(encoderToJSON);
const evalSetSafe = safe(evalSet);
const f32ToB64Safe = safe(f32ToB64);
const groupsTextSourceSafe = safe(groupsTextSource);
const makeWorldSafe = safe(makeWorld);
const worldTextSourceSafe = safe(worldTextSource);
export { bytesToB64Safe as bytesToB64, embedFeaturesSafe as embedFeatures, encoderToJSONSafe as encoderToJSON, evalSetSafe as evalSet, f32ToB64Safe as f32ToB64, groupsTextSourceSafe as groupsTextSource, makeWorldSafe as makeWorld, worldTextSourceSafe as worldTextSource };
