import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32 } from '../src/kernel.mjs';
import * as W from '../src/world.mjs';
import * as N from '../src/nn.mjs';
import * as T from '../src/train.mjs';

const tiny = { hidden: 8, feat: 6, projHidden: 6, k: 4, embDim: 3 };
const world = T.makeWorld(7, 12, 14);

test('makeWorld / evalSet: fixed per seed, val and test disjoint and never in train, every eval caption names its own scene', () => {
  const w2 = T.makeWorld(7, 12, 14);
  assert.deepEqual(world.val.images, w2.val.images); assert.deepEqual(world.test.caps, w2.test.caps);
  assert.equal(world.val.n, 12); assert.equal(world.test.n, 14); assert.equal(world.val.images.length, 12 * 768); assert.equal(world.test.caps.length, 14 * T.SEQ);
  const tr = new Set(world.split.train), te = new Set(world.split.test), va = new Set(world.split.val);
  for (const s of te) { assert.ok(!tr.has(s)); assert.ok(!va.has(s)); } for (const s of va) assert.ok(!tr.has(s));
  for (let i = 0; i < world.test.n; i++) assert.equal(W.parseCaption(world.test.caps.subarray(i * T.SEQ, (i + 1) * T.SEQ)), world.test.states[i]);
  assert.notDeepEqual(T.makeWorld(8, 12, 14).test.caps, world.test.caps);
  assert.notDeepEqual(world.val.images, T.evalSet(Array.from(world.val.states), 7, 3).images);     // the salt gives fresh nuisance draws of the same states
  assert.deepEqual(world.val.states, Int32Array.from(world.split.val));
});

test('textBatch: good = two captions of ONE scene (different phrasing); view-major layout', () => {
  const src = T.worldTextSource(world.split.train), r = mulberry32(1), B = 20, X = T.textBatch('good', src, B, r);
  assert.equal(X.length, 2 * B * T.SEQ); let differ = 0;
  for (let b = 0; b < B; b++) {
    const v1 = X.subarray(b * T.SEQ, (b + 1) * T.SEQ), v2 = X.subarray((B + b) * T.SEQ, (B + b + 1) * T.SEQ);
    assert.equal(W.parseCaption(v1), W.parseCaption(v2)); assert.ok(world.split.train.includes(W.parseCaption(v1)));
    if (W.decodeTokens(v1) !== W.decodeTokens(v2)) differ++;
  }
  assert.ok(differ > B * 0.8, 'two captions usually differ in wording: ' + differ);
});

test('textBatch: bad = two maskings of ONE caption; prefix = a caption split in two', () => {
  const cap = W.captionTokens(5, mulberry32(2)), fixed = { n: 1, caption: () => cap }, r = mulberry32(3), B = 12;
  const bad = T.textBatch('bad', fixed, B, r), words = W.decodeTokens(cap).split(' ');
  for (let b = 0; b < B; b++) for (const row of [b, B + b]) { const view = W.decodeTokens(bad.subarray(row * T.SEQ, (row + 1) * T.SEQ)).split(' ').filter((w) => w !== '[M]'); for (const w of view) assert.ok(words.includes(w)); }
  const pre = T.textBatch('prefix', fixed, B, r);
  for (let b = 0; b < B; b++) assert.equal(`${W.decodeTokens(pre.subarray(b * T.SEQ, (b + 1) * T.SEQ))} ${W.decodeTokens(pre.subarray((B + b) * T.SEQ, (B + b + 1) * T.SEQ))}`, words.join(' '));
});

test('groupsTextSource: members of one group, a distinct second view when asked', () => {
  const g = [[Int32Array.from([5, 1]), Int32Array.from([6, 1]), Int32Array.from([7, 1])], [Int32Array.from([8, 1])]], src = T.groupsTextSource(g), r = mulberry32(4);
  assert.equal(src.n, 2); assert.equal(src.distinct, true);
  for (let i = 0; i < 50; i++) { const a = src.caption(0, r), b = src.caption(0, r, a); assert.ok(g[0].includes(a)); assert.ok(g[0].includes(b)); assert.notEqual(a, b); }
  const lone = src.caption(1, r, g[1][0]); assert.equal(lone, g[1][0]);
  assert.equal(T.worldTextSource([3, 4, 5]).n, 3); assert.equal(T.worldTextSource([3]).distinct, false);
});

test('imageBatch: good = two renders; bad = two corruptions of one render (closer to each other than to other items)', () => {
  const r = mulberry32(5), B = 10, good = T.imageBatch('good', world.split.train, B, r), bad = T.imageBatch('bad', world.split.train, B, r);
  assert.equal(good.length, 2 * B * 768); assert.equal(bad.length, 2 * B * 768);
  const dist = (X, i, j) => { let s = 0; for (let t = 0; t < 768; t++) s += (X[i * 768 + t] - X[j * 768 + t]) ** 2; return s; };
  let closer = 0; for (let b = 0; b < B; b++) if (dist(bad, b, B + b) < dist(bad, b, B + ((b + 1) % B))) closer++;
  assert.ok(closer >= 8, 'a render and its own corruption are the nearest pair: ' + closer);
  let any = false; for (let t = 0; t < 768; t++) if (good[t] !== good[B * 768 + t]) any = true; assert.ok(any);
});

test('ntBatch: prefix inputs with the next token as target, EOS at the end, padded layout', () => {
  const caps = [W.captionTokens(1, mulberry32(1))], src = { n: 1, caption: () => caps[0] }, r = mulberry32(6), B = 3, P = 4;
  const { X, y } = T.ntBatch(src, B, P, r), n = W.captionLength(caps[0]);
  assert.equal(X.length, B * P * T.SEQ); assert.equal(y.length, B * P);
  for (let i = 0; i < B * P; i++) {
    const row = X.subarray(i * T.SEQ, (i + 1) * T.SEQ); let t = 0; while (t < T.SEQ && row[t] !== W.PAD) t++;
    for (let j = 0; j < T.SEQ; j++) assert.equal(row[j], j < t ? caps[0][j] : W.PAD);
    assert.equal(y[i], t < n ? caps[0][t] : W.EOS); assert.ok(t <= n);
  }
  const ts = new Set(); for (let i = 0; i < B * P; i++) { let t = 0; while (t < T.SEQ && X[i * T.SEQ + t] !== W.PAD) t++; ts.add(t); } assert.ok(ts.size > 2);
});

test('encoders: text/image/nt layouts; embedFeatures shape and chunking independence', async () => {
  const e = T.newEncoder('text', 'good', 1, W.V, tiny), im = T.newEncoder('image', 'good', 1, W.V, tiny), nt = T.newEncoder('text', 'nt', 1, W.V, tiny);
  assert.equal(e.spec.kind, 'text'); assert.equal(e.spec.vocab, W.V); assert.equal(e.spec.seqLen, T.SEQ); assert.equal(im.spec.kind, 'image'); assert.equal(im.spec.inDim, 768);
  assert.equal(e.head, undefined); assert.equal(nt.head.nIn, 6); assert.equal(nt.head.nOut, 3);
  const ft = await T.embedFeatures(N.cpuBackend, e, world.test, 'text'), fi = await T.embedFeatures(N.cpuBackend, im, world.test, 'image');
  assert.equal(ft.length, 14 * 6); assert.equal(fi.length, 14 * 6);
  const big = T.makeWorld(7, 12, 300).test; const e2 = T.newEncoder('text', 'good', 1, W.V, tiny), full = await T.embedFeatures(N.cpuBackend, e2, big, 'text');
  const part = await T.embedFeatures(N.cpuBackend, e2, { n: 14, caps: big.caps.subarray(0, 14 * T.SEQ) }, 'text'); for (let i = 0; i < part.length; i++) assert.ok(Math.abs(part[i] - full[i]) < 1e-5);     // a 300-row set is embedded in 2 chunks
  assert.deepEqual(T.newEncoder('text', 'good', 1, 9, tiny).emb.E.length, 27);
});

test('trainRun: deterministic, resumable bookkeeping, checkpoints and sample counts for every regime', async () => {
  for (const [mod, reg] of [['image', 'good'], ['image', 'bad'], ['text', 'good'], ['text', 'bad'], ['text', 'prefix'], ['text', 'nt']]) {
    const cfg = { modality: mod, regime: reg, seed: 3, steps: 4, batch: 6, worldTrain: world.split.train, evalSets: world, evalAt: [0, 2, 4], encoderCfg: tiny, slices: 4 };
    const a = await T.trainRun(N.cpuBackend, cfg), b = await T.trainRun(N.cpuBackend, cfg);
    assert.deepEqual(a.checkpoints.map((c) => c.step), [0, 2, 4]); assert.deepEqual(a.checkpoints.map((c) => c.samples), [0, 12, 24]);
    assert.equal(a.checkpoints[2].observations, reg === 'good' ? 48 : 24);
    for (let i = 0; i < 3; i++) { assert.deepEqual(a.checkpoints[i].val, b.checkpoints[i].val); assert.deepEqual(a.checkpoints[i].test, b.checkpoints[i].test); assert.equal(a.checkpoints[i].val.length, 12 * 6); assert.equal(a.checkpoints[i].test.length, 14 * 6); }
    assert.ok(Number.isFinite(a.checkpoints[2].loss) && a.checkpoints[2].loss > 0);
    assert.notDeepEqual(a.checkpoints[0].test, a.checkpoints[2].test, 'training moved the features');
    const c = await T.trainRun(N.cpuBackend, { ...cfg, seed: 4 }); assert.notDeepEqual(a.checkpoints[2].test, c.checkpoints[2].test);
  }
});

test('trainRun: hooks (onStep, onCheckpoint, shouldStop), custom text source and vocabulary, and the loss really goes down', async () => {
  const steps = []; let cks = 0;
  const r = await T.trainRun(N.cpuBackend, { modality: 'text', regime: 'good', seed: 1, steps: 60, batch: 16, lr: 5e-3, worldTrain: world.split.train, evalSets: world, evalAt: [60], encoderCfg: tiny, slices: 8 },
    { onStep: (s, l) => { steps.push(l); }, onCheckpoint: () => { cks++; } });
  assert.equal(steps.length, 60); assert.equal(cks, 1);
  const first = steps.slice(0, 5).reduce((a, b) => a + b) / 5, last = steps.slice(-5).reduce((a, b) => a + b) / 5; assert.ok(last < first, `loss ${first} → ${last}`);
  let n = 0; const s = await T.trainRun(N.cpuBackend, { modality: 'text', regime: 'bad', seed: 1, steps: 50, batch: 4, worldTrain: world.split.train, evalSets: world, evalAt: [], encoderCfg: tiny }, { shouldStop: () => ++n > 7 });
  assert.equal(s.checkpoints.length, 0);
  const groups = [[W.encodeText('red cup', ['[PAD]', '[EOS]', '[M]', 'red', 'cup', 'mug']), W.encodeText('red mug', ['[PAD]', '[EOS]', '[M]', 'red', 'cup', 'mug'])]];
  const own = await T.trainRun(N.cpuBackend, { modality: 'text', regime: 'good', seed: 1, steps: 3, batch: 4, textSource: T.groupsTextSource(groups), vocab: 6, evalSets: world, evalAt: [3], encoderCfg: tiny, slices: 4 });
  assert.equal(own.enc.spec.vocab, 6); assert.equal(own.checkpoints.length, 1);
  const nt = await T.trainRun(N.cpuBackend, { modality: 'text', regime: 'nt', seed: 1, steps: 40, batch: 16, lr: 5e-3, worldTrain: world.split.train, evalSets: world, evalAt: [40], encoderCfg: tiny });
  assert.ok(nt.checkpoints[0].loss < Math.log(W.V), 'next-token loss falls below the uniform baseline ' + nt.checkpoints[0].loss);
});

test('base64 and encoder JSON: exact round trips, and a saved model embeds identically after loading', async () => {
  const enc = (await T.trainRun(N.cpuBackend, { modality: 'text', regime: 'good', seed: 2, steps: 3, batch: 4, worldTrain: world.split.train, evalSets: world, evalAt: [], encoderCfg: tiny, slices: 4 })).enc;
  for (const s of ['', 'a', 'ab', 'abc', 'abcd', 'hello world!']) { const u = new TextEncoder().encode(s); assert.equal(T.bytesToB64(u), Buffer.from(u).toString('base64')); assert.deepEqual(Array.from(T.b64ToBytes(T.bytesToB64(u))), Array.from(u)); }
  const f = Float32Array.from([1.5, -2.25, 3.14159, 0]); assert.deepEqual(Array.from(T.b64ToF32(T.f32ToB64(f))), Array.from(f));
  assert.equal(T.b64ToBytes('@@@@').length, 0); assert.equal(T.b64ToBytes(5).length, 0);
  const j = JSON.parse(JSON.stringify(T.encoderToJSON(enc, ['[PAD]', 'x']))), back = T.encoderFromJSON(j);
  assert.equal(j.format, 'platonic-stitch-encoder/1'); assert.deepEqual(j.vocab, ['[PAD]', 'x']); assert.equal(j.weights.length, N.encoderParams(enc).length);
  const a = await T.embedFeatures(N.cpuBackend, enc, world.test, 'text'), b = await T.embedFeatures(N.cpuBackend, back, world.test, 'text'); assert.deepEqual(a, b);
  const nt = (await T.trainRun(N.cpuBackend, { modality: 'text', regime: 'nt', seed: 2, steps: 2, batch: 4, worldTrain: world.split.train, evalSets: world, evalAt: [], encoderCfg: tiny })).enc, ntBack = T.encoderFromJSON(T.encoderToJSON(nt));
  assert.ok(ntBack.head); assert.deepEqual(ntBack.head.W, nt.head.W);
  assert.equal(T.encoderFromJSON(null), null); assert.equal(T.encoderFromJSON({ format: 'x' }), null); assert.equal(T.encoderFromJSON({ ...j, weights: j.weights.slice(1) }), null); assert.equal(T.encoderFromJSON({ ...j, weights: j.weights.map(() => 'AAAA') }), null);
});

test('batches: good image views are two RENDERS (different backgrounds); bad ones are corruptions of ONE render (same background); a group of two gives the other member', () => {
  const r = mulberry32(21), B = 40, good = T.imageBatch('good', world.split.train, B, r), bad = T.imageBatch('bad', world.split.train, B, r);
  const median = (X, row) => Array.from(X.subarray(row * 768, (row + 1) * 768)).sort((p, q) => p - q)[384];
  const gap = (X) => { let s = 0; for (let b = 0; b < B; b++) s += Math.abs(median(X, b) - median(X, B + b)); return s / B; };
  assert.ok(gap(bad) < 0.03, 'two corruptions of one render share its background: ' + gap(bad)); assert.ok(gap(good) > 0.06, 'two renders draw their own backgrounds: ' + gap(good));
  const a = Int32Array.from([5, 1]), b = Int32Array.from([6, 1]), src = T.groupsTextSource([[a, b]]), rr = mulberry32(2);
  for (let i = 0; i < 20; i++) { assert.equal(src.caption(0, rr, a), b); assert.equal(src.caption(0, rr, b), a); }
});

test('embedFeatures: every row of a multi-chunk set equals the same row embedded on its own', async () => {
  const big = T.makeWorld(7, 12, 300).test, e = T.newEncoder('text', 'good', 1, W.V, tiny), full = await T.embedFeatures(N.cpuBackend, e, big, 'text');
  for (const i of [0, 255, 256, 299]) { const one = await T.embedFeatures(N.cpuBackend, e, { n: 1, caps: big.caps.subarray(i * T.SEQ, (i + 1) * T.SEQ) }, 'text'); for (let j = 0; j < 6; j++) assert.ok(Math.abs(one[j] - full[i * 6 + j]) < 1e-5, `row ${i}`); }
  const im = T.newEncoder('image', 'good', 1, W.V, tiny), bigI = T.makeWorld(7, 12, 260).test, fi = await T.embedFeatures(N.cpuBackend, im, bigI, 'image');
  const last = await T.embedFeatures(N.cpuBackend, im, { n: 1, images: bigI.images.subarray(259 * 768, 260 * 768) }, 'image'); for (let j = 0; j < 6; j++) assert.ok(Math.abs(last[j] - fi[259 * 6 + j]) < 1e-5);
});

test('trainRun reports the scheduled learning rate each step; encoderFromJSON refuses each defect on its own', async () => {
  const lrs = []; await T.trainRun(N.cpuBackend, { modality: 'text', regime: 'good', seed: 1, steps: 5, batch: 4, lr: 0.01, worldTrain: world.split.train, evalSets: world, evalAt: [], encoderCfg: tiny, slices: 4 }, { onStep: (s, l, lr) => lrs.push(lr) });
  assert.deepEqual(lrs, [0, 1, 2, 3, 4].map((s) => N.lrAt(s, 5, 0.01)));
  const enc = T.newEncoder('text', 'good', 1, 9, tiny), j = JSON.parse(JSON.stringify(T.encoderToJSON(enc, null)));
  assert.ok(T.encoderFromJSON(j)); assert.equal(T.encoderFromJSON({ ...j, spec: null }), null); assert.equal(T.encoderFromJSON({ ...j, weights: 'x' }), null); assert.equal(T.encoderFromJSON({ ...j, format: 'nope' }), null);
  const { spec, ...noSpec } = j; assert.equal(T.encoderFromJSON(noSpec), null);
  assert.equal(T.encoderFromJSON({ spec: j.spec, weights: j.weights }), null);
});

test('ntBatch is consistent for every batch size (the last row is filled, nothing spills)', () => {
  const cap = W.captionTokens(1, mulberry32(1)), src = { n: 1, caption: () => cap };
  for (const [B, P] of [[1, 1], [1, 3], [5, 2]]) { const { X, y } = T.ntBatch(src, B, P, mulberry32(B * 10 + P)); assert.equal(X.length, B * P * T.SEQ); assert.equal(y.length, B * P); assert.ok(y.every((t) => t !== W.PAD)); }
});

test('ntBatch can ask for every position, including the end-of-caption token and the last real word', () => {
  const cap = W.captionTokens(1, mulberry32(1)), n = W.captionLength(cap), src = { n: 1, caption: () => cap };
  const hi = T.ntBatch(src, 1, 1, () => 0.999); assert.equal(hi.y[0], W.EOS); assert.deepEqual(Array.from(hi.X.slice(0, n)), Array.from(cap.slice(0, n)));       // t = n: the whole caption is the prefix, EOS is the target
  const lo = T.ntBatch(src, 1, 1, () => 0); assert.equal(lo.y[0], cap[0]); assert.ok(lo.X.every((v) => v === 0));                                                  // t = 0: empty prefix, first word is the target
  const seen = new Set(); for (let s = 1; s < 80; s++) seen.add(T.ntBatch(src, 1, 1, mulberry32(s)).y[0]); assert.ok(seen.has(W.EOS) && seen.has(cap[n - 1]) && seen.has(cap[0]));
});

const toxic = (fatal) => new Proxy({}, { get() { throw Object.assign(new Error('boom'), { fatal }); } });
test('the exported edge: a malformed argument gives null, never an exception', async () => {
  assert.equal(T.evalSet(null, 1, 2), null);
  assert.equal(T.makeWorld(1n), null);
  assert.equal(T.bytesToB64(null), null);
  assert.equal(T.f32ToB64(null), null);
  assert.equal(T.encoderToJSON(null, null), null);
  assert.equal(T.worldTextSource(null), null);
  assert.equal(T.groupsTextSource(null), null);
  assert.equal(await T.embedFeatures(null, null, null, 'image'), null);
});
test('the exported edge: an error marked fatal still propagates, sync and async', async () => {
  assert.throws(() => T.evalSet(toxic(true), 1, 2), /boom/);
  await assert.rejects(T.embedFeatures(toxic(true), toxic(true), toxic(true), 'image'), /boom/);
  assert.equal(T.evalSet(toxic(false), 1, 2), null);
});
