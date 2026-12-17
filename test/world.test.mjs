import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32 } from '../src/kernel.mjs';
import * as W from '../src/world.mjs';

const rng = (s) => mulberry32(s);

test('state space: size, encode/decode round trip for every state, garbage-safe', () => {
  assert.equal(W.N_STATES, 1800); assert.equal(W.N_TYPES, 30);
  for (let s = 0; s < W.N_STATES; s++) {
    const d = W.decodeState(s);
    assert.equal(W.stateOf(d.orient, d.a.shape * 5 + d.a.colour, d.b.shape * 5 + d.b.colour), s);
    assert.ok(d.orient === 0 || d.orient === 1);
    assert.ok(d.a.shape < 6 && d.a.colour < 5 && d.b.shape < 6 && d.b.colour < 5);
  }
  assert.deepEqual(W.attributes(0), [0, 0, 0, 0, 0]);
  assert.deepEqual(W.attributes(W.N_STATES - 1), [1, 5, 4, 5, 4]);
  assert.deepEqual(W.decodeState(-1), W.decodeState(0)); assert.deepEqual(W.decodeState(1e9), W.decodeState(0)); assert.deepEqual(W.decodeState('x'), W.decodeState(0)); assert.deepEqual(W.decodeState(2.5), W.decodeState(0));
  assert.equal(W.decodeState(W.N_STATES - 1).orient, 1); assert.equal(W.decodeState(W.N_STATES).orient, 0);
});

test('splitStates: disjoint, complete, deterministic, seed-dependent, sizes honoured', () => {
  const a = W.splitStates(5), b = W.splitStates(5), c = W.splitStates(6);
  assert.deepEqual(a, b); assert.notDeepEqual(a.test, c.test);
  assert.equal(a.test.length, 300); assert.equal(a.val.length, 300); assert.equal(a.train.length, 1200);
  const all = [...a.test, ...a.val, ...a.train]; assert.equal(new Set(all).size, W.N_STATES);
  const d = W.splitStates(5, 10, 20); assert.equal(d.val.length, 10); assert.equal(d.test.length, 20); assert.equal(d.train.length, W.N_STATES - 30);
  assert.deepEqual(d.test, a.test.slice(0, 20));                 // test is always the head of the same shuffle
  assert.deepEqual(d.val, a.test.slice(20, 30));                 // val follows test in the same shuffle
});

test('renderImage: right size and range, deterministic, nuisance differs between renders, noise is bounded', () => {
  const a = W.renderImage(123, rng(1)), a2 = W.renderImage(123, rng(1)), b = W.renderImage(123, rng(2));
  assert.equal(a.length, 768); assert.deepEqual(a, a2); assert.notDeepEqual(a, b);
  for (const v of a) assert.ok(v >= 0 && v <= 1);
  let diff = 0; for (let i = 0; i < 768; i++) diff += Math.abs(a[i] - b[i]); assert.ok(diff / 768 < 0.25, 'two renders of one state are similar scenes');
});

test('renderImage: the scene is really in the picture — object colours sit at their positions and orientation moves them', () => {
  const colourEnergy = (px, cx, cy, ch) => { let s = 0, n = 0; for (let y = cy - 2; y <= cy + 2; y++) for (let x = cx - 2; x <= cx + 2; x++) { s += px[(y * 16 + x) * 3 + ch]; n++; } return s / n; };
  // state: horizontal, first = circle/red (type 0*5+0), second = circle/blue (0*5+2)
  const sH = W.stateOf(0, 0, 2); let redLeft = 0, blueRight = 0, N = 60;
  for (let i = 0; i < N; i++) { const px = W.renderImage(sH, rng(100 + i)); if (colourEnergy(px, 4, 8, 0) > colourEnergy(px, 4, 8, 2) + 0.15) redLeft++; if (colourEnergy(px, 11, 8, 2) > colourEnergy(px, 11, 8, 0) + 0.15) blueRight++; }
  assert.ok(redLeft > N * 0.9 && blueRight > N * 0.9, `${redLeft} ${blueRight}`);
  const sV = W.stateOf(1, 0, 2); let redTop = 0, blueBottom = 0;
  for (let i = 0; i < N; i++) { const px = W.renderImage(sV, rng(300 + i)); if (colourEnergy(px, 8, 4, 0) > colourEnergy(px, 8, 4, 2) + 0.15) redTop++; if (colourEnergy(px, 8, 11, 2) > colourEnergy(px, 8, 11, 0) + 0.15) blueBottom++; }
  assert.ok(redTop > N * 0.9 && blueBottom > N * 0.9, `${redTop} ${blueBottom}`);
});

test('renderImage: all six shapes cover different pixel sets', () => {
  const masks = [];
  for (let sh = 0; sh < 6; sh++) {
    const px = W.renderImage(W.stateOf(0, sh * 5, sh * 5), rng(7)); let m = 0; for (let i = 0; i < 768; i += 3) if (px[i] > 0.7 && px[i + 1] < 0.5) m++;
    masks.push(m); assert.ok(m > 4, 'shape ' + sh + ' visible: ' + m);
  }
  assert.ok(new Set(masks).size >= 4, 'areas differ across shapes: ' + masks);
});

test('corruptImage: same size, range, deterministic, changes the image, shares the render (high similarity), garbage-safe', () => {
  const px = W.renderImage(55, rng(1)), c = W.corruptImage(px, rng(2)), c2 = W.corruptImage(px, rng(2)), d = W.corruptImage(px, rng(3));
  assert.equal(c.length, 768); assert.deepEqual(c, c2); assert.notDeepEqual(c, d); assert.notDeepEqual(c, px);
  for (const v of c) assert.ok(v >= 0 && v <= 1);
  let dist = 0, other = 0; const q = W.renderImage(1500, rng(9));
  for (let i = 0; i < 768; i++) { dist += (c[i] - px[i]) ** 2; other += (q[i] - px[i]) ** 2; }
  assert.ok(dist < other, 'a corruption of a render is closer to it than a different scene is');
  assert.equal(W.corruptImage(null, rng(1)).length, 768); assert.equal(W.corruptImage(new Float32Array(5), rng(1)).length, 768);
  let nonzero = 0; for (const v of W.corruptImage(null, rng(1))) if (v !== 0) nonzero++; assert.equal(nonzero, 0);
});

test('captions: shape, vocabulary, EOS/PAD layout, and EVERY caption parses back to its own state (all 1800 × 4 draws)', () => {
  const r = rng(11);
  for (let s = 0; s < W.N_STATES; s++) for (let t = 0; t < 4; t++) {
    const ids = W.captionTokens(s, r);
    assert.equal(ids.length, W.MAX_LEN);
    const n = W.captionLength(ids); assert.ok(n >= 7 && n <= 16);
    assert.equal(ids[n], W.EOS); for (let i = n + 1; i < W.MAX_LEN; i++) assert.equal(ids[i], W.PAD);
    for (const id of ids) assert.ok(id >= 0 && id < W.V);
    assert.equal(W.parseCaption(ids), s, W.decodeTokens(ids));
  }
});

test('captions: many phrasings per state (the nuisance is real) and different states differ', () => {
  const r = rng(3), seen = new Set();
  for (let i = 0; i < 300; i++) seen.add(W.decodeTokens(W.captionTokens(77, r)));
  assert.ok(seen.size > 100, 'distinct phrasings of one state: ' + seen.size);
  const a = W.decodeTokens(W.captionTokens(1, rng(1))), b = W.decodeTokens(W.captionTokens(1799, rng(1)));
  assert.notEqual(a, b);
  const orders = new Set(); for (let i = 0; i < 200; i++) { const d = W.decodeTokens(W.captionTokens(W.stateOf(0, 0, 7), r)); orders.add(d.indexOf('right') >= 0 ? 'R' : 'L'); } assert.equal(orders.size, 2, 'both clause orders occur');
});

test('decodeTokens / captionLength / parseCaption: exact and garbage-safe', () => {
  assert.equal(W.decodeTokens(Int32Array.from([3, W.PAD, W.EOS, 3])), W.VOCAB[3]);
  assert.equal(W.decodeTokens(Int32Array.from([W.EOS, 3])), '');
  assert.equal(W.decodeTokens(Int32Array.from([9999, 3])), W.VOCAB[3]);
  assert.equal(W.decodeTokens(null), ''); assert.equal(W.decodeTokens(5), '');
  assert.equal(W.captionLength(Int32Array.from([5, 6, W.EOS, 0])), 2); assert.equal(W.captionLength(Int32Array.from([5, 6, 7])), 3); assert.equal(W.captionLength(Int32Array.from([5, W.PAD, 7])), 1);
  assert.equal(W.parseCaption(Int32Array.from([W.EOS])), -1); assert.equal(W.parseCaption(null), -1);
  assert.equal(W.parseCaption(Int32Array.from([3, 4, 5, W.EOS])), -1);
  assert.equal(W.VOCAB[0], '[PAD]'); assert.equal(W.VOCAB[1], '[EOS]'); assert.equal(W.VOCAB[2], '[M]'); assert.equal(W.V, W.VOCAB.length); assert.equal(new Set(W.VOCAB).size, W.V);
});

test('maskedSpan: a contiguous span of ONE caption, ≈15 % masked, ends with EOS, deterministic', () => {
  const r = rng(5); let masked = 0, kept = 0;
  for (let i = 0; i < 500; i++) {
    const c = W.captionTokens(Math.floor(r() * 1800), r), m = W.maskedSpan(c, r), n = W.captionLength(c), ml = W.captionLength(m);
    assert.ok(ml >= Math.min(6, n) && ml <= n); assert.equal(m[ml], W.EOS);
    for (let j = ml + 1; j < W.MAX_LEN; j++) assert.equal(m[j], W.PAD);
    // the unmasked tokens are a contiguous slice of the caption (match at some offset)
    let ok = false; for (let off = 0; off + ml <= n && !ok; off++) { ok = true; for (let j = 0; j < ml; j++) if (m[j] !== W.MASK && m[j] !== c[off + j]) { ok = false; break; } }
    assert.ok(ok, 'span of the same caption');
    for (let j = 0; j < ml; j++) { if (m[j] === W.MASK) masked++; kept++; }
  }
  assert.ok(masked / kept > 0.1 && masked / kept < 0.2, 'mask rate ' + masked / kept);
  const c = W.captionTokens(5, rng(1)); assert.deepEqual(W.maskedSpan(c, rng(2)), W.maskedSpan(c, rng(2)));
  const short = Int32Array.from([5, W.EOS, 0, 0]); assert.equal(W.maskedSpan(short, rng(1))[1], W.EOS);
  const empty = new Int32Array(W.MAX_LEN); empty[0] = W.EOS; assert.equal(W.maskedSpan(empty, rng(1))[0], W.EOS);
});

test('two maskings of one caption share its phrasing; two captions of one state usually do not', () => {
  const r = rng(8); let shareMask = 0, shareCaps = 0, N = 300;
  const words = (ids) => new Set(W.decodeTokens(ids).split(' ').filter((w) => w !== '[M]'));
  const jac = (a, b) => { let i = 0; for (const x of a) if (b.has(x)) i++; return i / (a.size + b.size - i); };
  for (let i = 0; i < N; i++) {
    const s = Math.floor(r() * 1800), c1 = W.captionTokens(s, r), c2 = W.captionTokens(s, r);
    shareMask += jac(words(W.maskedSpan(c1, r)), words(W.maskedSpan(c1, r))); shareCaps += jac(words(c1), words(c2));
  }
  assert.ok(shareMask / N > shareCaps / N + 0.1, `masked views keep the phrasing (${(shareMask / N).toFixed(2)}) far more than caption views (${(shareCaps / N).toFixed(2)})`);
});

test('prefixContinuation: prefix + continuation = the caption; prefixOf pads', () => {
  const r = rng(9);
  for (let i = 0; i < 300; i++) {
    const c = W.captionTokens(Math.floor(r() * 1800), r), [a, b] = W.prefixContinuation(c, r);
    assert.equal(a.length, W.MAX_LEN); assert.equal(b.length, W.MAX_LEN);
    assert.equal(`${W.decodeTokens(a)} ${W.decodeTokens(b)}`, W.decodeTokens(c));
    assert.ok(W.captionLength(a) >= 1 && W.captionLength(b) >= 1);
  }
  const c = Int32Array.from([5, 6, 7, 8, W.EOS, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const p = W.prefixOf(c, 2); assert.deepEqual(Array.from(p.slice(0, 4)), [5, 6, 0, 0]); assert.equal(W.prefixOf(c, 0)[0], 0); assert.equal(W.prefixOf(c, 99).length, W.MAX_LEN);
  assert.equal(W.prefixOf(c, 5)[4], W.EOS);
});

test('own-data text: tokenise, vocabulary by frequency, encode with [M] for unknowns', () => {
  assert.deepEqual(W.tokenizeWords("Hello, World! It's 3 o'clock"), ['hello', 'world', "it's", '3', "o'clock"]);
  assert.deepEqual(W.tokenizeWords(5), []); assert.deepEqual(W.tokenizeWords(''), []);
  const v = W.buildVocab(['a b a', 'a c', 'b'], 400);
  assert.deepEqual(v.slice(0, 3), ['[PAD]', '[EOS]', '[M]']); assert.deepEqual(v.slice(3), ['a', 'b', 'c']);
  assert.deepEqual(W.buildVocab(['a b a', 'a c', 'b'], 2).slice(3), ['a', 'b']);
  assert.deepEqual(W.buildVocab(null), ['[PAD]', '[EOS]', '[M]']);
  const e = W.encodeText('a z b', v, 6); assert.deepEqual(Array.from(e), [3, W.MASK, 4, W.EOS, 0, 0]);
  const long = W.encodeText('a a a a a a a a', v, 4); assert.deepEqual(Array.from(long), [3, 3, 3, W.EOS]);
  assert.equal(W.encodeText('a', null, 3)[0], W.MASK); assert.equal(W.encodeText(5, v, 3)[0], W.EOS);
});

test('NEVER THROWS on hostile input', () => {
  const bad = [null, undefined, NaN, 'x', {}, [], -1, 1e9, () => {}, 10n, [[]], new Float32Array(3)];
  for (const f of ['decodeState', 'attributes']) for (const b of bad) assert.doesNotThrow(() => { try { W[f](b); } catch (e) { if (e instanceof TypeError && typeof b === 'bigint') return; throw e; } });
  for (const b of bad) { assert.doesNotThrow(() => W.decodeTokens(b)); assert.doesNotThrow(() => W.parseCaption(b)); assert.doesNotThrow(() => W.tokenizeWords(b)); assert.doesNotThrow(() => W.buildVocab(b)); assert.doesNotThrow(() => W.encodeText(b, b)); assert.doesNotThrow(() => W.corruptImage(b, rng(1))); }
});

// ---- boundary tests: each comparison in the world generator is pinned from both sides ---------------------------------------
test('shapeContains: every shape predicate is exact on and just outside its boundary', () => {
  const E = 1e-6, r = 4, C = W.shapeContains;
  // circle: dx² + dy² ≤ r²
  assert.ok(C(0, 4, 0, r) && C(0, 0, -4, r) && C(0, 3, 0, r)); assert.ok(!C(0, 4 + E, 0, r) && !C(0, 0, 4 + E, r) && !C(0, 3, 3, r));
  // square: |dx| ≤ 0.85 r and |dy| ≤ 0.85 r (both clauses needed)
  assert.ok(C(1, 3.4, 3.4, r) && C(1, -3.4, 0, r) && C(1, 0, -3.4, r)); assert.ok(!C(1, 3.4 + E, 0, r) && !C(1, 0, 3.4 + E, r) && !C(1, 3.4 + E, 3.4 + E, r));
  // triangle (apex up): −r ≤ dy ≤ r and |dx| ≤ (dy + r)/2
  assert.ok(C(2, 0, -4, r) && C(2, 0, 4, r) && C(2, 4, 4, r) && C(2, 2, 0, r) && C(2, 0.5, -3, r)); assert.ok(!C(2, 0, -4 - E, r) && !C(2, 0, 4 + E, r) && !C(2, 2 + E, 0, r) && !C(2, 0.5 + E, -3, r) && !C(2, 1, -4, r));
  // cross: a vertical bar |dx| ≤ 0.3 r with |dy| ≤ r, or a horizontal bar |dy| ≤ 0.3 r with |dx| ≤ r
  assert.ok(C(3, 1.2, 4, r) && C(3, 0, -4, r) && C(3, 4, 1.2, r) && C(3, -4, 0, r) && C(3, 1.2, 0, r)); assert.ok(!C(3, 1.2 + E, 4, r) && !C(3, 0, 4 + E, r) && !C(3, 4 + E, 1.2, r) && !C(3, 4, 1.2 + E, r) && !C(3, 2, 2, r));
  // diamond: |dx| + |dy| ≤ 1.1 r
  assert.ok(C(4, 4.4, 0, r) && C(4, 2.2, 2.2, r) && C(4, 0, -4.4, r)); assert.ok(!C(4, 4.4 + E, 0, r) && !C(4, 2.2 + E, 2.2, r));
  // ring: 0.55 r ≤ √(dx² + dy²) ≤ r
  assert.ok(C(5, 4, 0, r) && C(5, 2.2, 0, r) && C(5, 0, 3, r)); assert.ok(!C(5, 4 + E, 0, r) && !C(5, 2.2 - E, 0, r) && !C(5, 0, 0, r));
  assert.ok(C(99, 4, 0, r), 'unknown shape ids fall through to the ring');
});

test('renderImage: exact colours where the objects are, background elsewhere, noise bounded (constant rng pins every draw)', () => {
  const half = () => 0.5, px = W.renderImage(W.stateOf(0, 0, 4), half), noise = (px) => px;
  void noise;
  // rng = 0.5 → bg 0.2, shift 0, r = 3.65, hue offset 0; gauss(0.5,0.5) = −1.17741·0.02 noise on every channel
  const bg = 0.2 - 0.02 * Math.sqrt(-2 * Math.log(0.5)), at = (x, y, c) => px[(y * 16 + x) * 3 + c];
  for (const c of [0, 1, 2]) { near(at(0, 0, c), bg); near(at(15, 15, c), bg); near(at(8, 0, c), bg); }
  const red = [1, 0.1, 0.1], purple = [0.7, 0.1, 0.85];   // first object: circle/red at (4,8); second: circle/purple at (11,8)
  for (const c of [0, 1, 2]) { near(at(4, 8, c), Math.min(1, Math.max(0, red[c] - 0.0235482))); near(at(11, 8, c), Math.min(1, Math.max(0, purple[c] - 0.0235482))); }
  near(at(4, 8 + 3, 0), Math.min(1, red[0] - 0.0235482)); near(at(4, 8 + 4, 0), bg);                      // r = 3.65: dy = 3 inside, dy = 4 outside
  assert.ok(px.every((v) => v >= 0 && v <= 1));
});
function near(a, b, tol = 1e-5) { assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b}`); }

test('corruptImage: exact shift semantics at every edge, cutout only when rng() < 0.5 (constant rngs pin each branch)', () => {
  const px = Float32Array.from({ length: 768 }, (_, i) => ((i * 37) % 251) / 251 * 0.8 + 0.1), mean = px.reduce((a, v) => a + v, 0) / 768;
  const seq = (vals, rest = 0.5) => { let i = 0; return () => (i < vals.length ? vals[i++] : rest); };
  const noise = -0.02 * Math.sqrt(-2 * Math.log(0.5)), cl = (v) => Math.min(1, Math.max(0, v + noise));
  const check = (dx, dy, out, cut) => {
    for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) for (let c = 0; c < 3; c++) {
      const sx = x - dx, sy = y - dy; let want = sx >= 0 && sx < 16 && sy >= 0 && sy < 16 ? px[(sy * 16 + sx) * 3 + c] : mean;
      if (cut && x >= cut[0] && x < cut[0] + 5 && y >= cut[1] && y < cut[1] + 5) want = mean;
      near(out[(y * 16 + x) * 3 + c], cl(want), 1e-5);
    }
  };
  check(2, 2, W.corruptImage(px, seq([0.99, 0.99, 0.9])), null);        // dx = dy = +2, no cutout (0.9 ≥ 0.5)
  check(-2, -2, W.corruptImage(px, seq([0, 0, 0.9])), null);              // dx = dy = −2
  check(0, 0, W.corruptImage(px, seq([0.5, 0.5, 0.5])), null);            // rng() = 0.5 is NOT < 0.5 → no cutout
  check(0, 0, W.corruptImage(px, seq([0.5, 0.5, 0.49, 0, 0])), [0, 0]);   // cutout at the top-left corner
  check(1, -1, W.corruptImage(px, seq([0.7, 0.3, 0.4, 0.99, 0.99])), [11, 11]);   // cutout at the maximum offset 11 (16 − 4 − 1)
});

test('splitStates uses the gated uniform shuffle: every state is equally likely to land in the test split', () => {
  let a = 0, b = 0, c = 0; const N = 1200;
  for (let s = 1; s <= N; s++) { const t = new Set(W.splitStates(s, 0, 300).test); if (t.has(0)) a++; if (t.has(1799)) b++; if (t.has(900)) c++; }
  for (const x of [a, b, c]) assert.ok(x > N / 6 - 60 && x < N / 6 + 60, `expected ≈ ${N / 6}, got ${a} ${b} ${c}`);
});

test('probability thresholds are strict: rng() exactly at the threshold does not trigger the branch', () => {
  const half = () => 0.5;
  assert.ok(W.decodeTokens(W.captionTokens(W.stateOf(0, 0, 7), half)).includes('left'), 'rng() = 0.5 keeps the original clause order');
  assert.ok(!W.decodeTokens(W.captionTokens(W.stateOf(0, 0, 7), half)).includes('right'));
  const cap = W.captionTokens(5, mulberry32(1)), n = W.captionLength(cap);
  const at15 = W.maskedSpan(cap, () => 0.15); assert.ok(!Array.from(at15).includes(W.MASK), 'rng() = 0.15 is not < 0.15');
  const below = W.maskedSpan(cap, () => 0.1499); assert.ok(Array.from(below).includes(W.MASK));
  void n;
});

test('token rows: exact layouts for empty, single-token and two-token captions; prefixes; decode edge cases', () => {
  const mk = (...t) => { const a = new Int32Array(W.MAX_LEN); t.forEach((x, i) => { a[i] = x; }); return a; };
  const empty = mk(W.EOS), one = mk(7, W.EOS), two = mk(7, 8, W.EOS);
  assert.deepEqual(Array.from(W.maskedSpan(empty, mulberry32(1)).slice(0, 3)), [W.EOS, 0, 0]);
  assert.deepEqual(Array.from(W.maskedSpan(one, mulberry32(1)).slice(0, 3)), [7, W.EOS, 0]);
  assert.deepEqual(Array.from(W.maskedSpan(two, () => 0).slice(0, 4)), [W.MASK, W.MASK, W.EOS, 0]);           // two tokens are masked like any other caption (only 0–1 token captions are copied)
  const m2 = W.maskedSpan(two, () => 0.99); assert.deepEqual(Array.from(m2.slice(0, 4)), [7, 8, W.EOS, 0]);
  const full = W.maskedSpan(mk(...Array.from({ length: 12 }, (_, i) => 10 + i), W.EOS), () => 0.99);          // rng 0.99: longest span from offset ⌊0.99·1⌋ = 0, no masks
  assert.equal(W.captionLength(full), 12); assert.equal(full[12], W.EOS); assert.deepEqual(Array.from(full.slice(0, 12)), Array.from({ length: 12 }, (_, i) => 10 + i));
  const [p1, p2] = W.prefixContinuation(two, () => 0.5); assert.deepEqual(Array.from(p1.slice(0, 3)), [7, W.EOS, 0]); assert.deepEqual(Array.from(p2.slice(0, 3)), [8, W.EOS, 0]);
  const six = mk(10, 11, 12, 13, 14, 15, W.EOS), [a, b] = W.prefixContinuation(six, () => 0); assert.equal(W.captionLength(a), 2); assert.equal(W.captionLength(b), 4);
  const [c, d] = W.prefixContinuation(six, () => 0.999); assert.equal(W.captionLength(c), 4); assert.equal(W.captionLength(d), 2);
  assert.deepEqual(Array.from(W.prefixOf(six, 3).slice(0, 5)), [10, 11, 12, 0, 0]); assert.deepEqual(Array.from(W.prefixOf(six, 0).slice(0, 2)), [0, 0]); assert.equal(W.prefixOf(mk(5), 20)[0], 5); assert.equal(W.prefixOf(mk(5), 20)[1], 0);
  assert.equal(W.decodeTokens(Int32Array.from([3, 0, 4, 1, 5])), `${W.VOCAB[3]} ${W.VOCAB[4]}`);
  assert.equal(W.decodeTokens([3, 4]), `${W.VOCAB[3]} ${W.VOCAB[4]}`);
});

test('buildVocab orders by frequency then alphabetically; counts every occurrence', () => {
  assert.deepEqual(W.buildVocab(['z z z y y x']).slice(3), ['z', 'y', 'x']);
  assert.deepEqual(W.buildVocab(['b a']).slice(3), ['a', 'b']);
  assert.deepEqual(W.buildVocab(['b a', 'b']).slice(3), ['b', 'a']);
});

// the public boundary: malformed input gives null, a backend's fatal error still propagates
const toxic = (fatal) => new Proxy({}, { get() { throw Object.assign(new Error('boom'), { fatal }); } });
test('the exported edge: a malformed argument gives null, never an exception', () => {
  assert.equal(W.captionLength(null), null);
  assert.equal(W.captionLength(toxic(false)), null);
  assert.equal(W.stateOf(1n, 2n, 3n), null);
  assert.equal(W.gauss(null), null);
  assert.equal(W.renderImage(null), null);
  assert.equal(W.maskedSpan(null, rng(1)), null);
  assert.equal(W.prefixContinuation(null, rng(1)), null);
  assert.equal(W.captionTokens(null, null), null);
});
test('the exported edge: an error marked fatal still propagates', () => {
  assert.throws(() => W.captionLength(toxic(true)), /boom/);
  assert.equal(W.captionLength(Int32Array.from([5, 6, 0])) >= 0, true);
});
