import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as S from '../src/analysis.mjs';
import * as A from '../src/align.mjs';
import { mulberry32, matmul } from '../src/kernel.mjs';
import { randn } from '../src/nn.mjs';

const near = (a, b, tol = 1e-9, m = '') => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b)), `${m} ${a} vs ${b}`);

test('mean / sd: textbook values, non-numbers ignored, empties are 0', () => {
  near(S.mean([1, 2, 3, 6]), 3); near(S.sd([2, 4, 4, 4, 5, 5, 7, 9]), Math.sqrt(32 / 7)); assert.equal(S.sd([5]), 0); assert.equal(S.mean([]), 0); assert.equal(S.mean(null), 0); assert.equal(S.sd(null), 0);
  near(S.mean([1, NaN, 3, 'x', Infinity]), 2); near(S.sd([1, NaN, 3]), Math.SQRT2);
});

test('samplesToReach: exact crossings by log-linear interpolation; at-most when the first point already clears it; null when never', () => {
  const c = [{ samples: 100, value: 0.1 }, { samples: 1000, value: 0.3 }, { samples: 10000, value: 0.5 }];
  const r = S.samplesToReach(c, 0.2); assert.equal(r.bound, 'exact'); near(r.samples, Math.sqrt(100 * 1000), 1e-6);
  near(S.samplesToReach(c, 0.4).samples, Math.sqrt(1000 * 10000), 1e-6);
  near(S.samplesToReach(c, 0.5).samples, 10000, 1e-9); near(S.samplesToReach(c, 0.3).samples, 1000, 1e-9);
  assert.deepEqual(S.samplesToReach(c, 0.05), { samples: 100, bound: 'atMost' }); assert.deepEqual(S.samplesToReach(c, 0.1), { samples: 100, bound: 'atMost' });
  assert.equal(S.samplesToReach(c, 0.51), null);
  near(S.samplesToReach([c[2], c[0], c[1]], 0.2).samples, Math.sqrt(100 * 1000), 1e-6);        // unsorted input
  assert.equal(S.samplesToReach([], 0.2), null); assert.equal(S.samplesToReach(c, NaN), null); assert.equal(S.samplesToReach(null, 0.2), null);
  assert.equal(S.samplesToReach([{ samples: 0, value: 1 }, { samples: 5, value: NaN }], 0.2), null);
  near(S.samplesToReach([{ samples: 10, value: 0 }, { samples: 20, value: 1 }], 0.5).samples, Math.sqrt(200), 1e-9);
});

test('sampleRatio: slow needs ratio× the samples of fast; bounds propagate', () => {
  const fast = [{ samples: 100, value: 0.1 }, { samples: 400, value: 0.4 }, { samples: 1600, value: 0.6 }];
  const slow = [{ samples: 100, value: 0.05 }, { samples: 1000, value: 0.2 }, { samples: 10000, value: 0.4 }, { samples: 100000, value: 0.6 }];
  const r = S.sampleRatio(slow, fast, 0.4); assert.equal(r.bound, 'exact'); near(r.slowSamples, 10000, 1e-6); near(r.fastSamples, 400, 1e-6); near(r.ratio, 25, 1e-6);
  const atLeast = S.sampleRatio(slow, fast, 0.1); assert.equal(atLeast.bound, 'atLeast'); near(atLeast.fastSamples, 100);
  const atMost = S.sampleRatio(fast, slow, 0.05); assert.equal(atMost.bound, 'atMost');
  assert.equal(S.sampleRatio(slow, fast, 0.9), null); assert.equal(S.sampleRatio(slow, [], 0.4), null); assert.equal(S.sampleRatio([], fast, 0.4), null);
});

test('meanCurve: averages runs checkpoint by checkpoint, sorted, with sd and n', () => {
  const m = S.meanCurve([[{ samples: 200, value: 2 }, { samples: 100, value: 1 }], [{ samples: 100, value: 3 }, { samples: 200, value: 4 }], [{ samples: 100, value: 5 }, { samples: 200, value: NaN }]]);
  assert.deepEqual(m.map((p) => p.samples), [100, 200]); near(m[0].value, 3); near(m[0].sd, 2); assert.equal(m[0].n, 3); near(m[1].value, 3); assert.equal(m[1].n, 2); near(m[1].sd, Math.SQRT2);
  assert.deepEqual(S.meanCurve(null), []); assert.deepEqual(S.meanCurve([null, [null]]), []);
});

test('pairCurve: more pairs → the frame is fixed (≥ k pairs exact on noiseless data); too few pairs leave it free', () => {
  const r = mulberry32(3), d = 6, n = 300, X = Array.from({ length: n }, () => Array.from({ length: d }, () => randn(r)));
  const Qr = (() => { const B = []; for (let i = 0; i < d; i++) { let v = Array.from({ length: d }, () => randn(r)); for (const b of B) { const p = v.reduce((s, x, j) => s + x * b[j], 0); v = v.map((x, j) => x - p * b[j]); } const nn = Math.hypot(...v); B.push(v.map((x) => x / nn)); } return B; })();
  const Y = matmul(X, Qr), flat = (M) => Float32Array.from(M.flat());
  const cur = A.pairCurve(flat(X.slice(0, 150)), flat(Y.slice(0, 150)), flat(X.slice(150)), flat(Y.slice(150)), d, d, d, [2, 4, 6, 20, 150, 151, 0, 1.5]);
  assert.deepEqual(cur.map((c) => c.n), [2, 4, 6, 20, 150]);
  assert.ok(cur[0].residual > 0.2, 'two pairs leave a free gauge: ' + cur[0].residual); assert.ok(cur[2].residual < 1e-6, 'k pairs fix it: ' + cur[2].residual); assert.ok(cur[4].residual < 1e-6);
  assert.ok(cur[4].r1 > 0.99 && cur[0].r1 < cur[4].r1);
  assert.deepEqual(A.pairCurve(null, null, null, null, d, d, d, [4]), []); assert.deepEqual(A.pairCurve(flat(X.slice(0, 10)), flat(Y.slice(0, 9)), flat(X), flat(Y), d, d, d, [4]), []);
  assert.deepEqual(A.pairCurve(flat(X.slice(0, 10)), flat(Y.slice(0, 10)), flat(X), flat(Y), d, d, d, 'x'), []);
});

test('pairFreeScore: finds the rotation between two clouds from geometry alone (pairing used only to score)', () => {
  const r = mulberry32(5), d = 5, n = 120, X = Array.from({ length: n }, () => Array.from({ length: d }, () => randn(r)));
  const B = []; for (let i = 0; i < d; i++) { let v = Array.from({ length: d }, () => randn(r)); for (const b of B) { const p = v.reduce((s, x, j) => s + x * b[j], 0); v = v.map((x, j) => x - p * b[j]); } const nn = Math.hypot(...v); B.push(v.map((x) => x / nn)); }
  const Y = matmul(X, B), flat = (M) => Float32Array.from(M.flat());
  const s = A.pairFreeScore(flat(X), flat(Y), flat(X), flat(Y), d, d, d, { iters: 8 });
  assert.equal(s.k, d); assert.ok(s.r1 > 0.95, 'pair-free r1 ' + s.r1); assert.ok(s.residual < 0.05);
  const noise = Array.from({ length: n }, () => Array.from({ length: d }, () => randn(r))), bad = A.pairFreeScore(flat(X), flat(noise), flat(X), flat(noise), d, d, d, { iters: 8 });
  assert.ok(bad.r1 < 0.3, 'unrelated clouds: ' + bad.r1);
  assert.deepEqual(A.pairFreeScore(null, null, null, null, d, d, d), { r1: 0, r5: 0, residual: 1, k: 0 });
});
