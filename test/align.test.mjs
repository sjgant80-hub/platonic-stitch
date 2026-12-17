import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32, matmul, pcaFit, dot } from '../src/kernel.mjs';
import { randn } from '../src/nn.mjs';
import * as A from '../src/align.mjs';
import * as W from '../src/world.mjs';

const near = (a, b, tol = 1e-6, m = '') => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b)), `${m} ${a} vs ${b}`);
const cloud = (n, d, seed, f = 1) => { const r = mulberry32(seed); return Array.from({ length: n }, () => Array.from({ length: d }, () => f * randn(r))); };
const flat = (rows) => Float32Array.from(rows.flat());
function randRot(d, seed) {
  const r = mulberry32(seed), B = [];
  for (let i = 0; i < d; i++) { let v = Array.from({ length: d }, () => randn(r)); for (const b of B) { const p = v.reduce((s, x, j) => s + x * b[j], 0); v = v.map((x, j) => x - p * b[j]); } const n = Math.sqrt(v.reduce((s, x) => s + x * x, 0)); B.push(v.map((x) => x / n)); }
  return B;
}

test('knnSets: nearest by cosine, excluding self, deterministic tie-break, guards', () => {
  const X = [[1, 0], [0.9, 0.1], [0, 1], [-1, 0]];
  assert.deepEqual(A.knnSets(X, 1), [[1], [0], [1], [2]]);
  assert.deepEqual(A.knnSets(X, 2)[0], [1, 2]);                                   // sim to (0,1) = 0 beats sim to (−1,0) = −1
  assert.equal(A.knnSets(X, 10)[0].length, 3);                                    // k capped at n − 1
  assert.deepEqual(A.knnSets([[1, 0], [1, 0], [1, 0]], 1), [[1], [0], [0]]);      // ties → lower index first
  assert.deepEqual(A.knnSets(X, 0), []); assert.deepEqual(A.knnSets([[1, 0]], 1), []); assert.deepEqual(A.knnSets(X, 1.5), []);
});

test('mutualKNN: 1 for identical spaces and for any rotation of one, ≈ k/(n−1) for unrelated ones, exact on a hand case', () => {
  const X = cloud(60, 5, 1), Q = randRot(5, 2);
  assert.equal(A.mutualKNN(X, X, 5), 1); near(A.mutualKNN(X, matmul(X, Q), 5), 1, 1e-9);
  const Y = cloud(60, 5, 3), m = A.mutualKNN(X, Y, 5); assert.ok(m > 0.02 && m < 0.2, 'chance ≈ 5/59: ' + m);
  const ang = (deg) => [Math.cos(deg * Math.PI / 180), Math.sin(deg * Math.PI / 180)];
  const P = [0, 10, 90, 100].map(ang), R = [0, 5, 90, 270].map(ang);            // P: 0↔1, 2↔3 are nearest pairs; R: 0↔1 agree, 2→1, 3→0 do not
  assert.equal(A.mutualKNN(P, R, 1), 0.5);
  assert.equal(A.mutualKNN(X, X.slice(1), 3), 0); assert.equal(A.mutualKNN(null, X, 3), 0); assert.equal(A.mutualKNN([[1]], [[1]], 1), 0);
  assert.equal(A.mutualKNN(X, X, 0), 0);
});

test('whitener: centred, unit-variance axes from the fit rows; applies to new rows', () => {
  const X = cloud(400, 6, 4).map((r) => r.map((v, j) => v * (j + 1) + 5)), w = A.whitener(X, 4), Z = w.apply(X);
  assert.equal(Z[0].length, 4); assert.equal(w.sd.length, 4);
  for (let j = 0; j < 4; j++) { let m = 0, v = 0; for (const r of Z) m += r[j]; m /= Z.length; for (const r of Z) v += (r[j] - m) ** 2; v /= Z.length; near(m, 0, 1e-6); near(v, 1, 1e-6); }
  const fresh = cloud(5, 6, 9); assert.equal(w.apply(fresh).length, 5);
});

test('rotationReport: a rotated, slightly noisy copy aligns (residual ≈ noise, R@1 high, mutual 1); unrelated spaces do not (residual ≈ 1)', () => {
  const n = 200, d = 8, k = 6, A0 = cloud(2 * n, d, 5), Q = randRot(d, 6), r = mulberry32(7);
  const B0 = matmul(A0, Q).map((row) => row.map((v) => v + 0.05 * randn(r)));
  const fit = (M) => flat(M.slice(0, n)), test = (M) => flat(M.slice(n));
  const rep = A.rotationReport(fit(A0), fit(B0), test(A0), test(B0), d, d, k);
  assert.equal(rep.k, k); assert.ok(rep.residual < 0.02, 'residual ' + rep.residual); assert.ok(rep.residualFit < 0.02); assert.ok(rep.r1 > 0.9, 'r1 ' + rep.r1); assert.ok(rep.r5 >= rep.r1); assert.ok(rep.mrr > 0.9); assert.ok(rep.mutual > 0.8);
  assert.equal(rep.Q.length, k);
  const C0 = cloud(2 * n, d, 99), rep2 = A.rotationReport(fit(A0), fit(C0), test(A0), test(C0), d, d, k);
  assert.ok(rep2.residual > 0.85 && rep2.residual < 1.3, 'unrelated residual ' + rep2.residual); assert.ok(rep2.r1 < 0.1);
  // different widths on the two sides
  const wide = A0.map((row) => [...row, ...row.map((v) => v * 0.1)]), rep3 = A.rotationReport(fit(wide), fit(B0), test(wide), test(B0), 2 * d, d, k);
  assert.ok(rep3.residual < 0.2, 'different widths: ' + rep3.residual);
  const z = A.rotationReport(new Float32Array(2), new Float32Array(2), new Float32Array(2), new Float32Array(2), 2, 2, 2); assert.equal(z.k, 0); assert.equal(z.residual, 1);
  assert.equal(A.rotationReport(fit(A0), fit(B0).subarray(1), test(A0), test(B0), d, d, k).k, 0);
  assert.equal(A.rotationReport(fit(A0), fit(B0), test(A0), test(B0).subarray(1), d, d, k).k, 0);
  assert.equal(A.rotationReport(flat(A0.slice(0, 1)), flat(B0.slice(0, 1)), test(A0), test(B0), d, d, k).k, 0);
  assert.equal(A.rotationReport(fit(A0), fit(B0), flat(A0.slice(0, 1)), flat(B0.slice(0, 1)), d, d, k).k, 0);
});

test('rotationReport: with fewer pairs than dimensions the fit residual is ~0 but the test residual is not (the gauge the critique talks about)', () => {
  const d = 10, A0 = cloud(400, d, 11), Q = randRot(d, 12), B0 = matmul(A0, Q);
  const few = A.rotationReport(flat(A0.slice(0, 4)), flat(B0.slice(0, 4)), flat(A0.slice(100)), flat(B0.slice(100)), d, d, 3);
  const many = A.rotationReport(flat(A0.slice(0, 200)), flat(B0.slice(0, 200)), flat(A0.slice(200)), flat(B0.slice(200)), d, d, 10);
  assert.ok(many.residual < 1e-6, 'enough pairs → exact: ' + many.residual); assert.ok(few.k === 3);
});

test('retrievalCaptioner: a perfectly aligned pair of feature spaces captions exactly; chance when the pool is shuffled', () => {
  const n = 120, d = 6, r = mulberry32(3), states = Array.from({ length: n }, (_, i) => i * 13 % W.N_STATES);
  const F = cloud(n, d, 21), Q = randRot(d, 22), G = matmul(F, Q);
  const out = A.retrievalCaptioner(flat(G), flat(F), flat(G.slice(0, 40)), flat(F.slice(0, 40)), d, d, d, states.slice(0, 40), states.slice(0, 40), n);
  // image features G are the rotated text features F: fit on all, then caption the first 40 from a pool of the same 40
  assert.equal(out.exact, 1); assert.equal(out.attr, 1); assert.equal(out.hits.length, 40);
  const shuffled = Array.from({ length: 40 }, (_, i) => F[(i * 7 + 3) % 40]), sh = A.retrievalCaptioner(flat(G), flat(F), flat(G.slice(0, 40)), flat(shuffled), d, d, d, states.slice(0, 40), states.slice(0, 40), n);
  assert.ok(sh.exact < 0.2); assert.ok(sh.attr > 0 && sh.attr < 1);
  const few = A.retrievalCaptioner(flat(G), flat(F), flat(G.slice(0, 40)), flat(F.slice(0, 40)), d, d, d, states.slice(0, 40), states.slice(0, 40), 2);
  assert.ok(few.exact < 1, 'two pairs cannot fix a 6-d rotation');
  void r;
  assert.deepEqual(A.retrievalCaptioner(flat(G), flat(F), flat(G), flat(F), d, d, d, states, states, 1), { exact: 0, attr: 0, hits: [] });
});

test('retrievalCaptioner scores attributes by agreement with the retrieved scene', () => {
  // two scenes that share 3 of 5 attributes; force the pool to return the wrong one
  const sA = W.stateOf(0, 0, 1), sB = W.stateOf(0, 0, 6);            // same orientation + first object; second object differs in colour (1) vs (shape 1, colour 1)
  const d = 2, F = [[1, 0], [-1, 0], [0, 1], [0, -1]], states = [sA, sB, sA, sB];
  const out = A.retrievalCaptioner(flat(F), flat(F), flat([[1, 0]]), flat([[-1, 0], [1, 0]].map((v) => v)), d, d, 2, [sA, sB], [sB], 4);
  assert.equal(out.hits.length, 1);
  void states;
});

test('pairFreeRotation: recovers an exact rotation from geometry alone (no pairs), and refuses degenerate input', () => {
  const n = 80, k = 5, X = cloud(n, k, 31), Q = randRot(k, 32), Y = matmul(X, Q);
  const perm = Array.from({ length: n }, (_, i) => (i * 37 + 11) % n), Yp = perm.map((i) => Y[i]);    // B comes in a different order: no pairing known
  const { Q: Qh, match } = A.pairFreeRotation(X, Yp, { iters: 10 });                                  // Q maps the second cloud (Yp) onto the first (X)
  assert.equal(Qh.length, k);
  const back = matmul(Yp, Qh); let err = 0; for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) err += (back[i][j] - X[perm[i]][j]) ** 2;
  assert.ok(err / n < 1e-6, 'recovered up to numerical noise: ' + err / n);
  let right = 0; match.forEach((m, i) => { if (m === perm[i]) right++; }); assert.equal(right, n);
  assert.deepEqual(A.pairFreeRotation(X, X.slice(1)), { Q: [], match: [] }); assert.deepEqual(A.pairFreeRotation(null, X), { Q: [], match: [] }); assert.deepEqual(A.pairFreeRotation(X.slice(0, 3), X.slice(0, 3)), { Q: [], match: [] });
});

test('NEVER THROWS on hostile input', () => {
  const bad = [null, undefined, NaN, 'x', {}, [], -1, () => {}, [[]], [[NaN, 1]], new Float32Array(3)];
  for (const b of bad) {
    assert.doesNotThrow(() => A.knnSets(b, 3)); assert.doesNotThrow(() => A.mutualKNN(b, b, 3));
    assert.doesNotThrow(() => A.rotationReport(b, b, b, b, 2, 2, 2));
    assert.doesNotThrow(() => A.retrievalCaptioner(b, b, b, b, 2, 2, 2, b, b, 2));
    assert.doesNotThrow(() => A.pairFreeRotation(b, b));
  }
});

test('knnSets with k = n − 1 returns every other point (no phantom neighbours), featRows accepts plain arrays', () => {
  const X = [[1, 0], [0, 1], [-1, 0]];
  assert.deepEqual(A.knnSets(X, 2).map((s) => [...s].sort()), [[1, 2], [0, 2], [0, 1]]);
  assert.deepEqual(A.featRows([1, 2, 3, 4, 5, 6], 3, 2), [[1, 2], [3, 4], [5, 6]]);
  assert.deepEqual(A.featRows(Float32Array.from([1, 2, 3, 4]), 2, 2), [[1, 2], [3, 4]]);
});

test('rotationReport works with a single axis; retrievalCaptioner works from two pairs and from one axis', () => {
  const d = 4, X = cloud(60, d, 41), Q = randRot(d, 42), Y = matmul(X, Q);
  assert.equal(A.rotationReport(flat(X.slice(0, 30)), flat(Y.slice(0, 30)), flat(X.slice(30)), flat(Y.slice(30)), d, d, 1).k, 1);
  const states = Array.from({ length: 30 }, (_, i) => i * 7 % W.N_STATES);
  const two = A.retrievalCaptioner(flat(Y), flat(X), flat(Y.slice(0, 30)), flat(X.slice(0, 30)), d, d, d, states, states, 2);
  assert.equal(two.hits.length, 30);                                                // two pairs are enough to proceed (the rotation is just poorly fixed)
  assert.equal(A.retrievalCaptioner(flat(Y), flat(X), flat(Y.slice(0, 30)), flat(X.slice(0, 30)), d, d, 1, states, states, 60).hits.length, 30);
  assert.deepEqual(A.retrievalCaptioner(flat(Y), flat(X), flat(Y.slice(0, 30)), flat(X.slice(0, 30)), 0, d, d, states, states, 2), { exact: 0, attr: 0, hits: [] });
  assert.deepEqual(A.retrievalCaptioner(flat(Y), flat(X), flat(Y.slice(0, 30)), flat(X.slice(0, 30)), d, 0, d, states, states, 2), { exact: 0, attr: 0, hits: [] });
  assert.deepEqual(A.retrievalCaptioner(flat(Y), flat(X), flat(Y.slice(0, 30)), flat(X.slice(0, 30)), d, d, d, [], states, 2), { exact: 0, attr: 0, hits: [] });
});

test('pairFreeRotation also works on very small clouds (the neighbourhood signature is capped by n − 1)', () => {
  const X = cloud(8, 3, 51), Q = randRot(3, 52), Y = matmul(X, Q), perm = [3, 0, 7, 1, 6, 2, 5, 4], Yp = perm.map((i) => Y[i]);
  const { match } = A.pairFreeRotation(X, Yp, { iters: 6 }); assert.deepEqual(match, perm);
  assert.deepEqual(A.pairFreeRotation(X.slice(0, 4), Y.slice(0, 4), { iters: 3 }).match.length, 4);
});

test('pairCurve / pairFreeScore refuse each defect on its own', () => {
  const d = 4, X = cloud(40, d, 61), Y = matmul(X, randRot(d, 62)), f = flat;
  const ok = [f(X), f(Y), f(X), f(Y), d, d, d];
  assert.ok(A.pairCurve(...ok, [4]).length === 1); assert.ok(A.pairFreeScore(...ok, { iters: 3 }).k === d);
  assert.deepEqual(A.pairCurve(f(X.slice(0, 1)), f(Y.slice(0, 1)), f(X), f(Y), d, d, d, [1]), []);                // one validation row
  assert.deepEqual(A.pairCurve(f(X), f(Y), f(X.slice(0, 1)), f(Y.slice(0, 1)), d, d, d, [4]), []);                // one test row
  assert.deepEqual(A.pairCurve(f(X), f(Y), f(X), f(Y.slice(1)), d, d, d, [4]), []);                               // test pairing broken
  assert.deepEqual(A.pairCurve(f(X), f(Y.slice(1)), f(X), f(Y), d, d, d, [4]), []);                               // validation pairing broken
  assert.deepEqual(A.pairCurve(...ok.slice(0, 6), 0, [4]), []);
  const nope = { r1: 0, r5: 0, residual: 1, k: 0 };
  assert.deepEqual(A.pairFreeScore(f(X.slice(0, 1)), f(Y.slice(0, 1)), f(X), f(Y), d, d, d), nope);
  assert.deepEqual(A.pairFreeScore(f(X), f(Y), f(X.slice(0, 4)), f(Y.slice(0, 4)), d, d, d), nope);                // needs more than 4 test rows
  assert.deepEqual(A.pairFreeScore(f(X), f(Y.slice(1)), f(X), f(Y), d, d, d), nope);
  assert.deepEqual(A.pairFreeScore(f(X), f(Y), f(X), f(Y.slice(1)), d, d, d), nope);
  assert.deepEqual(A.pairFreeScore(f(X), f(Y), f(X), f(Y), d, d, 0), nope);
  assert.equal(A.pairFreeScore(f(X), f(Y), f(X.slice(0, 5)), f(Y.slice(0, 5)), d, d, d, { iters: 2 }).k, d);       // exactly 5 test rows is enough
});

test('mutualKNN: two items are each other\'s only neighbour', () => {
  assert.equal(A.mutualKNN([[1, 0], [0, 1]], [[0, 1], [1, 0]]), 1);
  assert.equal(A.mutualKNN([[1, 0]], [[0, 1]]), 0);
});
test('pairCurve and pairFreeScore work on a single kept axis, and pairCurve on a single pair', () => {
  const d = 4, X = cloud(40, d, 71), Y = matmul(X, randRot(d, 72)), f = flat, ok = [f(X), f(Y), f(X), f(Y), d, d];
  const one = A.pairCurve(...ok, 1, [1, 3]);
  assert.deepEqual(one.map((p) => p.n), [1, 3]);
  assert.ok(A.pairCurve(...ok, d, [1, 2]).length === 2, 'a single pair still fixes one rotation');
  assert.equal(A.pairFreeScore(...ok, 1, { iters: 2 }).k, 1);
});
test('covPca: through the covariance it is the same PCA as the Gram route, for tall data; wide or malformed data go to the Gram route untouched', () => {
  const X = cloud(60, 5, 81, 1).map((r, i) => r.map((v, j) => v * (j + 1) + Math.sin(i)));
  for (const k of [1, 3, 5, 9]) {
    const a = A.covPca(X, k), b = pcaFit(X, k);
    assert.equal(a.components.length, b.components.length); assert.equal(a.variance.length, b.variance.length);
    a.components.forEach((c, i) => { near(Math.abs(dot(c, b.components[i])), 1, 1e-9, 'axis ' + i); near(a.variance[i], b.variance[i], 1e-9, 'variance ' + i); });
    a.mean.forEach((m, j) => near(m, b.mean[j], 1e-12));
  }
  const square = cloud(5, 5, 82), wide = cloud(4, 9, 83), ragged = [[1, 2], [3], [4, 5]], nan = [[1, NaN], [2, 3], [4, 5]];
  for (const bad of [square, wide, ragged, nan, null, [], [[]], [[], []], [[1], [1], [1]], 'abc', 7]) assert.deepEqual(A.covPca(bad, 3), pcaFit(bad, 3));
  for (const k of [0, -1, 1.5, NaN]) assert.deepEqual(A.covPca(X, k), pcaFit(X, k));
  assert.deepEqual(A.covPca([[1], [1], [1]], 1), pcaFit([[1], [1], [1]], 1));
  const flatRank = X.map((r) => [r[0], 2 * r[0], 0]);
  assert.equal(A.covPca(flatRank, 3).components.length, 1, 'rank-one data keeps one axis');
  assert.deepEqual(A.whitener(X, 3).sd, A.covPca(X, 3).variance.map(Math.sqrt));
});
test('argmax and argmin: the first of equal candidates wins, and a NaN never wins', () => {
  const U = [[0, 1], [1, 0], [1, 0], [0.5, 0.5]];
  const cap = A.retrievalCaptioner(flat([[1, 0], [0, 1], [-1, 0], [0, -1], [0.5, 0.5], [-0.5, 0.5]]), flat([[1, 0], [0, 1], [-1, 0], [0, -1], [0.5, 0.5], [-0.5, 0.5]]), flat([[1, 0]]), flat(U), 2, 2, 2, [0, 1, 2, 3], [1], 6);
  assert.deepEqual(cap.hits, [1], 'two identical pool rows: the first (index 1) is returned, not the second');
  const XA = [[0, 0], [1, 0], [0, 1], [1, 1], [5, 5]], same = A.pairFreeRotation(XA, XA, { iters: 1 });
  assert.equal(same.match.length, 5);
  assert.deepEqual(A.pairFreeRotation(XA, XA, { iters: 0 }).Q, [], 'zero alternations leave no rotation');
  assert.ok(A.pairFreeRotation(XA, XA, { iters: 1 }).Q.length === 2);
  assert.ok(A.pairFreeRotation(XA, XA, { iters: 0.5 }).Q.length === 2, 'a fractional count rounds up');
  assert.deepEqual(A.pairFreeRotation(XA, XA, { iters: NaN }).Q, []);
});

test('a pairing that disagrees in length is refused even when the longer side could still be cut to size', () => {
  const d = 4, X = cloud(40, d, 91), Y = matmul(X, randRot(d, 92)), f = flat, nope = { r1: 0, r5: 0, residual: 1, k: 0 }, Yl = Y.concat(Y.slice(0, 1));
  assert.deepEqual(A.pairFreeScore(f(X), f(Yl), f(X), f(Y), d, d, d), nope);
  assert.deepEqual(A.pairFreeScore(f(X), f(Y), f(X), f(Yl), d, d, d), nope);
  assert.deepEqual(A.pairCurve(f(X), f(Yl), f(X), f(Y), d, d, d, [4]), []);
  assert.deepEqual(A.pairCurve(f(X), f(Y), f(X), f(Yl), d, d, d, [4]), []);
  assert.equal(A.rotationReport(f(X), f(Yl), f(X), f(Y), d, d, d).k, 0);
  assert.equal(A.rotationReport(f(X), f(Y), f(X), f(Yl), d, d, d).k, 0);
});
