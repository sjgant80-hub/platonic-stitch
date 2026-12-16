// align.mjs — how aligned are two separately trained encoders? Measured the way Balestriero & LeCun (arXiv 2610.39302) measure it:
//  · mutual k-NN (Huh et al.): overlap of each item's k nearest neighbours in the two spaces — fits nothing, needs no rotation;
//  · ONE orthogonal rotation fitted on validation pairs (Procrustes), then retrieval R@1/R@5 on held-out test pairs;
//  · the Procrustes residual of whitened embeddings, E‖Q a − b‖² / (2k): 0 = identical up to one rotation, 1 = unrelated (their Theorem 3 scale).
// plus the two showcases that follow from "one rotation": a retrieval captioner and a pair-free rotation.
import { dot, normalize, subRow, colMean, matmul, transpose, pcaFit, pcaProject, procrustes, retrievalScore } from './kernel.mjs';
import { attributes } from './world.mjs';

const len = (x) => (x && typeof x.length === 'number' ? x.length : -1);
const rows = (flat, n, d) => Array.from({ length: n }, (_, i) => Array.from(flat.subarray ? flat.subarray(i * d, (i + 1) * d) : flat.slice(i * d, (i + 1) * d)));

// k nearest neighbours (cosine), excluding the item itself; returns an array of index arrays.
export function knnSets(X, k) {
  const out = [];
  if (!Array.isArray(X) || !(X.length > 1) || !Number.isInteger(k) || k < 1) return out;
  const U = X.map(normalize);
  U.forEach((u, i) => {
    const sims = U.map((v, j) => [dot(u, v), j]).filter((s) => s[1] !== i);
    sims.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    out.push(sims.slice(0, k).map((s) => s[1]));
  });
  return out;
}
export function mutualKNN(A, B, k = 10) {
  if (!Array.isArray(A) || !Array.isArray(B) || A.length !== B.length || A.length < 2) return 0;
  const a = knnSets(A, k), b = knnSets(B, k);
  if (!a.length) return 0;
  let tot = 0;
  for (let i = 0; i < a.length; i++) { const s = new Set(b[i]); let c = 0; for (const j of a[i]) if (s.has(j)) c++; tot += c / a[i].length; }
  return tot / a.length;
}
// PCA-whiten to k dims using statistics of the FIT rows: centred, projected, each axis scaled to unit variance.
export function whitener(X, k) {
  const p = pcaFit(X, k), sd = p.variance.map((v) => Math.sqrt(v));
  return { pca: p, sd, apply: (Y) => pcaProject(p, Y).map((r) => r.map((v, j) => v / sd[j])) };
}
// Fit whitening + ONE rotation on (fitA, fitB) pairs, evaluate on (testA, testB). Inputs are flat Float32Arrays n×dA / n×dB.
export function rotationReport(fitA, fitB, testA, testB, dA, dB, k = 32) {
  const z = { k: 0, residualFit: 1, residual: 1, r1: 0, r5: 0, mrr: 0, mutual: 0, Q: [] };
  const nF = len(fitA) / dA, nT = len(testA) / dA;
  if (!(nF > 1 && nT > 1) || len(fitB) / dB !== nF || len(testB) / dB !== nT) return z;
  const FA = rows(fitA, nF, dA), FB = rows(fitB, nF, dB), TA = rows(testA, nT, dA), TB = rows(testB, nT, dB);
  const wa = whitener(FA, k), wb = whitener(FB, k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return z;
  const cut = (w, Y) => w.apply(Y).map((r) => r.slice(0, kk));
  const fa = cut(wa, FA), fb = cut(wb, FB), ta = cut(wa, TA), tb = cut(wb, TB);
  const { Q } = procrustes(fb, fa);                                  // B → A
  if (!Q.length) return z;
  const res = (X, Y) => { const R = matmul(X, Q); let s = 0; for (let i = 0; i < R.length; i++) for (let j = 0; j < kk; j++) s += (R[i][j] - Y[i][j]) ** 2; return s / R.length / (2 * kk); };
  const ret = retrievalScore(matmul(tb, Q), ta);
  return { k: kk, residualFit: res(fb, fa), residual: res(tb, ta), r1: ret.top1, r5: ret.top5, mrr: ret.mrr, mutual: mutualKNN(TA, TB, 10), Q };
}
export const featRows = rows;

// ---- showcase 1: a captioner made of ONE rotation. Image features → whitened → rotate → nearest caption among text-only embeddings. ----
// fit* are used only to fit whitening and the rotation (n pairs); the pool is text-only (captions of the test states).
export function retrievalCaptioner(imgFit, txtFit, imgTest, txtPool, dI, dT, k, poolStates, testStates, nPairs) {
  const none = { exact: 0, attr: 0, hits: [] };
  if (![imgFit, txtFit, imgTest, txtPool, poolStates, testStates].every((x) => len(x) > 0) || !(dI > 0 && dT > 0)) return none;
  const nF = Math.min(nPairs || Infinity, imgFit.length / dI), I = rows(imgFit, imgFit.length / dI, dI).slice(0, nF), T = rows(txtFit, txtFit.length / dT, dT).slice(0, nF);
  const wi = whitener(I, k), wt = whitener(T, k), kk = Math.min(wi.sd.length, wt.sd.length);
  if (kk < 1 || nF < 2) return { exact: 0, attr: 0, hits: [] };
  const cut = (w, Y) => w.apply(Y).map((r) => r.slice(0, kk));
  const { Q } = procrustes(cut(wi, I), cut(wt, T));
  if (!Q.length) return { exact: 0, attr: 0, hits: [] };
  const q = matmul(cut(wi, rows(imgTest, imgTest.length / dI, dI)), Q), pool = cut(wt, rows(txtPool, txtPool.length / dT, dT)), U = pool.map(normalize);
  let exact = 0, attr = 0; const hits = [];
  for (let i = 0; i < q.length; i++) {
    const u = normalize(q[i]); let best = -2, bj = 0;
    for (let j = 0; j < U.length; j++) { const s = dot(u, U[j]); if (s > best) { best = s; bj = j; } }
    const a = attributes(testStates[i]), b = attributes(poolStates[bj]); let m = 0; for (let t = 0; t < a.length; t++) if (a[t] === b[t]) m++;
    attr += m / a.length; if (testStates[i] === poolStates[bj]) exact++;
    hits.push(bj);
  }
  return { exact: exact / q.length, attr: attr / q.length, hits };
}

// ---- showcase 2: a pair-free rotation. No pair is used: whiten each side, match points by their neighbourhood geometry (sorted
// distances to the nearest neighbours — invariant to rotation), then alternate Procrustes ⇄ nearest-neighbour matching. -------------
export function pairFreeRotation(XA, XB, { iters = 25, sig = 12, restarts = 1 } = {}) {
  const fail = { Q: [], match: [] };
  if (!Array.isArray(XA) || !Array.isArray(XB) || XA.length !== XB.length || XA.length < 4) return fail;
  const n = XA.length, kk = XA[0].length, sg = Math.min(sig, n - 1);
  const signature = (X) => X.map((x, i) => { const d = []; for (let j = 0; j < n; j++) if (j !== i) { let s = 0; for (let t = 0; t < kk; t++) s += (x[t] - X[j][t]) ** 2; d.push(Math.sqrt(s)); } d.sort((a, b) => a - b); return d.slice(0, sg); });
  const sa = signature(XA), sb = signature(XB);
  let match = new Array(n).fill(0);                                  // B point i ↔ A point match[i]
  for (let i = 0; i < n; i++) { let best = Infinity, bj = 0; for (let j = 0; j < n; j++) { let s = 0; for (let t = 0; t < sg; t++) s += (sb[i][t] - sa[j][t]) ** 2; if (s < best) { best = s; bj = j; } } match[i] = bj; }
  let Q = [];
  for (let it = 0; it < iters; it++) {
    const P = procrustes(XB, match.map((j) => XA[j]));
    if (!P.Q.length) return fail;
    Q = P.Q;
    const R = matmul(XB, Q), nm = new Array(n);
    for (let i = 0; i < n; i++) { let best = Infinity, bj = 0; for (let j = 0; j < n; j++) { let s = 0; for (let t = 0; t < kk; t++) s += (R[i][t] - XA[j][t]) ** 2; if (s < best) { best = s; bj = j; } } nm[i] = bj; }
    match = nm;
  }
  void restarts;
  return { Q, match };
}

// The rotation needs pairs only to fix its frame (Balestriero & LeCun Proposition 2; Li, arXiv 2611.16182 §4): fit the ONE rotation on
// the first n validation pairs, for each n, and score it on the test pairs. Whitening comes from all validation rows (it needs no pairs).
export function pairCurve(valA, valB, testA, testB, dA, dB, k, counts) {
  const nV = len(valA) / dA, nT = len(testA) / dA, out = [];
  if (!(nV > 1 && nT > 1) || len(valB) / dB !== nV || len(testB) / dB !== nT || !Array.isArray(counts)) return out;
  const VA = rows(valA, nV, dA), VB = rows(valB, nV, dB), TA = rows(testA, nT, dA), TB = rows(testB, nT, dB);
  const wa = whitener(VA, k), wb = whitener(VB, k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return out;
  const cut = (w, Y) => w.apply(Y).map((r) => r.slice(0, kk)), fa = cut(wa, VA), fb = cut(wb, VB), ta = cut(wa, TA), tb = cut(wb, TB);
  for (const n of counts) {
    if (!Number.isInteger(n) || n < 1 || n > nV) continue;
    const { Q } = procrustes(fb.slice(0, n), fa.slice(0, n));
    if (!Q.length) continue;
    const R = matmul(tb, Q); let s = 0; for (let i = 0; i < R.length; i++) for (let j = 0; j < kk; j++) s += (R[i][j] - ta[i][j]) ** 2;
    const ret = retrievalScore(R, ta);
    out.push({ n, residual: s / R.length / (2 * kk), r1: ret.top1, r5: ret.top5 });
  }
  return out;
}
// Pair-free score: whiten both clouds with their own (unpaired) statistics, find the rotation from geometry alone, then read off
// how often the rotated B-cloud's nearest A point is the true partner (the pairing is used ONLY here, to score, never to fit).
export function pairFreeScore(valA, valB, testA, testB, dA, dB, k, opts) {
  const z = { r1: 0, r5: 0, residual: 1, k: 0 }, nV = len(valA) / dA, nT = len(testA) / dA;
  if (!(nV > 1 && nT > 4) || len(valB) / dB !== nV || len(testB) / dB !== nT) return z;
  const wa = whitener(rows(valA, nV, dA), k), wb = whitener(rows(valB, nV, dB), k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return z;
  const ta = wa.apply(rows(testA, nT, dA)).map((r) => r.slice(0, kk)), tb = wb.apply(rows(testB, nT, dB)).map((r) => r.slice(0, kk));
  const { Q } = pairFreeRotation(ta, tb, opts);
  if (!Q.length) return z;
  const R = matmul(tb, Q), ret = retrievalScore(R, ta); let s = 0; for (let i = 0; i < R.length; i++) for (let j = 0; j < kk; j++) s += (R[i][j] - ta[i][j]) ** 2;
  return { r1: ret.top1, r5: ret.top5, residual: s / R.length / (2 * kk), k: kk };
}
