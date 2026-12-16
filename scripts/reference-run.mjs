// Builder's reference run, in Node (onnxruntime-node, CPU, fp32). Same kernel, same scenes, same models config as the page.
// usage: HF_MODULE=<path to @huggingface/transformers dist/transformers.node.mjs> node scripts/reference-run.mjs [A] [B] [out.json]
// It is a RECORDED run (labelled so on the page) — the page's own numbers always come from the visitor's browser.
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import * as K from '../src/kernel.mjs';
import { SCENES, N_POOL, TEST_START } from '../data/scenes.mjs';
import { MODELS, DEFAULT_A, DEFAULT_B } from '../data/models.mjs';

const [A = DEFAULT_A, B = DEFAULT_B, OUT = 'out/reference-run.json'] = process.argv.slice(2);
const mod = process.env.HF_MODULE ? await import(pathToFileURL(process.env.HF_MODULE).href) : await import('@huggingface/transformers');
const { pipeline } = mod;

async function embedder(id) {
  const spec = MODELS.find((m) => m.id === id);
  if (!spec || spec.kind === 'clip-text') throw new Error('reference run supports the pooled text encoders only: ' + id);
  const p = await pipeline('feature-extraction', id, { dtype: 'fp32' });
  const cache = new Map();
  return async (texts) => {
    const need = [...new Set(texts.filter((t) => !cache.has(t)))];
    for (let i = 0; i < need.length; i += 16) {
      const chunk = need.slice(i, i + 16);
      const o = await p(chunk.map((t) => (spec.prefix || '') + t), { pooling: spec.pooling, normalize: true });
      const d = o.dims[1];
      chunk.forEach((t, r) => cache.set(t, Array.from(o.data.slice(r * d, (r + 1) * d))));
    }
    return texts.map((t) => cache.get(t));
  };
}

const t0 = Date.now();
const eA = await embedder(A), eB = await embedder(B);
const pool = SCENES.slice(0, N_POOL), test = SCENES.slice(TEST_START);
// identical text construction to page/app.js buildTexts()
const rng = K.mulberry32(2026);
const splits = pool.map((s) => K.splitView(s[0]));
const cor1 = pool.map((s) => K.corruptView(s[0], rng));
const cor2 = pool.map((s) => K.corruptView(s[0], rng));
const T = { poolA: pool.map((s) => s[0]), poolB: pool.map((s) => s[1]), testA: test.map((s) => s[0]), testB: test.map((s) => s[1]), pre: splits.map((s) => s[0]), suf: splits.map((s) => s[1]), cor1, cor2 };
const E = { A: {}, B: {} };
for (const [who, e] of [['A', eA], ['B', eB]]) for (const k of Object.keys(T)) E[who][k] = await e(T[k]);
const data = {
  poolA: [...E.A.poolA, ...E.A.poolB], poolB: [...E.B.poolA, ...E.B.poolB],
  testA: E.A.testA, testB: E.B.testB,
  anchorsByMode: { good: { A: E.A.poolA, B: E.B.poolB }, split: { A: E.A.pre, B: E.B.suf }, corrupt: { A: E.A.cor1, B: E.B.cor2 } },
};
const k = Number(process.env.K || 24);
const counts = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, N_POOL];
const curve = K.curve(data, counts, { k, reps: 12, seed: 7 });
const full = K.fitStitch({ poolA: data.poolA, poolB: data.poolB, anchorsA: data.anchorsByMode.good.A, anchorsB: data.anchorsByMode.good.B, k });
const rep = K.alignReport(full, data.testA, data.testB);
const perm = K.sampleIdx(N_POOL, N_POOL, K.mulberry32(5));
const shuf = K.fitStitch({ poolA: data.poolA, poolB: data.poolB, anchorsA: data.anchorsByMode.good.A, anchorsB: perm.map((i) => data.anchorsByMode.good.B[i]), k });
const pcaA = K.pcaFit(data.poolA, k);
const ceil = K.retrievalScore(K.pcaProject(pcaA, E.A.testB), K.pcaProject(pcaA, E.A.testA));
const out = { A, B, k, nPool: N_POOL, nTest: test.length, dimA: data.poolA[0].length, dimB: data.poolB[0].length, counts, curve,
  fullGood: { rank: full.rank, k: full.k, ...rep }, shuffledControl: K.alignReport(shuf, data.testA, data.testB).after, withinModelCeiling: ceil,
  secs: (Date.now() - t0) / 1000, at: new Date().toISOString(), runtime: 'node ' + process.version + ' · onnxruntime-node (CPU, fp32)' };
fs.writeFileSync(OUT, JSON.stringify(out, null, 1));
const f = (x) => (100 * x).toFixed(1);
console.log(`${A} → ${B} k=${k} dims ${out.dimA}/${out.dimB}`);
console.log('72 good anchors: before top1', f(rep.before.top1), 'after', f(rep.after.top1), 'mrr', rep.after.mrr.toFixed(3), 'cka', rep.cka.toFixed(3), 'rank', full.rank);
console.log('shuffled', f(out.shuffledControl.top1), ' ceiling', f(ceil.top1));
for (const m of Object.keys(curve)) console.log(m.padEnd(8), curve[m].map((r) => `${r.n}:${f(r.top1)}`).join('  '));
