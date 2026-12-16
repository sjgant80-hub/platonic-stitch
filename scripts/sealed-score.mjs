// sealed-score.mjs — score the sealed runs: node scripts/sealed-score.mjs → out/sealed-run.json (compact; raw features stay in out/sealed-raw).
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import * as T from '../src/train.mjs';
import * as A from '../src/align.mjs';
import * as S from '../src/analysis.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const cfg = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/sealed-config.json'), 'utf8'));
const sha = (b) => crypto.createHash('sha256').update(b).digest('hex');
const f32 = (s) => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const world = T.makeWorld(cfg.worldSeed, cfg.nVal, cfg.nTest);
const raw = {}, hashes = {};
for (const seed of cfg.modelSeeds) for (const [m, r] of cfg.runs) {
  const f = path.join(ROOT, `out/sealed-raw/${m}-${r}-s${seed}.json`), body = fs.readFileSync(f, 'utf8'); hashes[`${m}-${r}-s${seed}`] = sha(body).slice(0, 16);
  const j = JSON.parse(body); raw[`${m}-${r}-${seed}`] = { ...j, checkpoints: j.checkpoints.map((c) => ({ ...c, val: f32(c.val), test: f32(c.test) })) };
}
const D = raw[`image-good-${cfg.modelSeeds[0]}`].feat, KP = cfg.kPrimary, rep = (a, b, k) => A.rotationReport(a.val, b.val, a.test, b.test, D, D, k);
const final = (m, r, s) => raw[`${m}-${r}-${s}`].checkpoints.at(-1), at = (m, r, s) => raw[`${m}-${r}-${s}`].checkpoints;
const out = { design: cfg.design, config: cfg, kernelHashes: {}, rawHashes: hashes, at: new Date().toISOString() };
for (const f of fs.readdirSync(path.join(ROOT, 'src'))) out.kernelHashes[f] = sha(fs.readFileSync(path.join(ROOT, 'src', f))).slice(0, 16);

// 1 · the curves: each text regime against the (final) good-view image encoder of the SAME seed, vs samples seen
out.curves = {};
for (const [m, r] of cfg.runs.filter(([mm]) => mm === 'text')) {
  out.curves[r] = at('text', r, cfg.modelSeeds[0]).map((c, ci) => ({ c, ci })).filter(({ c }) => c.step > 0).map(({ c, ci }) => {
    const row = { step: c.step, samples: c.samples, observations: c.observations };
    const per = cfg.modelSeeds.map((s) => { const ck = at('text', r, s)[ci], im = final('image', 'good', s), x = rep(im, ck, KP); const byK = {}; for (const k of cfg.kReport) { const q = rep(im, ck, k); byK[k] = q.residual; } return { mutual: x.mutual, r1: x.r1, r5: x.r5, residual: x.residual, byK }; });
    row.mutual = S.mean(per.map((p) => p.mutual)); row.mutualSd = S.sd(per.map((p) => p.mutual));
    row.r1 = S.mean(per.map((p) => p.r1)); row.r5 = S.mean(per.map((p) => p.r5)); row.residual = S.mean(per.map((p) => p.residual)); row.residualSd = S.sd(per.map((p) => p.residual));
    row.residualByK = Object.fromEntries(cfg.kReport.map((k) => [k, S.mean(per.map((p) => p.byK[k]))]));
    row.perSeed = per.map((p) => p.mutual); row.residualPerSeed = per.map((p) => p.residual);
    return row;
  });
}
// 1b · the untrained baseline: the same encoders at step 0 (random weights), against the same trained good-view image encoder
out.untrained = {};
for (const [m, r] of cfg.runs.filter(([mm]) => mm === 'text')) out.untrained[r] = S.mean(cfg.modelSeeds.map((s) => rep(final('image', 'good', s), at('text', r, s)[0], KP).mutual));
out.untrainedResidual = {};
for (const [m, r] of cfg.runs.filter(([mm]) => mm === 'text')) out.untrainedResidual[r] = S.mean(cfg.modelSeeds.map((s) => rep(final('image', 'good', s), at('text', r, s)[0], KP).residual));
// 2 · samples needed: the toy-scale analogue of the paper's 42×. Level = where next-token ends; also where each bad regime ends.
const curve = (r, key) => out.curves[r].map((p) => ({ samples: p.samples, value: p[key] })), cap = (r) => out.curves[r].at(-1);
out.sampleRatio = {};
for (const [slow, label] of [['nt', 'next-token'], ['bad', 'bad-view JEPA (masked spans)'], ['prefix', 'prefix→continuation JEPA']]) {
  const level = cap(slow).mutual, rr = S.sampleRatio(curve(slow, 'mutual'), curve('good', 'mutual'), level);
  out.sampleRatio[slow] = { label, level, finalSamples: cap(slow).samples, ...(rr || { ratio: null, bound: null }) };
  // the same on captions consumed (a good-view item reads two captions, the others one)
  const obs = (r) => out.curves[r].map((p) => ({ samples: p.observations, value: p.mutual })), rr2 = S.sampleRatio(obs(slow), obs('good'), level);
  out.sampleRatio[slow].captions = rr2 || { ratio: null, bound: null };
}
// 3 · the 2×2 at the end of training: image {good,bad} × text {good,bad,prefix,nt}
out.final = {};
for (const im of ['good', 'bad']) for (const tx of ['good', 'bad', 'prefix', 'nt']) {
  const per = cfg.modelSeeds.map((s) => rep(final('image', im, s), final('text', tx, s), KP));
  out.final[`image-${im}|text-${tx}`] = { mutual: S.mean(per.map((p) => p.mutual)), mutualSd: S.sd(per.map((p) => p.mutual)), residual: S.mean(per.map((p) => p.residual)), residualSd: S.sd(per.map((p) => p.residual)), r1: S.mean(per.map((p) => p.r1)), r5: S.mean(per.map((p) => p.r5)) };
}
// 4 · seed-to-seed agreement of the SAME regime (the critique's question: are minimisers a single rotation orbit in practice?)
out.crossSeed = {};
for (const [m, r] of cfg.runs) {
  const pairs = []; for (let i = 0; i < cfg.modelSeeds.length; i++) for (let j = i + 1; j < cfg.modelSeeds.length; j++) pairs.push(rep(final(m, r, cfg.modelSeeds[i]), final(m, r, cfg.modelSeeds[j]), KP));
  out.crossSeed[`${m}-${r}`] = { mutual: S.mean(pairs.map((p) => p.mutual)), residual: S.mean(pairs.map((p) => p.residual)), r1: S.mean(pairs.map((p) => p.r1)) };
}
// 5 · how many pairs fix the rotation (frame) — text-good vs image-good
out.pairCurve = {};
for (const tx of ['good', 'nt']) {
  const per = cfg.modelSeeds.map((s) => { const im = final('image', 'good', s), t = final('text', tx, s); return A.pairCurve(im.val, t.val, im.test, t.test, D, D, KP, cfg.pairCounts); });
  out.pairCurve[tx] = cfg.pairCounts.map((n) => ({ n, residual: S.mean(per.map((c) => (c.find((q) => q.n === n) || {}).residual)), r1: S.mean(per.map((c) => (c.find((q) => q.n === n) || {}).r1)) }));
}
// 6 · showcase: the captioner made of ONE rotation (image → retrieved caption; scored against the scene it was retrieved for)
out.captioner = {};
for (const tx of ['good', 'bad', 'prefix', 'nt']) for (const n of [16, cfg.nVal]) {
  const per = cfg.modelSeeds.map((s) => { const im = final('image', 'good', s), t = final('text', tx, s); return A.retrievalCaptioner(im.val, t.val, im.test, t.test, D, D, KP, Array.from(world.test.states), Array.from(world.test.states), n); });
  out.captioner[`text-${tx}|pairs-${n}`] = { exact: S.mean(per.map((p) => p.exact)), attr: S.mean(per.map((p) => p.attr)) };
}
out.captionerChance = { exact: 1 / cfg.nTest };
// 7 · showcase: a rotation with NO pair at all
out.pairFree = {};
for (const tx of ['good', 'bad', 'prefix', 'nt']) {
  const per = cfg.modelSeeds.map((s) => { const im = final('image', 'good', s), t = final('text', tx, s); return A.pairFreeScore(im.val, t.val, im.test, t.test, D, D, KP, { iters: 25 }); });
  out.pairFree[`text-${tx}`] = { r1: S.mean(per.map((p) => p.r1)), r5: S.mean(per.map((p) => p.r5)), residual: S.mean(per.map((p) => p.residual)) };
}
out.pairFreeChance = { r1: 1 / cfg.nTest };
out.timing = Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, Math.round(v.secs)]));
fs.writeFileSync(path.join(ROOT, 'out/sealed-run.json'), JSON.stringify(out, null, 1));
console.log('scored', Object.keys(raw).length, 'runs → out/sealed-run.json');
