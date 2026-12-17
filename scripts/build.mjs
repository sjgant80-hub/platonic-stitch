// build.mjs — assemble index.html from page/{template.html,style.css,body.html,app.js,walk.html} + the gated kernels + data.
// Deterministic: same inputs → same bytes (test/page.test.mjs rebuilds and demands equality). Run: node scripts/build.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { samplesToReach } from '../src/analysis.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const R = (f) => fs.readFileSync(path.join(ROOT, f), 'utf8');
const jsonSafe = (o) => JSON.stringify(o).replace(/</g, '\\u003c').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');

// ---- receipts and the claim stack, computed from the records (never typed in) ---------------------------------------------------
const SRC = 'https://github.com/sjgant80-hub/platonic-stitch/blob/main/out/', FC = 'https://sjgant80-hub.github.io/femto-cube/';
const pc = (x) => (100 * x).toFixed(1) + '%', f2 = (x) => x.toFixed(2), f3 = (x) => x.toFixed(3);
const stat = (n, lab, href, text) => `<div class="stat${n.replace(/<[^>]+>/g, '').length > 10 ? ' long' : ''}"><div class="n">${n}</div><div class="lab">${lab}</div>${href ? `<a class="src" href="${href}" rel="noopener">${text}</a>` : '<span class="src">sealing now</span>'}</div>`;
const row = (cls, d, name, meas, tag, tcls) => `<div class="srow${cls}"><div class="d">${d}</div><div class="nm"><b>${name}</b><span>${meas}</span><span class="tag ${tcls}">${tag}</span></div></div>`;
// the four pre-registered claims (CLAIMS.md), decided from the sealed record
export function verdicts(s) {
  const last = (r) => s.curves[r].at(-1), others = ['bad', 'prefix', 'nt'], n = s.config.modelSeeds.length;
  const every = (key, cmp) => others.every((o) => Array.from({ length: n }, (_, i) => cmp(last('good')[key][i], last(o)[key][i])).every(Boolean));
  const s1 = every('perSeed', (g, o) => g > o), s2 = every('residualPerSeed', (g, o) => g < o);
  const ratio = s.sampleRatio.nt, s3 = !!ratio && ratio.ratio !== null && ratio.ratio >= 3 && ratio.bound !== 'atMost';
  const cap = s.captioner['text-good|pairs-' + s.config.nVal], s4 = !!cap && cap.exact >= 3 * s.captionerChance.exact;
  return { s1, s2, s3, s4 };
}
// the paper's definition: the alignment the slow regime ends at, and the items good views need to reach it (a lower bound if they were already there at the first checkpoint)
export function paperRatio(s, key) {
  const r = s.sampleRatio[key], g = s.curves.good; if (!r || !g.length) return null;
  const fast = samplesToReach(g.map((p) => ({ samples: p.samples, value: p.mutual })), r.level); if (!fast) return null;
  return { ratio: r.finalSamples / fast.samples, bound: fast.bound === 'atMost' ? 'atLeast' : 'exact', level: r.level, finalSamples: r.finalSamples, fastSamples: fast.samples };
}
function houseFacts(gate, ref, s) {
  const gk = stat(`<span class="now">${gate.killed}/${gate.total}</span>`, `<b>Planted bugs caught</b> across all kernels; ${gate.survived} survived, ${gate.ignored} reviewed as equivalent`, SRC + 'gate.json', 'out/gate.json');
  const fc = stat('<span class="bad">245 = 245</span>', '<b>Our own negative.</b> In femto-cube round 7 the same rotation tied a plain vote', FC, 'femto-cube');
  const cited = [row(' gold', 'PAPER', 'Good views need 42× fewer samples at research scale', 'cited from the paper, not run here', 'cited', 'gd'), row(' gold', 'PAPER', 'A 109M text JEPA beats language models up to 72B', 'cited from the paper, not run here', 'cited', 'gd')];
  const femto = row(' red', 'FAIL', 'femto-cube round 7: the rotation-stitch tied a vote', '245 = 245 · bar +12', 'red, kept', 'rd');
  const G = ref.fullGood, bridgeRows = [row('', 'RUN', 'One rotation joins two pretrained encoders', `${pc(G.before.top1)} → ${pc(G.after.top1)} top-1 (reference run)`, 'run here', 'cy'), row('', 'RUN', 'Shuffled pairings stay at chance', pc(ref.shuffledControl.top1) + ' top-1', 'run here', 'cy')];
  if (!s) return { receipts: [stat('<span class="wait">…</span>', '<b>The sealed run</b> of the JEPA lab', '', ''), gk, fc].join('\n'), stack: [row(' gold', 'SEAL', 'The sealed run of the JEPA lab', 'sealing now', 'sealing', 'gd'), ...bridgeRows, row('', 'GATE', 'The kernels are mutation-gated and fuzzed', `${gate.killed} of ${gate.total} killed · ${gate.survived} survived`, 'clean', 'cy'), femto, ...cited].join('\n') };
  const g = s.curves.good.at(-1), nt = s.curves.nt.at(-1), bad = s.curves.bad.at(-1), pf = s.curves.prefix.at(-1), v = verdicts(s), ratio = s.sampleRatio.nt, end = paperRatio(s, 'nt'), cap16 = s.captioner['text-good|pairs-16'], cap300 = s.captioner['text-good|pairs-' + s.config.nVal];
  const ratioText = ratio && ratio.ratio !== null ? `${ratio.bound === 'atMost' ? '≤ ' : ratio.bound === 'atLeast' ? '≥ ' : ''}${ratio.ratio.toFixed(1)}×` : 'n/a';
  const receipts = [
    stat(`<span class="was">${pc(nt.mutual)}</span><span class="arrow">→</span><span class="now">${pc(g.mutual)}</span>`, `<b>Mutual 10-NN with the image encoder</b>, next-token vs good views, end of training, ${s.config.modelSeeds.length} seeds`, SRC + 'sealed-run.json', 'out/sealed-run.json'),
    stat(`<span class="was">${f2(nt.residual)}</span><span class="arrow">→</span><span class="now">${f2(g.residual)}</span>`, '<b>Residual after ONE rotation</b>, next-token vs good views (0 = the same up to a rotation, 1 = unrelated)', SRC + 'sealed-run.json', 'out/sealed-run.json'),
    stat(`<span class="now">${ratioText}</span>`, `<b>Fewer items</b> for good views to reach next-token's best alignment (${pc(nt.mutual)}, against ${pc(s.untrained.nt)} untrained). At 1,800 scenes and 3,000 steps; not the paper's 42×`, SRC + 'sealed-run.json', 'out/sealed-run.json'),
    stat(`<span class="now">${pc(cap300.exact)}</span> <span class="was">vs ${pc(s.captionerChance.exact)}</span>`, `<b>The one-rotation captioner</b>: exact scene retrieved, rotation fitted on ${s.config.nVal} pairs (chance beside it)`, SRC + 'sealed-run.json', 'out/sealed-run.json'),
    gk, fc,
  ].join('\n');
  const claim = (ok, name, meas) => row(ok ? '' : ' red', ok ? 'RUN' : 'FAIL', name, meas, ok ? 'passed' : 'failed, kept', ok ? 'cy' : 'rd');
  const stack = [
    claim(v.s1, 'S1 · good views align better than every other regime, in every seed', `mutual 10-NN ${pc(g.mutual)} vs ${pc(bad.mutual)} masked, ${pc(pf.mutual)} prefix, ${pc(nt.mutual)} next-token`),
    claim(v.s2, 'S2 · lower residual after one rotation, in every seed', `${f2(g.residual)} vs ${f2(bad.residual)} / ${f2(pf.residual)} / ${f2(nt.residual)}`),
    claim(v.s3, 'S3 · at least 3× fewer items to reach next-token\'s alignment', ratio && ratio.ratio !== null ? `${ratioText} to reach ${pc(ratio.level)}; ${end ? end.ratio.toFixed(0) + '× against next-token\'s whole budget' : ''} (1,800 scenes, 3,000 steps)` : 'never reached'),
    claim(v.s4, 'S4 · the one-rotation captioner is at least 3× chance', `${pc(cap300.exact)} exact vs ${pc(s.captionerChance.exact)} chance; ${pc(cap16.exact)} with 16 pairs`),
    row('', 'RUN', 'Untrained encoders: where each regime starts', `good ${pc(s.untrained.good)} · masked ${pc(s.untrained.bad)} · next-token ${pc(s.untrained.nt)} mutual 10-NN`, 'exploratory', 'cy'),
    row('', 'RUN', 'The critique: same-regime seeds vs cross-modal residual', `text-good seed to seed ${f2(s.crossSeed['text-good'].residual)} · cross-modal ${f2(g.residual)}`, 'exploratory', 'cy'),
    row('', 'RUN', 'A rotation found with no pair', `R@1 ${pc(s.pairFree['text-good'].r1)} vs chance ${pc(s.pairFreeChance.r1)}`, 'exploratory', 'cy'),
    ...bridgeRows,
    row('', 'GATE', 'The kernels are mutation-gated and fuzzed', `${gate.killed} of ${gate.total} killed · ${gate.survived} survived`, 'clean', 'cy'),
    femto, ...cited,
  ].join('\n');
  return { receipts, stack };
}

export async function build() {
  const { SCENES, N_POOL, TEST_START } = await import(pathToFileURL(path.join(ROOT, 'data/scenes.mjs')).href);
  const { MODELS, DEFAULT_A, DEFAULT_B } = await import(pathToFileURL(path.join(ROOT, 'data/models.mjs')).href);
  const kernel = R('src/kernel.mjs'), brochure = R('src/brochure.mjs'), gpu = R('page/gpu.mjs');
  const MODS = ['world', 'nn', 'jepa', 'align', 'analysis', 'train'], mods = Object.fromEntries(MODS.map((m) => [m, R(`src/${m}.mjs`)]));
  for (const [n, s] of [['kernel', kernel], ['brochure', brochure], ['gpu', gpu], ...Object.entries(mods)]) {
    if (/<\/script|<!--/i.test(s)) throw new Error(n + ' contains a sequence that would break an inline script element');
    if (s.includes('\r')) throw new Error(n + ' has CR characters; the gate hashes bytes — keep LF');
  }
  const gate = JSON.parse(R('out/gate.json')), ref = JSON.parse(R('out/reference-run.json'));
  const sealed = fs.existsSync(path.join(ROOT, 'out/sealed-run.json')) ? JSON.parse(R('out/sealed-run.json')) : null;
  const { receipts, stack } = houseFacts(gate, ref, sealed);
  let walk = fs.existsSync(path.join(ROOT, 'page/walk.html')) ? R('page/walk.html') : '<p class="mut">(walkthrough pending)</p>';
  let body = R('page/body.html')
    .replace('{{WALK}}', () => walk)
    .replace('{{GATE_KILLED}}', String(gate.killed)).replace('{{GATE_TOTAL}}', String(gate.total))
    .replace('{{GATE_SURV}}', String(gate.survived)).replace('{{GATE_IGN}}', String(gate.ignored)).replace('{{GATE_FUZZ}}', String(gate.fuzzFns));
  const ps = JSON.parse(R('SEAL.json')).postSeal, hc = ps ? Object.values(ps.hardeningCheck || {}) : [];
  const postSeal = ps ? `After the sealed run was trained, the hostile-input fuzz found that the public edge of four kernels threw on malformed input, and that whitening 300 rows took seconds. The edge now returns null instead, whitening takes the covariance route for tall data, and every changed file was re-gated. ${hc.filter((r) => r.identical).length} of the sealed trainings were re-run with the changed kernels and are bit-identical to the sealed features${Number.isFinite(ps.rescoreMaxAbsDiff) ? `; the scorer re-run with them reproduces every recorded number to within ${ps.rescoreMaxAbsDiff.toExponential(1)}` : ''} (SEAL.json, postSeal).` : 'The kernels are exactly the sealed ones.';
  body = body.replace('{{POSTSEAL}}', () => postSeal);
  body = body.replace('{{RECEIPTS}}', () => receipts).replace('{{STACK}}', () => stack);
  const mod = (ns, file) => { const names = [...R(file).matchAll(/^export (?:async )?(?:function|const|let|class) (\w+)/gm)].map((m) => m[1]); const code = R(file).split('\n').filter((l) => !l.startsWith('export default ')).join('\n').replace(/^export /gm, '').trim(); return `const ${ns} = (() => {\n${code}\nreturn { ${names.join(', ')} };\n})();`; };
  let html = R('page/template.html');
  const fill = (k, v) => { html = html.replace('{{' + k + '}}', () => v); };
  fill('CSS', R('page/style.css').trimEnd());
  fill('BODY', body.trimEnd());
  fill('KERNEL', kernel); fill('BROCHURE', brochure); fill('GPU', gpu);
  fill('MODULES', MODS.map((m) => `<script type="text/plain" id="${m}-src">${mods[m]}</script>`).join('\n'));
  fill('SEALED', jsonSafe(sealed));
  fill('SCENES', jsonSafe({ scenes: SCENES, nPool: N_POOL, testStart: TEST_START, defaultA: DEFAULT_A, defaultB: DEFAULT_B }));
  fill('MODELS', jsonSafe(MODELS)); fill('GATE', jsonSafe(gate)); fill('REF', jsonSafe(ref));
  fill('HOUSE', mod('CRYSTAL', 'kit/crystal.js') + '\n' + mod('HOUSE', 'kit/house.js') + '\n' + R('page/house-init.js').trimEnd());
  fill('APP', ['app.js', 'lab.js', 'own.js'].map((f) => R('page/' + f).trimEnd()).join('\n\n'));
  return html;
}
if (import.meta.url === pathToFileURL(process.argv[1] || '').href) {
  const html = await build();
  fs.writeFileSync(path.join(ROOT, 'index.html'), html);
  console.log(`index.html written: ${html.length} bytes`);
}
