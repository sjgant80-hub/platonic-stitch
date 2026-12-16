// build.mjs — assemble index.html from page/{template.html,style.css,body.html,app.js,walk.html} + the gated kernels + data.
// Deterministic: same inputs → same bytes (test/page.test.mjs rebuilds and demands equality). Run: node scripts/build.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const R = (f) => fs.readFileSync(path.join(ROOT, f), 'utf8');
const jsonSafe = (o) => JSON.stringify(o).replace(/</g, '\\u003c').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');

export async function build() {
  const { SCENES, N_POOL, TEST_START } = await import(pathToFileURL(path.join(ROOT, 'data/scenes.mjs')).href);
  const { MODELS, DEFAULT_A, DEFAULT_B } = await import(pathToFileURL(path.join(ROOT, 'data/models.mjs')).href);
  const kernel = R('src/kernel.mjs'), brochure = R('src/brochure.mjs');
  for (const [n, s] of [['kernel', kernel], ['brochure', brochure]]) {
    if (/<\/script|<!--/i.test(s)) throw new Error(n + ' contains a sequence that would break an inline script element');
    if (s.includes('\r')) throw new Error(n + ' has CR characters; the gate hashes bytes — keep LF');
  }
  const gate = JSON.parse(R('out/gate.json')), ref = JSON.parse(R('out/reference-run.json'));
  const pc = (x) => (100 * x).toFixed(1) + '%', G = ref.fullGood, last = (k) => ref.curve[k].find((p) => p.n === ref.nPool);
  const SRC = 'https://github.com/sjgant80-hub/platonic-stitch/blob/main/out/', FC = 'https://sjgant80-hub.github.io/femto-cube/';
  const stat = (n, lab, href, text) => `<div class="stat${n.replace(/<[^>]+>/g, '').length > 10 ? ' long' : ''}"><div class="n">${n}</div><div class="lab">${lab}</div><a class="src" href="${href}" rel="noopener">${text}</a></div>`;
  const receipts = [
    stat(`<span class="was">${pc(G.before.top1)}</span><span class="arrow">→</span><span class="now">${pc(G.after.top1)}</span>`, `<b>Top-1 retrieval</b> before and after one rotation, ${ref.nPool} anchor pairs, ${ref.nTest} held-out scenes`, SRC + 'reference-run.json', 'out/reference-run.json'),
    stat(`<span class="now">${pc(last('good').top1)}</span> <span class="was">vs ${pc(last('split').top1)}</span>`, `<b>Good views vs prefix→continuation</b> as anchors, at ${ref.nPool} pairs`, SRC + 'reference-run.json', 'out/reference-run.json'),
    stat(`<span class="now">${pc(ref.shuffledControl.top1)}</span>`, '<b>Shuffled pairings</b> stay at chance: the control that shows the rotation is real', SRC + 'reference-run.json', 'out/reference-run.json'),
    stat(`<span class="now">${pc(ref.withinModelCeiling.top1)}</span>`, '<b>The ceiling</b>: one encoder matching its own two views', SRC + 'reference-run.json', 'out/reference-run.json'),
    stat(`<span class="now">${gate.killed}/${gate.total}</span>`, `<b>Planted bugs caught</b> in the kernel and cost organ; ${gate.survived} survived, ${gate.ignored} reviewed as equivalent`, SRC + 'gate.json', 'out/gate.json'),
    stat('<span class="bad">245 = 245</span>', '<b>Our own negative.</b> In femto-cube round 7 the same rotation tied a plain vote', FC, 'femto-cube'),
  ].join('\n');
  const row = (cls, d, name, meas, tag, tcls) => `<div class="srow${cls}"><div class="d">${d}</div><div class="nm"><b>${name}</b><span>${meas}</span><span class="tag ${tcls}">${tag}</span></div></div>`;
  const stack = [
    row('', 'RUN', 'One rotation joins two separately trained encoders', `${pc(G.before.top1)} → ${pc(G.after.top1)} top-1`, 'run here', 'cy'),
    row('', 'RUN', 'Shuffled pairings stay at chance', pc(ref.shuffledControl.top1) + ' top-1', 'run here', 'cy'),
    row('', 'RUN', 'Good views beat prefix→continuation at 72 anchors', `${pc(last('good').top1)} vs ${pc(last('split').top1)}`, 'run here', 'cy'),
    row('', 'RUN', 'Corrupted copies also align at this scale', pc(last('corrupt').top1) + ' top-1', 'control', 'cy'),
    row('', 'GATE', 'The kernel is mutation-gated and fuzzed', `${gate.killed} of ${gate.total} killed · ${gate.survived} survived`, 'clean', 'cy'),
    row(' red', 'FAIL', 'femto-cube round 7: the rotation-stitch tied a vote', '245 = 245 · bar +12', 'red, kept', 'rd'),
    row(' gold', 'PAPER', 'Good views need 42× fewer samples at research scale', 'cited from the paper, not run here', 'cited', 'gd'),
    row(' gold', 'PAPER', 'A 109M text JEPA beats language models up to 72B', 'cited from the paper, not run here', 'cited', 'gd'),
  ].join('\n');
  let walk = fs.existsSync(path.join(ROOT, 'page/walk.html')) ? R('page/walk.html') : '<p class="mut">(walkthrough pending)</p>';
  let body = R('page/body.html')
    .replace('{{WALK}}', () => walk)
    .replace('{{GATE_KILLED}}', String(gate.killed)).replace('{{GATE_TOTAL}}', String(gate.total))
    .replace('{{GATE_SURV}}', String(gate.survived)).replace('{{GATE_IGN}}', String(gate.ignored)).replace('{{GATE_FUZZ}}', String(gate.fuzzFns));
  body = body.replace('{{RECEIPTS}}', () => receipts).replace('{{STACK}}', () => stack);
  const mod = (ns, file) => { const names = [...R(file).matchAll(/^export (?:async )?(?:function|const|let|class) (\w+)/gm)].map((m) => m[1]); const code = R(file).split('\n').filter((l) => !l.startsWith('export default ')).join('\n').replace(/^export /gm, '').trim(); return `const ${ns} = (() => {\n${code}\nreturn { ${names.join(', ')} };\n})();`; };
  let html = R('page/template.html');
  const fill = (k, v) => { html = html.replace('{{' + k + '}}', () => v); };
  fill('CSS', R('page/style.css').trimEnd());
  fill('BODY', body.trimEnd());
  fill('KERNEL', kernel); fill('BROCHURE', brochure);
  fill('SCENES', jsonSafe({ scenes: SCENES, nPool: N_POOL, testStart: TEST_START, defaultA: DEFAULT_A, defaultB: DEFAULT_B }));
  fill('MODELS', jsonSafe(MODELS)); fill('GATE', jsonSafe(gate)); fill('REF', jsonSafe(ref));
  fill('HOUSE', mod('CRYSTAL', 'kit/crystal.js') + '\n' + mod('HOUSE', 'kit/house.js') + '\n' + R('page/house-init.js').trimEnd());
  fill('APP', R('page/app.js').trimEnd());
  return html;
}
if (import.meta.url === pathToFileURL(process.argv[1] || '').href) {
  const html = await build();
  fs.writeFileSync(path.join(ROOT, 'index.html'), html);
  console.log(`index.html written: ${html.length} bytes`);
}
