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
  const kernel = R('src/kernel.mjs'), brochure = R('src/brochure.mjs'), gpu = R('page/gpu.mjs');
  const MODS = ['world', 'nn', 'jepa', 'align', 'analysis', 'train'], mods = Object.fromEntries(MODS.map((m) => [m, R(`src/${m}.mjs`)]));
  for (const [n, s] of [['kernel', kernel], ['brochure', brochure], ['gpu', gpu], ...Object.entries(mods)]) {
    if (/<\/script|<!--/i.test(s)) throw new Error(n + ' contains a sequence that would break an inline script element');
    if (s.includes('\r')) throw new Error(n + ' has CR characters; the gate hashes bytes — keep LF');
  }
  const gate = JSON.parse(R('out/gate.json')), ref = JSON.parse(R('out/reference-run.json'));
  const sealed = fs.existsSync(path.join(ROOT, 'out/sealed-run.json')) ? JSON.parse(R('out/sealed-run.json')) : null;
  let walk = fs.existsSync(path.join(ROOT, 'page/walk.html')) ? R('page/walk.html') : '<p class="mut">(walkthrough pending)</p>';
  let body = R('page/body.html')
    .replace('{{WALK}}', () => walk)
    .replace('{{GATE_KILLED}}', String(gate.killed)).replace('{{GATE_TOTAL}}', String(gate.total))
    .replace('{{GATE_SURV}}', String(gate.survived)).replace('{{GATE_IGN}}', String(gate.ignored)).replace('{{GATE_FUZZ}}', String(gate.fuzzFns));
  let html = R('page/template.html');
  const fill = (k, v) => { html = html.replace('{{' + k + '}}', () => v); };
  fill('CSS', R('page/style.css').trimEnd());
  fill('BODY', body.trimEnd());
  fill('KERNEL', kernel); fill('BROCHURE', brochure); fill('GPU', gpu);
  fill('MODULES', MODS.map((m) => `<script type="text/plain" id="${m}-src">${mods[m]}</script>`).join('\n'));
  fill('SEALED', jsonSafe(sealed));
  fill('SCENES', jsonSafe({ scenes: SCENES, nPool: N_POOL, testStart: TEST_START, defaultA: DEFAULT_A, defaultB: DEFAULT_B }));
  fill('MODELS', jsonSafe(MODELS)); fill('GATE', jsonSafe(gate)); fill('REF', jsonSafe(ref));
  fill('APP', ['app.js', 'lab.js', 'own.js'].map((f) => R('page/' + f).trimEnd()).join('\n\n'));
  return html;
}
if (import.meta.url === pathToFileURL(process.argv[1] || '').href) {
  const html = await build();
  fs.writeFileSync(path.join(ROOT, 'index.html'), html);
  console.log(`index.html written: ${html.length} bytes`);
}
