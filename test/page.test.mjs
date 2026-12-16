// The live page is a build product and a promise. These tests: rebuild it and demand byte equality (the page IS the
// source), prove the kernel inside it is byte-identical to the gated file, and run the UI gate (dead controls, undefined
// CSS vars, broken anchors, a11y, honesty strings, no cosmology, no PII, no fabricated research numbers).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from '../scripts/build.mjs';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const R = (f) => fs.readFileSync(path.join(ROOT, f), 'utf8');
const html = R('index.html');
const body = R('page/body.html'), app = ['app.js', 'lab.js', 'own.js'].map((f) => R('page/' + f)).join('\n'), css = R('page/style.css');
const ids = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]));

test('index.html is the fixpoint of scripts/build.mjs', async () => { assert.equal(await build(), html); });

test('every kernel inside the page is byte-identical to the gated file', () => {
  const grab = (id) => { const m = html.match(new RegExp(`<script type="text/plain" id="${id}">([\\s\\S]*?)</script>`)); assert.ok(m, id); return m[1]; };
  for (const m of ['kernel', 'brochure', 'world', 'nn', 'jepa', 'align', 'analysis', 'train']) assert.equal(grab(`${m}-src`), R(`src/${m}.mjs`), m);
  assert.equal(grab('gpu-src'), R('page/gpu.mjs'));
  assert.ok(!R('src/kernel.mjs').includes('\r'));
  for (const m of ['kernel', 'world', 'nn', 'jepa', 'align', 'analysis', 'train', 'brochure']) assert.ok(!/\bfetch\b|XMLHttpRequest|document\.|window\.|navigator|import\(|localStorage/.test(R(`src/${m}.mjs`).replace(/\/\/.*$/gm, '')), m + ' is pure: no I/O, no DOM');
});

test('embedded data blocks equal their sources', () => {
  const j = (id) => JSON.parse(html.match(new RegExp(`id="${id}">([\\s\\S]*?)</script>`))[1]);
  assert.deepEqual(j('gate-json'), JSON.parse(R('out/gate.json')));
  assert.deepEqual(j('ref-json'), JSON.parse(R('out/reference-run.json')));
  assert.deepEqual(j('sealed-json'), fs.existsSync(path.join(ROOT, 'out/sealed-run.json')) ? JSON.parse(R('out/sealed-run.json')) : null);
  assert.equal(j('scenes-json').scenes.length, 112);
});

test('every CSS variable used is defined', () => {
  const defined = new Set([...css.matchAll(/--([a-z0-9-]+)\s*:/g)].map((m) => m[1]));
  const used = new Set([...(css + body + app).matchAll(/var\(--([a-z0-9-]+)/g)].map((m) => m[1]));
  for (const u of used) assert.ok(defined.has(u), 'undefined CSS var --' + u);
});

test('no dead controls: every id the script touches exists; every static button/input is wired', () => {
  const touched = new Set([...app.matchAll(/\$\('#([A-Za-z0-9_-]+)'\)/g)].map((m) => m[1]));
  for (const id of touched) assert.ok(ids.has(id), `script refers to #${id}, which is not on the page`);
  for (const m of body.matchAll(/<button\b[^>]*>/g)) {
    const id = (m[0].match(/\sid="([^"]+)"/) || [])[1];
    assert.ok(id, 'button without id (cannot be wired): ' + m[0]);
    assert.ok(app.includes(`'#${id}'`), `button #${id} is never referenced by the script`);
  }
  for (const m of body.matchAll(/<(input|select|textarea)\b[^>]*\sid="([^"]+)"/g)) assert.ok(app.includes(`'#${m[2]}'`) || new RegExp(`\\b${m[2]}:`).test(app), `control #${m[2]} is never read by the script`);
});

test('anchors and links resolve; external links are https + noopener', () => {
  for (const m of html.matchAll(/href="#([^"]+)"/g)) assert.ok(ids.has(m[1]), 'broken in-page link #' + m[1]);
  for (const m of body.matchAll(/<a\b[^>]*href="(https?:[^"]+)"[^>]*>/g)) { assert.match(m[1], /^https:/); assert.match(m[0], /rel="noopener"/, m[0]); }
  const hosts = new Set([...body.matchAll(/href="https:\/\/([^/"]+)/g)].map((m) => m[1]));
  for (const h of hosts) assert.ok(['arxiv.org', 'github.com', 'sjgant80-hub.github.io'].includes(h), 'unexpected external host ' + h);
});

test('accessibility basics', () => {
  assert.match(html, /<html lang="en">/);
  assert.equal((body.match(/<h1\b/g) || []).length, 1);
  for (const m of body.matchAll(/<(input|select|textarea)\b[^>]*>/g)) {
    const id = (m[0].match(/\sid="([^"]+)"/) || [])[1];
    assert.ok(body.includes(`for="${id}"`) || /aria-label=/.test(m[0]), `#${id} has no label`);
  }
  for (const m of body.matchAll(/<svg\b[^>]*>/g)) assert.ok(/role="img"/.test(m[0]) && /aria-label|aria-labelledby/.test(m[0]), 'svg without role/label: ' + m[0].slice(0, 80));
  assert.match(css, /:focus-visible/); assert.match(css, /prefers-reduced-motion/); assert.match(css, /max-width:\s*560px/);
  assert.match(html, /name="viewport"/);
  for (const m of body.matchAll(/aria-labelledby="([^"]+)"/g)) for (const id of m[1].split(' ')) assert.ok(ids.has(id), 'aria-labelledby → missing #' + id);
  assert.ok(/aria-live="polite"/.test(body));
});

test('the page explains itself: every house-standard section is present', () => {
  for (const id of ['split', 'start', 'train', 'own', 'lab', 'how', 'paper', 'critique', 'negative', 'blueprint', 'adoption', 'brochure', 'cost', 'walk', 'trust']) assert.ok(ids.has(id), 'missing section #' + id);
  for (const role of ['CEO', 'CFO', 'COO', 'CTO', 'CISO']) assert.ok(body.includes(`<h4>${role}`), role);
  for (const s of ['Comparison with what you pay now', 'Security, compliance and data protection', 'Deployment and roll-out', 'Support and ownership', 'Risks, answered straight', 'The case for the board', 'Simulated prospective-client walkthrough']) assert.ok(body.includes(s), s);
  assert.ok(body.includes('AI Native Solutions'));
});

test('honesty: the run/cited split, the credits, the verified citations, the critique and the femto-cube negative are all on the page', () => {
  const text = body.replace(/<[^>]+>/g, '').replace(/&amp;/g, '&');
  for (const s of ['WHAT YOU CAN RUN RIGHT HERE', 'WHAT THE PAPER REPORTS AT RESEARCH SCALE', 'Randall Balestriero', 'Yann LeCun', 'arxiv.org/abs/2610.39302', '77.5%', '85%', '245 = 245', '+10', 'four deterministic readings of', 'Xin Li', 'Same-State Pairs Make One JEPA Proof', 'LeJEPA', 'SIGReg', 'What was shrunk, and why']) assert.ok(text.includes(s), 'missing: ' + s);
  assert.ok(body.includes('href="https://sjgant80-hub.github.io/femto-cube/"'), 'femto-cube must be linked'); assert.ok(body.includes('href="https://arxiv.org/abs/2611.16182"'), 'the critique must be linked');
  assert.ok(text.includes('Powered by the Konomi architecture, created by Thomas Frumkin.'));
  assert.ok(text.includes('DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.'));
  const footer = body.slice(body.indexOf('<footer>')); assert.ok(footer.includes('Powered by the Konomi architecture, created by Thomas Frumkin.') && footer.includes('ThunderStruck Service LLC.'), 'credits in the footer');
  for (const tok of ['42×', '109M', '72B', 'CIDEr .838', '145k', '940M']) {
    for (const m of body.matchAll(new RegExp(tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g'))) {
      const ctx = body.slice(Math.max(0, m.index - 900), m.index + 900);
      assert.ok(/cited|CITED|paper|Paper/.test(ctx), `research-scale number ${tok} appears without a paper/cited context`);
    }
  }
  assert.ok(!/42\D{0,3}(fold|x)\b/i.test(app), 'the script must never compute or print a 42× figure');
  assert.ok(!/pricing|per month|\/month|subscribe|buy now/i.test(text.replace(/Hosted price per seat per month|Seats × price × months/gi, '')), 'no pricing on the product surface');
  assert.ok(!/(may not|might not|not vetted|nothing more|no guarantee|disclaimer)/i.test(text), 'no hedge phrases');
});

test('privacy and hygiene: no cosmology, no PII, no tracking, library pinned, no stray network', () => {
  const credits = html.replace(/Powered by the Konomi architecture, created by Thomas Frumkin\./g, '').replace(/Konomi cube/g, '');
  assert.ok(!/konomi|cosmolog|kappa|\bκ\b|\bφ\b|simon gant|sjgant80@|@gmail|google-analytics|googletagmanager|gtag\(|plausible|hotjar|mixpanel|segment\.com/i.test(credits), 'forbidden word on the public page (only the verbatim credit may name Konomi)');
  assert.ok(!/[\w.+-]+@[\w-]+\.[a-z]{2,}/i.test(html.replace(/noreply/g, '')), 'email-shaped string on the page');
  assert.ok(app.includes("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/"), 'library must be version-pinned');
  const urls = new Set([...app.matchAll(/https?:\/\/[^\s'"`)]+/g)].map((m) => m[0]));
  for (const u of urls) if (u !== 'http://www.w3.org/2000/svg') assert.ok(/^https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2\//.test(u), 'unexpected URL in script: ' + u);
  assert.ok(!/sendBeacon|XMLHttpRequest|WebSocket|navigator\.sendBeacon/.test(app));
  const fetches = app.match(/(?<![`'"\w.])fetch\(/g) || []; assert.equal(fetches.length, 0, 'the page script itself never calls fetch (only wraps it)');
});

test('PWA files', () => {
  const man = JSON.parse(R('manifest.webmanifest')); assert.equal(man.display, 'standalone'); assert.ok(man.icons.length && fs.existsSync(path.join(ROOT, man.icons[0].src)));
  const sw = R('sw.js'); assert.match(sw, /addEventListener\('install'/); assert.match(sw, /addEventListener\('fetch'/);
  assert.match(html, /rel="manifest"/); assert.ok(app.includes("register('sw.js')"));
  for (const f of ['llms.txt', 'robots.txt', 'sitemap.xml', 'LICENSE', 'README.md', '.nojekyll']) assert.ok(fs.existsSync(path.join(ROOT, f)), f);
  assert.ok(R('README.md').split('\n').slice(0, 6).join('\n').includes('https://sjgant80-hub.github.io/platonic-stitch/'), 'live URL must be at the top of the README');
});
