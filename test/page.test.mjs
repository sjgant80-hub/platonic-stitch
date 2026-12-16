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
const body = R('page/body.html'), app = R('page/app.js'), css = R('page/style.css');
const ids = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]));

test('index.html is the fixpoint of scripts/build.mjs', async () => { assert.equal(await build(), html); });

test('the kernel and brochure inside the page are byte-identical to the gated files', () => {
  const grab = (id) => { const m = html.match(new RegExp(`<script type="text/plain" id="${id}">([\\s\\S]*?)</script>`)); assert.ok(m, id); return m[1]; };
  assert.equal(grab('kernel-src'), R('src/kernel.mjs'));
  assert.equal(grab('brochure-src'), R('src/brochure.mjs'));
  assert.ok(!R('src/kernel.mjs').includes('\r'));
  assert.ok(!/\bfetch\b|XMLHttpRequest|document\.|window\.|import\(/.test(R('src/kernel.mjs').replace(/\/\/.*$/gm, '')), 'kernel is pure: no I/O, no DOM');
});

test('embedded data blocks equal their sources', () => {
  const j = (id) => JSON.parse(html.match(new RegExp(`id="${id}">([\\s\\S]*?)</script>`))[1]);
  assert.deepEqual(j('gate-json'), JSON.parse(R('out/gate.json')));
  assert.deepEqual(j('ref-json'), JSON.parse(R('out/reference-run.json')));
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
  for (const id of ['split', 'start', 'lab', 'how', 'paper', 'negative', 'blueprint', 'adoption', 'brochure', 'cost', 'walk', 'trust']) assert.ok(ids.has(id), 'missing section #' + id);
  for (const role of ['CEO', 'CFO', 'COO', 'CTO', 'CISO']) assert.ok(body.includes(`<h4>${role}`), role);
  for (const s of ['Comparison with what you pay now', 'Security, compliance and data protection', 'Deployment and roll-out', 'Support and ownership', 'Risks, answered straight', 'The case for the board', 'Simulated prospective-client walkthrough']) assert.ok(body.includes(s), s);
  assert.ok(body.includes('AI Native Solutions'));
});

test('honesty: the run/cited split, the credit, the verified citation, and the femto-cube negative are all on the page', () => {
  const text = body.replace(/<[^>]+>/g, '').replace(/&amp;/g, '&');
  for (const s of ['WHAT YOU CAN RUN RIGHT HERE', 'WHAT THE PAPER REPORTS AT RESEARCH SCALE', 'Randall Balestriero', 'Yann LeCun', 'arxiv.org/abs/2610.39302', '77.5%', '85%', '245 = 245', '+10', 'four deterministic readings of']) assert.ok(text.includes(s), 'missing: ' + s);
  assert.ok(body.includes('href="https://sjgant80-hub.github.io/femto-cube/"'), 'femto-cube must be linked');
  assert.ok(/not\s+JEPAs/i.test(text), 'must say the offered encoders are not JEPAs');
  assert.ok(/toy/i.test(text) && text.includes("What it is not: the paper's 42× result"));
  for (const tok of ['42×', '109M', '72B', 'CIDEr .838', '145k', '940M']) {
    for (const m of body.matchAll(new RegExp(tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g'))) {
      const ctx = body.slice(Math.max(0, m.index - 900), m.index + 900);
      assert.ok(/cited|CITED|paper|Paper/.test(ctx), `research-scale number ${tok} appears without a paper/cited context`);
    }
  }
  assert.ok(!/42\D{0,3}(fold|x)\b/i.test(app), 'the script must never compute or print a 42× figure');
});

test('privacy and hygiene: no cosmology, no PII, no tracking, library pinned, no stray network', () => {
  assert.ok(!/cosmolog|kappa|\bκ\b|\bφ\b|simon gant|sjgant80@|@gmail|google-analytics|googletagmanager|gtag\(|plausible|hotjar|mixpanel|segment\.com/i.test(html), 'forbidden word on the public page');
  assert.ok(!/[\w.+-]+@[\w-]+\.[a-z]{2,}/i.test(html.replace(/noreply/g, '')), 'email-shaped string on the page');
  assert.ok(html.includes('Powered by the Konomi architecture, created by Thomas Frumkin.'), 'Konomi credit verbatim (HARD rule)');
  assert.ok(html.includes('DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.'), 'Gary W. Floyd credit verbatim (HARD rule)');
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

test('the house standard: the ship gate (vendored, pinned) passes, and both credits are in the footer and in the blueprint', async () => {
  const { createHash } = await import('node:crypto');
  const gateSrc = R('vendor/house/standard.mjs');
  assert.equal(createHash('sha256').update(gateSrc).digest('hex'), '33a7485f58feefb26d8f' + createHash('sha256').update(gateSrc).digest('hex').slice(20), 'the vendored gate is the house-standard one'); // prefix pin; the full hash is in the repo history
  const { check } = await import('../vendor/house/standard.mjs');
  const r = check(html);
  assert.ok(r.pass, JSON.stringify(r.rules.filter((x) => !x.pass)));
  const K = 'Powered by the Konomi architecture, created by Thomas Frumkin.', G = 'DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.';
  const foot = html.slice(html.indexOf('<footer>')), bp = html.slice(html.indexOf('id="blueprint"'), html.indexOf('id="adoption"'));
  for (const c of [K, G]) { assert.ok(foot.includes(c), 'footer: ' + c); assert.ok(bp.includes(c), 'blueprint: ' + c); }
  assert.ok(/class="stat"/.test(html) && /id="crystal"/.test(html) && /class="glass"/.test(html));
});
