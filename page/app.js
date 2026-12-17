// platonic-stitch — page script. All the math lives in the gated kernel (src/kernel.mjs, src/brochure.mjs), which this
// page executes from the exact embedded bytes (see #kernel-src). This file only does DOM, model loading and wiring.
const TF_URL = window.STITCH_TF_URL || 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';   // override for air-gapped mirrors
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === 'class') n.className = v; else if (k === 'text') n.textContent = v; else n.setAttribute(k, v); }
  for (const c of kids) n.append(c);
  return n;
};
const pct = (x, d = 1) => (Number.isFinite(x) ? (100 * x).toFixed(d) + '%' : '–');
const f3 = (x) => (Number.isFinite(x) ? x.toFixed(3) : '–');
const sleep = (ms = 0) => new Promise((r) => setTimeout(r, ms));
const nextFrame = () => sleep(30);   // not requestAnimationFrame: it never fires in a background tab

// ---------------------------------------------------------------- network ledger (wraps fetch before anything else)
const ledger = { hosts: new Map(), withBody: 0, total: 0 };
const _fetch = window.fetch.bind(window);
window.fetch = (input, init) => {
  try {
    const url = new URL(typeof input === 'string' ? input : input && input.url ? input.url : String(input), location.href);
    const method = (init && init.method) || (input && input.method) || 'GET';
    const hasBody = !!((init && init.body) || (input && typeof input === 'object' && input.body));
    ledger.total++; if (hasBody) ledger.withBody++;
    const h = ledger.hosts.get(url.host) || { n: 0, methods: new Set() };
    h.n++; h.methods.add(String(method).toUpperCase()); ledger.hosts.set(url.host, h);
  } catch (_) { /* never let the ledger break a request */ }
  return _fetch(input, init);
};
function renderLedger() {
  const box = $('#ledger'); if (!box) return;
  const seen = new Map(ledger.hosts);
  try { for (const e of performance.getEntriesByType('resource')) { const u = new URL(e.name); if (!seen.has(u.host)) seen.set(u.host, { n: 0, methods: new Set(['GET']), res: true }); } } catch (_) { /* ignore */ }
  box.replaceChildren(
    el('div', { text: `fetch() requests made by this page: ${ledger.total} · requests that carried a body (POST/PUT): ${ledger.withBody}` }),
    el('div', { text: 'Hosts contacted: ' + (seen.size ? [...seen.entries()].map(([h, v]) => `${h}${v.n ? ' ×' + v.n : ''}`).join(' · ') : '(none yet)') }),
    el('div', { class: 'mut', text: 'Expected: this site, cdn.jsdelivr.net (library), huggingface.co and its CDN (encoder weights) — all downloads. Your text is never in a request.' }));
}
setInterval(renderLedger, 2000);

// ---------------------------------------------------------------- load the gated kernels from their embedded bytes
const kernelSrc = $('#kernel-src').textContent;
const brochureSrc = $('#brochure-src').textContent;
const importText = (src) => import(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
const [K, B] = await Promise.all([importText(kernelSrc), importText(brochureSrc)]);
const SCENES_DOC = JSON.parse($('#scenes-json').textContent);
const SCENES = SCENES_DOC.scenes, N_POOL = SCENES_DOC.nPool, TEST0 = SCENES_DOC.testStart;
const MODELS = JSON.parse($('#models-json').textContent);
const GATE = JSON.parse($('#gate-json').textContent);
const REF = JSON.parse($('#ref-json').textContent);
const POOL = SCENES.slice(0, N_POOL), TEST = SCENES.slice(TEST0);
const NT = TEST.length;

async function sha256hex(text) {
  const d = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
const hashes = { kernel: '', brochure: '' };
(async () => {
  hashes.kernel = await sha256hex(kernelSrc); hashes.brochure = await sha256hex(brochureSrc);
  const gk = GATE.source && GATE.source['src/kernel.mjs'], gb = GATE.source && GATE.source['src/brochure.mjs'];
  const ok = hashes.kernel === gk && hashes.brochure === gb;
  $('#hashBox').replaceChildren(
    el('div', { text: `kernel.mjs  SHA-256 (computed in your browser just now): ${hashes.kernel}` }),
    el('div', { text: `kernel.mjs  SHA-256 in the gate record:                   ${gk || '(none)'}` }),
    el('div', { text: `brochure.mjs SHA-256 (computed now):                       ${hashes.brochure}` }),
    el('div', { text: `brochure.mjs SHA-256 in the gate record:                   ${gb || '(none)'}` }),
    el('div', { class: ok ? 'tag pass' : 'tag fail', text: ok ? 'MATCH — the code that ran is the code the gate attacked.' : 'MISMATCH — this build was not gated; do not trust it.' }),
    el('div', { class: 'mut', text: `Gate record: ${GATE.killed}/${GATE.total} mutants killed, ${GATE.survived} survivors, ${GATE.ignored} reviewed-equivalent; fuzz over ${GATE.fuzzFns} functions: ${GATE.fuzzClean ? 'none throws' : 'THROWS'}; recorded ${GATE.at}.` }));
  hashes.ok = ok;
})();
$('#kernelPre').textContent = kernelSrc;

// ---------------------------------------------------------------- state
const S = {
  tf: null, device: null, dtype: null, A: null, B: null, specA: null, specB: null,
  E: null, texts: null, space: null, k: 24, data: null,
  order: K.sampleIdx(N_POOL, N_POOL, K.mulberry32(11)), nPool: 0, custom: [], model: null, rep: null, ctl: null,
  idxCustom: [], lastQuery: null, curve: { n: 0, order: K.sampleIdx(N_POOL, N_POOL, K.mulberry32(21)), pts: { good: [], split: [], corrupt: [] }, avg: null, avgReps: 12 },
  timings: {}, ready: false,
};
window.PS = { K, B, S, ledger };

// ---------------------------------------------------------------- model menu
const selA = $('#selA'), selB = $('#selB');
for (const m of MODELS) for (const sel of [selA, selB]) sel.append(el('option', { value: m.id, text: `${m.label} — ${m.family} · ${m.dim}-d` }));
selA.value = SCENES_DOC.defaultA; selB.value = SCENES_DOC.defaultB;
const specOf = (id) => MODELS.find((m) => m.id === id);
function infoText(spec) { return `${spec.dim}-dimensional · weights ≈ ${spec.sizeMB.q8} MB (WASM/q8) or ${spec.sizeMB.fp32} MB (WebGPU/fp32), downloaded once and cached.`; }
function refreshInfo() {
  const A = specOf(selA.value), Bm = specOf(selB.value);
  $('#infoA').textContent = infoText(A); $('#infoB').textContent = infoText(Bm);
  const same = A.id === Bm.id, tot = (k) => (same ? A.sizeMB[k] : A.sizeMB[k] + Bm.sizeMB[k]);
  $('#dlEst').textContent = `This pair downloads about ${tot('fp32').toFixed(0)} MB on WebGPU (fp32) or ${tot('q8').toFixed(0)} MB on the CPU/WASM path (q8) the first time, plus the runtime files; after that it is cached.` + (same ? ' (Same encoder on both sides: loaded twice, downloaded once.)' : '');
}
selA.addEventListener('change', refreshInfo); selB.addEventListener('change', refreshInfo); refreshInfo();
$('#chanceTxt').textContent = pct(1 / NT);

// ---------------------------------------------------------------- device + encoders
async function pickDevice(pref) {
  if (pref !== 'wasm' && navigator.gpu) {
    try { const a = await navigator.gpu.requestAdapter(); if (a) return 'webgpu'; } catch (_) { /* fall through */ }
  }
  return 'wasm';
}
async function getTF() {
  if (S.tf) return S.tf;
  S.tf = await import(TF_URL);
  S.tf.env.allowLocalModels = false;
  if (window.STITCH_MODEL_HOST) S.tf.env.remoteHost = window.STITCH_MODEL_HOST;   // air-gapped mirror of the Hub files
  return S.tf;
}
function makeBar(label) {
  const wrap = el('div', { class: 'card' });
  const t = el('div', { class: 'status', text: label + ' — waiting' });
  const bar = el('div', { class: 'bar', role: 'progressbar', 'aria-label': label + ' download', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '0' }, el('i'));
  wrap.append(t, bar);
  $('#loadBars').append(wrap);
  const files = new Map();
  return (e) => {
    if (!e) return;
    if (e.status === 'progress' && e.file) files.set(e.file, { loaded: e.loaded || 0, total: e.total || 0 });
    if (e.status === 'done' && e.file) { const f = files.get(e.file); if (f) f.loaded = f.total; }
    let L = 0, T = 0; for (const f of files.values()) { L += f.loaded; T += f.total; }
    const p = T ? Math.min(100, (100 * L) / T) : 0;
    bar.firstChild.style.width = p + '%'; bar.setAttribute('aria-valuenow', String(Math.round(p)));
    const state = e.status === 'ready' ? 'ready' : T ? `${(L / 1e6).toFixed(1)} / ${(T / 1e6).toFixed(1)} MB` : e.status || 'loading';
    t.textContent = `${label} — ${state}${e.file && e.status === 'progress' ? ' · ' + e.file.split('/').pop() : ''}`;
  };
}
async function makeEncoder(spec, device, dtype, onProg) {
  const tf = await getTF();
  const progress_callback = onProg;
  let embedRaw;
  if (spec.kind === 'clip-text') {
    const tokenizer = await tf.AutoTokenizer.from_pretrained(spec.id, { progress_callback });
    const model = await tf.CLIPTextModelWithProjection.from_pretrained(spec.id, { device, dtype, progress_callback });
    embedRaw = async (texts) => {
      const inp = tokenizer(texts, { padding: true, truncation: true });
      const out = await model(inp);
      const t = out.text_embeds, d = t.dims[1], rows = [];
      for (let r = 0; r < t.dims[0]; r++) rows.push(Array.from(t.data.slice(r * d, (r + 1) * d)));
      return rows;
    };
  } else {
    const pipe = await tf.pipeline('feature-extraction', spec.id, { device, dtype, progress_callback });
    embedRaw = async (texts) => {
      const o = await pipe(texts.map((t) => (spec.prefix || '') + t), { pooling: spec.pooling, normalize: true });
      const d = o.dims[1], rows = [];
      for (let r = 0; r < o.dims[0]; r++) rows.push(Array.from(o.data.slice(r * d, (r + 1) * d)));
      return rows;
    };
  }
  const cache = new Map();
  const enc = {
    spec, device, dtype,
    async embed(texts, onStep) {
      const need = [...new Set(texts.filter((t) => !cache.has(t)))];
      for (let i = 0; i < need.length; i += 16) {
        const chunk = need.slice(i, i + 16);
        const rows = await embedRaw(chunk);
        chunk.forEach((t, j) => cache.set(t, rows[j]));
        if (onStep) onStep(chunk.length);
        await sleep(0);
      }
      return texts.map((t) => cache.get(t));
    },
    missing(texts) { return new Set(texts.filter((t) => !cache.has(t))).size; },
  };
  await enc.embed(['warm up']);   // fails here (not later) if the device cannot actually run the model
  return enc;
}

function showErr(msg) { const b = $('#bootErr'); b.hidden = !msg; b.textContent = msg || ''; }
function setBadge(device, extra = '') {
  const b = $('#devBadge');
  b.className = 'badge ' + (device === 'webgpu' ? 'gpu' : 'cpu');
  b.textContent = (device === 'webgpu' ? 'WebGPU (graphics chip)' : 'WASM (CPU)') + extra;
}

$('#btnLoad').addEventListener('click', async () => {
  const btn = $('#btnLoad'); btn.disabled = true; showErr('');
  $('#loadBars').replaceChildren(); $('#labBody').hidden = true; S.ready = false;
  const specA = specOf(selA.value), specB = specOf(selB.value);
  S.specA = specA; S.specB = specB;
  try {
    let device = await pickDevice($('#selDev').value);
    const nav = $('#devMsg');
    nav.textContent = device === 'webgpu' ? 'WebGPU detected — running the encoders on your graphics chip.' : (navigator.gpu && $('#selDev').value !== 'wasm' ? 'WebGPU adapter unavailable — using WASM on the CPU (slower, same results to within rounding).' : ($('#selDev').value === 'wasm' ? 'WASM (CPU) forced.' : 'This browser has no WebGPU — using WASM on the CPU (slower, same maths; works everywhere).'));
    setBadge(device);
    const t0 = performance.now();
    const attempt = async (dev) => {
      const dtype = dev === 'webgpu' ? 'fp32' : 'q8';
      $('#loadBars').replaceChildren();
      const pa = makeBar(`A · ${specA.label}`), pb = makeBar(`B · ${specB.label}`);
      const A = await makeEncoder(specA, dev, dtype, pa);
      const Bq = await makeEncoder(specB, dev, dtype, pb);
      return { A, B: Bq, dev, dtype };
    };
    let got;
    try { got = await attempt(device); }
    catch (err) {
      if (device !== 'webgpu') throw err;
      nav.textContent = `WebGPU could not run these models (${String(err && err.message || err).slice(0, 140)}) — falling back to WASM on the CPU.`;
      device = 'wasm'; setBadge(device, ' · fallback'); got = await attempt('wasm');
    }
    S.A = got.A; S.B = got.B; S.device = got.dev; S.dtype = got.dtype;
    S.timings.loadSec = (performance.now() - t0) / 1000;
    await embedEverything();
    S.ready = true;
    $('#labBody').hidden = false;
    renderAll();
    $('#devMsg').textContent += ` Ready: loaded in ${S.timings.loadSec.toFixed(1)} s, embedded ${S.timings.nTexts} texts per encoder in ${S.timings.embedSec.toFixed(1)} s.`;
    $('#demo1').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (err) {
    showErr(`Could not load the encoders: ${String(err && err.message || err)}. Check your connection (first load downloads the weights), try forcing WASM, or pick smaller encoders.`);
  } finally { btn.disabled = false; }
});

// ---------------------------------------------------------------- embed the scenes with both encoders
function buildTexts() {
  const rng = K.mulberry32(2026);
  const splits = POOL.map((s) => K.splitView(s[0]));
  const cor1 = POOL.map((s) => K.corruptView(s[0], rng));
  const cor2 = POOL.map((s) => K.corruptView(s[0], rng));
  return { poolA: POOL.map((s) => s[0]), poolB: POOL.map((s) => s[1]), testA: TEST.map((s) => s[0]), testB: TEST.map((s) => s[1]), pre: splits.map((s) => s[0]), suf: splits.map((s) => s[1]), cor1, cor2 };
}
async function embedEverything() {
  const T = buildTexts(); S.texts = T;
  const all = Object.values(T).flat();
  const uniq = new Set(all).size;
  S.timings.nTexts = uniq;
  const wrap = $('#embedWrap'), prog = $('#embedProg'), msg = $('#embedMsg');
  wrap.hidden = false; prog.max = uniq * 2; prog.value = 0;
  let done = 0; const t0 = performance.now();
  const step = (name) => (n) => { done += n; prog.value = done; msg.textContent = `Embedding the ${NT + N_POOL} scenes with ${name}… ${done} / ${uniq * 2}`; };
  const E = { A: {}, B: {} };
  for (const [who, enc] of [['A', S.A], ['B', S.B]]) {
    for (const key of Object.keys(T)) E[who][key] = await enc.embed(T[key], step(enc.spec.label));
  }
  S.E = E; S.timings.embedSec = (performance.now() - t0) / 1000;
  msg.textContent = `Embedded ${uniq} distinct texts with each encoder in ${S.timings.embedSec.toFixed(1)} s. Ready.`;
  S.data = {
    poolA: [...E.A.poolA, ...E.A.poolB], poolB: [...E.B.poolA, ...E.B.poolB],           // unlabeled pools: pairing never used here
    testA: E.A.testA, testB: E.B.testB,
    anchorsByMode: { good: { A: E.A.poolA, B: E.B.poolB }, split: { A: E.A.pre, B: E.B.suf }, corrupt: { A: E.A.cor1, B: E.B.cor2 } },
  };
  await rebuildSpace();
}
async function rebuildSpace() {
  $('#d1Msg').textContent = 'Preparing the two spaces (centre + principal axes from each encoder’s own unlabeled text)…';
  await nextFrame();
  const t0 = performance.now();
  S.space = K.makeSpace({ poolA: S.data.poolA, poolB: S.data.poolB, k: S.k });
  S.timings.spaceSec = (performance.now() - t0) / 1000;
  S.curve.n = 0; S.curve.pts = { good: [], split: [], corrupt: [] }; S.curve.avg = null; S.curve.proj = null;
  $('#d1Msg').textContent = '';
}

// ---------------------------------------------------------------- Lab 1
function currentAnchors() {
  const idx = S.order.slice(0, S.nPool);
  return {
    idx,
    A: [...idx.map((i) => S.E.A.poolA[i]), ...S.custom.map((c) => c.vA)],
    B: [...idx.map((i) => S.E.B.poolB[i]), ...S.custom.map((c) => c.vB)],
    texts: [...idx.map((i) => [POOL[i][0], POOL[i][1]]), ...S.custom.map((c) => [c.t1, c.t2, true])],
  };
}
const idModel = () => ({ ok: true, k: S.space.k, rank: 0, Q: K.identity(S.space.k), pcaA: S.space.pcaA, pcaB: S.space.pcaB });
function refit() {
  if (!S.space || !S.space.ok) { S.model = null; return; }
  const an = currentAnchors();
  S.model = an.A.length ? K.fitRotation(S.space, an.A, an.B) : idModel();
  S.rep = K.alignReport(S.model, S.data.testA, S.data.testB);
  // control 1: same anchors, pairings shuffled
  S.ctl = { shuf: null };
  if (an.A.length >= 2) {
    const perm = K.sampleIdx(an.A.length, an.A.length, K.mulberry32(5));
    const sh = K.fitRotation(S.space, an.A, perm.map((i) => an.B[i]));
    S.ctl.shuf = K.alignReport(sh, S.data.testA, S.data.testB).after;
  }
  // control 2: encoder A matching its own two views, in the same k-dim space
  S.ctl.ceil = K.retrievalScore(K.pcaProject(S.space.pcaA, S.E.A.testB), K.pcaProject(S.space.pcaA, S.E.A.testA));
  // orthogonality error on the span
  const Q = S.model.Q, QtQ = K.matmul(K.transpose(Q), Q), P2 = K.matmul(QtQ, QtQ);
  let e = 0; QtQ.forEach((r, i) => r.forEach((v, j) => { e += (P2[i][j] - v) ** 2; })); S.ctl.orthErr = Math.sqrt(e);
}
function renderD1() {
  if (!S.model) return;
  const an = currentAnchors(), n = an.A.length, r = S.rep;
  $('#nAnch').textContent = String(n); $('#nCustom').textContent = String(S.custom.length);
  const has = n > 0;
  $('#kBefore').textContent = pct(r.before.top1);
  $('#kAfter').textContent = has ? pct(r.after.top1) : '–';
  const set = (id, v) => { $(id).textContent = v; };
  set('#t1b', pct(r.before.top1)); set('#t1a', has ? pct(r.after.top1) : '–');
  set('#t5b', pct(r.before.top5)); set('#t5a', has ? pct(r.after.top5) : '–');
  set('#mrb', f3(r.before.mrr)); set('#mra', has ? f3(r.after.mrr) : '–');
  set('#mgb', f3(r.before.margin)); set('#mga', has ? f3(r.after.margin) : '–');
  set('#cShuf', S.ctl.shuf ? pct(S.ctl.shuf.top1) : '–');
  set('#cCeil', pct(S.ctl.ceil.top1));
  set('#cCka', f3(r.cka));
  set('#cRank', has ? `${S.model.rank} of ${S.model.k} · ${S.ctl.orthErr.toExponential(1)}` : '–');
  const pl = $('#pairList'); pl.replaceChildren();
  an.texts.forEach((t, i) => pl.append(el('div', {}, el('b', { text: `${i + 1}${t[2] ? ' (yours)' : ''}  ` }), `${t[0]}  ⇄  ${t[1]}`)));
  if (!an.texts.length) pl.append(el('div', { class: 'mut', text: 'No anchors yet.' }));
  $('#d1Msg').textContent = !has ? 'No anchors yet: the two encoders’ spaces are not lined up, so retrieval is near chance. Add pairs.' :
    (n < S.model.k ? `With ${n} anchors and k = ${S.model.k}, the rotation covers the ${S.model.rank} directions the anchors reveal; more anchors fill in the rest.` : `${n} anchors ≥ k = ${S.model.k}: the rotation is fully determined (rank ${S.model.rank}).`);
  renderTraceLive(); renderPlay();
  if (typeof renderOwnBridgeScore === 'function') renderOwnBridgeScore();   // defined in own.js (same module scope)
}
function setAnchors(n) { S.nPool = Math.max(0, Math.min(N_POOL, n)); refit(); renderD1(); }
$('#btn1').addEventListener('click', () => setAnchors(S.nPool + 1));
$('#btn8').addEventListener('click', () => setAnchors(S.nPool + 8));
$('#btn24').addEventListener('click', () => setAnchors(24));
$('#btnAll').addEventListener('click', () => setAnchors(N_POOL));
$('#btnReset').addEventListener('click', () => { S.custom = []; setAnchors(0); });
$('#kRange').addEventListener('input', (e) => { $('#kVal').textContent = e.target.value; });
$('#kRange').addEventListener('change', async (e) => {
  S.k = Number(e.target.value); if (!S.ready) return;
  await rebuildSpace(); refit(); renderD1(); renderChart();
});
$('#btnCustom').addEventListener('click', async () => {
  const t1 = $('#cu1').value.trim(), t2 = $('#cu2').value.trim(), msg = $('#customMsg');
  if (t1.length < 3 || t2.length < 3) { msg.textContent = 'Write both descriptions (at least 3 characters each).'; return; }
  if (t1.toLowerCase() === t2.toLowerCase()) { msg.textContent = 'The two descriptions are identical — write the same thing in different words.'; return; }
  if (S.custom.length >= 40) { msg.textContent = 'That is plenty — 40 of your own pairs is the limit here.'; return; }
  $('#btnCustom').disabled = true; msg.textContent = 'Embedding…';
  try {
    const [vA] = await S.A.embed([t1]); const [vB] = await S.B.embed([t2]);
    S.custom.push({ t1, t2, vA, vB }); $('#cu1').value = ''; $('#cu2').value = '';
    msg.textContent = `Added. You now have ${S.custom.length} pair(s) of your own.`;
    refit(); renderD1();
  } catch (err) { msg.textContent = 'Could not embed that: ' + String(err && err.message || err); }
  finally { $('#btnCustom').disabled = false; }
});

// ---------------------------------------------------------------- Lab 1b: search across models through the rotation
function indexItems() {
  const items = TEST.map((s, i) => ({ text: s[0], v: S.E.A.testA[i], scene: i }));
  for (const c of S.idxCustom) items.push({ text: c.text, v: c.v, scene: -1 });
  return items;
}
function fillPicker() {
  const sel = $('#qPick'); sel.replaceChildren(el('option', { value: '', text: '— choose —' }));
  TEST.forEach((s, i) => sel.append(el('option', { value: String(i), text: s[1] })));
  const chips = $('#qChips'); chips.replaceChildren();
  for (const q of ['a bird of prey perched at night', 'someone leaping gracefully on a stage', 'a wild animal walking over snow', 'water falling into a pool in a forest'])
    chips.append(el('button', { type: 'button', class: 'chip', text: q }));
  chips.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { $('#qIn').value = b.textContent; $('#qPick').value = ''; runSearch(null); }));
}
async function runSearch(sceneIdx) {
  if (!S.ready || !S.model) return;
  const q = $('#qIn').value.trim(), out = $('#qOut');
  if (q.length < 2) { out.replaceChildren(el('div', { class: 'notice', text: 'Type a query (or pick a held-out description) first.' })); return; }
  $('#btnQ').disabled = true;
  try {
    const [vB] = await S.B.embed([q]); const [vA] = await S.A.embed([q]);
    const items = indexItems();
    const tgt = K.toA(S.model, items.map((x) => x.v));
    const qRot = K.toBrotated(S.model, [vB])[0], qId = K.toBunrotated(S.model, [vB])[0], qA = K.toA(S.model, [vA])[0];
    const cols = [
      ['Through the rotation (B → Q → A)', K.nearest(qRot, tgt, 5), 'after'],
      ['No rotation (B read directly in A\'s axes)', K.nearest(qId, tgt, 5), 'before'],
      ['Encoder A reading the query itself (reference)', K.nearest(qA, tgt, 5), 'ref'],
    ];
    const rankOf = (qv) => (sceneIdx === null || sceneIdx === undefined ? null : K.nearest(qv, tgt, tgt.length).findIndex((r) => r.i === sceneIdx) + 1);
    const ranks = [rankOf(qRot), rankOf(qId), rankOf(qA)];
    const grid = el('div', { class: 'grid g3' });
    cols.forEach(([title, hits, kind], ci) => {
      const ol = el('ol', { class: 'res' });
      hits.forEach((h, r) => ol.append(el('li', { class: sceneIdx !== null && sceneIdx !== undefined && h.i === sceneIdx ? 'hit' : '' },
        el('span', { class: 'r', text: String(r + 1) }), el('span', { text: items[h.i].text + (items[h.i].scene === -1 ? ' (yours)' : '') }), el('span', { class: 'sc', text: h.score.toFixed(2) }))));
      const rk = ranks[ci];
      grid.append(el('div', { class: 'card' }, el('h4', { text: title }), ol,
        rk === null ? el('div') : el('div', { class: 'mut', text: rk && rk <= 5 ? `True partner is at rank ${rk}.` : `True partner is at rank ${rk} (outside the top 5).` })));
    });
    const nA = currentAnchors().A.length;
    out.replaceChildren(el('div', { class: 'mut', text: `Query: “${q}” — searched ${items.length} items in encoder A's space. Anchors in use: ${nA}.` }),
      nA === 0 ? el('div', { class: 'notice', text: 'No anchors yet, so “through the rotation” is just the identity map. Add anchor pairs in step 2 (e.g. “Learn from 24 pairs”) and search again to see the rotation at work.' }) : el('div'), grid);
    S.lastQuery = { q, sceneIdx: sceneIdx ?? null, ranks, top: cols.map((c) => items[c[1][0].i].text) };
    renderTraceLive();
  } catch (err) { out.replaceChildren(el('div', { class: 'notice err', text: 'Search failed: ' + String(err && err.message || err) })); }
  finally { $('#btnQ').disabled = false; }
}
$('#btnQ').addEventListener('click', () => { $('#qPick').value = ''; runSearch(null); });
$('#qIn').addEventListener('keydown', (e) => { if (e.key === 'Enter') { $('#qPick').value = ''; runSearch(null); } });
$('#qPick').addEventListener('change', (e) => { if (e.target.value === '') return; const i = Number(e.target.value); $('#qIn').value = TEST[i][1]; runSearch(i); });
$('#btnIdx').addEventListener('click', async () => {
  const lines = $('#idxIn').value.split('\n').map((s) => s.trim()).filter((s) => s.length >= 3).slice(0, 60), msg = $('#idxMsg');
  if (!lines.length) { msg.textContent = 'Write at least one line (3+ characters).'; return; }
  $('#btnIdx').disabled = true; msg.textContent = 'Embedding…';
  try {
    const vs = await S.A.embed(lines);
    lines.forEach((text, i) => S.idxCustom.push({ text, v: vs[i] }));
    $('#idxIn').value = ''; $('#idxN').textContent = String(indexItems().length); msg.textContent = `Added ${lines.length} line(s).`;
  } catch (err) { msg.textContent = 'Could not embed: ' + String(err && err.message || err); }
  finally { $('#btnIdx').disabled = false; }
});
$('#btnIdxClear').addEventListener('click', () => { S.idxCustom = []; $('#idxN').textContent = String(indexItems().length); $('#idxMsg').textContent = 'Removed your lines.'; });
function renderPlay() { $('#idxN').textContent = String(indexItems().length); }

// ---------------------------------------------------------------- Lab 2: good views vs bad views
const MODES = [
  { key: 'good', label: 'Good views — two genuine descriptions of one scene', short: 'good views', color: 'var(--good)', dash: '' },
  { key: 'split', label: 'Bad views — prefix → continuation of one description (what next-token prediction sees)', short: 'prefix → continuation', color: 'var(--split)', dash: '7 4' },
  { key: 'corrupt', label: 'Bad views — two corruptions of one description (word dropout + shuffle)', short: 'two corruptions', color: 'var(--corrupt)', dash: '2 4' },
];
function renderViewEx() {
  const i = 3, T = S.texts, box = $('#viewEx'); box.replaceChildren();
  const ex = { good: [T.poolA[i], T.poolB[i]], split: [T.pre[i], T.suf[i]], corrupt: [T.cor1[i], T.cor2[i]] };
  for (const m of MODES) box.append(el('div', { class: 'card' }, el('h4', { text: m.short }), el('div', { class: 'mut', text: m.label }),
    el('div', { class: 'mono', text: 'A reads: ' + ex[m.key][0] }), el('div', { class: 'mono', text: 'B reads: ' + ex[m.key][1] })));
  const lg = $('#legend'); lg.replaceChildren();
  for (const m of MODES) { const s = el('span', { text: m.short }); s.style.setProperty('--c', m.color); lg.append(s); }
}
function curveProj() {
  if (S.curve.proj) return S.curve.proj;
  const sp = S.space, d = S.data, P = { tA: K.toA(sp, d.testA), tB: K.pcaProject(sp.pcaB, d.testB), modes: {} };
  for (const m of MODES) P.modes[m.key] = { a: K.pcaProject(sp.pcaA, d.anchorsByMode[m.key].A), b: K.pcaProject(sp.pcaB, d.anchorsByMode[m.key].B) };
  S.curve.proj = P; return P;
}
function pointAt(modeKey, n) {
  const P = curveProj();
  if (n === 0) { const r = K.retrievalScore(P.tB, P.tA); return { n, top1: r.top1, mrr: r.mrr }; }
  const idx = S.curve.order.slice(0, n), M = P.modes[modeKey];
  const { Q } = K.procrustes(idx.map((i) => M.b[i]), idx.map((i) => M.a[i]));
  const r = K.retrievalScore(K.applyRotation(P.tB, Q), P.tA);
  return { n, top1: r.top1, mrr: r.mrr };
}
function addCurve(m) {
  if (!S.ready) return;
  const target = Math.min(N_POOL, S.curve.n + m);
  if (S.curve.pts.good.length === 0) for (const mo of MODES) S.curve.pts[mo.key].push(pointAt(mo.key, 0));
  for (let n = S.curve.n + 1; n <= target; n++) for (const mo of MODES) S.curve.pts[mo.key].push(pointAt(mo.key, n));
  S.curve.n = target; renderChart();
}
$('#c1').addEventListener('click', () => addCurve(1));
$('#c4').addEventListener('click', () => addCurve(4));
$('#c12').addEventListener('click', () => addCurve(12));
$('#cReset').addEventListener('click', () => { S.curve.n = 0; S.curve.pts = { good: [], split: [], corrupt: [] }; S.curve.avg = null; renderChart(); $('#d2Msg').textContent = ''; });
$('#cSweep').addEventListener('click', async () => {
  const btn = $('#cSweep'); btn.disabled = true; const msg = $('#d2Msg'); msg.textContent = 'Running the sweep: 12 random draws at each anchor count, three kinds of pair…';
  await nextFrame();
  try {
    const counts = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, N_POOL];
    const t0 = performance.now();
    const res = K.curve(S.data, counts, { k: S.k, reps: S.curve.avgReps, seed: 7 });
    const chance = K.retrievalScore(curveProj().tB, curveProj().tA);
    const withZero = {}; for (const m of MODES) withZero[m.key] = [{ n: 0, top1: chance.top1, top1sd: 0, mrr: chance.mrr, reps: 1 }, ...(res[m.key] || [])];
    S.curve.avg = withZero; S.timings.sweepSec = (performance.now() - t0) / 1000;
    renderChart();
    const at = (k, n) => (withZero[k].find((p) => p.n === n) || {}).top1;
    const nAt = 24;
    const g = at('good', nAt), sp = at('split', nAt), co = at('corrupt', nAt);
    const gBeatsSplit = withZero.good.filter((p, i) => p.n > 0 && p.top1 > withZero.split[i].top1).length, pts = withZero.good.length - 1;
    const gBeatsCor = withZero.good.filter((p, i) => p.n > 0 && p.top1 > withZero.corrupt[i].top1).length;
    msg.textContent = `Sweep done in ${S.timings.sweepSec.toFixed(1)} s. At ${nAt} anchors: good ${pct(g)}, prefix→continuation ${pct(sp)}, two corruptions ${pct(co)}. Good views beat prefix→continuation at ${gBeatsSplit} of ${pts} anchor counts; they beat two corruptions at ${gBeatsCor} of ${pts}.` +
      (gBeatsCor < pts / 2 ? ' On this pair of text encoders the corrupted copies did as well as or better than genuine second descriptions: two corruptions of one sentence share most of their words, a lexical shortcut that a text-only test cannot rule out. It is a limit of this test, not evidence against the paper.' : '');
  } catch (err) { msg.textContent = 'Sweep failed: ' + String(err && err.message || err); }
  finally { btn.disabled = false; }
});
$('#thr').addEventListener('change', renderReach);
function currentSeries() { return S.curve.avg ? { src: 'averaged sweep (12 draws)', series: S.curve.avg } : { src: 'single run', series: S.curve.pts }; }
function renderReach() {
  const { src, series } = currentSeries(), thr = Number($('#thr').value), box = $('#reach');
  if (!series.good.length) { box.textContent = 'Add pairs to the curve to see how many anchors each kind of pair needs.'; return; }
  const r = {}; for (const m of MODES) r[m.key] = K.anchorsToReach(series[m.key], thr);
  const t = (v) => (v === null ? `not reached within ${N_POOL}` : String(v));
  let s = `Anchors needed to reach ${pct(thr, 0)} top-1 (${src}): good views ${t(r.good)} · prefix→continuation ${t(r.split)} · two corruptions ${t(r.corrupt)}.`;
  if (r.good !== null && r.split !== null && r.good > 0) s += ` Prefix→continuation needed ${(r.split / r.good).toFixed(1)}× as many as good views at this level — a number from your run at this pool size, not comparable with the paper's 42× (different mechanism, tiny data).`;
  else if (r.good !== null && r.split === null) s += ' Prefix→continuation never reached this level within the 72-pair pool at this scale (not comparable with the paper\'s 42×).';
  box.textContent = s;
}
function renderChart() {
  const svg = $('#chart'); const W = 760, H = 330, L = 56, R = 16, T = 14, Bt = 44;
  [...svg.querySelectorAll('g.dyn')].forEach((g) => g.remove());
  const g = document.createElementNS('http://www.w3.org/2000/svg', 'g'); g.setAttribute('class', 'dyn');
  const X = (n) => L + ((W - L - R) * n) / N_POOL, Y = (v) => T + (H - T - Bt) * (1 - v);
  const add = (tag, attrs, text) => { const n = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); if (text !== undefined) n.textContent = text; g.append(n); return n; };
  for (let v = 0; v <= 1.0001; v += 0.2) { add('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: '#e5e1d8' }); add('text', { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#625e56' }, Math.round(v * 100) + '%'); }
  for (const n of [0, 12, 24, 36, 48, 60, 72]) { add('line', { x1: X(n), x2: X(n), y1: H - Bt, y2: H - Bt + 5, stroke: '#625e56' }); add('text', { x: X(n), y: H - Bt + 19, 'text-anchor': 'middle', 'font-size': 12, fill: '#625e56' }, String(n)); }
  add('text', { x: (L + W - R) / 2, y: H - 6, 'text-anchor': 'middle', 'font-size': 13, fill: '#1c1b19' }, 'anchor pairs used to learn the rotation');
  add('text', { x: 14, y: (T + H - Bt) / 2, 'text-anchor': 'middle', 'font-size': 13, fill: '#1c1b19', transform: `rotate(-90 14 ${(T + H - Bt) / 2})` }, 'top-1 retrieval, 40 held-out scenes');
  const chance = 1 / NT;
  add('line', { x1: L, x2: W - R, y1: Y(chance), y2: Y(chance), stroke: 'var(--chance)', 'stroke-dasharray': '3 3' });
  add('text', { x: W - R - 4, y: Y(chance) - 4, 'text-anchor': 'end', 'font-size': 11, fill: '#625e56' }, 'chance ' + pct(chance));
  const { series } = currentSeries(), isAvg = !!S.curve.avg;
  for (const m of MODES) {
    const pts = series[m.key]; if (!pts || !pts.length) continue;
    if (isAvg) {
      const up = pts.map((p) => `${X(p.n)},${Y(Math.min(1, p.top1 + (p.top1sd || 0)))}`), dn = pts.slice().reverse().map((p) => `${X(p.n)},${Y(Math.max(0, p.top1 - (p.top1sd || 0)))}`);
      add('polygon', { points: [...up, ...dn].join(' '), fill: m.color, opacity: 0.12 });
    }
    add('polyline', { points: pts.map((p) => `${X(p.n)},${Y(p.top1)}`).join(' '), fill: 'none', stroke: m.color, 'stroke-width': isAvg ? 3 : 2.5, 'stroke-dasharray': m.dash, 'stroke-linejoin': 'round' });
    if (!isAvg || pts.length < 20) pts.forEach((p) => add('circle', { cx: X(p.n), cy: Y(p.top1), r: 3, fill: m.color }));
  }
  svg.append(g);
  $('#cN').textContent = String(S.curve.n);
  const tb = $('#chartTable'); tb.replaceChildren();
  const ns = (series.good || []).map((p) => p.n);
  if (ns.length) {
    const tbl = el('table', { 'aria-label': 'Top-1 retrieval by number of anchors' });
    tbl.append(el('thead', {}, el('tr', {}, el('th', { scope: 'col', text: 'anchors' }), ...MODES.map((m) => el('th', { scope: 'col', class: 'num', text: m.short })))));
    const body = el('tbody');
    ns.forEach((n, i) => body.append(el('tr', {}, el('th', { scope: 'row', text: String(n) }), ...MODES.map((m) => { const p = series[m.key][i]; return el('td', { class: 'num', text: p ? pct(p.top1) + (isAvg && p.top1sd ? ` ±${(100 * p.top1sd).toFixed(1)}` : '') : '–' }); }))));
    tbl.append(body); tb.append(tbl);
  }
  renderReach(); renderTraceLive();
}

// ---------------------------------------------------------------- traces and receipt
function varShare(pca, rows) {
  const Xc = K.subRow(rows, K.colMean(rows)); let tot = 0; for (const r of Xc) tot += K.dot(r, r); tot /= rows.length;
  return pca.variance.reduce((s, v) => s + v, 0) / tot;
}
function renderTraceLive() {
  const box = $('#traceLive'); if (!S.ready || !S.model) return;
  const an = currentAnchors(), r = S.rep, ol = el('ol');
  const li = (...kids) => ol.append(el('li', {}, ...kids));
  li(el('b', { text: 'Encode. ' }), `A = ${S.specA.label} (${S.data.poolA[0].length}-d), B = ${S.specB.label} (${S.data.poolB[0].length}-d), on ${S.device} (${S.dtype}); ${S.timings.nTexts} distinct texts per encoder in ${S.timings.embedSec.toFixed(1)} s.`);
  li(el('b', { text: 'Centre + axes. ' }), `k = ${S.space.k}; the top ${S.space.k} axes keep ${pct(varShare(S.space.pcaA, S.data.poolA))} of A's variance and ${pct(varShare(S.space.pcaB, S.data.poolB))} of B's (fitted on ${S.data.poolA.length} unlabeled texts each, pairs unused).`);
  li(el('b', { text: 'Rotate. ' }), an.A.length ? `${an.A.length} anchor pairs → Procrustes → rank ${S.model.rank}, orthogonality error ${S.ctl.orthErr.toExponential(1)}.` : 'no anchors yet → identity.');
  li(el('b', { text: 'Score on 40 held-out scenes. ' }), `top-1 ${pct(r.before.top1)} → ${an.A.length ? pct(r.after.top1) : '–'}; MRR ${f3(r.before.mrr)} → ${an.A.length ? f3(r.after.mrr) : '–'}; shuffled-pairs control ${S.ctl.shuf ? pct(S.ctl.shuf.top1) : '–'}; encoder A's own ceiling ${pct(S.ctl.ceil.top1)}; CKA ${f3(r.cka)}.`);
  if (S.lastQuery) li(el('b', { text: 'Last query. ' }), `“${S.lastQuery.q}” → top hit through the rotation: “${S.lastQuery.top[0]}”${S.lastQuery.ranks[0] ? `; the true partner ranked ${S.lastQuery.ranks[0]} (no rotation: ${S.lastQuery.ranks[1]}; encoder A itself: ${S.lastQuery.ranks[2]})` : ''}.`);
  box.replaceChildren(ol);
}
function renderTraceRef() {
  const R = REF, box = $('#traceRef'), f = (x) => pct(x);
  const t = el('table', { 'aria-label': 'Recorded reference run' });
  const row = (a, b) => t.append(el('tr', {}, el('th', { scope: 'row', text: a }), el('td', { text: b })));
  row('Encoders', `${R.A.split('/')[1]} → ${R.B.split('/')[1]} (${R.dimA}-d / ${R.dimB}-d), k = ${R.k}`);
  row('Run', `${R.runtime}; recorded ${R.at.slice(0, 10)} (${R.secs.toFixed(0)} s incl. model load)`);
  row(`All ${R.nPool} good anchors`, `top-1 ${f(R.fullGood.before.top1)} → ${f(R.fullGood.after.top1)}; MRR ${R.fullGood.before.mrr.toFixed(3)} → ${R.fullGood.after.mrr.toFixed(3)}; rank ${R.fullGood.rank}; CKA ${R.fullGood.cka.toFixed(3)}`);
  row('Shuffled-pairs control', `top-1 ${f(R.shuffledControl.top1)} (chance ${f(1 / R.nTest)})`);
  row('Encoder A on its own two views', `top-1 ${f(R.withinModelCeiling.top1)}`);
  for (const m of Object.keys(R.curve)) row(`Curve: ${m}`, R.curve[m].map((p) => `${p.n}: ${(100 * p.top1).toFixed(0)}%`).join(' · '));
  box.replaceChildren(el('div', { class: 'tablewrap' }, t), el('p', { class: 'mut', text: 'A recorded run in Node on the builder\'s machine (CPU, fp32) with this page\'s kernel and scenes — to show what a run looks like before you do yours. Your browser\'s numbers can differ noticeably (the CPU/WASM path runs 8-bit quantised weights, WebGPU runs full precision; on one check the same pair scored 80.0% on WebGPU and 72.5% on WASM with all 72 anchors) and are the ones that count.' }));
}
function receipt() {
  const an = S.ready ? currentAnchors() : { A: [] };
  const hosts = [...ledger.hosts.entries()].map(([h, v]) => ({ host: h, n: v.n }));
  return {
    tool: 'platonic-stitch', paper: 'Balestriero & LeCun, arXiv:2610.39302', at: new Date().toISOString(),
    kernelSha256: hashes.kernel, brochureSha256: hashes.brochure, matchesGateRecord: !!hashes.ok,
    gate: { killed: GATE.killed, total: GATE.total, survived: GATE.survived, ignored: GATE.ignored, fuzzFns: GATE.fuzzFns, recorded: GATE.at },
    run: S.ready ? {
      encoderA: S.specA.id, encoderB: S.specB.id, device: S.device, dtype: S.dtype, k: S.space.k, anchors: an.A.length, ownPairs: S.custom.length, rank: S.model.rank, heldOutScenes: NT,
      before: S.rep.before, after: an.A.length ? S.rep.after : null, cka: S.rep.cka, shuffledControl: S.ctl.shuf, encoderAOwnViews: S.ctl.ceil, orthogonalityError: S.ctl.orthErr,
      timingsSec: S.timings, curve: S.curve.n ? { n: S.curve.n, single: S.curve.pts } : null, sweep: S.curve.avg,
    } : null,
    network: { fetches: ledger.total, withBody: ledger.withBody, hosts },
  };
}
function renderReceipt() { $('#receiptPre').textContent = JSON.stringify(receipt(), null, 1); }
$('#btnReceipt').addEventListener('click', async () => {
  renderReceipt(); const txt = $('#receiptPre').textContent, m = $('#receiptMsg');
  try { await navigator.clipboard.writeText(txt); m.textContent = 'Copied to the clipboard.'; }
  catch (_) { const d = $('#receiptBox details'); if (d) d.open = true; m.textContent = 'Clipboard blocked — the receipt is open below; select and copy it.'; }
});
$('#receiptBox details').addEventListener('toggle', renderReceipt);

// ---------------------------------------------------------------- 2-D intuition widget (same kernel)
(function intuition2d() {
  const svg = $('#svg2d'), NS = 'http://www.w3.org/2000/svg';
  const shape = [[-.8, -1], [-.8, -.5], [-.8, 0], [-.8, .5], [-.8, 1], [-.4, 1], [0, 1], [.4, 1], [-.4, 0], [0, 0], [.3, 0], [.7, -.9], [.7, -.4], [-.2, -.9]];
  let learned = null;
  const rngN = () => K.mulberry32(77);
  function pts(theta, noise) {
    const c = Math.cos(theta), s = Math.sin(theta), r = rngN(), g = () => { const u = r() || 1e-9, v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    return shape.map(([x, y]) => [x * c - y * s + noise * g(), x * s + y * c + noise * g()]);
  }
  function draw() {
    const th = (Number($('#angIn').value) * Math.PI) / 180, noise = Number($('#noiseIn').value);
    $('#angVal').textContent = $('#angIn').value; $('#noiseVal').textContent = noise.toFixed(2);
    const Bp = pts(th, noise), shown = learned ? K.applyRotation(Bp, learned.Q) : Bp;
    svg.replaceChildren();
    const g = document.createElementNS(NS, 'g'); g.setAttribute('transform', 'scale(1,-1)'); svg.append(g);
    const dots = (P, fill, r) => P.forEach(([x, y]) => { const c = document.createElementNS(NS, 'circle'); c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', r); c.setAttribute('fill', fill); c.setAttribute('opacity', '.85'); g.append(c); });
    const ax = (x1, y1, x2, y2) => { const l = document.createElementNS(NS, 'line'); for (const [k, v] of Object.entries({ x1, y1, x2, y2, stroke: '#d9d4c9', 'stroke-width': 0.02 })) l.setAttribute(k, v); g.append(l); };
    ax(-2, 0, 2, 0); ax(0, -2, 0, 2);
    dots(shape, '#17703a', 0.07); dots(shown, '#1f5f8b', 0.045);
    return { Bp };
  }
  function learn() {
    const th = (Number($('#angIn').value) * Math.PI) / 180, { Bp } = draw();
    const { Q } = K.procrustes(Bp, shape); learned = { Q };
    const ang = (Math.atan2(Q[0][1], Q[0][0]) * 180) / Math.PI, back = K.applyRotation(Bp, Q);
    let rms = 0; back.forEach((p, i) => { rms += (p[0] - shape[i][0]) ** 2 + (p[1] - shape[i][1]) ** 2; }); rms = Math.sqrt(rms / back.length);
    draw();
    $('#out2d').textContent = `B was turned by ${Number($('#angIn').value)}°. The learned Q turns the x-axis by ${ang.toFixed(1)}° — the inverse (${(-Number($('#angIn').value)).toFixed(0)}° expected). Remaining distance to cloud A: ${rms.toFixed(3)} (RMS${Number($('#noiseIn').value) > 0 ? ', limited by the noise you added' : ''}).`;
    void th;
  }
  const reset = () => { learned = null; draw(); $('#out2d').textContent = 'Cloud A (green) and cloud B (blue) are not aligned yet.'; };
  $('#angIn').addEventListener('input', reset); $('#noiseIn').addEventListener('input', reset);
  $('#btn2d').addEventListener('click', learn); $('#btn2dR').addEventListener('click', reset);
  draw();
})();

// ---------------------------------------------------------------- cost calculator (all arithmetic in the gated brochure kernel)
const EXAMPLE = { cPairs: 100000, cPer: 0.05, cRetr: 4, cHrs: 40, cRate: 2, cSeats: 25, cSeatP: 30, cAnch: 200, cAnchP: 2.5, cSup: 1000, cYears: 3 };
let costIsExample = false;
function readCost() {
  const v = (id) => { const x = parseFloat($('#' + id).value); return Number.isFinite(x) ? x : 0; };
  return { pairedPairs: v('cPairs'), costPerPair: v('cPer'), retrainsPerYear: v('cRetr'), gpuHoursPerRetrain: v('cHrs'), gpuRate: v('cRate'), seats: v('cSeats'), seatPricePerMonth: v('cSeatP'), anchors: v('cAnch'), costPerAnchor: v('cAnchP'), supportPerYear: v('cSup'), years: v('cYears') };
}
function renderCost() {
  const r = B.costCase(readCost()), out = $('#costOut'), m = B.money;
  if (!r.comparable) { out.replaceChildren(el('p', { class: 'mut', text: 'Enter figures for at least one of the two current routes (paired data + retraining, or a hosted product) to compare. Empty fields count as zero.' })); return; }
  const line = (label, who, val, bold) => el('tr', {}, el('th', { scope: 'row', text: label }), el('td', { text: who }), el('td', { class: 'num', text: m(val) }));
  const tbl = el('table', { 'aria-label': 'Cost comparison' });
  tbl.append(el('thead', {}, el('tr', {}, el('th', { scope: 'col', text: 'Line' }), el('th', { scope: 'col', text: 'Route' }), el('th', { class: 'num', scope: 'col', text: `Over ${r.years} year(s)` }))));
  const tb = el('tbody');
  tb.append(line('Paired data (one-off)', 'Retrain/fine-tune', r.lines.pairedData), line('GPU retraining', 'Retrain/fine-tune', r.lines.retrain), line('Total', 'Retrain/fine-tune', r.totals.diy),
    line('Seats × price × months', 'Hosted product', r.lines.hosted),
    line('Labelling the anchor pairs (one-off)', 'One rotation', r.lines.stitchLabelling), line('Support / engineering', 'One rotation', r.lines.stitchSupport), line('Compute (your users\' devices)', 'One rotation', r.lines.stitchCompute), line('Total', 'One rotation', r.totals.stitch));
  tbl.append(tb);
  const verdict = (name, v) => v.path <= 0 ? '' : (v.saving >= 0 ? `Against ${name}: saves ${m(v.saving)} (${v.pct.toFixed(0)}%).` : `Against ${name}: costs ${m(-v.saving)} MORE (${(-v.pct).toFixed(0)}% more) at these figures.`);
  out.replaceChildren(
    costIsExample ? el('div', { class: 'notice', text: 'ILLUSTRATIVE EXAMPLE VALUES — not market data and not a quote. Replace them with your own figures.' }) : el('div'),
    el('div', { class: 'tablewrap' }, tbl),
    el('p', {}, el('strong', { text: [verdict('retrain/fine-tune', r.vsDiy), verdict('a hosted product', r.vsHosted)].filter(Boolean).join(' ') })),
    el('p', { class: 'mut', text: 'Assumes the two encoders already exist and agree well enough on your data to be worth rotating (find out with the lab above). The rotation does not replace training a better encoder.' }));
}
for (const id of Object.keys(EXAMPLE)) $('#' + id).addEventListener('input', () => { costIsExample = false; renderCost(); });
$('#btnEx').addEventListener('click', () => { for (const [id, v] of Object.entries(EXAMPLE)) $('#' + id).value = String(v); costIsExample = true; renderCost(); });
$('#btnCostClear').addEventListener('click', () => { for (const id of Object.keys(EXAMPLE)) $('#' + id).value = id === 'cYears' ? '3' : ''; costIsExample = false; renderCost(); });

// ---------------------------------------------------------------- wire-up
function renderAll() {
  fillPicker(); renderViewEx(); refit(); renderD1(); renderChart(); renderReceipt();
}
renderTraceRef(); renderLedger();
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
  navigator.serviceWorker.register('sw.js').catch(() => { /* offline shell is a bonus, not a requirement */ });
}
window.addEventListener('load', renderLedger);
