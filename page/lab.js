// lab.js — the JEPA lab. Trains the paper's encoders FROM SCRATCH in this tab: an image JEPA and a text JEPA (and the next-token baseline)
// on a procedural world, each under its own view regime, separately — then measures how aligned they ended up, live, against samples seen.
// The training kernel (src/train.mjs, nn.mjs, jepa.mjs, world.mjs, align.mjs, analysis.mjs) is the gated code; this file is DOM + a Worker.

// ---------------------------------------------------------------- the module graph, built from the embedded gated sources
const SRC = (id) => $(`#${id}-src`).textContent;
const DEPS = { kernel: [], world: ['kernel'], nn: ['kernel'], jepa: ['nn'], align: ['kernel', 'world'], analysis: [], train: ['kernel', 'world', 'nn', 'jepa'], gpu: [] };
const modUrls = {};
function blobFor(name) {
  if (modUrls[name]) return modUrls[name];
  for (const d of DEPS[name]) blobFor(d);
  const text = SRC(name).replace(/from '\.\/(\w+)\.mjs'/g, (m, d) => `from '${modUrls[d]}'`);
  return (modUrls[name] = URL.createObjectURL(new Blob([text], { type: 'text/javascript' })));
}
for (const n of Object.keys(DEPS)) blobFor(n);
const [LT, LN, LA, LS, LW, LJ] = await Promise.all(['train', 'nn', 'align', 'analysis', 'world', 'jepa'].map((n) => import(modUrls[n])));
const LK = K;

const WORKER_SRC = `
import * as T from '${modUrls.train}'; import * as N from '${modUrls.nn}'; import * as A from '${modUrls.align}'; import { makeGpuBackend } from '${modUrls.gpu}';
const RPC = new Set(['rotationReport', 'retrievalCaptioner', 'pairFreeScore', 'pairCurve']);
let be = N.cpuBackend, stop = false;
self.onmessage = async (e) => {
  const m = e.data;
  if (m.cmd === 'init') {
    if (m.device !== 'cpu') { try { const g = await makeGpuBackend(); if (g) be = g; } catch (_) {} }
    self.postMessage({ type: 'ready', backend: be.name });
  } else if (m.cmd === 'stop') { stop = true; }
  else if (m.cmd === 'rpc') {
    try { if (!RPC.has(m.fn)) throw new Error('not allowed: ' + m.fn); self.postMessage({ type: 'rpc', id: m.id, result: A[m.fn](...m.args) }); }
    catch (err) { self.postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) }); }
  }
  else if (m.cmd === 'train') {
    stop = false; const c = m.cfg, t0 = performance.now();
    try {
      let cfg = { ...c };
      if (c.world) { const w = T.makeWorld(c.world.seed, c.world.nVal, c.world.nTest); cfg.worldTrain = w.split.train; cfg.evalSets = w; }
      if (c.groups) cfg.textSource = T.groupsTextSource(c.groups);
      const r = await T.trainRun(be, cfg, {
        shouldStop: () => stop,
        onStep: (s, l) => { if (s % 5 === 0) self.postMessage({ type: 'step', id: m.id, step: s, loss: l, ms: performance.now() - t0 }); },
        onCheckpoint: (ck) => { const val = ck.val.slice(), test = ck.test.slice(); self.postMessage({ type: 'ck', id: m.id, step: ck.step, samples: ck.samples, observations: ck.observations, loss: ck.loss, val, test, feat: ck.feat }, [val.buffer, test.buffer]); },
      });
      self.postMessage({ type: 'done', id: m.id, secs: (performance.now() - t0) / 1000, stopped: stop, model: c.exportModel ? T.encoderToJSON(r.enc, c.vocabList || null) : null });
    } catch (err) { self.postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) }); }
  }
};`;
let worker = null, workerBackend = null, jobId = 0;
const waiting = new Map();
async function getWorker() {
  if (worker) return worker;
  worker = new Worker(URL.createObjectURL(new Blob([WORKER_SRC], { type: 'text/javascript' })), { type: 'module' });
  const ready = new Promise((res, rej) => { worker.onerror = (e) => rej(new Error(e.message || 'worker failed')); waiting.set('ready', res); });
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'ready') { workerBackend = m.backend; waiting.get('ready')(m); return; }
    const h = waiting.get(m.id); if (h) h(m);
  };
  worker.postMessage({ cmd: 'init', device: $('#selDev') && $('#selDev').value === 'wasm' ? 'cpu' : 'auto' });
  await ready;
  return worker;
}
// run one training job; handlers.step / handlers.ck get progress; resolves with the 'done' message
async function runJob(cfg, handlers = {}) {
  const w = await getWorker(), id = ++jobId;
  return new Promise((resolve, reject) => {
    waiting.set(id, (m) => {
      if (m.type === 'step' && handlers.step) handlers.step(m);
      else if (m.type === 'ck' && handlers.ck) handlers.ck(m);
      else if (m.type === 'done') { waiting.delete(id); resolve(m); }
      else if (m.type === 'error') { waiting.delete(id); reject(new Error(m.message)); }
    });
    w.postMessage({ cmd: 'train', id, cfg });
  });
}
const stopJobs = () => { if (worker) worker.postMessage({ cmd: 'stop' }); };
// the heavy alignment maths (each call whitens 300 × 64 clouds) runs in the worker so the page never freezes
async function callAlign(fn, ...args) {
  const w = await getWorker(), id = ++jobId;
  return new Promise((resolve, reject) => { waiting.set(id, (m) => { waiting.delete(id); if (m.type === 'rpc') resolve(m.result); else reject(new Error(m.message || 'alignment failed')); }); w.postMessage({ cmd: 'rpc', id, fn, args }); });
}

// ---------------------------------------------------------------- generic chart (SVG): lines with optional bands, log-x
function lineChart(svg, { series, xLabel, yLabel, yMax, chance, logX = true }) {
  const W_ = 760, H_ = 330, L = 58, R = 16, T_ = 14, Bt = 46, NS = 'http://www.w3.org/2000/svg';
  svg.replaceChildren(...[...svg.children].filter((c) => c.tagName === 'title' || c.tagName === 'desc'));
  const g = document.createElementNS(NS, 'g'); svg.append(g);
  const add = (tag, attrs, text) => { const n = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); if (text !== undefined) n.textContent = text; g.append(n); return n; };
  const xs = series.flatMap((s) => s.points.map((p) => p.x)).filter((x) => x > 0);
  if (!xs.length) { add('text', { x: W_ / 2, y: H_ / 2, 'text-anchor': 'middle', 'font-size': 14, fill: '#625e56' }, 'Nothing to plot yet.'); return; }
  const x0 = Math.min(...xs), x1 = Math.max(...xs), lx = (x) => (logX ? Math.log(x) : x), X = (x) => L + ((W_ - L - R) * (lx(x) - lx(x0))) / Math.max(1e-9, lx(x1) - lx(x0));
  const ymax = yMax || Math.max(0.05, ...series.flatMap((s) => s.points.map((p) => (p.y + (p.sd || 0))))) * 1.1, Y = (v) => T_ + (H_ - T_ - Bt) * (1 - Math.min(1, Math.max(0, v / ymax)));
  for (let i = 0; i <= 5; i++) { const v = (ymax * i) / 5; add('line', { x1: L, x2: W_ - R, y1: Y(v), y2: Y(v), stroke: '#e5e1d8' }); add('text', { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#625e56' }, v.toFixed(ymax < 0.5 ? 2 : 1)); }
  const ticks = logX ? [...new Set(xs)].sort((a, b) => a - b) : [x0, x1];
  ticks.forEach((t, i) => { if (ticks.length > 7 && i % 2) return; add('line', { x1: X(t), x2: X(t), y1: H_ - Bt, y2: H_ - Bt + 5, stroke: '#625e56' }); add('text', { x: X(t), y: H_ - Bt + 19, 'text-anchor': 'middle', 'font-size': 11, fill: '#625e56' }, t >= 1000 ? `${Math.round(t / 100) / 10}k` : String(Math.round(t))); });
  add('text', { x: (L + W_ - R) / 2, y: H_ - 6, 'text-anchor': 'middle', 'font-size': 13, fill: '#1c1b19' }, xLabel);
  add('text', { x: 14, y: (T_ + H_ - Bt) / 2, 'text-anchor': 'middle', 'font-size': 13, fill: '#1c1b19', transform: `rotate(-90 14 ${(T_ + H_ - Bt) / 2})` }, yLabel);
  if (chance !== undefined) { add('line', { x1: L, x2: W_ - R, y1: Y(chance), y2: Y(chance), stroke: 'var(--chance)', 'stroke-dasharray': '3 3' }); add('text', { x: W_ - R - 4, y: Y(chance) - 4, 'text-anchor': 'end', 'font-size': 11, fill: '#625e56' }, 'chance ' + chance.toFixed(3)); }
  for (const s of series) {
    const pts = s.points.filter((p) => p.x > 0 && Number.isFinite(p.y)); if (!pts.length) continue;
    if (pts.some((p) => p.sd)) add('polygon', { points: [...pts.map((p) => `${X(p.x)},${Y(p.y + (p.sd || 0))}`), ...pts.slice().reverse().map((p) => `${X(p.x)},${Y(Math.max(0, p.y - (p.sd || 0)))}`)].join(' '), fill: s.color, opacity: 0.12 });
    add('polyline', { points: pts.map((p) => `${X(p.x)},${Y(p.y)}`).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 3, 'stroke-dasharray': s.dash || '', 'stroke-linejoin': 'round' });
    pts.forEach((p) => add('circle', { cx: X(p.x), cy: Y(p.y), r: 3.2, fill: s.color }));
  }
}
const REG = {
  good: { label: 'Good-view JEPA — two captions of one scene', short: 'good views', color: 'var(--good)', dash: '' },
  bad: { label: 'Bad-view JEPA — two maskings of one caption', short: 'masked spans', color: 'var(--split)', dash: '7 4' },
  prefix: { label: 'Prefix→continuation JEPA — next-token’s positives', short: 'prefix→continuation', color: 'var(--corrupt)', dash: '2 4' },
  nt: { label: 'Next-token model — causal, tied softmax head', short: 'next-token', color: 'var(--acc2)', dash: '10 3 2 3' },
};
function legendInto(el_, keys) { el_.replaceChildren(); for (const k of keys) { const s = el('span', { text: REG[k].short }); s.style.setProperty('--c', REG[k].color); el_.append(s); } }

// ---------------------------------------------------------------- the lab state
const LAB = { running: false, runs: {}, curves: {}, recorded: null, world: null, final: {} };
const PRESETS = { quick: { steps: 750, evalAt: [47, 94, 188, 375, 750], label: 'Quick' }, standard: { steps: 1500, evalAt: [94, 188, 375, 750, 1500], label: 'Standard' }, full: { steps: 3000, evalAt: [94, 188, 375, 750, 1500, 3000], label: 'Full (the sealed design)' } };
const KP = 8;
const toF = (arr) => (arr instanceof Float32Array ? arr : Float32Array.from(arr));

function pctN(x, d = 3) { return Number.isFinite(x) ? x.toFixed(d) : '–'; }
function labProgress(id, text, frac) {
  const row = $(`#run-${id}`);
  if (!row) return;
  row.querySelector('.status').textContent = text; row.querySelector('.bar > i').style.width = Math.round(100 * frac) + '%';
}
function buildRunRows(list) {
  const box = $('#trRuns'); box.replaceChildren();
  for (const [m, r] of list) {
    const id = `${m}-${r}`, row = el('div', { class: 'card', id: `run-${id}` }, el('div', { class: 'status', text: `${m} · ${r} — waiting` }), el('div', { class: 'bar' }, el('i')));
    box.append(row);
  }
}
async function curveFor(r) {
  const im = LAB.runs['image-good']; if (!im || !im.final) return [];
  const cks = LAB.runs[`text-${r}`]?.cks || [];
  for (const ck of cks) if (!ck.rep) ck.rep = await callAlign('rotationReport', im.final.val, ck.val, im.final.test, ck.test, ck.feat, ck.feat, KP);
  return cks.map((ck) => ({ step: ck.step, samples: ck.samples, observations: ck.observations, mutual: ck.rep.mutual, residual: ck.rep.residual, r1: ck.rep.r1 }));
}
function renderLabCharts() {
  const keys = ['good', 'bad', 'prefix', 'nt'].filter((r) => LAB.curves[r] && LAB.curves[r].length);
  const rec = LAB.recorded;
  const sA = [], sR = [];
  for (const r of keys) { sA.push({ ...REG[r], points: LAB.curves[r].map((p) => ({ x: p.samples, y: p.mutual })) }); sR.push({ ...REG[r], points: LAB.curves[r].map((p) => ({ x: p.samples, y: p.residual })) }); }
  const nT = 300;
  lineChart($('#chartAlign'), { series: sA, xLabel: 'training items seen by the text encoder (log scale)', yLabel: 'mutual 10-NN with the image JEPA', chance: 10 / nT, yMax: undefined });
  lineChart($('#chartRes'), { series: sR, xLabel: 'training items seen by the text encoder (log scale)', yLabel: `residual after ONE rotation (k = ${KP}; 0 = aligned, 1 = unrelated)`, yMax: 1.1, chance: undefined });
  legendInto($('#trLegend'), keys.length ? keys : ['good', 'bad', 'prefix', 'nt']);
  void rec;
  renderLabTable(); renderRatio();
}
function renderLabTable() {
  const box = $('#trTable'); box.replaceChildren();
  const rows = ['good', 'bad', 'prefix', 'nt'].filter((r) => LAB.curves[r] && LAB.curves[r].length);
  if (!rows.length) return;
  const t = el('table', { 'aria-label': 'Alignment at the end of training' });
  t.append(el('thead', {}, el('tr', {}, ...['Text encoder trained with', 'mutual 10-NN', `residual after one rotation (k = ${KP})`, 'R@1 through the rotation', 'items seen'].map((h, i) => el('th', { scope: 'col', class: i ? 'num' : '', text: h })))));
  const b = el('tbody');
  for (const r of rows) { const p = LAB.curves[r].at(-1); b.append(el('tr', {}, el('th', { scope: 'row', text: REG[r].label }), el('td', { class: 'num', text: pctN(p.mutual) }), el('td', { class: 'num', text: pctN(p.residual) }), el('td', { class: 'num', text: pctN(p.r1) }), el('td', { class: 'num', text: String(p.samples) }))); }
  t.append(b); box.append(el('div', { class: 'tablewrap' }, t));
}
// The paper's comparison: the alignment a slow regime ends at, and how many items good views need to reach it.
function renderRatio() {
  const box = $('#trRatio'), g = LAB.curves.good;
  if (!g || g.length < 2) { box.textContent = 'Train the regimes to see how many items each needs.'; return; }
  const parts = [];
  for (const r of ['nt', 'bad', 'prefix']) {
    const c = LAB.curves[r]; if (!c || c.length < 2) continue;
    const level = c.at(-1).mutual, rr = LS.sampleRatio(c.map((p) => ({ samples: p.samples, value: p.mutual })), g.map((p) => ({ samples: p.samples, value: p.mutual })), level);
    parts.push(rr ? `${REG[r].short} ends at ${pctN(level)}, first reached after ${Math.round(rr.slowSamples)} items; good views after ${Math.round(rr.fastSamples)} → ${rr.bound === 'atMost' ? '≤ ' : rr.bound === 'atLeast' ? '≥ ' : ''}${rr.ratio.toFixed(1)}× fewer.` : `${REG[r].short} reached ${pctN(level)}; good views never matched that in this run.`);
  }
  box.textContent = parts.join(' ');
}

// text checkpoints arrive while training goes on: score them in the worker, then redraw (a regime's calls never overlap)
const liveBusy = {};
async function liveCurve(r) {
  if (liveBusy[r]) { liveBusy[r].again = true; return liveBusy[r].p; }
  const st = liveBusy[r] = { again: false };
  st.p = (async () => { do { st.again = false; LAB.curves[r] = await curveFor(r); renderLabCharts(); } while (st.again); delete liveBusy[r]; })();
  return st.p;
}
async function startLab() {
  if (LAB.running) return;
  const preset = PRESETS[$('#trPreset').value], seed = Math.max(1, Math.floor(Number($('#trSeed').value) || 1));
  LAB.running = true; LAB.runs = {}; LAB.curves = {}; $('#trStart').disabled = true; $('#trStop').disabled = false; $('#trShow').hidden = true;
  const list = [['image', 'good'], ['text', 'good'], ['text', 'bad'], ['text', 'prefix'], ['text', 'nt']];
  if ($('#trImageBad').checked) list.push(['image', 'bad']);
  buildRunRows(list);
  $('#trStatus').textContent = 'Starting the training worker…';
  try {
    await getWorker();
    $('#trDevice').className = 'badge ' + (workerBackend === 'webgpu' ? 'gpu' : 'cpu');
    $('#trDevice').textContent = workerBackend === 'webgpu' ? 'training on WebGPU' : 'training on the CPU (WebGPU unavailable)';
    LAB.world = LT.makeWorld(7771217, 300, 300);
    for (const [m, r] of list) {
      const id = `${m}-${r}`; LAB.runs[id] = { cks: [], final: null };
      $('#trStatus').textContent = `Training ${m} · ${r} from scratch (${preset.steps} steps × 128 items)…`;
      const done = await runJob({ modality: m, regime: r, seed: seed * 1000 + (m === 'image' ? 1 : 2), steps: preset.steps, batch: 128, lr: 0.005, lambda: 0.02, slices: 64, evalAt: preset.evalAt, world: { seed: 7771217, nVal: 300, nTest: 300 } }, {
        step: (s) => labProgress(id, `${m} · ${r} — step ${s.step}/${preset.steps} · loss ${s.loss.toFixed(3)} · ${(s.step / (s.ms / 1000)).toFixed(1)} steps/s`, s.step / preset.steps),
        ck: (c) => {
          const ck = { step: c.step, samples: c.samples, observations: c.observations, val: c.val, test: c.test, feat: c.feat };
          LAB.runs[id].cks.push(ck); LAB.runs[id].final = ck;
          if (m === 'text' && c.step > 0) liveCurve(r);
        },
      });
      labProgress(id, `${m} · ${r} — ${done.stopped ? 'stopped' : 'done'} in ${done.secs.toFixed(0)} s`, 1);
      if (done.stopped) break;
    }
    await Promise.all(['good', 'bad', 'prefix', 'nt'].map((r) => liveCurve(r)));
    $('#trStatus').textContent = 'Training finished. Scroll for the showcases: a captioner and a pair-free rotation made from the encoders you just trained.';
    renderLabCharts(); $('#trShow').hidden = false; $('#btnCap').click();
  } catch (err) { $('#trStatus').textContent = 'Training failed: ' + String(err && err.message || err); }
  finally { LAB.running = false; $('#trStart').disabled = false; $('#trStop').disabled = true; }
}
$('#trStart').addEventListener('click', startLab);
$('#trStop').addEventListener('click', () => { stopJobs(); $('#trStatus').textContent = 'Stopping after the current step…'; });

// ---------------------------------------------------------------- showcases: the one-rotation captioner and the pair-free rotation
function pngOf(px) { const c = document.createElement('canvas'); c.width = c.height = LW.IMG; const g = c.getContext('2d'), im = g.createImageData(LW.IMG, LW.IMG); for (let i = 0; i < LW.IMG * LW.IMG; i++) { im.data[i * 4] = px[i * 3] * 255; im.data[i * 4 + 1] = px[i * 3 + 1] * 255; im.data[i * 4 + 2] = px[i * 3 + 2] * 255; im.data[i * 4 + 3] = 255; } g.putImageData(im, 0, 0); c.className = 'pix'; c.setAttribute('role', 'img'); return c; }
$('#btnCap').addEventListener('click', async () => {
  const im = LAB.runs['image-good']?.final, W_ = LAB.world; if (!im || !W_) return;
  const box = $('#capOut'); box.replaceChildren(el('div', { class: 'status', text: 'Fitting one rotation per text encoder…' }));
  const nPairs = Math.max(2, Math.min(300, Math.floor(Number($('#capPairs').value) || 16))), cmp = [];
  const states = Array.from(W_.test.states);
  for (const r of ['good', 'bad', 'prefix', 'nt']) {
    const t = LAB.runs[`text-${r}`]?.final; if (!t) continue;
    const res = await callAlign('retrievalCaptioner', im.val, t.val, im.test, t.test, im.feat, t.feat, KP, states, states, nPairs);
    cmp.push([r, res]);
  }
  box.replaceChildren();
  if (!cmp.length) return;
  const tbl = el('table', { 'aria-label': 'Captioner scores' }); tbl.append(el('thead', {}, el('tr', {}, el('th', { scope: 'col', text: `Text encoder (rotation fitted on ${nPairs} pairs)` }), el('th', { scope: 'col', class: 'num', text: 'exact scene' }), el('th', { scope: 'col', class: 'num', text: 'attributes right (of 5)' }))));
  const tb = el('tbody'); for (const [r, res] of cmp) tb.append(el('tr', {}, el('th', { scope: 'row', text: REG[r].label }), el('td', { class: 'num', text: pctN(res.exact, 2) }), el('td', { class: 'num', text: pctN(res.attr, 2) }))); tbl.append(tb);
  box.append(el('div', { class: 'tablewrap' }, tbl), el('p', { class: 'mut', text: `Chance: exact ${(1 / states.length).toFixed(3)}, attributes 0.25 (0.247 for two random scenes). Each row retrieves, for a test image, the nearest of the ${states.length} test captions through ONE rotation — the image encoder and the text encoder never saw each other's data.` }));
  const best = cmp.find(([r]) => r === 'good');
  if (best) {
    const ex = el('div', { class: 'grid g3' });
    for (const i of [3, 41, 87, 140, 205, 266]) {
      const hit = best[1].hits[i], px = W_.test.images.subarray(i * LW.IMG_DIM, (i + 1) * LW.IMG_DIM);
      ex.append(el('div', { class: 'card' }, pngOf(px), el('div', { class: 'mono', text: 'true: ' + LW.decodeTokens(W_.test.caps.subarray(i * LT.SEQ, (i + 1) * LT.SEQ)) }), el('div', { class: 'mono', text: 'retrieved: ' + LW.decodeTokens(W_.test.caps.subarray(hit * LT.SEQ, (hit + 1) * LT.SEQ)) })));
    }
    box.append(el('h4', { text: 'Examples from the good-view text encoder' }), ex);
  }
});
$('#capPairs').addEventListener('change', () => $('#btnCap').click());
$('#btnPF').addEventListener('click', async () => {
  const im = LAB.runs['image-good']?.final, out = $('#pfOut'); if (!im) return;
  $('#btnPF').disabled = true; out.textContent = 'Searching for the rotation with no pairs… (the pairing is used only to score the result)'; await sleep(30);
  const rows_ = [];
  for (const r of ['good', 'bad', 'prefix', 'nt']) {
    const t = LAB.runs[`text-${r}`]?.final; if (!t) continue;
    const s = await callAlign('pairFreeScore', im.val, t.val, im.test, t.test, im.feat, t.feat, KP, { iters: 25 }); rows_.push([r, s]);
  }
  const tbl = el('table', { 'aria-label': 'Pair-free rotation scores' }); tbl.append(el('thead', {}, el('tr', {}, el('th', { scope: 'col', text: 'Text encoder (NO pairs used to find the rotation)' }), el('th', { scope: 'col', class: 'num', text: 'image→caption R@1' }), el('th', { scope: 'col', class: 'num', text: 'R@5' }), el('th', { scope: 'col', class: 'num', text: 'residual' }))));
  const tb = el('tbody'); for (const [r, s] of rows_) tb.append(el('tr', {}, el('th', { scope: 'row', text: REG[r].label }), el('td', { class: 'num', text: pctN(s.r1, 3) }), el('td', { class: 'num', text: pctN(s.r5, 3) }), el('td', { class: 'num', text: pctN(s.residual, 3) }))); tbl.append(tb);
  out.replaceChildren(el('div', { class: 'tablewrap' }, tbl), el('p', { class: 'mut', text: `Chance R@1: ${(1 / 300).toFixed(4)}. Method: each cloud is whitened with its own statistics, points are matched by the rotation-invariant geometry of their neighbourhoods, then Procrustes and nearest-neighbour matching alternate. This is our compact stand-in for the pair-free methods the paper uses (Schnaus et al.); it is not that method.` }));
  $('#btnPF').disabled = false;
});

// ---------------------------------------------------------------- the pairs curve: how many pairs fix the rotation
$('#btnPairs').addEventListener('click', async () => {
  const im = LAB.runs['image-good']?.final, t = LAB.runs['text-good']?.final, nt = LAB.runs['text-nt']?.final; if (!im || !t) return;
  const counts = [2, 4, 8, 16, 32, 64, 150, 300];
  const mk = (tt) => callAlign('pairCurve', im.val, tt.val, im.test, tt.test, im.feat, tt.feat, KP, counts);
  $('#pairsNote').textContent = 'Fitting the rotation on 2 … 300 pairs…';
  const series = [{ ...REG.good, points: (await mk(t)).map((c) => ({ x: c.n, y: c.r1 })) }]; if (nt) series.push({ ...REG.nt, points: (await mk(nt)).map((c) => ({ x: c.n, y: c.r1 })) });
  lineChart($('#chartPairs'), { series, xLabel: 'pairs used to fit the ONE rotation (log scale)', yLabel: 'image→caption R@1 on held-out scenes', chance: 1 / 300 });
  $('#pairsNote').textContent = `With k = ${KP} dimensions the rotation is fixed by about ${KP} well-spread pairs (Proposition 2 of the paper); the curve shows where yours flattens.`;
});

// ---------------------------------------------------------------- the recorded (sealed) run
async function loadRecorded() {
  const rec = JSON.parse($('#sealed-json').textContent);
  if (!rec || !rec.curves) { $('#trStatus').textContent = 'No recorded run is embedded in this build.'; return; }
  LAB.recorded = rec; LAB.curves = {};
  for (const r of Object.keys(rec.curves)) LAB.curves[r] = rec.curves[r].map((p) => ({ step: p.step, samples: p.samples, observations: p.observations, mutual: p.mutual, residual: p.residual, r1: p.r1 }));
  renderLabCharts(); $('#trStatus').textContent = `Showing the recorded sealed run (${rec.config.modelSeeds.length} seeds, world seed ${rec.config.worldSeed}, ${rec.config.steps} steps) — Node CPU, kernels ${Object.entries(rec.kernelHashes).filter(([f]) => ['train.mjs', 'jepa.mjs', 'nn.mjs', 'world.mjs', 'align.mjs'].includes(f)).map(([f, h]) => f.replace('.mjs', '') + ':' + h.slice(0, 8)).join(' ')}.`;
}

// ---------------------------------------------------------------- the sealed run, as tables (every number below is read from the embedded record)
const RNAME = { good: 'Good views (two captions of one scene)', bad: 'Masked spans (two maskings of one caption)', prefix: 'Prefix → continuation', nt: 'Next-token' };
function tableOf(label, head, rows) {
  const t = el('table', { 'aria-label': label }); t.append(el('thead', {}, el('tr', {}, ...head.map((h, i) => el('th', { scope: 'col', class: i ? 'num' : '', text: h })))));
  const b = el('tbody'); for (const r of rows) b.append(el('tr', {}, ...r.map((c, i) => (i ? el('td', { class: 'num', text: String(c) }) : el('th', { scope: 'row', text: String(c) }))))); t.append(b);
  return el('div', { class: 'tablewrap' }, t);
}
const sd = (m, s, d = 3) => (Number.isFinite(m) ? m.toFixed(d) : '–') + (Number.isFinite(s) ? ' ± ' + s.toFixed(d) : '');
function renderSealed() {
  const box = $('#sealedView'), crit = $('#critiqueData'); let rec = null;
  try { rec = JSON.parse($('#sealed-json').textContent); } catch (e) { rec = null; }
  if (!rec || !rec.curves) { box.replaceChildren(el('p', { class: 'mut', text: 'The recorded run is still being sealed for this build.' })); return; }
  const n = rec.config.modelSeeds.length, last = (r) => rec.curves[r].at(-1), regs = ['good', 'bad', 'prefix', 'nt'], others = ['bad', 'prefix', 'nt'];
  const sd1 = others.every((o) => last('good').perSeed.every((g, i) => g > last(o).perSeed[i])), sd2 = others.every((o) => last('good').residualPerSeed.every((g, i) => g < last(o).residualPerSeed[i]));
  const ntR = rec.sampleRatio.nt, gc = rec.curves.good.map((p) => ({ samples: p.samples, value: p.mutual }));
  const ratio = ntR.bound === 'atMost' ? null : ntR.ratio, cap = rec.captioner['text-good|pairs-' + rec.config.nVal];
  const v = [['S1', 'Good views align higher than masked spans, prefix→continuation and next-token, in every seed', sd1], ['S2', 'Lower residual after one rotation (k = 8) than all three, in every seed', sd2],
    ['S3', 'Good views reach next-token’s final alignment with ≥ 3× fewer items', ratio !== null && ratio >= 3], ['S4', 'One-rotation captioner retrieves the exact scene at ≥ 3× chance (300 pairs)', !!cap && cap.exact >= 3 * rec.captionerChance.exact]];
  const out = [];
  out.push(el('p', { text: `${n} model seeds, world seed ${rec.config.worldSeed} (never used while building), ${rec.config.steps} steps × ${rec.config.batch} items, ${rec.config.nVal} validation and ${rec.config.nTest} test scenes the encoders never train on. Trained on the CPU in Node from the same kernels the page runs; scored ${rec.at.slice(0, 10)}. Kernel hashes: ${Object.entries(rec.kernelHashes).filter(([f]) => ['jepa.mjs', 'nn.mjs', 'align.mjs', 'train.mjs', 'world.mjs'].includes(f)).map(([f, h]) => f.replace('.mjs', '') + ' ' + h.slice(0, 8)).join(' · ')}.` }));
  out.push(el('h4', { text: 'The four claims written before the run' }));
  const vt = el('div', { class: 'tablewrap' }, el('table', { 'aria-label': 'Pre-registered claims and outcomes' }, el('tbody', {}, ...v.map(([id, txt, ok]) => el('tr', {}, el('th', { scope: 'row', text: id }), el('td', { text: txt }), el('td', { class: 'num', text: ok ? 'cleared' : 'missed' }))))));
  out.push(vt);
  out.push(el('h4', { text: 'Alignment with the image encoder, end of training (mean ± sd over seeds)' }));
  out.push(tableOf('Final alignment by text regime', ['Text regime', 'Mutual 10-NN', 'Untrained, same encoders', 'Residual k = 8', 'R@1 after one rotation', 'Items seen'], regs.map((r) => { const p = last(r); return [RNAME[r], sd(p.mutual, p.mutualSd), pctN(rec.untrained[r]), sd(p.residual, p.residualSd), pctN(p.r1), p.samples]; })));
  out.push(el('p', { class: 'mut', text: `Chance for mutual 10-NN is ${pctN(10 / (rec.config.nTest - 1))}; residual 1 means unrelated, 0 means identical up to the rotation. Untrained text encoders already sit near the chance floor, so the lift above it is what training bought.` }));
  out.push(el('h4', { text: 'Residual after ONE rotation, by number of kept dimensions k' }));
  const ks = rec.config.kReport; out.push(tableOf('Residual by k', ['Text regime', ...ks.map((k) => 'k = ' + k)], regs.map((r) => [RNAME[r], ...ks.map((k) => pctN(last(r).residualByK[k]))])));
  out.push(el('h4', { text: 'How many items each regime needs (toy-scale analogue of the paper’s sample-efficiency claim)' }));
  out.push(tableOf('Items to reach where each regime ends', ['Slower regime', 'Where it ends (mutual 10-NN)', 'Untrained', 'Items it first needed', 'Good views needed', 'Factor', 'Against its whole budget'], ['nt', 'prefix', 'bad'].map((r) => {
    const q = rec.sampleRatio[r], f = LS.samplesToReach(gc, q.level), lift = q.level - rec.untrained[r];
    if (q.bound === 'atMost' || lift <= 0) return [RNAME[r], pctN(q.level), pctN(rec.untrained[r]), '—', '—', 'n/a: it ends at or below the untrained floor', '—'];
    return [RNAME[r], pctN(q.level), pctN(rec.untrained[r]), Math.round(q.slowSamples), f ? Math.round(f.samples) : 'never', (q.bound === 'atLeast' ? '≥ ' : '') + q.ratio.toFixed(1) + '×' + (lift < 0.01 ? ' (it rose only ' + lift.toFixed(3) + ' above untrained)' : ''), f ? (q.finalSamples / f.samples).toFixed(0) + '× (' + q.finalSamples + ' items vs ' + Math.round(f.samples) + ')' : 'n/a'];
  })));
  out.push(el('p', { class: 'mut', text: 'Factor = items the slower regime first needed to reach its best alignment ÷ items good views needed for the same level (interpolated between checkpoints). The last column divides the slower regime’s whole budget instead, the single-checkpoint style of comparison. Where a regime ends barely above its untrained floor, a factor against it says mostly that it barely moved, which is why the table also carries the untrained column. The paper’s 42× is a research-scale number on frozen web models; nothing here is comparable to it.' }));
  { const top = Math.max(...others.flatMap((r) => rec.curves[r].map((p) => p.mutual))), hit = rec.curves.good.find((p) => p.mutual > top), budget = Math.max(...others.map((r) => last(r).samples));
    out.push(el('p', { text: hit ? `Read the other way: the best mutual 10-NN any other regime reaches at any checkpoint of its ${budget} items is ${pctN(top)}; good views are already above that at ${hit.samples} items (${pctN(hit.mutual)}), so the others need at least ${(budget / hit.samples).toFixed(0)}× more items than good views to get there.` : `No good-view checkpoint exceeds the best of the other regimes (${pctN(top)}).` })); }
  out.push(el('h4', { text: 'The two-by-two: image regime × text regime (mutual 10-NN / residual k = 8)' }));
  out.push(tableOf('Image regime against text regime', ['', ...regs.map((r) => RNAME[r].split(' (')[0])], ['good', 'bad'].map((im) => ['Image encoder: ' + (im === 'good' ? 'good views (two renders)' : 'bad views (two corruptions)'), ...regs.map((tx) => { const q = rec.final['image-' + im + '|text-' + tx]; return pctN(q.mutual) + ' / ' + pctN(q.residual); })])));
  out.push(el('h4', { text: 'Showcase: one rotation as a captioner, and a rotation with no pairs' }));
  out.push(tableOf('Captioner and pair-free', ['Text regime', 'Exact scene @ 16 pairs', 'Exact scene @ ' + rec.config.nVal + ' pairs', 'Share of 5 attributes right @ ' + rec.config.nVal, 'Pair-free R@1', 'Pair-free residual'], regs.map((r) => { const a = rec.captioner['text-' + r + '|pairs-16'], b = rec.captioner['text-' + r + '|pairs-' + rec.config.nVal], pf = rec.pairFree['text-' + r]; return [RNAME[r], pctN(a.exact), pctN(b.exact), pctN(b.attr, 2), pctN(pf.r1), pctN(pf.residual)]; })));
  out.push(el('p', { class: 'mut', text: `Chance: exact scene ${pctN(rec.captionerChance.exact)}, pair-free R@1 ${pctN(rec.pairFreeChance.r1)}. The pair-free method here is our compact geometric stand-in, not the one the paper cites.` }));
  out.push(el('h4', { text: 'Rotation fitted on n pairs (R@1, good views vs next-token)' }));
  out.push(tableOf('Retrieval against pairs used', ['Pairs', 'Good views R@1', 'Next-token R@1'], rec.pairCurve.good.map((p, i) => [p.n, pctN(p.r1), pctN(rec.pairCurve.nt[i].r1)])));
  box.replaceChildren(...out);
  if (crit) {
    const cs = rec.crossSeed, keys = ['image-good', 'image-bad', 'text-good', 'text-bad', 'text-prefix', 'text-nt'];
    crit.replaceChildren(el('h4', { text: 'Measured here: do independent trainings of the same regime land one rotation apart?' }),
      tableOf('Seed-to-seed agreement', ['Same regime, different seeds', 'Mutual 10-NN', 'Residual after one rotation (k = 8)', 'R@1'], keys.map((k) => [k.replace('-', ' · '), pctN(cs[k].mutual), pctN(cs[k].residual), pctN(cs[k].r1)])),
      el('p', { class: 'mut', text: 'A residual far below 1 means two independent runs of a regime are close to a single rotation of each other in practice; a residual near 1 would be the free-gauge failure the note describes. Compare the good-view rows with the others.' }));
  }
}
renderSealed();
$('#trRecorded').addEventListener('click', loadRecorded);
$('#trDownload').addEventListener('click', () => {
  const data = { kind: 'platonic-stitch-lab-run', at: new Date().toISOString(), backend: workerBackend, curves: LAB.curves, ratio: $('#trRatio').textContent };
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: 'application/json' })); a.download = 'platonic-stitch-lab-run.json'; a.click();
});
legendInto($('#trLegend'), ['good', 'bad', 'prefix', 'nt']);
renderLabCharts();
