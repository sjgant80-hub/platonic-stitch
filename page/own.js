// own.js — the product on YOUR data. (1) Train a text encoder from scratch on your own descriptions (JEPA good views vs masked spans vs
// next-token), score it on held-out items of yours, search with it, export it. (2) Bridge builder extras: bulk-import your own pairs,
// score the bridge on a held-out slice of YOUR pairs, export the bridge bundle, import one and use it.

// ---------------------------------------------------------------- parse the user's data
function parseGroups(text) {
  const out = []; let cur = [];
  const flush = () => { if (cur.length >= 2) out.push(cur); cur = []; };
  for (const raw of String(text || '').split(/\r?\n/)) {
    const t = raw.trim();
    if (!t) { flush(); continue; }
    if (t.includes('||')) { flush(); const g = t.split('||').map((s) => s.trim()).filter(Boolean); if (g.length >= 2) out.push(g); }
    else cur.push(t);
  }
  flush();
  return out;
}
const OWN = { enc: null, vocab: null, items: [], feats: null, model: null, running: false, groups: [] };

$('#ownExample').addEventListener('click', () => {
  $('#ownData').value = SCENES.map((s) => s[0] + ' || ' + s[1]).join('\n');
  $('#ownParse').textContent = 'Loaded the 112 hand-written scenes (two descriptions each) as an example. Replace it with your own.';
});
$('#ownData').addEventListener('input', () => {
  const g = parseGroups($('#ownData').value);
  $('#ownParse').textContent = g.length ? `${g.length} items with ${g.reduce((s, x) => s + x.length, 0)} descriptions.${g.length < 40 ? ' Training needs at least 40 items.' : g.length < 300 ? ' With fewer than a few hundred items, check the reference row in the results: it shows whether training beat plain word-matching.' : ''}` : 'Paste items: each item is two or more descriptions of the same thing — either on consecutive lines (blank line between items) or on one line separated by ||.';
});
$('#ownFileData').addEventListener('change', async (e) => { const f = e.target.files[0]; if (!f) return; $('#ownData').value = await f.text(); $('#ownData').dispatchEvent(new Event('input')); });

// ---------------------------------------------------------------- train + score on held-out items of the user
function ownSplit(groups) {
  const rng = LK.mulberry32(1234), idx = LK.sampleIdx(groups.length, groups.length, rng), nHold = Math.max(10, Math.floor(groups.length * 0.2));
  return { train: idx.slice(nHold).map((i) => groups[i]), hold: idx.slice(0, nHold).map((i) => groups[i]) };
}
function bowScore(hold) {   // a plain bag-of-words baseline on the same held-out items: description 1 → description 2 by shared words
  const toks = hold.map((g) => [new Set(LW.tokenizeWords(g[0])), new Set(LW.tokenizeWords(g[1]))]);
  const sim = (a, b) => { let i = 0; for (const w of a) if (b.has(w)) i++; return i / Math.sqrt(Math.max(1, a.size) * Math.max(1, b.size)); };
  let hit = 0; toks.forEach(([a], i) => { let best = -1, bj = 0; toks.forEach(([, b], j) => { const s = sim(a, b); if (s > best) { best = s; bj = j; } }); if (bj === i) hit++; });
  return hit / hold.length;
}
function ownRows(feat, n, d) { return LA.featRows(feat, n, d); }
async function trainOwn() {
  if (OWN.running) return;
  const groups = parseGroups($('#ownData').value), msg = $('#ownStatus');
  if (groups.length < 40) { msg.textContent = 'Add at least 40 items (each with two or more descriptions) first — or press “Load the 112-scene text example”.'; return; }
  OWN.running = true; $('#ownTrain').disabled = true; $('#ownStop').disabled = false;
  const steps = Number($('#ownSteps').value), vocab = LW.buildVocab(groups.flat(), 400), { train, hold } = ownSplit(groups);
  const enc = (t) => LW.encodeText(t, vocab), trainG = train.map((g) => g.map(enc));
  const caps = (k) => { const a = new Int32Array(hold.length * LT.SEQ); hold.forEach((g, i) => a.set(enc(g[k]), i * LT.SEQ)); return a; };
  const evalSets = { val: { n: hold.length, caps: caps(0) }, test: { n: hold.length, caps: caps(1) } };
  const list = [['good', 'Good views — your own descriptions of one item'], ['bad', 'Bad views — two maskings of one description'], ['nt', 'Next-token — a causal model on the same text']];
  const box = $('#ownRuns'); box.replaceChildren(); for (const [r] of list) box.append(el('div', { class: 'card', id: `own-${r}` }, el('div', { class: 'status', text: `${r} — waiting` }), el('div', { class: 'bar' }, el('i'))));
  const results = [];
  try {
    await getWorker();
    for (const [r, label] of list) {
      msg.textContent = `Training the “${r}” encoder from scratch on ${train.length} of your items (${steps} steps)…`;
      const done = await runJob({ modality: 'text', regime: r, seed: 5, steps, batch: Math.min(128, Math.max(16, train.length)), lr: 0.005, lambda: 0.02, slices: 64, evalAt: [steps], groups: trainG, vocab: vocab.length, evalSets, exportModel: r === 'good', vocabList: vocab }, {
        step: (s) => { const row = $(`#own-${r}`); row.querySelector('.status').textContent = `${label} — step ${s.step}/${steps} · loss ${s.loss.toFixed(3)}`; row.querySelector('.bar > i').style.width = Math.round((100 * s.step) / steps) + '%'; },
        ck: (c) => { const n = hold.length, a = ownRows(c.val, n, c.feat), b = ownRows(c.test, n, c.feat), sc = LK.retrievalScore(a, b); results[list.findIndex(([x]) => x === r)] = { label, r1: sc.top1, r5: sc.top5, mrr: sc.mrr, mutual: LA.mutualKNN(a, b, Math.min(10, n - 1)) }; },
      });
      $(`#own-${r}`).querySelector('.status').textContent = `${label} — done in ${done.secs.toFixed(0)} s`; $(`#own-${r}`).querySelector('.bar > i').style.width = '100%';
      if (r === 'good' && done.model) { OWN.model = done.model; OWN.vocab = vocab; OWN.enc = LT.encoderFromJSON(done.model); await ownIndex(groups); }
      if (done.stopped) break;
    }
    renderOwnTable(results, hold.length, bowScore(hold));
    msg.textContent = 'Done. The good-view encoder is saved below; search your items with it, or download it.';
  } catch (err) { msg.textContent = 'Training failed: ' + String(err && err.message || err); }
  finally { OWN.running = false; $('#ownTrain').disabled = false; $('#ownStop').disabled = true; }
}
function renderOwnTable(res, nHold, bow) {
  const t = el('table', { 'aria-label': 'Scores on your held-out items' });
  t.append(el('thead', {}, el('tr', {}, ...['Encoder trained from scratch with', 'find the other description of the same item: R@1', 'R@5', 'mutual 10-NN'].map((h, i) => el('th', { scope: 'col', class: i ? 'num' : '', text: h })))));
  const b = el('tbody');
  for (const r of res) if (r) b.append(el('tr', {}, el('th', { scope: 'row', text: r.label }), el('td', { class: 'num', text: r.r1.toFixed(3) }), el('td', { class: 'num', text: r.r5.toFixed(3) }), el('td', { class: 'num', text: r.mutual.toFixed(3) })));
  b.append(el('tr', {}, el('th', { scope: 'row', text: 'Reference: shared words only (no training)' }), el('td', { class: 'num', text: bow.toFixed(3) }), el('td', { class: 'num', text: '–' }), el('td', { class: 'num', text: '–' })));
  t.append(b);
  $('#ownTable').replaceChildren(el('div', { class: 'tablewrap' }, t), el('p', { class: 'mut', text: `Scored on ${nHold} of your items the encoders never trained on; chance R@1 is ${(1 / nHold).toFixed(3)}.` }));
}
$('#ownTrain').addEventListener('click', trainOwn);
$('#ownStop').addEventListener('click', stopJobs);

// ---------------------------------------------------------------- use the trained (or imported) model: search your items, export
async function ownIndex(groups) {
  OWN.groups = groups; OWN.items = groups.map((g) => g[0]);
  const n = OWN.items.length, caps = new Int32Array(n * LT.SEQ); OWN.items.forEach((t, i) => caps.set(LW.encodeText(t, OWN.vocab), i * LT.SEQ));
  OWN.feats = ownRows(await LT.embedFeatures(LN.cpuBackend, OWN.enc, { n, caps }, 'text'), n, OWN.enc.spec.feat);
  $('#ownSearchBox').hidden = false; $('#ownModelInfo').textContent = `Model ready: vocabulary ${OWN.vocab.length} words, ${OWN.enc.spec.feat}-dimensional features, ${OWN.items.length} items indexed.`;
}
async function ownQuery() {
  if (!OWN.enc) return;
  const q = $('#ownQuery').value.trim(); if (!q) return;
  const caps = LW.encodeText(q, OWN.vocab), f = ownRows(await LT.embedFeatures(LN.cpuBackend, OWN.enc, { n: 1, caps }, 'text'), 1, OWN.enc.spec.feat)[0];
  const hits = LK.nearest(f, OWN.feats, 5), ol = el('ol', { class: 'res' });
  for (const h of hits) ol.append(el('li', {}, el('span', { class: 'r', text: String(ol.children.length + 1) }), el('span', { text: OWN.groups[h.i].join('  ·  ') }), el('span', { class: 'sc', text: h.score.toFixed(2) })));
  $('#ownResults').replaceChildren(ol);
}
$('#ownSearch').addEventListener('click', ownQuery);
$('#ownQuery').addEventListener('keydown', (e) => { if (e.key === 'Enter') ownQuery(); });
function download(name, obj) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(obj)], { type: 'application/json' })); a.download = name; a.click(); }
$('#ownExport').addEventListener('click', () => { if (OWN.model) download('my-jepa-text-encoder.json', OWN.model); else $('#ownStatus').textContent = 'Train first, then export.'; });
$('#ownFileModel').addEventListener('change', async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try {
    const j = JSON.parse(await f.text()), enc = LT.encoderFromJSON(j);
    if (!enc || !Array.isArray(j.vocab)) throw new Error('not a platonic-stitch encoder file');
    OWN.enc = enc; OWN.vocab = j.vocab; OWN.model = j;
    const groups = parseGroups($('#ownData').value); if (groups.length) await ownIndex(groups); else { $('#ownSearchBox').hidden = false; $('#ownModelInfo').textContent = 'Model loaded. Paste your items above and press Search to index them.'; }
  } catch (err) { $('#ownStatus').textContent = 'Could not load that file: ' + String(err && err.message || err); }
});

// ---------------------------------------------------------------- Bridge builder: bulk-import YOUR pairs, score on a held-out slice, export / import the bridge
const BR = { hold: [] };
$('#btnBulk').addEventListener('click', async () => {
  const msg = $('#bulkMsg');
  if (!S.ready) { msg.textContent = 'Load the two encoders first.'; return; }
  const pairs = String($('#bulkPairs').value || '').split(/\r?\n/).map((l) => l.split('||').map((s) => s.trim())).filter((p) => p.length >= 2 && p[0].length > 2 && p[1].length > 2).slice(0, 400);
  if (pairs.length < 6) { msg.textContent = 'Add at least 6 lines of the form  description one || description two.'; return; }
  $('#btnBulk').disabled = true; msg.textContent = `Embedding ${pairs.length} pairs with both encoders…`;
  try {
    const a = await S.A.embed(pairs.map((p) => p[0])), b = await S.B.embed(pairs.map((p) => p[1]));
    const nHold = pairs.length >= 20 ? Math.floor(pairs.length * 0.3) : 0;
    pairs.forEach((p, i) => { if (i < pairs.length - nHold) S.custom.push({ t1: p[0], t2: p[1], vA: a[i], vB: b[i] }); else BR.hold.push({ t1: p[0], t2: p[1], vA: a[i], vB: b[i] }); });
    refit(); renderD1(); renderOwnBridgeScore();
    msg.textContent = `Added ${pairs.length - nHold} pairs as anchors${nHold ? ` and kept ${nHold} aside to score on` : ' (add 20 or more to keep a slice aside for scoring)'}.`;
  } catch (err) { msg.textContent = 'Could not embed: ' + String(err && err.message || err); }
  finally { $('#btnBulk').disabled = false; }
});
function renderOwnBridgeScore() {
  const box = $('#bulkScore');
  if (!S.model || BR.hold.length < 6) { box.textContent = ''; return; }
  const q = K.toBrotated(S.model, BR.hold.map((h) => h.vB)), t = K.toA(S.model, BR.hold.map((h) => h.vA)), u = K.toBunrotated(S.model, BR.hold.map((h) => h.vB));
  const after = K.retrievalScore(q, t), before = K.retrievalScore(u, t);
  box.textContent = `On ${BR.hold.length} of YOUR pairs the bridge never saw: top-1 ${pct(before.top1)} without the rotation → ${pct(after.top1)} with it (top-5 ${pct(before.top5)} → ${pct(after.top5)}; chance ${pct(1 / BR.hold.length)}).`;
}
$('#btnExportBridge').addEventListener('click', () => {
  if (!S.model || !S.model.ok || !currentAnchors().A.length) { $('#bridgeMsg').textContent = 'Add anchor pairs first, then export.'; return; }
  const r4 = (M) => M.map((row) => row.map((v) => Math.round(v * 1e6) / 1e6)), pca = (p) => ({ mean: Array.from(p.mean, (v) => Math.round(v * 1e6) / 1e6), components: r4(p.components) });
  download('my-bridge.json', { format: 'platonic-stitch-bridge/1', created: new Date().toISOString(), encoderA: S.specA.id, encoderB: S.specB.id, k: S.model.k, rank: S.model.rank, anchors: currentAnchors().A.length, pcaA: pca(S.model.pcaA), pcaB: pca(S.model.pcaB), Q: r4(S.model.Q), heldOut: S.rep ? { before: S.rep.before.top1, after: S.rep.after.top1, n: S.rep.after.n } : null, kernelSha256: hashes.kernel });
  $('#bridgeMsg').textContent = 'Saved. The file holds the rotation plus each encoder’s mean and axes — everything needed to use the bridge with those two encoders.';
});
$('#bundleFile').addEventListener('change', async (e) => {
  const f = e.target.files[0]; if (!f) return; const msg = $('#bridgeMsg');
  try {
    const j = JSON.parse(await f.text());
    if (j.format !== 'platonic-stitch-bridge/1' || !Array.isArray(j.Q) || !j.pcaA || !j.pcaB) throw new Error('not a bridge file');
    if (!S.ready) throw new Error('load the two encoders first');
    if (j.encoderA !== S.specA.id || j.encoderB !== S.specB.id) throw new Error(`this bridge is for ${j.encoderA} → ${j.encoderB}; you have ${S.specA.id} → ${S.specB.id} loaded`);
    S.model = { ok: true, k: j.k, rank: j.rank, Q: j.Q, pcaA: j.pcaA, pcaB: j.pcaB };
    S.rep = K.alignReport(S.model, S.data.testA, S.data.testB); S.ctl = { shuf: null, ceil: S.ctl ? S.ctl.ceil : K.retrievalScore([[1]], [[1]]), orthErr: 0 };
    msg.textContent = `Bridge loaded (${j.anchors} anchors, k = ${j.k}). Held-out score with it: top-1 ${pct(S.rep.after.top1)}. Searches below now go through it.`;
    renderPlay();
  } catch (err) { msg.textContent = 'Could not use that bridge: ' + String(err && err.message || err); }
});
