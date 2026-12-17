// gate.mjs — the witness mutation gate + fuzz over the REAL kernels (src/kernel.mjs, src/brochure.mjs). Local-only rail:
// needs the estate's witness module (set WITNESS=path, or it looks in ~/.claude/claudedidy/.witness). Writes out/gate.json,
// which CI then checks is current (test/gate.test.mjs hashes every kernel + its tests against the record, so a stale gate
// is a red build). Never `git add` while this runs: witness mutates the source in place (and self-heals from a .witnessbak).
// Run exactly ONE copy at a time — two copies mutate the same file and lie to each other.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { pathToFileURL, fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const W = process.env.WITNESS || path.join(os.homedir(), '.claude', 'claudedidy', '.witness', 'witness.mjs');
const { runMutations, fuzz } = await import(pathToFileURL(W).href);
const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(path.join(ROOT, f))).digest('hex');
export const PAIRS = [
  ['src/kernel.mjs', ['test/kernel.test.mjs']], ['src/brochure.mjs', ['test/brochure.test.mjs']],
  ['src/world.mjs', ['test/world.test.mjs']], ['src/nn.mjs', ['test/nn.test.mjs']], ['src/jepa.mjs', ['test/jepa.test.mjs']],
  ['src/align.mjs', ['test/align.test.mjs', 'test/analysis.test.mjs']], ['src/analysis.mjs', ['test/analysis.test.mjs']], ['src/train.mjs', ['test/train.test.mjs']],
];
const only = process.argv.slice(2);

const rec = { clean: true, killed: 0, total: 0, survived: 0, ignored: 0, fuzzFns: 0, fuzzClean: true, files: {}, at: new Date().toISOString(), source: {}, tests: {} };
for (const [SRC, TESTS] of PAIRS) {
  if (only.length && !only.includes(SRC)) continue;
  const t0 = Date.now();
  const r = runMutations(path.join(ROOT, SRC), { cwd: ROOT, cap: 5000, timeout: 30000, testCmd: ['node', '--test', ...TESTS], baseline: path.join(ROOT, 'witness.baseline.json') });
  console.log(`${SRC}: mutation ${r.killed}/${r.total} killed · ${r.survived.length} survived · ${r.ignored.length} reviewed-equivalent · ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  for (const s of r.survived) console.log(`  SURVIVED line ${s.line}: ${s.mutation} :: ${s.snippet}`);
  const K = await import(pathToFileURL(path.join(ROOT, SRC)).href + '?' + Date.now());
  const fz = [];
  for (const [name, fn] of Object.entries(K)) { if (typeof fn !== 'function') continue; const f = await fuzz(fn); fz.push({ fn: name, ok: f.neverThrows, throwsOn: f.throwsOn }); }
  const bad = fz.filter((x) => !x.ok);
  console.log(`  fuzz: ${fz.length - bad.length}/${fz.length} exported functions never throw on the hostile battery`);
  for (const b of bad) console.log('  THROWS', b.fn, JSON.stringify(b.throwsOn.slice(0, 3)));
  const clean = r.clean && !r.capped && bad.length === 0;
  rec.files[SRC] = { clean, killed: r.killed, total: r.total, survived: r.survived.length, ignored: r.ignored.length, fuzzFns: fz.length };
  rec.clean = rec.clean && clean; rec.killed += r.killed; rec.total += r.total; rec.survived += r.survived.length; rec.ignored += r.ignored.length;
  rec.fuzzFns += fz.length; rec.fuzzClean = rec.fuzzClean && bad.length === 0;
  rec.source[SRC] = sha(SRC); for (const t of TESTS) rec.tests[t] = sha(t);
}
// a partial run (named files only) replaces just those files' entries in the existing record; every other file keeps the entry its own full run wrote,
// and the totals are recomputed from the per-file entries. The recorded source hash of each file is what test/gate.test.mjs checks against the file on disk.
if (only.length) {
  const prev = JSON.parse(fs.readFileSync(path.join(ROOT, 'out/gate.json'), 'utf8'));
  rec.files = { ...prev.files, ...rec.files }; rec.source = { ...prev.source, ...rec.source }; rec.tests = { ...prev.tests, ...rec.tests };
  const fs_ = Object.values(rec.files);
  for (const k of ['killed', 'total', 'survived', 'ignored', 'fuzzFns']) rec[k] = fs_.reduce((n, f) => n + f[k], 0);
  rec.clean = fs_.every((f) => f.clean); rec.fuzzClean = rec.clean; rec.partial = only;
}
fs.mkdirSync(path.join(ROOT, 'out'), { recursive: true });
fs.writeFileSync(path.join(ROOT, 'out/gate.json'), JSON.stringify(rec, null, 1));
console.log(rec.clean ? `GATE CLEAN — ${rec.killed}/${rec.total} mutants killed (+${rec.ignored} reviewed-equivalent), fuzz clean over ${rec.fuzzFns} functions` : 'GATE NOT CLEAN');
process.exit(rec.clean ? 0 : 1);
