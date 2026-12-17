// The gate record must describe THIS code: hashes of every gated kernel and its tests must match out/gate.json, and the
// record must be clean. Editing a kernel or its tests without re-running scripts/gate.mjs turns CI red.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import crypto from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(path.join(ROOT, f))).digest('hex');
const g = JSON.parse(fs.readFileSync(path.join(ROOT, 'out/gate.json'), 'utf8'));

test('gate record is clean', () => {
  assert.equal(g.clean, true);
  assert.equal(g.survived, 0);
  assert.equal(g.fuzzClean, true);
  assert.ok(g.total > 500 && g.killed + g.ignored === g.total, `${g.killed}+${g.ignored} vs ${g.total}`);
  for (const [f, r] of Object.entries(g.files)) assert.ok(r.clean && r.survived === 0, f);
});
test('gate record is current: it describes exactly these kernels and tests', () => {
  assert.deepEqual(Object.keys(g.source).sort(), ['src/align.mjs', 'src/analysis.mjs', 'src/brochure.mjs', 'src/jepa.mjs', 'src/kernel.mjs', 'src/nn.mjs', 'src/train.mjs', 'src/world.mjs']);
  for (const [f, h] of Object.entries(g.source)) assert.equal(sha(f), h, `${f} changed since the gate ran — re-run scripts/gate.mjs`);
  for (const [f, h] of Object.entries(g.tests)) assert.equal(sha(f), h, `${f} changed since the gate ran — re-run scripts/gate.mjs`);
});
test('every ignored mutant has a written reason in the baseline', () => {
  const base = JSON.parse(fs.readFileSync(path.join(ROOT, 'witness.baseline.json'), 'utf8'));
  assert.ok(base.length > 0 && base.length <= g.ignored, `${base.length} entries cover ${g.ignored} ignored mutants (one entry can cover several mutants of one line)`);
  for (const b of base) { const lines = fs.readFileSync(path.join(ROOT, "src", b.source), "utf8").split("\n").map((l) => l.trim().slice(0, 90)); assert.ok(lines.includes(b.snippet), `stale baseline entry: ${b.source} :: ${b.snippet}`); }
  for (const b of base) assert.ok(b.reason && b.reason.length > 40 && b.mutation && b.snippet);
});
