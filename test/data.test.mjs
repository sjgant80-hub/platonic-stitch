import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SCENES, N_POOL, TEST_START } from '../data/scenes.mjs';
import { MODELS, DEFAULT_A, DEFAULT_B } from '../data/models.mjs';

test('scenes: shape, split, and every line is distinct, clean and plain', () => {
  assert.equal(SCENES.length, 112);
  assert.equal(TEST_START, N_POOL);
  assert.equal(N_POOL, 72);
  assert.equal(SCENES.length - TEST_START, 40);
  const seen = new Set();
  for (const [i, s] of SCENES.entries()) {
    assert.ok(Array.isArray(s) && s.length === 2, 'scene ' + i);
    for (const t of s) {
      assert.equal(typeof t, 'string');
      assert.ok(t.trim() === t && t.length > 15 && t.length < 140, `scene ${i} length: ${t}`);
      const words = t.split(/\s+/).length; assert.ok(words >= 5 && words <= 20, `scene ${i} words (${words}): ${t}`);
      assert.ok(!/[0-9@]|https?:/i.test(t), `scene ${i} has a digit/@/url: ${t}`);               // no PII-shaped content
      assert.ok(/[.]$/.test(t), `scene ${i} must end with a full stop: ${t}`);
      assert.ok(!seen.has(t.toLowerCase()), `duplicate line: ${t}`); seen.add(t.toLowerCase());
    }
    assert.notEqual(s[0].toLowerCase(), s[1].toLowerCase());
  }
});

test('scenes: the two descriptions of a scene are genuinely different wordings (not near-copies)', () => {
  const toks = (t) => new Set(t.toLowerCase().replace(/[^a-z\s]/g, '').split(/\s+/).filter((w) => w.length > 3));
  for (const [i, [a, b]] of SCENES.entries()) {
    const A = toks(a), B = toks(b); let inter = 0; for (const w of A) if (B.has(w)) inter++;
    const jac = inter / (A.size + B.size - inter);
    assert.ok(jac < 0.5, `scene ${i} descriptions overlap too much (${jac.toFixed(2)}): ${a} / ${b}`);
  }
});

test('models: unique ids, real sizes, sane defaults', () => {
  assert.ok(MODELS.length >= 6);
  assert.equal(new Set(MODELS.map((m) => m.id)).size, MODELS.length);
  for (const m of MODELS) {
    assert.match(m.id, /^Xenova\/[A-Za-z0-9._-]+$/);
    assert.ok(m.dim >= 128 && m.dim <= 1024);
    assert.ok(m.sizeMB.q8 > 5 && m.sizeMB.fp32 > m.sizeMB.q8);
    assert.ok(m.kind === 'clip-text' || ['mean', 'cls'].includes(m.pooling));
  }
  assert.ok(MODELS.some((m) => m.id === DEFAULT_A) && MODELS.some((m) => m.id === DEFAULT_B));
  assert.notEqual(DEFAULT_A, DEFAULT_B);
  assert.ok(new Set(MODELS.map((m) => m.dim)).size >= 2, 'at least two different widths so the page shows PCA bridging them');
});
