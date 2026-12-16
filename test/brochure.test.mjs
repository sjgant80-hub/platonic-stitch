import { test } from 'node:test';
import assert from 'node:assert/strict';
import { costCase, money } from '../src/brochure.mjs';

const EX = { pairedPairs: 100000, costPerPair: 0.05, retrainsPerYear: 4, gpuHoursPerRetrain: 40, gpuRate: 2, seats: 25, seatPricePerMonth: 30, anchors: 200, costPerAnchor: 2.5, supportPerYear: 1000, years: 3 };

test('costCase: exact arithmetic on a worked example', () => {
  const r = costCase(EX);
  assert.equal(r.years, 3);
  assert.equal(r.lines.pairedData, 5000);                 // 100000 × 0.05
  assert.equal(r.lines.retrain, 960);                     // 4 × 40 × 2 × 3 years
  assert.equal(r.totals.diy, 5960);
  assert.equal(r.lines.hosted, 27000);                    // 25 × 30 × 12 × 3
  assert.equal(r.totals.hosted, 27000);
  assert.equal(r.lines.stitchLabelling, 500);             // 200 × 2.5 (anchors are costed separately from bulk pairs)
  assert.equal(r.lines.stitchSupport, 3000);              // 1000 × 3
  assert.equal(r.lines.stitchCompute, 0);
  assert.equal(r.totals.stitch, 3500);
  assert.equal(r.vsDiy.saving, 5960 - 3500);
  assert.ok(Math.abs(r.vsDiy.pct - ((5960 - 3500) / 5960) * 100) < 1e-9);
  assert.equal(r.vsHosted.saving, 27000 - 3500);
  assert.ok(Math.abs(r.vsHosted.pct - ((27000 - 3500) / 27000) * 100) < 1e-9);
  assert.equal(r.comparable, true);
});

test('costCase: a path can cost LESS than the stitch (the page must show a negative saving, not hide it)', () => {
  const r = costCase({ ...EX, pairedPairs: 10, retrainsPerYear: 0, supportPerYear: 5000 });
  assert.equal(r.totals.diy, 0.5);
  assert.ok(r.vsDiy.saving < 0);
  assert.ok(r.vsDiy.pct < 0);
});

test('costCase: years floor and default, per-year terms scale with years', () => {
  assert.equal(costCase({ ...EX, years: 0 }).years, 1);
  assert.equal(costCase({ ...EX, years: 2.9 }).years, 2);
  assert.equal(costCase({ ...EX, years: undefined }).years, 1);
  const a = costCase({ ...EX, years: 1 }), b = costCase({ ...EX, years: 2 });
  assert.equal(b.lines.hosted, 2 * a.lines.hosted);
  assert.equal(b.lines.retrain, 2 * a.lines.retrain);
  assert.equal(b.lines.stitchSupport, 2 * a.lines.stitchSupport);
  assert.equal(b.lines.pairedData, a.lines.pairedData);             // one-off, not per year
  assert.equal(b.lines.stitchLabelling, a.lines.stitchLabelling);   // one-off, not per year
});

test('costCase: garbage and negatives become zero; nothing to compare says so; no throw', () => {
  const z = costCase({ pairedPairs: -5, costPerPair: NaN, seats: 'x', seatPricePerMonth: Infinity, gpuRate: null });
  assert.equal(z.totals.diy, 0); assert.equal(z.totals.hosted, 0); assert.equal(z.totals.stitch, 0);
  assert.equal(z.comparable, false);
  assert.equal(z.vsDiy.pct, 0); assert.equal(z.vsHosted.pct, 0);
  for (const bad of [null, undefined, 5, 'x', [], () => {}, 10n]) assert.doesNotThrow(() => costCase(bad));
  assert.equal(costCase(null).years, 1);
  assert.equal(costCase({ seats: 1e30, seatPricePerMonth: 1e30 }).lines.hosted, 1e12 * 1e12 * 12);   // each input capped at 1e12
  assert.equal(costCase({ seats: 1, seatPricePerMonth: 2 }).comparable, true);
  assert.equal(costCase({ pairedPairs: 1, costPerPair: 1 }).comparable, true);
});

test('money: formatting', () => {
  assert.equal(money(1234567.4), '£1,234,567');
  assert.equal(money(100), '£100');
  assert.equal(money(99.5), '£99.50');
  assert.equal(money(0), '£0.00');
  assert.equal(money(-2950), '−£2,950');
  assert.equal(money(-0.5), '−£0.50');
  assert.equal(money(12, '$'), '$12.00');
  assert.equal(money(NaN), '£0.00'); assert.equal(money('x'), '£0.00'); assert.equal(money(Infinity), '£0.00');
  assert.equal(money(999.6), '£1,000');
});

test('costCase: numeric strings are NOT numbers (a typed "5" must not silently become 5)', () => {
  assert.equal(costCase({ seats: '5', seatPricePerMonth: 2 }).totals.hosted, 0);
  assert.equal(costCase({ seats: 5, seatPricePerMonth: '2' }).totals.hosted, 0);
  assert.equal(costCase({ seats: true, seatPricePerMonth: 2 }).totals.hosted, 0);
  assert.equal(costCase({ seats: 5, seatPricePerMonth: 2 }).totals.hosted, 120);
});
