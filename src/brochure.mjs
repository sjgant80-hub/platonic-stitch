// brochure.mjs — the cost case, as arithmetic you can check. Pure: numbers in, numbers out, no defaults pulled from
// anywhere. EVERY input is the buyer's own figure (their GPU rate, their per-pair and per-anchor labelling cost, their seat price);
// the page ships none as fact. The "worked example" button fills illustrative values and labels them as such.
//
// Three ways to get two separately-trained encoders to speak the same language:
//   DIY      — license/label a paired corpus and retrain (or fine-tune) a joint model, repeatedly.
//   HOSTED   — pay a vendor per seat per month for a hosted product that does it for you.
//   STITCH   — label a handful of anchor pairs once, learn one rotation in the browser (compute: the user's device).
const cap = 1e12;
const num = (x) => (typeof x === 'number' && Number.isFinite(x) && x > 0 ? Math.min(x, cap) : 0);

export function costCase(input) {
  const i = input && typeof input === 'object' ? input : {};
  const years = Math.max(1, Math.floor(num(i.years)) || 1);
  const pairedData = num(i.pairedPairs) * num(i.costPerPair);
  const retrain = num(i.retrainsPerYear) * num(i.gpuHoursPerRetrain) * num(i.gpuRate) * years;
  const diy = pairedData + retrain;
  const hosted = num(i.seats) * num(i.seatPricePerMonth) * 12 * years;
  const stitchLabelling = num(i.anchors) * num(i.costPerAnchor);
  const stitchSupport = num(i.supportPerYear) * years;
  const stitch = stitchLabelling + stitchSupport;
  const vs = (path) => ({ path, saving: path - stitch, pct: path > 0 ? ((path - stitch) / path) * 100 : 0 });
  return {
    years,
    lines: { pairedData, retrain, hosted, stitchLabelling, stitchSupport, stitchCompute: 0 },
    totals: { diy, hosted, stitch },
    vsDiy: vs(diy), vsHosted: vs(hosted),
    comparable: diy > 0 || hosted > 0,
  };
}

// Plain-money formatting for the page (kept here so it is gated, not hand-rolled in the DOM code).
export function money(x, symbol = '£') {
  const v = typeof x === 'number' && Number.isFinite(x) ? x : 0;
  const neg = v < 0, a = Math.abs(v);
  const s = a >= 100 ? Math.round(a).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',') : a.toFixed(2);
  return (neg ? '−' : '') + symbol + s;
}
