// analysis.mjs — turn alignment-versus-samples curves into the numbers the paper reports: means over seeds, and the toy-scale
// analogue of its "42× fewer samples": how many training samples a regime needs to reach the alignment another regime ends at.
export function mean(xs) { const v = (Array.isArray(xs) ? xs : []).filter((x) => typeof x === 'number' && Number.isFinite(x)); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : 0; }
export function sd(xs) {
  const v = (Array.isArray(xs) ? xs : []).filter((x) => typeof x === 'number' && Number.isFinite(x));
  if (v.length < 2) return 0;
  const m = mean(v); return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1));
}
// Smallest number of samples at which the curve reaches `level`, interpolating linearly in log(samples) between checkpoints.
// Returns { samples, bound } — bound 'atMost' when the very first checkpoint already reaches it, 'exact' otherwise — or null if never.
export function samplesToReach(points, level) {
  const p = (Array.isArray(points) ? points : []).filter((q) => q && q.samples > 0 && Number.isFinite(q.value)).sort((a, b) => a.samples - b.samples);
  if (!p.length || !Number.isFinite(level)) return null;
  if (p[0].value >= level) return { samples: p[0].samples, bound: 'atMost' };
  for (let i = 1; i < p.length; i++) {
    if (p[i].value >= level) {
      const a = p[i - 1], b = p[i], f = (level - a.value) / (b.value - a.value);
      return { samples: Math.exp(Math.log(a.samples) + f * (Math.log(b.samples) - Math.log(a.samples))), bound: 'exact' };
    }
  }
  return null;
}
// How many times more samples `slow` needs than `fast` to reach `level`. Null when either never gets there. `bound` is 'atLeast'
// when `fast` already reached the level at its first checkpoint (so the true ratio can only be larger).
export function sampleRatio(slow, fast, level) {
  const s = samplesToReach(slow, level), f = samplesToReach(fast, level);
  if (!s || !f) return null;
  return { ratio: s.samples / f.samples, bound: s.bound === 'atMost' ? 'atMost' : f.bound === 'atMost' ? 'atLeast' : 'exact', slowSamples: s.samples, fastSamples: f.samples };
}
// Average several runs' curves (same checkpoints): [{samples, value}] per run → [{samples, value, sd, n}]
export function meanCurve(runs) {
  const by = new Map();
  for (const r of Array.isArray(runs) ? runs : []) for (const p of Array.isArray(r) ? r : []) { if (!p || !Number.isFinite(p.value)) continue; if (!by.has(p.samples)) by.set(p.samples, []); by.get(p.samples).push(p.value); }
  return [...by.entries()].sort((a, b) => a[0] - b[0]).map(([samples, v]) => ({ samples, value: mean(v), sd: sd(v), n: v.length }));
}
