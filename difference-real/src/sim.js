/* Is this difference real? The sums behind the page, and small simulations of redoing an experiment.
   Accuracies are shares (0.935), gaps are shares too (0.0071 is 0.71 points). Serving numbers are ratios to a baseline. */
(function (root) {
  'use strict';
  const Z95 = 1.959964, Z80 = 0.841621;

  function rng(seed) {   // mulberry32
    let a = seed >>> 0;
    return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  const normal = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  // a binomial draw: exact for small counts, the normal shape (rounded, kept in range) when the spread is wide enough for it to match
  function binom(r, n, p) {
    if (p <= 0) return 0; if (p >= 1) return n;
    const v = n * p * (1 - p);
    if (v > 25) return Math.min(n, Math.max(0, Math.round(n * p + Math.sqrt(v) * normal(r))));
    let k = 0; for (let i = 0; i < n; i++) if (r() < p) k++; return k;
  }

  // Share of items where exactly one model is right, if their mistakes fell on items at random.
  const independentDisagree = (a, b) => a * (1 - b) + b * (1 - a);
  // Standard error of the gap a - b on n items.
  const unpairedSE = (a, b, n) => Math.sqrt((a * (1 - a) + b * (1 - b)) / n);
  // Both models on the same n items: only the items where they disagree move the gap. d is that share, gap = a - b.
  const pairedSE = (gap, d, n) => Math.sqrt(Math.max(0, d - gap * gap) / n);

  // Score both models on k fresh test sets of n items. d: share where exactly one is right. Returns the measured gaps.
  function redraw(a, b, d, n, k, seed) {
    const r = rng(seed), g = a - b, out = [];
    d = Math.max(Math.abs(g), d);
    for (let i = 0; i < k; i++) {
      const dis = binom(r, n, d), aOnly = binom(r, dis, (d + g) / (2 * d));
      out.push((2 * aOnly - dis) / n);
    }
    return out;
  }

  const quantile = (xs, q) => { const s = [...xs].sort((x, y) => x - y), i = (s.length - 1) * q, lo = Math.floor(i); return s[lo] + (s[Math.ceil(i)] - s[lo]) * (i - lo); };

  // Spread of one run from pairs of (first, repeat): the gap between two runs has sqrt(2) times one run's spread.
  function runSpread(pairs) {
    const logs = pairs.map(([x, y]) => Math.log(y / x));
    return Math.sqrt(logs.reduce((s, v) => s + v * v, 0) / logs.length / 2);
  }
  const largestGap = (pairs) => Math.max(...pairs.map(([x, y]) => Math.abs(y / x - 1)));

  // Runs of each setting to see a gap of `gap` (a share, 0.02 = 2%) when one run varies by `cv`, at 95% confidence,
  // 80% of the time. Never fewer than two, or the spread cannot be measured at all.
  const runsNeeded = (cv, gap) => Math.max(2, Math.ceil(2 * ((Z95 + Z80) * cv / gap) ** 2));

  // Rerun the whole comparison `trials` times: each time, n runs of A and n runs of B, where B is truly `gap` faster.
  // Each run is the true value times a random factor of spread cv. Called: 'right' when B is clearly faster,
  // 'wrong' when A is clearly faster, 'tie' otherwise, using the spread seen in that trial's own runs.
  function experiments(cv, gap, n, trials, seed) {
    const r = rng(seed), t = n >= 2 ? tCrit(2 * n - 2) : Infinity, out = [];
    for (let i = 0; i < trials; i++) {
      const A = [], B = [];
      for (let j = 0; j < n; j++) { A.push(cv * normal(r)); B.push(Math.log(1 - gap) + cv * normal(r)); }
      const m = (xs) => xs.reduce((s, v) => s + v, 0) / xs.length, ma = m(A), mb = m(B);
      const ss = A.reduce((s, v) => s + (v - ma) ** 2, 0) + B.reduce((s, v) => s + (v - mb) ** 2, 0);
      const se = n >= 2 ? Math.sqrt(ss / (2 * n - 2) * 2 / n) : Infinity, diff = ma - mb;
      out.push({ diff: 1 - Math.exp(-diff), call: diff > t * se ? 'right' : diff < -t * se ? 'wrong' : 'tie' });
    }
    return out;
  }
  // two-sided 95% cut-off of Student's t: the table for few runs, a close approximation beyond
  const T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228];
  function tCrit(df) { if (df <= 10) return T95[df - 1]; const z = Z95, g1 = (z ** 3 + z) / 4, g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96, g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384; return z + g1 / df + g2 / df ** 2 + g3 / df ** 3; }

  // Sort variants fastest first. Each group starts at its fastest member and takes everything within `band` of it.
  function groups(items, band) {
    const s = [...items].sort((x, y) => x.v - y.v), out = [];
    s.forEach((x, i) => { if (i && x.v / out[out.length - 1][0].v - 1 <= band) out[out.length - 1].push(x); else out.push([x]); });
    return out;
  }

  const api = { Z95, rng, normal, binom, independentDisagree, unpairedSE, pairedSE, redraw, quantile, runSpread, largestGap, runsNeeded, experiments, tCrit, groups };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DR = api;
})(typeof window !== 'undefined' ? window : globalThis);
