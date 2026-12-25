/* The three ideas in QLoRA, small enough to run in a page: NF4 rounding, low-rank updates, and where the memory goes.
   Pure functions, no DOM. Browser: window.QL. Node: module.exports. */
(function (root) {
  'use strict';
  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  const gauss = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

  /* ---- 4-bit rounding ---- */
  /* the 16 NF4 levels used by bitsandbytes: evenly spaced quantiles of a normal curve, scaled to [-1, 1], with an exact 0 */
  const NF4 = [-1, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0, 0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1];
  const INT4 = Array.from({ length: 15 }, (_, i) => (i - 7) / 7);   // plain symmetric integers, -7..7
  const LEVELS = { nf4: NF4, int4: INT4 };
  function nearest(levels, x) { let k = 0; for (let i = 1; i < levels.length; i++) if (Math.abs(levels[i] - x) < Math.abs(levels[k] - x)) k = i; return k; }
  /* each block is divided by its own largest magnitude, rounded to the nearest level, and scaled back */
  function quantize(w, { kind = 'nf4', block = 64 } = {}) {
    const lv = LEVELS[kind], out = new Float64Array(w.length), scales = [];
    for (let s = 0; s < w.length; s += block) {
      const end = Math.min(w.length, s + block); let m = 0;
      for (let i = s; i < end; i++) m = Math.max(m, Math.abs(w[i]));
      scales.push(m);
      for (let i = s; i < end; i++) out[i] = m ? lv[nearest(lv, w[i] / m)] * m : 0;
    }
    return { out, scales };
  }
  /* bell-shaped weights; `outliers` of them are 8 times larger */
  function weights(n, seed, outliers = 0) { const r = rng(seed), w = Float64Array.from({ length: n }, () => 0.02 * gauss(r)); for (let i = 0; i < outliers; i++) w[Math.floor(r() * n)] *= 8; return w; }
  /* rounding error as a share of the size of the weights */
  function relError(w, q) { let e = 0, t = 0; for (let i = 0; i < w.length; i++) { e += (w[i] - q[i]) ** 2; t += w[i] ** 2; } return Math.sqrt(e / t); }
  /* storage per weight: 4 bits plus the scales. Double quantization stores scales in 8 bits, with one 32-bit scale per 256 of them */
  const bitsPerWeight = (block, double) => 4 + (double ? 8 / block + 32 / (block * 256) : 32 / block);

  /* ---- low-rank updates ---- */
  const mul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((t, v, k) => t + v * B[k][j], 0)));
  /* a wanted change to an n x n weight matrix: `trueRank` strong directions plus a little noise in all of them */
  function wantedChange(n, trueRank, noise, seed) {
    const r = rng(seed), M = (a, b) => Array.from({ length: a }, () => Array.from({ length: b }, () => gauss(r)));
    const T = mul(M(n, trueRank), M(trueRank, n)), s = Math.sqrt(trueRank);
    return T.map((row) => row.map((v) => v / s + noise * gauss(r)));
  }
  /* best rank-r approximation for every r, by one-sided Jacobi SVD */
  function svd(A) {
    const n = A.length, U = A[0].map((_, j) => A.map((r) => r[j])), V = A[0].map((_, j) => A[0].map((__, i) => (i === j ? 1 : 0)));  // columns
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let p = 0; p < U.length; p++) for (let q = p + 1; q < U.length; q++) {
        let a = 0, b = 0, c = 0; for (let i = 0; i < n; i++) { a += U[p][i] ** 2; b += U[q][i] ** 2; c += U[p][i] * U[q][i]; }
        off = Math.max(off, Math.abs(c) / Math.sqrt(a * b + 1e-300)); if (Math.abs(c) < 1e-14) continue;
        const z = (b - a) / (2 * c), t = Math.sign(z || 1) / (Math.abs(z) + Math.sqrt(1 + z * z)), cs = 1 / Math.sqrt(1 + t * t), sn = cs * t;
        [U, V].forEach((X) => { for (let i = 0; i < X[p].length; i++) { const x = X[p][i], y = X[q][i]; X[p][i] = cs * x - sn * y; X[q][i] = sn * x + cs * y; } });
      }
      if (off < 1e-10) break;
    }
    const s = U.map((u) => Math.hypot(...u)), order = s.map((_, i) => i).sort((i, j) => s[j] - s[i]);
    return { s: order.map((i) => s[i]), u: order.map((i) => U[i].map((x) => x / (s[i] || 1))), v: order.map((i) => V[i]) };
  }
  const lowRank = (d, r) => d.u[0].map((_, i) => d.v[0].map((__, j) => { let t = 0; for (let k = 0; k < r; k++) t += d.s[k] * d.u[k][i] * d.v[k][j]; return t; }));
  const missed = (d, r) => Math.sqrt(d.s.slice(r).reduce((t, x) => t + x * x, 0) / d.s.reduce((t, x) => t + x * x, 0));

  /* ---- memory ---- */
  /* published Llama shapes: layers, hidden size, feed-forward size, key-value output size, vocabulary, whether input and output tables are shared */
  const MODELS = {
    'Llama 3.2 1B': { L: 16, d: 2048, ff: 8192, kv: 512, V: 128256, tied: true }, 'Llama 3.2 3B': { L: 28, d: 3072, ff: 8192, kv: 1024, V: 128256, tied: true },
    'Llama 3.1 8B': { L: 32, d: 4096, ff: 14336, kv: 1024, V: 128256, tied: false }, 'Llama 3.1 70B': { L: 80, d: 8192, ff: 28672, kv: 1024, V: 128256, tied: false },
  };
  function shapes(m) {
    const lin = [[m.d, m.d], [m.d, m.kv], [m.d, m.kv], [m.d, m.d], [m.d, m.ff], [m.d, m.ff], [m.ff, m.d]];
    return { linear: m.L * lin.reduce((t, [a, b]) => t + a * b, 0), other: m.V * m.d * (m.tied ? 1 : 2) + (2 * m.L + 1) * m.d, lora: (r) => m.L * lin.reduce((t, [a, b]) => t + r * (a + b), 0), modules: 7 * m.L };
  }
  /* bytes that must sit on the GPU before any activations. Trained parts keep 32-bit AdamW states (8 bytes per value).
     full: 16-bit weights and gradients. lora: frozen 16-bit weights. qlora: frozen 4-bit linear layers, the rest 16-bit. Adapters and their gradients are 32-bit, as in the repo. */
  function memory(name, mode, r = 64) {
    const s = shapes(MODELS[name]), n = s.linear + s.other;
    if (mode === 'full') return { weights: 2 * n, adapters: 0, gradients: 2 * n, optimizer: 8 * n, trained: n, total: 12 * n };
    const a = s.lora(r), w = mode === 'qlora' ? s.linear * bitsPerWeight(64, true) / 8 + 2 * s.other : 2 * n;
    return { weights: w, adapters: 4 * a, gradients: 4 * a, optimizer: 8 * a, trained: a, total: w + 16 * a };
  }

  const api = { rng, NF4, INT4, nearest, quantize, weights, relError, bitsPerWeight, wantedChange, svd, lowRank, missed, MODELS, shapes, memory };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.QL = api;
})(typeof window !== 'undefined' ? window : globalThis);
