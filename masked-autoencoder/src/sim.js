/* Masked-autoencoder patch operations on 32x32 CIFAR images, as in process.py and sampler.py of chizkidd/masked-autoencoder.
   Images are Float64Array(3072), row by row, RGB, 0..255. Pure functions, no DOM. Browser: window.MAE. Node: module.exports. */
(function (root) {
  'use strict';
  const S = 32, P = 4, G = 8, L = 64, D = 48;                       // image side, patch side, patches per side, patches, values per patch
  const MEAN = [0.4914, 0.4822, 0.4465], STD = [0.2470, 0.2435, 0.2616];
  const norm = (v, c) => (v / 255 - MEAN[c]) / STD[c], denorm = (z, c) => (z * STD[c] + MEAN[c]) * 255;
  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function decode(b64) {
    const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('latin1'), n = S * S * 3;
    return Array.from({ length: bin.length / n }, (_, i) => Float64Array.from({ length: n }, (_, j) => bin.charCodeAt(i * n + j)));
  }
  /* index in the image of value d of patch p */
  const at = (p, d) => { const y = Math.floor(p / G) * P + Math.floor(d / 12), x = (p % G) * P + Math.floor((d % 12) / 3); return (y * S + x) * 3 + d % 3; };

  /* model output at 10%, 20%, ... 90% hidden. levels[i][p] is the first step at which patch p of image i is hidden (0 = never);
     b64 holds the 48 values of every hidden patch, step by step, image by image, in patch order. Result: out[step - 1][i] = { mask, img } */
  function ratioSets(imgs, levels, b64) {
    const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('latin1'); let q = 0;
    const out = Array.from({ length: 9 }, (_, k) => imgs.map((x, i) => {
      const mask = [...levels[i]].map((v) => (+v > 0 && +v <= k + 1 ? 1 : 0));
      return { mask, img: build(x, mask, () => bin.charCodeAt(q++)) };
    }));
    if (q !== bin.length) throw new Error('ratio data does not match its masks');
    return out;
  }

  /* shuffle, keep the first (1 - ratio) share: 1 = hidden */
  function randomMask(ratio, seed) {
    const r = rng(seed), noise = Array.from({ length: L }, () => r()), keep = Math.max(1, Math.floor(L * (1 - ratio) + 1e-9)), m = new Array(L).fill(1);
    noise.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]).slice(0, keep).forEach(([, i]) => { m[i] = 0; });
    return m;
  }
  /* mean and spread of one patch over its 48 normalised values (unbiased variance, as torch.var) */
  function patchStats(img, p) {
    let s = 0, q = 0; const z = [];
    for (let d = 0; d < D; d++) { const v = norm(img[at(p, d)], d % 3); z.push(v); s += v; }
    const mean = s / D; z.forEach((v) => { q += (v - mean) ** 2; });
    return { z, mean, std: Math.sqrt(q / (D - 1) + 1e-6) };
  }
  function build(img, mask, value) {                                // keep visible pixels, fill hidden patches with value(p, d)
    const out = Float64Array.from(img);
    for (let p = 0; p < L; p++) if (mask[p]) for (let d = 0; d < D; d++) out[at(p, d)] = value(p, d);
    return out;
  }
  const hide = (img, mask) => build(img, mask, (p, d) => MEAN[d % 3] * 255);
  /* what the borrowed numbers alone give: every hidden patch flat at its own true mean */
  function trueMeanFill(img, mask) { const st = Array.from({ length: L }, (_, p) => patchStats(img, p)); return build(img, mask, (p, d) => denorm(st[p].mean, d % 3)); }
  /* no learning: each hidden pixel is an average of visible pixels, weighted by 1 / distance^4 */
  function neighbourFill(img, mask) {
    const vis = [];
    for (let p = 0; p < L; p++) if (!mask[p]) for (let k = 0; k < 16; k++) { const i = at(p, k * 3) / 3; vis.push([i % S, Math.floor(i / S), i]); }
    const cache = new Map();
    return build(img, mask, (p, d) => {
      const j = at(p, d), i = Math.floor(j / 3);
      if (!cache.has(i)) {
        const x = i % S, y = Math.floor(i / S), t = [0, 0, 0]; let W = 0;
        vis.forEach(([a, b, k]) => { const w = 1 / ((a - x) ** 2 + (b - y) ** 2) ** 2; W += w; for (let c = 0; c < 3; c++) t[c] += w * img[k * 3 + c]; });
        cache.set(i, t.map((v) => v / W));
      }
      return cache.get(i)[j % 3];
    });
  }
  /* how well a filled image matches inside the hidden patches.
     corr: mean over hidden patches of the correlation with the truth. Brightness and contrast of a patch cannot change it.
           A flat fill counts as 0; true patches with no detail at all are skipped.
     loss: the training objective, squared error after normalising both by the true patch mean and spread. */
  function score(img, fill, mask) {
    let corr = 0, loss = 0, n = 0, nc = 0;
    for (let p = 0; p < L; p++) if (mask[p]) {
      const a = patchStats(img, p), b = patchStats(fill, p); let c = 0, e = 0, va = 0, vb = 0;
      for (let d = 0; d < D; d++) { const u = a.z[d] - a.mean, v = b.z[d] - b.mean; c += u * v; va += u * u; vb += v * v; e += ((a.z[d] - b.z[d]) / a.std) ** 2; }
      if (va > 1e-9) { corr += vb > 1e-9 ? c / Math.sqrt(va * vb) : 0; nc++; }
      loss += e / D; n++;
    }
    return { corr: corr / nc, loss: loss / n, hidden: n };
  }

  /* multiply-adds of one image through ViT-Base (768 x 12, 4x MLP) and the 512 x 8 decoder; attention grows with tokens squared */
  const blocks = (n, dim, depth) => depth * (4 * n * dim * dim + 2 * n * n * dim + 8 * n * dim * dim);
  function cost(ratio, patches = L) {
    const vis = Math.max(1, Math.floor(patches * (1 - ratio) + 1e-9));
    return { visible: vis, encoder: blocks(vis + 1, 768, 12), encoderFull: blocks(patches + 1, 768, 12), decoder: blocks(patches + 1, 512, 8) };
  }
  /* 95% range for the gap between two accuracies on n test images each, from test-image sampling alone */
  function gapRange(a, b, n) { const se = Math.sqrt(a * (1 - a) / n + b * (1 - b) / n); return { gap: a - b, lo: a - b - 1.96 * se, hi: a - b + 1.96 * se }; }

  const api = { S, P, G, L, D, rng, decode, at, ratioSets, randomMask, patchStats, hide, trueMeanFill, neighbourFill, score, cost, gapRange };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.MAE = api;
})(typeof window !== 'undefined' ? window : globalThis);
