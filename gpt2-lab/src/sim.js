/* GPT-2 lab: parameter counts, the learning-rate schedule, and a tiny word-counting model to sample from. */
(function (root) {
  'use strict';
  const VOCAB = 50257, CONTEXT = 1024;
  const SIZES = { small: { name: 'Small (this run)', L: 12, d: 768 }, medium: { name: 'Medium', L: 24, d: 1024 }, large: { name: 'Large', L: 36, d: 1280 }, xl: { name: 'XL', L: 48, d: 1600 } };
  const rng = (seed) => { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };

  // every weight and bias in GPT-2 with L blocks of width d; the output layer shares the token table
  function params(L, d) {
    const p = { tokens: VOCAB * d, positions: CONTEXT * d, attention: L * (4 * d * d + 4 * d), mlp: L * (8 * d * d + 5 * d), norms: L * 4 * d + 2 * d };
    p.total = p.tokens + p.positions + p.attention + p.mlp + p.norms;
    return p;
  }

  // warm up in a straight line, then follow a cosine down to a tenth
  function lr(step, { peak = 6e-4, warm = 500, steps = 20000 } = {}) {
    if (step <= warm) return peak * step / warm;
    return peak * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * (step - warm) / (steps - warm))));
  }

  const words = (text) => text.match(/[A-Za-z']+|[.,!?]/g) || [];
  // count which word follows each run of `n` words; texts are kept apart so nothing is counted across two of them
  function countNext(texts, n) {
    const T = new Map();
    texts.forEach((t) => { const w = words(t); for (let i = n; i < w.length; i++) { const k = w.slice(i - n, i).join(' '); if (!T.has(k)) T.set(k, new Map()); const m = T.get(k); m.set(w[i], (m.get(w[i]) || 0) + 1); } });
    return T;
  }

  // scores -> chances: divide by the temperature, keep the top k, softmax. Same order as sampler.py in the repo.
  function chances(scores, temp, topK) {
    const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a] || a - b), keep = new Set(topK > 0 ? order.slice(0, topK) : order), mx = scores[order[0]];
    const e = scores.map((s, i) => (keep.has(i) ? Math.exp((s - mx) / temp) : 0)), z = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / z);
  }
  function options(T, key, temp, topK) {
    const m = T.get(key); if (!m) return [];
    const o = [...m].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)), p = chances(o.map(([, c]) => Math.log(c)), temp, topK);
    return o.map(([word, count], i) => ({ word, count, p: p[i] }));
  }
  function pick(opts, u) { let c = 0; for (const o of opts) { c += o.p; if (u < c) return o.word; } return opts.filter((o) => o.p > 0).pop().word; }
  function generate(T, n, start, len, temp, topK, seed) {
    const r = rng(seed), out = start.slice();
    while (out.length < len) { const o = options(T, out.slice(-n).join(' '), temp, topK); if (!o.length) break; out.push(pick(o, r())); }
    return out;
  }
  // longest run of words that also appears, in the same order, in one of the texts
  function longestCopied(w, texts) {
    let best = 0;
    texts.map(words).forEach((t) => { let prev = []; for (let i = 0; i < w.length; i++) { const cur = []; for (let j = 0; j < t.length; j++) { cur[j] = w[i] === t[j] ? (j ? prev[j - 1] || 0 : 0) + 1 : 0; if (cur[j] > best) best = cur[j]; } prev = cur; } });
    return best;
  }
  const join = (w) => w.join(' ').replace(/ ([.,!?])/g, '$1');

  const api = { VOCAB, CONTEXT, SIZES, rng, params, lr, words, countNext, chances, options, pick, generate, longestCopied, join };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.LAB = api;
})(typeof window !== 'undefined' ? window : globalThis);
