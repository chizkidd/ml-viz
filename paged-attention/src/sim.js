/* Decode attention over a paged KV cache, four ways, on a small seeded example. Ports of the algorithms in the engine's model.py
   (gqa_attention) and paged_attention.py (reference, blockwise, split-K + combine) and of attention_bytes in
   bench/attention_cost.py. Pure functions, no DOM. Browser: window.PAGED. Node: module.exports. */
(function (root) {
  'use strict';
  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  const blocksOf = (len, bs) => Math.ceil(len / bs);

  /* pool: k, v as [block][kvHead][slot][dim]. Slots no row owns hold NaN, so reading one is caught. */
  function makeCase({ seed = 1, lens = [21, 6, 13, 3], bs = 4, H = 6, nkv = 1, hd = 4, poolBlocks = 24, NB = null } = {}) {
    const r = rng(seed), g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const need = lens.map((n) => blocksOf(n, bs)), width = NB || Math.max(...need);
    if (need.reduce((a, b) => a + b, 0) > poolBlocks) throw new Error('pool too small');
    const free = [...Array(poolBlocks).keys()];
    for (let i = free.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [free[i], free[j]] = [free[j], free[i]]; }
    const mk = () => Array.from({ length: poolBlocks }, () => Array.from({ length: nkv }, () => Array.from({ length: bs }, () => new Array(hd).fill(NaN))));
    const k = mk(), v = mk(), owner = new Array(poolBlocks).fill(-1);
    const table = lens.map((n, b) => {
      const t = free.splice(0, need[b]);
      t.forEach((blk, j) => { owner[blk] = b; for (let h = 0; h < nkv; h++) for (let s = 0; s < Math.min(bs, n - j * bs); s++) for (let d = 0; d < hd; d++) { k[blk][h][s][d] = g(); v[blk][h][s][d] = g(); } });
      return t;
    });
    const q = lens.map(() => Array.from({ length: H }, () => Array.from({ length: hd }, () => 1.6 * g())));
    return { lens, bs, H, nkv, hd, nrep: H / nkv, NB: width, poolBlocks, table, owner, k, v, q };
  }

  const score = (c, b, h, blk, s) => { let t = 0; const kk = c.k[blk][Math.floor(h / c.nrep)][s]; for (let d = 0; d < c.hd; d++) t += c.q[b][h][d] * kk[d]; return t / Math.sqrt(c.hd); };

  /* gather, mask, softmax over the whole row: the oracle. `expand` also repeats each key-value head, `fold` does not. Same numbers. */
  function gathered(c, mode) {
    return c.lens.map((n, b) => {
      const K = [], V = [];                                  // [kv head][position]
      for (let g = 0; g < c.nkv; g++) { K.push([]); V.push([]); c.table[b].forEach((blk) => { for (let s = 0; s < c.bs; s++) { K[g].push(c.k[blk][g][s]); V[g].push(c.v[blk][g][s]); } }); }
      const heads = mode === 'expand' ? [...Array(c.H).keys()].map((h) => ({ K: K[Math.floor(h / c.nrep)].map((x) => x.slice()), V: V[Math.floor(h / c.nrep)].map((x) => x.slice()) })) : null;
      return c.q[b].map((q, h) => {
        const src = heads ? heads[h] : { K: K[Math.floor(h / c.nrep)], V: V[Math.floor(h / c.nrep)] };
        const s = src.K.map((kk, p) => (p < n ? kk.reduce((t, x, d) => t + x * q[d], 0) / Math.sqrt(c.hd) : -Infinity)), m = Math.max(...s), w = s.map((x) => Math.exp(x - m)), W = w.reduce((x, y) => x + y, 0);
        return Array.from({ length: c.hd }, (_, d) => w.reduce((t, x, p) => t + (p < n ? x * src.V[p][d] : 0), 0) / W);
      });
    });
  }

  /* online softmax over blocks [from, to) of one (row, head): running max m, denominator l, unnormalised sum acc */
  function walk(c, b, h, from, to, trace) {
    let m = -Infinity, l = 0, acc = new Array(c.hd).fill(0);
    for (let j = from; j < to; j++) {
      const blk = c.table[b][j], cnt = Math.min(c.bs, c.lens[b] - j * c.bs), s = [];
      for (let i = 0; i < cnt; i++) s.push(score(c, b, h, blk, i));
      const mNew = Math.max(m, ...s), scale = m === -Infinity ? 0 : Math.exp(m - mNew), p = s.map((x) => Math.exp(x - mNew)), before = m;
      l = l * scale + p.reduce((x, y) => x + y, 0);
      acc = acc.map((a, d) => a * scale + p.reduce((t, x, i) => t + x * c.v[blk][Math.floor(h / c.nrep)][i][d], 0));
      m = mNew;
      if (trace) trace.push({ j, blk, cnt, scores: s, mBefore: before, m, scale, l, out: acc.map((a) => a / l) });
    }
    return { m, l, acc };
  }
  function inPlace(c) { return c.lens.map((n, b) => c.q[b].map((_, h) => { const r = walk(c, b, h, 0, blocksOf(n, c.bs)); return r.acc.map((a) => a / r.l); })); }

  /* Stage 15: split one row's blocks over `splits` programs, then combine. rescale = false is the repo's negative control. */
  function splitRow(c, b, h, splits, rescale = true) {
    const n = blocksOf(c.lens[b], c.bs), per = Math.ceil(n / splits), parts = [];
    for (let s = 0; s < splits; s++) { const from = Math.min(n, s * per), to = Math.min(n, from + per); parts.push({ from, to, ...walk(c, b, h, from, to) }); }
    const M = Math.max(...parts.map((p) => p.m));
    parts.forEach((p) => { p.w = p.l > 0 ? (rescale ? Math.exp(p.m - M) : 1) : 0; });
    const L = parts.reduce((t, p) => t + p.w * p.l, 0);
    return { parts, m: M, l: L, rounds: per, out: Array.from({ length: c.hd }, (_, d) => parts.reduce((t, p) => t + p.w * p.acc[d], 0) / L) };
  }
  function maxDiff(a, b) { let m = 0; a.flat(3).forEach((x, i) => { const d = Math.abs(x - b.flat(3)[i]); if (!(d <= m)) m = d; }); return m; }

  /* bench/attention_cost.py attention_bytes: one layer, one decode step; each copy counted as a read plus a write */
  function attentionBytes({ B, NB, bs = 16, H, nkv, hd, bytes = 2, mode, fill = 1 }) {
    const nrep = H / nkv, kv = B * NB * bs * nkv * hd * bytes;
    if (mode === 'paged') { const a = Math.round(2 * kv * fill); return { kv, gather: 0, expand: 0, attend: a, total: a }; }
    const ex = mode === 'expand' && nrep > 1, gather = 8 * kv, expand = ex ? 2 * (1 + nrep) * kv : 0, attend = 2 * (ex ? nrep : 1) * kv;
    return { kv, gather, expand, attend, total: gather + expand + attend };
  }
  const SHAPES = { '0.5B': { H: 14, nkv: 2, hd: 64 }, '1.5B': { H: 12, nkv: 2, hd: 128 } };

  const api = { rng, blocksOf, makeCase, gathered, walk, inPlace, splitRow, maxDiff, attentionBytes, SHAPES };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PAGED = api;
})(typeof window !== 'undefined' ? window : globalThis);
