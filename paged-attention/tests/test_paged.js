'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const P = require('../src/sim.js');

// 1. Every path gives the same attention output, over ragged lengths, group sizes and block sizes
for (let seed = 1; seed <= 12; seed++) for (const o of [{}, { H: 4, nkv: 2 }, { bs: 3, lens: [1, 17, 9, 3] }, { H: 3, nkv: 3, hd: 6 }]) {
  const c = P.makeCase({ seed, ...o }), ref = P.gathered(c, 'expand');
  assert(P.maxDiff(ref, P.gathered(c, 'fold')) < 1e-12, 'fold = expand');
  assert(P.maxDiff(ref, P.inPlace(c)) < 1e-12, 'in place = expand (and never reads an unowned slot, which holds NaN)');
  for (const s of [1, 2, 4, 8]) c.lens.forEach((_, b) => { for (let h = 0; h < c.H; h++) assert(P.maxDiff([ref[b][h]], [P.splitRow(c, b, h, s).out]) < 1e-12, `split ${s}`); });
}

// 2. Negative control: combining splits without the rescale is wrong
const c = P.makeCase({ seed: 3 }), ref = P.gathered(c, 'fold');
assert(P.maxDiff([ref[0][0]], [P.splitRow(c, 0, 0, 4, false).out]) > 1e-3, 'no-rescale control must fail');
assert(Number.isNaN(P.maxDiff([1], [NaN])), 'maxDiff must not hide NaN');

// 3. Splits partition the row, and empty splits carry nothing
const sp = P.splitRow(c, 3, 0, 4);
assert.strictEqual(sp.parts.reduce((t, p) => t + p.to - p.from, 0), P.blocksOf(c.lens[3], c.bs));
assert(sp.parts.slice(1).every((p) => p.l === 0 && p.w === 0));

// 4. The byte formula reproduces every counted value the notebooks recorded
const D = JSON.parse(fs.readFileSync(path.join(__dirname, '../data.json'), 'utf8')), mb = (o) => P.attentionBytes(o).total / 1e6;
D.pieces.forEach((r) => { const s = { B: r.B, NB: r.NB, ...P.SHAPES[r.size] }; assert(Math.abs(mb({ ...s, mode: 'expand' }) - r.mb_expand) < 1e-4); assert(Math.abs(mb({ ...s, mode: 'fold' }) - r.mb_fold) < 1e-4); });
D.gate.forEach((r) => { const s = { B: r.B, NB: r.NB, ...P.SHAPES[r.size] }; assert(Math.abs(mb({ ...s, mode: 'paged', fill: r.fill }) - r.mb_paged) < 1e-4); });
assert.strictEqual(D.gate.length, 72);
const s15 = P.SHAPES['1.5B'], ratio = mb({ B: 8, NB: 16, ...s15, mode: 'fold' }) / mb({ B: 8, NB: 16, ...s15, mode: 'expand' });
assert.strictEqual(Math.round(ratio * 100), 29);

// 5. The page's claims about the measurements
const full = D.gate.filter((r) => r.size === '1.5B' && r.fill === 1 && r.B === 32 && r.NB === 64)[0];
assert(full.ms_simple > full.ms_fold && full.ms_grouped > full.ms_fold, 'untuned kernels lose at a full, wide bucket');
assert(D.gate.every((r) => r.ms_auto < r.ms_fold), 'the tuned kernel beats the gather everywhere');
assert(D.tuning.every((r) => r.num_warps === 1), 'one warp won every bucket');
console.log('paged-attention: all tests passed');
