const assert = require('assert'), fs = require('fs'), path = require('path');
const S = require('../src/sim.js'), D = require('../data.json');
const near = (a, b, t, m) => assert(Math.abs(a - b) <= t, `${m}: ${a} vs ${b}`);

// 1. Test-set luck. The sums: with unrelated mistakes, the paired error bar is the usual one
const a = D.mae.finetune, b = D.mae.scratch, g = a - b, n = D.mae.n, dInd = S.independentDisagree(a, b);
near(a, 0.935, 1e-9, 'pretrained accuracy, as on the masked-autoencoder page'); near(b, 0.9279, 1e-9, 'scratch accuracy');
near(S.pairedSE(g, dInd, n), S.unpairedSE(a, b, n), 1e-12, 'paired = unpaired when mistakes are unrelated');
const mae = require('../../masked-autoencoder/src/sim.js').gapRange(a, b, n);
near(1.96 * S.unpairedSE(a, b, n), mae.hi - mae.gap, 1e-12, 'the same error bar as the masked-autoencoder page');
assert(mae.lo > 0 && mae.lo < 0.001, 'the real gap only just clears zero');
assert(S.pairedSE(g, 0.03, n) < 0.5 * S.unpairedSE(a, b, n), 'fewer disagreements, much tighter');
// the redraws match the formula, and are repeatable
for (const [d, nn] of [[dInd, 10000], [0.03, 10000], [0.06, 1000], [0.015, 50000], [0.02, 500]]) {
  const xs = S.redraw(a, b, d, nn, 6000, 3), m = xs.reduce((s, v) => s + v, 0) / xs.length, sd = Math.sqrt(xs.reduce((s, v) => s + (v - m) ** 2, 0) / xs.length);
  near(m, g, 4 * S.pairedSE(g, d, nn) / Math.sqrt(6000) + 1e-4, `mean gap, d ${d}, n ${nn}`);
  near(sd / S.pairedSE(g, d, nn), 1, 0.05, `spread, d ${d}, n ${nn}`);
  xs.forEach((v) => assert(Number.isFinite(v) && Math.abs(v) <= 1));
}
assert.deepStrictEqual(S.redraw(a, b, 0.05, 2000, 50, 9), S.redraw(a, b, 0.05, 2000, 50, 9));
for (const [nn, p] of [[20, 0.3], [5000, 0.01], [100000, 0.5]]) { const r = S.rng(nn), ks = Array.from({ length: 4000 }, () => S.binom(r, nn, p)), m = ks.reduce((s, v) => s + v, 0) / ks.length; near(m / (nn * p), 1, 0.02, 'binomial mean'); ks.forEach((k) => assert(k >= 0 && k <= nn)); }

// 2. Run luck, measured. The three baselines are the same settings on the same requests
const s13 = D.sessions.find((s) => s.stage === 13).config, s14 = D.sessions.find((s) => s.stage === 14).config, s15 = D.sessions.find((s) => s.stage === 15).config;
assert.deepStrictEqual(s13, s14); assert.deepStrictEqual(s13, { graph_decode: true, pad_head: true });
assert.deepStrictEqual({ ...s15, gqa: undefined, bucket_scheme: undefined, attention: undefined }, { ...s14, gqa: undefined, bucket_scheme: undefined, attention: undefined });
assert.deepStrictEqual([s15.gqa, s15.bucket_scheme, s15.attention], ['expand', 'pow2', 'gather'], 'Stage 15 spells out the defaults');
const pairs = (st) => D.repeats.filter((r) => r.stage === st && !r.repeat).map((f) => [f.tpot_ms, D.repeats.find((q) => q.stage === st && q.repeat && q.size === f.size && q.rate === f.rate).tpot_ms]);
const bands = [13, 14, 15].map((st) => { assert.strictEqual(pairs(st).length, 8, `eight repeat pairs in Stage ${st}`); return S.largestGap(pairs(st)); });
near(bands[0], 0.0336, 5e-4, 'Stage 13 band'); near(bands[1], 0.0529, 5e-4, 'Stage 14 band'); near(bands[2], 0.0281, 5e-4, 'Stage 15 band');
// the note says the largest repeat gap of each session is at 8 requests a second
for (const st of [13, 14, 15]) { const rs = D.repeats.filter((r) => r.stage === st && !r.repeat), gapAt = (f) => Math.abs(D.repeats.find((q) => q.stage === st && q.repeat && q.size === f.size && q.rate === f.rate).tpot_ms / f.tpot_ms - 1); assert.strictEqual(rs.reduce((x, y) => (gapAt(y) > gapAt(x) ? y : x)).rate, 8, `Stage ${st}`); }
// between sessions the same settings moved far more than within one
const at = (st, size, rate) => D.repeats.find((r) => r.stage === st && !r.repeat && r.size === size && r.rate === rate).tpot_ms;
for (const size of ['0.5B', '1.5B']) for (const rate of [2, 4, 8]) assert(at(13, size, rate) / at(14, size, rate) - 1 > Math.max(...bands), `Stage 13 slower than 14 beyond the noise, ${size} ${rate}`);
// goodput near overload is the noisy one, as the page says
const gp = D.repeats.filter((r) => r.stage === 13 && r.size === '1.5B' && r.rate === 8).map((r) => r.goodput);
assert(Math.max(...gp) / Math.min(...gp) > 1.2);
// Stage 15, 1.5B at 4 req/s: the two adaptive kernels tie, the two split-K kernels tie behind them, and the baseline is last
const v15 = D.variants.filter((r) => r.stage === 15 && r.size === '1.5B' && r.rate === 4).map((r) => ({ id: r.variant, v: r.tpot_ms }));
const gs = S.groups(v15, bands[2]);
assert.deepStrictEqual(gs.map((grp) => grp.map((x) => x.id).sort()), [['F3', 'F4'], ['F1', 'F2'], ['S14'], ['B0']]);
assert.deepStrictEqual(gs[gs.length - 1].map((x) => x.id), ['B0']);
// groups start at their fastest member and never span more than the band
for (const st of [13, 14, 15]) for (const size of ['0.5B', '1.5B']) for (const rate of [1, 2, 4, 8]) {
  const it = D.variants.filter((r) => r.stage === st && r.size === size && r.rate === rate).map((r) => ({ id: r.variant, v: r.tpot_ms }));
  if (!it.length) continue;
  const G = S.groups(it, bands[st - 13]);
  assert.strictEqual(G.flat().length, it.length);
  G.forEach((grp, i) => { grp.forEach((x) => assert(x.v / grp[0].v - 1 <= bands[st - 13] + 1e-12)); if (i) assert(grp[0].v / G[i - 1][0].v - 1 > bands[st - 13]); });
}

// 3. Runs needed, and the simulated comparisons agree with it
assert.strictEqual(S.runsNeeded(0.02, 0.02), 16); assert.strictEqual(S.runsNeeded(0.01, 0.2), 2);
near(S.tCrit(10), 2.228, 1e-3, 't, 10'); near(S.tCrit(30), 2.042, 2e-3, 't, 30'); near(S.tCrit(1000), 1.962, 1e-3, 't, large');
const share = (cv, gap, k, seed) => { const e = S.experiments(cv, gap, k, 4000, seed); return (c) => e.filter((x) => x.call === c).length / e.length; };
for (const [cv, gap] of [[0.02, 0.02], [0.01, 0.005], [0.05, 0.08]]) near(share(cv, gap, S.runsNeeded(cv, gap), 5)('right'), 0.8, 0.05, `power at the calculated runs, ${cv} ${gap}`);
const none = share(0.02, 0, 6, 7); near(none('right') + none('wrong'), 0.05, 0.015, 'a gap that is not there is claimed 5% of the time');
assert.strictEqual(share(0.02, 0.5, 1, 1)('tie'), 1, 'one run each can never be called');
assert(S.runSpread(pairs(15)) < 0.01 && S.runSpread(pairs(15)) > 0.005);

// 4. Built page
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
for (const mark of ['/*__DATA__*/', '/*__SIM__*/', '<!--__THEME__-->', '<!--__UI__-->']) assert(!html.includes(mark), 'built page still has ' + mark);
for (const id of ['tChart', 'rChart', 'sChart', 'abl', 'nChart', 'eChart']) assert(html.includes(`id="${id}"`));
console.log('difference-real tests: OK');
