const assert = require('assert'), fs = require('fs'), path = require('path');
const M = require('../src/sim.js'), D = require('../data.json');
const near = (a, b, t, m) => assert(Math.abs(a - b) <= t, `${m}: ${a} vs ${b}`), avg = (a) => a.reduce((x, y) => x + y, 0) / a.length;

// patch order: every pixel value belongs to exactly one patch slot
const seen = new Set(); for (let p = 0; p < M.L; p++) for (let d = 0; d < M.D; d++) seen.add(M.at(p, d));
assert.strictEqual(seen.size, 3072);
assert.strictEqual(M.at(9, 0), (4 * 32 + 4) * 3, 'patch 9 starts at row 4, column 4');

// masking keeps floor(64 * (1 - ratio)) patches, at least one, and is repeatable
for (const [r, keep] of [[0.5, 32], [0.75, 16], [0.9, 6], [0.99, 1]]) {
  const m = M.randomMask(r, 3); assert.strictEqual(m.filter((v) => !v).length, keep); assert.deepStrictEqual(m, M.randomMask(r, 3));
}
assert.notDeepStrictEqual(M.randomMask(0.75, 1), M.randomMask(0.75, 2));

// saved images: 8 of them, 25% visible, and the model's picture leaves visible pixels alone
const imgs = M.decode(D.images), rec = M.decode(D.recon), masks = D.masks.map((s) => [...s].map(Number));
assert(imgs.length === 8 && rec.length === 8);
const S = imgs.map((x, i) => {
  const m = masks[i]; assert.strictEqual(m.filter((v) => !v).length, 16);
  for (let p = 0; p < 64; p++) if (!m[p]) for (let d = 0; d < 48; d++) assert.strictEqual(x[M.at(p, d)], rec[i][M.at(p, d)]);
  return { model: M.score(x, rec[i], m), near: M.score(x, M.neighbourFill(x, m), m), flat: M.score(x, M.trueMeanFill(x, m), m), self: M.score(x, x, m) };
});
// controls: the truth scores perfectly; a flat patch has no detail and loses 47/48 (unbiased variance over 48 values)
S.forEach((s) => { near(s.self.corr, 1, 1e-9, 'truth corr'); near(s.self.loss, 0, 1e-12, 'truth loss'); assert.strictEqual(s.flat.corr, 0); near(s.flat.loss, 47 / 48, 2e-3, 'flat loss'); });
// correlation ignores brightness and contrast, which is why the page uses it
{ const x = imgs[0], y = Float64Array.from(rec[0]); for (let p = 0; p < 64; p++) if (masks[0][p]) for (let d = 0; d < 48; d++) y[M.at(p, d)] = 0.5 * y[M.at(p, d)] + 20 * [0.247, 0.2435, 0.2616][d % 3] + 0.5 * 255 * [0.4914, 0.4822, 0.4465][d % 3];
  near(M.score(x, y, masks[0]).corr, S[0].model.corr, 1e-9, 'corr invariant'); }
// claims on the page
near(avg(S.map((s) => s.model.loss)), D.pretrain.val.at(-1)[2], 0.05, 'these 8 images are close to the full validation loss');
S.forEach((s) => assert(s.model.corr > s.near.corr, 'model beats neighbour average on every image'));
near(avg(S.map((s) => s.model.corr)), 0.733, 0.005, 'model corr'); near(avg(S.map((s) => s.near.corr)), 0.601, 0.005, 'neighbour corr');

// 10% to 90%: right share hidden, nested, visible pixels untouched, and the claims made about them
const R = M.ratioSets(imgs, D.ratios.level, D.ratios.fill), by = R.map((set, k) => set.map(({ mask, img }, i) => {
  assert.strictEqual(mask.filter((v) => !v).length, Math.floor(64 * (9 - k) / 10));
  if (k) R[k - 1][i].mask.forEach((v, p) => assert(mask[p] >= v, 'nested'));
  for (let p = 0; p < 64; p++) if (!mask[p]) for (let d = 0; d < 48; d++) assert.strictEqual(img[M.at(p, d)], imgs[i][M.at(p, d)]);
  return { m: M.score(imgs[i], img, mask), n: M.score(imgs[i], M.neighbourFill(imgs[i], mask), mask).corr };
}));
assert.throws(() => M.ratioSets(imgs, D.ratios.level, D.ratios.fill.slice(4)));
const mc = by.map((s) => avg(s.map((r) => r.m.corr))), nc = by.map((s) => avg(s.map((r) => r.n))), lead = mc.map((v, k) => v - nc[k]), wins = by.map((s) => s.filter((r) => r.m.corr > r.n).length);
near(mc[0], 0.885, 0.002, '10%'); near(mc[8], 0.591, 0.002, '90%');
for (let k = 1; k < 9; k++) assert(mc[k] < mc[k - 1] && nc[k] < nc[k - 1], 'both fall as more is hidden');
assert(Math.max(...lead) === lead[7] && lead[8] < lead[7] / 2 + 0.005 && Math.min(...lead) === lead[8], 'lead peaks at 80%, smallest at 90%');
assert.deepStrictEqual(wins, [8, 8, 8, 8, 8, 8, 8, 8, 7]);
// the 75% picture comes from a different run of the script and a different mask: its loss should sit between 70% and 80%
{ const l = by.map((s) => avg(s.map((r) => r.m.loss))), t = avg(S.map((s) => s.model.loss)); assert(l[6] < t && t < l[7], 'same model, by its loss'); }

// cost: 75% masking leaves 17 of 65 encoder tokens (with the class token)
const c = M.cost(0.75); assert.strictEqual(c.visible, 16); assert(c.encoder / c.encoderFull > 0.25 && c.encoder / c.encoderFull < 0.27); assert(c.decoder > c.encoder, 'at 64 patches the small decoder costs more than the encoder');

// measured curves against the repo's README
const last = (n) => D[n].val.at(-1); near(last('finetune')[2], 0.935, 1e-9, 'ft'); near(last('scratch')[2], 0.9279, 1e-9, 'scratch'); near(last('linprobe')[2], 0.74, 1e-9, 'probe');
near(D.pretrain.hours + D.finetune.hours + D.linprobe.hours + D.scratch.hours, 11.9, 0.1, 'total hours');
assert(D.pretrain.hours + D.finetune.hours < D.scratch.hours);
const g = M.gapRange(0.935, 0.9279, 10000); assert(g.lo > 0 && g.lo < 0.001 && g.hi > 0.013);

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
assert(/The reconstructions reuse each hidden patch's true mean and variance/.test(html) && /trained at 75% masking only/.test(html) && /image-rendering: pixelated/.test(html), 'caption and upscaling');
assert(!html.includes('/*__DATA__*/') && !html.includes('/*__SIM__*/'), 'unreplaced build placeholders');
console.log('masked-autoencoder: all tests passed');
