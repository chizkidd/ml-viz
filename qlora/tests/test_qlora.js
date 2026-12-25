const assert = require('assert'), fs = require('fs'), path = require('path');
const Q = require('../src/sim.js'), D = require('../data.json');
const near = (a, b, t, m) => assert(Math.abs(a - b) <= t, `${m}: ${a} vs ${b}`);

// NF4 table, rebuilt from normal quantiles the way bitsandbytes does it (checked against Python's NormalDist when written)
const erf = (x) => { let s = 0, t = x; for (let n = 0; n < 80; n++) { s += t / (2 * n + 1); t *= -x * x / (n + 1); } return 2 / Math.sqrt(Math.PI) * s; };
const inv = (p) => { let lo = -6, hi = 6; for (let i = 0; i < 80; i++) { const m = (lo + hi) / 2; if (0.5 * (1 + erf(m / Math.SQRT2)) < p) lo = m; else hi = m; } return (lo + hi) / 2; };
const span = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1)).slice(0, -1), o = 0.9677083;
const v = [...span(o, 0.5, 9).map(inv), 0, ...span(o, 0.5, 8).map((p) => -inv(p))], mx = Math.max(...v);
v.map((x) => x / mx).sort((a, b) => a - b).forEach((x, i) => near(x, Q.NF4[i], 1e-5, 'NF4 level ' + i));

// rounding: 16 levels, exact at the block maximum, never further off than half the widest gap
const w = Q.weights(4096, 1), q = Q.quantize(w, { kind: 'nf4', block: 64 });
assert.strictEqual(q.scales.length, 64);
for (let b = 0; b < 64; b++) { const s = q.scales[b], x = [...w].slice(64 * b, 64 * b + 64), y = [...q.out].slice(64 * b, 64 * b + 64); assert(new Set(y).size <= 16); x.forEach((a, i) => assert(Math.abs(a - y[i]) <= 0.1525 * s + 1e-12)); }
for (const block of [16, 64, 256, 1024, 4096]) for (const out of [0, 40]) { const x = Q.weights(4096, 1, out); assert(Q.relError(x, Q.quantize(x, { kind: 'nf4', block }).out) < Q.relError(x, Q.quantize(x, { kind: 'int4', block }).out), 'NF4 beats plain int4 on bell-shaped weights'); }
near(Q.bitsPerWeight(64, false), 4.5, 1e-12, 'plain scales'); near(Q.bitsPerWeight(64, true), 4.127, 1e-3, 'double quantization, the paper\'s 0.127 bits');

// low rank: the factorisation rebuilds the matrix, and the error is what the dropped directions hold
const A = Q.wantedChange(24, 4, 0.15, 1), d = Q.svd(A);
Q.lowRank(d, 24).forEach((r, i) => r.forEach((x, j) => near(x, A[i][j], 1e-9, 'svd')));
for (const r of [1, 4, 9]) { const L = Q.lowRank(d, r); let e = 0, t = 0; A.forEach((row, i) => row.forEach((x, j) => { e += (x - L[i][j]) ** 2; t += x * x; })); near(Math.sqrt(e / t), Q.missed(d, r), 1e-9, 'missed'); }

// sizes: published parameter counts, and the counts the repo logged (97.3M trainable, 1901M with 4-bit weights packed two to a byte, 196 modules)
for (const [k, n] of [['Llama 3.2 1B', 1.2358], ['Llama 3.2 3B', 3.2127], ['Llama 3.1 8B', 8.0303], ['Llama 3.1 70B', 70.5537]]) { const s = Q.shapes(Q.MODELS[k]); near((s.linear + s.other) / 1e9, n, 1e-3, k); }
const s3 = Q.shapes(Q.MODELS['Llama 3.2 3B']);
near(s3.lora(64) / 1e6, 97.3, 0.05, 'trainable'); near((s3.linear / 2 + s3.other + s3.lora(64)) / 1e6, 1901, 0.5, 'packed total'); assert.strictEqual(s3.modules, 196);
assert(Q.memory('Llama 3.2 3B', 'full').total > 24e9 && Q.memory('Llama 3.2 3B', 'qlora').total < 5e9);

// measured claims
const best = D.eval.reduce((a, b) => (b[1] < a[1] ? b : a)); assert.strictEqual(best[0], 500); near(best[1], 1.332, 1e-9, 'best held-out loss');
assert(D.eval.at(-1)[1] > best[1] && D.train.at(-1)[1] < 1); near(D.final.base.eval_loss, 1.6356, 1e-9, 'base'); near(D.final.finetuned.eval_loss, 1.4487, 1e-9, 'tuned');
{ // the loss falls in steps at each new pass over the 9,846 conversations (16 per step), well beyond its usual wobble
  const mean = (a, b) => { const r = D.train.filter((t) => t[0] > a && t[0] <= b).map((t) => t[1]); return r.reduce((x, y) => x + y, 0) / r.length; }, P = 9846 / 16;
  [1, 2].forEach((k) => assert(mean(k * P - 150, k * P) - mean(k * P + 30, k * P + 180) > 0.08, 'step at pass ' + k)); assert(mean(3 * P + 10, 1875) < mean(3 * P - 150, 3 * P) - 0.2);
  const e = (s) => D.eval.find((r) => r[0] === s)[1]; assert([500, 750, 1000].every((s) => Math.abs(e(s) - 1.335) < 0.005)); }
assert.strictEqual(D.answers.length, 6); assert.strictEqual(D.answers.filter((a) => a.tuned.includes('### Human:')).length, 5);

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
assert(!html.includes('/*__DATA__*/') && !html.includes('/*__SIM__*/'), 'unreplaced build placeholders');
console.log('qlora: all tests passed');
