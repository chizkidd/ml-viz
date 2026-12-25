'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const D = require('../src/sim.js');
const near = (a, b, tol, m) => assert(Math.abs(a - b) <= tol, `${m}: ${a} vs ${b}`);
const sch = D.makeSchedule();

// 1. Schedule matches process.py (values from NumPy)
near(sch.abar[0], 0.9999, 1e-12, 'abar[0]');
near(sch.abar[499], 0.07858724288177824, 1e-12, 'abar[499]');
near(sch.abar[999], 4.035829765375676e-05, 1e-15, 'abar[999]');

// 2. Step sub-sequences match sampler.py ddim_timesteps (values from the repo's own function)
assert.deepStrictEqual(D.ddimTimesteps(7), [0, 142, 285, 428, 571, 714, 857]);
assert.deepStrictEqual(D.ddimTimesteps(10, 1000, 'quad'), [0, 9, 39, 88, 158, 246, 355, 483, 632, 800]);
const sum = (a) => a.reduce((x, y) => x + y, 0);
assert.deepStrictEqual([30, 37, 300, 1000].map((s) => [sum(D.ddimTimesteps(s)), sum(D.ddimTimesteps(s, 1000, 'quad'))]), [[14490, 8125], [17982, 9988], [149400, 82119], [499500, 499500]]);
assert.throws(() => D.ddimTimesteps(0));

// 3. Exact noise predictor = -sqrt(1 - abar) * grad log p, by central differences
const ring = D.dataset('ring');
const logp = (x, y, ab) => { const v = ab * ring.s ** 2 + 1 - ab, a = Math.sqrt(ab); return Math.log(sum(ring.mu.map((m) => Math.exp(-((x - a * m[0]) ** 2 + (y - a * m[1]) ** 2) / (2 * v)))) / v); };
for (const t of [100, 400, 800]) for (const [x, y] of [[0.3, -0.2], [0.7, 0.4], [-0.9, 0.1]]) {
  const ab = sch.abar[t], h = 1e-5, e = D.exactEps(ring, Float64Array.from([x, y]), ab), c = -Math.sqrt(1 - ab);
  near(e[0], c * (logp(x + h, y, ab) - logp(x - h, y, ab)) / (2 * h), 1e-5, 'eps x');
  near(e[1], c * (logp(x, y + h, ab) - logp(x, y - h, ab)) / (2 * h), 1e-5, 'eps y');
}

// 4. The repo's analytic sampler test: Gaussian data must come back from every sampler
const gauss = { name: 'g', mu: [[0.3, -0.1]], s: 0.4, label: [0] }, n = 4000, eps = D.predictor(gauss), xT = D.normals(2 * n, D.rng(1));
for (const [name, out] of [
  ['ddpm-large', D.ddpmSample(eps, sch, xT, { r: D.rng(2) })], ['ddpm-small', D.ddpmSample(eps, sch, xT, { variance: 'small', r: D.rng(2) })],
  ['ddim eta 0', D.ddimSample(eps, sch, xT, { steps: 100 })], ['ddim eta 1', D.ddimSample(eps, sch, xT, { steps: 200, eta: 1, r: D.rng(3) })]]) {
  const s = D.stats(out.x);
  near(s.mean[0], 0.3, 0.03, name + ' mean x'); near(s.mean[1], -0.1, 0.03, name + ' mean y'); near(s.std, 0.4, 0.02, name + ' std');
}

// 5. DDIM eta 0 is deterministic; DDPM with other noise is not
const re = D.predictor(ring), x0 = D.normals(400, D.rng(5));
assert.deepStrictEqual(D.ddimSample(re, sch, x0, { steps: 20 }).x, D.ddimSample(re, sch, x0, { steps: 20 }).x);
assert.notDeepStrictEqual(D.ddpmSample(re, sch, x0, { r: D.rng(1) }).x, D.ddpmSample(re, sch, x0, { r: D.rng(2) }).x);

// 6. More DDIM steps means less discretisation error, and frames bracket the path
const N = 600, noise = D.normals(2 * N, D.rng(7)), truth = D.sampleData(ring, N, D.rng(8)), err = (s) => D.slicedW2(D.ddimSample(re, sch, noise, { steps: s }).x, truth);
assert(err(5) > 1.5 * err(100), '5 steps should be clearly worse than 100');
const fr = D.ddimSample(re, sch, noise, { steps: 10, record: true }).frames;
assert.strictEqual(fr.length, 11); assert.strictEqual(fr[10].t, -1);

// 7. Guidance: w = 0 is the conditional model; larger w narrows the class
const cl = D.dataset('classes'), g = (w) => D.stats(D.ddimSample(D.predictor(cl, 0, w), sch, noise, { steps: 500 }).x);
near(g(0).std, 0.2, 0.02, 'w = 0 std'); assert(g(4).std < 0.75 * g(0).std); assert(g(4).mean[1] > g(0).mean[1] + 0.05, 'pushed away from the other classes');

// 8. Measured data, straight from results/eval_results.csv
const data = JSON.parse(fs.readFileSync(path.join(__dirname, '../data.json'), 'utf8'));
assert.deepStrictEqual(data.eval.map((r) => [r.nfe, r.fid]), [[10, 22.76], [20, 17.01], [50, 14.6], [100, 13.35], [1000, 8.31]]);
assert.strictEqual(data.loss_by_t.length, 30);
console.log('diffusion-sampling: all tests passed');
