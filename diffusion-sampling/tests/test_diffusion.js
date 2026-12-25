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
// 9. SDE tab: reference values from score-sde's own process.py (run on NumPy) at t = 0.01, 0.3, 0.9 as [mean, std, drift factor, g, step a, step g],
//    and from scipy.integrate.solve_ivp RK45 at rtol = atol = 1e-5 on the ring: number of calls and end points before the last noise-free step
const REF = {subvp: {row: [[0.999002997338, 0.0019930113102, -0.1495, 0.034505551834, -0.0001495, 0.00109116135716], [0.629550000336, 0.603666797076, -3.035, 2.26197355268, -0.003035, 0.0715298843353], [0.0169964632617, 0.999711120237, -9.005, 4.24381885771, -0.009005, 0.134201335675]], nfev: 122, y: [0.044820029, -0.754707974, 0.737457967, 0.077990051, -0.518396426, 0.547279011, -0.779533726, -0.02376368, 0.406002733, 0.472698851]}, vp: {row: [[0.999002997338, 0.0446431552447, -0.1495, 0.54680892458, -0.000149511176796, 0.0172916164658], [0.629550000336, 0.776959971348, -3.035, 2.46373699895, -0.00303961964379, 0.0779102047231], [0.0169964632617, 0.999855549685, -9.005, 4.24381903478, -0.0090459142826, 0.134201341275]], nfev: 128, y: [0.045793479, -0.754809424, 0.737180055, 0.079695844, -0.518136124, 0.547647162, -0.780173431, -0.024280279, 0.403327977, 0.471430095]}, ve: {row: [[1.0, 0.01088904268, 0.0, 0.0449420570812, 0.0, 0.00141516176876], [1.0, 0.128733329355, 0.0, 0.531317656301, 0.0, 0.0167304409966], [1.0, 21.3340350322, 0.0, 88.0513970206, 0.0, 2.77261386865]], nfev: 122, y: [0.045713873, -0.754839366, 0.737247158, 0.079542119, -0.518186122, 0.54764389, -0.780158767, -0.024236892, 0.403537734, 0.471589074]}};
const start = Float64Array.from([.3, -1.2, 1.1, .4, -.7, .9, -1.5, -.2, .05, .1]);
for (const k of Object.keys(REF)) {
  const e = D.makeSDE(k), o = D.odeSample((x, t) => D.exactScore(ring, e, x, t), e, start, { frames: true });
  [0.01, 0.3, 0.9].forEach((t, i) => [e.mean(t), e.std(t), e.f(t), e.g(t), ...e.step(t, 1000)].forEach((v, j) => near(v, REF[k].row[i][j], 1e-9 * Math.max(1, Math.abs(v)), `${k} t=${t} #${j}`)));
  assert.strictEqual(o.nfe, REF[k].nfev + 1, k + ' solver calls'); o.frames.at(-2).x.forEach((v, i) => near(v, REF[k].y[i], 2e-8, k + ' ODE end point'));
  // the exact score agrees with the exact noise predictor of tab 1: score = -eps / std
  if (k === 'vp') { const t = 0.4, a = D.exactScore(ring, e, start, t), b = D.exactEps(ring, start, e.mean(t) ** 2); a.forEach((v, i) => near(v, -b[i] / e.std(t), 1e-9, 'score vs eps')); }
  // both samplers give Gaussian data back
  for (const [m, out] of [['random', D.sdeSample((x, t) => D.exactScore(gauss, e, x, t), e, xT, { steps: 500, r: D.rng(4) })], ['ode', D.odeSample((x, t) => D.exactScore(gauss, e, x, t), e, xT)]]) {
    const q = D.stats(out.x); near(q.mean[0], 0.3, 0.03, `${k} ${m} mean`); near(q.std, 0.4, 0.02, `${k} ${m} std`);
  }
}
// VP is the smooth version of the DDPM schedule; sub-VP shares its signal and never has more noise
const vp = D.makeSDE('vp'), sub = D.makeSDE('subvp');
for (let t = 0; t < 1000; t++) near(vp.mean((t + 1) / 1000), Math.sqrt(sch.abar[t]), 0.002, 'VP vs DDPM data multiplier');
for (let t = 0.01; t <= 1; t += 0.01) { assert.strictEqual(sub.mean(t), vp.mean(t)); assert(sub.std(t) < vp.std(t)); }
// claim on the page: with enough calls every kind of noise reaches the floor, for every shape; VP is far off at 10 random steps
for (const nm of ['spiral', 'ring', 'moons']) {
  const d = D.dataset(nm), tr = D.sampleData(d, N, D.rng(900)), avg3 = (f) => [1, 2, 3].reduce((t, s) => t + D.slicedW2(f(s), tr) / 3, 0), floor = avg3((s) => D.sampleData(d, N, D.rng(910 + s)));
  for (const k of Object.keys(REF)) {
    const e = D.makeSDE(k), sc = (x, t) => D.exactScore(d, e, x, t), z = (s) => D.normals(2 * N, D.rng(s)), em = (n) => avg3((s) => D.sdeSample(sc, e, z(s), { steps: n, r: D.rng(s + 50) }).x);
    assert(em(200) < floor + 0.02 && avg3((s) => D.odeSample(sc, e, z(s)).x) < floor + 0.02, `${nm} ${k} reaches the floor`);
    if (k === 'vp') assert(em(10) > 5 * floor);
  }
}
// measured: score-sde results
assert.deepStrictEqual([data.sde.fid, data.sde.is, data.sde.steps, data.sde.samples, data.sde.train.length], [7.39, 8.38, 1000, 10000, 200]);
near(data.sde.train_hours, 18.8, 0.05, 'hours'); near(data.sde.train[24][1], 0.068, 5e-4, 'loss 25'); near(data.sde.train[199][1], 0.063, 5e-4, 'loss 200');
assert(fs.statSync(path.join(__dirname, '../sde_progress.png')).size > 1e5);
console.log('diffusion-sampling: all tests passed');
