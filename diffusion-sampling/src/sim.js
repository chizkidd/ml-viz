/* Diffusion sampling core: DDPM schedule, exact noise predictor for 2D Gaussian mixtures, DDPM / DDIM samplers, guidance.
   A port of process.py and sampler.py from chizkidd/ddpm-ddim, and of the same files from chizkidd/score-sde. The trained UNet is replaced by the exact answer, so the only
   error left is the sampler's own. Pure functions, no DOM. Browser: window.DIFF. Node: module.exports. */
(function (root) {
  'use strict';

  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function normals(n, r) {
    const o = new Float64Array(n);
    for (let i = 0; i < n; i += 2) {
      const m = Math.sqrt(-2 * Math.log(1 - r())), th = 2 * Math.PI * r();
      o[i] = m * Math.cos(th); if (i + 1 < n) o[i + 1] = m * Math.sin(th);
    }
    return o;
  }

  /* ---------- process.py: linear beta 1e-4 .. 0.02, T = 1000 ---------- */
  function makeSchedule(T = 1000, b0 = 1e-4, b1 = 0.02) {
    const beta = new Float64Array(T), abar = new Float64Array(T), prev = new Float64Array(T);
    let p = 1;
    for (let t = 0; t < T; t++) { beta[t] = b0 + (b1 - b0) * t / (T - 1); prev[t] = p; p *= 1 - beta[t]; abar[t] = p; }
    return { T, beta, abar, prev };
  }

  /* ---------- 2D data: isotropic Gaussian mixtures with one shared std ---------- */
  function dataset(name) {
    const mu = [], label = [];
    let s = 0.05;
    if (name === 'ring') {
      for (let k = 0; k < 8; k++) { mu.push([0.75 * Math.cos(k * Math.PI / 4), 0.75 * Math.sin(k * Math.PI / 4)]); label.push(k); }
    } else if (name === 'spiral') {
      s = 0.03;
      for (let k = 0; k < 30; k++) { const u = k / 29, a = 0.6 + u * 3.4 * Math.PI, r = 0.14 + 0.72 * u; mu.push([r * Math.cos(a), r * Math.sin(a)]); label.push(0); }
    } else if (name === 'moons') {
      for (let k = 0; k < 12; k++) { const a = Math.PI * k / 11; mu.push([0.5 * Math.cos(a) - 0.25, 0.5 * Math.sin(a) - 0.12]); label.push(0); }
      for (let k = 0; k < 12; k++) { const a = Math.PI * k / 11; mu.push([0.25 - 0.5 * Math.cos(a), 0.12 - 0.5 * Math.sin(a)]); label.push(1); }
    } else if (name === 'classes') {
      s = 0.2;
      for (let k = 0; k < 3; k++) { const a = Math.PI / 2 + k * 2 * Math.PI / 3; mu.push([0.34 * Math.cos(a), 0.34 * Math.sin(a)]); label.push(k); }
    } else throw new Error('unknown dataset ' + name);
    return { name, mu, s, label };
  }
  const only = (d, c) => ({ name: d.name, s: d.s, mu: d.mu.filter((_, i) => d.label[i] === c), label: d.label.filter((l) => l === c) });
  function sampleData(d, n, r) {
    const z = normals(2 * n, r), x = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) { const m = d.mu[Math.min(d.mu.length - 1, Math.floor(r() * d.mu.length))]; x[2 * i] = m[0] + d.s * z[2 * i]; x[2 * i + 1] = m[1] + d.s * z[2 * i + 1]; }
    return x;
  }

  /* exact E[eps | x_t]: x_t is a mixture of N(sqrt(abar) mu_k, v I) with v = abar s^2 + 1 - abar, and eps = -sqrt(1 - abar) * score */
  function exactEps(d, x, ab, out) {
    const K = d.mu.length, a = Math.sqrt(ab), v = ab * d.s * d.s + 1 - ab, c = Math.sqrt(1 - ab) / v, n = x.length / 2, lw = new Float64Array(K);
    out = out || new Float64Array(x.length);
    for (let i = 0; i < n; i++) {
      const X = x[2 * i], Y = x[2 * i + 1];
      let mx = -Infinity;
      for (let k = 0; k < K; k++) { const dx = X - a * d.mu[k][0], dy = Y - a * d.mu[k][1], l = -(dx * dx + dy * dy) / (2 * v); lw[k] = l; if (l > mx) mx = l; }
      let W = 0, sx = 0, sy = 0;
      for (let k = 0; k < K; k++) { const w = Math.exp(lw[k] - mx); W += w; sx += w * d.mu[k][0]; sy += w * d.mu[k][1]; }
      out[2 * i] = c * (X - a * sx / W); out[2 * i + 1] = c * (Y - a * sy / W);
    }
    return out;
  }
  /* sampler.py guided_eps: (1 + w) eps(x, c) - w eps(x) */
  function predictor(d, cls, w) {
    if (cls == null) return (x, ab) => exactEps(d, x, ab);
    const dc = only(d, cls);
    return (x, ab) => {
      const c = exactEps(dc, x, ab); if (!w) return c;
      const u = exactEps(d, x, ab); for (let i = 0; i < c.length; i++) c[i] = (1 + w) * c[i] - w * u[i];
      return c;
    };
  }

  /* sampler.py ddim_timesteps */
  function ddimTimesteps(S, T = 1000, discr = 'uniform') {
    if (!Number.isInteger(S) || S < 1 || S > T) throw new Error('steps must be an integer in [1, T]');
    const seq = [];
    for (let i = 0; i < S; i++) seq.push(Math.floor(discr === 'quad' ? Math.pow(S === 1 ? 0 : i * Math.sqrt(T * 0.8) / (S - 1), 2) : i * (T / S)));
    for (let i = 1; i < S; i++) if (seq[i] <= seq[i - 1]) seq[i] = seq[i - 1] + 1;
    return seq;
  }

  /* Eq. 12 of DDIM on a sub-sequence of steps. frames[j] = {t, x}: the state after j updates; t is the noise level it sits at (-1: data). */
  function ddimSample(eps, sch, xT, { steps = 50, eta = 0, discr = 'uniform', r = null, record = false } = {}) {
    const tau = ddimTimesteps(steps, sch.T, discr), n = xT.length;
    let x = Float64Array.from(xT);
    const frames = record ? [{ t: tau[steps - 1], x: Float64Array.from(x) }] : null;
    for (let k = steps - 1; k >= 0; k--) {
      const ab = sch.abar[tau[k]], abp = k > 0 ? sch.abar[tau[k - 1]] : 1, e = eps(x, ab);
      const sig = eta * Math.sqrt((1 - abp) / (1 - ab)) * Math.sqrt(1 - ab / abp), dir = Math.sqrt(Math.max(0, 1 - abp - sig * sig));
      const sa = Math.sqrt(ab), sb = Math.sqrt(1 - ab), sp = Math.sqrt(abp), z = eta > 0 && k > 0 ? normals(n, r) : null;
      for (let i = 0; i < n; i++) { const x0 = (x[i] - sb * e[i]) / sa; x[i] = sp * x0 + dir * e[i] + (z ? sig * z[i] : 0); }
      if (record) frames.push({ t: k > 0 ? tau[k - 1] : -1, x: Float64Array.from(x) });
    }
    return { x, frames, nfe: steps };
  }

  /* Algorithm 2 of DDPM, all T steps. variance 'large' is beta_t, 'small' the posterior variance. */
  function ddpmSample(eps, sch, xT, { variance = 'large', r, every = 0 } = {}) {
    const n = xT.length; let x = Float64Array.from(xT);
    const frames = every ? [{ t: sch.T - 1, x: Float64Array.from(x) }] : null;
    for (let t = sch.T - 1; t >= 0; t--) {
      const ab = sch.abar[t], abp = sch.prev[t], b = sch.beta[t], e = eps(x, ab);
      const c0 = b * Math.sqrt(abp) / (1 - ab), ct = (1 - abp) * Math.sqrt(1 - b) / (1 - ab), sa = Math.sqrt(ab), sb = Math.sqrt(1 - ab);
      const sig = t === 0 ? 0 : Math.sqrt(variance === 'large' ? b : b * (1 - abp) / (1 - ab)), z = t > 0 ? normals(n, r) : null;
      for (let i = 0; i < n; i++) { const x0 = (x[i] - sb * e[i]) / sa; x[i] = c0 * x0 + ct * x[i] + (z ? sig * z[i] : 0); }
      if (every && (t % every === 0)) frames.push({ t: t - 1, x: Float64Array.from(x) });
    }
    return { x, frames, nfe: sch.T };
  }

  /* ---------- process.py and sampler.py of chizkidd/score-sde: continuous time t in [0, 1] ----------
     mean(t), std(t): x_t = mean * x_0 + std * noise.  f(t): drift is f * x.  g(t): size of the random push.
     step(t, n): the repo's discretize(), as [drift factor, noise size], used for the last noise-free ODE step. */
  function makeSDE(kind) {
    const b = (t) => 0.1 + 19.9 * t, B = (t) => 0.1 * t + 9.95 * t * t;
    if (kind === 've') {
      const sig = (t) => 0.01 * Math.pow(5000, t), k = Math.sqrt(2 * Math.log(5000));
      return { kind, eps: 1e-5, prior: 50, mean: () => 1, std: sig, f: () => 0, g: (t) => sig(t) * k,
        step: (t, n) => [0, Math.sqrt(sig(t) ** 2 - (t > 1 / n ? sig(t - 1 / n) : 0) ** 2)] };
    }
    const base = { kind, eps: 1e-3, prior: 1, mean: (t) => Math.exp(-0.5 * B(t)), f: (t) => -0.5 * b(t) };
    if (kind === 'vp') return { ...base, std: (t) => Math.sqrt(1 - Math.exp(-B(t))), g: (t) => Math.sqrt(b(t)), step: (t, n) => [Math.sqrt(1 - b(t) / n) - 1, Math.sqrt(b(t) / n)] };
    if (kind !== 'subvp') throw new Error('unknown SDE ' + kind);
    const g = (t) => Math.sqrt(b(t) * (1 - Math.exp(-2 * B(t))));
    return { ...base, std: (t) => 1 - Math.exp(-B(t)), g, step: (t, n) => [-0.5 * b(t) / n, g(t) / Math.sqrt(n)] };
  }
  /* exact grad log p_t for the same mixtures; stands in for the trained network */
  function exactScore(d, sde, x, t) {
    const m = sde.mean(t), v = (m * d.s) ** 2 + sde.std(t) ** 2, K = d.mu.length, n = x.length / 2, out = new Float64Array(x.length), lw = new Float64Array(K);
    for (let i = 0; i < n; i++) {
      const X = x[2 * i], Y = x[2 * i + 1]; let top = -Infinity, W = 0, sx = 0, sy = 0;
      for (let k = 0; k < K; k++) { const l = -((X - m * d.mu[k][0]) ** 2 + (Y - m * d.mu[k][1]) ** 2) / (2 * v); lw[k] = l; if (l > top) top = l; }
      for (let k = 0; k < K; k++) { const w = Math.exp(lw[k] - top); W += w; sx += w * d.mu[k][0]; sy += w * d.mu[k][1]; }
      out[2 * i] = (m * sx / W - X) / v; out[2 * i + 1] = (m * sy / W - Y) / v;
    }
    return out;
  }
  /* the reverse SDE by Euler-Maruyama. x0 is standard normal noise, scaled to the prior here. Returns the last noise-free mean, as the repo does (without its clamp to [-1, 1]).
     The repo can also add a Langevin corrector; it is left out here. */
  function sdeSample(score, sde, x0, { steps = 1000, r, frames = 0 } = {}) {
    const n = x0.length; let x = Float64Array.from(x0, (v) => v * sde.prior), mean = x, nfe = 0;
    const out = frames ? [{ t: 1, x: Float64Array.from(x) }] : null, every = frames ? Math.max(1, Math.floor(steps / frames)) : 0;
    for (let i = 0; i < steps; i++) {
      const t = steps === 1 ? 1 : 1 + (sde.eps - 1) * i / (steps - 1);
      const s = score(x, t), z = normals(n, r), a = sde.f(t) / steps, g = sde.g(t) / Math.sqrt(steps); nfe++;
      mean = new Float64Array(n); const y = new Float64Array(n);
      for (let j = 0; j < n; j++) { mean[j] = x[j] - a * x[j] + g * g * s[j]; y[j] = mean[j] + g * z[j]; }
      x = y;
      if (frames && ((i + 1) % every === 0 || i === steps - 1)) out.push({ t: i === steps - 1 ? 0 : 1 + (sde.eps - 1) * (i + 1) / (steps - 1), x: i === steps - 1 ? mean : x });
    }
    return { x: mean, frames: out, nfe };
  }
  /* the probability-flow ODE, solved with SciPy's RK45 rules (Dormand-Prince pair, error norm over all points together), then the
     repo's one noise-free step at t = eps. nfe counts every predictor call, including that last one. */
  const DP_C = [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1], DP_B = [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84];
  const DP_A = [[], [1 / 5], [3 / 40, 9 / 40], [44 / 45, -56 / 15, 32 / 9], [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729], [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656]];
  const DP_E = [-71 / 57600, 0, 71 / 16695, -71 / 1920, 17253 / 339200, -22 / 525, 1 / 40];
  function odeSample(score, sde, x0, { tol = 1e-5, frames = false } = {}) {
    const n = x0.length, end = sde.eps; let nfe = 0, t = 1, y = Float64Array.from(x0, (v) => v * sde.prior);
    const fn = (q, x) => { nfe++; const s = score(x, q), a = sde.f(q), b = 0.5 * sde.g(q) ** 2; return x.map((v, j) => a * v - b * s[j]); };
    const rms = (f) => { let s = 0; for (let j = 0; j < n; j++) s += f(j) ** 2; return Math.sqrt(s / n); };
    const out = frames ? [{ t: 1, x: y }] : null, span = 1 - end;
    let k0 = fn(t, y), h;
    { const sc = y.map((v) => tol + Math.abs(v) * tol), d0 = rms((j) => y[j] / sc[j]), d1 = rms((j) => k0[j] / sc[j]);
      const h0 = Math.min(d0 < 1e-5 || d1 < 1e-5 ? 1e-6 : 0.01 * d0 / d1, span), k1 = fn(t - h0, y.map((v, j) => v - h0 * k0[j])), d2 = rms((j) => (k1[j] - k0[j]) / sc[j]) / h0;
      h = Math.min(100 * h0, d1 <= 1e-15 && d2 <= 1e-15 ? Math.max(1e-6, h0 * 1e-3) : Math.pow(0.01 / Math.max(d1, d2), 1 / 5), span); }
    while (t > end) {
      let rejected = false;
      for (;;) {
        const t1 = Math.max(end, t - h), H = t1 - t, k = [k0];
        for (let s = 1; s < 6; s++) k.push(fn(t + DP_C[s] * H, y.map((v, j) => { let q = 0; for (let u = 0; u < s; u++) q += DP_A[s][u] * k[u][j]; return v + H * q; })));
        const y1 = y.map((v, j) => { let q = 0; for (let u = 0; u < 6; u++) q += DP_B[u] * k[u][j]; return v + H * q; });
        k.push(fn(t1, y1));
        const err = rms((j) => { let q = 0; for (let u = 0; u < 7; u++) q += DP_E[u] * k[u][j]; return q * H / (tol + Math.max(Math.abs(y[j]), Math.abs(y1[j])) * tol); });
        if (err < 1) { let c = err === 0 ? 10 : Math.min(10, 0.9 * Math.pow(err, -1 / 5)); if (rejected) c = Math.min(1, c); h = Math.abs(H) * c; t = t1; y = y1; k0 = k[6]; break; }
        h = Math.abs(H) * Math.max(0.2, 0.9 * Math.pow(err, -1 / 5)); rejected = true;
      }
      if (frames) out.push({ t, x: y });
    }
    const s = score(y, end), [a, g] = sde.step(end, 1000); nfe++;
    const x = y.map((v, j) => v - a * v + g * g * s[j]);
    if (frames) out.push({ t: 0, x });
    return { x, frames: out, nfe };
  }

  /* sliced 2-Wasserstein distance between two equal-size point sets */
  function slicedW2(a, b, dirs = 32) {
    const n = a.length / 2; let tot = 0;
    for (let j = 0; j < dirs; j++) {
      const c = Math.cos(Math.PI * j / dirs), s = Math.sin(Math.PI * j / dirs), pa = new Float64Array(n), pb = new Float64Array(n);
      for (let i = 0; i < n; i++) { pa[i] = c * a[2 * i] + s * a[2 * i + 1]; pb[i] = c * b[2 * i] + s * b[2 * i + 1]; }
      pa.sort(); pb.sort();
      for (let i = 0; i < n; i++) tot += (pa[i] - pb[i]) ** 2 / n;
    }
    return Math.sqrt(tot / dirs);
  }
  function stats(x) {
    const n = x.length / 2; let mx = 0, my = 0, v = 0;
    for (let i = 0; i < n; i++) { mx += x[2 * i] / n; my += x[2 * i + 1] / n; }
    for (let i = 0; i < n; i++) v += ((x[2 * i] - mx) ** 2 + (x[2 * i + 1] - my) ** 2) / (2 * n);
    return { mean: [mx, my], std: Math.sqrt(v) };
  }

  const api = { rng, normals, makeSchedule, dataset, only, sampleData, exactEps, predictor, ddimTimesteps, ddimSample, ddpmSample, makeSDE, exactScore, sdeSample, odeSample, slicedW2, stats };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DIFF = api;
})(typeof window !== 'undefined' ? window : globalThis);
