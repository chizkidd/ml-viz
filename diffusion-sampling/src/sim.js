/* Diffusion sampling core: DDPM schedule, exact noise predictor for 2D Gaussian mixtures, DDPM / DDIM samplers, guidance.
   A port of process.py and sampler.py from chizkidd/ddpm-ddim. The trained UNet is replaced by the exact answer, so the only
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

  const api = { rng, normals, makeSchedule, dataset, only, sampleData, exactEps, predictor, ddimTimesteps, ddimSample, ddpmSample, slicedW2, stats };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DIFF = api;
})(typeof window !== 'undefined' ? window : globalThis);
