/* ml-viz shared chart and control helpers, used by every explainer.
   Charts are plain SVG strings written into an <svg class="chart">. Colours are theme variables such as 'var(--c-b)'.

   lineChart(svg, [{ name, color, pts: [[x, y], ...], dash, width, nodots }], options)
   barChart(svg, [{ label, bars: [{ name, v, color }] }], options)
   Both take `top`, the space above the plot. The default leaves room for the axis title.
   seg(id, onPick)                         wire a button row already in the page
   seg(id, values, current, onPick, label) build the row first; both return { set(value) } to change it without onPick */
(function (root) {
  'use strict';
  const fmt = (x, d = 1) => (x == null ? 'n/a' : Number(x).toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: 0 }));
  const kpi = (cls, v, l) => `<div class="kpi ${cls || ''}"><div class="v">${v}</div><div class="l">${l}</div></div>`;

  function seg(id, values, current, onPick, label) {
    const el = document.getElementById(id);
    if (typeof values === 'function') onPick = values;
    else el.innerHTML = values.map((v) => `<button type="button" data-v="${v}" aria-pressed="${String(v) === String(current)}">${label ? label(v) : v}</button>`).join('');
    const buttons = [...el.querySelectorAll('button')], set = (v) => buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === String(v))));
    buttons.forEach((b) => { b.onclick = () => { set(b.dataset.v); onPick(b.dataset.v); }; });
    return { set };
  }

  function niceTicks(lo, hi, n = 5) {
    if (hi <= lo) return [lo];
    const span = hi - lo, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n + 1) || mag * 10;
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out;
  }

  function logTicks(lo, hi) {
    const out = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
      for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
    return out;
  }

  function scale(lo, hi, a, b, log) {
    if (log) { const l0 = Math.log(lo), l1 = Math.log(hi); return (v) => a + (Math.log(v) - l0) / (l1 - l0) * (b - a); }
    return (v) => a + (v - lo) / (hi - lo) * (b - a);
  }

  function barChart(svg, groups, { w = 520, h = 230, fmtV = (v) => fmt(v, 0), yTitle = '', max, top = 26 } = {}) {
    const m = { l: 44, r: 10, t: top, b: 34 }, vals = groups.flatMap((g) => g.bars.map((b) => b.v || 0));
    const hi = max || Math.max(...vals) * 1.12, y = scale(0, hi, h - m.b, m.t, false), ticks = niceTicks(0, hi, 4);
    const gw = (w - m.l - m.r) / groups.length, nb = groups[0].bars.length, bw = Math.min(34, (gw - 12) / nb);
    let body = '';
    ticks.forEach((t) => { body += `<line class="grid-l" x1="${m.l}" x2="${w - m.r}" y1="${y(t)}" y2="${y(t)}"/><text x="${m.l - 6}" y="${y(t) + 4}" text-anchor="end">${fmt(t, t < 10 ? 1 : 0)}</text>`; });
    groups.forEach((g, i) => {
      const cx = m.l + gw * (i + .5), x0 = cx - bw * nb / 2;
      g.bars.forEach((b, j) => {
        const bx = x0 + j * bw, bh = Math.max(0, y(0) - y(b.v || 0));
        body += `<rect x="${bx + 1}" y="${y(b.v || 0)}" width="${bw - 2}" height="${bh}" rx="3" fill="${b.color}"><title>${g.label} ${b.name || ''}: ${fmtV(b.v)}</title></rect>`;
        if (b.v != null) body += `<text x="${bx + bw / 2}" y="${Math.max(m.t + 2, y(b.v) - 4)}" text-anchor="middle" class="lbl-strong lbl-halo" style="font-size:var(--t-xs)">${fmtV(b.v)}</text>`;
      });
      body += `<text x="${cx}" y="${h - 14}" text-anchor="middle">${g.label}</text>`;
    });
    if (yTitle) body += `<text x="4" y="10">${yTitle}</text>`;
    svg.innerHTML = body; svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  }

  function lineChart(svg, series, { w = 900, h = 340, xlog = false, ylog = false, xticks, yfmt = (v) => fmt(v, 0), xfmt = (v) => fmt(v, 0), xTitle = '', yTitle = '', extra = '', overlay = '', xr, yr, endLabels = true, top = 26 } = {}) {
    const m = { l: 56, r: 118, t: top, b: 40 }, all = series.flatMap((s) => s.pts);
    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]).filter((v) => v > 0 || !ylog);
    const x0 = xr ? xr[0] : Math.min(...xs), x1 = xr ? xr[1] : Math.max(...xs);
    const y0 = yr ? yr[0] : (ylog ? Math.min(...ys) / 1.5 : 0), y1 = yr ? yr[1] : Math.max(...ys) * (ylog ? 1.6 : 1.1);
    const sx = scale(x0, x1, m.l, w - m.r, xlog), sy = scale(y0, y1, h - m.b, m.t, ylog);
    let b = '';
    (ylog ? logTicks(y0, y1) : niceTicks(y0, y1, 5)).forEach((t) => { b += `<line class="grid-l" x1="${m.l}" x2="${w - m.r}" y1="${sy(t)}" y2="${sy(t)}"/><text x="${m.l - 6}" y="${sy(t) + 4}" text-anchor="end">${yfmt(t)}</text>`; });
    (xticks || niceTicks(x0, x1, 6)).forEach((t) => { b += `<line class="axis" x1="${sx(t)}" x2="${sx(t)}" y1="${h - m.b}" y2="${h - m.b + 4}"/><text x="${sx(t)}" y="${h - m.b + 17}" text-anchor="middle">${xfmt(t)}</text>`; });
    b += `<line class="axis" x1="${m.l}" x2="${w - m.r}" y1="${h - m.b}" y2="${h - m.b}"/>`;
    if (xTitle) b += `<text x="${(m.l + w - m.r) / 2}" y="${h - 4}" text-anchor="middle">${xTitle}</text>`;
    if (yTitle) b += `<text x="4" y="11">${yTitle}</text>`;
    b += extra ? extra({ sx, sy, m, w, h }) : '';
    series.forEach((s) => {
      const d = s.pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');
      b += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.4}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} stroke-linejoin="round" stroke-linecap="round"/>`;
      if (!s.nodots) s.pts.forEach((p) => { b += `<circle cx="${sx(p[0])}" cy="${sy(p[1])}" r="3.6" fill="${s.color}"><title>${s.name}: x=${xfmt(p[0])}, y=${yfmt(p[1])}</title></circle>`; });
    });
    b += overlay ? overlay({ sx, sy, m, w, h }) : '';
    const ends = series.filter((s) => endLabels && s.name && s.pts.length).map((s) => { const l = s.pts[s.pts.length - 1]; return { s, x: sx(l[0]) + 8, y: sy(l[1]) + 4 }; }).sort((a, c) => a.y - c.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    ends.forEach((e) => { b += `<text x="${e.x}" y="${e.y}" class="lbl-halo" style="fill:${e.s.color};font-weight:600">${e.s.name}</text>`; });
    svg.innerHTML = b; svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  }

  const api = { fmt, kpi, seg, niceTicks, logTicks, scale, barChart, lineChart };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.mlCharts = api;
})(typeof window !== 'undefined' ? window : globalThis);
