// node shared/tests/test_charts.js
const assert = require('assert');
const el = () => ({ innerHTML: '', a: {}, setAttribute(k, v) { this.a[k] = v; } });
const C = require('../charts.js');
let n = 0;
const ok = (name, f) => { f(); n++; };
const nums = (s, re) => [...s.matchAll(re)].map((m) => +m[1]);

ok('fmt', () => { assert.equal(C.fmt(null), 'n/a'); assert.equal(C.fmt(1234.56), '1,234.6'); assert.equal(C.fmt(2, 3), '2'); });
ok('kpi', () => assert.equal(C.kpi('', 1, 'x'), '<div class="kpi "><div class="v">1</div><div class="l">x</div></div>'));
ok('niceTicks stay in range, evenly spaced', () => {
  for (const [lo, hi] of [[0, 1], [0, 7.3], [35, 100], [-3, 3], [0, 1e6], [0.2, 1.05]]) {
    const t = C.niceTicks(lo, hi);
    assert(t.length >= 3 && t.length <= 7, `${lo} ${hi}: ${t}`);
    assert(t[0] >= lo - 1e-9 && t[t.length - 1] <= hi + 1e-9);
    t.slice(2).forEach((v, i) => assert(Math.abs(v - 2 * t[i + 1] + t[i]) < 1e-6));
  }
  assert.deepEqual(C.niceTicks(0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepEqual(C.niceTicks(4, 4), [4]);                          // would otherwise never end
});
ok('logTicks', () => assert.deepEqual(C.logTicks(1, 100), [1, 2, 5, 10, 20, 50, 100]));
ok('scale', () => {
  const s = C.scale(0, 10, 100, 0); assert.equal(s(0), 100); assert.equal(s(5), 50);
  const l = C.scale(1, 100, 0, 200, true); assert(Math.abs(l(10) - 100) < 1e-9);
});
ok('lineChart puts points where the axes say', () => {
  const s = el(); C.lineChart(s, [{ name: 'a', color: 'red', pts: [[0, 0], [10, 5]] }], { w: 900, h: 340, xr: [0, 10], yr: [0, 10] });
  assert.equal(s.a.viewBox, '0 0 900 340');
  assert.deepEqual(nums(s.innerHTML, /circle cx="([\d.]+)"/g), [56, 782]);
  assert.deepEqual(nums(s.innerHTML, /cy="([\d.]+)"/g), [300, 163]);  // plot runs from y=300 up to y=26
  const t = el(); C.lineChart(t, [{ name: 'a', color: 'red', pts: [[0, 0], [10, 10]] }], { yr: [0, 10], top: 16 });
  assert.equal(nums(t.innerHTML, /cy="([\d.]+)"/g)[1], 16);
});
ok('lineChart keeps end labels apart', () => {
  const s = el(); C.lineChart(s, [1, 1.01, 1.02].map((v, i) => ({ name: 's' + i, color: 'red', nodots: true, pts: [[0, 0], [1, v]] })));
  const y = nums(s.innerHTML, /y="([\d.]+)" class="lbl-halo"/g).sort((a, b) => a - b);
  assert.equal(y.length, 3); assert(y[1] - y[0] >= 14 - 1e-9 && y[2] - y[1] >= 14 - 1e-9);
});
ok('lineChart skips zero and below on a log axis when it picks the range', () => {
  const s = el(); C.lineChart(s, [{ name: '', color: 'red', nodots: true, pts: [[1, 0.1], [2, 10]] }], { ylog: true }); assert(!/NaN|Infinity/.test(s.innerHTML));
});
ok('barChart heights are in proportion, and a missing value draws no label', () => {
  const s = el(); C.barChart(s, [{ label: 'g', bars: [{ v: 5, color: 'a' }, { v: 10, color: 'b' }, { v: null, color: 'c' }] }], { max: 10 });
  const h = nums(s.innerHTML, /height="([\d.]+)" rx/g); assert(Math.abs(h[1] - 2 * h[0]) < 1e-9); assert.equal(h[2], 0);
  assert.equal((s.innerHTML.match(/lbl-strong/g) || []).length, 2);
});
ok('seg', () => {
  const mk = (v, on) => ({ dataset: { v }, on, setAttribute(k, x) { this.on = x; } }), b = [mk('a', 'true'), mk('b', 'false')], got = [];
  global.document = { getElementById: () => ({ querySelectorAll: () => b }) };
  const s = C.seg('x', (v) => got.push(v)); b[1].onclick();
  assert.deepEqual([b[0].on, b[1].on, got.join()], ['false', 'true', 'b']);
  s.set('a'); assert.deepEqual([b[0].on, got.length], ['true', 1]);   // set does not call back
});
console.log(`shared charts: ${n} tests passed`);
