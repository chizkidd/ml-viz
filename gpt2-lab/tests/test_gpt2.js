const assert = require('assert'), fs = require('fs'), path = require('path');
const L = require('../src/sim.js'), D = require('../data.json');
const near = (a, b, t, m) => assert(Math.abs(a - b) <= t, `${m}: ${a} vs ${b}`);

// sizes: the exact counts of the four released GPT-2 models; the repo's script prints 123.7M without the position table
for (const [k, n] of [['small', 124439808], ['medium', 354823168], ['large', 774030080], ['xl', 1557611200]]) assert.strictEqual(L.params(L.SIZES[k].L, L.SIZES[k].d).total, n, k);
{ const p = L.params(12, 768); near((p.total - p.positions) / 1e6, 123.7, 0.05, 'without positions'); near(p.mlp / p.attention, 2, 0.01, 'feed-forward is twice attention'); near(L.params(12, 1536).attention / p.attention, 4, 0.01, 'width'); }

// the schedule matches every logged learning rate (kept to 4 digits)
D.train.forEach(([s, , r]) => near(L.lr(s) / r, 1, 1e-3, 'learning rate at step ' + s));

// chances: temperature 1 gives the counts back; low sharpens, high flattens; top-k keeps k; order of the input is kept
{ const c = [1, 5, 2], s = c.map(Math.log); L.chances(s, 1, 0).forEach((p, i) => near(p, c[i] / 8, 1e-12, 'counts'));
  const top = (t) => L.chances(s, t, 0)[1]; assert(top(0.3) > top(1) && top(1) > top(2)); near(L.chances(s, 1e6, 0)[0], 1 / 3, 1e-4, 'flat');
  assert.deepStrictEqual(L.chances(s, 1, 1), [0, 1, 0]); const k = L.chances(s, 1, 2); assert.strictEqual(k[0], 0); near(k[1], 5 / 7, 1e-12, 'top 2'); }

// counting: every word but the first n of each text is counted once, and never across texts
const texts = Object.values(D.stories);
for (const n of [1, 2, 3]) { const T = L.countNext(texts, n); let c = 0; T.forEach((m) => m.forEach((v) => { c += v; })); assert.strictEqual(c, texts.reduce((a, t) => a + L.words(t).length - n, 0)); }
assert(!L.countNext(['a b', 'c d'], 1).has('b'));

// generation: only pairs seen in the text, longer output keeps its beginning, top 1 ignores the seed, draws follow the chances
{ const T = L.countNext(texts, 1), st = ['Once', 'upon', 'a', 'time'], g = (n, s, k = 0) => L.generate(T, 1, st, n, 1, k, s), w = g(120, 3);
  for (let i = 4; i < w.length; i++) assert(T.get(w[i - 1]).has(w[i]));
  assert.deepStrictEqual(g(40, 3), w.slice(0, 40)); assert.deepStrictEqual(g(60, 1, 1), g(60, 2, 1)); assert.notDeepStrictEqual(g(60, 1), g(60, 2));
  const o = L.options(T, 'the', 1, 0), r = L.rng(7), N = 40000; let hit = 0; for (let i = 0; i < N; i++) hit += L.pick(o, r()) === o[0].word; near(hit / N, o[0].p, 0.01, 'draws'); near(o.reduce((a, x) => a + x.p, 0), 1, 1e-12, 'sum');
  const avg = (n) => { const Tn = L.countNext(texts, n); let a = 0; for (let s = 1; s <= 20; s++) a += L.longestCopied(L.generate(Tn, n, st, 60, 1, 0, s), texts); return a / 20; }; assert(avg(3) > avg(1) * 1.5, 'a longer look back copies more');
  for (const n of [2, 3]) { const m = [...L.countNext(texts, n).values()]; assert(m.filter((x) => x.size === 1).length / m.length > 0.5, 'most runs have one follower'); } }
assert.strictEqual(L.longestCopied(['x', 'b', 'c', 'y'], ['a b c d']), 2);

// measured claims on the page
const V = new Map(D.val); assert.strictEqual(D.val.length, 40); near(V.get(20000), 0.9915, 1e-9, 'final validation loss'); near(Math.exp(V.get(20000)), 2.70, 0.005, 'perplexity');
assert.strictEqual(D.tokens, 20000 * 64 * 1024); near(D.tokens / D.tok_s / 3600, 12.2, 0.1, 'hours'); assert(D.train[0][1] > Math.log(L.VOCAB) && D.train[0][1] < 11.2, 'starts at guessing');
for (let i = 1; i < D.val.length; i++) assert(D.val[i][1] <= D.val[i - 1][1], 'validation loss never rose');
assert.deepStrictEqual(Object.keys(D.stories), ['1000', '6000', '20000']);
for (const [n, t] of [[1000, 'hungry carrot'], [1000, 'lonely carrot'], [6000, 'Tom thought Sue would be sad if she was sad.'], [20000, 'The rope turned into a swing!']]) assert(D.stories[n].split('\n\n')[0].includes(t), t);

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
assert(!html.includes('/*__DATA__*/') && !html.includes('/*__SIM__*/'), 'unreplaced build placeholders');
console.log('gpt2-lab: all tests passed');
