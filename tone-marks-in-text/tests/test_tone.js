const assert = require('assert');
const T = require('../src/sim.js'), D = require('../data.json');

// spellings: all different, all the same letter, NFC first, NFD among them
for (const b of 'aeiounmOIU') for (const m of [[], ['\u0323'], ['\u0301'], ['\u0323', '\u0301'], ['\u0323', '\u0300'], ['\u0323', '\u0304']]) {
  const s = T.spellings(b, m), n = T.nfc(b + m.join(''));
  assert.strictEqual(s[0], n); assert.strictEqual(new Set(s).size, s.length);
  s.forEach((x) => assert.strictEqual(T.nfc(x), n));
  assert(s.includes(T.nfd(n)), 'NFD form listed');
}
assert.strictEqual(T.spellings('o', ['\u0323', '\u0301']).length, 4);
assert.strictEqual([...T.nfc('o\u0323\u0301')].length, 2);           // no single code point for o + dot + acute
assert.strictEqual([...T.nfc('o\u0301')].length, 1);
assert.deepStrictEqual(T.codes('\u1ECD\u0301').map((c) => c.hex), ['U+1ECD', 'U+0301']);
assert.strictEqual(T.bytes('\u1ECD\u0301').length, 5);

// folding: tone only keeps the dots; order and form of the input do not matter
assert.strictEqual(T.fold('\u1ECD\u0301k\u00E8', { tone: true }), '\u1ECDke');
assert.strictEqual(T.fold('o\u0301\u0323k\u00E8', { tone: true, dot: true }), 'oke');
assert.strictEqual(T.fold('caf\u00E9 \u00F1', { dot: true }), 'caf\u00E9 \u00F1');

// scoring
assert.strictEqual(T.edits('kitten', 'sitting'), 3);
for (const c of D.clips) {
  assert.strictEqual(T.cer(c.text, T.nfc(T.nfd(c.text))), 0);
  if (T.nfd(c.text) !== c.text) assert(T.cer(c.text, T.nfd(c.text)) > 0);
}

// data: shapes, and pieces that spell the sentence they came from
assert.deepStrictEqual(Object.values(D.corpus).map((c) => c.lines), [1012, 1012, 1012]);
assert.strictEqual(D.corpus.eng.not_nfc, 0);
const forms = { nfc: T.nfc, nfd: T.nfd, notone: (s) => T.fold(s, { tone: true }), none: (s) => T.fold(s, { tone: true, dot: true }) };
const LOSSLESS = ['GPT-2', 'GPT-4', 'GPT-4o'];
for (const t of D.tokenizers) {
  for (const l of ['ibo', 'yor']) for (const f in forms) { const r = t[l][f]; assert(r.tokens > 0 && r.kept <= r.marks && r.unknown <= r.tokens); }
  assert.strictEqual(t.ibo.none.marks, 0);
  for (const id of D.examples) for (const f in forms) {
    if (!LOSSLESS.includes(t.name)) continue;
    const raw = t.pieces[id][f].flatMap((p) => (typeof p === 'string' ? T.bytes(p) : p.b.split(' ').map((h) => parseInt(h, 16))));
    assert.strictEqual(new TextDecoder().decode(Uint8Array.from(raw)), forms[f](D.clips.find((c) => c.id === id).text), `${t.name} ${id} ${f}`);
  }
}
// claims made in the page text
const tk = (n) => D.tokenizers.find((t) => t.name === n), kept = (n, l, f) => tk(n)[l][f].kept / tk(n)[l][f].marks;
assert(kept('mBERT cased', 'ibo', 'nfc') > 0.95 && kept('mBERT cased', 'ibo', 'nfd') < 0.05);
assert(kept('mBERT uncased', 'ibo', 'nfc') === 0 && kept('mBERT uncased', 'yor', 'nfd') === 0);
for (const n of ['GPT-2', 'GPT-4', 'GPT-4o', 'Qwen2.5']) for (const l of ['ibo', 'yor']) for (const f of ['nfc', 'nfd']) assert.strictEqual(kept(n, l, f), 1);
assert.strictEqual(tk('Qwen2.5').ibo.nfc.tokens, tk('Qwen2.5').ibo.nfd.tokens);
// XLM-R and NLLB lose tone marks only in the fast tokenizer, not in the SentencePiece file they were released with
for (const n of ['XLM-R', 'NLLB-200']) { assert(kept(n, 'yor', 'nfd') < 0.9); const o = tk(n).original.yor; assert(o.nfd.kept / o.nfd.marks > 0.99); assert.strictEqual(o.nfc.tokens, o.nfd.tokens); }
console.log('tone-marks-in-text tests: OK');
