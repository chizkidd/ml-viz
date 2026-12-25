/* Unicode forms of marked letters, matching, scoring and folding.
   Pure functions, no DOM. Browser: window.TT. Node: module.exports. */
(function (root) {
  'use strict';
  const TONE = ['\u0300', '\u0301', '\u0304'], DOT = '\u0323';
  const NAMES = { '\u0300': 'grave (low tone)', '\u0301': 'acute (high tone)', '\u0304': 'macron (step)', '\u0323': 'dot below' };
  const nfc = (s) => s.normalize('NFC'), nfd = (s) => s.normalize('NFD');
  const hex = (c) => 'U+' + c.codePointAt(0).toString(16).toUpperCase().padStart(4, '0');
  const bytes = (s) => [...new TextEncoder().encode(s)];
  const isMark = (c) => /\p{M}/u.test(c);
  /* one entry per code point; a lone mark is shown on a dotted circle */
  const codes = (s) => [...s].map((c) => ({ c, show: isMark(c) ? '\u25CC' + c : c, hex: hex(c), mark: isMark(c), name: NAMES[c] || (isMark(c) ? 'mark' : ''), bytes: bytes(c).length }));

  /* every code point sequence that Unicode treats as the same letter: each order of the marks,
     with the leading marks either merged into one code point or left separate */
  function spellings(base, marks) {
    const orders = marks.length < 2 ? [marks] : [marks, [...marks].reverse()], target = nfc(base + marks.join('')), out = new Set();
    for (const o of orders) for (let k = 0; k <= o.length; k++) {
      const head = nfc(base + o.slice(0, k).join(''));
      if (k && [...head].length !== 1) continue;
      const s = head + o.slice(k).join('');
      if (nfc(s) === target) out.add(s);
    }
    return [target, ...[...out].filter((s) => s !== target).sort((a, b) => [...a].length - [...b].length || (a < b ? -1 : 1))];
  }
  /* remove tone marks and/or dots, leaving the letters */
  function fold(s, { tone = false, dot = false } = {}) {
    return nfc([...nfd(s)].filter((c) => !(tone && TONE.includes(c)) && !(dot && c === DOT)).join(''));
  }
  function edits(a, b) {
    a = [...a]; b = [...b];
    let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
    for (let i = 1; i <= a.length; i++) {
      const cur = [i];
      for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = cur;
    }
    return prev[b.length];
  }
  /* character error rate, counted in code points of the reference */
  const cer = (ref, hyp) => edits(ref, hyp) / [...ref].length;
  const words = (s) => s.match(/\p{L}[\p{L}\p{M}\p{N}_]*/gu) || [];
  const api = { nfc, nfd, hex, bytes, codes, spellings, fold, edits, cer, words, TONE, DOT };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.TT = api;
})(typeof window !== 'undefined' ? window : globalThis);
