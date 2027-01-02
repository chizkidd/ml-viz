'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const payload = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'data.json'), 'utf8'));
const rows = payload.rows;

// 1. Row count, 1-based IDs, audio files, and alignment ambiguity
assert.strictEqual(rows.length, 21, 'expected 21 clip rows');
rows.forEach((r, idx) => {
  assert.strictEqual(r.id, idx + 1, `expected 1-based id ${idx + 1}, got ${r.id}`);
  assert.strictEqual(r.row_idx, idx);
  assert.strictEqual(r.clip_id, String(idx + 1).padStart(2, '0'));
  assert(typeof r.group === 'string' && r.group.length > 0);
  assert(fs.existsSync(path.join(__dirname, '..', r.audio)), `missing audio file ${r.audio}`);
});
assert.strictEqual(rows.find((r) => r.clip_id === '19').n_opt, 480, 'clip 19 should have 480 optimal alignments');
for (const cid of ['06', '07', '08', '09']) {
  assert.strictEqual(rows.find((r) => r.clip_id === cid).n_opt, 1, `clip ${cid} optimal alignment should be unique`);
}

// 2. Pinned canonical_results.csv CER / WER aggregates
const near = (a, b, eps = 1e-3, msg = '') => assert(Math.abs(a - b) < eps, `${msg}: ${a} != ${b}`);
const pooled = (sub, dk, nk) => sub.reduce((s, r) => s + r[dk], 0) / sub.reduce((s, r) => s + r[nk], 0);
const mean = (sub, dk, nk) => sub.reduce((s, r) => s + r[dk] / r[nk], 0) / sub.length;

near(pooled(rows, 'cer_strict_d', 'cer_strict_n'), 0.287, 1e-3, 'overall strict CER pooled');
near(mean(rows, 'cer_strict_d', 'cer_strict_n'), 0.305, 1e-3, 'overall strict CER mean');
near(pooled(rows, 'cer_base_d', 'cer_base_n'), 0.180, 1e-3, 'overall base_letters CER pooled');
near(pooled(rows, 'wer_strict_d', 'wer_strict_n'), 0.753, 1e-3, 'overall strict WER pooled');
near(mean(rows, 'cer_legacy_d', 'cer_legacy_n'), 0.365, 1e-3, 'overall legacy CER mean');

const pilot = rows.filter((r) => r.group === 'igbo_tonal_pilot');
assert.strictEqual(pilot.length, 4);
near(pooled(pilot, 'cer_strict_d', 'cer_strict_n'), 0.416, 1e-3, 'pilot strict CER pooled');
near(pooled(pilot, 'cer_tone_d', 'cer_tone_n'), 0.197, 1e-3, 'pilot tone_stripped CER pooled');
near(pooled(pilot, 'cer_base_d', 'cer_base_n'), 0.121, 1e-3, 'pilot base_letters CER pooled');

// 3. Verify built HTML + pure alignment & exact DP resampling math from template
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
assert(!html.includes('/*__ROWS__*/'), 'unreplaced /*__ROWS__*/ placeholder');
assert(!html.includes('Hallucination rate'), 'stale Hallucination rate wording in HTML');
assert(!html.includes('marks that were not spoken'), 'withdrawn C18 wording in HTML');
assert(!html.includes('.hl-tone .m-dot, .hl-tone .m-both { color: inherit'), 'dual-mark CSS filter bug returned');

// Extract exactResampleDist & alignRowDetailed and verify canonical 0/32 + support_size=169
const scriptMatch = html.match(/<script>\nconst ROWS =[\s\S]*?<\/script>/);
assert(scriptMatch, 'could not find inline script');
const fnChunk = scriptMatch[0]
  .replace(/<script>|<\/script>/g, '')
  .replace(/^seg\('sideGrpSeg'[\s\S]*?^buildClipList\(\);/m, '')
  .replace(/\ndrawClip\(\);[\s\S]*$/, '\nwindow.__ig.totFam = totFam; window.__ig.MET = MET;\n})();');

const sandbox = {
  window: { mlCharts: require('../../shared/charts.js') },
  document: { getElementById: () => ({ innerHTML: '', querySelectorAll: () => [], dataset: {} }) },
};
vm.runInNewContext(fnChunk, sandbox);
const ig = sandbox.window.__ig;

// Primary headline: igbo_tonal_pilot tone-only base-letter-aware = 0/32 (28 missing, 4 base_substituted, 0 base_deleted, 3 inserted)
const pilotRows = ig.ROWS.filter((r) => r.group === 'igbo_tonal_pilot');
const sumAl = pilotRows.reduce((acc, r) => {
  const a = ig.alignRowDetailed(r, 'tone', 'aware');
  for (const k of Object.keys(acc)) acc[k] += a[k];
  return acc;
}, { correct: 0, wrong: 0, missing: 0, base_substituted: 0, base_deleted: 0, inserted: 0, expected: 0, produced: 0 });
assert.deepStrictEqual(sumAl, { correct: 0, wrong: 0, missing: 28, base_substituted: 4, base_deleted: 0, inserted: 3, expected: 32, produced: 3 }, `pilot tone alignment mismatch: ${JSON.stringify(sumAl)}`);

// Exact DP resample distribution on 6 historical tonal clips: support_size === 169
const histTonal = ig.ROWS.filter((r) => r.cat === 'tonal_diacritics');
const dist = ig.exactResampleDist(histTonal.map((r) => Math.max(0, r.e - r.p)), histTonal.map((r) => r.e));
assert.strictEqual(dist.supportSize, 169, `expected support_size 169 on 6 historical tonal clips, got ${dist.supportSize}`);
const looPilot = ig.looRange(pilotRows, (sub) => { const t = ig.totFam(sub, 'all'); return t.D / t.E; });
near(looPilot[0], 0.75, 1e-3, 'pilot LOO min');
near(looPilot[1], 0.889, 1e-3, 'pilot LOO max');

// 4. Your own text: the page's scoring must give the numbers extract_data.py stored, on every clip
for (const r of ig.ROWS) {
  for (const [p, k] of [['strict', 'cer_strict'], ['tone', 'cer_tone'], ['base', 'cer_base']]) assert.deepStrictEqual([...ig.cerEdits(r.gt, r.out, p)], [r[k + '_d'], r[k + '_n']], `clip ${r.clip_id} ${p}`);
  assert.strictEqual(ig.countAlignments(ig.alUnits(r.gt), ig.alUnits(r.out)), r.n_opt, `clip ${r.clip_id} ambiguity`);
  for (const f of ['tone', 'dot', 'all']) {
    const own = ig.scoreOwn(r.gt, r.out, f).a, row = ig.alignRowDetailed(r, f, 'aware');
    for (const k of ['correct', 'wrong', 'missing', 'base_substituted', 'base_deleted', 'inserted', 'expected', 'produced']) assert.strictEqual(own[k], row[k], `clip ${r.clip_id} ${f} ${k}`);
  }
}
const vi = ig.scoreOwn(...ig.OWN_VI, 'any').a;   // iế->iê wrong, iệ->ie missing, ó kept, á missing
assert.deepStrictEqual([vi.expected, vi.correct, vi.wrong, vi.missing], [4, 1, 1, 2]);
assert.strictEqual(ig.scoreOwn(ig.OWN_VI[0], ig.OWN_VI[0].normalize('NFD'), 'any').a.correct, 4, 'Unicode form must not matter');
const none = ig.scoreOwn('', '', 'any'); assert.strictEqual(none.a.expected, 0); assert.strictEqual(none.pairs.length, 0);

// 4. Pitch from extract_pitch.py: every clip present, the decoding round-trips, and the study's own F0 figures come back
const PITCH = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'pitch.json'), 'utf8'));
const PABC = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
assert.deepStrictEqual(Object.keys(PITCH.clips).sort(), payload.rows.map((r) => r.clip_id).sort());
for (const [id, c] of Object.entries(PITCH.clips)) {
  assert.strictEqual(c.f0.length, 2 * c.frames);
  const v = []; for (let i = 0; i < c.f0.length; i += 2) if (c.f0[i] !== '.') v.push(PITCH.lo + PITCH.step * (64 * PABC.indexOf(c.f0[i]) + PABC.indexOf(c.f0[i + 1])));
  assert.strictEqual(v.length, c.voiced, `clip ${id} voiced frames`);
  const m = v.reduce((s, x) => s + x, 0) / v.length, sd = Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / v.length);
  assert(Math.abs(sd - c.sd_st) <= 0.011, `clip ${id}: decoded spread ${sd} vs ${c.sd_st}`);
  const dur = payload.rows.find((r) => r.clip_id === id).dur_s; assert(Math.abs(c.frames * PITCH.dt - dur) < 0.1, `clip ${id} length`);
}
// the public page's wording: clip 09 flatter than clip 08 (SD 1.59 vs 2.71 st, middle-90% span 5.6 vs 9.7), and not the flattest clip
assert.deepStrictEqual([PITCH.clips['09'].sd_st, PITCH.clips['08'].sd_st, PITCH.clips['09'].range_st, PITCH.clips['08'].range_st], [1.59, 2.71, 5.6, 9.7]);
assert(Object.values(PITCH.clips).filter((c) => c.sd_st <= 1.59).length >= 6, 'many other clips are as flat as clip 09');
assert(html.includes('1.59 vs 2.71'), 'the limits list quotes the same figures');
assert(!html.includes('/*__PITCH__*/'));
// the clip 08 note says its middle-90% span is the widest of all 21
assert.strictEqual(Object.keys(PITCH.clips).reduce((a, b) => (PITCH.clips[b].range_st > PITCH.clips[a].range_st ? b : a)), '08');

console.log('igbo-tone-loss tests: OK (0/32 headline + exact DP support=169 + LOO + 21 audio clips verified)');
