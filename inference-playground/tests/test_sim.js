'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const sim = require('../src/sim.js');

const data = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'data.json'), 'utf8'));

// 1. Simulator determinism and invariants
const t1 = sim.makeTrace({ n: 64, rate: 4, pLong: 0.25, seed: 7 });
const t2 = sim.makeTrace({ n: 64, rate: 4, pLong: 0.25, seed: 7 });
assert.deepStrictEqual(t1, t2, 'makeTrace must be deterministic for fixed seed');

const s = sim.simStatic(t1, 8);
const c = sim.simContinuous(t1, 8);
assert(c.goodput > s.goodput * 1.2, `expected continuous (${c.goodput}) to beat static (${s.goodput})`);
assert(c.latP50 < s.latP50, 'expected continuous median latency below static');
for (const r of [s, c]) {
  assert(r.makespan > 0 && Number.isFinite(r.goodput));
  for (const it of r.items) {
    assert(it.start >= it.arrival - 1e-9, 'start before arrival');
    assert(it.decodeStart >= it.start - 1e-9, 'decode before prefill');
    assert(it.done >= it.decodeStart - 1e-9, 'done before decode');
    assert(it.hold >= it.done - 1e-9, 'hold before done');
  }
}

// 2. Prefill budget & KV memory cap invariants (Medium #9)
const burst = sim.makeTrace({ n: 64, rate: 8, pLong: 0.25, seed: 3 });
const cUnlim = sim.simContinuous(burst, 16);
const cPf1 = sim.simContinuous(burst, 16, { maxPrefills: 1 });
assert(cPf1.maxItlMs <= cUnlim.maxItlMs, `prefill budget=1 maxItlMs (${cPf1.maxItlMs}) should not exceed unlimited (${cUnlim.maxItlMs})`);

const cContig = sim.simContinuous(burst, 16, { kvSlots: 4, paged: false });
const cPaged = sim.simContinuous(burst, 16, { kvSlots: 4, paged: true });
assert(cContig.kvBlockedSteps > 0, '4-slot contiguous KV cap should block admissions at B=16');
assert(cPaged.goodput > cContig.goodput, `paged KV cap (${cPaged.goodput}) should deliver higher goodput than contiguous (${cContig.goodput})`);

// 3. Calibration sanity on closed-loop runs
for (const B of [4, 8, 16, 32]) {
  const tr = sim.makeTrace({ n: 64, closed: true, seed: 1 });
  const sm = sim.simStatic(tr, B);
  const cm = sim.simContinuous(tr, B);
  assert(cm.goodput / sm.goodput > 1.5, `B=${B}: expected continuous speedup > 1.5x`);
}

// 4. data.json completeness checks (including Stages 12 to 18)
for (const key of [
  'roofline', 'kv_crossover', 'batch_scaling', 'closed', 'load', 'prefill_budget',
  'mem', 'kv_breakdown', 'block_size', 'block_size_ref', 'vllm_load',
  's12_modes', 's13_http', 's13_ablation', 's14_http', 's14_ablation', 's15_http', 's15_ablation',
  'chunk', 'prefix', 'prefix_pool', 'lazy_pool', 'same_session',
  'latency', 'capacity', 'slo',
]) {
  assert(data[key] != null, `missing data.json key: ${key}`);
}
assert.strictEqual(data.roofline.context_len, 192);
assert(data.s13_http.find((r) => r.size === '1.5B' && r.rate === 8).tpot_p50_ms < 70);
assert(data.s14_http.find((r) => r.size === '1.5B' && r.rate === 8).tpot_p50_ms < 50);
assert(data.s12_modes.find((r) => r.size === '1.5B' && r.mode === 'graph').tpot_vs_eager > 2.0);

// 5. Stages 15 to 18: every setting the page can pick exists, and what its text says holds for each one
const one = (rows, want) => {
  const hit = rows.filter((r) => Object.keys(want).every((k) => r[k] === want[k]));
  assert.strictEqual(hit.length, 1, `expected one row for ${JSON.stringify(want)}, got ${hit.length}`);
  for (const [k, v] of Object.entries(hit[0])) assert(v !== undefined && (v !== null || k === 'chunk_size'), `${k} is empty for ${JSON.stringify(want)}`);
  return hit[0];
};
for (const size of ['0.5B', '1.5B']) {
  for (const rate of [1, 2, 4, 8]) assert(one(data.s15_http, { size, rate }).tpot_p50_ms < one(data.s14_http, { size, rate }).tpot_p50_ms);
  for (const variant of ['B0', 'S14', 'F1', 'F2', 'F3', 'F4']) one(data.s15_ablation, { size, variant });
  for (const rate of [0.5, 1, 2, 3]) {
    const [whole] = [null, 512, 256, 128, 64].map((chunk_size) => one(data.chunk, { size, rate, chunk_size }));
    const c = one(data.chunk, { size, rate, chunk_size: size === '1.5B' ? 256 : 512 });
    assert(c.stall_max_ms < whole.stall_max_ms && c.ttft_p50_s > whole.ttft_p50_s && c.slo_attainment === 1, `chunk note, ${size} at ${rate}`);
  }
  for (const rate of [1, 2, 4]) {
    const [a, b, c] = ['P0', 'P1', 'P2'].map((variant) => one(data.prefix, { size, rate, variant }));
    assert(b.ttft_p50_s < a.ttft_p50_s && c.stall_max_ms < b.stall_max_ms, `prefix note, ${size} at ${rate}`);
  }
  for (const num_blocks of [96, 160, 256]) {
    const [a, b] = ['E0', 'E1'].map((variant) => one(data.lazy_pool.early, { size, num_blocks, variant }));
    assert(b.goodput_tok_s > a.goodput_tok_s && b.batch_max > a.batch_max, `lazy note, ${size} at ${num_blocks}`);
  }
}
for (const num_blocks of [192, 256, 384, 512]) assert(one(data.prefix_pool, { num_blocks, variant: 'P1' }).goodput_tok_s > one(data.prefix_pool, { num_blocks, variant: 'P0' }).goodput_tok_s);
for (const num_blocks of [96, 128, 160, 224, 320]) for (const variant of ['E0', 'E1']) one(data.lazy_pool.full, { size: '1.5B', num_blocks, variant });
for (const [k, n] of [['chunk', 4], ['prefix', 4], ['lazy', 3]]) assert.strictEqual(data.same_session[k].length, n);

// 6. Every bar of the ablation chart is explained, and its closing sentence holds for the numbers shown
for (const size of ['0.5B', '1.5B']) {
  const ms = {};
  for (const [stage, A] of Object.entries(sim.ABLATIONS)) {
    const rows = data[stage + '_ablation'].filter((r) => r.size === size), t = (ms[stage] = {});
    for (const r of rows) {
      assert(A.bars(size)[r.variant], `${stage} ${r.variant} has no explanation`);
      assert(!(r.variant in t), `${stage} ${r.variant} appears twice`);
      t[r.variant] = r.tpot_p50_ms;
    }
    assert(A.base in t, `${stage} has no starting point for ${size}`);
    A.note((k) => { assert(k in t, `${stage} note names ${k}, which is not shown for ${size}`); return String(t[k]); }, size);
  }
  const { s13: a, s14: b, s15: c } = ms, min = (t) => Object.keys(t).reduce((x, k) => (t[k] < t[x] ? k : x)), near = (x, y, tol) => Math.abs(x / y - 1) < tol;
  assert.strictEqual(min(a), 'V6');
  assert.strictEqual(min(c), 'F4');
  assert(a.V3 < 0.6 * a.V1 && b.B0 > 2 * b.K0 && c.B0 > 3 * c.S14 && c.F1 < c.S14);
  if (size === '0.5B') {
    assert(!('V4' in a) && !('V5' in a) && !('K4' in b));
    assert(near(a.V0, a.V2, 0.05) && Math.max(b.K1, b.K2, b.K3) - Math.min(b.K1, b.K2, b.K3) < 1 && near(c.F3, c.F4, 0.03));
  } else {
    assert(a.V3 < a.V4 && a.V3 < a.V5 && near(a.V5, a.V0, 0.03));
    assert.strictEqual(min(b), 'K4');
    assert(b.K1 < b.K0 && near(c.F1, c.F3, 0.03) && near(c.F1, c.F2, 0.03));
  }
}

// 7. Scheduler lab: the simulator finishes, never overfills the pool, is repeatable, and each change moves the way the stages measured
{
  const run = (kind, rate, o, seed = 1) => sim.simSched(sim.makeSchedTrace(kind, rate, seed), { blocks: sim.SCHED_TRAFFIC[kind].blocks, slo: sim.SCHED_TRAFFIC[kind].slo, ...o });
  const mean = (kind, rate, o, k) => [1, 2, 3, 4, 5].reduce((a, sd) => a + run(kind, rate, o, sd)[k], 0) / 5;
  assert.deepStrictEqual(run('long', 3, { chunk: 256 }).gaps, run('long', 3, { chunk: 256 }).gaps, 'simSched must be repeatable');
  for (const kind of ['long', 'shared', 'pool']) for (const o of [{}, { chunk: 256 }, { prefix: true }, { lazy: true }, { chunk: 64, prefix: true, lazy: true }]) for (const blocks of [96, 160, 1024]) {
    const r = run(kind, 3, { ...o, blocks });
    assert(r.mem.every((m) => m.written + m.reserved + m.cached <= blocks), `${kind} ${JSON.stringify(o)} ${blocks}: pool overfilled`);
    if (kind !== 'long' || blocks >= 160) assert(r.done && !r.rejected, `${kind} ${JSON.stringify(o)} ${blocks}: not every request finished`);
    else assert(r.rejected > 0, 'long prompts that cannot fit in 96 blocks must be turned away, not hang');
  }
  const m = (rows, want) => rows.find((r) => Object.keys(want).every((k) => r[k] === want[k]));
  // Stage 16: pieces cut the tail pause and delay the first token; the simulator lands near the measurements it was read from
  const whole = mean('long', 3, {}, 'stallP99'), c256 = mean('long', 3, { chunk: 256 }, 'stallP99');
  assert(c256 < whole / 3 && mean('long', 3, { chunk: 256 }, 'ttftP50') > mean('long', 3, {}, 'ttftP50'));
  for (const [c, got] of [[null, whole], [256, c256]]) { const x = m(data.chunk, { size: '1.5B', rate: 3, chunk_size: c }).stall_p99_ms; assert(Math.abs(got / x - 1) < 0.2, `Stage 16 pause ${c}: ${got} vs ${x}`); }
  // Stage 17: a cached opening cuts the first token to under a tenth, as measured
  const p0 = mean('shared', 4, {}, 'ttftP50'), p1 = mean('shared', 4, { prefix: true }, 'ttftP50');
  assert(p1 < p0 / 10 && m(data.prefix, { size: '1.5B', rate: 4, variant: 'P1' }).ttft_p50_s < m(data.prefix, { size: '1.5B', rate: 4, variant: 'P0' }).ttft_p50_s / 10);
  // Stage 18: in a 128-block pool, taking blocks as needed more than triples goodput and pauses some replies, as measured
  const e0 = mean('pool', 1.5, {}, 'goodput'), e1 = mean('pool', 1.5, { lazy: true }, 'goodput'), me = (v) => m(data.lazy_pool.full, { num_blocks: 128, variant: v });
  assert(e1 > 3 * e0 && me('E1').goodput_tok_s > 3 * me('E0').goodput_tok_s && mean('pool', 1.5, { lazy: true }, 'preempt') > 0 && me('E1').preemptions > 0);
}

// 8. Built HTML sanity checks
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
assert(!html.includes('/*__DATA__*/') && !html.includes('/*__SIM__*/'), 'unreplaced build placeholders');
assert(!html.includes('chizkidd/minivllm'), 'stale chizkidd/minivllm repo reference in built HTML');

console.log('inference-playground tests: OK');
