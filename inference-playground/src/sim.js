// Pure simulation code. No DOM. Inlined into index.html by build.py and also unit-checked in node.
// Constants are calibrated to the T4 measurements in chizkidd/mini-vllm (stage 3 and stage 4).

const CAL = {
  // Fitted by grid search (see CALIBRATION in the page) so that simulated goodput for static and continuous batching
  // matches the stage 4 closed-loop and open-loop runs (RMS log error about 9%). The stage 3 microbenchmark
  // (128-token prompts) has a flatter step time, 24 ms at B=1 to 25 ms at B=64; the mixed workload has longer
  // contexts and more scheduler work, so the fitted per-sequence cost is higher.
  stepBase: 24, stepPerSeq: 0.3,       // decode step (ms) = base + perSeq * active sequences
  prefillPerTok: 0.12, prefillFloor: 30, // prefill (ms) = max(floor, perTok * padded prompt tokens)
  slotMaxTokens: 732,                  // Stage 5 contiguous slot reservation (tokens)
};
const stepMs = (n) => CAL.stepBase + CAL.stepPerSeq * n;
const prefillMs = (tokens) => Math.max(CAL.prefillFloor, CAL.prefillPerTok * tokens);

function rng(seed) { // mulberry32
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// Same "mixed" workload the engine benchmarks use: prompts from 32..512, 25% long outputs by default.
function makeTrace({ n = 64, rate = 4, pLong = 0.25, seed = 1, closed = false } = {}) {
  const r = rng(seed), prompts = [32, 64, 128, 256, 512];
  let t = 0; const reqs = [];
  for (let i = 0; i < n; i++) {
    if (!closed) t += -Math.log(1 - r()) / rate; // Poisson arrivals, seconds
    const isLong = r() < pLong;
    const out = isLong ? 128 + Math.floor(r() * 129) : 16 + Math.floor(r() * 33);
    reqs.push({ id: i, arrival: closed ? 0 : t, prompt: prompts[Math.floor(r() * prompts.length)], out, isLong });
  }
  return reqs;
}

// Static batching: take up to B queued requests, prefill them padded to the longest prompt, then decode until the
// longest output in the batch is done. Slots of finished requests sit idle until the whole batch ends.
function simStatic(reqs, B) {
  const q = reqs.map((r) => ({ ...r })), items = []; let t = 0, i = 0, maxItlMs = 0;
  while (i < q.length) {
    if (q[i].arrival > t) t = q[i].arrival;
    const batch = []; while (i < q.length && batch.length < B && q[i].arrival <= t) batch.push(q[i++]);
    const maxP = Math.max(...batch.map((r) => r.prompt)), maxO = Math.max(...batch.map((r) => r.out));
    const pf = prefillMs(batch.length * maxP) / 1000, st = stepMs(batch.length) / 1000;
    maxItlMs = Math.max(maxItlMs, st * 1000);
    const start = t, decodeStart = t + pf, end = decodeStart + maxO * st;
    batch.forEach((r, k) => items.push({ id: r.id, slot: k, arrival: r.arrival, start, decodeStart,
      done: decodeStart + r.out * st, hold: end, out: r.out, isLong: r.isLong }));
    t = end;
  }
  return summarize(items, B, t, maxItlMs, 0);
}

// Continuous batching: every iteration, admit queued requests into free slots subject to optional
// prefill budget (maxPrefills) and KV memory pool capacity (kvSlots, paged, blockSize), then one decode step.
function simContinuous(reqs, B, opts = {}) {
  const maxPrefills = opts.maxPrefills > 0 ? opts.maxPrefills : Infinity;
  const kvPool = opts.kvSlots > 0 ? opts.kvSlots * CAL.slotMaxTokens : Infinity;
  const paged = opts.paged !== false;
  const blockSize = opts.blockSize || 16;
  const kvNeed = (r) => (paged ? Math.ceil(Math.min(CAL.slotMaxTokens, r.prompt + r.out) / blockSize) * blockSize : CAL.slotMaxTokens);

  const q = reqs.map((r) => ({ ...r })), items = [], slots = new Array(B).fill(null);
  let t = 0, i = 0, active = 0, kvUsed = 0, maxItlMs = 0, kvBlockedSteps = 0;

  while (i < q.length || active > 0) {
    if (active === 0 && i < q.length && q[i].arrival > t) t = q[i].arrival;
    let admitTok = 0; const admitted = [];
    const hadRunning = active > 0;
    let blockedByKv = false;
    for (let s = 0; s < B && i < q.length && q[i].arrival <= t && admitted.length < maxPrefills; s++) {
      if (slots[s]) continue;
      const r = q[i], need = kvNeed(r);
      if (kvUsed + need > kvPool) { blockedByKv = true; break; }
      i++; admitTok += r.prompt; kvUsed += need;
      slots[s] = { r, left: r.out, start: t, decodeStart: 0, kv: need }; active++; admitted.push(slots[s]);
    }
    if (blockedByKv) kvBlockedSteps++;
    let pfMs = 0;
    if (admitted.length) { pfMs = prefillMs(admitTok); t += pfMs / 1000; admitted.forEach((a) => { a.decodeStart = t; }); }
    const stMs = stepMs(active);
    if (hadRunning) maxItlMs = Math.max(maxItlMs, pfMs + stMs);
    else if (active > 0) maxItlMs = Math.max(maxItlMs, stMs);
    t += stMs / 1000;
    for (let s = 0; s < B; s++) {
      const a = slots[s]; if (!a) continue;
      if (--a.left === 0) {
        items.push({ id: a.r.id, slot: s, arrival: a.r.arrival, start: a.start, decodeStart: a.decodeStart,
          done: t, hold: t, out: a.r.out, isLong: a.r.isLong });
        kvUsed -= a.kv; slots[s] = null; active--;
      }
    }
  }
  return summarize(items, B, t, maxItlMs, kvBlockedSteps);
}

function pct(arr, p) { const a = [...arr].sort((x, y) => x - y); return a.length ? a[Math.min(a.length - 1, Math.floor(p * a.length))] : 0; }
function summarize(items, B, makespan, maxItlMs, kvBlockedSteps) {
  items.sort((a, b) => a.id - b.id);
  const toks = items.reduce((s, x) => s + x.out, 0);
  const lat = items.map((x) => x.done - x.arrival), ttft = items.map((x) => x.decodeStart - x.arrival);
  const heldLane = items.reduce((s, x) => s + (x.hold - x.start), 0), usefulLane = items.reduce((s, x) => s + (x.done - x.start), 0);
  return { items, B, makespan, goodput: toks / makespan, latP50: pct(lat, .5), latP99: pct(lat, .99), ttftP50: pct(ttft, .5),
    laneUse: usefulLane / (B * makespan), laneHeld: heldLane / (B * makespan), maxItlMs, kvBlockedSteps };
}

// ---- Scheduler lab (Stages 16 to 18): one request stream through one engine step loop ----
// Costs for Qwen2.5 1.5B on the T4, read off the Stage 16 runs: a prompt piece of n tokens costs about 0.167 ms per token with a
// floor of 33 ms (the single-prompt overhead table), plus a little for every token already in the cache that the piece attends to;
// a decode step costs about 19 ms plus 0.5 ms per running request (decode_p50 of 22 to 23 ms at a median batch of 6 to 7).
const SCHED_COST = { pieceFloor: 33, piecePerTok: 0.167, piecePerCtx: 0.035, stepBase: 19, stepPerSeq: 0.5 };
const pieceMs = (n, ctx) => Math.max(SCHED_COST.pieceFloor, SCHED_COST.piecePerTok * n) + SCHED_COST.piecePerCtx * n * ctx / 1000;
const decodeMs = (n) => SCHED_COST.stepBase + SCHED_COST.stepPerSeq * n;

// The three traffic patterns the stages measured (bench/workload.py in mini-vllm), with their request counts, rates, pools and targets.
const SCHED_TRAFFIC = {
  long: { n: 40, rate: 3, blocks: 1024, slo: { ttft: 4, tpot: 0.1 }, prompts: [64, 128, 256, 1024, 1536, 2048], short: [32, 64], long: [96, 160], pLong: 0.35 },
  shared: { n: 40, rate: 4, blocks: 1024, slo: { ttft: 2, tpot: 0.1 }, prefix: 1024, nPrefix: 2, prompts: [32, 64, 128, 256], short: [32, 64], long: [96, 128], pLong: 0.25 },
  pool: { n: 36, rate: 1.5, blocks: 128, slo: { ttft: 2, tpot: 0.1 }, prompts: [64, 96, 128], short: [48, 96], long: [256, 384], pLong: 0.5 },
};

function makeSchedTrace(kind, rate, seed = 1) {
  const W = SCHED_TRAFFIC[kind], r = rng(seed * 7919 + 17), pick = (a) => a[Math.floor(r() * a.length)], within = ([a, b]) => a + Math.floor(r() * (b - a + 1));
  let t = 0; const reqs = [];
  for (let i = 0; i < W.n; i++) {
    t += -Math.log(1 - r()) / rate;
    const prefixId = W.prefix ? Math.floor(r() * W.nPrefix) : null, rest = pick(W.prompts);
    reqs.push({ id: i, arrival: t, prompt: (W.prefix || 0) + rest, prefixId, prefixLen: W.prefix || 0, out: within(r() < W.pLong ? W.long : W.short) });
  }
  return reqs;
}

// One engine loop. opts: chunk (0 = whole prompts), prefix (share cached openings), lazy (take blocks as a reply grows, pause the newest
// request when the pool runs out and recompute it later), blocks, slo. Whole prompts: every admitted request is read in the same step,
// as in Stage 15. Pieces: one request reads at a time, one piece per step, as in Stage 16. Reserve: a request holds blocks for its whole
// prompt and reply from the start, as before Stage 18.
function simSched(reqs, opts) {
  const BS = 16, maxSeqs = 32, pool = opts.blocks, chunk = opts.chunk > 0 ? opts.chunk : 0, slo = opts.slo;
  const blocksFor = (tok) => Math.ceil(tok / BS);
  const q = reqs.map((x) => ({ ...x, done: 0, gen: 0, own: 0, first: null, last: null, cached: 0, readLeft: 0, ctx: 0, held: null, pauses: 0 }));
  const cache = new Map();      // prefixId -> { blocks, refs, used, ready }
  let pausesAt = [], waiting = [], running = [], reading = [], t = 0, next = 0, free = pool, steps = [], mem = [], gaps = [], preempt = 0, redo = 0, work = 0;
  const cacheBlocks = () => { let b = 0; for (const c of cache.values()) b += c.blocks; return b; };
  const evict = (need) => { // free unused cached openings, oldest use first
    const idle = [...cache.entries()].filter(([, c]) => c.refs === 0 && c.ready).sort((a, b) => a[1].used - b[1].used);
    for (const [k, c] of idle) { if (free >= need) break; cache.delete(k); free += c.blocks; }
    return free >= need;
  };
  const release = (x) => {
    free += x.own; x.own = 0;
    if (x.held !== null) { const c = cache.get(x.held); if (c) { c.refs--; c.used = t; } x.held = null; }
  };
  const admit = (x) => { // decide what is cached and how many blocks to take now
    let cached = 0, c = null;
    if (opts.prefix && x.prefixId !== null && x.gen === 0) { c = cache.get(x.prefixId) || null; if (c && c.ready) { cached = blocksFor(x.prefixLen) * BS; c.refs++; } else c = null; }
    const total = x.prompt + x.gen, need = opts.lazy ? blocksFor(total + 1) - cached / BS : blocksFor(total + (x.out - x.gen)) - cached / BS;
    if (running.length + reading.length >= maxSeqs || (free < need && !evict(need))) { if (c) c.refs--; return false; }
    free -= need; x.own = need; x.cached = cached; x.ctx = cached; x.readLeft = total - cached;
    if (c) { c.used = t; x.held = x.prefixId; }
    return true;
  };
  const finishRead = (x) => {
    if (opts.prefix && x.prefixId !== null && x.held === null && !cache.has(x.prefixId)) { // this request's opening becomes a shared cached opening
      const b = blocksFor(x.prefixLen); cache.set(x.prefixId, { blocks: b, refs: 1, used: t, ready: true }); x.own -= b; x.held = x.prefixId;
    }
    if (x.gen === 0) { x.gen = 1; x.first = t; x.last = t; } // reading a prompt also gives the first token; a resumed reply keeps waiting for its next one
    running.push(x);
  };
  let guard = 0;
  while ((next < q.length || waiting.length || running.length || reading.length) && guard++ < 200000) {
    while (next < q.length && q[next].arrival <= t) waiting.push(q[next++]);
    if (!waiting.length && !running.length && !reading.length) { t = q[next].arrival; continue; }
    let pf = 0;
    if (chunk) {
      if (!reading.length && waiting.length && admit(waiting[0])) reading.push(waiting.shift());
      const x = reading[0];
      if (x) { const n = Math.min(chunk, x.readLeft); pf = pieceMs(n, x.ctx); x.readLeft -= n; x.ctx += n; work += n; if (!x.readLeft) { reading.shift(); t += pf / 1000; finishRead(x); t -= pf / 1000; } }
    } else {
      const now = [];
      while (waiting.length && admit(waiting[0])) now.push(waiting.shift());
      for (const x of now) { pf += pieceMs(x.readLeft, x.ctx); work += x.readLeft; x.ctx += x.readLeft; x.readLeft = 0; }
      t += pf / 1000; now.forEach(finishRead); t -= pf / 1000;
    }
    t += pf / 1000;
    if (pf) steps.push({ t, ms: pf, kind: 'read' });
    if (!pf && !running.length && !reading.length && waiting.length && (next >= q.length || q[next].arrival > t)) { // nothing can run: the head can never fit
      const x = waiting.shift(); x.rejected = true; x.first = Infinity; x.done = t; continue;
    }
    // a decode step for every request that already has a token; new blocks first if memory is taken as needed
    const dec = running.filter((x) => x.last < t || pf === 0);
    if (opts.lazy) {
      for (const x of [...dec]) {
        if (!running.includes(x)) continue;
        if ((x.prompt + x.gen) % BS !== 0) continue;
        while (free < 1 && !evict(1)) { // pause the newest running request and give its blocks back
          const v = running.reduce((a, b) => (b.arrival > a.arrival ? b : a));
          running.splice(running.indexOf(v), 1); release(v); v.pauses++; preempt++; pausesAt.push(t); redo += v.prompt + v.gen; waiting.unshift(v);
          if (v === x) break;
        }
        if (running.includes(x)) { free--; x.own++; }
      }
    }
    const go = dec.filter((x) => running.includes(x));
    if (go.length) {
      const ms = decodeMs(go.length); t += ms / 1000; steps.push({ t, ms, kind: 'decode' });
      for (const x of go) {
        gaps.push(t - x.last); x.last = t; x.gen++;
        if (x.gen >= x.out) { x.done = t; running.splice(running.indexOf(x), 1); release(x); }
      }
    }
    let inCache = 0, idle = 0;
    for (const c of cache.values()) (c.refs ? (inCache += c.blocks) : (idle += c.blocks));
    const live = [...running, ...reading], written = live.reduce((a, x) => a + Math.min(x.own, Math.max(0, blocksFor(x.prompt + x.gen) - x.cached / BS)), 0);
    mem.push({ t, written: written + inCache, reserved: live.reduce((a, x) => a + x.own, 0) - written, cached: idle, running: running.length, waiting: waiting.length });
  }
  const start = q[0].arrival, end = Math.max(...q.map((x) => x.done)), P = (a, p) => pct(a, p);
  const ttft = q.map((x) => x.first - x.arrival), tpot = q.map((x) => (x.rejected ? Infinity : x.out > 1 ? (x.done - x.first) / (x.out - 1) : 0));
  const ok = q.map((x, i) => ttft[i] <= slo.ttft && tpot[i] <= slo.tpot);
  const good = q.reduce((a, x, i) => a + (ok[i] ? x.out : 0), 0);
  return { steps, mem, pool, gaps, pausesAt, rejected: q.filter((x) => x.rejected).length, ttftP50: P(ttft, 0.5), tpotP50: P(tpot, 0.5), stallP99: P(gaps, 0.99) * 1000, stallMax: Math.max(...gaps) * 1000,
    goodput: good / (end - start), slo: ok.filter(Boolean).length / q.length, preempt, redoShare: redo / Math.max(1, work + redo),
    batchMax: Math.max(0, ...mem.map((m) => m.running)), span: end - start, done: q.every((x) => x.done > 0 && !x.rejected) };
}

// What each bar of the ablation chart is. Wording differs by model size only where the runs did.
// Checked against the run settings saved in mini-vllm's results/stage13.json, stage14.json and stage15.json.
const ABLATIONS = {
  s13: {
    title: 'Stage 13', base: 'V1',
    bars: (size) => ({
      V0: 'Copied heads, eager. No graph and no levers.',
      V1: 'Copied heads, graph. The Stage 12 engine, where this stage starts.',
      V2: 'Shared heads, eager. Lever 1 without the graph.',
      V3: 'Shared heads, graph. V1 plus lever 1.',
      V4: 'Copied heads, graph, finer padding. V1 plus lever 2.',
      V5: 'Copied heads, graph, eager fallback above 8 running requests. V1 plus lever 3.',
      V6: size === '0.5B' ? 'V1 plus levers 1 and 2. Lever 3 was left off, because with shared heads the graph was never slower than eager here.'
        : 'V1 plus all three levers, with the eager fallback above 16 running requests.',
    }),
    words: () => [
      ['Eager or graph', 'Eager launches each GPU operation one by one. Graph records the whole step once (a CUDA graph) and replays it, which is quicker to launch but only works for fixed sizes, so smaller batches are padded up to the next size.'],
      ['Lever 1, shared heads', 'Groups of query heads use the same cached keys and values. The old way copies them for every head. The code calls these "fold" and "expand".'],
      ['Lever 2, finer padding', 'The fixed sizes go up by about a quarter each time instead of doubling, so less padding is processed.'],
      ['Lever 3, eager fallback', 'Steps with many running requests go to the eager path, where the padded graph step had become slower.'],
    ],
    note: (ms, size) => size === '0.5B'
      ? `Sharing heads did most of the work, but only together with the graph: V1 ${ms('V1')} to V3 ${ms('V3')}. Without the graph it changed almost nothing (V0 ${ms('V0')}, V2 ${ms('V2')}). V4 and V5 were run only on the 1.5B model.`
      : `Sharing heads was the biggest single lever: V1 ${ms('V1')} to V3 ${ms('V3')}. Finer padding alone reached ${ms('V4')}, and the fallback alone (${ms('V5')}) only got back to plain eager (V0, ${ms('V0')}). All three together were fastest at ${ms('V6')}.`,
  },
  s14: {
    title: 'Stage 14', base: 'B0',
    bars: (size) => ({
      B0: 'The Stage 12 engine. Gathers blocks, and copies the cached keys and values for every query head.',
      K0: 'The best Stage 13 setup (V6). Still gathers blocks.',
      K1: 'K0, but reads in place, with one GPU program per query head.',
      K2: 'K0, but reads in place, with one GPU program for each group of query heads that share keys and values.',
      K3: 'K2 with padded sizes that double, instead of finer padding.',
      K4: 'K2 without the eager fallback, so every step uses the graph.',
    }),
    words: (size) => [
      ['Gather', 'Copy a request\'s scattered cache blocks into one long array before attention reads them.'],
      ['In place', 'A custom GPU program (a kernel) reads the blocks where they already are, with no copy.'],
      ...(size === '0.5B' ? [] : [['Eager fallback', 'Steps with more than 16 running requests skip the recorded graph and launch operations one by one. K0 to K3 have it.']]),
    ],
    note: (ms, size) => size === '0.5B'
      ? `Most of the gain was already there from Stage 13: B0 ${ms('B0')} to K0 ${ms('K0')}. Reading in place took it to ${ms('K1')}. K1, K2 and K3 are within 1 ms of each other and repeat runs differed by up to 5%, so their order means little. K4 was run only on the 1.5B model, since the 0.5B setup has no fallback to remove.`
      : `Reading in place cut K0's ${ms('K0')} to ${ms('K1')} (K1). Dropping the fallback then gave the best result, K4 at ${ms('K4')}: once large batches were cheap in the graph, falling back to eager only slowed them down.`,
  },
  s15: {
    title: 'Stage 15', base: 'B0',
    bars: (size) => ({
      B0: 'The Stage 12 engine. Gathers blocks, and copies the cached keys and values for every query head.',
      S14: size === '0.5B' ? 'The Stage 14 in-place kernel with one GPU program per query head.' : 'The Stage 14 in-place kernel with one GPU program per group of query heads.',
      F1: 'Always splits, with separate workers for each query head.',
      F2: 'Always splits, with workers shared by each group of query heads.',
      F3: 'Picks a kernel for each step by a fixed rule, from the number of requests and how long their caches are.',
      F4: 'Picks like F3, but from a table of timings taken on this GPU.',
    }),
    words: () => [
      ['Gather', 'Copy a request\'s scattered cache blocks into one long array before attention reads them.'],
      ['Split', 'Share one request\'s cache blocks out between parallel workers, then combine their results. This is the idea behind Flash-Decoding, also called split-K.'],
      ['Group of query heads', 'The query heads that use the same cached keys and values.'],
      ['Kernel', 'The GPU program that computes attention. All bars except B0 read blocks in place.'],
    ],
    note: (ms, size) => size === '0.5B'
      ? `The big drop, B0 ${ms('B0')} to S14 ${ms('S14')}, came from Stages 13 and 14. Stage 15 adds a smaller step, to ${ms('F4')} with the timed table (F4). F3 and F4 are too close to rank, because repeat runs differed by up to 3%.`
      : `The big drop, B0 ${ms('B0')} to S14 ${ms('S14')}, came from Stages 13 and 14. Splitting took it to ${ms('F1')} (F1) and the timed table to ${ms('F4')} (F4). F1, F2 and F3 are too close to rank, because repeat runs differed by up to 3%.`,
  },
};

if (typeof module !== 'undefined') module.exports = { CAL, stepMs, prefillMs, rng, makeTrace, simStatic, simContinuous, ABLATIONS, SCHED_COST, SCHED_TRAFFIC, makeSchedTrace, simSched };
