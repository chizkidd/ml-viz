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

if (typeof module !== 'undefined') module.exports = { CAL, stepMs, prefillMs, rng, makeTrace, simStatic, simContinuous, ABLATIONS };
