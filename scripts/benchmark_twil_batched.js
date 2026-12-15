'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { isDeepStrictEqual } = require('node:util');
const twil = require('../interface/server/twil');
const llama = require('../interface/server/llama');
const settingsStore = require('../interface/server/settings');

const TARGET_AGG_TPS = 500;

function makeSharedPrompt(repeats = 7) {
  const paragraph =
    'A compiler lowers high-level control flow into static single assignment form, ' +
    'runs dead-code elimination, constant folding, loop-invariant code motion, and ' +
    'register allocation before emitting target machine instructions with exact semantics. ';
  const sections = [];
  for (let i = 1; i <= repeats; i++) sections.push(`Section ${i}: ${paragraph}`);
  return `${sections.join('\n')}\nTask: Explain step by step how register allocation interacts with loop-invariant code motion.\nAnswer:`;
}

async function runOne(base, prompt, nPredict, extra = {}) {
  const response = await fetch(`${base}/completion`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt,
      n_predict: nPredict,
      temperature: 0,
      seed: 42,
      cache_prompt: true,
      ignore_eos: true,
      return_tokens: true,
      ...extra,
    }),
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

async function measureBatch(base, prompt, batchSize, nPredict) {
  // Prime shared prompt KV prefix once so decode timing measures steady-state batched decode.
  await runOne(base, prompt, 1);

  const t0 = performance.now();
  const jobs = [];
  for (let i = 0; i < batchSize; i++) {
    jobs.push(runOne(base, prompt, nPredict));
  }
  const results = await Promise.all(jobs);
  const wallMs = performance.now() - t0;

  let totalTokens = 0;
  let maxPredMs = 0;
  for (const r of results) {
    assert.ok(Array.isArray(r.tokens) && r.tokens.length === nPredict, 'Unexpected generated token count');
    totalTokens += r.timings.predicted_n;
    maxPredMs = Math.max(maxPredMs, r.timings.predicted_ms || 0);
  }
  // Use the tighter decode window (max per-slot predicted_ms excludes any prompt prefill jitter,
  // while wallMs includes end-to-end HTTP + queueing).
  const decodeMs = maxPredMs > 0 ? Math.min(wallMs, maxPredMs) : wallMs;
  const aggTps = totalTokens / (decodeMs / 1000);
  const wallAggTps = totalTokens / (wallMs / 1000);
  const msPerStep = decodeMs / nPredict;
  const perStreamTps = aggTps / batchSize;

  return {
    batchSize,
    nPredict,
    decodeMs,
    wallMs,
    msPerStep,
    aggTps,
    wallAggTps,
    perStreamTps,
    sampleTokens: results[0].tokens,
    allMatchFirst: results.every((r) => isDeepStrictEqual(r.tokens, results[0].tokens)),
  };
}

function readBatchedKernelMarkers() {
  const logPath = path.join(__dirname, '..', 'interface', 'data', 'server.log');
  if (!fs.existsSync(logPath)) return [];
  return fs.readFileSync(logPath, 'utf8')
    .split(/\r?\n/)
    .filter((l) => /TwIL: (?:SoA32 in-place repack|DP4A batched decode) active/.test(l))
    .slice(-16);
}

async function benchLive(port, batches, nPredict) {
  const base = `http://127.0.0.1:${port}`;
  const props = await fetch(`${base}/props`).then((r) => r.json());
  assert.ok(twil.matches(props.model_path || props.model_alias), 'Expected balanced TwIL GGUF');
  const slots = Number(props.total_slots || 1);
  console.log(`Server ready on :${port} (total_slots=${slots})`);

  const prompt = makeSharedPrompt(7);
  // Warm up SoA32 in-place repack & persistent caches before timed measurements.
  await runOne(base, prompt, 8);

  let baselineTokens = null;
  const rows = [];
  for (const b of batches) {
    if (b > slots) {
      console.warn(`Skipping B=${b}: server only has total_slots=${slots} (launch with -np 32 -kvu).`);
      continue;
    }
    const r = await measureBatch(base, prompt, b, nPredict);
    if (b === 1) baselineTokens = r.sampleTokens;
    const parity = baselineTokens ? isDeepStrictEqual(r.sampleTokens, baselineTokens) && r.allMatchFirst : r.allMatchFirst;
    rows.push({
      B: r.batchSize,
      'ms/step': r.msPerStep.toFixed(2),
      'decode tok/s': r.aggTps.toFixed(1),
      'wall tok/s': r.wallAggTps.toFixed(1),
      'tok/s/stream': r.perStreamTps.toFixed(1),
      parity: parity ? 'EXACT' : 'DIFF',
    });
  }

  console.table(rows);
  const markers = readBatchedKernelMarkers();
  if (markers.length) {
    console.log('Kernel markers:\n  ' + markers.join('\n  '));
  } else {
    console.warn('Warning: no TwIL DP4A batched decode kernel markers found in interface/data/server.log');
  }
  return rows;
}

async function benchMatrix(port, kvTypes, batches, nPredict) {
  const settings = settingsStore.load();
  const model = settings.selected_model;
  assert.ok(twil.matches(model), 'Select balanced TwIL in the picker, then close the interface before running matrix.');

  const summary = [];
  for (const kv of kvTypes) {
    const ctxSize = kv === 'f16' ? 8192 : 16384;
    const extras = (settings.extra_args || []).filter((a, i, arr) => {
      if (/^(-ct[kv]|--cache-type-[kv])(?:=|$)/.test(a)) return false;
      if (i > 0 && /^(-ct[kv]|--cache-type-[kv])$/.test(arr[i - 1])) return false;
      return true;
    });
    extras.push('-ctk', kv, '-ctv', kv);

    console.log(`\n=== Benchmarking TwIL mmq_dec<32> with KV=${kv} (ctx=${ctxSize}, -np 32 -kvu -ub 64) ===`);
    try {
      const launch = await llama.selectModel({
        ...settings,
        llama_port: port,
        context_size: ctxSize,
        twil_batch_decode: true,
        twil_batch_slots: 32,
        extra_args: extras,
      }, model, null, { requireIdle: true });
      assert.ok(launch.started, `TwIL did not start for KV=${kv}`);
      const rows = await benchLive(port, batches, nPredict);
      const b32 = rows.find((r) => r.B === 32) || rows[rows.length - 1];
      if (b32) {
        summary.push({
          KV: kv,
          ctx: ctxSize,
          B: b32.B,
          'ms/step': b32['ms/step'],
          'decode tok/s': b32['decode tok/s'],
          'wall tok/s': b32['wall tok/s'],
          target_500: Number(b32['decode tok/s']) >= TARGET_AGG_TPS ? 'PASS' : 'MISS',
        });
      }
    } finally {
      await llama.stopOwned();
    }
  }
  console.log('\n=== GTX 1070 Ti TwIL Batched Decode Matrix Summary ===');
  console.table(summary);
}

function parseFlags(argv) {
  const out = { batches: [1, 8, 16, 24, 32], kv: ['q4_0', 'q8_0', 'f16'], tokens: 128, port: 8081 };
  for (const arg of argv) {
    if (arg.startsWith('--batches=')) out.batches = arg.slice(10).split(',').map(Number).filter((n) => n >= 1 && n <= 32);
    else if (arg.startsWith('--kv=')) out.kv = arg.slice(5).split(',').filter(Boolean);
    else if (arg.startsWith('--tokens=')) out.tokens = Number(arg.slice(9));
    else if (arg.startsWith('--port=')) out.port = Number(arg.slice(7));
    else if (/^\d+$/.test(arg)) out.port = Number(arg);
  }
  return out;
}

async function main() {
  const [, , cmd = 'bench', ...rest] = process.argv;
  const opts = parseFlags(rest);
  if (cmd === 'bench') {
    await benchLive(opts.port, opts.batches, opts.tokens);
    return;
  }
  if (cmd === 'matrix') {
    await benchMatrix(opts.port, opts.kv, opts.batches, opts.tokens);
    return;
  }
  throw new Error('Usage: node scripts/benchmark_twil_batched.js bench|matrix [port] [--batches=1,8,16,24,32] [--kv=q4_0,q8_0,f16] [--tokens=128]');
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
