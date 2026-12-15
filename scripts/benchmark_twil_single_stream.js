'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const twil = require('../interface/server/twil');
const twilParallel = require('../interface/server/twilParallel');

const TARGET_SINGLE_STREAM_TPS = 500;

const CASES = [
  {
    name: 'Mode A — Squares 1..100 (zero-skeleton)',
    prompt: 'List the squares of the integers from 1 through 100, one per line.',
    max_tokens: 1024,
  },
  {
    name: 'Mode B — Rainbows (long-form tree fork)',
    prompt: 'Write a detailed explanation of how rainbows form, covering refraction, dispersion, internal reflection, secondary bows, supernumerary bands, and viewing geometry.',
    max_tokens: 2048,
  },
  {
    name: 'Mode B — Merge Sort + Complexity (code & analysis)',
    prompt: 'Implement merge sort in JavaScript and explain its time complexity, space complexity, stability, iterative variant, and practical tradeoffs.',
    max_tokens: 2048,
  },
];

function createCaptureRes() {
  let statusCode = 200;
  let headers = {};
  const chunks = [];
  let resolveDone;
  const done = new Promise((r) => { resolveDone = r; });
  return {
    headersSent: false,
    writableEnded: false,
    writeHead(code, hdrs) {
      statusCode = code;
      headers = hdrs || {};
      this.headersSent = true;
    },
    write(chunk) {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk), 'utf8'));
    },
    end(chunk) {
      if (chunk) this.write(chunk);
      this.writableEnded = true;
      resolveDone({ statusCode, headers, body: Buffer.concat(chunks).toString('utf8') });
    },
    done,
  };
}

function readPhase12Markers() {
  const logPath = path.join(__dirname, '..', 'interface', 'data', 'server.log');
  if (!fs.existsSync(logPath)) return [];
  return fs.readFileSync(logPath, 'utf8')
    .split(/\r?\n/)
    .filter((l) => /TwIL: (?:SoA32 in-place repack|DP4A batched decode|SVD-INT8 Q6_K LM-head shortlist|Double-DP4A shared-KV FlashAttention) active/.test(l))
    .slice(-24);
}

async function main() {
  const port = Number(process.argv[2] || '8081');
  assert.ok(Number.isInteger(port) && port > 0 && port <= 65535, 'Usage: node scripts/benchmark_twil_single_stream.js [port]');

  const base = `http://127.0.0.1:${port}`;
  const props = await fetch(`${base}/props`).then((r) => r.json());
  assert.ok(twil.matches(props.model_path || props.model_alias), 'Expected balanced TwIL GGUF');
  const maxSlots = Number(props.total_slots || 1);
  assert.ok(maxSlots >= 16, `Expected -np >= 16 (-np 32 -kvu recommended), got total_slots=${maxSlots}`);
  console.log(`TwIL server ready on :${port} (total_slots=${maxSlots})`);

  // Warm up SoA32 repack, batched SVD-INT8 shortlist, and Double-DP4A shared-KV FlashAttention.
  await fetch(`${base}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      messages: [{ role: 'user', content: 'Warm up.' }],
      max_tokens: 8,
      temperature: 0,
      stream: false,
    }),
  }).then((r) => r.json());

  const rows = [];
  for (const tc of CASES) {
    const res = createCaptureRes();
    const payload = {
      messages: [{ role: 'user', content: tc.prompt }],
      max_tokens: tc.max_tokens,
      temperature: 0,
      seed: 42,
      stream: true,
    };
    const out = await twilParallel.runParallelChat({ port, payload, req: null, res, maxSlots, enabled: true });
    assert.ok(out.handled, `Case "${tc.name}" fell back to Mode D`);
    await res.done;
    const m = out.twilMeta;
    rows.push({
      case: tc.name,
      mode: m.mode,
      branches: m.branches,
      'skel ms': m.skeleton_ms.toFixed(0),
      'prefill ms': m.prefill_ms.toFixed(0),
      'decode ms': m.decode_ms.toFixed(0),
      tokens: m.parallel_tokens,
      'decode tok/s': m.decode_tps.toFixed(1),
      'wall tok/s': m.parallel_tps.toFixed(1),
      'eff tok/s': m.effective_tps.toFixed(1),
      target_500: m.decode_tps >= TARGET_SINGLE_STREAM_TPS ? 'PASS (decode)' : 'MISS',
    });
  }

  console.table(rows);
  const markers = readPhase12Markers();
  if (markers.length) {
    console.log('Kernel markers:\n  ' + markers.join('\n  '));
  }
}

main().catch((err) => {
  console.error(err.message);
  process.exitCode = 1;
});
