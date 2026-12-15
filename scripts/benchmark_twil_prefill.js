'use strict';
const fs = require('node:fs');
const assert = require('node:assert/strict');
const twil = require('../interface/server/twil');

const TARGET_PREFILL_TPS = 1000;

function makePrompt(repeats, question) {
  const paragraph =
    'A compiler lowers high-level control flow into static single assignment form, ' +
    'runs dead-code elimination, constant folding, loop-invariant code motion, and ' +
    'register allocation before emitting target machine instructions with exact semantics. ';
  const sections = [];
  for (let i = 1; i <= repeats; i++) {
    sections.push(`Section ${i}: ${paragraph}`);
  }
  return `${sections.join('\n')}\nQuestion: ${question}\nAnswer:`;
}

// Approximately 512, 1024, and 2048 tokens to measure sustained uncached prefill throughput.
const cases = [
  { name: 'pp512',  prompt: makePrompt(11, 'Summarize the four optimization passes listed above in two sentences.') },
  { name: 'pp1024', prompt: makePrompt(23, 'Which section number appears last, and what does SSA stand for?') },
  { name: 'pp2048', prompt: makePrompt(47, 'List the exact optimization passes mentioned in Section 1.') },
];

async function runPrefill(base, prompt, nPredict) {
  const response = await fetch(`${base}/completion`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt,
      n_predict: nPredict,
      temperature: 0,
      seed: 42,
      cache_prompt: false,
      ignore_eos: true,
      return_tokens: true,
    }),
  });
  if (!response.ok) throw new Error(await response.text());
  const { tokens, timings } = await response.json();
  assert.ok(Array.isArray(tokens) && tokens.length === nPredict && tokens.every(Number.isInteger),
    'Expected generated token IDs from llama-server');
  assert.ok(Number.isFinite(timings.prompt_per_second) && timings.prompt_per_second > 0,
    'Expected valid prompt_per_second timing');
  assert.ok(timings.prompt_n >= 400, `Expected uncached long prompt (>=400 tokens), got ${timings.prompt_n}`);
  return {
    prompt_n: timings.prompt_n,
    prompt_ms: timings.prompt_ms,
    prefill_tps: timings.prompt_per_second,
    decode_tps: timings.predicted_per_second,
    tokens,
  };
}

async function main() {
  const [, , mode, file, port = '8081'] = process.argv;
  if (!['baseline', 'check'].includes(mode) || !file) {
    throw new Error('Usage: node scripts/benchmark_twil_prefill.js baseline|check baseline.json [port]');
  }
  const base = `http://127.0.0.1:${Number(port)}`;
  const props = await fetch(`${base}/props`).then(r => r.json());
  assert.ok(twil.matches(props.model_path || props.model_alias), 'Expected the balanced TwIL GGUF');

  // Warm up CUDA context & persistent Q8_1 scratch buffer.
  await runPrefill(base, cases[0].prompt, 8);

  const results = [];
  for (const c of cases) {
    const r = await runPrefill(base, c.prompt, 32);
    console.log(
      `${c.name}: prompt_n=${r.prompt_n} prompt_ms=${r.prompt_ms.toFixed(1)} ` +
      `prefill=${r.prefill_tps.toFixed(1)} tok/s decode=${r.decode_tps.toFixed(1)} tok/s`
    );
    results.push({ name: c.name, prompt_n: r.prompt_n, prefill_tps: r.prefill_tps, tokens: r.tokens });
  }

  const medianPrefill = results.map(r => r.prefill_tps).sort((a, b) => a - b)[1];
  console.log(`Median uncached prefill: ${medianPrefill.toFixed(1)} tok/s`);

  const logPath = require('node:path').join(__dirname, '..', 'interface', 'data', 'server.log');
  if (fs.existsSync(logPath)) {
    const lines = fs.readFileSync(logPath, 'utf8').split(/\r?\n/)
      .filter(l => /TwIL: DP4A prefill/.test(l))
      .slice(-8);
    if (lines.length) {
      console.log('Server prefill kernel markers:\n  ' + lines.join('\n  '));
    } else {
      console.log('Warning: no "TwIL: DP4A prefill active" marker found in interface/data/server.log');
    }
  }

  const samples = results.map(({ name, prompt_n, tokens }) => ({ name, prompt_n, tokens }));
  if (mode === 'baseline') {
    fs.writeFileSync(file, JSON.stringify(samples, null, 2), { flag: 'wx' });
    return;
  }

  const expected = JSON.parse(fs.readFileSync(file, 'utf8'));
  assert.deepEqual(samples, expected, 'Greedy tokens after prefill differ from baseline');
  console.log('All greedy post-prefill tokens matched the baseline.');
  assert.ok(
    medianPrefill >= TARGET_PREFILL_TPS,
    `Prefill target of ${TARGET_PREFILL_TPS} tok/s not reached (got ${medianPrefill.toFixed(1)} tok/s)`
  );
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
