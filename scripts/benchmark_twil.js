'use strict';
const fs = require('node:fs');
const assert = require('node:assert/strict');
const { isDeepStrictEqual } = require('node:util');
const twil = require('../interface/server/twil');
const llama = require('../interface/server/llama');
const settingsStore = require('../interface/server/settings');
const { readGgufMeta } = require('../interface/server/ggufMeta');

const prompts = [
  'Write a detailed explanation of how rainbows form.',
  'Implement merge sort in JavaScript and explain its time complexity.',
  'List the squares of the integers from 1 through 100, one per line.',
];

async function measure(port) {
  const base = `http://127.0.0.1:${port}`;
  const props = await fetch(`${base}/props`).then(r => r.json());
  assert.ok(twil.matches(props.model_path || props.model_alias), 'Expected the balanced TwIL GGUF');

  async function generate(prompt, count) {
    const response = await fetch(`${base}/completion`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, n_predict: count, temperature: 0, seed: 42,
        cache_prompt: false, ignore_eos: true, return_tokens: true }),
    });
    if (!response.ok) throw new Error(await response.text());
    const { tokens, timings } = await response.json();
    assert.ok(Array.isArray(tokens) && tokens.length === count && tokens.every(Number.isInteger),
      'Expected generated token IDs from llama-server');
    assert.equal(timings.predicted_n, count);
    assert.ok(Number.isFinite(timings.predicted_per_second) && timings.predicted_per_second > 0);
    return { tokens, decode: timings.predicted_per_second };
  }

  await generate('Warm up', 16);
  const runs = [];
  for (const prompt of prompts) runs.push(await generate(prompt, 256));
  const median = runs.map(run => run.decode).sort((a, b) => a - b)[1];
  console.log(`Median single-stream decode: ${median.toFixed(3)} tok/s (${(1000 / median).toFixed(2)} ms/token)`);
  const samples = runs.map(({ tokens }, i) => ({ prompt: prompts[i], tokens }));
  return { median, samples };
}

async function tune(port, baseline) {
  const settings = settingsStore.load();
  const model = settings.selected_model;
  assert.ok(twil.matches(model), 'Select balanced TwIL in the picker, then close the interface before tuning.');
  const meta = readGgufMeta(model, undefined, { includeTensorLayout: true });
  const bytes = meta.isMoE || meta.hasEmbeddedMtp ? null : meta.inklingLayout.denseWeightBytes;
  if (bytes) {
    console.log(`Dense weight estimate: ${(bytes / 1e9).toFixed(3)} GB/token; ` +
      `50 tok/s needs ${(bytes * 50 / 1e9).toFixed(1)} GB/s of 256 GB/s before KV and scratch traffic.`);
    console.log('Weight GB/s is an estimate from the GGUF, not a hardware counter.');
  }
  async function trial(mode) {
    console.log(`Testing TwIL MMVQ mode ${mode}`);
    try {
      const launch = await llama.selectModel({ ...settings, llama_port: port, twil_mmvq: mode },
        model, null, { requireIdle: true });
      assert.ok(launch.started, 'TwIL did not start');
      const { median, samples } = await measure(port);
      if (mode !== 0) {
        assert.equal(launch.runtime.twilKernelMode, mode, 'Missing kernel marker; rebuild the patched CUDA server.');
        if (mode >= 2) assert.ok(launch.runtime.twilPacked, 'Packed Q4_K kernel did not execute.');
        if (mode === 4 || mode === 5) assert.ok(launch.runtime.twilWarpRow, 'Warp-local reduction did not execute.');
        if (mode === 5 || mode === 6) assert.ok(launch.runtime.twilVectorLoad, 'Vector Q4_K loads did not execute.');
      }
      if (!isDeepStrictEqual(samples, baseline)) {
        console.error(`Rejected mode ${mode}: generated tokens differ from baseline.`);
        return null;
      }
      return median;
    } finally {
      await llama.stopOwned();
    }
  }

  const candidates = [];
  for (const mode of [2, 4, 5, 6, 0, 1, 3]) {
    const speed = await trial(mode);
    if (speed !== null) candidates.push({ mode, speed });
  }
  candidates.sort((a, b) => b.speed - a.speed);
  console.table(candidates.map(({ mode, speed }) => ({
    mode,
    'tok/s': speed.toFixed(3),
    'ms/token': (1000 / speed).toFixed(2),
    'weight GB/s (est.)': bytes ? (bytes * speed / 1e9).toFixed(1) : 'n/a',
  })));
  for (const { mode, speed } of candidates) {
    if (speed < 50) break;
    const repeat = await trial(mode);
    if (repeat === null || repeat < 50) continue;
    const current = settingsStore.load();
    assert.deepEqual(current, settings, 'Settings changed during tuning. No mode saved.');
    settingsStore.save({ ...current, twil_mmvq: mode });
    console.log(`Saved mode ${mode}: ${speed} and ${repeat} tok/s with identical baseline tokens.`);
    return;
  }
  throw new Error('No token-matched mode sustained 50 tok/s across two runs. Settings unchanged.');
}

async function main() {
  const [, , mode, file, portArg = '8081'] = process.argv;
  if (!['baseline', 'check', 'tune'].includes(mode) || !file) {
    throw new Error('Usage: node scripts/benchmark_twil.js baseline|check|tune baseline.json [port]');
  }
  const port = Number(portArg);
  assert.ok(Number.isInteger(port) && port > 0 && port <= 65535, 'Invalid server port');
  const baseline = mode === 'baseline' ? null : JSON.parse(fs.readFileSync(file, 'utf8'));
  if (mode === 'tune') return tune(port, baseline);
  const { median, samples } = await measure(port);
  if (mode === 'baseline') {
    fs.writeFileSync(file, JSON.stringify(samples), { flag: 'wx' });
    return;
  }
  assert.ok(isDeepStrictEqual(samples, baseline), 'Generated tokens differ from baseline');
  console.log('All 768 generated tokens matched the baseline.');
  assert.ok(median >= 50, 'Decode target of 50 tok/s not reached');
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
