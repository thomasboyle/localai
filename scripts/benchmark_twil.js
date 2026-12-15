'use strict';
const fs = require('node:fs');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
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

function probeGpuMemoryClock() {
  try {
    const out = execFileSync('nvidia-smi', [
      '--query-gpu=name,pstate,clocks.mem,clocks.max.mem,pcie.link.gen.current,pcie.link.width.current',
      '--format=csv,noheader,nounits',
    ], { encoding: 'utf8', timeout: 3000 }).trim();
    const line = out.split(/\r?\n/)[0] || '';
    const parts = line.split(',').map(s => s.trim());
    if (parts.length < 4) return null;
    const memMhz = Number(parts[2]);
    const maxMemMhz = Number(parts[3]);
    if (!Number.isFinite(memMhz) || memMhz <= 0) return null;
    // GP104 GTX 1070/1070 Ti: 256-bit GDDR5 (2x DDR effective transfer per MHz)
    const pinGbS = (memMhz * 2 * 256) / 8 / 1000;
    const maxPinGbS = Number.isFinite(maxMemMhz) && maxMemMhz > 0 ? (maxMemMhz * 2 * 256) / 8 / 1000 : null;
    return {
      name: parts[0],
      pstate: parts[1],
      memMhz,
      maxMemMhz: Number.isFinite(maxMemMhz) ? maxMemMhz : null,
      pinGbS,
      maxPinGbS,
      pcieGen: Number(parts[4]) || null,
      pcieWidth: Number(parts[5]) || null,
    };
  } catch {
    return null;
  }
}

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
  const gpu = probeGpuMemoryClock();
  const median = runs.map(run => run.decode).sort((a, b) => a - b)[1];
  console.log(`Median single-stream decode: ${median.toFixed(3)} tok/s (${(1000 / median).toFixed(2)} ms/token)`);
  if (gpu) {
    console.log(`GPU telemetry: ${gpu.name} | ${gpu.pstate} | mem=${gpu.memMhz} MHz (~${gpu.pinGbS.toFixed(1)} GB/s pin) | PCIe Gen${gpu.pcieGen || '?'} x${gpu.pcieWidth || '?'}`);
    if (gpu.pstate === 'P2') {
      console.warn('Note: GPU is in CUDA P2 state (~200 MHz / ~13 GB/s below P0). Disabling "CUDA - Force P2 State" in NVIDIA Profile Inspector unlocks full P0 bandwidth.');
    }
  }
  const samples = runs.map(({ tokens }, i) => ({ prompt: prompts[i], tokens }));
  return { median, samples, gpu };
}

async function tune(port, baseline) {
  const settings = settingsStore.load();
  const model = settings.selected_model;
  assert.ok(twil.matches(model), 'Select balanced TwIL in the picker, then close the interface before tuning.');
  const meta = readGgufMeta(model, undefined, { includeTensorLayout: true });
  const bytes = meta.isMoE || meta.hasEmbeddedMtp ? null : meta.inklingLayout.denseWeightBytes;
  if (bytes) {
    const shortlistBytes = Math.max(0, bytes - 310e6); // exact Q6_K LM-head shortlist saves ~310 MB/tok
    console.log(`Dense weight estimate: ${(bytes / 1e9).toFixed(3)} GB/token (${(shortlistBytes / 1e9).toFixed(3)} GB/token with Q6_K LM-head shortlist); ` +
      `50 tok/s needs ${(bytes * 50 / 1e9).toFixed(1)} GB/s full or ${(shortlistBytes * 50 / 1e9).toFixed(1)} GB/s shortlisted before KV/overhead.`);
    console.log('Weight GB/s is an estimate from the GGUF, not a hardware counter.');
  }
  async function trial(mode) {
    console.log(`Testing TwIL MMVQ mode ${mode}`);
    try {
      const launch = await llama.selectModel({ ...settings, llama_port: port, twil_mmvq: mode, twil_batch_decode: false },
        model, null, { requireIdle: true });
      assert.ok(launch.started, 'TwIL did not start');
      const { median, samples, gpu } = await measure(port);
      if (mode !== 0) {
        assert.equal(launch.runtime.twilKernelMode, mode, 'Missing kernel marker; rebuild the patched CUDA server.');
        if (mode >= 2) assert.ok(launch.runtime.twilPacked, 'Packed Q4_K kernel did not execute.');
        if (mode === 4 || mode === 5 || mode >= 7) assert.ok(launch.runtime.twilWarpRow, 'Warp-local reduction did not execute.');
        if (mode === 5 || mode === 6 || mode >= 7) assert.ok(launch.runtime.twilVectorLoad, 'Vector Q4_K loads did not execute.');
        if (mode >= 7) assert.ok(launch.runtime.twilV2, 'TwIL v2 streaming kernel did not execute.');
        if (mode >= 9) assert.ok(launch.runtime.twilShortlistK > 0, 'SVD-INT8 Q6_K LM-head shortlist did not execute.');
      }
      if (!isDeepStrictEqual(samples, baseline)) {
        console.error(`Rejected mode ${mode}: generated tokens differ from baseline.`);
        return null;
      }
      return { speed: median, gpu };
    } finally {
      await llama.stopOwned();
    }
  }

  const candidates = [];
  for (const mode of [9, 10, 7, 8, 2, 0]) {
    const res = await trial(mode);
    if (res !== null) candidates.push({ mode, speed: res.speed, gpu: res.gpu });
  }
  candidates.sort((a, b) => b.speed - a.speed);
  console.table(candidates.map(({ mode, speed, gpu }) => {
    const effBytes = bytes ? (mode >= 9 ? Math.max(0, bytes - 310e6) : bytes) : null;
    const estBw = effBytes ? effBytes * speed / 1e9 : null;
    return {
      mode,
      'tok/s': speed.toFixed(3),
      'ms/token': (1000 / speed).toFixed(2),
      'weight GB/s (est.)': estBw ? estBw.toFixed(1) : 'n/a',
      'pin BW %': (estBw && gpu && gpu.pinGbS) ? `${((estBw / gpu.pinGbS) * 100).toFixed(1)}%` : 'n/a',
    };
  }));
  for (const { mode, speed } of candidates) {
    if (speed < 50) break;
    const repeat = await trial(mode);
    if (repeat === null || repeat.speed < 50) continue;
    const current = settingsStore.load();
    assert.deepEqual(current, settings, 'Settings changed during tuning. No mode saved.');
    settingsStore.save({ ...current, twil_mmvq: mode });
    console.log(`Saved mode ${mode}: ${speed} and ${repeat.speed} tok/s with identical baseline tokens.`);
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
