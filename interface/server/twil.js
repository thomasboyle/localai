'use strict';
const path = require('node:path');

function matches(modelPath) {
  return path.win32.basename(modelPath || '').toLowerCase() === 'twil-8b-q4_k_m-balanced.gguf';
}

function launchArgs(settings) {
  const batchDecode = settings.twil_batch_decode !== false;
  const rawSlots = settings.twil_batch_slots != null ? Number(settings.twil_batch_slots) : 32;
  const slots = batchDecode
    ? Math.max(1, Math.min(32, Number.isInteger(rawSlots) ? rawSlots : 32))
    : 1;
  const args = ['-dev', 'CUDA0', '-sm', 'none', '-fit', 'off', '-np', String(slots)];
  if (batchDecode && slots > 1) {
    // Unified KV shares prompt-prefix cells across all 32 concurrent streams on Pascal sm_61
    // (unlocked via fattn.cu/fattn-tile.cuh kv_rows), and -ub 64 reclaims ~200 MiB compute scratch
    // on 8 GiB GP104 cards while covering full B=32 mmq_dec<32> decode steps.
    args.push('-kvu', '-b', '2048', '-ub', '64');
  } else {
    args.push('-b', '2048', '-ub', '512');
  }
  args.push('--jinja', '--checkpoint-min-step', '512');
  // Keep the user's cache precision, but never import another model's draft or placement plan.
  const extras = settings.extra_args || [];
  for (let i = 0; i < extras.length; i++) {
    const match = /^(-ct[kv]|--cache-type-[kv]|--reasoning-format)(?:=(.*))?$/.exec(extras[i]);
    if (!match) continue;
    const value = match[2] ?? extras[++i];
    if (typeof value !== 'string' || !value || value.startsWith('-')) throw new Error(`Missing value for ${match[1]}`);
    args.push(match[1], value);
  }
  if (!args.includes('--reasoning-format')) args.push('--reasoning-format', 'deepseek');
  return args;
}

function configureEnv(env, mode = 9, opts = {}) {
  if (![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].includes(mode)) throw new Error(`Invalid TwIL MMVQ mode: ${mode}`);
  for (const key of Object.keys(env)) {
    if (/^(LLAMA_ARG_|LLAMA_MOE_|LLAMA_INKLING_|LLAMA_OUTPUT_SHORTLIST_K$|GGML_CUDA_(DISABLE_GRAPHS|ALLOW_PASCAL_FUSION|TWIL_MMVQ|TWIL_PREFILL|TWIL_BATCH_DECODE|TWIL_SHARED_KV_FATTN|TWIL_SHORTLIST|TWIL_PCIE_PCT)$)/i.test(key)) {
      delete env[key];
    }
  }
  env.GGML_CUDA_ALLOW_PASCAL_GRAPHS = '1';
  env.GGML_CUDA_TWIL_MMVQ = String(mode);
  env.GGML_CUDA_TWIL_PREFILL = '1';
  if (opts.batchDecode !== false) env.GGML_CUDA_TWIL_BATCH_DECODE = '1';
  if (opts.sharedKvFattn === false) env.GGML_CUDA_TWIL_SHARED_KV_FATTN = '0';
  if (opts.shortlistK != null) env.GGML_CUDA_TWIL_SHORTLIST = String(opts.shortlistK);
  if (opts.pciePct != null) env.GGML_CUDA_TWIL_PCIE_PCT = String(opts.pciePct);
}

function offloadError(runtime) {
  if (runtime.cudaDevices === 0 || !runtime.totalLayers || runtime.offloadedLayers !== runtime.totalLayers || !runtime.cudaModelMib) {
    return 'TwIL requires full CUDA0 offload. Check the CUDA build and available VRAM in data/server.log.';
  }
  if (runtime.freeVramMib != null && runtime.totalCudaMib > runtime.freeVramMib) {
    return 'TwIL exceeds available VRAM. Free GPU memory or reduce context size.';
  }
  return null;
}

module.exports = { matches, launchArgs, configureEnv, offloadError };
