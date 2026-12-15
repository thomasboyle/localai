'use strict';
const path = require('node:path');

function matches(modelPath) {
  return path.win32.basename(modelPath || '').toLowerCase() === 'twil-8b-q4_k_m-balanced.gguf';
}

function hasExplicitKvCache(extras = []) {
  for (let i = 0; i < extras.length; i++) {
    if (/^(-ct[kv]|--cache-type-[kv])(?:=|$)/.test(extras[i])) return true;
  }
  return false;
}

function explicitKvIsF16(extras = []) {
  for (let i = 0; i < extras.length; i++) {
    const m = /^(-ct[kv]|--cache-type-[kv])(?:=(.*))?$/.exec(extras[i]);
    if (!m) continue;
    const val = (m[2] ?? extras[i + 1] ?? '').toLowerCase();
    if (val === 'f16' || val === 'bf16' || val === 'f32') return true;
  }
  return false;
}

function effectiveContextSize(settings) {
  const baseCtx = Number(settings.context_size) || 8192;
  const batchDecode = settings.twil_batch_decode !== false;
  const rawSlots = settings.twil_batch_slots != null ? Number(settings.twil_batch_slots) : 32;
  const slots = batchDecode
    ? Math.max(1, Math.min(32, Number.isInteger(rawSlots) ? rawSlots : 32))
    : 1;
  if (batchDecode && slots > 1 && !explicitKvIsF16(settings.extra_args || [])) {
    // 12288 unified Q8_0 KV cells (~1,020 MiB) + -ub 64 (~180 MiB compute) fits with >450 MiB
    // safety margin inside 8 GiB Windows 11 WDDM (~6,964 MiB free) with ZERO PCIe paging,
    // while giving 2.6x-4.5x headroom for 24-32 parallel branches.
    return Math.max(baseCtx, 12288);
  }
  return baseCtx;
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
    // (unlocked via fattn.cu/twil-fattn.cuh kv_rows), and -ub 64 keeps compute scratch compact
    // (~180 MiB vs ~500 MiB at -ub 256) so 8 GiB WDDM GP104 cards never spill to shared RAM.
    args.push('-kvu', '-b', '2048', '-ub', '64');
  } else {
    args.push('-b', '2048', '-ub', '512');
  }
  args.push('--jinja', '--checkpoint-min-step', batchDecode && slots > 1 ? '64' : '512');
  // Keep the user's cache precision, but never import another model's draft or placement plan.
  const extras = settings.extra_args || [];
  let hasCtk = false;
  let hasCtv = false;
  for (let i = 0; i < extras.length; i++) {
    const match = /^(-ct[kv]|--cache-type-[kv]|--reasoning-format)(?:=(.*))?$/.exec(extras[i]);
    if (!match) continue;
    const value = match[2] ?? extras[++i];
    if (typeof value !== 'string' || !value || value.startsWith('-')) throw new Error(`Missing value for ${match[1]}`);
    if (match[1] === '-ctk' || match[1] === '--cache-type-k') hasCtk = true;
    if (match[1] === '-ctv' || match[1] === '--cache-type-v') hasCtv = true;
    args.push(match[1], value);
  }
  // Default batched unified-KV TwIL to lossless Q8_0 KV so -c 16384 fits 8 GiB GP104 WDDM VRAM.
  if (batchDecode && slots > 1) {
    if (!hasCtk) args.push('-ctk', 'q8_0');
    if (!hasCtv) args.push('-ctv', 'q8_0');
  }
  if (!args.includes('--reasoning-format')) args.push('--reasoning-format', 'deepseek');
  return args;
}

function configureEnv(env, mode = 9, opts = {}) {
  if (![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].includes(mode)) throw new Error(`Invalid TwIL MMVQ mode: ${mode}`);
  const ambrLevel = opts.ambrLevel !== undefined ? Number(opts.ambrLevel) : 1;
  if (![0, 1, 2, 3].includes(ambrLevel)) throw new Error(`Invalid TwIL AMBR level: ${opts.ambrLevel}`);
  for (const key of Object.keys(env)) {
    if (/^(LLAMA_ARG_|LLAMA_MOE_|LLAMA_INKLING_|LLAMA_OUTPUT_SHORTLIST_K$|GGML_CUDA_(DISABLE_GRAPHS|ALLOW_PASCAL_FUSION|TWIL_MMVQ|TWIL_PREFILL|TWIL_BATCH_DECODE|TWIL_SHARED_KV_FATTN|TWIL_AMBR|TWIL_SHORTLIST|TWIL_PCIE_PCT)$)/i.test(key)) {
      delete env[key];
    }
  }
  env.GGML_CUDA_ALLOW_PASCAL_GRAPHS = '1';
  env.GGML_CUDA_TWIL_MMVQ = String(mode);
  env.GGML_CUDA_TWIL_PREFILL = '1';
  if (opts.batchDecode !== false) env.GGML_CUDA_TWIL_BATCH_DECODE = '1';
  if (ambrLevel > 0) env.GGML_CUDA_TWIL_AMBR = String(ambrLevel);
  if (opts.sharedKvFattn === false) env.GGML_CUDA_TWIL_SHARED_KV_FATTN = '0';
  if (opts.shortlistK != null) env.GGML_CUDA_TWIL_SHORTLIST = String(opts.shortlistK);
  if (opts.pciePct != null) env.GGML_CUDA_TWIL_PCIE_PCT = String(opts.pciePct);
}

function offloadError(runtime) {
  if (runtime.cudaDevices === 0 || !runtime.totalLayers || runtime.offloadedLayers !== runtime.totalLayers || !runtime.cudaModelMib) {
    return `TwIL requires full CUDA0 offload (parsed cudaDevices=${runtime.cudaDevices}, layers=${runtime.offloadedLayers}/${runtime.totalLayers}, cudaModelMib=${Math.round(runtime.cudaModelMib || 0)}). Check the CUDA build and available VRAM in data/server.log.`;
  }
  if (runtime.freeVramMib != null && runtime.totalCudaMib > runtime.freeVramMib) {
    return `TwIL exceeds available VRAM (${Math.round(runtime.totalCudaMib)} MiB > ${Math.round(runtime.freeVramMib)} MiB free). Free GPU memory or reduce context size.`;
  }
  return null;
}

module.exports = { matches, launchArgs, effectiveContextSize, configureEnv, offloadError };
