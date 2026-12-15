'use strict';
const fs = require('fs');
const path = require('path');
const twil = require('./twil');

const DEFAULT_NON_MOE_GPU_MIB = 1266.3;
const DEFAULT_CORE_LAYER_MIB = 546.75;
const DEFAULT_CORE_START = 6;
const DEFAULT_CORE_END = 18;
const DEFAULT_TOTAL_LAYERS = 24;
const DEFAULT_SAFETY_MIB = 250;
const DSPARK_BF16_MIB = 702 + 72; // 702 MiB BF16 weights + 72 MiB hidden-state taps
const DSPARK_MIN_CORE_N = 6;
const RECURRENT_SNAPSHOT_MIB = 15; // short_conv recurrent state snapshots (incl. n_rs_seq rollback)

const NGRAM_SPEC_ARGS = Object.freeze([
  '--spec-type', 'ngram-mod',
  '--spec-ngram-mod-n-match', '12',
  '--spec-ngram-mod-n-min', '3',
  '--spec-ngram-mod-n-max', '3',
]);

const DSPARK_SPEC_PREFIX_ARGS = Object.freeze([
  '--spec-type', 'ngram-mod,draft-dspark',
]);

const DSPARK_SPEC_SUFFIX_ARGS = Object.freeze([
  '-ngld', 'all',
  '--spec-draft-n-ubatch', '64',
  '--spec-draft-n-max', '3',
  '--spec-draft-n-min', '0',
  '--spec-draft-p-min', '0',
  '--spec-draft-sampling', 'greedy',
  '--spec-ngram-mod-n-match', '12',
  '--spec-ngram-mod-n-min', '3',
  '--spec-ngram-mod-n-max', '3',
]);

// Flags owned by the Inkling 2 Mini lossless profile (never imported from generic extra_args).
const MANAGED_FLAGS = new Set([
  '-m', '--model', '--host', '--port', '-c', '--ctx-size', '-np', '--parallel',
  '-t', '--threads', '-tb', '--threads-batch', '-ngl', '--gpu-layers', '--n-gpu-layers',
  '-fit', '--fit', '-fitt', '--fit-target', '-fitc', '--fit-ctx',
  '-fa', '--flash-attn', '-ctk', '--cache-type-k', '-ctv', '--cache-type-v',
  '-b', '--batch-size', '-ub', '--ubatch-size', '-lm', '--load-mode',
  '--op-offload', '--no-op-offload', '-ot', '--override-tensor',
  '-dev', '--device', '-cmoe', '--cpu-moe', '-ncmoe', '--n-cpu-moe',
  '--metrics', '--no-ui', '--jinja', '--reasoning', '--mmproj',
  '--spec-type', '--spec-draft-n-max', '--spec-draft-n-min', '--spec-draft-p-min',
  '--spec-draft-n-ubatch', '--spec-draft-sampling',
  '--spec-ngram-mod-n-match', '--spec-ngram-mod-n-min', '--spec-ngram-mod-n-max',
  '--spec-ngram-simple-size-n', '--spec-ngram-simple-size-m',
  '-md', '--model-draft', '-ngld', '--gpu-layers-draft',
  '--moe-cache-mib', '--moe-cache-cpu-share', '--cache-reuse',
]);

const BOOLEAN_MANAGED_FLAGS = new Set([
  '--op-offload', '--no-op-offload', '-cmoe', '--cpu-moe',
  '--metrics', '--no-ui', '--jinja',
]);

function ceilTo256(n) {
  const v = Math.max(0, Number(n) || 0);
  return Math.ceil(v / 256) * 256;
}

function normalizeSpecMode(mode) {
  const s = String(mode == null ? 'ngram' : mode).trim().toLowerCase();
  if (s === 'off' || s === 'none' || s === 'false' || s === '0') return 'off';
  if (s === 'auto') return 'auto';
  if (s === 'dspark') return 'dspark';
  return 'ngram';
}

/**
 * Detect Inkling 2 Mini via GGUF metadata first (`architecture === 'inkling2_loop'`)
 * with filename fallback (`/inkling.*2.*mini/i`). Always false for TwIL or DSpark drafters.
 */
function matches(meta, modelPath) {
  if (typeof meta === 'string' && modelPath === undefined) {
    modelPath = meta;
    meta = null;
  }
  if (modelPath && twil.matches(modelPath)) return false;
  const base = path.win32.basename(modelPath || '');
  if (/^dspark[-_]?inkling/i.test(base)) return false;

  const arch = meta && typeof meta === 'object' ? String(meta.architecture || '').toLowerCase() : '';
  if (arch === 'inkling2_loop') return true;
  return /inkling.*2.*mini/i.test(base);
}

/**
 * Exact hybrid iSWA unquantized F16 KV cache size (MiB) for Inkling 2 Mini:
 * 8 full-attention + 40 SWA virtual layers (4096 B/tok/layer in F16) + 15 MiB recurrent snapshots.
 */
function estimateF16KvMib(ctx = 8192, ubatch = 256) {
  const c = Math.max(256, Number(ctx) || 8192);
  const ub = Math.max(1, Number(ubatch) || 256);
  const swaCells = ceilTo256(1024 + ub);
  const kvBytes = (8 * c + 40 * swaCells) * 4096;
  return Math.round((kvBytes / 1048576 + RECURRENT_SNAPSHOT_MIB) * 10) / 10;
}

/**
 * Calibrated GP104 compute + CUDA runtime overhead (MiB) vs ubatch and --op-offload.
 * Derived from measured GTX 1070 Ti WDDM anchors (A5/A6/A8/A19/A21/A28).
 */
function estimateComputeMib(ubatch = 256, opOffload = true) {
  const ub = Math.max(1, Number(ubatch) || 256);
  const base = opOffload ? 690 : 291;
  return Math.round(base + 0.237 * ub);
}

/**
 * Build exact `-ot` CPU MoE override rules for Inkling 2 Mini:
 * pins `token_embd.weight` + prelude [0..coreStart-1] + uncached core [coreStart+coreN..coreEnd-1]
 * + epilogue [coreEnd..totalLayers-1] to CPU, leaving `coreN` looped core banks permanently on GPU.
 */
function buildMoeOt(coreN, layout = null) {
  const coreStart = layout && layout.coreStart != null ? Number(layout.coreStart) : DEFAULT_CORE_START;
  const coreEnd = layout && layout.coreEnd != null ? Number(layout.coreEnd) : DEFAULT_CORE_END;
  const maxCore = Math.max(1, layout && layout.coreLayers > 0 ? Number(layout.coreLayers) : (coreEnd - coreStart));
  const totalLayers = Math.max(coreEnd, layout && layout.totalLayers > 0 ? Number(layout.totalLayers) : DEFAULT_TOTAL_LAYERS);
  const n = Math.max(0, Math.min(maxCore, Math.floor(Number.isFinite(Number(coreN)) ? Number(coreN) : 0)));

  if (n === 0) {
    return 'blk\\.\\d+\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU';
  }
  const gpuEnd = coreStart + n;
  const cpuLayers = [];
  for (let i = 0; i < totalLayers; i++) {
    if (i < coreStart || i >= gpuEnd) cpuLayers.push(i);
  }
  if (cpuLayers.length === 0) {
    return 'token_embd\\.weight=CPU';
  }
  return `blk\\.(${cpuLayers.join('|')})\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU`;
}

/**
 * Locate an optional BF16 DSpark sidecar GGUF (`dspark*inkling*.gguf`) beside the model
 * or in a sibling `models/` directory.
 */
function findDsparkDraft(modelPath) {
  if (!modelPath) return null;
  const modelDir = path.dirname(modelPath);
  const siblingModels = path.join(path.dirname(modelDir), 'models');
  const dirs = [modelDir];
  if (path.resolve(siblingModels).toLowerCase() !== path.resolve(modelDir).toLowerCase()) {
    dirs.push(siblingModels);
  }
  for (const dir of dirs) {
    try {
      if (!fs.existsSync(dir)) continue;
      const matchesList = fs.readdirSync(dir)
        .filter((f) => /^dspark[-_]?inkling.*\.gguf$/i.test(f))
        .sort((a, b) => {
          const aBf = /bf16|f16/i.test(a) ? 0 : 1;
          const bBf = /bf16|f16/i.test(b) ? 0 : 1;
          if (aBf !== bBf) return aBf - bBf;
          return a.localeCompare(b);
        });
      if (matchesList.length > 0) {
        return path.join(dir, matchesList[0]);
      }
    } catch {
      /* ignore unreadable directory */
    }
  }
  return null;
}

/**
 * Select the 100%-lossless GPU placement plan for Inkling 2 Mini.
 * HARD INVARIANT: `kvType` is always `'f16'` (unquantized). Zero lossy flags are emitted.
 */
function chooseGpuPlan({
  freeVramMib = null,
  ctx = 8192,
  layout = null,
  dsparkPath = null,
  specMode = 'ngram',
} = {}) {
  const ctxNum = Math.max(256, Number(ctx) || 8192);
  const ubatch = 256;
  const batch = 256;
  const safetyMib = DEFAULT_SAFETY_MIB;
  const nonMoeGpuMib = layout && layout.nonMoeGpuMib > 0 ? Number(layout.nonMoeGpuMib) : DEFAULT_NON_MOE_GPU_MIB;
  const coreLayerMib = layout && layout.coreMoeLayerMib > 0 ? Number(layout.coreMoeLayerMib) : DEFAULT_CORE_LAYER_MIB;
  const coreStart = layout && layout.coreStart != null ? Number(layout.coreStart) : DEFAULT_CORE_START;
  const coreEnd = layout && layout.coreEnd != null ? Number(layout.coreEnd) : DEFAULT_CORE_END;
  const maxCore = Math.max(1, layout && layout.coreLayers > 0 ? Number(layout.coreLayers) : (coreEnd - coreStart));
  const kvMib = estimateF16KvMib(ctxNum, ubatch);
  const reqSpec = normalizeSpecMode(specMode);

  const compOn = estimateComputeMib(ubatch, true);
  const compOff = estimateComputeMib(ubatch, false);

  const evalPair = (availVram, extraReservedMib = 0) => {
    const budgetOn = availVram - safetyMib - nonMoeGpuMib - kvMib - compOn - extraReservedMib;
    const budgetOff = availVram - safetyMib - nonMoeGpuMib - kvMib - compOff - extraReservedMib;
    const coreOn = Math.max(0, Math.min(maxCore, Math.floor(budgetOn / coreLayerMib)));
    const coreOff = Math.max(0, Math.min(maxCore, Math.floor(budgetOff / coreLayerMib)));
    // Prefer --no-op-offload only when reclaiming the ~399 MiB #33256 staging buffer unlocks
    // strictly more static looped-core layers; otherwise keep --op-offload for faster prefill.
    if (coreOff > coreOn) {
      return { coreN: coreOff, opOffload: false, computeMib: compOff };
    }
    return { coreN: coreOn, opOffload: true, computeMib: compOn };
  };

  const free = freeVramMib != null && Number.isFinite(Number(freeVramMib)) && Number(freeVramMib) > 0
    ? Number(freeVramMib)
    : null;

  let chosen;
  let useDspark = false;
  const wantsDspark = (reqSpec === 'auto' || reqSpec === 'dspark') && Boolean(dsparkPath);

  if (free == null) {
    // Safe fallback when pre-launch VRAM telemetry is unavailable.
    const fallbackCore = Math.min(maxCore, 6);
    chosen = { coreN: fallbackCore, opOffload: true, computeMib: compOn };
  } else {
    if (wantsDspark) {
      const dsPair = evalPair(free, DSPARK_BF16_MIB);
      if (dsPair.coreN >= DSPARK_MIN_CORE_N) {
        chosen = dsPair;
        useDspark = true;
      }
    }
    if (!chosen) {
      chosen = evalPair(free, 0);
    }
  }

  const effectiveSpecMode = reqSpec === 'off'
    ? 'off'
    : (useDspark ? 'dspark' : 'ngram');
  const dsparkMib = useDspark ? DSPARK_BF16_MIB : 0;
  const estCudaMib = Math.round(nonMoeGpuMib + chosen.coreN * coreLayerMib + kvMib + chosen.computeMib + dsparkMib);

  return {
    kvType: 'f16',
    ubatch,
    batch,
    opOffload: chosen.opOffload,
    coreN: chosen.coreN,
    maxCore,
    coreStart,
    coreEnd,
    useDspark,
    specMode: effectiveSpecMode,
    nonMoeGpuMib,
    coreLayerMib,
    kvMib,
    computeMib: chosen.computeMib,
    dsparkMib,
    safetyMib,
    estCudaMib,
    freeVramMib: free,
    moeOt: buildMoeOt(chosen.coreN, layout),
  };
}

/**
 * Emit 100%-lossless llama-server CLI arguments for Inkling 2 Mini.
 */
function launchArgs({
  modelPath,
  mmprojPath = null,
  settings = {},
  port,
  host = '127.0.0.1',
  plan,
  dsparkPath = null,
  specMode,
} = {}) {
  const ctx = Math.max(256, Number(settings.context_size) || 8192);
  const threads = Number(settings.threads) > 0 ? Number(settings.threads) : 8;
  const effectivePort = port != null ? port : (settings.llama_port || 8081);
  const reqSpec = normalizeSpecMode(specMode !== undefined ? specMode : settings.inkling2_spec_mode);
  const activePlan = plan || chooseGpuPlan({ ctx, dsparkPath, specMode: reqSpec });

  const args = [
    '-m', modelPath,
    '--host', String(host || '127.0.0.1'),
    '--port', String(effectivePort),
    '-c', String(ctx),
    '-np', '1',
    '-t', String(threads),
    '--poll', '100',
    '-ngl', '99',
    '-fit', 'off',
    '-fa', 'on',
    '-ctk', 'f16',
    '-ctv', 'f16',
    '-b', String(activePlan.batch || 256),
    '-ub', String(activePlan.ubatch || 256),
    '--load-mode', 'none',
    activePlan.opOffload ? '--op-offload' : '--no-op-offload',
    '-ot', activePlan.moeOt,
    '--metrics',
    '--no-ui',
    '--jinja',
  ];

  if (settings.reasoning) {
    args.push('--reasoning', String(settings.reasoning));
  }
  if (mmprojPath) {
    args.push('--mmproj', mmprojPath);
  }

  // Speculative decoding (100% lossless exact verification).
  const useDspark = (reqSpec === 'auto' || reqSpec === 'dspark') && Boolean(activePlan.useDspark) && Boolean(dsparkPath);
  if (reqSpec === 'off') {
    // Strict T=1 decode: no --spec-type flag.
  } else if (useDspark) {
    args.push(...DSPARK_SPEC_PREFIX_ARGS, '-md', dsparkPath, ...DSPARK_SPEC_SUFFIX_ARGS);
  } else {
    args.push(...NGRAM_SPEC_ARGS);
  }

  // Forward only safe, unmanaged extra_args (e.g. --reasoning-format, --checkpoint-min-step).
  const extras = Array.isArray(settings.extra_args) ? settings.extra_args : [];
  let hasReasonFmt = false;
  let hasCms = false;
  for (let i = 0; i < extras.length; i++) {
    const raw = String(extras[i]);
    const eqIdx = raw.indexOf('=');
    const flagName = eqIdx >= 0 ? raw.slice(0, eqIdx) : raw;
    if (MANAGED_FLAGS.has(flagName)) {
      if (eqIdx < 0 && !BOOLEAN_MANAGED_FLAGS.has(flagName) && i + 1 < extras.length) {
        const next = String(extras[i + 1]);
        if (!next.startsWith('-') || /^-\d+(?:\.\d+)?$/.test(next)) i++;
      }
      continue;
    }
    if (flagName === '--reasoning-format') hasReasonFmt = true;
    if (flagName === '-cms' || flagName === '--checkpoint-min-step') hasCms = true;
    args.push(raw);
  }
  if (!hasReasonFmt) args.push('--reasoning-format', 'deepseek');
  if (!hasCms) args.push('--checkpoint-min-step', '512');

  return args;
}

/**
 * Configure 100%-lossless GP104 CUDA & WDDM environment variables for Inkling 2 Mini,
 * stripping any inherited TwIL or legacy lossy variables so they can never leak.
 */
function configureEnv(env) {
  for (const key of Object.keys(env)) {
    if (
      /^(GGML_CUDA_TWIL_|GGML_CUDA_DISABLE_GRAPHS$|GGML_CUDA_DISABLE_FUSION$|GGML_CUDA_CACHE_SAME_STREAM$|LLAMA_MOE_DECODE_K|LLAMA_MOE_CACHE_|LLAMA_OUTPUT_SHORTLIST_K$|LLAMA_INKLING_LOOP_PASSES$|LLAMA_INKLING_SKIP_MOE_PASS0$|LLAMA_ARG_SPEC_TYPE$)/i.test(key)
    ) {
      delete env[key];
    }
  }
  env.GGML_CUDA_ALLOW_PASCAL_GRAPHS = '1';
  env.GGML_CUDA_ALLOW_PASCAL_FUSION = '1';
  env.GGML_CUDA_WDDM_SPIN_US = '2000';
  env.GGML_SCHED_HOST_PREFETCH = '0';
  return env;
}

module.exports = {
  DEFAULT_NON_MOE_GPU_MIB,
  DEFAULT_CORE_LAYER_MIB,
  DEFAULT_SAFETY_MIB,
  DSPARK_BF16_MIB,
  DSPARK_MIN_CORE_N,
  matches,
  normalizeSpecMode,
  estimateF16KvMib,
  estimateComputeMib,
  buildMoeOt,
  findDsparkDraft,
  chooseGpuPlan,
  launchArgs,
  configureEnv,
};
