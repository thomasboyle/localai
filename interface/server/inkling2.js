'use strict';
const fs = require('fs');
const path = require('path');
const twil = require('./twil');

const DEFAULT_NON_MOE_GPU_MIB = 1266.3;
const DEFAULT_CORE_LAYER_MIB = 546.75;
const DEFAULT_SLOT_MIB = 4.2715;
const DEFAULT_CORE_START = 6;
const DEFAULT_CORE_END = 18;
const DEFAULT_TOTAL_LAYERS = 24;
const DEFAULT_WDDM_SAFETY_MIB = 400;
const DEFAULT_SAFETY_MIB = DEFAULT_WDDM_SAFETY_MIB;
const DEFAULT_FALLBACK_SAFE_CAP_MIB = 5500;
const DEFAULT_DYN12_UBATCH = 1024;
const DEFAULT_DYN12_BATCH = 2048;
const DEFAULT_DYN12_MIN_CACHE_MIB = 1536;
const DEFAULT_DYN12_BORROW_MIB = 510;
const DSPARK_BF16_MIB = 702 + 72; // 702 MiB BF16 weights + 72 MiB hidden-state taps
const DSPARK_MIN_CORE_N = 6;
const DSPARK_MIN_CACHE_MIB = 2048;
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
function estimateF16KvMib(ctx = 8192, ubatch = DEFAULT_DYN12_UBATCH) {
  const c = Math.max(256, Number(ctx) || 8192);
  const ub = Math.max(1, Number(ubatch) || DEFAULT_DYN12_UBATCH);
  const swaCells = ceilTo256(1024 + ub);
  const kvBytes = (8 * c + 40 * swaCells) * 4096;
  return Math.round((kvBytes / 1048576 + RECURRENT_SNAPSHOT_MIB) * 10) / 10;
}

/**
 * Calibrated GP104 WDDM compute + CUDA runtime (+ optional Pascal CUDA graph pool) overhead (MiB).
 * Anchored directly to measured GTX 1070 Ti Windows 11 WDDM Dedicated telemetry (A6/A8/A18/A19/A21/A38/A39).
 */
function estimateComputeMib(ubatch = DEFAULT_DYN12_UBATCH, opOffload = true, pascalGraphs = true) {
  const ub = Math.max(1, Number(ubatch) || DEFAULT_DYN12_UBATCH);
  const graphMib = pascalGraphs ? 100 : 0;
  if (opOffload) {
    return Math.round(727 + 0.196 * ub + graphMib);
  }
  return Math.round(300 + 0.11 * ub + graphMib);
}

/**
 * Zero-spill Windows 11 WDDM safe process VRAM ceiling (MiB).
 * Reserves 400 MiB below pre-launch free VRAM (covering desktop/DWM spikes) and caps at 88% of total VRAM.
 */
function safeWddmCapMib(freeVramMib = null, totalVramMib = null, safetyMib = DEFAULT_WDDM_SAFETY_MIB) {
  const free = freeVramMib != null && Number.isFinite(Number(freeVramMib)) && Number(freeVramMib) > 0
    ? Number(freeVramMib)
    : null;
  const total = totalVramMib != null && Number.isFinite(Number(totalVramMib)) && Number(totalVramMib) > 0
    ? Number(totalVramMib)
    : null;
  const byTotal = total != null ? Math.floor(total * 0.88) : Infinity;
  if (free == null) {
    return Math.min(DEFAULT_FALLBACK_SAFE_CAP_MIB, byTotal);
  }
  return Math.max(0, Math.min(free - safetyMib, byTotal));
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
 *
 * Default `mode: 'dyn12'` covers ALL 12 looped core banks (`blk.6..17`) inside 8 GiB WDDM VRAM via
 * deduplicated `#33963` in-graph MoE caching + `#33473` borrowed `-ub 1024 --op-offload` prefill scratch
 * (auto-promoting to static `core12` on >=16 GiB GPUs where all 12 core banks fit statically).
 */
function chooseGpuPlan({
  freeVramMib = null,
  totalVramMib = null,
  ctx = 8192,
  layout = null,
  dsparkPath = null,
  specMode = 'ngram',
  mode = 'dyn12',
} = {}) {
  const ctxNum = Math.max(256, Number(ctx) || 8192);
  const ubatch = DEFAULT_DYN12_UBATCH;
  const batch = DEFAULT_DYN12_BATCH;
  const safetyMib = DEFAULT_WDDM_SAFETY_MIB;
  const nonMoeGpuMib = layout && layout.nonMoeGpuMib > 0 ? Number(layout.nonMoeGpuMib) : DEFAULT_NON_MOE_GPU_MIB;
  const coreLayerMib = layout && layout.coreMoeLayerMib > 0 ? Number(layout.coreMoeLayerMib) : DEFAULT_CORE_LAYER_MIB;
  const slotMib = coreLayerMib > 0 ? (coreLayerMib / 128) : DEFAULT_SLOT_MIB;
  const coreStart = layout && layout.coreStart != null ? Number(layout.coreStart) : DEFAULT_CORE_START;
  const coreEnd = layout && layout.coreEnd != null ? Number(layout.coreEnd) : DEFAULT_CORE_END;
  const maxCore = Math.max(1, layout && layout.coreLayers > 0 ? Number(layout.coreLayers) : (coreEnd - coreStart));
  const kvMib = estimateF16KvMib(ctxNum, ubatch);
  const computeMib = estimateComputeMib(ubatch, true, true);
  const reqSpec = normalizeSpecMode(specMode);
  const reqMode = String(mode || 'dyn12').trim().toLowerCase() === 'static' ? 'static' : 'dyn12';

  const free = freeVramMib != null && Number.isFinite(Number(freeVramMib)) && Number(freeVramMib) > 0
    ? Number(freeVramMib)
    : null;
  const total = totalVramMib != null && Number.isFinite(Number(totalVramMib)) && Number(totalVramMib) > 0
    ? Number(totalVramMib)
    : null;
  const safeCap = safeWddmCapMib(free, total, safetyMib);

  const wantsDspark = (reqSpec === 'auto' || reqSpec === 'dspark') && Boolean(dsparkPath);
  const calcBudget = (extraReserved = 0) => safeCap - nonMoeGpuMib - kvMib - computeMib - extraReserved;
  const floor64 = (mib) => Math.max(0, Math.floor(mib / 64) * 64);

  let useDspark = false;
  let activeMode = reqMode;
  let coreN = 0;
  let moeCacheMib = 0;
  let moeCacheCpuShare = 0.0;
  let estBorrowMib = 0;
  let estSlotsPerBank = 0;

  const tryStatic = (extraReserved = 0) => {
    const budget = calcBudget(extraReserved);
    return Math.max(0, Math.min(maxCore, Math.floor(budget / coreLayerMib)));
  };

  if (reqMode === 'static') {
    if (wantsDspark) {
      const dsCore = tryStatic(DSPARK_BF16_MIB);
      if (dsCore >= DSPARK_MIN_CORE_N) {
        useDspark = true;
        coreN = dsCore;
      }
    }
    if (!useDspark) {
      coreN = tryStatic(0);
    }
    estSlotsPerBank = Math.round((coreN / maxCore) * 128);
  } else {
    // High-VRAM auto-promotion: if all 12 core banks fit statically inside safeCap, skip cache overhead.
    const fullStaticNoDs = tryStatic(0);
    const fullStaticDs = wantsDspark ? tryStatic(DSPARK_BF16_MIB) : 0;
    if (wantsDspark && fullStaticDs >= maxCore) {
      useDspark = true;
      activeMode = 'static';
      coreN = maxCore;
      estSlotsPerBank = 128;
    } else if (!wantsDspark && fullStaticNoDs >= maxCore) {
      activeMode = 'static';
      coreN = maxCore;
      estSlotsPerBank = 128;
    } else {
      let dedCache = 0;
      if (wantsDspark) {
        const dsDed = floor64(calcBudget(DSPARK_BF16_MIB));
        if (dsDed >= DSPARK_MIN_CACHE_MIB) {
          useDspark = true;
          dedCache = dsDed;
        }
      }
      if (!useDspark) {
        dedCache = floor64(calcBudget(0));
      }
      if (dedCache >= DEFAULT_DYN12_MIN_CACHE_MIB) {
        activeMode = 'dyn12';
        coreN = 0;
        moeCacheMib = dedCache;
        moeCacheCpuShare = 0.0;
        estBorrowMib = DEFAULT_DYN12_BORROW_MIB;
        estSlotsPerBank = Math.min(128, Math.floor(((dedCache + estBorrowMib) / slotMib) / maxCore));
      } else {
        // Tiny-VRAM fallback: safe non-spilling static coreN with --op-offload -ub 1024
        activeMode = 'static';
        useDspark = false;
        coreN = tryStatic(0);
        estSlotsPerBank = Math.round((coreN / maxCore) * 128);
      }
    }
  }

  const effectiveSpecMode = reqSpec === 'off'
    ? 'off'
    : (useDspark ? 'dspark' : 'ngram');
  const dsparkMib = useDspark ? DSPARK_BF16_MIB : 0;
  const estCudaMib = Math.round(nonMoeGpuMib + coreN * coreLayerMib + moeCacheMib + kvMib + computeMib + dsparkMib);

  return {
    mode: activeMode,
    kvType: 'f16',
    ubatch,
    batch,
    opOffload: true,
    coreN,
    maxCore,
    coreStart,
    coreEnd,
    moeCacheMib,
    moeCacheCpuShare,
    estBorrowMib,
    estSlotsPerBank,
    useDspark,
    specMode: effectiveSpecMode,
    nonMoeGpuMib,
    coreLayerMib,
    kvMib,
    computeMib,
    dsparkMib,
    safetyMib,
    safeWddmCapMib: safeCap,
    estCudaMib,
    freeVramMib: free,
    totalVramMib: total,
    moeOt: buildMoeOt(coreN, layout),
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
  const threadsBatch = Number(settings.threads_batch) > 0 ? Number(settings.threads_batch) : Math.max(16, threads);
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
    '-tb', String(threadsBatch),
    '--poll', '100',
    '-ngl', '99',
    '-fit', 'off',
    '-fa', 'on',
    '-ctk', 'f16',
    '-ctv', 'f16',
    '-b', String(activePlan.batch || DEFAULT_DYN12_BATCH),
    '-ub', String(activePlan.ubatch || DEFAULT_DYN12_UBATCH),
    '--load-mode', 'none',
    activePlan.opOffload ? '--op-offload' : '--no-op-offload',
    '-ot', activePlan.moeOt,
    '--metrics',
    '--no-ui',
    '--jinja',
  ];

  if (activePlan.mode === 'dyn12' && activePlan.moeCacheMib != null && activePlan.moeCacheMib !== 0) {
    const share = activePlan.moeCacheCpuShare != null ? Number(activePlan.moeCacheCpuShare) : 0.0;
    args.push(
      '--moe-cache-mib', String(activePlan.moeCacheMib),
      '--moe-cache-cpu-share', share === 0 ? '0.0' : String(share),
    );
  }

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
 * Configure 100%-lossless GP104 CUDA, WDDM, and dyn12 #33963/#33473 environment variables
 * for Inkling 2 Mini, stripping any inherited TwIL or legacy lossy variables so they can never leak.
 */
function configureEnv(env, _opts = null) {
  for (const key of Object.keys(env)) {
    if (
      /^(GGML_CUDA_TWIL_|GGML_CUDA_DISABLE_GRAPHS$|GGML_CUDA_DISABLE_FUSION$|LLAMA_MOE_DECODE_K|LLAMA_MOE_DYN_|LLAMA_MOE_CACHE_AFFINITY_BONUS$|LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM$|LLAMA_MOE_CACHE_FAST_WARM_ROUTE$|LLAMA_OUTPUT_SHORTLIST_K$|LLAMA_INKLING_LOOP_PASSES$|LLAMA_INKLING_SKIP_MOE_PASS0$|LLAMA_ARG_SPEC_TYPE$)/i.test(key)
    ) {
      delete env[key];
    }
  }
  env.GGML_CUDA_ALLOW_PASCAL_GRAPHS = '1';
  env.GGML_CUDA_ALLOW_PASCAL_FUSION = '1';
  env.GGML_CUDA_WDDM_SPIN_US = '2000';
  env.GGML_CUDA_D2H_STREAM = '0';
  env.GGML_SCHED_HOST_PREFETCH = '0';
  env.LLAMA_MOE_CACHE_LOOPED_ONLY = '1';
  env.LLAMA_MOE_CACHE_SINGLE_PASS = '1';
  env.GGML_CUDA_CACHE_SAME_STREAM = '1';
  env.LLAMA_MOE_CACHE_BORROW_TOKENS = '4';
  env.GGML_CUDA_CACHE_FILL_BLOCKS = '6';
  return env;
}

module.exports = {
  DEFAULT_NON_MOE_GPU_MIB,
  DEFAULT_CORE_LAYER_MIB,
  DEFAULT_SLOT_MIB,
  DEFAULT_WDDM_SAFETY_MIB,
  DEFAULT_SAFETY_MIB,
  DEFAULT_FALLBACK_SAFE_CAP_MIB,
  DEFAULT_DYN12_UBATCH,
  DEFAULT_DYN12_BATCH,
  DEFAULT_DYN12_MIN_CACHE_MIB,
  DEFAULT_DYN12_BORROW_MIB,
  DSPARK_BF16_MIB,
  DSPARK_MIN_CORE_N,
  DSPARK_MIN_CACHE_MIB,
  matches,
  normalizeSpecMode,
  estimateF16KvMib,
  estimateComputeMib,
  safeWddmCapMib,
  buildMoeOt,
  findDsparkDraft,
  chooseGpuPlan,
  launchArgs,
  configureEnv,
};
