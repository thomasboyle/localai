'use strict';
const fs = require('fs');
const path = require('path');

const GGUF_FIXED_SIZES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

// GGML tensor type id -> [blockSize, typeSizeBytes] for exact header-only tensor byte accounting.
const GGML_TYPE_SIZES = {
  0: [1, 4],     // F32
  1: [1, 2],     // F16
  2: [32, 18],   // Q4_0
  3: [32, 20],   // Q4_1
  6: [32, 22],   // Q5_0
  7: [32, 24],   // Q5_1
  8: [32, 34],   // Q8_0
  9: [32, 36],   // Q8_1
  10: [256, 84],  // Q2_K
  11: [256, 110], // Q3_K
  12: [256, 144], // Q4_K
  13: [256, 176], // Q5_K
  14: [256, 210], // Q6_K
  15: [256, 292], // Q8_K
  16: [256, 66],  // IQ2_XXS
  17: [256, 74],  // IQ2_XS
  18: [256, 98],  // IQ3_XXS
  19: [256, 50],  // IQ1_S
  20: [32, 18],   // IQ4_NL
  21: [256, 110], // IQ3_S
  22: [256, 82],  // IQ2_S
  23: [256, 136], // IQ4_XS
  24: [1, 1],     // I8
  25: [1, 2],     // I16
  26: [1, 4],     // I32
  27: [1, 8],     // I64
  28: [1, 8],     // F64
  29: [256, 56],  // IQ1_M
  30: [1, 2],     // BF16
  34: [256, 54],  // TQ1_0
  35: [256, 66],  // TQ2_0
  39: [32, 17],   // MXFP4
  40: [16, 9],    // NVFP4
};

const META_CACHE_MAX = 64;
const metaCache = new Map(); // resolvedPath -> { size, mtimeMs, meta }

function clearCache() {
  metaCache.clear();
}

function readU64LE(buf, off) {
  return buf.readUInt32LE(off) + buf.readUInt32LE(off + 4) * 4294967296;
}

/**
 * Lightweight GGUF KV reader (header only). Used for layer/expert counts in the UI
 * and for auto GPU offload decisions — does not load tensors.
 * Reads incrementally from the file header instead of allocating 64 MiB upfront,
 * and caches parsed results keyed by (path, size, mtimeMs).
 */
function readGgufMeta(filePath, maxBytes = 64 * 1024 * 1024, { stat = null } = {}) {
  const st = stat || fs.statSync(filePath);
  const cacheKey = path.resolve(filePath);
  const cached = metaCache.get(cacheKey);
  if (cached && cached.size === st.size && cached.mtimeMs === st.mtimeMs) {
    return cached.meta;
  }

  const readCap = Math.min(maxBytes, st.size);
  const fd = fs.openSync(filePath, 'r');
  let buf = Buffer.allocUnsafe(Math.min(256 * 1024, readCap));
  let n = 0;

  function ensure(extra) {
    const req = o + extra;
    if (req <= n) return;
    if (req > readCap) throw new Error('GGUF header truncated (increase read window)');
    if (req > buf.length) {
      let nextCap = buf.length || 256 * 1024;
      while (nextCap < req) nextCap = Math.min(readCap, nextCap * 2);
      const nextBuf = Buffer.allocUnsafe(nextCap);
      if (n > 0) buf.copy(nextBuf, 0, 0, n);
      buf = nextBuf;
    }
    while (n < req) {
      const r = fs.readSync(fd, buf, n, buf.length - n, n);
      if (r <= 0) break;
      n += r;
    }
    if (n < req) throw new Error('GGUF header truncated (increase read window)');
  }

  let o = 0;
  try {
    ensure(24);
    if (buf.toString('utf8', 0, 4) !== 'GGUF') {
      throw new Error('not a GGUF file');
    }
    o = 4;
    const version = buf.readUInt32LE(o); o += 4;
    const nTensors = readU64LE(buf, o); o += 8;
    const nKV = readU64LE(buf, o); o += 8;

    function readStr() {
      if (o + 8 > n) ensure(8);
      const len = readU64LE(buf, o); o += 8;
      if (o + len > n) ensure(len);
      const s = buf.toString('utf8', o, o + len);
      o += len;
      return s;
    }
    function skipStrArray(al) {
      // Pre-size read window once for large tokenizer arrays instead of multiple grow+copy cycles.
      if (al > 1024) {
        const est = Math.min(readCap - o, al * 16);
        if (o + est > n) ensure(est);
      }
      for (let i = 0; i < al; i++) {
        if (o + 8 > n) ensure(8);
        const lo = (buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16) | (buf[o + 3] << 24)) >>> 0;
        const hi = buf[o + 4] | buf[o + 5] | buf[o + 6] | buf[o + 7];
        o += 8 + (hi === 0 ? lo : lo + buf.readUInt32LE(o + 4) * 4294967296);
      }
      if (o > n) ensure(0);
    }
    function skipVal(t) {
      const fixed = GGUF_FIXED_SIZES[t];
      if (fixed) {
        if (o + fixed > n) ensure(fixed);
        o += fixed;
        return;
      }
      if (t === 8) {
        if (o + 8 > n) ensure(8);
        const len = readU64LE(buf, o); o += 8;
        if (o + len > n) ensure(len);
        o += len;
        return;
      }
      if (t === 9) {
        if (o + 12 > n) ensure(12);
        const at = buf.readUInt32LE(o); o += 4;
        const al = readU64LE(buf, o); o += 8;
        const afixed = GGUF_FIXED_SIZES[at];
        if (afixed) {
          const bytes = al * afixed;
          if (o + bytes > n) ensure(bytes);
          o += bytes;
          return;
        }
        if (at === 8) {
          skipStrArray(al);
          return;
        }
        for (let i = 0; i < al; i++) skipVal(at);
        return;
      }
      throw new Error('unsupported GGUF type ' + t);
    }
    function readVal(t) {
      switch (t) {
        case 0: if (o + 1 > n) ensure(1); { const v = buf.readUInt8(o); o += 1; return v; }
        case 1: if (o + 1 > n) ensure(1); { const v = buf.readInt8(o); o += 1; return v; }
        case 2: if (o + 2 > n) ensure(2); { const v = buf.readUInt16LE(o); o += 2; return v; }
        case 3: if (o + 2 > n) ensure(2); { const v = buf.readInt16LE(o); o += 2; return v; }
        case 4: if (o + 4 > n) ensure(4); { const v = buf.readUInt32LE(o); o += 4; return v; }
        case 5: if (o + 4 > n) ensure(4); { const v = buf.readInt32LE(o); o += 4; return v; }
        case 6: if (o + 4 > n) ensure(4); { const v = buf.readFloatLE(o); o += 4; return v; }
        case 7: if (o + 1 > n) ensure(1); { const v = buf.readUInt8(o); o += 1; return !!v; }
        case 8: return readStr();
        case 9: {
          if (o + 12 > n) ensure(12);
          const at = buf.readUInt32LE(o); o += 4;
          const al = readU64LE(buf, o); o += 8;
          if (al > 256) {
            const afixed = GGUF_FIXED_SIZES[at];
            if (afixed) {
              const bytes = al * afixed;
              if (o + bytes > n) ensure(bytes);
              o += bytes;
              return null;
            }
            if (at === 8) {
              skipStrArray(al);
              return null;
            }
            for (let i = 0; i < al; i++) skipVal(at);
            return null;
          }
          const arr = new Array(al);
          for (let i = 0; i < al; i++) arr[i] = readVal(at);
          return arr;
        }
        case 10: if (o + 8 > n) ensure(8); { const v = readU64LE(buf, o); o += 8; return v; }
        case 11: if (o + 8 > n) ensure(8); { const v = buf.readBigInt64LE(o); o += 8; return Number(v); }
        case 12: if (o + 8 > n) ensure(8); { const v = buf.readDoubleLE(o); o += 8; return v; }
        default: throw new Error('unsupported GGUF type ' + t);
      }
    }

    const kv = {};
    for (let i = 0; i < nKV; i++) {
      const key = readStr();
      if (o + 4 > n) ensure(4);
      const t = buf.readUInt32LE(o); o += 4;
      if (key.startsWith('tokenizer.')) {
        skipVal(t);
      } else {
        kv[key] = readVal(t);
      }
    }

    const arch = kv['general.architecture'] || '';
    const p = arch ? arch + '.' : '';
    const blockCount = num(kv[p + 'block_count'] ?? kv['block_count']);
    const expertCount = num(kv[p + 'expert_count'] ?? kv['expert_count']);
    const expertUsed = num(kv[p + 'expert_used_count'] ?? kv['expert_used_count']);
    const emb = num(kv[p + 'embedding_length']);
    const ffn = num(kv[p + 'feed_forward_length']);
    const expertFfn = num(kv[p + 'expert_feed_forward_length']);
    const sharedExpertFfn = num(kv[p + 'expert_shared_feed_forward_length']);
    const nHead = num(kv[p + 'attention.head_count']);
    const nHeadKv = kv[p + 'attention.head_count_kv'];
    const keyLength = num(kv[p + 'attention.key_length']);
    const valueLength = num(kv[p + 'attention.value_length']);
    const slidingWindow = num(kv[p + 'attention.sliding_window']);
    const slidingWindowPattern = kv[p + 'attention.sliding_window_pattern']
      ?? kv[p + 'attention.full_attention_interval']
      ?? kv[p + 'full_attention_interval']
      ?? null;
    const ctxLen = num(kv[p + 'context_length']);
    const loopStart = num(kv[p + 'loop.start'] ?? kv[p + 'loop_start']);
    const loopEnd = num(kv[p + 'loop.end'] ?? kv[p + 'loop_end']);
    const loopCount = num(kv[p + 'loop.count'] ?? kv[p + 'loop_count'] ?? kv[p + 'num_loops'] ?? kv['num_loops']);
    const isMoE = Boolean(expertCount && expertCount > 0);

    // Optional tensor-table scan (header only) for exact dense vs per-layer MoE expert byte accounting.
    let tensorLayout = null;
    if (nTensors > 0 && nTensors <= 65536) {
      try {
        let totalTensorBytes = 0;
        let embeddingBytes = 0;
        let outputHeadBytes = 0;
        let mtpBytes = 0;
        let routedExpertsBytes = 0;
        const perLayerExpertBytes = {};
        const downBytes = {};
        let canSplit = arch === 'inkling2_loop';
        let parsedTensors = 0;
        for (let i = 0; i < nTensors; i++) {
          const tname = readStr();
          if (o + 4 > n) ensure(4);
          const nDims = buf.readUInt32LE(o); o += 4;
          if (nDims > 8) throw new Error('invalid tensor dims');
          if (o + nDims * 8 + 12 > n) ensure(nDims * 8 + 12);
          let nElems = 1;
          for (let d = 0; d < nDims; d++) {
            nElems *= readU64LE(buf, o);
            o += 8;
          }
          const ttype = buf.readUInt32LE(o); o += 4;
          o += 8; // tensor data offset
          const ti = GGML_TYPE_SIZES[ttype];
          const bytes = ti ? Math.ceil(nElems / ti[0]) * ti[1] : 0;
          if (!bytes) canSplit = false;
          totalTensorBytes += bytes;
          parsedTensors++;
          const low = tname.toLowerCase();
          if (low.includes('.nextn.') || low.startsWith('nextn.')) {
            mtpBytes += bytes;
          } else if (low.includes('token_embd') || low === 'embd.weight') {
            embeddingBytes += bytes;
          } else if (low === 'output.weight' || low === 'lm_head.weight' || low.startsWith('output.')) {
            outputHeadBytes += bytes;
          } else if (low.includes('_exps') || low.includes('.experts.')) {
            routedExpertsBytes += bytes;
            if (canSplit) {
              const projection = /^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\./.exec(tname);
              if (!projection) canSplit = false;
              else if (projection[2] === 'down') {
                const layer = projection[1];
                downBytes[layer] = (downBytes[layer] || 0) + bytes;
              }
            }
            const lm = /^blk\.(\d+)\./i.exec(tname);
            if (lm) {
              const li = Number(lm[1]);
              perLayerExpertBytes[li] = (perLayerExpertBytes[li] || 0) + bytes;
            }
          }
        }
        if (parsedTensors === nTensors && totalTensorBytes > 0) {
          const mib = (b) => Math.round((b / (1024 * 1024)) * 100) / 100;
          const perLayerExpertMib = {};
          for (const [k, v] of Object.entries(perLayerExpertBytes)) {
            perLayerExpertMib[k] = mib(v);
          }
          const denseNonEmbBytes = Math.max(0, totalTensorBytes - embeddingBytes - mtpBytes - routedExpertsBytes);
          tensorLayout = {
            totalTensorMib: mib(totalTensorBytes),
            embeddingMib: mib(embeddingBytes),
            outputHeadMib: mib(outputHeadBytes),
            hasSeparateOutputHead: outputHeadBytes > 0,
            denseNonEmbMib: mib(denseNonEmbBytes),
            routedExpertsMib: mib(routedExpertsBytes),
            perLayerExpertMib,
          };
          if (canSplit) {
            tensorLayout.perLayerDownMib = Object.fromEntries(Object.entries(downBytes).map(([i, bytes]) => [i, mib(bytes)]));
          }
        }
      } catch {
        // Synthetic or truncated header without tensor descriptors: keep KV metadata only.
        tensorLayout = null;
      }
    }

    const result = {
      version,
      nTensors,
      architecture: arch,
      name: kv['general.name'] || path.basename(filePath),
      sizeLabel: kv['general.size_label'] || null,
      blockCount,
      layers: blockCount,
      expertCount: expertCount || 0,
      expertUsed: expertUsed || 0,
      embeddingLength: emb,
      feedForwardLength: ffn,
      expertFeedForwardLength: expertFfn,
      expertSharedFeedForwardLength: sharedExpertFfn,
      headCount: nHead,
      headCountKv: nHeadKv,
      keyLength,
      valueLength,
      slidingWindow,
      slidingWindowPattern,
      contextLength: ctxLen,
      loopStart,
      loopEnd,
      loopCount,
      isMoE,
      tensorLayout,
      parameterCount: num(kv['general.parameter_count']),
    };

    if (metaCache.size >= META_CACHE_MAX) {
      metaCache.delete(metaCache.keys().next().value);
    }
    metaCache.set(cacheKey, {
      size: st.size,
      mtimeMs: st.mtimeMs,
      meta: result,
    });
    return result;
  } finally {
    fs.closeSync(fd);
  }
}

function num(v) {
  if (v == null) return null;
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (Array.isArray(v) && v.length > 0) {
    const vals = v.map(Number).filter((x) => Number.isFinite(x));
    if (vals.length > 0) return Math.round(vals.reduce((a, b) => a + b, 0) / vals.length);
  }
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

/** Rough bytes/weight for common GGUF quants (for VRAM estimates only). */
function bytesPerWeightFromName(name) {
  const n = String(name || '').toUpperCase();
  if (/\bQ8_0\b/.test(n)) return 1.0;
  if (/\bQ6_K\b/.test(n)) return 6.5 / 8;
  if (/\bQ5_K_M\b|\bQ5_K\b|\bQ5_0\b/.test(n)) return 5.5 / 8;
  if (/\bQ4_K_M\b|\bQ4_K_S\b|\bQ4_K\b|\bQ4_0\b|\bUD-Q4\b/.test(n)) return 4.5 / 8;
  if (/\bQ3_K\b/.test(n)) return 3.5 / 8;
  if (/\bIQ4\b/.test(n)) return 4.25 / 8;
  if (/\bIQ3\b/.test(n)) return 3.3 / 8;
  if (/\bF16\b|\bBF16\b/.test(n)) return 2.0;
  if (/\bF32\b/.test(n)) return 4.0;
  return 4.5 / 8;
}

/**
 * Estimate KV cache MiB for ctx tokens with given cache types.
 * ctk/ctv: 'f16' | 'q8_0' | 'q4_0' etc.
 */
function estimateKvMib(meta, ctx, ctk = 'f16', ctv = 'f16') {
  if (!meta || !meta.layers || !meta.embeddingLength || !meta.headCount) return null;
  let layers = meta.layers;
  if (meta.loopCount && meta.loopCount > 1) {
    if (meta.loopStart != null && meta.loopEnd != null && meta.loopEnd > meta.loopStart) {
      layers += (meta.loopCount - 1) * (meta.loopEnd - meta.loopStart);
    } else {
      // Whole-model looped transformer (e.g. Nanbeige4.3-3B: 22 physical layers x 2 loops = 44 KV layers).
      layers = meta.layers * meta.loopCount;
    }
  }
  const nHead = meta.headCount;
  const fallbackHeadDim = Math.max(1, Math.round(meta.embeddingLength / nHead));
  const keyDim = meta.keyLength || fallbackHeadDim;
  const valDim = meta.valueLength || keyDim;
  let nKv = meta.headCountKv;
  if (Array.isArray(nKv)) {
    nKv = nKv.reduce((a, b) => a + Number(b || 0), 0) / nKv.length;
  }
  nKv = Number(nKv);
  if (!Number.isFinite(nKv) || nKv <= 0) nKv = nHead;
  const bytesType = (t) => {
    const s = String(t || '').toLowerCase();
    if (s.includes('q8')) return 1;
    if (s.includes('q5')) return 0.75;
    if (s.includes('q4')) return 0.5;
    if (s.includes('f32')) return 4;
    return 2; // f16/bf16 default
  };
  let effCtx = ctx;
  if (meta.slidingWindow && meta.slidingWindow > 0 && meta.slidingWindow < ctx) {
    let fullFrac = 0.25;
    if (Array.isArray(meta.slidingWindowPattern) && meta.slidingWindowPattern.length > 0) {
      const swaCount = meta.slidingWindowPattern.filter(Boolean).length;
      fullFrac = Math.max(0, 1 - swaCount / meta.slidingWindowPattern.length);
    } else if (typeof meta.slidingWindowPattern === 'number' && meta.slidingWindowPattern > 1) {
      fullFrac = 1 / meta.slidingWindowPattern;
    }
    effCtx = fullFrac * ctx + (1 - fullFrac) * meta.slidingWindow;
  }
  const k = layers * nKv * keyDim * effCtx * bytesType(ctk);
  const v = layers * nKv * valDim * effCtx * bytesType(ctv);
  return Math.round((k + v) / (1024 * 1024));
}

function supportsInklingResidency(meta) {
  const layout = meta.tensorLayout;
  if (meta.architecture !== 'inkling2_loop' || meta.layers !== 24
    || meta.loopStart !== 6 || meta.loopEnd !== 18 || meta.loopCount !== 3
    || meta.expertCount !== 128 || meta.expertUsed !== 8 || meta.embeddingLength !== 2304
    || meta.slidingWindow !== 1024 || meta.keyLength !== 128 || meta.valueLength !== 128
    || !layout?.hasSeparateOutputHead || !layout.embeddingMib || !layout.perLayerDownMib) return false;
  for (let i = 0; i < meta.layers; i++) {
    const heads = Array.isArray(meta.headCountKv) ? meta.headCountKv[i] : meta.headCountKv;
    const down = layout.perLayerDownMib[i];
    if (heads !== 8 || !(down > 0 && down < layout.perLayerExpertMib[i])) return false;
  }
  return true;
}

/**
 * Plan core-first GPU expert placement for any looped MoE GGUF (loopCount > 1)
 * whose full weights exceed free VRAM. Looped core layers execute `loopCount`x
 * per token, so placing their experts on GPU before 1x outer layers yields up to
 * `loopCount`x more decode speedup per MiB of VRAM.
 *
 * Returns null when the model is not a looped MoE, already fits 100% in VRAM,
 * or free VRAM is unknown (caller falls back to `-ngl auto -fit on`).
 */
function planLoopedMoePlacement(meta, opts = {}) {
  if (!meta || !meta.isMoE || !meta.layers || !meta.expertCount) return null;
  if (!meta.loopCount || meta.loopCount <= 1 || meta.loopStart == null || meta.loopEnd == null) return null;
  const loopStart = Math.max(0, Math.floor(meta.loopStart));
  const loopEnd = Math.min(meta.layers, Math.floor(meta.loopEnd));
  const coreCount = loopEnd - loopStart;
  if (coreCount <= 0 || coreCount >= meta.layers) return null;

  const freeVramMib = Number(opts.freeVramMib);
  if (!Number.isFinite(freeVramMib) || freeVramMib <= 0) return null;

  const ctx = Number(opts.ctx) || 8192;
  const ctk = opts.ctk || 'f16';
  const ctv = opts.ctv || 'f16';
  const layout = meta.tensorLayout;
  const inklingResidency = opts.inklingResidency === true && ctk === 'f16' && ctv === 'f16'
    && supportsInklingResidency(meta);
  const cudaResidency = inklingResidency && opts.backend === 'cuda';
  const ubatchSize = inklingResidency ? 256 : Number(opts.ubatchSize) || 512;
  const requestedMargin = Number.isFinite(Number(opts.fitTargetMib)) ? Number(opts.fitTargetMib) : 256;
  const fitTargetMib = cudaResidency ? Math.max(400, requestedMargin) : requestedMargin;
  // Inkling Mini: 8 full + 40 windowed virtual layers, 4 KiB/cell and 15 MiB recurrent state.
  const kvMib = inklingResidency
    ? 15 + (8 * Math.ceil(ctx / 256) * 256 + 40 * (meta.slidingWindow + ubatchSize)) / 256
    : estimateKvMib(meta, ctx, ctk, ctv) || Math.round(ctx / 16);
  // GP104 --no-op-offload estimate: CUDA runtime + scratch + Pascal graph pool, separate from WDDM headroom.
  const computeAndDriverMib = cudaResidency
    ? Math.round(300 + 0.11 * ubatchSize + 100)
    : Math.round(380 + (Math.min(2048, ubatchSize) / 512) * 50);

  let denseNonEmbMib;
  let embeddingMib;
  let hasSeparateOutputHead;
  let perLayerMib;
  if (layout && layout.routedExpertsMib > 0) {
    denseNonEmbMib = layout.denseNonEmbMib;
    embeddingMib = layout.embeddingMib || 0;
    hasSeparateOutputHead = Boolean(layout.hasSeparateOutputHead);
    const avgLayer = layout.routedExpertsMib / meta.layers;
    perLayerMib = (i) => Number(layout.perLayerExpertMib?.[i]) || avgLayer;
  } else if (opts.fileSizeBytes && opts.fileSizeBytes > 0) {
    const fileMib = opts.fileSizeBytes / (1024 * 1024);
    const expertFrac = meta.expertFeedForwardLength ? 0.85 : 0.8;
    const avgLayer = (fileMib * expertFrac) / meta.layers;
    denseNonEmbMib = fileMib * (1 - expertFrac);
    embeddingMib = 0;
    hasSeparateOutputHead = false;
    perLayerMib = () => avgLayer;
  } else {
    return null;
  }

  let totalExpertsMib = 0;
  for (let i = 0; i < meta.layers; i++) totalExpertsMib += perLayerMib(i);

  // If the whole model fits in VRAM, let stock -ngl auto -fit on place 100% on GPU.
  const fullGpuNeedMib = denseNonEmbMib + embeddingMib + totalExpertsMib + kvMib + computeAndDriverMib + fitTargetMib;
  if (fullGpuNeedMib <= freeVramMib) return null;

  const baseBudgetWithEmb = freeVramMib - fitTargetMib - computeAndDriverMib - kvMib - denseNonEmbMib - embeddingMib;
  const baseBudgetNoEmb = baseBudgetWithEmb + embeddingMib;
  const expertCacheMib = cudaResidency ? (opts.expertCacheMib ?? 0) : 0;
  if (expertCacheMib !== 0) {
    // Even a single native group needs one token's slots, CPU-miss zero slots and an MMQ guard.
    const minMib = Math.ceil(totalExpertsMib * (2 * meta.expertUsed + 1) / (meta.layers * meta.expertCount));
    if (!Number.isInteger(expertCacheMib) || expertCacheMib < minMib || expertCacheMib > baseBudgetNoEmb) {
      throw new Error(`Inkling expert cache needs at least ${minMib} whole MiB; ${Math.max(0, Math.floor(baseBudgetNoEmb))} MiB available`);
    }
  }

  const packCoreCount = (budget) => {
    let used = 0;
    let count = 0;
    for (let i = loopStart; i < loopEnd; i++) {
      const sz = perLayerMib(i);
      if (used + sz <= budget) {
        used += sz;
        count++;
      } else {
        break;
      }
    }
    return { count, used };
  };

  const withEmb = packCoreCount(baseBudgetWithEmb);
  const withoutEmb = (hasSeparateOutputHead && embeddingMib > 0) ? packCoreCount(baseBudgetNoEmb) : withEmb;
  // Only trade the embedding for hot weights when --no-op-offload keeps the row lookup on CPU,
  // or as a last resort when no core layer would otherwise fit.
  const offloadEmbeddingToCpu = hasSeparateOutputHead && embeddingMib > 0
    && (inklingResidency || (withEmb.count === 0 && withoutEmb.count > 0));
  // The native cache needs complete host banks. Never reserve both static and cached copies.
  const chosen = expertCacheMib ? { count: 0, used: expertCacheMib } : (offloadEmbeddingToCpu ? withoutEmb : withEmb);
  if (!expertCacheMib && chosen.count <= 0) return null;

  const coreLayersGpu = [];
  for (let i = loopStart; i < loopStart + chosen.count; i++) coreLayersGpu.push(i);
  const gpuSet = new Set(coreLayersGpu);
  const overrides = [];
  if (offloadEmbeddingToCpu) {
    overrides.push('^token_embd\\.weight$=CPU');
  }
  // Split at most one bank, between the gated activation and down projection.
  // Keep gate/up together and place each projection's scales with its weights.
  const edge = loopStart + chosen.count;
  if (inklingResidency && !expertCacheMib && edge < loopEnd) {
    const remaining = baseBudgetNoEmb - chosen.used;
    const down = layout.perLayerDownMib[edge];
    const gateUp = perLayerMib(edge) - down;
    const keepGateUp = gateUp <= remaining && (gateUp >= down || down > remaining);
    if (keepGateUp || down <= remaining) {
      gpuSet.add(edge);
      chosen.used += keepGateUp ? gateUp : down;
      overrides.push(`^blk\\.${edge}\\.ffn_${keepGateUp ? 'down' : '(gate_up|gate|up)'}_exps\\.=CPU`);
    }
  }
  const cpuExpertLayers = [];
  for (let i = 0; i < meta.layers; i++) {
    if (!gpuSet.has(i)) cpuExpertLayers.push(i);
  }

  if (cpuExpertLayers.length > 0) {
    overrides.push(`^blk\\.(${cpuExpertLayers.join('|')})\\.ffn_.*_exps\\.=CPU`);
  }

  const projectedGpuMib = Math.round(
    denseNonEmbMib + (offloadEmbeddingToCpu ? 0 : embeddingMib) + chosen.used + kvMib + computeAndDriverMib
  );

  return {
    loopStart,
    loopEnd,
    loopCount: meta.loopCount,
    coreLayersGpu,
    cpuExpertLayers,
    inklingResidency,
    expertCacheMib,
    ubatchSize,
    offloadEmbeddingToCpu,
    overrides,
    kvMib,
    computeAndDriverMib,
    projectedGpuMib,
    freeVramMib: Math.round(freeVramMib),
  };
}

/**
 * When a dense (non-MoE) GGUF fits entirely in free VRAM, skip stock `-ngl auto -fit on`
 * and launch with `-ngl 999 -fit off` so all layers stay on GPU without fit probing.
 * Supports whole-model looped dense transformers (e.g. Nanbeige4.3-3B) using their
 * loop-expanded KV cache estimate, and can offload untied `token_embd.weight` (1-row lookup)
 * to CPU when doing so prevents WDDM spill on tight 8 GB cards.
 * Returns null when MoE, VRAM unknown, or the model does not fit.
 */
function planDenseFullGpuLaunch(meta, opts = {}) {
  if (!meta || meta.isMoE) return null;

  const freeVramMib = Number(opts.freeVramMib);
  if (!Number.isFinite(freeVramMib) || freeVramMib <= 0) return null;

  const ctx = Number(opts.ctx) || 8192;
  const ctk = opts.ctk || 'f16';
  const ctv = opts.ctv || 'f16';
  const ubatchSize = Number(opts.ubatchSize) || 512;
  const fitTargetMib = Number.isFinite(Number(opts.fitTargetMib)) ? Number(opts.fitTargetMib) : 256;
  const draftReserveMib = Number.isFinite(Number(opts.draftReserveMib)) && Number(opts.draftReserveMib) > 0
    ? Number(opts.draftReserveMib)
    : 0;
  const kvMib = estimateKvMib(meta, ctx, ctk, ctv) || Math.round(ctx / 16);
  const computeAndDriverMib = Math.round(380 + (Math.min(2048, ubatchSize) / 512) * 50);

  const layout = meta.tensorLayout;
  let denseNonEmbMib;
  let embeddingMib;
  let hasSeparateOutputHead = false;
  if (layout && (layout.denseNonEmbMib > 0 || layout.totalTensorMib > 0)) {
    denseNonEmbMib = layout.denseNonEmbMib || 0;
    embeddingMib = layout.embeddingMib || 0;
    hasSeparateOutputHead = Boolean(layout.hasSeparateOutputHead);
  } else if (opts.fileSizeBytes && opts.fileSizeBytes > 0) {
    const fileMib = opts.fileSizeBytes / (1024 * 1024);
    denseNonEmbMib = fileMib * 0.88;
    embeddingMib = 0;
  } else {
    return null;
  }

  const safetyMib = Number.isFinite(Number(opts.safetyMib)) ? Number(opts.safetyMib) : 128;
  const fullGpuNeedMib = denseNonEmbMib + embeddingMib + kvMib + computeAndDriverMib + fitTargetMib + draftReserveMib;
  if (fullGpuNeedMib + safetyMib <= freeVramMib) {
    return {
      fullGpuNeedMib,
      kvMib,
      computeAndDriverMib,
      draftReserveMib,
      offloadEmbeddingToCpu: false,
      overrides: [],
      freeVramMib: Math.round(freeVramMib),
    };
  }

  // Tight-VRAM rescue: untied token_embd.weight is a 1-row lookup/tok (~0.001 ms on CPU).
  if (hasSeparateOutputHead && embeddingMib > 0) {
    const needNoEmbMib = fullGpuNeedMib - embeddingMib;
    if (needNoEmbMib + safetyMib <= freeVramMib) {
      return {
        fullGpuNeedMib: needNoEmbMib,
        kvMib,
        computeAndDriverMib,
        draftReserveMib,
        offloadEmbeddingToCpu: true,
        overrides: ['^token_embd\\.weight$=CPU'],
        freeVramMib: Math.round(freeVramMib),
      };
    }
  }

  return null;
}

/**
 * Estimate how many whole MoE layers' experts fit in remaining VRAM after dense+KV.
 * Returns null when not MoE / insufficient meta.
 */
function estimateMoeGpuFit(meta, fileSizeBytes, opts = {}) {
  if (!meta || !meta.isMoE || !meta.layers || !meta.expertCount) return null;
  const vramMib = opts.vramMib || 8192;
  const ctx = opts.contextSize || 32768;
  const ctk = opts.ctk || 'f16';
  const ctv = opts.ctv || 'f16';
  const computeMarginMib = opts.computeMarginMib || 256;
  const kvMib = estimateKvMib(meta, ctx, ctk, ctv) || Math.round(ctx / 16);
  const bpw = bytesPerWeightFromName(opts.fileName || '');

  const fileMib = fileSizeBytes / (1024 * 1024);
  const expertFrac = meta.expertFeedForwardLength ? 0.85 : 0.8;
  const expertsTotalMib = fileMib * expertFrac;
  const perMoeLayerMib = expertsTotalMib / meta.layers;
  const denseMib = fileMib * (1 - expertFrac);
  const remainingForExperts = vramMib - kvMib - computeMarginMib - denseMib;
  let moeLayersGpu = 0;
  if (remainingForExperts > 0 && perMoeLayerMib > 0) {
    moeLayersGpu = Math.max(0, Math.min(meta.layers, Math.floor(remainingForExperts / perMoeLayerMib)));
  }
  if (denseMib + kvMib + computeMarginMib > vramMib) {
    moeLayersGpu = 0;
  }

  return {
    vramMib,
    contextSize: ctx,
    ctk,
    ctv,
    kvMib,
    computeMarginMib,
    denseMib: Math.round(denseMib),
    perMoeLayerMib: Math.round(perMoeLayerMib * 10) / 10,
    moeLayersGpu,
    moeLayersCpu: Math.max(0, meta.layers - moeLayersGpu),
    expertsOnGpu: moeLayersGpu * meta.expertCount,
    expertsActive: meta.expertUsed,
    bpw,
    note: moeLayersGpu > 0
      ? `fits ~${moeLayersGpu}/${meta.layers} MoE layers (whole experts) after ${ctx} ${ctk}/${ctv} KV`
      : `dense+${ctx} ${ctk}/${ctv} KV may leave little room for experts — fit will decide at load`,
  };
}

function summarizeModel(filePath, fileSize, fileName, stat = null) {
  let meta = null;
  let error = null;
  try {
    meta = readGgufMeta(filePath, 64 * 1024 * 1024, { stat });
  } catch (e) {
    error = String(e.message || e);
  }
  const fit = meta ? estimateMoeGpuFit(meta, fileSize, { fileName: fileName || path.basename(filePath) }) : null;
  return { meta, fit, error };
}

module.exports = {
  readGgufMeta,
  estimateKvMib,
  estimateMoeGpuFit,
  planLoopedMoePlacement,
  planDenseFullGpuLaunch,
  summarizeModel,
  bytesPerWeightFromName,
  clearCache,
};
