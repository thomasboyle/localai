'use strict';
const fs = require('fs');
const os = require('os');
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
const DISK_CACHE_VERSION = 2;
const READER_WINDOW_BYTES = 1024 * 1024;
const metaCache = new Map(); // resolvedPath -> { size, mtimeMs, meta }
let diskCacheLoadedFor = null;
let diskSaveTimer = null;

function getDiskCachePath() {
  const dataDir = process.env.DATA_DIR
    ? path.resolve(process.env.DATA_DIR)
    : path.join(path.resolve(__dirname, '..'), 'data');
  return path.join(dataDir, 'gguf-meta-cache.json');
}

function ensureDiskCacheLoaded() {
  const cachePath = getDiskCachePath();
  if (diskCacheLoadedFor === cachePath) return;
  diskCacheLoadedFor = cachePath;
  try {
    const raw = JSON.parse(fs.readFileSync(cachePath, 'utf8'));
    if (!raw || raw.version !== DISK_CACHE_VERSION || !raw.entries || typeof raw.entries !== 'object') return;
    for (const [k, v] of Object.entries(raw.entries)) {
      if (metaCache.size >= META_CACHE_MAX) break;
      if (v && typeof v.size === 'number' && typeof v.mtimeMs === 'number' && v.meta && !metaCache.has(k)) {
        metaCache.set(k, { size: v.size, mtimeMs: v.mtimeMs, meta: v.meta });
      }
    }
  } catch { /* missing or unreadable cache is fine */ }
}

function flushCache() {
  if (diskSaveTimer) {
    clearTimeout(diskSaveTimer);
    diskSaveTimer = null;
  }
  const cachePath = getDiskCachePath();
  try {
    const entries = {};
    for (const [k, v] of metaCache.entries()) {
      entries[k] = { size: v.size, mtimeMs: v.mtimeMs, meta: v.meta };
    }
    const dir = path.dirname(cachePath);
    fs.mkdirSync(dir, { recursive: true });
    const tmp = `${cachePath}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify({ version: DISK_CACHE_VERSION, entries }), 'utf8');
    fs.renameSync(tmp, cachePath);
  } catch { /* best-effort cache persistence */ }
}

function scheduleDiskCacheSave() {
  if (diskSaveTimer) return;
  diskSaveTimer = setTimeout(flushCache, 50);
  if (diskSaveTimer && typeof diskSaveTimer.unref === 'function') {
    diskSaveTimer.unref();
  }
}

function clearCache({ includeDisk = false } = {}) {
  metaCache.clear();
  if (diskSaveTimer) {
    clearTimeout(diskSaveTimer);
    diskSaveTimer = null;
  }
  const cachePath = getDiskCachePath();
  diskCacheLoadedFor = cachePath;
  if (includeDisk) {
    try { fs.unlinkSync(cachePath); } catch { /* ignore */ }
  }
}

function readU64LE(buf, off) {
  return buf.readUInt32LE(off) + buf.readUInt32LE(off + 4) * 4294967296;
}

/**
 * Lightweight GGUF KV reader (header only). Used for layer/expert counts in the UI
 * and for auto GPU offload decisions — does not load tensors.
 * Uses a fixed 256 KiB sliding-window seeking reader (zero disk reads for skipped
 * fixed-size tokenizer arrays, zero multi-MiB buffer reallocations) and persists
 * parsed metadata keyed by (path, size, mtimeMs).
 */
function readGgufMeta(filePath, maxBytes = 64 * 1024 * 1024, { stat = null } = {}) {
  ensureDiskCacheLoaded();
  const st = stat || fs.statSync(filePath);
  const cacheKey = path.resolve(filePath);
  const cached = metaCache.get(cacheKey);
  if (cached && cached.size === st.size && cached.mtimeMs === st.mtimeMs) {
    return cached.meta;
  }

  const readCap = Math.min(maxBytes, st.size);
  const fd = fs.openSync(filePath, 'r');
  let buf = Buffer.allocUnsafe(Math.min(READER_WINDOW_BYTES, Math.max(4096, readCap)));
  let fileOff = 0;
  let pos = 0;
  let filled = 0;

  function ensure(need) {
    if (pos + need <= filled) return;
    const absEnd = fileOff + pos + need;
    if (absEnd > readCap) throw new Error('GGUF header truncated (increase read window)');
    const remaining = filled - pos;
    if (need > buf.length) {
      const nextBuf = Buffer.allocUnsafe(Math.min(readCap, Math.max(need, buf.length * 2)));
      if (remaining > 0) buf.copy(nextBuf, 0, pos, filled);
      buf = nextBuf;
    } else if (pos > 0) {
      if (remaining > 0) buf.copy(buf, 0, pos, filled);
    }
    fileOff += pos;
    filled = remaining;
    pos = 0;
    while (filled < need) {
      const maxRead = Math.min(buf.length - filled, readCap - (fileOff + filled));
      if (maxRead <= 0) break;
      const r = fs.readSync(fd, buf, filled, maxRead, fileOff + filled);
      if (r <= 0) break;
      filled += r;
    }
    if (filled < need) throw new Error('GGUF header truncated (increase read window)');
  }

  function seekBy(delta) {
    if (delta <= 0) return;
    const absEnd = fileOff + pos + delta;
    if (absEnd > readCap) throw new Error('GGUF header truncated (increase read window)');
    if (pos + delta <= filled) {
      pos += delta;
      return;
    }
    fileOff = absEnd;
    pos = 0;
    filled = 0;
  }

  try {
    ensure(24);
    if (buf.toString('utf8', pos, pos + 4) !== 'GGUF') {
      throw new Error('not a GGUF file');
    }
    pos += 4;
    const version = buf.readUInt32LE(pos); pos += 4;
    const nTensors = readU64LE(buf, pos); pos += 8;
    const nKV = readU64LE(buf, pos); pos += 8;

    function readStr() {
      if (pos + 8 > filled) ensure(8);
      const len = readU64LE(buf, pos); pos += 8;
      if (pos + len > filled) ensure(len);
      const s = buf.toString('utf8', pos, pos + len);
      pos += len;
      return s;
    }
    function skipStrArray(al) {
      for (let i = 0; i < al; i++) {
        if (pos + 8 > filled) ensure(8);
        const lo = (buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16) | (buf[pos + 3] << 24)) >>> 0;
        const hi = buf[pos + 4] | buf[pos + 5] | buf[pos + 6] | buf[pos + 7];
        const len = hi === 0 ? lo : lo + buf.readUInt32LE(pos + 4) * 4294967296;
        pos += 8;
        if (pos + len <= filled) {
          pos += len;
        } else {
          seekBy(len);
        }
      }
    }
    function skipVal(t) {
      const fixed = GGUF_FIXED_SIZES[t];
      if (fixed) {
        seekBy(fixed);
        return;
      }
      if (t === 8) {
        if (pos + 8 > filled) ensure(8);
        const len = readU64LE(buf, pos); pos += 8;
        seekBy(len);
        return;
      }
      if (t === 9) {
        if (pos + 12 > filled) ensure(12);
        const at = buf.readUInt32LE(pos); pos += 4;
        const al = readU64LE(buf, pos); pos += 8;
        const afixed = GGUF_FIXED_SIZES[at];
        if (afixed) {
          seekBy(al * afixed);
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
        case 0: if (pos + 1 > filled) ensure(1); { const v = buf.readUInt8(pos); pos += 1; return v; }
        case 1: if (pos + 1 > filled) ensure(1); { const v = buf.readInt8(pos); pos += 1; return v; }
        case 2: if (pos + 2 > filled) ensure(2); { const v = buf.readUInt16LE(pos); pos += 2; return v; }
        case 3: if (pos + 2 > filled) ensure(2); { const v = buf.readInt16LE(pos); pos += 2; return v; }
        case 4: if (pos + 4 > filled) ensure(4); { const v = buf.readUInt32LE(pos); pos += 4; return v; }
        case 5: if (pos + 4 > filled) ensure(4); { const v = buf.readInt32LE(pos); pos += 4; return v; }
        case 6: if (pos + 4 > filled) ensure(4); { const v = buf.readFloatLE(pos); pos += 4; return v; }
        case 7: if (pos + 1 > filled) ensure(1); { const v = buf.readUInt8(pos); pos += 1; return !!v; }
        case 8: return readStr();
        case 9: {
          if (pos + 12 > filled) ensure(12);
          const at = buf.readUInt32LE(pos); pos += 4;
          const al = readU64LE(buf, pos); pos += 8;
          if (al > 256) {
            const afixed = GGUF_FIXED_SIZES[at];
            if (afixed) {
              seekBy(al * afixed);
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
        case 10: if (pos + 8 > filled) ensure(8); { const v = readU64LE(buf, pos); pos += 8; return v; }
        case 11: if (pos + 8 > filled) ensure(8); { const v = buf.readBigInt64LE(pos); pos += 8; return Number(v); }
        case 12: if (pos + 8 > filled) ensure(8); { const v = buf.readDoubleLE(pos); pos += 8; return v; }
        default: throw new Error('unsupported GGUF type ' + t);
      }
    }

    const kv = {};
    for (let i = 0; i < nKV; i++) {
      const key = readStr();
      if (pos + 4 > filled) ensure(4);
      const t = buf.readUInt32LE(pos); pos += 4;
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
    const kvLoraRank = num(kv[p + 'attention.kv_lora_rank']);
    const qkRopeHeadDim = num(kv[p + 'attention.qk_rope_head_dim']);
    const kvSharedAcrossLoops = Boolean(kv[p + 'attention.kv_shared_across_loops']);
    const microLoopCount = num(kv[p + 'micro_loop.count']);
    const microLoopFfnLength = num(kv[p + 'micro_loop.ffn_length']);
    const moeDeltaRank = num(kv[p + 'moe.delta_rank']);
    const moeNucleusP = num(kv[p + 'moe.nucleus_p']);
    const lmHeadSvdRank = num(kv[p + 'lm_head.svd_rank']);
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
          if (pos + 4 > filled) ensure(4);
          const nDims = buf.readUInt32LE(pos); pos += 4;
          if (nDims > 8) throw new Error('invalid tensor dims');
          if (pos + nDims * 8 + 12 > filled) ensure(nDims * 8 + 12);
          let nElems = 1;
          for (let d = 0; d < nDims; d++) {
            nElems *= readU64LE(buf, pos);
            pos += 8;
          }
          const ttype = buf.readUInt32LE(pos); pos += 4;
          pos += 8; // tensor data offset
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
      kvLoraRank,
      qkRopeHeadDim,
      kvSharedAcrossLoops,
      microLoopCount,
      microLoopFfnLength,
      moeDeltaRank,
      moeNucleusP,
      lmHeadSvdRank,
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
    if (process.env.DATA_DIR || !cacheKey.startsWith(path.resolve(os.tmpdir()) + path.sep)) {
      scheduleDiskCacheSave();
    }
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
  if (meta.loopCount && meta.loopCount > 1 && !meta.kvSharedAcrossLoops) {
    if (meta.loopStart != null && meta.loopEnd != null && meta.loopEnd > meta.loopStart) {
      layers += (meta.loopCount - 1) * (meta.loopEnd - meta.loopStart);
    } else {
      // Whole-model looped transformer (e.g. Nanbeige4.3-3B: 22 physical layers x 2 loops = 44 KV layers).
      layers = meta.layers * meta.loopCount;
    }
  }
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
  // Cross-Loop Shared MLA latent KV (e.g. inkling2_bnl: 384 Q4_0 c_KV + 64 Q8_0 k_R = 284 B/cell + 15 MiB conv).
  if (meta.kvLoraRank && meta.kvLoraRank > 0) {
    const ropeDim = meta.qkRopeHeadDim || 64;
    const isBnlDefault = meta.architecture === 'inkling2_bnl' && meta.kvLoraRank === 384 && ropeDim === 64;
    const cellBytes = isBnlDefault
      ? 284
      : Math.ceil(meta.kvLoraRank / 32) * 32 * bytesType(ctv) + Math.ceil(ropeDim / 32) * 32 * bytesType(ctk);
    const convMib = meta.architecture === 'inkling2_bnl' ? 15 : 0;
    return Math.round((layers * effCtx * cellBytes) / (1024 * 1024)) + convMib;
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
  const k = layers * nKv * keyDim * effCtx * bytesType(ctk);
  const v = layers * nKv * valDim * effCtx * bytesType(ctv);
  return Math.round((k + v) / (1024 * 1024));
}

function isInklingBnl(meta) {
  return Boolean(
    meta
    && meta.architecture === 'inkling2_bnl'
    && meta.layers > 0
    && meta.microLoopCount >= 2
    && meta.kvLoraRank > 0
    && meta.moeDeltaRank > 0
  );
}

/**
 * Plan 100%-VRAM GP104 launch for Inkling-BNL (`Track2_BNL_MicroLoop_Full`: 4+8+4 layers,
 * M=3 L2/SMEM micro-loops, Native SB-Delta-MoE r=128, Cross-Loop Shared MLA-384+64 KV,
 * Exact 2-Stage SVD-INT8 LM-Head). Keeps >= 400 MiB WDDM margin and offloads untied
 * `token_embd.weight` (1-row CPU lookup) when present.
 */
function planInklingBnlLaunch(meta, opts = {}) {
  if (!isInklingBnl(meta)) return null;
  const freeVramMib = Number(opts.freeVramMib);
  if (!Number.isFinite(freeVramMib) || freeVramMib <= 0) return null;

  const ctx = Number(opts.ctx) || 8192;
  const ctk = opts.ctk || 'q8_0';
  const ctv = opts.ctv || 'q4_0';
  const fitTargetMib = Math.max(400, Number.isFinite(Number(opts.fitTargetMib)) ? Number(opts.fitTargetMib) : 400);
  const kvMib = estimateKvMib(meta, ctx, ctk, ctv) || 28;
  const computeAndDriverMib = 420;

  const layout = meta.tensorLayout;
  let weightsNonEmbMib;
  let embeddingMib = 0;
  let hasSeparateOutputHead = false;
  if (layout && layout.totalTensorMib > 0) {
    embeddingMib = layout.embeddingMib || 0;
    hasSeparateOutputHead = Boolean(layout.hasSeparateOutputHead);
    weightsNonEmbMib = Math.max(0, layout.totalTensorMib - embeddingMib);
  } else if (opts.fileSizeBytes && opts.fileSizeBytes > 0) {
    weightsNonEmbMib = opts.fileSizeBytes / (1024 * 1024);
  } else {
    return null;
  }

  const offloadEmbeddingToCpu = hasSeparateOutputHead && embeddingMib > 0;
  const gpuWeightsMib = offloadEmbeddingToCpu ? weightsNonEmbMib : (weightsNonEmbMib + embeddingMib);
  const projectedGpuMib = Math.round(gpuWeightsMib + kvMib + computeAndDriverMib);
  if (projectedGpuMib + fitTargetMib > freeVramMib) return null;

  return {
    architecture: 'inkling2_bnl',
    microLoopCount: meta.microLoopCount,
    microLoopFfnLength: meta.microLoopFfnLength || 320,
    moeDeltaRank: meta.moeDeltaRank,
    kvLoraRank: meta.kvLoraRank,
    lmHeadSvdRank: meta.lmHeadSvdRank || 96,
    kvMib,
    computeAndDriverMib,
    projectedGpuMib,
    freeVramMib: Math.round(freeVramMib),
    offloadEmbeddingToCpu,
    overrides: offloadEmbeddingToCpu ? ['^token_embd\\.weight$=CPU'] : [],
  };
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
 * When any GGUF (dense or MoE) fits entirely in free VRAM, skip stock `-ngl auto -fit on`
 * (which adds ~5s of dry-run graph probing) and launch directly with `-ngl 999 -fit off`.
 * Supports whole-model looped transformers (e.g. Nanbeige4.3-3B) using their loop-expanded
 * KV cache estimate, and can offload untied `token_embd.weight` (1-row lookup) to CPU on
 * tight 8 GB cards for dense models.
 */
function planFullGpuLaunch(meta, opts = {}) {
  if (!meta) return null;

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
  let routedExpertsMib = 0;
  let hasSeparateOutputHead = false;
  if (layout && (layout.denseNonEmbMib > 0 || layout.totalTensorMib > 0)) {
    denseNonEmbMib = layout.denseNonEmbMib || 0;
    embeddingMib = layout.embeddingMib || 0;
    routedExpertsMib = meta.isMoE ? (layout.routedExpertsMib || 0) : 0;
    hasSeparateOutputHead = Boolean(layout.hasSeparateOutputHead);
  } else if (opts.fileSizeBytes && opts.fileSizeBytes > 0) {
    const fileMib = opts.fileSizeBytes / (1024 * 1024);
    denseNonEmbMib = meta.isMoE ? fileMib : fileMib * 0.88;
    embeddingMib = 0;
  } else {
    return null;
  }

  const safetyMib = Number.isFinite(Number(opts.safetyMib)) ? Number(opts.safetyMib) : 128;
  const fullGpuNeedMib = denseNonEmbMib + embeddingMib + routedExpertsMib + kvMib + computeAndDriverMib + fitTargetMib + draftReserveMib;
  if (fullGpuNeedMib + safetyMib <= freeVramMib) {
    return {
      isMoE: Boolean(meta.isMoE),
      fullGpuNeedMib,
      kvMib,
      computeAndDriverMib,
      draftReserveMib,
      offloadEmbeddingToCpu: false,
      overrides: [],
      freeVramMib: Math.round(freeVramMib),
    };
  }

  // Tight-VRAM rescue for dense models: untied token_embd.weight is a 1-row lookup/tok (~0.001 ms on CPU).
  if (!meta.isMoE && hasSeparateOutputHead && embeddingMib > 0) {
    const needNoEmbMib = fullGpuNeedMib - embeddingMib;
    if (needNoEmbMib + safetyMib <= freeVramMib) {
      return {
        isMoE: false,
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
 * Dense-only wrapper around planFullGpuLaunch (returns null for MoE).
 */
function planDenseFullGpuLaunch(meta, opts = {}) {
  if (!meta || meta.isMoE) return null;
  return planFullGpuLaunch(meta, opts);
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
  isInklingBnl,
  planInklingBnlLaunch,
  planLoopedMoePlacement,
  planFullGpuLaunch,
  planDenseFullGpuLaunch,
  summarizeModel,
  bytesPerWeightFromName,
  clearCache,
  flushCache,
};
