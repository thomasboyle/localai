'use strict';
const fs = require('fs');
const path = require('path');

const GGML_TYPE_SIZES = {
  0: [1, 4],     // F32
  1: [1, 2],     // F16
  2: [32, 18],   // Q4_0
  3: [32, 20],   // Q4_1
  6: [32, 22],   // Q5_0
  7: [32, 24],   // Q5_1
  8: [32, 34],   // Q8_0
  9: [32, 36],   // Q8_1
  10: [256, 84], // Q2_K
  11: [256, 110],// Q3_K
  12: [256, 144],// Q4_K
  13: [256, 176],// Q5_K
  14: [256, 210],// Q6_K
  15: [256, 292],// Q8_K
  16: [256, 66], // IQ2_XXS
  17: [256, 74], // IQ2_XS
  18: [256, 98], // IQ3_XXS
  19: [256, 50], // IQ1_S
  20: [32, 18],  // IQ4_NL
  21: [256, 110],// IQ3_S
  22: [256, 82], // IQ2_S
  23: [256, 136],// IQ4_XS
  24: [1, 1],    // I8
  25: [1, 2],    // I16
  26: [1, 4],    // I32
  27: [1, 8],    // I64
  28: [1, 8],    // F64
  29: [256, 56], // IQ1_M
  30: [1, 2],    // BF16
  34: [256, 54], // TQ1_0
  35: [256, 66], // TQ2_0
  39: [32, 17],  // MXFP4
  40: [64, 36],  // NVFP4
};

const GGUF_FIXED_SIZES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

const META_CACHE_MAX = 64;
const metaCache = new Map(); // resolvedPath -> { size, mtimeMs, withLayout, tensorTableOffset, meta }
const RE_BLK_EXPS = /^blk\.(\d+)\.ffn_.*_exps\./;

function clearCache() {
  metaCache.clear();
}

function readU64LE(buf, off) {
  return buf.readUInt32LE(off) + buf.readUInt32LE(off + 4) * 4294967296;
}

function parseTensorLayout(fd, fileSize, maxBytes, startOffset, nTensors, loopStart, loopEnd, existingBuf = null, existingLen = 0) {
  const coreStart = loopStart != null ? loopStart : 6;
  const coreEnd = loopEnd != null ? loopEnd : 18;
  let buf;
  let n;
  let o;
  let baseFileOffset;
  let readCap;

  if (existingBuf) {
    buf = existingBuf;
    n = existingLen;
    o = startOffset;
    baseFileOffset = 0;
    readCap = Math.min(maxBytes, fileSize);
  } else {
    baseFileOffset = startOffset;
    readCap = Math.max(0, Math.min(maxBytes, fileSize) - baseFileOffset);
    const initCap = Math.min(Math.max(64 * 1024, nTensors * 96), readCap);
    buf = Buffer.allocUnsafe(initCap);
    n = 0;
    o = 0;
  }

  function ensure(extra) {
    const req = o + extra;
    if (req <= n) return;
    if (req > readCap) throw new Error('GGUF header truncated (increase read window)');
    if (req > buf.length) {
      let nextCap = buf.length || 64 * 1024;
      while (nextCap < req) nextCap = Math.min(readCap, nextCap * 2);
      const nextBuf = Buffer.allocUnsafe(nextCap);
      if (n > 0) buf.copy(nextBuf, 0, 0, n);
      buf = nextBuf;
    }
    while (n < req) {
      const r = fs.readSync(fd, buf, n, buf.length - n, baseFileOffset + n);
      if (r <= 0) break;
      n += r;
    }
    if (n < req) throw new Error('GGUF header truncated (increase read window)');
  }

  let nonMoeGpuBytes = 0;
  let cpuBaseBytes = 0;
  let coreMoeBytes = 0;
  let hasOutput = false;
  let knownDense = true;
  const coreLayerBytes = {};
  for (let i = 0; i < nTensors; i++) {
    if (o + 8 > n) ensure(8);
    const nameLen = readU64LE(buf, o); o += 8;
    if (o + nameLen + 4 > n) ensure(nameLen + 4);
    const tname = buf.toString('utf8', o, o + nameLen);
    o += nameLen;
    const ndims = buf.readUInt32LE(o); o += 4;
    const tailBytes = ndims * 8 + 12;
    if (o + tailBytes > n) ensure(tailBytes);
    let ne = 1;
    for (let d = 0; d < ndims; d++) {
      ne *= readU64LE(buf, o); o += 8;
    }
    const ttype = buf.readUInt32LE(o); o += 4;
    o += 8; // tensor data offset
    const entry = GGML_TYPE_SIZES[ttype];
    if (!entry || tname.includes('_exps.')) knownDense = false;
    if (tname === 'output.weight') hasOutput = true;
    const blkSz = entry ? entry[0] : 1;
    const blkBytes = entry ? entry[1] : 2;
    const tbytes = Math.ceil(ne / blkSz) * blkBytes;

    if (tname.startsWith('token_embd.')) {
      cpuBaseBytes += tbytes;
    } else if (tname.includes('_exps.')) {
      const m = RE_BLK_EXPS.exec(tname);
      if (m) {
        const layer = Number(m[1]);
        if (layer >= coreStart && layer < coreEnd) {
          coreMoeBytes += tbytes;
          coreLayerBytes[layer] = (coreLayerBytes[layer] || 0) + tbytes;
        } else {
          cpuBaseBytes += tbytes;
        }
      } else {
        nonMoeGpuBytes += tbytes;
      }
    } else {
      nonMoeGpuBytes += tbytes;
    }
  }
  const coreLayerCount = Math.max(1, Object.keys(coreLayerBytes).length || (coreEnd - coreStart));
  return {
    // Without a separate output head, the full token embedding doubles as the projection.
    denseWeightBytes: knownDense ? nonMoeGpuBytes + (hasOutput ? 0 : cpuBaseBytes) : null,
    coreStart,
    coreEnd,
    coreLayers: coreLayerCount,
    nonMoeGpuMib: Math.round((nonMoeGpuBytes / (1024 * 1024)) * 10) / 10,
    totalCoreMoeMib: Math.round((coreMoeBytes / (1024 * 1024)) * 10) / 10,
    coreMoeLayerMib: Math.round((coreMoeBytes / coreLayerCount / (1024 * 1024)) * 10) / 10,
    cpuBaseMib: Math.round((cpuBaseBytes / (1024 * 1024)) * 10) / 10,
  };
}

const MTP_NEEDLE = Buffer.from('.nextn.eh_proj', 'utf8');

function scanEmbeddedMtp(fd, fileSize, tensorTableOffset, nTensors, preBuf = null, preLen = 0) {
  // Tensor table for typical models (300–1200 tensors) is ~20–120 KiB; scan a bounded slice
  // starting at tensorTableOffset instead of allocating/reading 32 MiB from byte 0.
  const estBytes = Math.min(Math.max(256 * 1024, (Number(nTensors) || 512) * 160), 4 * 1024 * 1024);
  if (preBuf && preLen > tensorTableOffset) {
    const avail = preLen - tensorTableOffset;
    if (preBuf.subarray(tensorTableOffset, preLen).includes(MTP_NEEDLE)) return true;
    if (tensorTableOffset + estBytes <= preLen) return false;
    // Partial overlap: read the remaining tail of the tensor table
    const readFrom = Math.max(tensorTableOffset, preLen - MTP_NEEDLE.length);
    const toRead = Math.min(estBytes - avail + MTP_NEEDLE.length, Math.max(0, fileSize - readFrom));
    if (toRead <= 0) return false;
    const tail = Buffer.allocUnsafe(toRead);
    const r = fs.readSync(fd, tail, 0, toRead, readFrom);
    return r > 0 && tail.subarray(0, r).includes(MTP_NEEDLE);
  }
  const toRead = Math.min(estBytes, Math.max(0, fileSize - tensorTableOffset));
  if (toRead <= 0) return false;
  const slice = Buffer.allocUnsafe(toRead);
  let got = 0;
  while (got < toRead) {
    const r = fs.readSync(fd, slice, got, toRead - got, tensorTableOffset + got);
    if (r <= 0) break;
    got += r;
  }
  return got > 0 && slice.subarray(0, got).includes(MTP_NEEDLE);
}

/**
 * Lightweight GGUF KV reader (header only). Used for layer/expert counts in the UI
 * and for auto GPU offload decisions — does not load tensors.
 * Reads incrementally from the file header instead of allocating 64 MiB upfront,
 * and caches parsed results keyed by (path, size, mtimeMs).
 * When `includeTensorLayout` is true, also walks the tensor table for exact region MiB.
 */
function readGgufMeta(filePath, maxBytes = 64 * 1024 * 1024, { includeTensorLayout = false, stat = null } = {}) {
  const st = stat || fs.statSync(filePath);
  const cacheKey = path.resolve(filePath);
  const cached = metaCache.get(cacheKey);
  if (cached && cached.size === st.size && cached.mtimeMs === st.mtimeMs) {
    if (!includeTensorLayout || cached.withLayout) {
      return cached.meta;
    }
    // Fast-path upgrade: seek directly to the cached tensor table offset without
    // re-reading or re-skipping the multi-MiB tokenizer KV section.
    if (cached.tensorTableOffset != null) {
      const fd = fs.openSync(filePath, 'r');
      try {
        const inklingLayout = parseTensorLayout(
          fd,
          st.size,
          maxBytes,
          cached.tensorTableOffset,
          cached.meta.nTensors,
          cached.meta.loopStart,
          cached.meta.loopEnd
        );
        const upgraded = { ...cached.meta, inklingLayout };
        cached.meta = upgraded;
        cached.withLayout = true;
        return upgraded;
      } finally {
        fs.closeSync(fd);
      }
    }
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
    const tensorTableOffset = o;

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
    const ctxLen = num(kv[p + 'context_length']);
    const loopStart = num(kv[p + 'loop.start'] ?? kv[p + 'loop_start']);
    const loopEnd = num(kv[p + 'loop.end'] ?? kv[p + 'loop_end']);
    const loopCount = num(kv[p + 'loop.count'] ?? kv[p + 'loop_count']);
    const isMoE = Boolean(expertCount && expertCount > 0);

    let inklingLayout = null;
    if (includeTensorLayout) {
      inklingLayout = parseTensorLayout(fd, st.size, maxBytes, tensorTableOffset, nTensors, loopStart, loopEnd, buf, n);
    }
    const embeddedMtp = scanEmbeddedMtp(fd, st.size, tensorTableOffset, nTensors, buf, n);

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
      contextLength: ctxLen,
      loopStart,
      loopEnd,
      loopCount,
      isMoE,
      hasEmbeddedMtp: embeddedMtp,
      parameterCount: num(kv['general.parameter_count']),
      inklingLayout,
    };

    if (metaCache.size >= META_CACHE_MAX) {
      metaCache.delete(metaCache.keys().next().value);
    }
    metaCache.set(cacheKey, {
      size: st.size,
      mtimeMs: st.mtimeMs,
      withLayout: includeTensorLayout,
      tensorTableOffset,
      meta: result,
    });
    return result;
  } finally {
    fs.closeSync(fd);
  }
}

function readInklingWeightLayout(filePath) {
  try {
    const meta = readGgufMeta(filePath, 96 * 1024 * 1024, { includeTensorLayout: true });
    return meta ? meta.inklingLayout : null;
  } catch {
    return null;
  }
}

function hasEmbeddedMtp(filePath) {
  try {
    const meta = readGgufMeta(filePath, 64 * 1024 * 1024);
    return Boolean(meta && meta.hasEmbeddedMtp);
  } catch {
    return false;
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
 * ctk/ctv: 'q8_0' | 'q4_0' | 'f16' etc.
 */
function estimateKvMib(meta, ctx, ctk = 'q8_0', ctv = 'q4_0') {
  if (!meta || !meta.layers || !meta.embeddingLength || !meta.headCount) return null;
  let layers = meta.layers;
  if (meta.loopCount && meta.loopCount > 1 && meta.loopStart != null && meta.loopEnd != null && meta.loopEnd > meta.loopStart) {
    layers += (meta.loopCount - 1) * (meta.loopEnd - meta.loopStart);
  }
  const nHead = meta.headCount;
  const headDim = Math.max(1, Math.round(meta.embeddingLength / nHead));
  let nKv = meta.headCountKv;
  if (Array.isArray(nKv)) {
    nKv = nKv.reduce((a, b) => a + Number(b || 0), 0) / nKv.length;
  }
  nKv = Number(nKv);
  if (!Number.isFinite(nKv) || nKv <= 0) nKv = nHead;
  const bytesType = (t) => {
    const s = String(t || '').toLowerCase();
    if (s.includes('q8')) return 1;
    if (s.includes('q4')) return 0.5;
    if (s.includes('f32')) return 4;
    return 2; // f16/bf16 default
  };
  const k = layers * nKv * headDim * ctx * bytesType(ctk);
  const v = layers * nKv * headDim * ctx * bytesType(ctv);
  return Math.round((k + v) / (1024 * 1024));
}

/**
 * Estimate how many whole MoE layers' experts fit in remaining VRAM after dense+KV.
 * Returns null when not MoE / insufficient meta.
 */
function estimateMoeGpuFit(meta, fileSizeBytes, opts = {}) {
  if (!meta || !meta.isMoE || !meta.layers || !meta.expertCount) return null;
  const vramMib = opts.vramMib || 8192;
  const ctx = opts.contextSize || 32768;
  const ctk = opts.ctk || 'q8_0';
  const ctv = opts.ctv || 'q4_0';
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
      ? `fits ~${moeLayersGpu}/${meta.layers} MoE layers (whole experts) after ${ctx} KV`
      : `dense+${ctx} KV may leave little room for experts — fit will decide at load`,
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
  readInklingWeightLayout,
  hasEmbeddedMtp,
  estimateKvMib,
  estimateMoeGpuFit,
  summarizeModel,
  bytesPerWeightFromName,
  clearCache,
};
