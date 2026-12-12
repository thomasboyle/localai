'use strict';
const fs = require('fs');
const path = require('path');

/**
 * Lightweight GGUF KV reader (header only). Used for layer/expert counts in the UI
 * and for auto GPU offload decisions — does not load tensors.
 */
function readGgufMeta(filePath, maxBytes = 64 * 1024 * 1024) {
  const st = fs.statSync(filePath);
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.alloc(Math.min(maxBytes, st.size));
  let n = 0;
  try {
    n = fs.readSync(fd, buf, 0, buf.length, 0);
  } finally {
    fs.closeSync(fd);
  }
  if (n < 24 || buf.toString('utf8', 0, 4) !== 'GGUF') {
    throw new Error('not a GGUF file');
  }
  let o = 4;
  const version = buf.readUInt32LE(o); o += 4;
  const nTensors = Number(buf.readBigUInt64LE(o)); o += 8;
  const nKV = Number(buf.readBigUInt64LE(o)); o += 8;

  function need(extra) {
    if (o + extra > n) throw new Error('GGUF header truncated (increase read window)');
  }
  function readStr() {
    need(8);
    const len = Number(buf.readBigUInt64LE(o)); o += 8;
    need(len);
    const s = buf.toString('utf8', o, o + len);
    o += len;
    return s;
  }
  function readVal(t) {
    switch (t) {
      case 0: need(1); { const v = buf.readUInt8(o); o += 1; return v; }
      case 1: need(1); { const v = buf.readInt8(o); o += 1; return v; }
      case 2: need(2); { const v = buf.readUInt16LE(o); o += 2; return v; }
      case 3: need(2); { const v = buf.readInt16LE(o); o += 2; return v; }
      case 4: need(4); { const v = buf.readUInt32LE(o); o += 4; return v; }
      case 5: need(4); { const v = buf.readInt32LE(o); o += 4; return v; }
      case 6: need(4); { const v = buf.readFloatLE(o); o += 4; return v; }
      case 7: need(1); { const v = buf.readUInt8(o); o += 1; return !!v; }
      case 8: return readStr();
      case 9: {
        need(12);
        const at = buf.readUInt32LE(o); o += 4;
        const al = Number(buf.readBigUInt64LE(o)); o += 8;
        const arr = new Array(al);
        for (let i = 0; i < al; i++) arr[i] = readVal(at);
        return arr;
      }
      case 10: need(8); { const v = buf.readBigUInt64LE(o); o += 8; return Number(v); }
      case 11: need(8); { const v = buf.readBigInt64LE(o); o += 8; return Number(v); }
      case 12: need(8); { const v = buf.readDoubleLE(o); o += 8; return v; }
      default: throw new Error('unsupported GGUF type ' + t);
    }
  }

  const kv = {};
  for (let i = 0; i < nKV; i++) {
    const key = readStr();
    need(4);
    const t = buf.readUInt32LE(o); o += 4;
    kv[key] = readVal(t);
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
  const ctxLen = num(kv[p + 'context_length']);
  const loopStart = num(kv[p + 'loop_start']);
  const loopEnd = num(kv[p + 'loop_end']);
  const loopCount = num(kv[p + 'loop_count']);
  const isMoE = Boolean(expertCount && expertCount > 0);

  return {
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
    parameterCount: num(kv['general.parameter_count']),
  };
}

function num(v) {
  if (v == null) return null;
  if (typeof v === 'number' && Number.isFinite(v)) return v;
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

function summarizeModel(filePath, fileSize, fileName) {
  let meta = null;
  let error = null;
  try {
    meta = readGgufMeta(filePath);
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
  summarizeModel,
  bytesPerWeightFromName,
};
