'use strict';
const fs = require('fs');
const path = require('path');
const twil = require('./twil');
const { summarizeModel, estimateKvMib, estimateMoeGpuFit } = require('./ggufMeta');

function isMmproj(name) {
  const n = name.toLowerCase();
  return n.includes('mmproj') || n.includes('mm-proj') || n.includes('projector');
}

function isVocabOnly(name, size) {
  const n = name.toLowerCase();
  if (n.includes('ggml-vocab')) return true;
  if (size < 2 * 1024 * 1024) return true; // <2MB vocab stubs
  return false;
}

function walkGguf(dir, out = []) {
  if (!dir || !fs.existsSync(dir)) return out;
  let entries;
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return out;
  }
  for (const ent of entries) {
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      if (ent.name === 'node_modules' || ent.name === '.git') continue;
      walkGguf(full, out);
    } else if (ent.isFile() && ent.name.toLowerCase().endsWith('.gguf')) {
      let st;
      try {
        st = fs.statSync(full);
      } catch {
        continue;
      }
      out.push({ path: full, name: ent.name, size: st.size, mtimeMs: st.mtimeMs, dir: path.dirname(full) });
    }
  }
  return out;
}

function pairMmproj(files, opts = {}) {
  const mmprojs = files.filter((f) => isMmproj(f.name));
  const models = files.filter((f) => !isMmproj(f.name) && !isVocabOnly(f.name, f.size) && !/^mtp-/i.test(f.name));
  const ctx = Number(opts.contextSize) || 32768;
  const ctk = opts.ctk || 'q8_0';
  const ctv = opts.ctv || 'q4_0';
  const vramMib = Number(opts.vramMib) || 8192;

  return models.map((m) => {
    const isTwil = twil.matches(m.path);
    const base = m.name.replace(/\.gguf$/i, '').toLowerCase();
    // Prefer mmproj in same folder whose name shares a token with the model
    let paired = mmprojs.find((p) => p.dir === m.dir && p.name.toLowerCase().includes(base.slice(0, 12)));
    if (!paired && !isTwil) paired = mmprojs.find((p) => p.dir === m.dir);
    const summary = summarizeModel(m.path, m.size, m.name, m.mtimeMs != null ? { size: m.size, mtimeMs: m.mtimeMs } : null);
    const meta = summary.meta;
    let fit = null;
    if (isTwil) {
      fit = { note: 'TwIL GP104 CUDA: full offload required' };
    } else if (meta && meta.isMoE) {
      fit = estimateMoeGpuFit(meta, m.size, {
        fileName: m.name,
        contextSize: ctx,
        ctk,
        ctv,
        vramMib,
      });
    } else if (meta) {
      const kvMib = estimateKvMib(meta, ctx, ctk, ctv);
      const fileMib = m.size / (1024 * 1024);
      const weightBudget = vramMib - (kvMib || 0) - 256;
      const layersGpu = meta.layers && fileMib > 0
        ? Math.max(0, Math.min(meta.layers, Math.floor((weightBudget / fileMib) * meta.layers)))
        : null;
      fit = {
        vramMib,
        contextSize: ctx,
        kvMib,
        dense: true,
        layersGpu,
        note: layersGpu != null
          ? `fits ~${layersGpu}/${meta.layers} layers after ${ctx} KV (fit decides at load)`
          : `fit will pack layers after ${ctx} KV`,
      };
    }
    const isInkling = Boolean(
      (meta && /^inkling2/i.test(String(meta.architecture || ''))) ||
      /inkling/i.test(m.name)
    );
    return {
      path: m.path,
      name: m.name,
      size: m.size,
      sizeGB: Math.round((m.size / (1024 ** 3)) * 100) / 100,
      isTwil,
      mmproj: paired ? paired.path : null,
      visionCapable: Boolean(paired),
      architecture: meta ? meta.architecture : null,
      isInkling,
      layers: meta ? meta.layers : null,
      isMoE: Boolean(meta && meta.isMoE),
      expertCount: meta ? meta.expertCount : 0,
      expertUsed: meta ? meta.expertUsed : 0,
      sizeLabel: meta ? meta.sizeLabel : null,
      metaError: summary.error || null,
      offloadHint: fit,
    };
  });
}

function scan(modelsFolder, opts = {}) {
  const files = walkGguf(modelsFolder);
  return pairMmproj(files, opts).sort((a, b) => a.name.localeCompare(b.name));
}

module.exports = { scan, walkGguf, isMmproj };
