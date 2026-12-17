'use strict';
const fs = require('fs');
const path = require('path');
const { summarizeModel, estimateKvMib, estimateMoeGpuFit } = require('./ggufMeta');

function isMmproj(name) {
  const n = name.toLowerCase();
  return n.includes('mmproj') || n.includes('mm-proj') || n.includes('projector');
}

function isDraftModel(name) {
  const n = name.toLowerCase();
  return /(?:^|[-_.])(?:dflash2?|eagle\d*|draft)(?:[-_.]|$)/.test(n);
}

function inferDraftSpecType(name) {
  const n = String(name || '').toLowerCase();
  if (n.includes('dflash2')) return 'draft-dflash2';
  if (n.includes('dflash')) return 'draft-dflash';
  return 'draft';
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
  const drafts = files.filter((f) => !isMmproj(f.name) && isDraftModel(f.name) && !isVocabOnly(f.name, f.size));
  const models = files.filter((f) => !isMmproj(f.name) && !isDraftModel(f.name) && !isVocabOnly(f.name, f.size));
  const ctx = Number(opts.contextSize) || 32768;
  const ctk = opts.ctk || 'f16';
  const ctv = opts.ctv || 'f16';
  const vramMib = Number(opts.vramMib) || 8192;
  const computeMarginMib = Number(opts.computeMarginMib) || 256;

  return models.map((m) => {
    const base = m.name.replace(/\.gguf$/i, '').toLowerCase();
    const familyToken = base.split(/[-_.]/).slice(0, 2).join('').slice(0, 12);
    // Prefer mmproj in same folder whose name shares a token with the model
    let paired = mmprojs.find((p) => p.dir === m.dir && p.name.toLowerCase().includes(base.slice(0, 12)));
    if (!paired) paired = mmprojs.find((p) => p.dir === m.dir);
    // Pair sidecar speculative draft GGUF (e.g. Nanbeige4.3-3B-DFlash2-Q8_0.gguf) in same folder by shared prefix.
    let pairedDraft = drafts.find((d) => {
      if (d.dir !== m.dir) return false;
      const dn = d.name.toLowerCase();
      return dn.includes(base.slice(0, 12)) || (familyToken.length >= 6 && dn.replace(/[-_.]/g, '').includes(familyToken));
    });
    const summary = summarizeModel(m.path, m.size, m.name, m.mtimeMs != null ? { size: m.size, mtimeMs: m.mtimeMs } : null);
    const meta = summary.meta;
    let fit = null;
    if (meta && meta.isMoE) {
      fit = estimateMoeGpuFit(meta, m.size, {
        fileName: m.name,
        contextSize: ctx,
        ctk,
        ctv,
        vramMib,
        computeMarginMib,
      });
    } else if (meta) {
      const kvMib = estimateKvMib(meta, ctx, ctk, ctv);
      const fileMib = m.size / (1024 * 1024);
      const weightBudget = vramMib - (kvMib || 0) - computeMarginMib;
      const layersGpu = meta.layers && fileMib > 0
        ? Math.max(0, Math.min(meta.layers, Math.floor((weightBudget / fileMib) * meta.layers)))
        : null;
      fit = {
        vramMib,
        contextSize: ctx,
        ctk,
        ctv,
        kvMib,
        dense: true,
        layersGpu,
        note: layersGpu != null
          ? `fits ~${layersGpu}/${meta.layers} layers after ${ctx} ${ctk}/${ctv} KV (fit decides at load)`
          : `fit will pack layers after ${ctx} ${ctk}/${ctv} KV`,
      };
    }
    return {
      path: m.path,
      name: m.name,
      size: m.size,
      sizeGB: Math.round((m.size / (1024 ** 3)) * 100) / 100,
      mmproj: paired ? paired.path : null,
      visionCapable: Boolean(paired),
      draftModel: pairedDraft ? pairedDraft.path : null,
      draftSpecType: pairedDraft ? inferDraftSpecType(pairedDraft.name) : null,
      architecture: meta ? meta.architecture : null,
      layers: meta ? meta.layers : null,
      loopCount: meta ? (meta.loopCount || null) : null,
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

module.exports = { scan, walkGguf, isMmproj, isDraftModel, inferDraftSpecType };
