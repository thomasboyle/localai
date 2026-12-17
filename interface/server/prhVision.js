'use strict';
/**
 * PRH paper (arXiv:2610.39302) inference helpers:
 * - Sec 2.4: autoregressive LLMs are bad-view JEPAs; they do not consume pixels.
 * - Sec 5.1: scene text for a text-only decoder = frozen image encoder -> rotation -> decode.
 */

const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { REPO_ROOT } = require('./paths');

const SCENE_PREFIX = '[Scene observation from image(s)';

function parseDataUrl(url) {
  if (typeof url !== 'string') return null;
  const m = url.match(/^data:([^;,]+)?(;base64)?,(.*)$/s);
  if (!m) return null;
  const mime = (m[1] || 'application/octet-stream').toLowerCase();
  const b64 = m[3] || '';
  return { mime, buffer: Buffer.from(b64, m[2] ? 'base64' : 'utf8') };
}

function collectImageParts(messages) {
  const out = [];
  if (!Array.isArray(messages)) return out;
  for (let mi = 0; mi < messages.length; mi++) {
    const m = messages[mi];
    if (!m || m.role !== 'user' || !Array.isArray(m.content)) continue;
    for (let pi = 0; pi < m.content.length; pi++) {
      const part = m.content[pi];
      if (!part || part.type !== 'image_url') continue;
      const url = part.image_url && part.image_url.url;
      const parsed = parseDataUrl(url);
      if (parsed) out.push({ messageIndex: mi, partIndex: pi, mime: parsed.mime, buffer: parsed.buffer });
    }
  }
  return out;
}

function messagesHaveImages(messages) {
  return collectImageParts(messages).length > 0;
}

function formatSceneBlock(captions, meanObservations) {
  const lines = captions.map((c, i) => {
    const text = String(c || '').trim();
    if (captions.length === 1) return text;
    return `(${i + 1}) ${text}`;
  });
  const mode = meanObservations && captions.length > 1
    ? '; embeddings averaged per Sec. 5.1'
    : '';
  return `${SCENE_PREFIX}${mode}]\n${lines.join('\n')}`;
}

function replaceImagesWithText(messages, captions, { meanObservations = false } = {}) {
  const imgs = collectImageParts(messages);
  if (!imgs.length) return messages;
  const next = messages.map((m) => ({ ...m }));
  const byMessage = new Map();
  for (let ii = 0; ii < imgs.length; ii++) {
    const im = imgs[ii];
    if (!byMessage.has(im.messageIndex)) byMessage.set(im.messageIndex, { partIndices: [], captionSlice: [] });
    const bucket = byMessage.get(im.messageIndex);
    bucket.partIndices.push(im.partIndex);
    bucket.captionSlice.push(captions[ii] != null ? captions[ii] : '(caption unavailable)');
  }
  for (const [mi, { partIndices, captionSlice }] of byMessage) {
    const m = next[mi];
    const meanThis = meanObservations && captionSlice.length > 1;
    const block = formatSceneBlock(meanThis ? captionSlice.slice(0, 1) : captionSlice, meanThis);
    const parts = m.content.filter((_, idx) => !partIndices.includes(idx));
    const textParts = parts.filter((p) => p && p.type === 'text');
    const rest = parts.filter((p) => !p || p.type !== 'text');
    const mergedText = [textParts.map((p) => p.text || '').join('\n').trim(), block].filter(Boolean).join('\n\n');
    m.content = [{ type: 'text', text: mergedText }, ...rest];
  }
  return next;
}

function describeScriptPath() {
  return path.join(REPO_ROOT, 'scripts', 'prh_describe_images.py');
}

function describeImagesViaCaptioner(images, settings) {
  const bundle = settings.prh_captioner_bundle;
  if (!bundle || !fs.existsSync(bundle)) {
    const err = new Error(
      'This model has no vision projector (mmproj). Per PRH (arXiv:2610.39302 Sec 2.4), text-only LLMs cannot read pixels. '
      + 'Set Customize > PRH captioner bundle to a prh-proof captioner.pt, or load a vision-capable GGUF + mmproj.',
    );
    err.code = 'PRH_CAPTIONER_MISSING';
    return Promise.reject(err);
  }
  const script = describeScriptPath();
  if (!fs.existsSync(script)) {
    const err = new Error(`Missing ${script}`);
    err.code = 'PRH_SCRIPT_MISSING';
    return Promise.reject(err);
  }
  const python = settings.prh_captioner_python || settings.mcp_python_path || 'python';
  const payload = JSON.stringify({
    images: images.map((im) => ({ mime: im.mime, base64: im.buffer.toString('base64') })),
    mean_observations: images.length > 1,
  });
  return new Promise((resolve, reject) => {
    const proc = spawn(python, [script, '--bundle', bundle], {
      cwd: REPO_ROOT,
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (c) => { stdout += c; });
    proc.stderr.on('data', (c) => { stderr += c; });
    proc.on('error', (e) => reject(e));
    proc.on('close', (code) => {
      if (code !== 0) {
        const err = new Error(stderr.trim() || stdout.trim() || `prh_describe_images exited ${code}`);
        err.code = 'PRH_CAPTIONER_FAILED';
        return reject(err);
      }
      try {
        const parsed = JSON.parse(stdout);
        if (!Array.isArray(parsed.captions)) throw new Error('invalid captions payload');
        resolve({ captions: parsed.captions, meanObservations: Boolean(parsed.mean_observations) });
      } catch (e) {
        reject(e);
      }
    });
    proc.stdin.write(payload);
    proc.stdin.end();
  });
}

async function applyPrhImageBridge(messages, settings, { visionLoaded }) {
  if (visionLoaded || !messagesHaveImages(messages)) {
    return { messages, bridged: false };
  }
  const mode = settings.prh_image_bridge || 'auto';
  if (mode === 'off') {
    const err = new Error(
      'Images were attached but the loaded model is text-only. Enable PRH image bridge (auto/on) or select a vision model.',
    );
    err.code = 'VISION_REQUIRED';
    throw err;
  }
  const imgs = collectImageParts(messages);
  const { captions, meanObservations } = await describeImagesViaCaptioner(imgs, settings);
  return {
    messages: replaceImagesWithText(messages, captions, { meanObservations }),
    bridged: true,
    captions,
  };
}

module.exports = {
  collectImageParts,
  messagesHaveImages,
  replaceImagesWithText,
  formatSceneBlock,
  applyPrhImageBridge,
};