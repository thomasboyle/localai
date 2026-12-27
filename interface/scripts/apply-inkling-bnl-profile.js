'use strict';
const fs = require('fs');
const path = require('path');

const { REPO_ROOT } = require('../server/paths');
const settingsStore = require('../server/settings');
const { readGgufMeta, isInklingBnl } = require('../server/ggufMeta');

const PROFILE_PATH = path.join(
  REPO_ROOT,
  'profiles',
  'cuda-decode',
  'inkling2_bnl_microloop_gp104_settings.json',
);

function parseCliArgs(argv) {
  const out = { model: null, server: null, json: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if ((a === '--model' || a === '-m') && i + 1 < argv.length) {
      out.model = argv[++i];
    } else if ((a === '--server' || a === '-s') && i + 1 < argv.length) {
      out.server = argv[++i];
    } else if (a === '--json') {
      out.json = true;
    } else if (!a.startsWith('-') && !out.model) {
      out.model = a;
    }
  }
  return out;
}

function resolveCudaServerPath(explicitPath, profileRelPath) {
  const exe = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server';
  const candidates = [];
  if (explicitPath) candidates.push(path.resolve(explicitPath));
  candidates.push(
    path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-gp104', 'bin', exe),
    path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-gp104', 'bin', 'Release', exe),
    path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-inkling2', 'bin', exe),
  );
  for (const c of candidates) {
    if (fs.existsSync(c)) return { path: c, exists: true };
  }
  if (explicitPath) return { path: path.resolve(explicitPath), exists: false };
  const fallback = profileRelPath
    ? path.resolve(REPO_ROOT, profileRelPath.replace(/\\/g, path.sep))
    : path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-gp104', 'bin', exe);
  return { path: fallback, exists: fs.existsSync(fallback) };
}

function findBnlModelInFolder(folder) {
  if (!folder || !fs.existsSync(folder)) return null;
  let entries;
  try {
    entries = fs.readdirSync(folder);
  } catch {
    return null;
  }
  for (const name of entries) {
    if (!name.toLowerCase().endsWith('.gguf')) continue;
    const full = path.join(folder, name);
    try {
      const meta = readGgufMeta(full);
      if (isInklingBnl(meta)) return full;
    } catch { /* skip non-GGUF / unreadable */ }
  }
  return null;
}

function applyBnlProfile(opts = {}) {
  const profile = JSON.parse(fs.readFileSync(PROFILE_PATH, 'utf8'));
  const current = settingsStore.load();

  const serverInfo = resolveCudaServerPath(opts.server, profile.llama_server_path);
  const next = {
    ...current,
    ...profile,
    llama_server_path: serverInfo.path,
  };

  let modelPath = opts.model ? path.resolve(opts.model) : null;
  if (!modelPath) {
    let currentIsBnl = false;
    if (current.selected_model && fs.existsSync(current.selected_model)) {
      try {
        currentIsBnl = isInklingBnl(readGgufMeta(current.selected_model));
      } catch { /* ignore */ }
    }
    if (!currentIsBnl) {
      modelPath = findBnlModelInFolder(next.models_folder);
    }
  }

  if (modelPath) {
    next.selected_model = modelPath;
    next.default_model = modelPath;
  }

  const saved = settingsStore.save(next);
  return {
    saved,
    serverPath: serverInfo.path,
    serverExists: serverInfo.exists,
    selectedModel: saved.selected_model || null,
    uiPort: saved.ui_port || 3847,
  };
}

if (require.main === module) {
  const cli = parseCliArgs(process.argv.slice(2));
  const res = applyBnlProfile(cli);
  if (cli.json) {
    console.log(JSON.stringify(res, null, 2));
  } else {
    console.log(`[BNL] Applied Track2_BNL_MicroLoop_Full GP104 profile`);
    console.log(`[BNL] CUDA server : ${res.serverPath}${res.serverExists ? '' : ' (NOT FOUND - run scripts\\build-cuda-gp104.cmd)'}`);
    console.log(`[BNL] Model       : ${res.selectedModel || '(pick an inkling2_bnl GGUF in UI or pass path as arg 1)'}`);
    console.log(`[BNL] Config      : ctx=${res.saved.context_size} kv=${res.saved.kv_cache_type} spec=${res.saved.spec_decode} aitken_gate=${res.saved.inkling_bnl_adaptive_gate} nucleus_p=${res.saved.inkling_bnl_nucleus_p}`);
  }
}

module.exports = { applyBnlProfile, resolveCudaServerPath, findBnlModelInFolder, parseCliArgs };
