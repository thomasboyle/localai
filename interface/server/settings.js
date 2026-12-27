'use strict';
const fs = require('fs');
const path = require('path');
const { SETTINGS_PATH, ensureDirs, REPO_ROOT } = require('./paths');
const { THINKING } = require('./reasoning');

const DEFAULTS = {
  temperature: 0.7,
  top_p: 0.95,
  top_k: 40,
  min_p: 0.05,
  repeat_penalty: 1.0,
  presence_penalty: 1.5,
  max_tokens: 2048,
  context_size: 8192,
  ubatch_size: 512, // avoids splitting prompts across CPU-offloaded MoE layers
  kv_cache_type: 'f16', // matched -ctk/-ctv ('f16', 'q8_0', 'q5_1', or split 'q8_0/q5_1' for Nanbeige Q6_K QAT)
  spec_decode: 'none', // opt-in lossless speculative decoding ('none' | 'ngram-mod' | 'draft-dflash2' | 'draft-dspark' | 'ngram-mod,draft-dflash2' | 'ngram-mod,draft-dspark' | 'draft')
  spec_ctx_reserve: null, // tokens reserved below context_size when draft spec is on (default 128)
  draft_model: null, // optional path to speculative draft GGUF (e.g. Nanbeige4.3-3B-Dflash2-Q4_K_M-shortlist32k.gguf)
  gpu_layers: 'auto', // auto = -ngl auto + -fit (or core-first -ot on looped MoE)
  load_mode: 'mmap', // fast memory-mapped weight loading ('mmap' | 'auto' | 'dio' | 'none' | 'mlock' | 'mmap+mlock')
  skip_warmup: true, // pass --no-warmup so llama-server skips throwaway startup forward pass before /health OK
  inkling_decode_residency: false, // opt-in CUDA/Vulkan placement after --inkling-residency A/B
  inkling_expert_cache_mib: 0, // CUDA only: replace static expert placement with a bounded cache
  inkling_bnl_adaptive_gate: true, // Track2_BNL_MicroLoop_Full: enable zero-sync Aitken Delta^2 + composite loop gate
  inkling_bnl_nucleus_p: 0.96, // Track2_BNL_MicroLoop_Full: dynamic nucleus top-k cumulative mass threshold
  vulkan_device: 'Vulkan0', // Vulkan device name passed via --device (empty or 'auto' lets llama-server decide)
  threads: 8,
  llama_server_path: path.join(
    REPO_ROOT,
    'llama.cpp',
    'build-vulkan',
    'bin',
    process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
  ),
  llama_port: 8081,
  models_folder: path.join(REPO_ROOT, 'models'),
  ui_port: 3847,
  flash_attn: true,
  parallel_slots: 1,
  reasoning: 'on',
  extra_args: ['-fa', 'on', '-np', '1', '--no-ui', '--jinja'],
  selected_model: null,
  default_model: null, // path or null/'None' — auto-load on fresh session
  unload_on_tab_close: true,
  unload_grace_ms: 8000,
  mcp_enabled: true,
  mcp_python_path: 'python',
  mcp_server_path: path.join(REPO_ROOT, 'mcp', 'mcp.py'),
  mcp_agent_path: path.join(REPO_ROOT, 'mcp', 'agent.py'),
  mcp_bridge_simulate: false,
  mcp_tools_enabled: {},
  mcp_always_allow: {},
  // PRH paper (arXiv:2610.39302 Sec 5.1): caption text-only LLMs when no mmproj is loaded.
  prh_image_bridge: 'auto', // auto | on | off
  prh_captioner_bundle: null, // path to prh-proof captioner.pt
  prh_captioner_python: null, // null -> mcp_python_path
};

let dirsEnsured = false;
let cache = null; // { path, mtimeMs, size, data }

function ensureDirsOnce() {
  if (dirsEnsured) return;
  ensureDirs();
  dirsEnsured = true;
}

function load() {
  try {
    const st = fs.statSync(SETTINGS_PATH);
    if (cache && cache.path === SETTINGS_PATH && cache.mtimeMs === st.mtimeMs && cache.size === st.size) {
      return { ...cache.data };
    }
    const raw = JSON.parse(fs.readFileSync(SETTINGS_PATH, 'utf8'));
    const merged = { ...DEFAULTS, ...raw };
    delete merged.thinking;
    cache = { path: SETTINGS_PATH, mtimeMs: st.mtimeMs, size: st.size, data: merged };
    return { ...merged };
  } catch (e) {
    if (e && e.code === 'ENOENT') {
      dirsEnsured = false;
      ensureDirsOnce();
      save(DEFAULTS);
      return { ...DEFAULTS };
    }
    return { ...DEFAULTS };
  }
}

function save(settings) {
  ensureDirsOnce();
  const merged = { ...DEFAULTS, ...settings };
  // Thinking levels are server-owned; never persist the derived descriptor
  delete merged.thinking;
  const serialized = JSON.stringify(merged, null, 2);
  try {
    fs.writeFileSync(SETTINGS_PATH, serialized, 'utf8');
  } catch (e) {
    if (e && e.code === 'ENOENT') {
      dirsEnsured = false;
      ensureDirsOnce();
      fs.writeFileSync(SETTINGS_PATH, serialized, 'utf8');
    } else {
      throw e;
    }
  }
  try {
    const st = fs.statSync(SETTINGS_PATH);
    cache = { path: SETTINGS_PATH, mtimeMs: st.mtimeMs, size: st.size, data: merged };
  } catch {
    cache = null;
  }
  return { ...merged };
}

module.exports = { DEFAULTS, THINKING, load, save };

