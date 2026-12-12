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
  gpu_layers: 'auto', // auto = -ngl auto + -fit (packs whole MoE experts)
  threads: 8,
  llama_server_path: path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-inkling2', 'bin', 'llama-server.exe'),
  inkling_llama_server_path: path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-inkling2', 'bin', 'llama-server.exe'),
  inkling_moe_ot: '',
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
};

function load() {
  ensureDirs();
  if (!fs.existsSync(SETTINGS_PATH)) {
    save(DEFAULTS);
    return { ...DEFAULTS };
  }
  try {
    const raw = JSON.parse(fs.readFileSync(SETTINGS_PATH, 'utf8'));
    const merged = { ...DEFAULTS, ...raw };
    delete merged.thinking;
    return merged;
  } catch {
    return { ...DEFAULTS };
  }
}

function save(settings) {
  ensureDirs();
  const merged = { ...DEFAULTS, ...settings };
  // Thinking levels are server-owned; never persist the derived descriptor
  delete merged.thinking;
  fs.writeFileSync(SETTINGS_PATH, JSON.stringify(merged, null, 2), 'utf8');
  return merged;
}

module.exports = { DEFAULTS, THINKING, load, save };

