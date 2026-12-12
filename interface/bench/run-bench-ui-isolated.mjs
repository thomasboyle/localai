/**
 * Spawns an isolated LocalAI UI server (DATA_DIR under %TEMP%, port 3857),
 * runs bench-ui against it, then tears down. Never touches data/chats.
 */
import os from 'os';
import path from 'path';
import fs from 'fs';
import { spawn, spawnSync } from 'child_process';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
// When copied to interface root / bench/
const CWD = fs.existsSync(path.join(process.cwd(), 'server/index.js'))
  ? process.cwd()
  : ROOT;

function assertNoCs2() {
  const r = spawnSync('cmd', ['/c', 'tasklist /FI "IMAGENAME eq cs2.exe"'], { encoding: 'utf8' });
  const out = (r.stdout || '') + (r.stderr || '');
  if (/cs2\.exe/i.test(out) && !/No tasks are running/i.test(out)) throw new Error('cs2.exe running - refuse');
}

assertNoCs2();

const dataDir = process.env.DATA_DIR || path.join(os.tmpdir(), 'localai-bench-' + process.pid);
const port = String(process.env.BENCH_UI_PORT || '3857');
if (port === '3847') { console.error('REFUSING bench port 3847 (live UI)'); process.exit(2); }
fs.mkdirSync(path.join(dataDir, 'chats'), { recursive: true });
const __benchSettingsPath = path.join(dataDir, 'settings.json');
fs.writeFileSync(__benchSettingsPath, JSON.stringify({
  temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1.1,
  max_tokens: 256, context_size: 2048, gpu_layers: 0, threads: 4,
  llama_server_path: '', llama_port: 18081, models_folder: path.join(CWD, 'models'),
  ui_port: Number(port), flash_attn: false, parallel_slots: 1, reasoning: 'off', extra_args: [],
  selected_model: null, default_model: null, unload_on_tab_close: false, unload_grace_ms: 1000,
  mcp_enabled: false, mcp_python_path: 'python', mcp_server_path: '', mcp_tools_enabled: {}, mcp_always_allow: {},
}, null, 2));

const realData = path.resolve(CWD, 'data');
if (path.resolve(dataDir) === realData) {
  console.error('REFUSING: DATA_DIR points at real store', dataDir);
  process.exit(2);
}

console.log('[isolated-bench] DATA_DIR=', dataDir);
console.log('[isolated-bench] UI_PORT=', port);

const server = spawn(process.execPath, ['server/index.js'], {
  cwd: CWD,
  env: { ...process.env, DATA_DIR: dataDir, UI_PORT: port, ALLOW_SEED_REAL: '0' },
  stdio: ['ignore', 'pipe', 'pipe'],
});
let boot = '';
server.stdout.on('data', (d) => (boot += d.toString()));
server.stderr.on('data', (d) => (boot += d.toString()));

function cleanup() {
  try {
    server.kill();
  } catch {}
  try {
    fs.rmSync(dataDir, { recursive: true, force: true });
  } catch {}
}
process.on('exit', cleanup);
process.on('SIGINT', () => {
  cleanup();
  process.exit(130);
});

const UI = `http://127.0.0.1:${port}`;
const deadline = Date.now() + 20000;
while (Date.now() < deadline) {
  try {
    const r = await fetch(UI + '/');
    if (r.ok) break;
  } catch {}
  if (server.exitCode != null) {
    console.error('server died', boot.slice(-800));
    process.exit(1);
  }
  await new Promise((r) => setTimeout(r, 200));
}

// Confirm seed refuse on a deliberate wrong call isn't needed; confirm isolation via health
const seedProbe = await fetch(UI + '/api/bench/seed-chats', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ n: 1, prefix: 'IsolationProbe' }),
});
const seedBody = await seedProbe.json().catch(() => ({}));
if (!seedProbe.ok) {
  console.error('seed failed on isolated store (unexpected)', seedProbe.status, seedBody);
  cleanup();
  process.exit(1);
}
console.log('[isolated-bench] seed probe ok', seedBody);

const args = process.argv.slice(2);
const benchArgs = ['bench/bench-ui.mjs', ...args, '--ui', UI];
// Also run utf8 roundtrip against same isolated server if requested
console.log('[isolated-bench] running', benchArgs.join(' '));
const r = spawnSync(process.execPath, benchArgs, {
  cwd: CWD,
  env: { ...process.env, DATA_DIR: dataDir, UI_PORT: port, ALLOW_SEED_REAL: '0' },
  stdio: 'inherit',
});

// utf8 test (own short server lifecycle inside test file — run after)
console.log('[isolated-bench] running test-utf8-roundtrip.mjs');
const r2 = spawnSync(process.execPath, ['test-utf8-roundtrip.mjs'], {
  cwd: CWD,
  env: { ...process.env, ALLOW_SEED_REAL: '0', BENCH_UI_PORT: '3858' },
  stdio: 'inherit',
});

cleanup();
process.exit(r.status || r2.status || 0);
