import fs from 'fs';
import path from 'path';
import os from 'os';
import { createRequire } from 'module';
import { spawn, spawnSync } from 'child_process';
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');

function assertNoCs2() {
  const r = spawnSync('cmd', ['/c', 'tasklist /FI "IMAGENAME eq cs2.exe"'], { encoding: 'utf8' });
  const out = (r.stdout || '') + (r.stderr || '');
  if (/cs2\.exe/i.test(out) && !/No tasks are running/i.test(out)) throw new Error('cs2.exe running');
}

const edge = process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const dataDir = path.join(os.tmpdir(), 'localai-utf8-' + process.pid);
const UI_PORT = String(process.env.BENCH_UI_PORT || '3858');
if (UI_PORT === '3847') throw new Error('refuse live port');
fs.mkdirSync(path.join(dataDir, 'chats'), { recursive: true });
fs.writeFileSync(path.join(dataDir, 'settings.json'), JSON.stringify({
  temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1.1,
  max_tokens: 256, context_size: 2048, gpu_layers: 0, threads: 4,
  llama_server_path: '', llama_port: 18081, models_folder: path.join(process.cwd(), 'models'),
  ui_port: Number(UI_PORT), flash_attn: false, parallel_slots: 1, reasoning: 'off', extra_args: [],
  selected_model: null, default_model: null, unload_on_tab_close: false, unload_grace_ms: 1000,
  mcp_enabled: false, mcp_python_path: 'python', mcp_server_path: '', mcp_tools_enabled: {}, mcp_always_allow: {},
}, null, 2));

assertNoCs2();
const child = spawn(process.execPath, ['server/index.js'], {
  env: { ...process.env, DATA_DIR: dataDir, UI_PORT, ALLOW_SEED_REAL: '0' },
  stdio: ['ignore', 'pipe', 'pipe'],
  cwd: process.cwd(),
});
let boot = '';
child.stdout.on('data', (d) => (boot += d));
child.stderr.on('data', (d) => (boot += d));
const UI = `http://127.0.0.1:${UI_PORT}`;
const deadline = Date.now() + 15000;
while (Date.now() < deadline) {
  try {
    const r = await fetch(UI + '/');
    if (r.ok) break;
  } catch {}
  if (child.exitCode != null) {
    console.error(boot.slice(-500));
    process.exit(1);
  }
  await new Promise((r) => setTimeout(r, 200));
}

const SAMPLE = 'Dash \u2014 middot \u00B7 arrow \u2192 ellipsis \u2026 degree 12\u00B0C';
const browser = await puppeteer.launch({
  executablePath: edge,
  headless: true,
  args: ['--headless=new', '--disable-gpu'],
  defaultViewport: { width: 1100, height: 800 },
});
const page = await browser.newPage();
await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => typeof newChat === 'function');

const result = await page.evaluate(async (sample) => {
  await newChat();
  const chatId = state.activeId || state.draftChat?.id;
  const userMsg = { id: crypto.randomUUID(), role: 'user', content: sample, createdAt: Date.now() };
  const asstMsg = {
    id: crypto.randomUUID(),
    role: 'assistant',
    content: 'Checking' + '\u2026' + ' It is 12' + '\u00B0' + 'C.',
    tools: [{ id: 't1', name: 'get_weather', args: { city: 'London' }, content: '{"temp":12}', status: 'done', ms: 20 }],
    createdAt: Date.now(),
  };
  const chat = {
    id: chatId,
    title: 'UTF-8 roundtrip',
    createdAt: Date.now(),
    updatedAt: Date.now(),
    messages: [userMsg, asstMsg],
  };
  await api('/api/chats/' + chatId, { method: 'PUT', body: JSON.stringify(chat) });
  state.draftChat = null;
  state.activeId = chatId;
  const loaded = await fetch('/api/chats/' + chatId).then((r) => r.json());
  const stored = (loaded.messages || []).find((m) => m.role === 'user')?.content || '';
  state.messages = loaded.messages || [];
  vlist.setItems(state.messages, { stickToBottom: true });
  document.querySelectorAll('.tool-block').forEach((d) => (d.open = true));
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const rendered = document.querySelector('.msg.user .body')?.textContent || '';
  const summary = document.querySelector('.tool-block summary')?.textContent || '';
  const asst = [...document.querySelectorAll('.msg.assistant .body')].map((el) => el.textContent).join(' | ');
  return { stored, rendered, summary, asst, chatId };
}, SAMPLE);

await browser.close();
try { child.kill(); } catch {}
try { fs.rmSync(dataDir, { recursive: true, force: true }); } catch {}

const ok =
  result.stored === SAMPLE &&
  result.rendered === SAMPLE &&
  result.summary.includes('\u00B7') &&
  result.summary.includes('get_weather') &&
  result.asst.includes('\u2026') &&
  result.asst.includes('\u00B0') &&
  !/Ã|Â|â€/.test(result.summary + result.asst + result.stored);

const report = { ok, result, sample: SAMPLE };
console.log(JSON.stringify(report, null, 2));
fs.writeFileSync('data/utf8-roundtrip.json', JSON.stringify(report, null, 2));
if (!ok) process.exit(1);
