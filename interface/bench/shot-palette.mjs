import fs from 'fs';
import { createRequire } from 'module';
import { spawnSync } from 'child_process';
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');

function assertNoCs2() {
  const r = spawnSync('cmd', ['/c', 'tasklist /FI "IMAGENAME eq cs2.exe"'], { encoding: 'utf8' });
  const out = (r.stdout || '') + (r.stderr || '');
  if (/cs2\.exe/i.test(out) && !/No tasks are running/i.test(out)) throw new Error('cs2.exe running');
}

const label = process.argv[2] || 'before';
const outDir = process.argv[3] || process.env.TEMP + '\\localai-shots';
fs.mkdirSync(outDir, { recursive: true });
const edge = process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const UI = process.env.UI || 'http://127.0.0.1:3847';

assertNoCs2();
const browser = await puppeteer.launch({
  executablePath: edge,
  headless: true,
  args: ['--headless=new', '--disable-gpu'],
  defaultViewport: { width: 1280, height: 900 },
});
const page = await browser.newPage();
await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => window.__BENCH);

// Seed a chat with user + assistant + tool-call block + stats HUD
await page.evaluate(async () => {
  if (!state.activeId) await newChat();
  const msgs = [
    { id: 'u1', role: 'user', content: 'What is the weather in London?' },
    {
      id: 'a1',
      role: 'assistant',
      content: 'I will check that for you.',
      tools: [
        {
          id: 'tc1',
          name: 'get_weather',
          args: { city: 'London' },
          content: JSON.stringify({ temp_c: 12, conditions: 'Overcast' }, null, 2),
          status: 'done',
          ms: 42,
        },
      ],
    },
    { id: 'a2', role: 'assistant', content: 'It is currently 12C and overcast in London.' },
  ];
  state.messages = msgs;
  vlist.setItems(state.messages, { stickToBottom: true });
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  document.querySelectorAll('.tool-block').forEach((d) => { d.open = true; });
  const m = document.getElementById('metrics');
  if (m) m.textContent = 'prompt 128 · out 64 · decode 18.0 t/s · TTFT 120 ms';
  const p = document.getElementById('perf-hud');
  if (p) p.textContent = 'frame med 16.7ms · tok\to paint med 9.3ms · heap 42.0MB';
  const t = document.getElementById('chat-title');
  if (t) t.textContent = 'Weather check';
  // model-status-fixed
  const ms = document.getElementById('model-status');
  if (ms) ms.textContent = 'Model: demo.Q8_0.gguf · :8081';
  const ml = document.getElementById('model-load-label');
  if (ml) ml.textContent = 'Ready 100% — Health OK';
  const bar = document.getElementById('model-load-bar');
  if (bar) bar.style.width = '100%';
  const err = document.getElementById('model-load-error');
  if (err) err.textContent = '';
});

await new Promise((r) => setTimeout(r, 400));

const boxes = await page.evaluate(() => {
  const pick = (sel) => {
    const el = document.querySelector(sel);
    if (!el) return null;
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return {
      sel,
      x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height),
      display: cs.display, position: cs.position,
    };
  };
  return [
    '#app','#sidebar','#main','#topbar','#messages','#composer','#chat-list',
    '.side-footer','#model-select','#btn-send','#input',
  ].map(pick);
});
fs.writeFileSync(`${outDir}\\layout-${label}.json`, JSON.stringify(boxes, null, 2));

await page.screenshot({ path: `${outDir}\\chat-${label}.png`, fullPage: false });

// Open settings
await page.click('#btn-settings');
await page.waitForSelector('#settings:not(.hidden), .settings-panel', { timeout: 5000 }).catch(() => {});
await new Promise((r) => setTimeout(r, 300));
// Force visible if class toggle
await page.evaluate(() => {
  const s = document.getElementById('settings');
  if (s) s.classList.remove('hidden');
});
await new Promise((r) => setTimeout(r, 200));
await page.screenshot({ path: `${outDir}\\settings-${label}.png`, fullPage: false });

console.log('wrote', `${outDir}\\chat-${label}.png`, `${outDir}\\settings-${label}.png`);
console.log('layout', boxes.filter(Boolean).map((b) => `${b.sel}:${b.w}x${b.h}@${b.x},${b.y}`).join(' | '));
await browser.close();



