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
const outDir = process.argv[2] || process.env.TEMP + '\\localai-shots';
fs.mkdirSync(outDir, { recursive: true });
const edge = process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const UI = process.env.UI || 'http://127.0.0.1:3847';
assertNoCs2();
const browser = await puppeteer.launch({
  executablePath: edge, headless: true,
  args: ['--headless=new', '--disable-gpu'],
  defaultViewport: { width: 1280, height: 900 },
});
const page = await browser.newPage();
await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => typeof newChat === 'function');

// EMPTY
await page.evaluate(async () => { await newChat(); state.messages=[]; vlist.setItems([]); updateEmptyState(); });
await new Promise((r) => setTimeout(r, 300));
// __EMPTY_STATE_FIX__: force empty state before capture
  await page.evaluate(async () => {
    if (typeof newChat === 'function') await newChat();
    if (typeof updateEmptyState === 'function') updateEmptyState();
    state.messages = [];
    if (window.vlist) vlist.setItems([], { stickToBottom: false });
    updateEmptyState();
  });
  await page.waitForFunction(() => {
    const el = document.getElementById('empty-state');
    if (!el) return false;
    const st = getComputedStyle(el);
    return st.display !== 'none' && !el.classList.contains('hidden') && !el.hidden;
  }, { timeout: 10000 });
  await page.waitForFunction(() => {
    const prog = document.getElementById('model-inline-progress');
    return !prog || prog.hidden || getComputedStyle(prog).display === 'none';
  }, { timeout: 5000 }).catch(() => {});
  await page.screenshot({ path: `${outDir}\\review-empty.png` });


// CHAT with messages + tool block (Unicode via arg — never embed in source)
const CHAT_FIXTURE = { checking: "Checking" + String.fromCharCode(0x2026), weather: "It is 12" + String.fromCharCode(0x00B0) + "C and overcast." };
await page.evaluate(async (fx) => {
  state.messages = [
    { id: 'u1', role: 'user', content: 'What is the weather in London?' },
    { id: 'a1', role: 'assistant', content: fx.checking, tools: [{ id: 't1', name: 'get_weather', args: { city: 'London' }, content: '{"temp":12}', status: 'done', ms: 20 }] },
    { id: 'a2', role: 'assistant', content: fx.weather },
  ];
  vlist.setItems(state.messages, { stickToBottom: true });
  document.querySelectorAll('.tool-block').forEach((d) => { d.open = true; });
  updateEmptyState();
  $('chat-title').textContent = 'Weather check';
  setLoadUi({ phase: 'ready', percent: 100, message: 'Health OK', error: '' });
}, CHAT_FIXTURE);
await new Promise((r) => setTimeout(r, 300));
await page.screenshot({ path: `${outDir}\\review-chat.png` });

// SIDEBAR GROUPS
await page.evaluate(async () => {
  state.showAllRecents = false;
  await refreshChats();
});
await new Promise((r) => setTimeout(r, 300));
const side = await page.$('#sidebar');
await side.screenshot({ path: `${outDir}\\review-sidebar-groups.png` });

// SELECT MODE
await page.evaluate(() => setSelectMode(true));
await new Promise((r) => setTimeout(r, 200));
await side.screenshot({ path: `${outDir}\\review-select-mode.png` });
await page.evaluate(() => setSelectMode(false));

// SETTINGS
await page.click('#btn-settings');
await page.evaluate(() => $('settings')?.classList.remove('hidden'));
await new Promise((r) => setTimeout(r, 250));
await page.screenshot({ path: `${outDir}\\review-settings.png` });

console.log('wrote review shots to', outDir);
await browser.close();

