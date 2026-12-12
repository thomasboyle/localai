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
function stats(arr) {
  const a = [...arr].filter(Number.isFinite).sort((x, y) => x - y);
  const n = a.length;
  if (!n) return { n: 0 };
  const q = (p) => {
    const i = (n - 1) * p, lo = Math.floor(i), hi = Math.ceil(i);
    return lo === hi ? a[lo] : a[lo] * (hi - i) + a[hi] * (i - lo);
  };
  return { n, min: a[0], max: a[n - 1], median: q(0.5), p90: q(0.9) };
}
function fmt(s) {
  return !s || !s.n ? 'n=0' : `n=${s.n} median=${s.median.toFixed(1)} p90=${s.p90.toFixed(1)} min=${s.min.toFixed(1)} max=${s.max.toFixed(1)}`;
}

const label = process.argv[2] || 'run';
const RUNS = Math.max(10, Number(process.env.RUNS || 11));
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

// CDP for long tasks during click paths
const client = await page.createCDPSession();
await client.send('Performance.enable').catch(() => {});

await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 120000 });
await page.waitForFunction(() => window.__BENCH, { timeout: 120000 });
// Wait for initial boot refreshChats to settle
await page.waitForFunction(() => (window.state?.chats?.length || 0) > 0 || document.querySelector('.chat-row'), { timeout: 180000 }).catch(() => {});
await new Promise((r) => setTimeout(r, 500));

const meta = await page.evaluate(async () => {
  const t0 = performance.now();
  const data = await fetch('/api/chats').then((r) => r.json());
  const listMs = performance.now() - t0;
  return { listMs, n: (data.chats || []).length };
});
console.log('api /api/chats', meta);

// Pick two concrete chat ids that have messages if possible, else any
const ids = await page.evaluate(async () => {
  const data = await fetch('/api/chats').then((r) => r.json());
  const chats = data.chats || [];
  const withMsg = chats.filter((c) => (c.messageCount || 0) > 0);
  const pool = withMsg.length >= 2 ? withMsg : chats;
  return { a: pool[0]?.id, b: pool[1]?.id || pool[0]?.id, n: chats.length, withMsg: withMsg.length };
});
console.log('ids', ids);

const switchMs = [];
const newMs = [];

for (let i = 0; i < RUNS; i++) {
  assertNoCs2();
  // Switch A -> B -> measure B paint
  if (ids.a && ids.b && ids.a !== ids.b) {
    await page.evaluate((id) => window.__BENCH?.selectChat ? window.__BENCH.selectChat(id) : selectChat(id), ids.a);
    await new Promise((r) => setTimeout(r, 50));
  }
  const sw = await page.evaluate(async (id) => {
    const t0 = performance.now();
    const p = (typeof selectChat === 'function') ? selectChat(id) : window.__BENCH.selectChat(id);
    await p;
    // first paint of target: title + messages virtual list present
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const title = document.getElementById('chat-title')?.textContent || '';
    return { ms: performance.now() - t0, title, active: window.state?.activeId || null };
  }, ids.b || ids.a);
  switchMs.push(sw.ms);
  process.stdout.write(`switch ${i + 1}/${RUNS} ${sw.ms.toFixed(1)}ms\n`);
}

for (let i = 0; i < RUNS; i++) {
  assertNoCs2();
  const nw = await page.evaluate(async () => {
    const t0 = performance.now();
    await newChat();
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const ready = !!document.getElementById('input') && (document.getElementById('chat-title')?.textContent || '').length >= 0;
    return { ms: performance.now() - t0, ready, active: window.state?.activeId || null, title: document.getElementById('chat-title')?.textContent };
  });
  newMs.push(nw.ms);
  process.stdout.write(`new ${i + 1}/${RUNS} ${nw.ms.toFixed(1)}ms\n`);
}

const report = {
  label,
  at: new Date().toISOString(),
  chats: ids.n,
  api_list_ms: meta.listMs,
  select_chat_ms: stats(switchMs),
  new_chat_ms: stats(newMs),
};
console.log('SELECT', fmt(report.select_chat_ms));
console.log('NEW', fmt(report.new_chat_ms));
fs.mkdirSync('data', { recursive: true });
fs.writeFileSync(`data/chat-click-${label}.json`, JSON.stringify(report, null, 2));
await browser.close();
console.log('wrote', `data/chat-click-${label}.json`);
