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
  return !s || !s.n ? 'n=0' : `n=${s.n} median=${s.median.toFixed(3)} p90=${s.p90.toFixed(3)} min=${s.min.toFixed(3)} max=${s.max.toFixed(3)}`;
}

const label = process.argv[2] || 'run';
const RUNS = Math.max(10, Number(process.env.RUNS || 11));
const COLD_RUNS = Math.max(10, Number(process.env.COLD_RUNS || 11));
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

await page.evaluateOnNewDocument(() => {
  window.__LONG_TASKS = [];
  try {
    const po = new PerformanceObserver((list) => {
      for (const e of list.getEntries()) {
        window.__LONG_TASKS.push({ name: e.name, duration: e.duration, startTime: e.startTime });
      }
    });
    po.observe({ entryTypes: ['longtask', 'measure'] });
  } catch (_) { /* */ }
});

await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => window.__BENCH && window.__BENCH.seedManyChats);

let seeded = await page.evaluate(async () => {
  const list = await fetch('/api/chats').then((r) => r.json());
  const n = (list.chats || []).length;
  if (n >= 5000) return { n, seeded: false };
  return Object.assign(await window.__BENCH.seedManyChats(5000), { seeded: true });
});
console.log('chats', seeded);

// Cold remount runs: first setItems+render measured inside frame window
const coldFrames = [], coldRenders = [], coldWalls = [], coldMaxFrames = [];
for (let i = 0; i < COLD_RUNS; i++) {
  assertNoCs2();
  const snap = await page.evaluate(() => window.__BENCH.measureColdChatList());
  const fr = snap.frames || [];
  coldFrames.push(...fr);
  coldRenders.push(...(snap.renderMs || []));
  if (Number.isFinite(snap.wallMs)) coldWalls.push(snap.wallMs);
  if (fr.length) coldMaxFrames.push(Math.max(...fr));
  process.stdout.write(`cold ${i + 1}/${COLD_RUNS} wall=${(snap.wallMs||0).toFixed(1)} render=${(snap.lastRenderMs||0).toFixed(2)} maxF=${fr.length?Math.max(...fr).toFixed(1):'-'}\n`);
}

const frames = [], l16 = [], l33 = [], renders = [];
for (let i = 0; i < RUNS; i++) {
  assertNoCs2();
  const snap = await page.evaluate(() => window.__BENCH.scrollChatList({ steps: 50, settleMs: 12, warmUp: true }));
  frames.push(...(snap.frames || []));
  l16.push(snap.longFrames16 || 0);
  l33.push(snap.longFrames33 || 0);
  renders.push(...(snap.renderMs || []));
  process.stdout.write(`scroll ${i + 1}/${RUNS}\r`);
}
const longTasks = await page.evaluate(() => (window.__LONG_TASKS || []).slice(-50));
const report = {
  label,
  at: new Date().toISOString(),
  chats: seeded.n,
  cold: {
    runs: COLD_RUNS,
    max_frame_per_run: stats(coldMaxFrames),
    frame_ms: stats(coldFrames),
    render_ms: stats(coldRenders),
    wall_ms: stats(coldWalls),
  },
  sidebar_chat_list_scroll: {
    chats: seeded.n,
    runs: RUNS,
    frame_ms: stats(frames),
    longFrames16_per_run: stats(l16),
    longFrames33_per_run: stats(l33),
    render_ms: stats(renders),
  },
  longTasksSample: longTasks,
};
console.log('\nCOLD max-frame/run', fmt(report.cold.max_frame_per_run));
console.log('COLD render', fmt(report.cold.render_ms));
console.log('COLD wall', fmt(report.cold.wall_ms));
console.log('SCROLL frames', fmt(report.sidebar_chat_list_scroll.frame_ms));
console.log('SCROLL render', fmt(report.sidebar_chat_list_scroll.render_ms));
console.log('long>18', fmt(report.sidebar_chat_list_scroll.longFrames16_per_run));
console.log('long>33', fmt(report.sidebar_chat_list_scroll.longFrames33_per_run));
fs.writeFileSync(`data/hitch-${label}.json`, JSON.stringify(report, null, 2));
await browser.close();
console.log('wrote', `data/hitch-${label}.json`);
