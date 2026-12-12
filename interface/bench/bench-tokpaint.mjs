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
const edge = process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const UI = process.env.UI || 'http://127.0.0.1:3847';
const RUNS = Number(process.env.RUNS || 11);

assertNoCs2();
const browser = await puppeteer.launch({
  executablePath: edge,
  headless: true,
  args: ['--headless=new', '--disable-gpu'],
  defaultViewport: { width: 1280, height: 900 },
});
const page = await browser.newPage();
await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => window.__BENCH && window.__BENCH.runSyntheticStream);

const report = { label, at: new Date().toISOString(), cases: {} };

// Short replay
{
  assertNoCs2();
  const frames = [], tok = [], l16 = [], l33 = [], parts = [];
  for (let i = 0; i < RUNS; i++) {
    assertNoCs2();
    const snap = await page.evaluate(async (nTokens) => {
      return window.__BENCH.runSyntheticStream({ nTokens, delayMs: 1, batch: 1, token: 'x' });
    }, 256);
    frames.push(...(snap.frames || []));
    tok.push(...(snap.tokenToPaint || []));
    l16.push(snap.longFrames16 || 0);
    l33.push(snap.longFrames33 || 0);
    if (snap.tokPaintParts) parts.push(...snap.tokPaintParts);
    process.stdout.write(` short ${i + 1}/${RUNS}\r`);
  }
  report.cases.synthetic_short_stream = {
    tokens: 256,
    frame_ms: stats(frames),
    token_to_paint_ms: stats(tok),
    longFrames16_per_run: stats(l16),
    longFrames33_per_run: stats(l33),
    parts_queue_ms: stats(parts.map((p) => p.queue)),
    parts_write_ms: stats(parts.map((p) => p.write)),
    parts_total_ms: stats(parts.map((p) => p.total)),
  };
  console.log('\n[short] frames', fmt(report.cases.synthetic_short_stream.frame_ms));
  console.log('[short] tok→paint', fmt(report.cases.synthetic_short_stream.token_to_paint_ms));
  console.log('[short] parts queue', fmt(report.cases.synthetic_short_stream.parts_queue_ms),
    'write', fmt(report.cases.synthetic_short_stream.parts_write_ms));
}

// Long replay
{
  assertNoCs2();
  const frames = [], tok = [], l16 = [], l33 = [], parts = [];
  const longN = Math.min(RUNS, 10);
  for (let i = 0; i < longN; i++) {
    assertNoCs2();
    const snap = await page.evaluate(async (nTokens) => {
      return window.__BENCH.runSyntheticStream({ nTokens, delayMs: 0, batch: 4, token: 'y' });
    }, 12000);
    frames.push(...(snap.frames || []));
    tok.push(...(snap.tokenToPaint || []));
    l16.push(snap.longFrames16 || 0);
    l33.push(snap.longFrames33 || 0);
    if (snap.tokPaintParts) parts.push(...snap.tokPaintParts);
    process.stdout.write(` long ${i + 1}/${longN}\r`);
  }
  report.cases.synthetic_long_stream = {
    tokens: 12000,
    frame_ms: stats(frames),
    token_to_paint_ms: stats(tok),
    longFrames16_per_run: stats(l16),
    longFrames33_per_run: stats(l33),
    parts_queue_ms: stats(parts.map((p) => p.queue)),
    parts_write_ms: stats(parts.map((p) => p.write)),
    parts_total_ms: stats(parts.map((p) => p.total)),
  };
  console.log('\n[long] frames', fmt(report.cases.synthetic_long_stream.frame_ms));
  console.log('[long] tok→paint', fmt(report.cases.synthetic_long_stream.token_to_paint_ms));
  console.log('[long] parts queue', fmt(report.cases.synthetic_long_stream.parts_queue_ms),
    'write', fmt(report.cases.synthetic_long_stream.parts_write_ms));
}

// Real llama
{
  assertNoCs2();
  const frames = [], tok = [], l16 = [], l33 = [], parts = [], previews = [];
  for (let i = 0; i < RUNS; i++) {
    assertNoCs2();
    const snap = await page.evaluate(async () => {
      return window.__BENCH.runRealStream('Reply with exactly: PONG and nothing else.', 32);
    });
    frames.push(...(snap.frames || []));
    tok.push(...(snap.tokenToPaint || []));
    l16.push(snap.longFrames16 || 0);
    l33.push(snap.longFrames33 || 0);
    if (snap.tokPaintParts) parts.push(...snap.tokPaintParts);
    previews.push(snap.contentPreview || '');
    process.stdout.write(` real ${i + 1}/${RUNS}\r`);
  }
  report.cases.real_llama_stream = {
    frame_ms: stats(frames),
    token_to_paint_ms: stats(tok),
    longFrames16_per_run: stats(l16),
    longFrames33_per_run: stats(l33),
    parts_queue_ms: stats(parts.map((p) => p.queue)),
    parts_write_ms: stats(parts.map((p) => p.write)),
    parts_total_ms: stats(parts.map((p) => p.total)),
    previews: previews.slice(0, 3),
  };
  console.log('\n[real] frames', fmt(report.cases.real_llama_stream.frame_ms));
  console.log('[real] tok→paint', fmt(report.cases.real_llama_stream.token_to_paint_ms));
  console.log('[real] parts queue', fmt(report.cases.real_llama_stream.parts_queue_ms),
    'write', fmt(report.cases.real_llama_stream.parts_write_ms));
}

await browser.close();
const out = `data/tokpaint-${label}.json`;
fs.writeFileSync(out, JSON.stringify(report, null, 2));
console.log('wrote', out);
