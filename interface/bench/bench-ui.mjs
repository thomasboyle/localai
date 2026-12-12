/**
 * Headless Edge (puppeteer-core) UI benchmark for LocalAI interface.
 * Never opens a visible window; kills browser on exit.
 *
 *   npm run bench:ui
 *   node bench/bench-ui.mjs --runs 11 --long-tokens 12000
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { createRequire } from 'module';
import { spawnSync } from 'child_process';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const args = process.argv.slice(2);
function flag(name, def) {
  const i = args.indexOf(`--${name}`);
  if (i >= 0) return args[i + 1] ?? true;
  return def;
}

const UI = String(flag('ui', 'http://127.0.0.1:3847'));
const RUNS = Number(flag('runs', 11));
const LONG_TOKENS = Number(flag('long-tokens', 12000));
const SHORT_TOKENS = Number(flag('short-tokens', 256));
const HUGE_N = Number(flag('huge', 5000));
const DO_REAL = flag('real', '1') !== '0';

function assertNoCs2() {
  if (process.platform !== 'win32') return;
  const r = spawnSync('cmd', ['/c', 'tasklist /FI "IMAGENAME eq cs2.exe"'], { encoding: 'utf8' });
  const out = (r.stdout || '') + (r.stderr || '');
  if (/cs2\.exe/i.test(out) && !/No tasks are running/i.test(out)) {
    throw new Error('cs2.exe is running â€” refusing heavy bench. Re-check later.');
  }
}

function stats(arr) {
  const a = [...arr].filter((x) => Number.isFinite(x)).sort((x, y) => x - y);
  const n = a.length;
  if (!n) return { n: 0 };
  const q = (p) => {
    const idx = (n - 1) * p;
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return a[lo];
    return a[lo] * (hi - idx) + a[hi] * (idx - lo);
  };
  return {
    n,
    min: a[0],
    max: a[n - 1],
    median: q(0.5),
    p90: q(0.9),
    q1: q(0.25),
    q3: q(0.75),
    iqr: q(0.75) - q(0.25),
    mean: a.reduce((s, x) => s + x, 0) / n,
  };
}

function fmt(s) {
  if (!s || !s.n) return 'n=0';
  const r = (x) => (typeof x === 'number' ? x.toFixed(3) : x);
  return `n=${s.n} median=${r(s.median)} p90=${r(s.p90)} min=${r(s.min)} max=${r(s.max)}`;
}

function findEdge() {
  const candidates = [
    process.env.EDGE_PATH,
    'C\\\\Program Files (x86)\\\\Microsoft\\\\Edge\\\\Application\\\\msedge.exe'.replace(/\\\\/g, '\\'),
    'C\\\\Program Files\\\\Microsoft\\\\Edge\\\\Application\\\\msedge.exe'.replace(/\\\\/g, '\\'),
  ].filter(Boolean);
  // fix paths
  const paths = [
    process.env.EDGE_PATH,
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  for (const p of paths) if (fs.existsSync(p)) return p;
  throw new Error('Microsoft Edge not found');
}

async function getCdpHeap(page) {
  try {
    const client = await page.createCDPSession();
    await client.send('Performance.enable');
    const { metrics } = await client.send('Performance.getMetrics');
    const map = Object.fromEntries(metrics.map((m) => [m.name, m.value]));
    return {
      JSHeapUsedSize: map.JSHeapUsedSize,
      JSHeapTotalSize: map.JSHeapTotalSize,
      Nodes: map.Nodes,
    };
  } catch (e) {
    return { error: String(e.message || e) };
  }
}

async function waitBench(page) {
  await page.waitForFunction(() => window.__BENCH && typeof window.__BENCH.runSyntheticStream === 'function', {
    timeout: 30000,
  });
}

async function main() {
  assertNoCs2();
  let puppeteer;
  try {
    puppeteer = require('puppeteer-core');
  } catch {
    console.error('puppeteer-core missing. Run: npm install --save-dev puppeteer-core');
    process.exit(1);
  }

  const edge = findEdge();
  console.log(`UI=${UI}`);
  console.log(`Edge=${edge}`);
  console.log(`runs=${RUNS} short=${SHORT_TOKENS} long=${LONG_TOKENS} huge=${HUGE_N}`);

  const browser = await puppeteer.launch({
    executablePath: edge,
    headless: true,
    dumpio: false,
    args: [
      '--headless=new',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-background-networking',
      '--mute-audio',
      '--window-position=-2400,-2400',
      '--window-size=1280,900',
    ],
    defaultViewport: { width: 1280, height: 900 },
  });

  const report = {
    at: new Date().toISOString(),
    ui: UI,
    edge,
    runs: RUNS,
    cases: {},
  };

  const page = await browser.newPage();
  page.setDefaultTimeout(300000);

  try {
    await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
    await waitBench(page);

    // --- Case A: synthetic short stream (normal reply) ---
    const shortFrames = [];
    const shortTokPaint = [];
    const shortLong16 = [];
    const shortLong33 = [];
    for (let i = 0; i < RUNS; i++) {
      assertNoCs2();
      const snap = await page.evaluate(async (nTokens) => {
        await window.__BENCH.newChat();
        return window.__BENCH.runSyntheticStream({ nTokens, delayMs: 1, batch: 1, token: 'x' });
      }, SHORT_TOKENS);
      shortFrames.push(...(snap.frames || []));
      shortTokPaint.push(...(snap.tokenToPaint || []));
      shortLong16.push(snap.longFrames16 || 0);
      shortLong33.push(snap.longFrames33 || 0);
      process.stdout.write(` short ${i + 1}/${RUNS}\r`);
    }
    report.cases.synthetic_short_stream = {
      tokens: SHORT_TOKENS,
      frame_ms: stats(shortFrames),
      token_to_paint_ms: stats(shortTokPaint),
      longFrames16_per_run: stats(shortLong16),
      longFrames33_per_run: stats(shortLong33),
      note: 'synthetic SSE, batch=1, delayMs=1 (cadence for frame sampling)',
    };
    console.log('\n[short] frames', fmt(report.cases.synthetic_short_stream.frame_ms));
    console.log('[short] tokâ†’paint', fmt(report.cases.synthetic_short_stream.token_to_paint_ms));

    // --- Case B: synthetic LONG stream ---
    const longFrames = [];
    const longTokPaint = [];
    const longLong16 = [];
    const longLong33 = [];
    const longRuns = Math.max(5, Math.min(RUNS, 7)); // long streams are heavy; still â‰¥5, aim â‰¥10 if runs large
    const longN = Math.max(5, RUNS >= 10 ? 10 : longRuns);
    for (let i = 0; i < longN; i++) {
      assertNoCs2();
      const snap = await page.evaluate(async (nTokens) => {
        await window.__BENCH.newChat();
        return window.__BENCH.runSyntheticStream({ nTokens, delayMs: 0, batch: 4, token: 'y' });
      }, LONG_TOKENS);
      longFrames.push(...(snap.frames || []));
      longTokPaint.push(...(snap.tokenToPaint || []));
      longLong16.push(snap.longFrames16 || 0);
      longLong33.push(snap.longFrames33 || 0);
      process.stdout.write(` long ${i + 1}/${longN} content=${snap.contentLen}   \r`);
    }
    report.cases.synthetic_long_stream = {
      tokens: LONG_TOKENS,
      runs: longN,
      frame_ms: stats(longFrames),
      token_to_paint_ms: stats(longTokPaint),
      longFrames16_per_run: stats(longLong16),
      longFrames33_per_run: stats(longLong33),
      note: `synthetic SSE, batch=4, delayMs=0, nRuns=${longN}`,
    };
    console.log('\n[long] frames', fmt(report.cases.synthetic_long_stream.frame_ms));
    console.log('[long] tokâ†’paint', fmt(report.cases.synthetic_long_stream.token_to_paint_ms));

    // --- Case C: huge chat scroll ---
    const scrollFrameSets = [];
    const heapBefore = [];
    const heapAfter = [];
    const cdpBefore = [];
    const cdpAfter = [];
    const scrollLong16 = [];
    const scrollLong33 = [];
    for (let i = 0; i < RUNS; i++) {
      assertNoCs2();
      await page.evaluate(async (n) => {
        await window.__BENCH.newChat();
        return window.__BENCH.seedHugeChat(n);
      }, HUGE_N);
      const hb = await page.evaluate(() => {
        window.__BENCH.reset();
        return performance.memory
          ? performance.memory.usedJSHeapSize
          : null;
      });
      const cb = await getCdpHeap(page);
      const snap = await page.evaluate(async () => window.__BENCH.scrollTopToBottom({ steps: 50, settleMs: 12 }));
      const ha = await page.evaluate(() => (performance.memory ? performance.memory.usedJSHeapSize : null));
      const ca = await getCdpHeap(page);
      scrollFrameSets.push(...(snap.frames || []));
      if (hb != null) heapBefore.push(hb / 1048576);
      if (ha != null) heapAfter.push(ha / 1048576);
      if (cb.JSHeapUsedSize != null) cdpBefore.push(cb.JSHeapUsedSize / 1048576);
      if (ca.JSHeapUsedSize != null) cdpAfter.push(ca.JSHeapUsedSize / 1048576);
      scrollLong16.push(snap.longFrames16 || 0);
      scrollLong33.push(snap.longFrames33 || 0);
      process.stdout.write(` scroll ${i + 1}/${RUNS}\r`);
    }
    report.cases.huge_chat_scroll = {
      messages: HUGE_N,
      frame_ms: stats(scrollFrameSets),
      longFrames16_per_run: stats(scrollLong16),
      longFrames33_per_run: stats(scrollLong33),
      js_heap_before_MB: stats(heapBefore),
      js_heap_after_MB: stats(heapAfter),
      cdp_heap_before_MB: stats(cdpBefore),
      cdp_heap_after_MB: stats(cdpAfter),
      note: 'programmatic topâ†’bottom scroll with captureFrames',
    };
    console.log('\n[scroll] frames', fmt(report.cases.huge_chat_scroll.frame_ms));
    console.log('[scroll] heap before MB', fmt(report.cases.huge_chat_scroll.js_heap_before_MB));
    console.log('[scroll] heap after MB', fmt(report.cases.huge_chat_scroll.js_heap_after_MB));

    // --- Case C2: sidebar with 5k chats scroll ---
    {
      assertNoCs2();
      console.log('\n[sidebar] seeding 5000 chatsâ€¦');
      await page.evaluate(async () => window.__BENCH.seedManyChats(5000));
      const sideFrames = [];
      const sideLong16 = [];
      const sideLong33 = [];
      const sideN = Math.min(RUNS, 11);
      for (let i = 0; i < sideN; i++) {
        assertNoCs2();
        const snap = await page.evaluate(async () => window.__BENCH.scrollChatList({ steps: 50, settleMs: 12 }));
        sideFrames.push(...(snap.frames || []));
        sideLong16.push(snap.longFrames16 || 0);
        sideLong33.push(snap.longFrames33 || 0);
        process.stdout.write(` sidebar-scroll ${i + 1}/${sideN}\r`);
      }
      report.cases.sidebar_chat_list_scroll = {
        chats: 5000,
        runs: sideN,
        frame_ms: stats(sideFrames),
        longFrames16_per_run: stats(sideLong16),
        longFrames33_per_run: stats(sideLong33),
        note: 'virtualised recents list, programmatic topâ†’bottom',
      };
      console.log('\n[sidebar] frames', fmt(report.cases.sidebar_chat_list_scroll.frame_ms));
    }

    // --- Case D: one real llama-server stream (if feasible) ---
    if (DO_REAL) {
      try {
        assertNoCs2();
        const realSnaps = [];
        const realN = Math.min(RUNS, 11);
        for (let i = 0; i < realN; i++) {
          const snap = await page.evaluate(async () => {
            await window.__BENCH.newChat();
            return window.__BENCH.runRealStream('Reply with exactly: PONG and nothing else.', 32);
          });
          if (snap.contentPreview && /error/i.test(snap.contentPreview)) {
            throw new Error(snap.contentPreview);
          }
          realSnaps.push(snap);
          process.stdout.write(` real ${i + 1}/${realN}\r`);
        }
        const rf = realSnaps.flatMap((s) => s.frames || []);
        const rt = realSnaps.flatMap((s) => s.tokenToPaint || []);
        report.cases.real_llama_stream = {
          runs: realN,
          frame_ms: stats(rf),
          token_to_paint_ms: stats(rt),
          longFrames16_per_run: stats(realSnaps.map((s) => s.longFrames16 || 0)),
          longFrames33_per_run: stats(realSnaps.map((s) => s.longFrames33 || 0)),
          previews: realSnaps.map((s) => s.contentPreview),
          note: 'live llama-server via /api/v1/chat/completions',
        };
        console.log('\n[real] frames', fmt(report.cases.real_llama_stream.frame_ms));
        console.log('[real] tokâ†’paint', fmt(report.cases.real_llama_stream.token_to_paint_ms));
      } catch (e) {
        report.cases.real_llama_stream = { error: String(e.message || e), note: 'skipped/failed' };
        console.log('\n[real] FAILED', e.message || e);
      }
    }

    // Jank summary
    report.jank = {};
    for (const [name, c] of Object.entries(report.cases)) {
      if (!c.frame_ms || !c.frame_ms.n) continue;
      const frames = null; // per-case aggregates already in longFrames*_per_run
      report.jank[name] = {
        frame_p90_ms: c.frame_ms.p90,
        frame_max_ms: c.frame_ms.max,
        median_long16_per_run: c.longFrames16_per_run?.median,
        median_long33_per_run: c.longFrames33_per_run?.median,
        suspect_jank: (c.frame_ms.p90 != null && c.frame_ms.p90 > 18) || (c.longFrames16_per_run?.median > 2),
      };
    }
  } finally {
    try { await browser.close(); } catch { /* */ }
    // Ensure no stray Edge from this run
    if (process.platform === 'win32') {
      // only kill headless leftovers matching remote-debugging is hard; puppeteer.close should suffice
    }
  }

  const dataDir = path.join(ROOT, 'data');
  fs.mkdirSync(dataDir, { recursive: true });
  const jsonPath = path.join(dataDir, 'bench-report.json');
  let prev = {};
  if (fs.existsSync(jsonPath)) {
    try { prev = JSON.parse(fs.readFileSync(jsonPath, 'utf8')); } catch { /* */ }
  }
  const out = { ...prev, ui_puppeteer: report, updatedAt: report.at };
  fs.writeFileSync(jsonPath, JSON.stringify(out, null, 2));

  const summaryPath = path.join(dataDir, 'bench-ui-summary.md');
  const lines = [];
  lines.push(`# UI bench summary`);
  lines.push(`At: ${report.at}`);
  lines.push('');
  lines.push('| metric | n | median | p90 | min | max | notes |');
  lines.push('|---|---:|---:|---:|---:|---:|---|');
  function row(metric, s, notes) {
    if (!s || !s.n) {
      lines.push(`| ${metric} | 0 | â€” | â€” | â€” | â€” | ${notes || ''} |`);
      return;
    }
    lines.push(
      `| ${metric} | ${s.n} | ${s.median.toFixed(3)} | ${s.p90.toFixed(3)} | ${s.min.toFixed(3)} | ${s.max.toFixed(3)} | ${notes || ''} |`
    );
  }
  for (const [name, c] of Object.entries(report.cases)) {
    if (c.error) {
      lines.push(`| ${name} | â€” | â€” | â€” | â€” | â€” | ERROR: ${c.error} |`);
      continue;
    }
    row(`${name} Â· frame_ms`, c.frame_ms, c.note || '');
    if (c.token_to_paint_ms) row(`${name} Â· token_to_paint_ms`, c.token_to_paint_ms, '');
    if (c.js_heap_before_MB) row(`${name} Â· heap_before_MB`, c.js_heap_before_MB, '');
    if (c.js_heap_after_MB) row(`${name} Â· heap_after_MB`, c.js_heap_after_MB, '');
    if (c.longFrames16_per_run) row(`${name} Â· long>16.7 count/run`, c.longFrames16_per_run, '');
    if (c.longFrames33_per_run) row(`${name} Â· long>33 count/run`, c.longFrames33_per_run, '');
  }
  lines.push('');
  lines.push('## Jank flags');
  for (const [k, v] of Object.entries(report.jank || {})) {
    lines.push(`- ${k}: suspect=${v.suspect_jank} p90=${v.frame_p90_ms?.toFixed?.(2)} max=${v.frame_max_ms?.toFixed?.(2)} med_long16=${v.median_long16_per_run} med_long33=${v.median_long33_per_run}`);
  }
  fs.writeFileSync(summaryPath, lines.join('\n'));
  console.log(`\nWrote ${jsonPath}`);
  console.log(`Wrote ${summaryPath}`);
  console.log(lines.join('\n'));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

// Click-path benches (select chat / new chat)
{
  const r = spawnSync(process.execPath, ['bench/bench-chat-click.mjs', 'ui'], { stdio: 'inherit', env: process.env });
  if (r.status) process.exit(r.status);
}

// Click-path benches (select chat / new chat)
{
  const r = spawnSync(process.execPath, ['bench/bench-chat-click.mjs', 'ui'], { stdio: 'inherit', env: process.env });
  if (r.status) process.exit(r.status);
}

