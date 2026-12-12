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
  executablePath: edge,
  headless: true,
  args: ['--headless=new', '--disable-gpu'],
  defaultViewport: { width: 900, height: 700 },
});
const page = await browser.newPage();
await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => window.__BENCH);
await page.waitForSelector('#model-picker');

async function shotPicker(name) {
  const el = await page.$('#model-picker');
  // include a bit of footer context
  const footer = await page.$('.side-footer');
  await footer.screenshot({ path: `${outDir}\\model-picker-${name}.png` });
  console.log('wrote', `${outDir}\\model-picker-${name}.png`);
}

// READY: wait for ready or force UI
await page.waitForFunction(() => {
  const d = document.getElementById('model-status-dot');
  return d && (d.dataset.state === 'ready' || d.dataset.state === 'idle' || d.dataset.state === 'loading');
}, { timeout: 120000 });
// Prefer real ready; if idle, synthesize ready appearance for shot via setLoadUi
await page.evaluate(async () => {
  if ($('model-status-dot')?.dataset.state !== 'ready') {
    // try waiting briefly for real ready
  }
});
await page.waitForFunction(() => $('model-status-dot')?.dataset.state === 'ready', { timeout: 120000 }).catch(async () => {
  await page.evaluate(() => {
    const path = $('model-select')?.value || (state.models[0] && state.models[0].path) || '';
    if (path) $('model-select').value = path;
    updateModelQuantTag(path);
    setLoadUi({ phase: 'ready', percent: 100, message: 'Health OK', error: '' });
    updateModelPickerTooltip({ file: parseModelLabel(path).file, port: 8081, health: 'OK', phase: 'Ready', percent: 100 });
  });
});
await new Promise((r) => setTimeout(r, 300));
await shotPicker('ready');

// LOADING
await page.evaluate(() => {
  setLoadUi({ phase: 'loading_weights', percent: 42, message: 'Loading weights', error: '' });
});
await new Promise((r) => setTimeout(r, 200));
await shotPicker('loading');

// ERROR
await page.evaluate(() => {
  setLoadUi({ phase: 'error', percent: 0, message: 'Load failed', error: 'Load failed: weights missing' });
});
await new Promise((r) => setTimeout(r, 200));
await shotPicker('error');

// restore toward ready appearance without forcing a full reload if possible
await page.evaluate(() => {
  if (state.modelReady) setLoadUi({ phase: 'ready', percent: 100, message: 'Health OK', error: '' });
  else setLoadUi({ phase: 'idle', percent: 0, message: '', error: '' });
});

await browser.close();
