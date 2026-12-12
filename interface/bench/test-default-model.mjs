import { createRequire } from 'module';
import { spawnSync } from 'child_process';
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');

function assertNoCs2() {
  const r = spawnSync('cmd', ['/c', 'tasklist /FI "IMAGENAME eq cs2.exe"'], { encoding: 'utf8' });
  const out = (r.stdout || '') + (r.stderr || '');
  if (/cs2\.exe/i.test(out) && !/No tasks are running/i.test(out)) throw new Error('cs2.exe running');
}

const edge = process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const UI = process.env.UI || 'http://127.0.0.1:3847';
assertNoCs2();

async function api(path, opts) {
  const res = await fetch(UI + path, opts);
  if (!res.ok) throw new Error(await res.text());
  return res.headers.get('content-type')?.includes('json') ? res.json() : res.text();
}

const settings = await api('/api/settings');
const models = (await api('/api/models?folder=' + encodeURIComponent(settings.models_folder || ''))).models || [];
if (!models.length) throw new Error('no models in folder');
const modelA = models[0].path;
const modelB = models[Math.min(1, models.length - 1)].path;
const missing = (settings.models_folder || 'D:\\C++\\LocalAI\\models') + '\\__missing_default__.gguf';
console.log('models', models.length, 'A', modelA.split(/[/\\]/).pop(), 'B', modelB.split(/[/\\]/).pop());

const browser = await puppeteer.launch({
  executablePath: edge,
  headless: true,
  args: ['--headless=new', '--disable-gpu'],
  defaultViewport: { width: 1100, height: 800 },
});

async function withPage(fn) {
  const page = await browser.newPage();
  const result = await fn(page);
  await page.close();
  return result;
}

const results = [];

// --- Test 1: fresh open loads default ---
await api('/api/settings', {
  method: 'PUT',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ ...settings, default_model: modelA }),
});
{
  const r = await withPage(async (page) => {
    await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.evaluate(() => {
      sessionStorage.removeItem('localai_session_model');
      sessionStorage.removeItem('localai_session_model_set');
    });
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__BENCH);
    // wait for load attempt
    await page.waitForFunction(() => {
      const label = document.getElementById('model-load-label')?.textContent || '';
      const err = document.getElementById('model-load-error')?.textContent || '';
      return /Ready|Loading|Starting|Queued|Error|Warming|weights/i.test(label) || err;
    }, { timeout: 120000 });
    // allow ready
    await page.waitForFunction(() => {
      const label = document.getElementById('model-load-label')?.textContent || '';
      return /Ready/i.test(label) || /Error|not found|missing/i.test(document.getElementById('model-load-error')?.textContent || '');
    }, { timeout: 180000 }).catch(() => {});
    return page.evaluate(() => ({
      select: document.getElementById('model-select')?.value || '',
      label: document.getElementById('model-load-label')?.textContent || '',
      status: document.getElementById('model-status')?.textContent || '',
      err: document.getElementById('model-load-error')?.textContent || '',
      sessionSet: sessionStorage.getItem('localai_session_model_set'),
      ready: !!(window.state && window.state.modelReady),
    }));
  });
  const ok = r.select === modelA && /Ready/i.test(r.label + r.status);
  results.push({ name: 'fresh_open_loads_default', ok, r });
  console.log(ok ? 'PASS' : 'FAIL', 'fresh_open_loads_default', r.label, r.status);
}

// --- Test 2: manual pick survives refresh (not overridden by default) ---
await api('/api/settings', {
  method: 'PUT',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ ...(await api('/api/settings')), default_model: modelA }),
});
{
  const r = await withPage(async (page) => {
    await page.goto(UI + '/', { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__BENCH);
    await page.evaluate((path) => {
      sessionStorage.setItem('localai_session_model_set', '1');
      sessionStorage.setItem('localai_session_model', path);
    }, modelB);
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__BENCH);
    await page.waitForFunction(() => {
      const label = document.getElementById('model-load-label')?.textContent || '';
      return /Ready/i.test(label) || /Error|missing/i.test(document.getElementById('model-load-error')?.textContent || '');
    }, { timeout: 180000 }).catch(() => {});
    return page.evaluate(() => ({
      select: document.getElementById('model-select')?.value || '',
      label: document.getElementById('model-load-label')?.textContent || '',
      status: document.getElementById('model-status')?.textContent || '',
      session: sessionStorage.getItem('localai_session_model'),
    }));
  });
  const ok = r.select === modelB && r.session === modelB && /Ready/i.test(r.label + r.status);
  results.push({ name: 'manual_pick_survives_refresh', ok, r });
  console.log(ok ? 'PASS' : 'FAIL', 'manual_pick_survives_refresh', r.select === modelB, r.label);
}

// --- Test 3: None => no auto-load on fresh session ---
await api('/api/settings', {
  method: 'PUT',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ ...(await api('/api/settings')), default_model: null }),
});
{
  const r = await withPage(async (page) => {
    await page.goto(UI + '/', { waitUntil: 'domcontentloaded' });
    await page.evaluate(() => {
      sessionStorage.removeItem('localai_session_model');
      sessionStorage.removeItem('localai_session_model_set');
    });
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__BENCH);
    await new Promise((r) => setTimeout(r, 2500));
    return page.evaluate(() => ({
      label: document.getElementById('model-load-label')?.textContent || '',
      status: document.getElementById('model-status')?.textContent || '',
      err: document.getElementById('model-load-error')?.textContent || '',
      ready: !!(window.state && window.state.modelReady),
      // selectModelAuto sets Loading… on status; Idle means we did not start
    }));
  });
  const started = /Loading|Starting|Queued|weights|Warming|Ready/i.test(r.label + r.status);
  const ok = !started && /Idle/i.test(r.label);
  results.push({ name: 'none_no_autoload', ok, r, started });
  console.log(ok ? 'PASS' : 'FAIL', 'none_no_autoload', r);
}

// --- Test 4: missing default shows inline error ---
await api('/api/settings', {
  method: 'PUT',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ ...(await api('/api/settings')), default_model: missing }),
});
{
  const r = await withPage(async (page) => {
    await page.goto(UI + '/', { waitUntil: 'domcontentloaded' });
    await page.evaluate(() => {
      sessionStorage.removeItem('localai_session_model');
      sessionStorage.removeItem('localai_session_model_set');
    });
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__BENCH);
    await page.waitForFunction(() => (document.getElementById('model-load-error')?.textContent || '').length > 0, { timeout: 15000 });
    return page.evaluate(() => ({
      err: document.getElementById('model-load-error')?.textContent || '',
      label: document.getElementById('model-load-label')?.textContent || '',
    }));
  });
  const ok = /Default model not found/i.test(r.err);
  results.push({ name: 'missing_default_inline_error', ok, r });
  console.log(ok ? 'PASS' : 'FAIL', 'missing_default_inline_error', r.err);
}

// restore default_model to modelA for continued use
await api('/api/settings', {
  method: 'PUT',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ ...(await api('/api/settings')), default_model: modelA }),
});

await browser.close();
const failed = results.filter((x) => !x.ok);
console.log(JSON.stringify({ failed: failed.length, results }, null, 2));
if (failed.length) process.exit(1);
