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
  defaultViewport: { width: 1100, height: 800 },
});
const page = await browser.newPage();
await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => typeof updateModelSelectFace === 'function' && document.getElementById('model-select-name'));

const models = await page.evaluate(async () => {
  const settings = await fetch('/api/settings').then((r) => r.json());
  const data = await fetch('/api/models?folder=' + encodeURIComponent(settings.models_folder || '')).then((r) => r.json());
  return (data.models || []).map((m) => m.path);
});
if (models.length < 1) throw new Error('no models');
const longPath = models.find((p) => /4B/i.test(p)) || models[0];
const shortPath = models.find((p) => /0\.8B|0_8B/i.test(p)) || models[Math.min(1, models.length - 1)];

async function measure(path, sideWidth) {
  return page.evaluate(({ path, sideWidth }) => {
    const side = document.getElementById('sidebar');
    if (sideWidth) {
      side.style.width = sideWidth + 'px';
      side.style.minWidth = sideWidth + 'px';
      side.style.maxWidth = sideWidth + 'px';
    } else {
      side.style.width = '';
      side.style.minWidth = '';
      side.style.maxWidth = '';
    }
    const sel = document.getElementById('model-select');
    sel.value = path;
    updateModelSelectFace(path);
    setLoadUi({ phase: 'ready', percent: 100, message: 'Health OK', error: '' });
    const name = document.getElementById('model-select-name');
    const tag = document.getElementById('model-quant-tag');
    const dot = document.getElementById('model-status-dot');
    const cs = getComputedStyle(name);
    return {
      path,
      sideWidth: Math.round(side.getBoundingClientRect().width),
      nameText: name.textContent,
      nameClient: name.clientWidth,
      nameScroll: name.scrollWidth,
      truncated: name.scrollWidth > name.clientWidth + 1,
      ellipsis: cs.textOverflow,
      overflow: cs.overflow,
      whiteSpace: cs.whiteSpace,
      quant: tag.hidden ? null : tag.textContent,
      quantVisible: !tag.hidden && tag.getBoundingClientRect().width > 0,
      quantFull: !tag.hidden ? tag.scrollWidth <= tag.clientWidth + 1 : true,
      dotVisible: dot.getBoundingClientRect().width >= 7,
    };
  }, { path, sideWidth });
}

const cases = [];
for (const [label, path] of [['long', longPath], ['short', shortPath]]) {
  for (const w of [null, 200]) {
    const m = await measure(path, w);
    cases.push({ label, forcedWidth: w, ...m });
    console.log(label, 'w=' + (w || 'normal'), JSON.stringify(m));
  }
}

await measure(longPath, null);
await new Promise((r) => setTimeout(r, 200));
const footer = await page.$('.side-footer');
await footer.screenshot({ path: `${outDir}\\model-picker-ellipsis.png` });
console.log('wrote', `${outDir}\\model-picker-ellipsis.png`);

await measure(longPath, 200);
await new Promise((r) => setTimeout(r, 150));
await footer.screenshot({ path: `${outDir}\\model-picker-ellipsis-narrow.png` });

const longNormal = cases.find((c) => c.label === 'long' && c.forcedWidth == null);
const longNarrow = cases.find((c) => c.label === 'long' && c.forcedWidth === 200);
const shortNormal = cases.find((c) => c.label === 'short' && c.forcedWidth == null);
const ok =
  longNormal.ellipsis === 'ellipsis' &&
  longNormal.overflow === 'hidden' &&
  longNormal.whiteSpace === 'nowrap' &&
  longNormal.truncated === true &&
  longNarrow.truncated === true &&
  longNormal.quant === 'Q8_0' &&
  shortNormal.quant === 'Q4_K_M' &&
  shortNormal.nameText === 'Qwen3.5-0.8B' &&
  longNormal.quantVisible &&
  shortNormal.quantVisible &&
  longNormal.dotVisible &&
  shortNormal.dotVisible &&
  !cases.some((c) => c.quantVisible && !c.quantFull);

console.log('VERIFY', ok ? 'PASS' : 'FAIL', {
  longName: longNormal.nameText,
  shortName: shortNormal.nameText,
  longNormalTrunc: longNormal.truncated,
  longNarrowTrunc: longNarrow.truncated,
  shortNormalTrunc: shortNormal.truncated,
});
fs.writeFileSync(`${outDir}\\model-picker-ellipsis.json`, JSON.stringify({ ok, cases }, null, 2));
await browser.close();
if (!ok) process.exit(1);
