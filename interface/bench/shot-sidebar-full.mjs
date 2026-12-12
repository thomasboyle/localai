import path from 'path';
import { createRequire } from 'module';
import { fileURLToPath } from 'url';
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const edge = process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const UI = process.env.UI || 'http://127.0.0.1:3847';
const out = process.argv[2] || path.join(__dirname, '..', 'data', 'sidebar-after.png');

const browser = await puppeteer.launch({
  executablePath: edge,
  headless: true,
  args: ['--headless=new', '--disable-gpu', '--window-size=480,1200'],
  defaultViewport: { width: 480, height: 1200, deviceScaleFactor: 2 },
});
try {
  const page = await browser.newPage();
  await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForSelector('#sidebar');
  await page.evaluate(async () => {
    const data = await fetch('/api/chats').then((r) => r.json());
    const chats = data.chats || [];
    const pinned = chats.filter((c) => c.pinned);
    if (pinned.length < 2) {
      for (const c of chats.slice(0, 3)) {
        await fetch('/api/chats/pin', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id: c.id, pinned: true }),
        });
      }
    }
  });
  await page.reload({ waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForSelector('#sidebar');
  await page.evaluate(() => {
    // force expand + show all recents if app exposes state
    try { if (window.__BENCH?.getState) { /* noop */ } } catch {}
    document.querySelectorAll('#sidebar details, #pinned-section, #recents-section').forEach((el) => {
      if (el.tagName === 'DETAILS') el.open = true;
    });
    const pt = document.getElementById('pinned-toggle');
    const rt = document.getElementById('recents-toggle');
    if (pt && pt.getAttribute('aria-expanded') === 'false') pt.click();
    if (rt && rt.getAttribute('aria-expanded') === 'false') rt.click();
    const va = document.getElementById('btn-view-all');
    if (va) va.click();
  });
  await page.waitForSelector('#sidebar .chat-row', { timeout: 20000 });
  await new Promise((r) => setTimeout(r, 400));
  const meta = await page.evaluate(() => {
    const side = document.querySelector('#sidebar');
    const r = side.getBoundingClientRect();
    return {
      w: r.width, h: r.height,
      rows: side.querySelectorAll('.chat-row').length,
      text: side.innerText.slice(0, 300),
    };
  });
  console.log(JSON.stringify(meta));
  const box = await page.$eval('#sidebar', (el) => {
    const r = el.getBoundingClientRect();
    return { x: Math.max(0, r.x), y: Math.max(0, r.y), width: r.width, height: Math.min(r.height, 1150) };
  });
  await page.screenshot({ path: out, clip: { x: box.x, y: box.y, width: Math.min(box.width, 280), height: Math.max(box.height, 900) } });
  console.log('wrote', out, box);
} finally {
  await browser.close();
}
