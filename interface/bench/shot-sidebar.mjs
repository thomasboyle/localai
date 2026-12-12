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
  args: ['--headless=new', '--disable-gpu', '--window-size=1280,900'],
  defaultViewport: { width: 1280, height: 900 },
});
try {
  const page = await browser.newPage();
  await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForSelector('#sidebar');
  await page.evaluate(async () => {
    const data = await fetch('/api/chats').then((r) => r.json());
    if ((data.chats || []).length < 8) {
      for (const title of [
        'Newly planted grass progress',
        'Wrightbus electric bus charging speed',
        'Garden shed build plan',
        'CUDA mmvq kernel notes',
        'Qwen 3.5 model for GPU',
        'Magnesium supplements',
        'Translation request',
        'Disable Snapchat flashback notification',
      ]) {
        await fetch('/api/chats', {
          method: 'POST',
          body: JSON.stringify({ title }),
          headers: { 'Content-Type': 'application/json' },
        });
      }
      const again = await fetch('/api/chats').then((r) => r.json());
      if (again.chats[0]) {
        await fetch('/api/chats/pin', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id: again.chats[0].id, pinned: true }),
        });
      }
    }
  });
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#sidebar .chat-row, #pinned-list');
  await new Promise((r) => setTimeout(r, 800));
  const sidebar = await page.$('#sidebar');
  await sidebar.screenshot({ path: out });
  console.log('wrote', out);
} finally {
  await browser.close();
}
