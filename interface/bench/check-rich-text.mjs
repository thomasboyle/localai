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
  defaultViewport: { width: 1100, height: 1400 },
});
const page = await browser.newPage();
const errors = [];
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
page.on('pageerror', (e) => errors.push(String(e)));
page.on('response', (r) => { if (r.status() >= 400) errors.push(`${r.status()} ${r.url()}`); });

await page.goto(UI + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => typeof newChat === 'function' && !!window.Markdown);

const answer = [
  'This PC is equipped with an **NVIDIA GeForce GTX 1070 Ti** GPU, offering 8 GB of VRAM.',
  '',
  '## Step by step',
  '',
  'The `17 x 23` product uses *one* carrier and ~~no~~ rounding:',
  '',
  '1. 17 x 3 = **51**',
  '2. 17 x 20 = **350**',
  '3. 51 + 350 = **391**',
  '',
  '- [x] multiplied',
  '- [ ] verified',
  '',
  '> Quote with a [link](https://example.com).',
  '',
  '```js',
  'const total = 17 * 23; // 391',
  'console.log(`total ${total}`);',
  '```',
  '',
  '| Quant | tok/s |',
  '|:--|--:|',
  '| Q8_0 | 34.7 |',
  '| Q4_K_M | 49.4 |',
  '',
  '$$',
  '\\frac{51 + 350}{1} = \\boxed{391}',
  '$$',
  '',
  '---',
  '',
  '<img src=x onerror="window.__xss=1"> escaped',
].join('\n');

await page.evaluate(async (content) => {
  await newChat();
  state.messages = [
    { id: 'u1', role: 'user', content: 'What GPU does this PC have?', createdAt: Date.now() },
    { id: 'a1', role: 'assistant', content, createdAt: Date.now(), reasoning: 'Step **one**: check the *spec*.\n\n- item a\n- item b', reasoningMs: 1900 },
    { id: 'a2', role: 'assistant', content: 'Plain **streamed** mid-token: `co', createdAt: Date.now() },
  ];
  vlist.setItems(state.messages, { stickToBottom: false });
  $('chat-title').textContent = 'Rich text check';
  updateEmptyState();
}, answer);

await page.waitForFunction(() => document.querySelectorAll('.md-block').length > 5);

const report = await page.evaluate(() => {
  const box = document.querySelector('.msg[data-id="a1"] .body');
  const q = (sel) => box.querySelectorAll(sel).length;
  const text = box.textContent;
  return {
    blocks: q('.md-block'),
    strong: q('strong'),
    em: q('em'),
    del: q('del'),
    inlineCode: q('.md-inline-code'),
    h2: q('h2'),
    olItems: q('ol > li'),
    ulItems: q('ul > li'),
    tasks: q('.md-task'),
    quote: q('blockquote'),
    link: box.querySelector('a')?.getAttribute('href') || null,
    codeLang: box.querySelector('.md-code-lang')?.textContent || null,
    codeTokens: q('.md-code .tok-key'),
    tableRows: q('table tbody tr'),
    thAlign: box.querySelector('table td')?.getAttribute('style') || null,
    frac: q('.md-frac'),
    boxed: q('.md-box'),
    hr: q('hr'),
    xss: Boolean(window.__xss),
    rawImages: q('img'),
    literalAsterisks: /\*\*/.test(text),
    literalFence: /```/.test(text),
    escapedHtml: text.includes('<img src=x'),
    reasoningBlocks: document.querySelectorAll('.msg[data-id="a1"] .thinking-text .md-block').length,
    reasoningStrong: document.querySelectorAll('.msg[data-id="a1"] .thinking-text strong').length,
  };
});

// streaming: appending tokens must not rebuild already-rendered blocks
const stream = await page.evaluate(async () => {
  const item = state.messages.find((m) => m.id === 'a2');
  const node = () => document.querySelector('.msg[data-id="a2"] .body .md-block');
  const before = node();
  item.content = 'Plain **streamed** mid-token: `code` done.';
  vlist.updateItem(item);
  await new Promise((r) => requestAnimationFrame(r));
  const after = document.querySelector('.msg[data-id="a2"] .body .md-block');
  const body = document.querySelector('.msg[data-id="a2"] .body');
  return {
    sameNode: before === after,
    strong: body.querySelectorAll('strong').length,
    code: body.querySelectorAll('.md-inline-code').length,
    text: body.textContent,
  };
});

// copy button (element may sit outside the viewport; click via DOM)
const copyProbe = await page.evaluate(() => {
  const msg = document.querySelector('.msg[data-id="a1"]');
  const btn = msg && msg.querySelector('.md-copy');
  if (!btn) return { found: false };
  btn.click();
  return { found: true };
});
await new Promise((r) => setTimeout(r, 250));
const copyLabel = copyProbe.found
  ? await page.$eval('.msg[data-id="a1"] .md-copy', (b) => b.textContent)
  : null;

await new Promise((r) => setTimeout(r, 300));
await page.screenshot({ path: `${outDir}\\rich-text.png`, fullPage: false });

console.log(JSON.stringify({ report, stream, copyLabel, errors }, null, 2));

await page.evaluate(() => {
  const el = document.querySelector('.msg[data-id="a1"]');
  if (el) el.scrollIntoView({ block: 'start' });
});
await new Promise((r) => setTimeout(r, 300));
await page.screenshot({ path: `${outDir}\\rich-text-message.png`, fullPage: false });

await browser.close();
