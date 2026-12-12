'use strict';
const md = require('../public/markdown.js');

function time(label, text, iters = 200) {
  md.parse('warm');
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < iters; i++) md.parse(text);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6 / iters;
  console.log(`${label.padEnd(34)} ${ms.toFixed(3)} ms/parse (${text.length} chars)`);
}

time('plain paragraph 2k', 'y'.repeat(2000));
time('plain paragraph 12k', 'y'.repeat(12000));
time('markdown-heavy 2k', ('Some **bold** and `code` and *em* text here. ').repeat(45));
time('many blocks 2k', Array.from({ length: 40 }, (_, i) => `Para ${i} with **bold** text.`).join('\n\n'));
time('code fence 2k', '```js\n' + 'const a = 1; // x\n'.repeat(120) + '```');
time('table 20x6', '| a | b | c | d | e | f |\n|---|---|---|---|---|---|\n' + '| 1 | 2 | 3 | 4 | 5 | 6 |\n'.repeat(20));
