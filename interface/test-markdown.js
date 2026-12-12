'use strict';
const assert = require('assert');
const md = require('./public/markdown.js');

const fail = (name, detail) => {
  console.error(`FAIL ${name}\n${detail}\n`);
  process.exitCode = 1;
};

function check(name, src, must, mustNot = []) {
  const html = md.parse(src).map((b) => b.html).join('');
  for (const needle of [].concat(must)) {
    if (!html.includes(needle)) fail(name, `expected ${JSON.stringify(needle)} in:\n${html}`);
  }
  for (const needle of mustNot) {
    if (html.includes(needle)) fail(name, `unexpected ${JSON.stringify(needle)} in:\n${html}`);
  }
}

// inline
check('bold', 'a **b** c', ['<strong>b</strong>'], ['**b**']);
check('italic', 'a *b* c', ['<em>b</em>']);
check('bold-italic', '***b***', ['<strong><em>b</em></strong>'], ['***']);
check('underscore-word', 'snake_case_name stays', ['snake_case_name'], ['<em>case</em>']);
check('inline code', 'use `a*b*c` here', ['<code class="md-inline-code">a*b*c</code>'], ['<em>']);
check('code beats emphasis', '`**x**`', ['**x**'], ['<strong>']);
check('strike', 'a ~~b~~ c', ['<del>b</del>']);
check('link', '[x](https://e.com/a?b=1&c=2)', ['href="https://e.com/a?b=1&amp;c=2"', '>x</a>']);
check('unsafe link', '[x](javascript:alert(1))', ['x'], ['javascript:', '<a']);
check('bare url', 'see https://e.com/x.', ['<a href="https://e.com/x"', '>https://e.com/x</a>']);
check('html escaped', '<img src=x onerror=alert(1)>', ['&lt;img'], ['<img src=x']);
check('quote escaped', 'a "b" & c', ['&quot;b&quot;', '&amp;']);

// blocks
check('heading', '## Hi there', ['<h2>Hi there</h2>']);
check('setext', 'Title\n=====', ['<h1>Title</h1>']);
check('hr', 'a\n\n---\n\nb', ['<hr>']);
check('ul', '- one\n- two', ['<ul><li>one</li><li>two</li></ul>']);
check('ol', '1. one\n2. two', ['<ol><li>one</li><li>two</li></ol>']);
check('mixed lists', '- a\n- b\n\n1. c\n2. d', ['<ul><li>a</li><li>b</li></ul>', '<ol><li>c</li><li>d</li></ol>']);
check('nested', '- a\n  - b', ['<li>a<ul><li>b</li></ul></li>']);
check('task list', '- [x] done\n- [ ] todo', ['checked', 'md-task']);
check('quote', '> a\n> b', ['<blockquote>', '<p>a<br>b</p>']);
check('fence', '```py\ndef f(x):\n    return x\n```', ['<div class="md-code"', 'md-code-lang">py', 'tok-key">def</span>']);
check('fence unknown lang', '```\nplain <b>\n```', ['plain &lt;b&gt;', 'md-code-lang">text']);
check('fence tilde', '~~~js\nlet a = 1;\n~~~', ['tok-key">let</span>']);
check('unclosed fence', '```js\nlet a = 1;', ['data-open="true"']);
check('table', '| a | b |\n|---|---|\n| 1 | 2 |', ['<table>', '<th>a</th>', '<td>1</td>']);
check('table align', '| a |\n|:-:|\n| 1 |', ['text-align:center']);
check('dollar math', '$$\n\\frac{17}{23}\n$$', ['md-frac', 'md-num">17</span>', 'md-den">23</span>']);
check('boxed math', '\\[\n\\boxed{391}\n\\]', ['md-box">391']);
check('inline math', 'so $17 \\times 23 = 391$ ok', ['md-math-inline', '×']);
check('paren math', '\\(x^2\\)', ['<sup>2</sup>']);

// streaming: partial input must not throw and must stay stable per block
let src = '';
for (const chunk of ['**NVIDIA', ' GeForce', ' GTX 1070 Ti**', ' GPU', '.\n\n```json\n{"a":', ' 1}\n```']) {
  src += chunk;
  const blocks = md.parse(src);
  assert.ok(blocks.length >= 1, 'stream produced no blocks');
  for (const b of blocks) assert.ok(typeof b.html === 'string');
}

// the reported answer
const answer = 'This PC is equipped with an **NVIDIA GeForce GTX 1070 Ti** GPU, offering 8 GB of VRAM.';
const html = md.parse(answer).map((b) => b.html).join('');
assert.ok(html.includes('<strong>NVIDIA GeForce GTX 1070 Ti</strong>'), html);
assert.ok(!html.includes('**'));

if (!process.exitCode) console.log('markdown: all checks passed');
