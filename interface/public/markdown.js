'use strict';
/**
 * Dependency-free markdown renderer for chat messages.
 *
 * Parses synchronously into top-level blocks and reconciles the container's
 * children, so during streaming only the block that actually changed is
 * re-written to the DOM. Everything the model emits is escaped; the only tags
 * that reach the DOM are the ones built here.
 */
(function () {
  // ---------- text helpers ----------

  const ESC_RE = /[&<>"']/g;
  const ESC_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  const esc = (s) => String(s).replace(ESC_RE, (c) => ESC_MAP[c]);
  const escRe = (s) => String(s).replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');

  const SAFE_URL = /^(?:https?:\/\/|mailto:|\/|#)/i;

  function safeUrl(raw) {
    const url = String(raw || '').trim().replace(/^<|>$/g, '');
    return SAFE_URL.test(url) ? esc(url) : '';
  }

  function indentWidth(line) {
    let w = 0;
    for (const ch of line) {
      if (ch === ' ') w += 1;
      else if (ch === '\t') w += 4 - (w % 4);
      else break;
    }
    return w;
  }

  // ---------- math ----------
  // A compact LaTeX subset rendered with Unicode plus HTML for fractions,
  // scripts and boxes. Not a full typesetter, but covers what chat models emit.

  const GREEK = {
    alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', varepsilon: 'ε', zeta: 'ζ',
    eta: 'η', theta: 'θ', iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ',
    pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ', upsilon: 'υ', phi: 'φ', varphi: 'φ', chi: 'χ',
    psi: 'ψ', omega: 'ω', Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ', Pi: 'Π',
    Sigma: 'Σ', Upsilon: 'Υ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
  };

  const SYMBOLS = {
    times: '×', cdot: '·', ast: '∗', div: '÷', pm: '±', mp: '∓', oplus: '⊕', otimes: '⊗',
    approx: '≈', sim: '∼', simeq: '≃', cong: '≅', equiv: '≡', neq: '≠', ne: '≠',
    leq: '≤', le: '≤', geq: '≥', ge: '≥', ll: '≪', gg: '≫', propto: '∝',
    to: '→', rightarrow: '→', leftarrow: '←', leftrightarrow: '↔', Rightarrow: '⇒',
    Leftarrow: '⇐', Leftrightarrow: '⇔', mapsto: '↦', longrightarrow: '⟶',
    infty: '∞', partial: '∂', nabla: '∇', sum: '∑', prod: '∏', int: '∫', iint: '∬',
    oint: '∮', sqrt: '√', angle: '∠', perp: '⊥', parallel: '∥', mid: '∣',
    ldots: '…', dots: '…', cdots: '⋯', vdots: '⋮', ddots: '⋱',
    in: '∈', notin: '∉', subset: '⊂', subseteq: '⊆', supset: '⊃', supseteq: '⊇',
    cup: '∪', cap: '∩', emptyset: '∅', forall: '∀', exists: '∃', neg: '¬', land: '∧',
    lor: '∨', therefore: '∴', because: '∵', degree: '°', prime: '′', hbar: 'ℏ',
    quad: '\u2003', qquad: '\u2003\u2003',
  };

  function renderMath(tex) {
    const src = String(tex == null ? '' : tex);
    let i = 0;

    const readGroup = () => {
      if (src[i] !== '{') {
        const ch = src[i] || '';
        i += ch ? 1 : 0;
        return ch;
      }
      const start = ++i;
      let depth = 1;
      while (i < src.length) {
        if (src[i] === '{') depth++;
        else if (src[i] === '}' && --depth === 0) {
          const group = src.slice(start, i);
          i++;
          return group;
        }
        i++;
      }
      return src.slice(start);
    };

    const walk = () => {
      let out = '';
      while (i < src.length) {
        const ch = src[i];

        if (ch === '\\') {
          const name = /^[A-Za-z]+/.exec(src.slice(i + 1));
          if (name) {
            const cmd = name[0];
            i += cmd.length + 1;
            if (cmd === 'frac' || cmd === 'dfrac' || cmd === 'tfrac') {
              const num = readGroup();
              const den = readGroup();
              out +=
                '<span class="md-frac"><span class="md-num">' +
                renderMath(num) +
                '</span><span class="md-den">' +
                renderMath(den) +
                '</span></span>';
            } else if (cmd === 'sqrt') {
              let index = '';
              if (src[i] === '[') {
                const end = src.indexOf(']', i);
                index = src.slice(i + 1, end);
                i = end + 1;
              }
              const radicand = renderMath(readGroup());
              out +=
                (index ? '<sup class="md-sqrt-idx">' + renderMath(index) + '</sup>' : '') +
                '<span class="md-sqrt">√<span class="md-radicand">' + radicand + '</span></span>';
            } else if (cmd === 'text' || cmd === 'mathrm' || cmd === 'operatorname' || cmd === 'mathit' || cmd === 'mathbf' || cmd === 'mbox') {
              out += esc(readGroup());
            } else if (cmd === 'boxed' || cmd === 'fbox') {
              out += '<span class="md-box">' + renderMath(readGroup()) + '</span>';
            } else if (cmd === 'left' || cmd === 'right' || cmd === 'displaystyle' || cmd === 'limits' || cmd === 'nolimits') {
              // sizing hints carry no glyphs
            } else if (cmd === 'begin' || cmd === 'end') {
              readGroup();
            } else if (SYMBOLS[cmd] != null) {
              out += SYMBOLS[cmd];
            } else if (GREEK[cmd]) {
              out += GREEK[cmd];
            } else {
              out += esc(cmd);
            }
            continue;
          }

          const next = src[i + 1];
          i += 2;
          if (next === '\\') out += '<br>';
          else if (next === ',' || next === ':') out += '\u2009';
          else if (next === ';') out += '\u2005';
          else if (next === '!') out += '';
          else if (next === ' ') out += ' ';
          else if (next === '{' || next === '}' || next === '$' || next === '%' || next === '#' || next === '&' || next === '_') out += esc(next);
          else if (next === undefined) out += esc('\\');
          else out += esc(next);
          continue;
        }

        if (ch === '^' || ch === '_') {
          i++;
          const group = readGroup();
          out += (ch === '^' ? '<sup>' : '<sub>') + renderMath(group) + (ch === '^' ? '</sup>' : '</sub>');
          continue;
        }

        if (ch === '{' || ch === '}') {
          i++;
          continue;
        }

        if (ch === '&') {
          out += '<span class="md-math-gap"></span>';
          i++;
          continue;
        }

        if (ch === '~') {
          out += '\u00a0';
          i++;
          continue;
        }

        out += esc(ch);
        i++;
      }
      return out;
    };

    return walk();
  }

  // ---------- syntax highlighting ----------

  const LANGS = {
    js: {
      kw: 'as async await break case catch class const continue debugger default delete do else export extends finally for from function if import in instanceof let new of return static super switch this throw try typeof var void while with yield null true false undefined NaN',
      line: '//',
      block: true,
    },
    ts: {
      kw: 'abstract as async await break case catch class const constructor continue declare default delete do else enum export extends finally for from function get if implements import in instanceof interface keyof let namespace new null of private protected public readonly return set static super switch this throw try type typeof undefined var void while yield true false never unknown any string number boolean',
      line: '//',
      block: true,
    },
    py: {
      kw: 'and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield True False None self',
      line: '#',
      block: false,
    },
    json: { kw: 'true false null' },
    c: {
      kw: 'auto bool break case catch char class const constexpr continue default delete do double else enum explicit extern false float for friend goto if inline int long mutable namespace new noexcept nullptr operator private protected public register return short signed sizeof static struct switch template this throw true try typedef typename union unsigned using virtual void volatile while include define ifndef endif pragma size_t uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t',
      line: '//',
      block: true,
    },
    cs: {
      kw: 'abstract as async await base bool break byte case catch char class const continue decimal default delegate do double else enum event explicit extern false finally fixed float for foreach get if implicit in int interface internal is lock long namespace new null object operator out override params private protected public readonly ref return sbyte sealed set short sizeof stackalloc static string struct switch this throw true try typeof uint ulong unchecked unsafe ushort using var virtual void volatile while',
      line: '//',
      block: true,
    },
    go: {
      kw: 'break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var nil true false string int int32 int64 uint byte rune float32 float64 error make new len cap append',
      line: '//',
      block: true,
    },
    rs: {
      kw: 'as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while',
      line: '//',
      block: true,
    },
    java: {
      kw: 'abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for if implements import instanceof int interface long native new null package private protected public return short static super switch synchronized this throw throws transient try var void volatile while true false',
      line: '//',
      block: true,
    },
    sh: {
      kw: 'if then else elif fi for while until do done case esac function return in export local readonly set unset echo cd exit source alias sudo',
      line: '#',
      block: false,
    },
    ps: {
      kw: 'if else elseif foreach for while do until try catch finally function filter param return throw begin process end switch in -eq -ne -gt -lt -match -notmatch',
      line: '#',
      block: true,
    },
    sql: {
      kw: 'select from where group by order having join inner left right outer on insert into values update set delete create table alter drop index view as and or not null is in like between distinct limit offset count sum avg min max case when then else end union all exists primary key foreign references',
      line: '--',
      block: true,
    },
    css: { kw: 'important media import supports keyframes from to var calc inherit initial unset none block inline flex grid absolute relative fixed sticky', block: true },
    html: { tag: true, kw: 'true false', block: true },
    yaml: { kw: 'true false null yes no on off', line: '#', block: false },
  };

  const LANG_ALIAS = {
    javascript: 'js', jsx: 'js', mjs: 'js', cjs: 'js', node: 'js',
    typescript: 'ts', tsx: 'ts',
    python: 'py', python3: 'py', py3: 'py',
    'c++': 'c', cpp: 'c', cc: 'c', cxx: 'c', h: 'c', hpp: 'c', objc: 'c', 'c-header': 'c',
    'c#': 'cs', csharp: 'cs',
    golang: 'go', rust: 'rs',
    bash: 'sh', shell: 'sh', zsh: 'sh', console: 'sh', terminal: 'sh', sh: 'sh',
    powershell: 'ps', pwsh: 'ps', ps1: 'ps',
    yml: 'yaml', toml: 'yaml', ini: 'yaml',
    xml: 'html', svg: 'html', vue: 'html', htm: 'html',
    scss: 'css', less: 'css', sass: 'css',
    postgres: 'sql', postgresql: 'sql', mysql: 'sql', sqlite: 'sql',
  };

  function normaliseLang(name) {
    const n = String(name || '').trim().toLowerCase();
    const key = LANG_ALIAS[n] || n;
    return LANGS[key] ? key : '';
  }

  function highlight(code, langName) {
    const key = normaliseLang(langName);
    if (!key) return esc(code);
    const cfg = LANGS[key];
    const parts = [];
    if (cfg.block) parts.push('(?<com>/\\*[\\s\\S]*?\\*/)');
    if (cfg.line) parts.push('(?<line>' + escRe(cfg.line) + '[^\\n]*)');
    if (cfg.tag) parts.push('(?<tag><\\/?[A-Za-z][^>]*>)');
    parts.push('(?<str>"(?:\\\\[\\s\\S]|[^"\\\\])*"|\'(?:\\\\[\\s\\S]|[^\'\\\\])*\'|`(?:\\\\[\\s\\S]|[^`\\\\])*`)');
    parts.push('(?<num>\\b\\d[\\w.]*\\b)');
    parts.push('(?<word>[A-Za-z_$@][\\w$-]*)');

    const rx = new RegExp(parts.join('|'), 'g');
    const keywords = new Set(String(cfg.kw || '').split(/\s+/).filter(Boolean));
    let out = '';
    let last = 0;

    for (const m of code.matchAll(rx)) {
      out += esc(code.slice(last, m.index));
      const g = m.groups || {};
      const text = m[0];
      if (g.com || g.line) out += '<span class="tok-com">' + esc(text) + '</span>';
      else if (g.str) out += '<span class="tok-str">' + esc(text) + '</span>';
      else if (g.num) out += '<span class="tok-num">' + esc(text) + '</span>';
      else if (g.tag) out += '<span class="tok-tag">' + esc(text) + '</span>';
      else if (g.word && keywords.has(text)) out += '<span class="tok-key">' + esc(text) + '</span>';
      else out += esc(text);
      last = m.index + text.length;
    }
    out += esc(code.slice(last));
    return out;
  }

  // ---------- inline ----------

  /**
   * Renders inline markdown to HTML.
   * Protected spans (code, math, links) are stashed so later passes cannot
   * touch their contents; the remainder is escaped before emphasis is applied,
   * which keeps the emphasis regexes from ever matching inside markup.
   */
  function inline(src) {
    if (src == null || src === '') return '';
    let text = String(src);
    const stash = [];
    const keep = (html) => {
      stash.push(html);
      return '\u0000' + (stash.length - 1) + '\u0000';
    };

    // code spans (`x`, ``x``)
    if (text.indexOf('`') !== -1) {
      text = text.replace(/(`+)([^\n]*?)\1/g, (m, ticks, body) => {
        const code = body.length > 2 && body.startsWith(' ') && body.endsWith(' ') ? body.slice(1, -1) : body;
        return keep('<code class="md-inline-code">' + esc(code) + '</code>');
      });
    }

    // inline math
    if (text.indexOf('\\(') !== -1) {
      text = text.replace(/\\\(([\s\S]+?)\\\)/g, (m, tex) => keep('<span class="md-math-inline">' + renderMath(tex) + '</span>'));
    }
    if (text.indexOf('$') !== -1) {
      text = text.replace(/(^|[^\\$])\$(?![\s$])((?:\\.|[^\\$\n])+?)(?<![\s\\])\$(?![\d$])/g, (m, pre, tex) =>
        pre + keep('<span class="md-math-inline">' + renderMath(tex) + '</span>')
      );
    }

    // images then links
    if (text.indexOf('[') !== -1 && text.indexOf('](') !== -1) {
      if (text.indexOf('![') !== -1) {
        text = text.replace(/!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g, (m, alt, url) => {
          const href = safeUrl(url);
          return href ? keep('<img class="md-img" src="' + href + '" alt="' + esc(alt) + '" loading="lazy" referrerpolicy="no-referrer">') : esc(alt);
        });
      }
      text = text.replace(/\[([^\]]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g, (m, label, url) => {
        const href = safeUrl(url);
        return href
          ? keep('<a href="' + href + '" target="_blank" rel="noopener noreferrer">' + inline(label) + '</a>')
          : inline(label);
      });
    }

    // autolinks
    if (text.indexOf('<') !== -1 && text.indexOf(':') !== -1) {
      text = text.replace(/<((?:https?|mailto):[^\s<>]+)>/g, (m, url) =>
        keep('<a href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">' + esc(url) + '</a>')
      );
    }

    text = esc(text);

    // bare urls
    if (text.indexOf('http') !== -1) {
      text = text.replace(/(^|[\s(])((?:https?:\/\/)[^\s<>"')]+[^\s<>"').,;:!?])/g, (m, pre, url) =>
        pre + '<a href="' + url + '" target="_blank" rel="noopener noreferrer">' + url + '</a>'
      );
    }

    // emphasis
    if (text.indexOf('*') !== -1) {
      text = text.replace(/\*\*\*(?=\S)([\s\S]*?\S)\*\*\*/g, '<strong><em>$1</em></strong>');
      text = text.replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, '<strong>$1</strong>');
      text = text.replace(/(^|[^*\w])\*(?=\S)([^*]*?\S)\*(?![\w*])/g, '$1<em>$2</em>');
    }
    if (text.indexOf('_') !== -1) {
      text = text.replace(/(^|[^\w_])__(?=\S)([\s\S]*?\S)__(?![\w_])/g, '$1<strong>$2</strong>');
      text = text.replace(/(^|[^_\w])_(?=\S)([^_]*?\S)_(?![\w_])/g, '$1<em>$2</em>');
    }
    if (text.indexOf('~~') !== -1) {
      text = text.replace(/~~(?=\S)([\s\S]*?\S)~~/g, '<del>$1</del>');
    }
    if (text.indexOf('==') !== -1) {
      text = text.replace(/==(?=\S)([\s\S]*?\S)==/g, '<mark>$1</mark>');
    }

    if (text.indexOf('\n') !== -1) {
      text = text.split('\n').join('<br>');
    }

    if (stash.length === 0) return text;
    let out = text;
    for (let guard = 0; guard < 5 && out.indexOf('\u0000') !== -1; guard++) {
      out = out.replace(/\u0000(\d+)\u0000/g, (m, idx) => stash[Number(idx)] ?? '');
    }
    return out;
  }

  // ---------- blocks ----------

  const RE_FENCE = /^ {0,3}(`{3,}|~{3,})(.*)$/;
  const RE_HEADING = /^ {0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$/;
  const RE_HR = /^ {0,3}(?:(?:\*[^\S\n]*){3,}|(?:-[^\S\n]*){3,}|(?:_[^\S\n]*){3,})$/;
  const RE_QUOTE = /^ {0,3}>/;
  const RE_ITEM = /^([^\S\n]*)([-*+]|\d{1,9}[.)])([^\S\n]+)(.*)$/;
  const RE_FENCE_CLOSE = (mark, len) => new RegExp('^ {0,3}' + (mark === '`' ? '`' : '~') + '{' + len + ',}[^\\S\\n]*$');
  const RE_TABLE_SEP = /^[^\S\n]*\|?[^\S\n]*:?-+:?[^\S\n]*(\|[^\S\n]*:?-+:?[^\S\n]*)*\|?[^\S\n]*$/;
  const RE_SETEXT = /^ {0,3}(=+|-+)\s*$/;

  function isTableStart(lines, i) {
    const line = lines[i];
    if (line == null || line.indexOf('|') === -1) return false;
    const next = lines[i + 1];
    return next != null && next.indexOf('-') !== -1 && RE_TABLE_SEP.test(next);
  }

  function splitRow(line) {
    return line
      .trim()
      .replace(/^\|/, '')
      .replace(/\|$/, '')
      .split(/(?<!\\)\|/)
      .map((cell) => cell.replace(/\\\|/g, '|').trim());
  }

  function alignments(sep) {
    return splitRow(sep).map((cell) => {
      const left = cell.startsWith(':');
      const right = cell.endsWith(':');
      if (left && right) return 'center';
      if (right) return 'right';
      return left ? 'left' : '';
    });
  }

  function startsBlock(line) {
    return (
      RE_FENCE.test(line) ||
      RE_HEADING.test(line) ||
      RE_HR.test(line) ||
      RE_QUOTE.test(line) ||
      RE_ITEM.test(line) ||
      /^\s*\$\$/.test(line) ||
      /^\s*\\\[/.test(line)
    );
  }

  function codeBlockHtml(code, lang, open) {
    const label = lang ? esc(lang) : 'text';
    const body = highlight(code, lang);
    return (
      '<div class="md-code"' +
      (open ? ' data-open="true"' : '') +
      '><div class="md-code-head"><span class="md-code-lang">' +
      label +
      '</span><button type="button" class="md-copy" aria-label="Copy code">Copy</button></div>' +
      '<pre><code>' +
      body +
      '</code></pre></div>'
    );
  }

  function mathBlockHtml(tex) {
    return '<div class="md-math">' + renderMath(tex) + '</div>';
  }

  function listHtml(items, start, indent) {
    let html = '';
    let openTag = '';
    let i = start;

    while (i < items.length) {
      const item = items[i];
      if (item.indent < indent) break;
      if (item.indent > indent) {
        i++;
        continue;
      }
      // A change of marker type at the same depth starts a sibling list
      const tag = item.ordered ? 'ol' : 'ul';
      if (tag !== openTag) {
        if (openTag) html += '</' + openTag + '>';
        html += '<' + tag + '>';
        openTag = tag;
      }
      i++;
      const childStart = i;
      while (i < items.length && items[i].indent > indent) i++;

      let body = inline(item.lines.join('\n'));
      const task = /^\[([ xX])\]\s+/.exec(item.lines[0] || '');
      if (task) {
        body = body.replace(/^\[([ xX])\]\s+/, '');
        body = '<input type="checkbox" class="md-task" disabled' + (task[1].toLowerCase() === 'x' ? ' checked' : '') + '> ' + body;
      }
      if (i > childStart) {
        body += listHtml(items, childStart, items[childStart].indent);
      }
      html += '<li>' + body + '</li>';
    }

    if (openTag) html += '</' + openTag + '>';
    return html;
  }

  function parseBlocks(norm, recordStarts, baseOffset) {
    const lines = norm.split('\n');
    let lineStarts = null;
    if (recordStarts) {
      lineStarts = new Array(lines.length);
      let pos = baseOffset || 0;
      for (let k = 0; k < lines.length; k++) {
        lineStarts[k] = pos;
        pos += lines[k].length + 1;
      }
    }
    const blocks = [];
    const push = (raw, html, startLine) => {
      if (raw.trim()) {
        blocks.push(recordStarts ? { raw, html, start: lineStarts[startLine] } : { raw, html });
      }
    };
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      if (!line.trim()) {
        i++;
        continue;
      }

      // fenced code
      const fence = RE_FENCE.exec(line);
      if (fence) {
        const mark = fence[1][0];
        const len = fence[1].length;
        const info = fence[2].trim();
        const lang = (info.split(/\s+/)[0] || '').toLowerCase();
        const closeRe = RE_FENCE_CLOSE(mark, len);
        const body = [];
        let j = i + 1;
        let closed = false;
        for (; j < lines.length; j++) {
          if (closeRe.test(lines[j])) {
            closed = true;
            break;
          }
          body.push(lines[j]);
        }
        const end = closed ? j + 1 : j;
        push(lines.slice(i, end).join('\n'), codeBlockHtml(body.join('\n'), lang, !closed), i);
        i = end;
        continue;
      }

      // display math
      const mathPair = /^\s*\$\$(.*?)\$\$\s*$/.exec(line);
      if (mathPair && mathPair[1].trim()) {
        push(line, mathBlockHtml(mathPair[1]), i);
        i++;
        continue;
      }
      if (/^\s*\$\$\s*$/.test(line) || /^\s*\\\[\s*$/.test(line)) {
        const close = /^\s*\$\$\s*$/.test(line) ? /^\s*\$\$\s*$/ : /^\s*\\\]\s*$/;
        const body = [];
        let j = i + 1;
        let closed = false;
        for (; j < lines.length; j++) {
          if (close.test(lines[j])) {
            closed = true;
            break;
          }
          body.push(lines[j]);
        }
        const end = closed ? j + 1 : j;
        push(lines.slice(i, end).join('\n'), mathBlockHtml(body.join('\n')), i);
        i = end;
        continue;
      }

      // heading
      const heading = RE_HEADING.exec(line);
      if (heading) {
        const level = heading[1].length;
        push(line, '<h' + level + '>' + inline(heading[2]) + '</h' + level + '>', i);
        i++;
        continue;
      }

      // setext heading
      if (i + 1 < lines.length && RE_SETEXT.test(lines[i + 1]) && !startsBlock(line)) {
        const level = lines[i + 1].trim()[0] === '=' ? 1 : 2;
        push(lines[i] + '\n' + lines[i + 1], '<h' + level + '>' + inline(line.trim()) + '</h' + level + '>', i);
        i += 2;
        continue;
      }

      // horizontal rule
      if (RE_HR.test(line)) {
        push(line, '<hr>', i);
        i++;
        continue;
      }

      // table
      if (isTableStart(lines, i)) {
        const header = splitRow(line);
        const aligns = alignments(lines[i + 1]);
        const rows = [];
        let j = i + 2;
        for (; j < lines.length; j++) {
          const row = lines[j];
          if (!row.trim() || row.indexOf('|') === -1) break;
          rows.push(splitRow(row));
        }
        const cell = (tag, text, idx) => {
          const align = aligns[idx];
          return '<' + tag + (align ? ' style="text-align:' + align + '"' : '') + '>' + inline(text) + '</' + tag + '>';
        };
        let html = '<div class="md-table-wrap"><table><thead><tr>';
        html += header.map((h, idx) => cell('th', h, idx)).join('');
        html += '</tr></thead><tbody>';
        for (const row of rows) {
          html += '<tr>';
          for (let idx = 0; idx < header.length; idx++) html += cell('td', row[idx] || '', idx);
          html += '</tr>';
        }
        html += '</tbody></table></div>';
        push(lines.slice(i, j).join('\n'), html, i);
        i = j;
        continue;
      }

      // blockquote
      if (RE_QUOTE.test(line)) {
        const body = [];
        let j = i;
        while (j < lines.length) {
          const cur = lines[j];
          if (RE_QUOTE.test(cur)) {
            body.push(cur.replace(/^ {0,3}> ?/, ''));
            j++;
            continue;
          }
          if (!cur.trim()) {
            let k = j + 1;
            while (k < lines.length && !lines[k].trim()) k++;
            if (k < lines.length && RE_QUOTE.test(lines[k])) {
              body.push('');
              j = k;
              continue;
            }
          }
          break;
        }
        const inner = parseBlocks(body.join('\n'), false, 0)
          .map((b) => b.html)
          .join('');
        push(lines.slice(i, j).join('\n'), '<blockquote>' + inner + '</blockquote>', i);
        i = j;
        continue;
      }

      // list
      if (RE_ITEM.test(line)) {
        const baseIndent = indentWidth(line);
        const items = [];
        let j = i;
        while (j < lines.length) {
          const cur = lines[j];
          if (!cur.trim()) {
            let k = j + 1;
            while (k < lines.length && !lines[k].trim()) k++;
            if (k < lines.length) {
              const next = lines[k];
              const nextIsItem = RE_ITEM.test(next) && indentWidth(next) >= baseIndent;
              const nextContinues = indentWidth(next) > baseIndent;
              if (nextIsItem || nextContinues) {
                j = k;
                continue;
              }
            }
            break;
          }
          const item = RE_ITEM.exec(cur);
          if (item) {
            items.push({ indent: indentWidth(cur), ordered: /\d/.test(item[2]), lines: [item[4]] });
            j++;
            continue;
          }
          const prev = items[items.length - 1];
          if (prev && indentWidth(cur) > baseIndent) {
            prev.lines.push(cur.trim());
            j++;
            continue;
          }
          break;
        }
        if (items.length) {
          push(lines.slice(i, j).join('\n'), listHtml(items, 0, items[0].indent), i);
          i = j;
          continue;
        }
      }

      // paragraph
      const para = [line];
      let j = i + 1;
      for (; j < lines.length; j++) {
        const cur = lines[j];
        if (!cur.trim() || startsBlock(cur) || isTableStart(lines, j)) break;
        if (RE_SETEXT.test(cur)) break;
        para.push(cur);
      }
      push(lines.slice(i, j).join('\n'), '<p>' + inline(para.join('\n')) + '</p>', i);
      i = j;
    }

    return blocks;
  }

  /**
   * Parses markdown into top-level blocks.
   * @returns {{raw: string, html: string}[]} raw is the block's own source, used as its cache key.
   */
  function parse(src) {
    const str = String(src == null ? '' : src);
    const norm = str.indexOf('\r') === -1 ? str : str.replace(/\r\n?/g, '\n');
    return parseBlocks(norm, false, 0);
  }

  // ---------- DOM reconciliation ----------

  const renderState = new WeakMap();

  /**
   * Renders markdown into a container, touching only blocks whose source changed.
   * During streaming appends, re-parses only from the start of the last block so
   * completed prefix blocks are never re-parsed or re-highlighted (O(N) vs O(N^2)).
   */
  function render(container, text) {
    if (!container) return;
    const src = text == null ? '' : String(text);
    let state = renderState.get(container);
    if (!state) {
      state = { text: null, norm: '', raws: [], nodes: [], starts: [] };
      renderState.set(container, state);
    }
    if (state.text === src) return;
    const prevNorm = state.norm;
    state.text = src;

    if (!src) {
      container.replaceChildren();
      state.norm = '';
      state.raws = [];
      state.nodes = [];
      state.starts = [];
      return;
    }

    const norm = src.indexOf('\r') === -1 ? src : src.replace(/\r\n?/g, '\n');
    let startIdx = 0;
    let parsedBlocks;
    try {
      if (prevNorm && state.starts.length >= 2 && norm.length >= prevNorm.length && norm.startsWith(prevNorm)) {
        // Every block strictly before the last block is already closed/terminated;
        // only re-parse from the start of the previous last block.
        startIdx = state.starts.length - 1;
        const tailOffset = state.starts[startIdx];
        parsedBlocks = parseBlocks(norm.slice(tailOffset), true, tailOffset);
      } else {
        parsedBlocks = parseBlocks(norm, true, 0);
      }
    } catch (error) {
      container.textContent = src;
      state.norm = '';
      state.raws = [];
      state.nodes = [];
      state.starts = [];
      return;
    }

    state.norm = norm;
    const totalBlocks = startIdx + parsedBlocks.length;
    if (totalBlocks < state.nodes.length) {
      container.replaceChildren();
      state.nodes = [];
      state.raws = [];
      state.starts = [];
      startIdx = 0;
      parsedBlocks = parseBlocks(norm, true, 0);
    }

    for (let k = 0; k < parsedBlocks.length; k++) {
      const index = startIdx + k;
      const block = parsedBlocks[k];
      state.starts[index] = block.start;
      let node = state.nodes[index];
      if (!node) {
        node = document.createElement('div');
        node.className = 'md-block';
        node.innerHTML = block.html;
        container.appendChild(node);
        state.nodes[index] = node;
        state.raws[index] = block.raw;
        continue;
      }
      if (state.raws[index] !== block.raw) {
        node.innerHTML = block.html;
        state.raws[index] = block.raw;
      }
    }
    const finalLen = startIdx + parsedBlocks.length;
    if (state.raws.length > finalLen) state.raws.length = finalLen;
    if (state.starts.length > finalLen) state.starts.length = finalLen;
  }

  const api = { render, parse, inline, highlight, math: renderMath };
  if (typeof window !== 'undefined') window.Markdown = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})();
