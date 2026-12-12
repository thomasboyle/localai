'use strict';
/**
 * Streaming splitter: model reasoning vs final answer.
 *
 * Handles:
 *  - Server-provided reasoning_content deltas (Qwen3 / deepseek path)
 *  - Inline tags in content: <think>...</think>, <|channel>thought ... <channel|>
 *  - Mid-token heal: when the upstream parser cuts reasoning between two
 *    alphanumeric pieces (Thought box ends mid-word; rest arrives as content),
 *    keep routing into reasoning until a blank-line break.
 *
 * Safe for Node and browser (app.js) via UMD export.
 */

const OPEN_TAGS = [
  '<|channel|>thought',
  '<|channel>thought',
  '<think>',
];
const CLOSE_TAGS = [
  '<channel|>',
  '</think>',
];

const MAX_TAG = Math.max(
  ...OPEN_TAGS.map((t) => t.length),
  ...CLOSE_TAGS.map((t) => t.length),
);

function endsWithAlnum(s) {
  if (!s) return false;
  const c = s.charCodeAt(s.length - 1);
  return (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
}

/** Lowercase letter / digit / underscore — mid-word continuation, not a new sentence. */
function startsWithContinueAlnum(s) {
  if (!s) return false;
  const c = s.charCodeAt(0);
  return (c >= 48 && c <= 57) || (c >= 97 && c <= 122) || c === 95;
}

function findEarliest(hay, needles, from) {
  let best = -1;
  let which = null;
  for (const n of needles) {
    const i = hay.indexOf(n, from);
    if (i >= 0 && (best < 0 || i < best)) {
      best = i;
      which = n;
    }
  }
  return best < 0 ? null : { index: best, tag: which };
}

function holdIncomplete(buf) {
  const max = Math.min(buf.length, MAX_TAG - 1);
  for (let len = max; len >= 1; len--) {
    const suffix = buf.slice(-len);
    for (const t of OPEN_TAGS) {
      if (t.startsWith(suffix) && suffix !== t) return len;
    }
    for (const t of CLOSE_TAGS) {
      if (t.startsWith(suffix) && suffix !== t) return len;
    }
  }
  return 0;
}

function ThinkSplitter() {
  this.mode = 'content'; // 'content' | 'think'
  this.sticky = false;
  this.tagBuf = '';
  this.sawReasoning = false;
  this.lastReasoningEndsAlnum = false;
  this._accReasoning = '';
  this._accContent = '';
}

ThinkSplitter.prototype._emit = function (out, kind, text) {
  if (!text) return;
  out.push({ kind, text });
  if (kind === 'reasoning') {
    this.sawReasoning = true;
    this._accReasoning += text;
    this.lastReasoningEndsAlnum = endsWithAlnum(this._accReasoning);
  } else {
    this._accContent += text;
  }
};

/**
 * Server already classified this as reasoning_content.
 * Following content deltas are the final answer unless sticky heal / tags say otherwise.
 */
ThinkSplitter.prototype.pushReasoning = function (text) {
  const out = [];
  if (!text) return out;
  this.sticky = false;
  this.mode = 'content';
  this._emit(out, 'reasoning', text);
  return out;
};

/**
 * Server content delta — may contain think/channel tags, or be a mid-cut
 * continuation of reasoning (sticky heal).
 */
ThinkSplitter.prototype.pushContent = function (text) {
  const out = [];
  if (!text) return out;

  if (
    !this.sticky &&
    this.mode === 'content' &&
    this.sawReasoning &&
    this.lastReasoningEndsAlnum &&
    startsWithContinueAlnum(text) &&
    !this.tagBuf
  ) {
    this.sticky = true;
    this.mode = 'think';
  }

  let buf = this.tagBuf + text;
  this.tagBuf = '';

  // Sticky: route to reasoning until a blank line or close tag, then remainder is content.
  if (this.sticky && this.mode === 'think') {
    const blank = buf.indexOf('\n\n');
    const close = findEarliest(buf, CLOSE_TAGS, 0);
    let cut = -1;
    let cutEnd = -1;
    let viaClose = false;
    if (blank >= 0 && (close == null || blank <= close.index)) {
      cut = blank;
      cutEnd = blank + 2;
    } else if (close) {
      cut = close.index;
      cutEnd = close.index + close.tag.length;
      viaClose = true;
    }
    if (cut >= 0) {
      if (cut > 0) this._emit(out, 'reasoning', buf.slice(0, cut));
      // Keep the blank line with reasoning for readability; discard close tags
      if (!viaClose && cutEnd > cut) this._emit(out, 'reasoning', buf.slice(cut, cutEnd));
      this.sticky = false;
      this.mode = 'content';
      this.lastReasoningEndsAlnum = false;
      const after = buf.slice(cutEnd);
      if (after) {
        const more = this.pushContent(after);
        for (const p of more) out.push(p);
      }
      return out;
    }
    const hold = holdIncomplete(buf);
    const emitEnd = buf.length - hold;
    if (emitEnd > 0) this._emit(out, 'reasoning', buf.slice(0, emitEnd));
    this.tagBuf = buf.slice(emitEnd);
    return out;
  }

  let i = 0;
  while (i < buf.length) {
    if (this.mode === 'think') {
      const close = findEarliest(buf, CLOSE_TAGS, i);
      if (!close) {
        const hold = holdIncomplete(buf.slice(i));
        const emitEnd = buf.length - hold;
        if (emitEnd > i) this._emit(out, 'reasoning', buf.slice(i, emitEnd));
        this.tagBuf = buf.slice(emitEnd);
        return out;
      }
      if (close.index > i) this._emit(out, 'reasoning', buf.slice(i, close.index));
      i = close.index + close.tag.length;
      this.mode = 'content';
      this.lastReasoningEndsAlnum = false;
      continue;
    }

    const open = findEarliest(buf, OPEN_TAGS, i);
    if (!open) {
      const hold = holdIncomplete(buf.slice(i));
      const emitEnd = buf.length - hold;
      if (emitEnd > i) this._emit(out, 'text', buf.slice(i, emitEnd));
      this.tagBuf = buf.slice(emitEnd);
      return out;
    }
    if (open.index > i) this._emit(out, 'text', buf.slice(i, open.index));
    i = open.index + open.tag.length;
    if (buf[i] === '\n') i += 1;
    this.mode = 'think';
    this.sawReasoning = true;
  }
  return out;
};

ThinkSplitter.prototype.flush = function () {
  const out = [];
  if (this.tagBuf) {
    const kind = this.mode === 'think' || this.sticky ? 'reasoning' : 'text';
    this._emit(out, kind, this.tagBuf);
    this.tagBuf = '';
  }
  this.sticky = false;
  return out;
};

ThinkSplitter.prototype.totals = function () {
  return { reasoning: this._accReasoning, content: this._accContent };
};

const ThinkSplitAPI = { ThinkSplitter, OPEN_TAGS, CLOSE_TAGS };

if (typeof module === 'object' && module.exports) {
  module.exports = ThinkSplitAPI;
}
if (typeof globalThis !== 'undefined') {
  globalThis.ThinkSplit = ThinkSplitAPI;
}
