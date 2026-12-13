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

function holdIncomplete(buf, from) {
  const start = from || 0;
  // All open/close tags begin with '<', so only a suffix starting at a '<' within
  // the last MAX_TAG - 1 chars can ever be a partial tag prefix.
  const minPos = Math.max(start, buf.length - (MAX_TAG - 1));
  let pos = buf.indexOf('<', minPos);
  while (pos >= 0) {
    const suffix = buf.slice(pos);
    for (let k = 0; k < OPEN_TAGS.length; k++) {
      const t = OPEN_TAGS[k];
      if (t.length > suffix.length && t.startsWith(suffix)) return suffix.length;
    }
    for (let k = 0; k < CLOSE_TAGS.length; k++) {
      const t = CLOSE_TAGS[k];
      if (t.length > suffix.length && t.startsWith(suffix)) return suffix.length;
    }
    pos = buf.indexOf('<', pos + 1);
  }
  return 0;
}

function ThinkSplitter() {
  this.mode = 'content'; // 'content' | 'think'
  this.sticky = false;
  this.tagBuf = '';
  this.sawReasoning = false;
  this.lastReasoningEndsAlnum = false;
  this._accReasoningParts = [];
  this._accContentParts = [];
}

ThinkSplitter.prototype._emit = function (out, kind, text) {
  if (!text) return;
  out.push({ kind, text });
  if (kind === 'reasoning') {
    this.sawReasoning = true;
    this._accReasoningParts.push(text);
    this.lastReasoningEndsAlnum = endsWithAlnum(text);
  } else {
    this._accContentParts.push(text);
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

  // Fast path: no buffered partial tag, not sticky, and chunk contains no '<'
  // (every open/close tag starts with '<').
  if (!this.sticky && !this.tagBuf && text.indexOf('<') === -1) {
    this._emit(out, this.mode === 'think' ? 'reasoning' : 'text', text);
    return out;
  }

  let buf = this.tagBuf ? this.tagBuf + text : text;
  this.tagBuf = '';

  // Sticky: route to reasoning until a blank line or close tag, then remainder is content.
  if (this.sticky && this.mode === 'think') {
    const blank = buf.indexOf('\n\n');
    const close = buf.indexOf('<') >= 0 ? findEarliest(buf, CLOSE_TAGS, 0) : null;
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
    const hold = holdIncomplete(buf, 0);
    const emitEnd = buf.length - hold;
    if (emitEnd > 0) this._emit(out, 'reasoning', buf.slice(0, emitEnd));
    this.tagBuf = hold > 0 ? buf.slice(emitEnd) : '';
    return out;
  }

  let i = 0;
  while (i < buf.length) {
    const lt = buf.indexOf('<', i);
    if (lt === -1) {
      this._emit(out, this.mode === 'think' ? 'reasoning' : 'text', i === 0 ? buf : buf.slice(i));
      return out;
    }
    if (this.mode === 'think') {
      const close = findEarliest(buf, CLOSE_TAGS, lt);
      if (!close) {
        const hold = holdIncomplete(buf, lt);
        const emitEnd = buf.length - hold;
        if (emitEnd > i) this._emit(out, 'reasoning', i === 0 && emitEnd === buf.length ? buf : buf.slice(i, emitEnd));
        this.tagBuf = hold > 0 ? buf.slice(emitEnd) : '';
        return out;
      }
      if (close.index > i) this._emit(out, 'reasoning', buf.slice(i, close.index));
      i = close.index + close.tag.length;
      this.mode = 'content';
      this.lastReasoningEndsAlnum = false;
      continue;
    }

    const open = findEarliest(buf, OPEN_TAGS, lt);
    if (!open) {
      const hold = holdIncomplete(buf, lt);
      const emitEnd = buf.length - hold;
      if (emitEnd > i) this._emit(out, 'text', i === 0 && emitEnd === buf.length ? buf : buf.slice(i, emitEnd));
      this.tagBuf = hold > 0 ? buf.slice(emitEnd) : '';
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
  return {
    reasoning: this._accReasoningParts.join(''),
    content: this._accContentParts.join(''),
  };
};

const ThinkSplitAPI = { ThinkSplitter, OPEN_TAGS, CLOSE_TAGS };

if (typeof module === 'object' && module.exports) {
  module.exports = ThinkSplitAPI;
}
if (typeof globalThis !== 'undefined') {
  globalThis.ThinkSplit = ThinkSplitAPI;
}
