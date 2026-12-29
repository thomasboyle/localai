'use strict';

const state = {
  chats: [],
  activeId: null,
  messages: [],
  settings: null,
  models: [],
  streaming: false,
  startingChatId: null,
  waitingForModel: false,
  streamAsst: null,
  streamChatId: null,
  abort: null,
  attachments: [],
  queuedSends: [],
  metrics: null,
  vision: false,
  modelReady: false,
  modelLoading: false,
  loadAbort: null,
  loadToken: 0,
  waiterPollTimer: null,
  presenceEs: null,
  presenceId: null,
  presenceCleanup: null,
  showAllRecents: false,
  searchOpen: false,
  pinnedOpen: true,
  draftChat: null,
  selectMode: false,
  selectedChatIds: new Set(),
  lastSelectedChatId: null,
  recentsOpen: true,
  chatListVirtual: null,
  perf: {
    frames: [],
    tokenToPaint: [],
    lastHeap: 0,
    captureFrames: false,
    longFrames16: 0,
    longFrames33: 0,
    markSeq: 0,
  },
  benchMode: null, // { synthetic: { nTokens, delayMs, token, batch } } | null
  thinkingLevel: 'medium',
  openDetails: new Map(), // Disclosure choices survive virtual-list remounts.
};

const $ = (id) => document.getElementById(id);
const modelGate = new ModelReady.ModelReadyGate();

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
    ...opts,
  });
  const text = await res.text();
  let data;
  try { data = JSON.parse(text); } catch { data = text; }
  if (!res.ok) throw new Error((data && data.error) || res.statusText);
  return data;
}

function uid() {
  return crypto.randomUUID ? crypto.randomUUID() : (Date.now().toString(16) + Math.random().toString(16).slice(2));
}

/** Copies text, falling back to a hidden textarea where the async API is unavailable. */
async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.cssText = 'position:fixed;top:-1000px;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    if (!ok) throw new Error('copy failed');
  }
}

const THINKING_FALLBACK = { levels: { low: 512, medium: 1024, high: 2048, ultra: -1 }, default_level: 'medium' };
const THINKING_LEVEL_KEY = 'localai_thinking_level';
const THINKING_LEVEL_ORDER = ['low', 'medium', 'high', 'ultra'];

/** Streaming think/content router (see public/think-split.js). */
function makeThinkRouter() {
  const Splitter = (typeof ThinkSplit !== 'undefined' && ThinkSplit.ThinkSplitter) || null;
  return Splitter ? new Splitter() : null;
}

function routeThinkParts(splitter, reasoningDelta, contentDelta) {
  if (!splitter) {
    const out = [];
    if (reasoningDelta) out.push({ kind: 'reasoning', text: reasoningDelta });
    if (contentDelta) out.push({ kind: 'text', text: contentDelta });
    return out;
  }
  const out = [];
  if (reasoningDelta) out.push(...splitter.pushReasoning(reasoningDelta));
  if (contentDelta) out.push(...splitter.pushContent(contentDelta));
  return out;
}

function thinkingConfig() {
  const cfg = state.settings && state.settings.thinking;
  return cfg && cfg.levels ? cfg : THINKING_FALLBACK;
}

function formatDuration(ms) {
  if (ms == null) return '';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const s = ms / 1000;
  return (s < 10 ? s.toFixed(1) : String(Math.round(s))) + 's';
}

/** One-line gist of a thinking trace for the collapsed row. */
function thinkingSnippet(text) {
  const line = String(text || '')
    .split(/\r?\n/)
    .map((l) => l.replace(/^[\s>*#-]+/, '').trim())
    .find((l) => l.length > 0);
  if (!line) return '';
  return line.length > 96 ? line.slice(0, 96).trimEnd() + '…' : line;
}

/**
 * Chronological render units of one assistant turn: each thinking trace, each text
 * block and each tool call keeps its own place in the order it happened.
 */
function messageSegments(item) {
  if (Array.isArray(item.segments) && item.segments.length) return item.segments;
  // Older stored messages have flat `reasoning` / `content` / `tools` fields; keep the
  // order they were rendered in before the timeline existed.
  const segs = [];
  if (item.reasoning) {
    segs.push({ id: `${item.id}:thinking`, kind: 'thinking', text: item.reasoning, ms: item.reasoningMs ?? null });
  }
  if (item.content) segs.push({ id: `${item.id}:text`, kind: 'text', text: item.content });
  for (const t of item.tools || []) {
    segs.push({ ...t, id: t.id || `${item.id}:tool-${segs.length}`, kind: 'tool' });
  }
  return segs;
}

function lastSegment(item) {
  return item.segments && item.segments.length ? item.segments[item.segments.length - 1] : null;
}

/** Index of the newest text segment belonging to the answer (after the last tool round). */
function answerTextIndex(item) {
  const segs = item.segments || [];
  const from = typeof item.answerFrom === 'number' ? item.answerFrom : 0;
  for (let i = segs.length - 1; i >= from; i--) {
    if (segs[i].kind === 'text') return i;
  }
  return -1;
}

function ensureSegments(item) {
  if (!Array.isArray(item.segments)) item.segments = [];
  return item.segments;
}

/** Marks a segment dirty so the reconciler only rewrites nodes that actually changed. */
function touchSegment(item, seg) {
  item._segRev = (item._segRev || 0) + 1;
  seg.rev = item._segRev;
  return seg;
}

/** Extend the live thinking trace, or open a new dropdown when the last one finished. */
function appendThinking(item, delta, iteration) {
  const last = lastSegment(item);
  const sameIteration = !(last && last.iteration != null && iteration != null && last.iteration !== iteration);
  let seg = last && last.kind === 'thinking' && last.live && sameIteration ? last : null;
  if (!seg) {
    endThinking(item);
    seg = {
      id: uid(),
      kind: 'thinking',
      text: '',
      ms: null,
      live: true,
      startedAt: performance.now(),
      iteration: iteration ?? null,
    };
    ensureSegments(item).push(seg);
  }
  seg.text += delta;
  return touchSegment(item, seg);
}

/** Thinking trace already recorded for this tool-loop iteration, if any. */
function thinkingSegmentFor(item, iteration) {
  if (iteration == null) return null;
  const segs = item.segments || [];
  for (let i = segs.length - 1; i >= 0; i--) {
    if (segs[i].kind === 'thinking' && segs[i].iteration === iteration) return segs[i];
  }
  return null;
}

/** Freeze the live thinking trace: the action it planned has started. */
function endThinking(item) {
  const last = lastSegment(item);
  if (last && last.kind === 'thinking' && last.live) {
    last.live = false;
    last.ms = Math.max(0, performance.now() - (last.startedAt ?? performance.now()));
    touchSegment(item, last);
  }
}

function appendText(item, delta) {
  endThinking(item);
  const last = lastSegment(item);
  let seg = last && last.kind === 'text' ? last : null;
  if (!seg) {
    seg = { id: uid(), kind: 'text', text: '' };
    ensureSegments(item).push(seg);
  }
  seg.text += delta;
  item.content = answerText(item);
  return touchSegment(item, seg);
}

/**
 * Replaces the text streamed in the current answer with the cleaned copy. Used when the
 * harness finds a tool call the model wrote as prose: the markup was already on screen,
 * and the call it described is now a real tool block.
 */
function replaceStreamedText(item, text) {
  const segs = ensureSegments(item);
  const from = typeof item.answerFrom === 'number' ? item.answerFrom : 0;
  let dropped = false;
  for (let i = segs.length - 1; i >= from; i--) {
    if (segs[i].kind !== 'text') continue;
    segs.splice(i, 1);
    dropped = true;
  }
  if (dropped) item._segRev = (item._segRev || 0) + 1;
  item.content = answerText(item);
  if (text) appendText(item, text);
  return item;
}

/**
 * What `content` means: the text the model answered with. In a tool loop the preamble
 * before each tool call is dropped, so only text after the last `turn_reset` counts.
 */
function answerText(item) {
  const segs = item.segments || [];
  const from = typeof item.answerFrom === 'number' ? item.answerFrom : 0;
  return segs
    .slice(from)
    .filter((s) => s.kind === 'text')
    .map((s) => s.text || '')
    .join('');
}

function upsertToolSegment(item, ev) {
  const segs = ensureSegments(item);
  let seg = segs.find((s) => s.kind === 'tool' && s.id === ev.id);
  // The approval prompt has its own ID. Keep the call ID for the eventual result.
  if (!seg && ev.type === 'tool_confirm') {
    seg = segs.find((s) => s.kind === 'tool' && s.status === 'pending' && s.type !== 'tool_confirm'
      && s.name === ev.name && JSON.stringify(s.args) === JSON.stringify(ev.args));
    if (seg) {
      seg.type = ev.type;
      return touchSegment(item, seg);
    }
  }
  if (!seg) {
    seg = { id: ev.id, kind: 'tool' };
    segs.push(seg);
  }
  Object.assign(seg, ev, { kind: 'tool' });
  return touchSegment(item, seg);
}

function appendCompaction(item, ev) {
  endThinking(item);
  const seg = {
    id: uid(),
    kind: 'compaction',
    phase: ev.phase || '',
    compacted: Boolean(ev.compacted),
    clearedCount: Number(ev.clearedCount) || 0,
    freedTokens: Number(ev.freedTokens) || 0,
  };
  ensureSegments(item).push(touchSegment(item, seg));
  return seg;
}

function disclosure(className, key, initiallyOpen = false) {
  const box = document.createElement('details');
  box.className = className;
  box.open = state.openDetails.get(key) ?? initiallyOpen;
  box.addEventListener('toggle', () => {
    state.openDetails.set(key, box.open);
    vlist._scheduleRender();
  });
  return box;
}

function buildThinkingNode(key) {
  const box = disclosure('thinking', key);
  box.innerHTML = `<summary>
    <span class="step-title">Thinking</span>
    <span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span>
    <span class="step-preview"></span>
    <span class="step-time"></span>
  </summary><div class="thinking-text"></div>`;
  return box;
}

function updateThinkingNode(box, seg) {
  box.dataset.streaming = String(Boolean(seg.live));
  const preview = box.querySelector('.step-preview');
  const snippet = thinkingSnippet(seg.text);
  if (preview.textContent !== snippet) preview.textContent = snippet;
  box.querySelector('.step-time').textContent = formatDuration(seg.ms);
  Markdown.render(box.querySelector('.thinking-text'), seg.text || '');
}

function buildToolNode(key) {
  const det = disclosure('tool-block', key);
  det.innerHTML = `<summary>
    <span class="step-title"></span>
    <span class="step-preview"></span>
    <span class="tool-status"></span>
    <span class="step-time"></span>
  </summary><dl class="tool-details"></dl>`;
  return det;
}

const TOOL_STATUS = {
  pending: 'Pending', running: 'Running', confirm: 'Needs approval',
  ok: 'Done', error: 'Failed', denied: 'Denied',
};

function toolStatus(seg) {
  if (seg.type === 'tool_confirm') return 'confirm';
  return seg.error ? 'error' : seg.status;
}

function updateToolNode(det, seg) {
  const status = toolStatus(seg);
  if (status === 'confirm' && det.dataset.status !== status) det.open = true;
  det.dataset.status = status || '';
  det.querySelector('.step-title').textContent = seg.name || 'Tool';
  const target = seg.args?.path || seg.args?.query || seg.args?.file;
  det.querySelector('.step-preview').textContent = typeof target === 'string' ? target : '';
  det.querySelector('.tool-status').textContent = TOOL_STATUS[status] || status || '';
  det.querySelector('.step-time').textContent = formatDuration(seg.ms);
  const body = det.querySelector('.tool-details');
  body.replaceChildren();
  const section = (label, value) => {
    if (value == null || value === '') return;
    const title = document.createElement('dt');
    title.textContent = label;
    const content = document.createElement('dd');
    content.textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2);
    body.append(title, content);
  };
  section('Input', seg.args);
  section(status === 'error' && !seg.error ? 'Error' : 'Output', seg.content);
  section('Error', seg.error);
}

const COMPACTION_LABEL = {
  pre_turn: 'Context compacted, earlier turns summarized',
  intra_turn_tool_clear: 'Older tool results cleared',
  overflow_recovery: 'Context overflow, transcript compacted',
};

function compactionText(seg) {
  const base = COMPACTION_LABEL[seg.phase] || 'Context compacted';
  const bits = [];
  if (seg.clearedCount) bits.push(`${seg.clearedCount} tool result${seg.clearedCount === 1 ? '' : 's'}`);
  if (seg.freedTokens) bits.push(`${seg.freedTokens.toLocaleString()} tokens freed`);
  return bits.length ? `${base} · ${bits.join(' · ')}` : base;
}

function buildCompactionNode() {
  const note = document.createElement('div');
  note.className = 'compaction-note';
  const tag = document.createElement('span');
  tag.className = 'compaction-tag';
  tag.textContent = 'Compaction';
  const text = document.createElement('span');
  text.className = 'compaction-text';
  note.append(tag, text);
  return note;
}

function updateCompactionNode(note, seg) {
  const text = note.querySelector('.compaction-text');
  const label = compactionText(seg);
  if (text.textContent !== label) text.textContent = label;
}

function buildStatusNode() {
  const note = document.createElement('div');
  note.className = 'model-wait-note';
  note.setAttribute('role', 'status');
  const dots = document.createElement('span');
  dots.className = 'thinking-dots';
  dots.innerHTML = '<i></i><i></i><i></i>';
  const text = document.createElement('span');
  text.className = 'model-wait-text';
  note.append(dots, text);
  return note;
}

function updateStatusNode(note, seg) {
  const text = note.querySelector('.model-wait-text');
  const label = seg.text || 'Waiting for model to load…';
  if (text.textContent !== label) text.textContent = label;
}

function setModelWaitNote(item, text) {
  const segs = ensureSegments(item);
  let seg = segs.find((s) => s.kind === 'status');
  if (!seg) {
    seg = { id: `${item.id}:model-wait`, kind: 'status', text: '' };
    segs.push(seg);
  }
  if (seg.text !== text) {
    seg.text = text;
    touchSegment(item, seg);
  }
  return seg;
}

function dropModelWaitNote(item) {
  if (!item || !Array.isArray(item.segments)) return;
  const idx = item.segments.findIndex((s) => s.kind === 'status');
  if (idx >= 0) {
    item.segments.splice(idx, 1);
    item._segRev = (item._segRev || 0) + 1;
  }
}

function updateSegmentNode(node, seg) {
  if (seg.kind === 'thinking') return updateThinkingNode(node, seg);
  if (seg.kind === 'tool') return updateToolNode(node, seg);
  if (seg.kind === 'compaction') return updateCompactionNode(node, seg);
  if (seg.kind === 'status') return updateStatusNode(node, seg);
  return Markdown.render(node, seg.text || '');
}

function buildSegmentNode(seg, messageId) {
  const key = `${messageId}:${seg.kind}:${seg.id}`;
  let node;
  if (seg.kind === 'thinking') node = buildThinkingNode(key);
  else if (seg.kind === 'tool') node = buildToolNode(key);
  else if (seg.kind === 'compaction') node = buildCompactionNode();
  else if (seg.kind === 'status') node = buildStatusNode();
  else {
    node = document.createElement('div');
    node.className = 'body';
  }
  node.dataset.seg = seg.id;
  node.dataset.kind = seg.kind;
  return node;
}

function renderActivity(host, item, steps, hasReply) {
  let activity = host.querySelector('.activity');
  if (!activity) {
    const showSteps = item === state.streamAsst || !hasReply || !compactLayout.matches;
    activity = disclosure('activity', `${item.id}:activity`, showSteps);
    activity.innerHTML = `<summary>
      <svg aria-hidden="true" width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
        <circle cx="4" cy="4" r="2"/><circle cx="4" cy="14" r="2"/><path d="M4 6v6M9 4h7M9 14h5"/>
      </svg>
      <span class="step-title">Activity</span>
      <span class="activity-count"></span>
      <span class="activity-status" role="status"></span>
    </summary><ol role="list" aria-label="Activity steps"></ol>`;
    host.prepend(activity);
  }
  const tools = steps.filter((s) => s.kind === 'tool');
  const counts = [`${steps.length} step${steps.length === 1 ? '' : 's'}`];
  if (tools.length) counts.push(`${tools.length} tool call${tools.length === 1 ? '' : 's'}`);
  const count = activity.querySelector('.activity-count');
  const label = counts.join(' · ');
  if (count.textContent !== label) count.textContent = label;

  const statuses = tools.map(toolStatus);
  const issues = statuses.filter((s) => s === 'error' || s === 'denied').length;
  const active = ['confirm', 'running', 'pending'].find((s) => statuses.includes(s));
  const status = activity.querySelector('.activity-status');
  const progress = TOOL_STATUS[active] || (steps.at(-1).live ? 'Thinking' : '');
  const text = progress || (issues ? `${issues} issue${issues === 1 ? '' : 's'}` : '');
  if (status.textContent !== text) status.textContent = text;
  status.classList.toggle('has-issues', Boolean(issues && !progress));
  return activity.querySelector('ol');
}

/** Keep the entire reply visible, even when reasoning separates two pieces of it. */
function activityStepCount(segs, answerFrom = 0) {
  let count = segs.length;
  for (let i = count - 1; i >= answerFrom; i--) {
    if (segs[i].kind === 'tool') break;
    if (segs[i].kind === 'text') count = i;
  }
  return count;
}

function renderTimeline(host, item) {
  const segs = messageSegments(item);
  const stepCount = activityStepCount(segs, item.answerFrom);
  const grouped = item.role === 'assistant' && (stepCount > 1 || segs[0]?.kind === 'tool');
  const list = grouped ? renderActivity(host, item, segs.slice(0, stepCount), stepCount < segs.length) : null;
  if (!list) host.querySelector('.activity')?.remove();

  const nodes = host._segNodes || (host._segNodes = []);
  let i = 0;
  for (; i < segs.length; i++) {
    if (!nodes[i] || nodes[i].dataset.seg !== segs[i].id || nodes[i].dataset.kind !== segs[i].kind) break;
  }
  if (i < nodes.length) {
    for (let j = i; j < nodes.length; j++) (nodes[j].closest('li') || nodes[j]).remove();
    nodes.length = i;
  }
  for (let j = 0; j < segs.length; j++) {
    const seg = segs[j];
    const node = nodes[j] ??= buildSegmentNode(seg, item.id);
    if (list && j < stepCount) {
      if (node.parentElement?.parentElement !== list) {
        const row = document.createElement('li');
        if (seg.kind === 'text') {
          const label = document.createElement('span');
          label.className = 'step-title';
          label.textContent = 'Message';
          row.append(label);
        }
        row.append(node);
        list.append(row);
      }
    } else if (node.parentElement !== host) {
      host.append(node);
    }
    if (seg.rev != null && node._segRev === seg.rev) continue;
    updateSegmentNode(node, seg);
    node._segRev = seg.rev;
  }
}

function renderMessage(item, existing) {
  const el = existing || document.createElement('div');
  el.className = `msg ${item.role}`;
  el.dataset.id = item.id;
  let timeline = el.querySelector('.timeline');
  let role = el.querySelector('.role');
  let atts = el.querySelector('.atts');
  if (!role) {
    role = document.createElement('div');
    role.className = 'role';
    el.insertBefore(role, el.firstChild);
  }
  if (!timeline) {
    timeline = document.createElement('div');
    timeline.className = 'timeline';
    el.insertBefore(timeline, atts);
  }
  role.textContent = item.role;
  renderTimeline(timeline, item);

  if (item.attachments && item.attachments.length) {
    if (!atts) {
      atts = document.createElement('div');
      atts.className = 'atts';
      el.appendChild(atts);
    }
    // Rebuild only if count differs (attachments don't stream)
    if (atts.childElementCount !== item.attachments.length) {
      atts.replaceChildren();
      for (const a of item.attachments) {
        if (a.type === 'image' && a.dataUrl) {
          const img = document.createElement('img');
          img.src = a.dataUrl;
          img.alt = a.name || 'image';
          atts.appendChild(img);
        } else {
          const chip = document.createElement('div');
          chip.className = 'att-file';
          chip.textContent = a.name || 'file';
          atts.appendChild(chip);
        }
      }
    }
  } else if (atts) {
    atts.remove();
  }
  return el;
}

const vlist = new VirtualList($('messages'), {
  estimateHeight: 88,
  overscan: 10,
  renderItem: renderMessage,
  getKey: (m) => m.id,
});

function updateVisibleMessage(item) {
  if (!item || !state.messages.includes(item)) return;
  const follow = vlist._nearBottom();
  vlist.updateItem(item);
  if (follow) vlist.scrollToBottom();
}

function setMetrics(m) {
  state.metrics = m;
  const el = $('metrics');
  if (!m) { el.textContent = ''; return; }
  const parts = [];
  if (m.phase === 'loading_model') parts.push('waiting for model');
  if (m.phase === 'prefill') parts.push('reading prompt');
  if (m.prompt_n != null) parts.push(`prompt ${m.prompt_n}`);
  if (m.cache_n != null && m.cache_n > 0) {
    const total = m.cache_n + (m.prompt_n || 0);
    const pct = total > 0 ? Math.round((m.cache_n / total) * 100) : 100;
    parts.push(`cached ${m.cache_n} (${pct}%)`);
  }
  if (m.predicted_n != null) parts.push(`out ${m.predicted_n}`);
  if (m.prompt_per_second != null) parts.push(`prefill ${Number(m.prompt_per_second).toFixed(1)} t/s`);
  if (m.predicted_per_second != null) parts.push(`decode ${Number(m.predicted_per_second).toFixed(1)} t/s`);
  if (m.ttft_ms != null) parts.push(`TTFT ${Math.round(m.ttft_ms)} ms`);
  if (m.answer_ms != null) parts.push(`answer @${Math.round(m.answer_ms)} ms`);
  if (Array.isArray(m.toolTimings) && m.toolTimings.length) {
    const total = m.toolTimings.reduce((s, t) => s + (t.ms || 0), 0);
    parts.push(`tools ${m.toolTimings.length} · ${total}ms`);
    for (const t of m.toolTimings.slice(0, 6)) parts.push(`${t.name} ${t.ms}ms`);
  }
  el.textContent = parts.join(' · ');
}

function updatePerfHud() {
  const f = state.perf.frames;
  const t = state.perf.tokenToPaint;
  const med = (arr) => {
    if (!arr.length) return null;
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };
  const heap = performance.memory ? (performance.memory.usedJSHeapSize / 1048576).toFixed(1) + 'MB' : 'n/a';
  state.perf.lastHeap = performance.memory ? performance.memory.usedJSHeapSize : 0;
  $('perf-hud').textContent = `frame med ${med(f)?.toFixed?.(1) ?? '—'}ms · tok · paint med ${med(t)?.toFixed?.(1) ?? '—'}ms · heap ${heap} · msgs ${state.messages.length}`;
}

let lastFrame = performance.now();
function frameLoop(now) {
  const dt = now - lastFrame;
  lastFrame = now;
  if (state.streaming || state.perf.captureFrames) {
    state.perf.frames.push(dt);
    if (dt > 18) state.perf.longFrames16++; // >~16.7ms with float slack vs 60Hz
    if (dt > 33) state.perf.longFrames33++;
    if (state.perf.frames.length > 8000) state.perf.frames.splice(0, state.perf.frames.length - 8000);
  }
  if (state.streaming || state.perf.captureFrames || state.messages.length > 1000) updatePerfHud();
  requestAnimationFrame(frameLoop);
}
requestAnimationFrame(frameLoop);

function afterPaint(cb) {
  // Double-rAF approximates post-paint; prefer requestPostAnimationFrame when present.
  const rPAF = window.requestPostAnimationFrame;
  if (typeof rPAF === 'function') {
    rPAF(cb);
    return;
  }
  requestAnimationFrame(() => requestAnimationFrame(cb));
}

function waitForPaints() {
  // Single post-flush frame; double-afterPaint previously inflated end-to-end waits only.
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

function recordTokenToPaint(arrivalMarkName) {
  const seq = ++state.perf.markSeq;
  const paintMark = `tok-paint-${seq}`;
  afterPaint(() => {
    try {
      performance.mark(paintMark);
      performance.measure(`tok-to-paint-${seq}`, arrivalMarkName, paintMark);
      const entries = performance.getEntriesByName(`tok-to-paint-${seq}`);
      const last = entries[entries.length - 1];
      if (last) {
        state.perf.tokenToPaint.push(last.duration);
        if (state.perf.tokenToPaint.length > 8000) {
          state.perf.tokenToPaint.splice(0, state.perf.tokenToPaint.length - 8000);
        }
      }
      performance.clearMarks(arrivalMarkName);
      performance.clearMarks(paintMark);
      performance.clearMeasures(`tok-to-paint-${seq}`);
    } catch (_) { /* */ }
  });
}

function perfSnapshot() {
  const heap = performance.memory
    ? {
        usedJSHeapSize: performance.memory.usedJSHeapSize,
        totalJSHeapSize: performance.memory.totalJSHeapSize,
        jsHeapSizeLimit: performance.memory.jsHeapSizeLimit,
      }
    : null;
  return {
    frames: state.perf.frames.slice(),
    tokenToPaint: state.perf.tokenToPaint.slice(),
    tokPaintParts: (state.perf.tokPaintParts || []).slice(),
    longFrames16: state.perf.longFrames16,
    longFrames33: state.perf.longFrames33,
    messageCount: state.messages.length,
    streaming: state.streaming,
    heap,
  };
}

function perfReset() {
  state.perf.frames = [];
  state.perf.tokenToPaint = [];
  state.perf.tokPaintParts = [];
  state.perf.longFrames16 = 0;
  state.perf.longFrames33 = 0;
  state.perf.markSeq = 0;
  try {
    performance.clearMarks();
    performance.clearMeasures();
  } catch (_) { /* */ }
}

async function streamFromResponse(res, asst, tSend) {
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let liveTimings = null;
  let firstTokenAt = null;
  let pending = []; // ordered stream chunks: { kind: 'reasoning' | 'text' | 'compaction', text }
  let thinkRouter = null; // ThinkSplitter for tag/mid-token heal
  let rafPending = false;
  let metricsDirty = false;
  let flushWaiters = [];
  let firstArrivalInFrame = null;
  let firstAnswerAt = null;

  const recordTokPaint = (arrivalTs, queueMs, writeMs) => {
    if (arrivalTs == null) return;
    const total = performance.now() - arrivalTs;
    state.perf.tokenToPaint.push(total);
    if (state.perf.tokenToPaint.length > 8000) {
      state.perf.tokenToPaint.splice(0, state.perf.tokenToPaint.length - 8000);
    }
    if (!state.perf.tokPaintParts) state.perf.tokPaintParts = [];
    state.perf.tokPaintParts.push({ total, queue: queueMs, write: writeMs });
    if (state.perf.tokPaintParts.length > 8000) {
      state.perf.tokPaintParts.splice(0, state.perf.tokPaintParts.length - 8000);
    }
  };

  const flushDom = (arrivalTs) => {    rafPending = false;
    const queued = arrivalTs != null ? performance.now() - arrivalTs : 0;
    if (!pending.length) {
      firstArrivalInFrame = null;
      const ws = flushWaiters.splice(0);
      ws.forEach((fn) => fn());
      return;
    }
    const tWrite0 = performance.now();
    for (const chunk of pending) {
      if (chunk.kind === 'reasoning') appendThinking(asst, chunk.text);
      else if (chunk.kind === 'text') appendText(asst, chunk.text);
      else appendCompaction(asst, chunk.ev);
    }
    pending = [];
    updateVisibleMessage(asst);
    const writeMs = performance.now() - tWrite0;
    // Measure chunk→paint without an extra double-rAF (that was ~2 frames of bench overhead).
    // Prefer post-paint callback of THIS frame; else record immediately after DOM write in the flush rAF.
    const done = () => {
      recordTokPaint(arrivalTs, queued, writeMs);
      firstArrivalInFrame = null;
      const ws = flushWaiters.splice(0);
      ws.forEach((fn) => fn());
    };
    const rPAF = window.requestPostAnimationFrame;
    if (typeof rPAF === 'function') rPAF(done);
    else done();
    if (metricsDirty && liveTimings) {
      metricsDirty = false;
      setMetrics({
        ...liveTimings,
        ttft_ms: firstTokenAt ? firstTokenAt - tSend : null,
        answer_ms: firstAnswerAt ? firstAnswerAt - tSend : null,
      });
    }
  };

  const scheduleFlush = () => {
    if (rafPending) return;
    rafPending = true;
    const arrivalTs = firstArrivalInFrame;
    requestAnimationFrame(() => flushDom(arrivalTs));
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    const arrival = performance.now();
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n');
    buffer = parts.pop() || '';
    let gotDelta = false;
    for (const line of parts) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith(':')) continue;
      if (!trimmed.startsWith('data:')) continue;
      const data = trimmed.slice(5).trim();
      if (data === '[DONE]') continue;
      let json;
      try { json = JSON.parse(data); } catch { continue; }
      if (json.type === 'compaction') {
        pending.push({ kind: 'compaction', ev: json });
        gotDelta = true;
        if (firstArrivalInFrame == null) firstArrivalInFrame = arrival;
        scheduleFlush();
        continue;
      }
      if (json.timings) {
        liveTimings = json.timings;
        metricsDirty = true;
      }
      const d = json.choices?.[0]?.delta;
      if (!thinkRouter) thinkRouter = makeThinkRouter();
      const reasoningDelta = d?.reasoning_content
        ?? json.choices?.[0]?.reasoning_content
        ?? '';
      const delta = d?.content
        ?? json.choices?.[0]?.text
        ?? '';
      const routed = routeThinkParts(thinkRouter, reasoningDelta, delta);
      for (const part of routed) {
        if (part.kind === 'reasoning') {
          if (firstTokenAt == null) {
            // TTFT is the first token of any kind; thinking counts as a token
            firstTokenAt = performance.now();
            setMetrics({ ...(liveTimings || {}), ttft_ms: firstTokenAt - tSend });
          }
          pending.push({ kind: 'reasoning', text: part.text });
          gotDelta = true;
        } else if (part.text) {
          gotDelta = true;
          if (firstAnswerAt == null) firstAnswerAt = performance.now();
          if (firstTokenAt == null) {
            firstTokenAt = performance.now();
            setMetrics({
              ...(liveTimings || {}),
              ttft_ms: firstTokenAt - tSend,
            });
          }
          pending.push({ kind: 'text', text: part.text });
        }
      }
    }
    if (gotDelta) {
      if (firstArrivalInFrame == null) firstArrivalInFrame = arrival;
      scheduleFlush();
    }
  }
  if (thinkRouter) {
    for (const part of thinkRouter.flush()) {
      if (part.kind === 'reasoning') pending.push({ kind: 'reasoning', text: part.text });
      else if (part.text) pending.push({ kind: 'text', text: part.text });
    }
  }
  if (pending.length || rafPending) {
    await new Promise((resolve) => {
      flushWaiters.push(resolve);
      scheduleFlush();
      // safety: if flush already completed synchronously somehow
      if (!rafPending && !pending.length) resolve();
    });
  }
  endThinking(asst);
  updateVisibleMessage(asst);
  asst.timings = liveTimings;
  if (liveTimings) {
    setMetrics({
      ...liveTimings,
      ttft_ms: firstTokenAt ? firstTokenAt - tSend : null,
      answer_ms: firstAnswerAt ? firstAnswerAt - tSend : null,
    });
  }
}

window.__BENCH = {
  reset: perfReset,
  snapshot: perfSnapshot,
  setCaptureFrames(on) {
    state.perf.captureFrames = Boolean(on);
  },
  getState: () => ({
    activeId: state.activeId,
    messageCount: state.messages.length,
    streaming: state.streaming,
  }),
  async newChat() {
    await newChat();
    return state.activeId;
  },
  async loadChat(id) {
    await selectChat(id);
  },
  async seedHugeChat(n = 5000) {
    if (!state.activeId) await newChat();
    const messages = [];
    for (let i = 0; i < n; i++) {
      messages.push({
        id: `huge-${i}`,
        role: i % 2 ? 'assistant' : 'user',
        content: `Message ${i}: ` + ('lorem ipsum dolor sit amet. '.repeat(8)),
        createdAt: Date.now() - (n - i) * 1000,
      });
    }
    const chat = {
      id: state.activeId,
      title: `bench-huge-${n}`,
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages,
    };
    await api('/api/chats/' + state.activeId, { method: 'PUT', body: JSON.stringify(chat) });
    state.messages = messages;
    $('chat-title').textContent = chat.title;
    vlist.setItems(state.messages, { stickToBottom: false });
    $('messages').scrollTop = 0;
    updatePerfHud();
    return { id: state.activeId, n: messages.length };
  },
  async scrollTopToBottom({ steps = 40, settleMs = 16 } = {}) {
    const el = $('messages');
    perfReset();
    state.perf.captureFrames = true;
    el.scrollTop = 0;
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const max = Math.max(0, el.scrollHeight - el.clientHeight);
    for (let s = 0; s <= steps; s++) {
      el.scrollTop = (max * s) / steps;
      // allow virtual list rAF render + a frame sample
      await new Promise((r) => setTimeout(r, settleMs));
    }
    el.scrollTop = max;
    await new Promise((r) => setTimeout(r, 50));
    state.perf.captureFrames = false;
    return perfSnapshot();
  },
  async runSyntheticStream(opts = {}) {
    if (!state.activeId) await newChat();
    const nTokens = opts.nTokens || 256;
    const userMsg = {
      id: uid(),
      role: 'user',
      content: `[bench synthetic ${nTokens} tokens]`,
      createdAt: Date.now(),
    };
    state.messages.push(userMsg);
    vlist.updateItem(userMsg);
    vlist.scrollToBottom();
    const asst = {
      id: uid(),
      role: 'assistant',
      content: '',
      createdAt: Date.now(),
      timings: null,
    };
    state.messages.push(asst);
    vlist.updateItem(asst);
    perfReset();
    state.streaming = true;
    state.perf.captureFrames = true;
    const tSend = performance.now();
    try {
      const res = await fetch('/api/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: [{ role: 'user', content: userMsg.content }],
          stream: true,
          max_tokens: nTokens,
          synthetic: {
            nTokens,
            delayMs: opts.delayMs || 0,
            token: opts.token || 'x',
            batch: opts.batch || 1,
          },
        }),
      });
      await streamFromResponse(res, asst, tSend);
    } finally {
      state.streaming = false;
      state.perf.captureFrames = false;
      updatePerfHud();
    }
    await waitForPaints();
    return { ...perfSnapshot(), contentLen: asst.content.length };
  },
  async seedManyChats(n = 5000) {
    await api('/api/bench/seed-chats', { method: 'POST', body: JSON.stringify({ n, prefix: 'Bench chat' }) });
    state.showAllRecents = true;
    await refreshChats();
    return { n: state.chats.length };
  },
  async forceRemountChatList() {
    state.showAllRecents = true;
    state.chatListVirtual = null;
    const el = $('chat-list');
    if (el) el.replaceChildren();
    await refreshChats();
    ensureChatListVirtual();
    return { n: state.chats.length };
  },
  /** Tear down VL and measure first setItems+render inside the frame window (cold hitch). */
  async measureColdChatList() {
    state.showAllRecents = true;
    const el = $('chat-list');
    state.chatListVirtual = null;
    if (el) el.replaceChildren();
    // Rebuild chat data without mounting VL yet: mimic refreshChats slice path
    const data = await api('/api/chats' + (state.showAllRecents ? '?all=1' : '?limit=80&empty=0'));
    state.chats = data.chats;
    const pinned = state.chats.filter((c) => c.pinned);
    renderPinned(pinned);
    const recents = state.chats.filter((c) => !c.pinned);
    const slice = recents; // all recents (showAll)
    $('btn-view-all').textContent = 'Show less';
    $('btn-view-all').style.display = '';
    // Fresh VL shell, empty items
    const vl = ensureChatListVirtual();
    vl.renderSamples = [];
    vl.heights.clear();
    vl.nodes.clear();
    vl._visible = [];
    vl._visibleSet = new Set();
    if (vl._prefix) {
      vl._prefix = [0];
      vl._prefixDirty = true;
    }
    perfReset();
    state.perf.captureFrames = true;
    const wall0 = performance.now();
    vl.setItems(slice, { stickToBottom: false });
    // Sync first paint (bypass rAF coalesce) so hitch lands in this window
    if (typeof vl.renderNow === 'function') vl.renderNow();
    else {
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    }
    // One more frame to catch layout/paint
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const wallMs = performance.now() - wall0;
    state.perf.captureFrames = false;
    const snap = perfSnapshot();
    snap.renderMs = vl.renderSamples.slice();
    snap.lastRenderMs = vl.lastRenderMs;
    snap.wallMs = wallMs;
    snap.n = slice.length;
    return snap;
  },
  async scrollChatList({ steps = 40, settleMs = 12, warmUp = true } = {}) {
    const el = $('chat-list');
    const vl = state.chatListVirtual;
    if (vl) vl.renderSamples = [];
    // Warm layout/fonts/prefix before capturing so the first cold hitch is not the measured max
    if (warmUp) {
      el.scrollTop = 0;
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const maxW = Math.max(0, el.scrollHeight - el.clientHeight);
      for (const f of [0.25, 0.5, 0.75, 1, 0]) {
        el.scrollTop = maxW * f;
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      }
      if (vl) vl.renderSamples = [];
    }
    perfReset();
    state.perf.captureFrames = true;
    el.scrollTop = 0;
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const max = Math.max(0, el.scrollHeight - el.clientHeight);
    for (let s = 0; s <= steps; s++) {
      el.scrollTop = (max * s) / steps;
      await new Promise((r) => setTimeout(r, settleMs));
    }
    state.perf.captureFrames = false;
    const snap = perfSnapshot();
    snap.renderMs = vl ? vl.renderSamples.slice() : [];
    snap.lastRenderMs = vl ? vl.lastRenderMs : null;
    return snap;
  },
  async runRealStream(prompt, maxTokens = 64) {
    if (!state.activeId) await newChat();
    $('input').value = prompt || 'Say hi in one short sentence.';
    // Use normal send path but with max_tokens via settings temporarily is hard;
    // drive fetch directly like synthetic but without synthetic flag.
    const userMsg = {
      id: uid(),
      role: 'user',
      content: prompt || 'Say hi in one short sentence.',
      createdAt: Date.now(),
    };
    state.messages.push(userMsg);
    vlist.updateItem(userMsg);
    const asst = { id: uid(), role: 'assistant', content: '', createdAt: Date.now(), timings: null };
    state.messages.push(asst);
    vlist.updateItem(asst);
    perfReset();
    state.streaming = true;
    state.perf.captureFrames = true;
    const tSend = performance.now();
    try {
      const res = await fetch('/api/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: [{ role: 'user', content: userMsg.content }],
          stream: true,
          max_tokens: maxTokens,
          temperature: 0,
        }),
      });
      await streamFromResponse(res, asst, tSend);
    } finally {
      state.streaming = false;
      state.perf.captureFrames = false;
      updatePerfHud();
    }
    await waitForPaints();
    return { ...perfSnapshot(), contentLen: asst.content.length, contentPreview: asst.content.slice(0, 120) };
  },
};


const BUBBLE_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M5 6.5A2.5 2.5 0 0 1 7.5 4h9A2.5 2.5 0 0 1 19 6.5v6A2.5 2.5 0 0 1 16.5 15H10l-4 3.5V6.5z"/></svg>';

function makeChatRow(c, { pinnedSection }) {
  const row = document.createElement('div');
  row.className = 'chat-row' + (c.id === state.activeId ? ' active' : '') + (state.selectedChatIds.has(c.id) ? ' selected' : '');
  row.dataset.id = c.id;
  row.tabIndex = 0;
  row.onkeydown = (e) => {
    if (e.target !== row || !['Enter', ' '].includes(e.key)) return;
    e.preventDefault();
    row.click();
  };
  if (state.selectMode) {
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.className = 'chat-check';
    cb.checked = state.selectedChatIds.has(c.id);
    cb.setAttribute('aria-label', 'Select ' + (c.title || 'New chat'));
    cb.onclick = (e) => {
      e.stopPropagation();
      toggleChatSelected(c.id, { shift: e.shiftKey, force: cb.checked });
    };
    row.appendChild(cb);
  } else if (pinnedSection) {
    const ico = document.createElement('span');
    ico.className = 'bubble';
    ico.innerHTML = BUBBLE_SVG;
    row.appendChild(ico);
  }
  const title = document.createElement('span');
  title.className = 'title';
  title.textContent = c.title || 'New chat';
  title.title = c.title || '';
  row.appendChild(title);
  const actions = document.createElement('div');
  actions.className = 'row-actions';
  const pin = document.createElement('button');
  pin.type = 'button';
  pin.className = 'pin-btn';
  pin.title = c.pinned ? 'Unpin' : 'Pin';
  pin.textContent = c.pinned ? 'Unpin' : 'Pin';
  pin.onclick = async (e) => {
    e.stopPropagation();
    await api('/api/chats/pin', { method: 'POST', body: JSON.stringify({ id: c.id, pinned: !c.pinned }) });
    await refreshChats();
  };
  const del = document.createElement('button');
  del.type = 'button';
  del.className = 'del-btn';
  del.title = 'Delete';
  del.textContent = 'Delete';
  del.onclick = async (e) => {
    e.stopPropagation();
    if (!confirm('Delete this chat?')) return;
    await deleteChats([c.id]);
  };
  actions.appendChild(pin);
  actions.appendChild(del);
  if (!state.selectMode) row.appendChild(actions);
  row.onclick = (e) => {
    if (state.selectMode) {
      toggleChatSelected(c.id, { shift: e.shiftKey });
      return;
    }
    selectChat(c.id);
  };
  row.oncontextmenu = async (e) => {
    e.preventDefault();
    if (state.selectMode) return;
    await api('/api/chats/pin', { method: 'POST', body: JSON.stringify({ id: c.id, pinned: !c.pinned }) });
    await refreshChats();
  };
  return row;
}

function toggleChatSelected(id, { shift = false, force = null } = {}) {
  const set = state.selectedChatIds;
  if (shift && state.lastSelectedChatId) {
    const order = visibleChatOrder();
    const a = order.indexOf(state.lastSelectedChatId);
    const b = order.indexOf(id);
    if (a >= 0 && b >= 0) {
      const [lo, hi] = a < b ? [a, b] : [b, a];
      for (let i = lo; i <= hi; i++) set.add(order[i]);
    } else {
      set.add(id);
    }
  } else if (force == null) {
    if (set.has(id)) set.delete(id); else set.add(id);
  } else if (force) set.add(id);
  else set.delete(id);
  state.lastSelectedChatId = id;
  updateSelectToolbar();
  for (const row of document.querySelectorAll('.chat-row')) {
    const selected = set.has(row.dataset.id);
    row.classList.toggle('selected', selected);
    const checkbox = row.querySelector('.chat-check');
    if (checkbox) checkbox.checked = selected;
  }
}

function visibleChatOrder() {
  const pinned = state.pinnedOpen ? state.chats.filter((c) => c.pinned).map((c) => c.id) : [];
  const recents = state.recentsOpen ? state.chats.filter((c) => !c.pinned).map((c) => c.id) : [];
  if (!state.showAllRecents) return pinned.concat(recents.slice(0, 30));
  return pinned.concat(recents);
}

function updateSelectToolbar() {
  const bar = $('select-toolbar');
  if (!bar) return;
  bar.classList.toggle('hidden', !state.selectMode);
  const n = state.selectedChatIds.size;
  const label = $('select-count');
  if (label) label.textContent = n ? n + ' selected' : 'Select chats';
  const del = $('btn-bulk-delete');
  if (del) del.disabled = n === 0;
}

async function deleteChats(ids) {
  if (!ids || !ids.length) return;
  if (ids.includes(state.streamChatId) || ids.includes(state.startingChatId)) {
    alert('Stop the current response before deleting its chat.');
    return;
  }
  await api('/api/chats/delete', { method: 'POST', body: JSON.stringify({ ids }) });
  if (state.queuedSends.length) {
    state.queuedSends = state.queuedSends.filter((q) => !ids.includes(q.chatId));
    renderQueuedPreview();
  }
  for (const id of ids) composerDrafts.delete(id);
  if (state.selectMode) setSelectMode(false);
  if (ids.includes(state.activeId)) {
    state.activeId = null;
    await newChat();
  }
  await refreshChats();
  if (state.searchOpen) await runSearch($('search-input').value);
}

function setSelectMode(on) {
  state.selectMode = !!on;
  state.lastSelectedChatId = null;
  if (!state.selectMode) state.selectedChatIds.clear();
  $('btn-select-chats')?.classList.toggle('active', state.selectMode);
  $('btn-select-chats').setAttribute('aria-pressed', String(state.selectMode));
  updateSelectToolbar();
  renderChats();
}

function startOfDay(ts) {
  const d = new Date(ts); d.setHours(0, 0, 0, 0); return d.getTime();
}
function groupRecents(recents) {
  const now = Date.now();
  const today = startOfDay(now);
  const yesterday = today - 86400000;
  const week = today - 7 * 86400000;
  const groups = [
    { key: 'today', label: 'Today', items: [] },
    { key: 'yesterday', label: 'Yesterday', items: [] },
    { key: 'week', label: 'Previous 7 days', items: [] },
    { key: 'older', label: 'Older', items: [] },
  ];
  for (const c of recents) {
    const u = c.updatedAt || c.createdAt || 0;
    if (u >= today) groups[0].items.push(c);
    else if (u >= yesterday) groups[1].items.push(c);
    else if (u >= week) groups[2].items.push(c);
    else groups[3].items.push(c);
  }
  return groups.filter((g) => g.items.length);
}

function updateEmptyState() {
  const empty = $('empty-state');
  const msgs = $('messages');
  if (!empty) return;
  const hasMsgs = Array.isArray(state.messages) && state.messages.length > 0;
  const noChat = !state.activeId;
  const show = noChat || !hasMsgs;
  empty.classList.toggle('hidden', !show);
  empty.classList.toggle('visible', show);
  empty.setAttribute('aria-hidden', show ? 'false' : 'true');
  empty.style.display = show ? 'flex' : 'none';
  empty.hidden = !show;
  if (msgs) {
    msgs.classList.toggle('hidden', show);
    msgs.style.display = show ? 'none' : '';
  }
  document.body.classList.toggle('chat-empty', show);
}


function renderPinned(pinned) {
  const box = $('pinned-list');
  const section = $('pinned-section');
  if (!box) return;
  const items = pinned || [];
  // Hide empty Pinned section entirely (review: pick hide vs muted — hide)
  if (section) {
    if (!items.length) {
      section.hidden = true;
      section.style.display = 'none';
      section.classList.add('is-empty');
    } else {
      section.hidden = false;
      section.style.display = '';
      section.classList.remove('is-empty');
    }
  }
  if (!state.pinnedOpen) { box.replaceChildren(); return; }
  box.replaceChildren();
  if (!items.length) return;
  for (const c of items) box.appendChild(makeChatRow(c, { pinnedSection: true }));
}

function ensureChatListVirtual() {
  const el = $('chat-list');
  if (state.chatListVirtual) return state.chatListVirtual;
  el.replaceChildren();
  state.chatListVirtual = new VirtualList(el, {
    estimateHeight: 34,
    overscan: 12,
    getKey: (c) => c.id,
    renderItem: (c, existing) => {
      if (existing && existing.dataset.id === c.id && !!existing.querySelector('.chat-check') === state.selectMode) {
        existing.classList.toggle('active', c.id === state.activeId);
        existing.classList.toggle('selected', state.selectedChatIds.has(c.id));
        const checkbox = existing.querySelector('.chat-check');
        if (checkbox) checkbox.checked = state.selectedChatIds.has(c.id);
        const t = existing.querySelector('.title');
        if (t && t.textContent !== (c.title || 'New chat')) t.textContent = c.title || 'New chat';
        return existing;
      }
      return makeChatRow(c, { pinnedSection: false });
    },
  });
  return state.chatListVirtual;
}
async function refreshChats() {
  const data = await api('/api/chats' + (state.showAllRecents ? '?all=1' : '?limit=80&empty=0'));
  state.chats = data.chats;
  renderChats();
}

function renderChats() {
  const pinned = state.chats.filter((c) => c.pinned);
  let recents = state.chats.filter((c) => !c.pinned);
  renderPinned(pinned);
  const listEl = $('chat-list');
  if (!state.recentsOpen || !state.showAllRecents || recents.length <= 80) {
    state.chatListVirtual?.destroy();
    state.chatListVirtual = null;
  }
  if (!state.recentsOpen) {
    listEl.replaceChildren();
  } else {
    const limit = state.showAllRecents ? recents.length : Math.min(30, recents.length);
    const slice = recents.slice(0, limit);
    // For large lists use virtual list; for small, plain DOM is fine
    if (slice.length > 80) {
      const vl = ensureChatListVirtual();
      vl.setItems(slice, { stickToBottom: false });
    } else {
      listEl.replaceChildren();
      const groups = groupRecents(slice);
      for (const g of groups) {
        const lab = document.createElement('div');
        lab.className = 'recents-group-label';
        lab.textContent = g.label;
        listEl.appendChild(lab);
        const wrap = document.createElement('div');
        wrap.className = 'recents-group';
        for (const c of g.items) wrap.appendChild(makeChatRow(c, { pinnedSection: false }));
        listEl.appendChild(wrap);
      }
    }
  }
  updateEmptyState();
  $('btn-view-all').textContent = state.showAllRecents ? 'Show less' : 'View all';
  $('btn-view-all').hidden = !state.recentsOpen || (!state.showAllRecents && recents.length <= 30);
}

let searchRequest = 0;
async function runSearch(q) {
  const request = ++searchRequest;
  const box = $('search-results');
  if (!q.trim()) { box.replaceChildren(); return; }
  const data = await api('/api/chats/search?q=' + encodeURIComponent(q));
  if (request !== searchRequest || q !== $('search-input').value) return;
  box.replaceChildren();
  if (!data.hits.length) box.textContent = 'No matching chats';
  for (const h of data.hits || []) {
    const div = document.createElement('button');
    div.type = 'button';
    div.className = 'search-hit';
    div.innerHTML = '';
    const t = document.createElement('div');
    t.textContent = h.title;
    div.appendChild(t);
    if (h.snippet && h.snippet !== h.title) {
      const s = document.createElement('span');
      s.className = 'snip';
      s.textContent = h.snippet;
      div.appendChild(s);
    }
    div.onclick = () => { selectChat(h.id); $('search-panel').classList.add('hidden'); state.searchOpen = false; };
    box.appendChild(div);
  }
}

const composerDrafts = new Map();
let chatRequest = 0;

function markActiveChat(id) {
  if (typeof nexusUi !== 'undefined' && nexusUi.active) {
    setNexusMode(false);
  }
  const input = $('input');
  if (state.activeId && state.messages.length && (input.value || state.attachments.length)) {
    composerDrafts.set(state.activeId, { text: input.value, attachments: state.attachments });
  }
  const draft = composerDrafts.get(id);
  input.value = draft?.text || '';
  state.attachments = draft?.attachments || [];
  composerDrafts.delete(id);
  renderAttachPreview();
  state.activeId = id;
  document.querySelectorAll('.chat-row.active').forEach((el) => el.classList.remove('active'));
  try {
    document.querySelectorAll('.chat-row[data-id="' + CSS.escape(id) + '"]').forEach((el) => el.classList.add('active'));
  } catch {
    document.querySelectorAll('.chat-row').forEach((el) => {
      if (el.dataset.id === id) el.classList.add('active');
    });
  }
  if (state.chatListVirtual && state.chatListVirtual._scheduleRender) state.chatListVirtual._scheduleRender();
}

async function selectChat(id) {
  closeMobileSidebar();
  const request = ++chatRequest;
  const t0 = performance.now();
  const chat = await api('/api/chats/' + id);
  if (request !== chatRequest) return;
  markActiveChat(id);
  state.messages = chat.messages || [];
  if (state.streaming && state.streamChatId === id && state.streamAsst && !state.messages.some((m) => m.id === state.streamAsst.id)) {
    state.messages.push(state.streamAsst);
  }
  state.draftChat = null;
  $('chat-title').textContent = chat.title || 'Chat';
  vlist.setItems(state.messages, { stickToBottom: true });
  renderQueuedPreview();
  syncSendEnabled();
  updateEmptyState();
  // Do not re-list all chats on every switch — that was the multi-second hitch.
  updatePerfHud();
  if (window.__BENCH) window.__BENCH._lastSelectMs = performance.now() - t0;
}

async function newChat() {
  chatRequest++;
  // Draft only — do not persist empty chats. First user message calls ensureDurable.
  const now = Date.now();
  const chat = {
    id: uid(),
    title: 'New chat',
    createdAt: now,
    updatedAt: now,
    pinned: false,
    messages: [],
    _draft: true,
  };
  state.draftChat = chat;
  markActiveChat(chat.id);
  state.messages = [];
  $('chat-title').textContent = 'New chat';
  vlist.setItems(state.messages, { stickToBottom: true });
  renderQueuedPreview();
  syncSendEnabled();
  updateEmptyState();
  updatePerfHud();
  const inputEl = $('input');
  if (inputEl) {
    // Fresh/empty chat: focus composer immediately (after layout).
    requestAnimationFrame(() => inputEl.focus());
  }
}

/** Strips render-only bookkeeping so stored chats only carry durable fields. */
function persistableMessage(msg) {
  const { _segRev, answerFrom, ...rest } = msg;
  if (!Array.isArray(rest.segments)) return rest;
  return {
    ...rest,
    segments: rest.segments
      .filter((seg) => seg.kind !== 'status')
      .map(({ rev, startedAt, ...seg }) => (seg.kind === 'thinking' ? { ...seg, live: false } : seg)),
  };
}

async function persistMessage(msg, targetChatId = state.activeId) {
  let chatId = targetChatId;
  if (!chatId) return null;
  const payloadMsg = persistableMessage(msg);
  if (state.draftChat && state.draftChat.id === chatId) {
    const saved = await api('/api/chats/ensure', {
      method: 'POST',
      body: JSON.stringify({ chat: { ...state.draftChat, _draft: undefined } }),
    });
    if (state.draftChat?.id === chatId) state.draftChat = null;
    if (state.activeId === chatId) state.activeId = saved.id;
    chatId = saved.id;
  }
  const saved = await api('/api/chats/message', {
    method: 'POST',
    body: JSON.stringify({ chatId, message: payloadMsg }),
  });
  if (msg.role === 'user') {
    if (state.activeId === chatId) $('chat-title').textContent = saved.title;
    await refreshChats();
  }
  return chatId;
}

async function normalizeImageOrientation(file) {
  if (!file.type.startsWith('image/') || typeof createImageBitmap !== 'function') return file;
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const mime = file.type || 'image/png';
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('toBlob failed'))), mime, 0.92);
    });
    return new File([blob], file.name, { type: blob.type || mime });
  } catch {
    return file;
  }
}

function fileToAttachment(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = reject;
    if (file.type.startsWith('image/')) {
      normalizeImageOrientation(file)
        .then((oriented) => {
          const r2 = new FileReader();
          r2.onerror = reject;
          r2.onload = () => resolve({
            type: 'image',
            name: oriented.name,
            mime: oriented.type,
            dataUrl: r2.result,
          });
          r2.readAsDataURL(oriented);
        })
        .catch(reject);
      return;
    }
    reader.onload = () => resolve({
      type: 'text',
      name: file.name,
      mime: file.type || 'text/plain',
      text: reader.result,
    });
    reader.readAsText(file);
  });
}

function namedClipboardImage(file, index) {
  if (file.name) return file;
  const subtype = (file.type.split('/')[1] || 'png').split(';')[0];
  const ext = subtype === 'jpeg' ? 'jpg' : (subtype || 'png');
  return new File([file], `pasted-image-${index + 1}.${ext}`, { type: file.type || 'image/png' });
}

function clipboardImageFiles(data) {
  if (!data) return [];
  const files = [];
  const seen = new Set();
  const add = (file) => {
    if (!file || !file.type.startsWith('image/')) return;
    const key = `${file.name}|${file.size}|${file.lastModified}|${file.type}`;
    if (seen.has(key)) return;
    seen.add(key);
    files.push(file);
  };
  if (data.items) {
    for (const item of data.items) {
      if (item.kind === 'file') add(item.getAsFile());
    }
  }
  if (data.files) {
    for (const file of data.files) add(file);
  }
  return files;
}

async function addAttachmentFiles(files) {
  const attachments = state.attachments;
  for (const file of files) {
    if (!file) continue;
    attachments.push(await fileToAttachment(file));
  }
  renderAttachPreview();
}

function renderAttachPreview() {
  const box = $('attach-preview');
  box.replaceChildren();
  state.attachments.forEach((a, i) => {
    const chip = document.createElement('div');
    chip.className = 'chip';
    if (a.type === 'image') {
      const img = document.createElement('img');
      img.src = a.dataUrl;
      chip.appendChild(img);
    }
    const span = document.createElement('span');
    span.textContent = a.name;
    chip.appendChild(span);
    const x = document.createElement('button');
    x.type = 'button';
    x.setAttribute('aria-label', 'Remove ' + a.name);
    x.textContent = '×';
    x.className = 'ghost';
    x.onclick = () => { state.attachments.splice(i, 1); renderAttachPreview(); };
    chip.appendChild(x);
    box.appendChild(chip);
  });
}

function buildUserContent(text, attachments) {
  const images = attachments.filter((a) => a.type === 'image');
  const texts = attachments.filter((a) => a.type === 'text');
  let prompt = text || '';
  for (const t of texts) {
    prompt += `\n\n[Attached file: ${t.name}]\n\`\`\`\n${t.text}\n\`\`\`\n`;
  }
  if (!images.length) return prompt;
  // OpenAI vision content parts
  const parts = [];
  if (prompt) parts.push({ type: 'text', text: prompt });
  for (const img of images) {
    parts.push({ type: 'image_url', image_url: { url: img.dataUrl } });
  }
  return parts;
}


async function streamAgent(apiMessages, asst, tSend, signal, thinkingLevel = state.thinkingLevel, chatId = null) {
  const body = { messages: apiMessages };
  if (state.settings?.reasoning && String(state.settings.reasoning).toLowerCase() !== 'off') {
    body.thinking_level = thinkingLevel;
  }
  if (chatId) body.chat_id = chatId;
  const res = await fetch('/api/v1/agent', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    const error = await res.json();
    throw new Error(`${error.error || res.statusText}. Check MCP settings in Customize or turn off MCP tools.`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let firstTokenAt = null;
  let firstAnswerAt = null;
  let pending = []; // ordered stream chunks: { kind: 'reasoning' | 'text', text, iteration }
  let rafPending = false;
  let flushWaiters = [];

  const flushDom = () => {
    rafPending = false;
    if (!pending.length) {
      const ws = flushWaiters.splice(0);
      ws.forEach((fn) => fn());
      return;
    }
    for (const chunk of pending) {
      if (chunk.kind === 'reasoning') appendThinking(asst, chunk.text, chunk.iteration);
      else appendText(asst, chunk.text);
    }
    pending = [];
    updateVisibleMessage(asst);
    const ws = flushWaiters.splice(0);
    ws.forEach((fn) => fn());
  };

  const scheduleFlush = () => {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(flushDom);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n');
    buffer = parts.pop() || '';
    for (const line of parts) {
      const trimmed = line.trim();
      if (!trimmed.startsWith('data:')) continue;
      let ev;
      try { ev = JSON.parse(trimmed.slice(5).trim()); } catch { continue; }
      if (lastSegment(asst)?.kind === 'status' && ev.type !== 'heartbeat' && ev.type !== 'timings') {
        dropModelWaitNote(asst);
      }
      if (ev.type === 'tool_call' || ev.type === 'tool_result' || ev.type === 'tool_confirm') {
        flushDom();
        endThinking(asst);
        upsertToolSegment(asst, ev);
        updateVisibleMessage(asst);
        if (ev.type === 'tool_confirm') showToolConfirm(ev);
      } else if (ev.type === 'compaction') {
        flushDom();
        appendCompaction(asst, ev);
        updateVisibleMessage(asst);
      } else if (ev.type === 'text_replace') {
        // The model wrote a tool call as prose; the harness parsed it into a real call.
        // Flush what already streamed, then drop just that answer text so only the tool
        // block remains (thinking traces are untouched).
        flushDom();
        replaceStreamedText(asst, ev.content || '');
        updateVisibleMessage(asst);
      } else if (ev.type === 'turn_reset') {
        // The text streamed so far is the preamble for the tool calls that follow; it
        // stays in place so the turn reads in the order it happened, but the answer is
        // whatever comes after the last tool round.
        flushDom();
        endThinking(asst);
        asst.answerFrom = ensureSegments(asst).length;
        asst.content = '';
        firstAnswerAt = null;
        updateVisibleMessage(asst);
      } else if (ev.type === 'heartbeat') {
        if (firstTokenAt == null && ev.state === 'thinking' && !lastSegment(asst)) {
          setModelWaitNote(asst, 'Reading the prompt…');
          setMetrics({ phase: 'prefill' });
          updateVisibleMessage(asst);
        }
      } else if (ev.type === 'delta') {
        if (firstTokenAt == null) {
          // TTFT: first model token of any kind (answer text counts when there is no thinking)
          firstTokenAt = performance.now();
          setMetrics({ ...(state.metrics || {}), ttft_ms: firstTokenAt - tSend });
        }
        if (firstAnswerAt == null) firstAnswerAt = performance.now();
        pending.push({ kind: 'text', text: ev.content || '' });
        scheduleFlush();
      } else if (ev.type === 'reasoning_delta') {
        if (firstTokenAt == null) {
          // TTFT is the first token of any kind; thinking counts as a token
          firstTokenAt = performance.now();
          setMetrics({ ttft_ms: firstTokenAt - tSend });
        }
        pending.push({ kind: 'reasoning', text: ev.content || '', iteration: ev.iteration });
        scheduleFlush();
      } else if (ev.type === 'reasoning') {
        // Full trace for this iteration; only used when the deltas did not stream for it
        flushDom();
        if (!thinkingSegmentFor(asst, ev.iteration)) {
          const seg = {
            id: uid(),
            kind: 'thinking',
            text: ev.content || '',
            ms: null,
            live: false,
            iteration: ev.iteration,
          };
          ensureSegments(asst).push(touchSegment(asst, seg));
          updateVisibleMessage(asst);
        }
      } else if (ev.type === 'timings') {
        // Live decode telemetry while tokens stream (throttled server-side). Values are
        // llama.cpp measured rates for the current generation — not wall time across tools.
        if (ev.timings) {
          asst.timings = ev.timings;
          setMetrics({
            ...ev.timings,
            ttft_ms: firstTokenAt != null ? firstTokenAt - tSend : null,
            answer_ms: firstAnswerAt ? firstAnswerAt - tSend : null,
          });
        }
      } else if (ev.type === 'final') {
        // Deltas already streamed the text; reconcile only if the server's copy differs
        flushDom();
        endThinking(asst);
        const idx = answerTextIndex(asst);
        if (ev.content && idx >= 0 && ev.content !== asst.content) {
          const tail = asst.segments[idx];
          const prefix = asst.content.slice(0, asst.content.length - tail.text.length);
          tail.text = ev.content.startsWith(prefix) ? ev.content.slice(prefix.length) : ev.content;
          asst.content = answerText(asst);
          touchSegment(asst, tail);
        }
        if (ev.content && idx < 0) appendText(asst, ev.content);
        if (firstTokenAt == null && (ev.content || (ev.timings && ev.timings.predicted_n))) {
          firstTokenAt = performance.now();
        }
        if (ev.timings) {
          asst.timings = ev.timings;
          setMetrics({
            ...ev.timings,
            ttft_ms: firstTokenAt != null ? firstTokenAt - tSend : null,
            answer_ms: firstAnswerAt ? firstAnswerAt - tSend : null,
            toolTimings: ev.toolTimings,
          });
        } else if (ev.toolTimings) {
          // Timings unavailable (simulate / upstream omit) — still record tool ms; never invent tok/s.
          setMetrics({
            ...(state.metrics || {}),
            ttft_ms: firstTokenAt != null ? firstTokenAt - tSend : null,
            answer_ms: firstAnswerAt ? firstAnswerAt - tSend : null,
            toolTimings: ev.toolTimings,
          });
        }
        updateVisibleMessage(asst);
      } else if (ev.type === 'interrupted') {
        flushDom();
        endThinking(asst);
        updateVisibleMessage(asst);
      } else if (ev.type === 'done') {
        flushDom();
        if (ev.content && !answerText(asst).trim()) {
          appendText(asst, ev.content);
        }
        endThinking(asst);
        updateVisibleMessage(asst);
      } else if (ev.type === 'error') {
        flushDom();
        appendText(asst, `\n\n[agent error] ${typeof ev.error === 'string' ? ev.error : JSON.stringify(ev.error)}`);
        updateVisibleMessage(asst);
      }
    }
  }
  if (pending.length || rafPending) {
    await new Promise((resolve) => {
      flushWaiters.push(resolve);
      scheduleFlush();
      if (!rafPending && !pending.length) resolve();
    });
  }
  endThinking(asst);
  updateVisibleMessage(asst);
}

function showToolConfirm(ev) {
  state.pendingConfirm = ev;
  // Non-blocking poll: create overlay buttons near composer
  let bar = document.getElementById('tool-confirm-bar');
  if (!bar) {
    bar = document.createElement('div');
    bar.id = 'tool-confirm-bar';
    bar.className = 'tool-confirm';
    bar.style.cssText = 'position:sticky;bottom:0;background:var(--panel);border-top:1px solid var(--border);padding:8px 12px;z-index:20;';
    $('composer').prepend(bar);
  }
  bar.innerHTML = '';
  const label = document.createElement('div');
  label.textContent = `Allow risky tool "${ev.name}"?`;
  bar.appendChild(label);
  const mk = (text, body) => {
    const b = document.createElement('button');
    b.textContent = text;
    b.className = 'ghost';
    b.onclick = async () => {
      await api('/api/mcp/confirm', { method: 'POST', body: JSON.stringify({ id: ev.id, tool: ev.name, ...body }) });
      bar.remove();
    };
    bar.appendChild(b);
  };
  mk('Allow once', { allow: true, always: false });
  mk('Always allow', { allow: true, always: true });
  mk('Deny', { allow: false, always: false });
}



function composerUserMessage(text, atts) {
  return {
    id: uid(),
    role: 'user',
    content: text || (atts.length ? '(attachment)' : ''),
    attachments: atts.map((a) => a.type === 'image'
      ? { type: 'image', name: a.name, dataUrl: a.dataUrl }
      : { type: 'text', name: a.name }),
    createdAt: Date.now(),
  };
}

function composerPlainText(text, atts) {
  const content = buildUserContent(text || '', atts);
  if (typeof content === 'string') return content;
  return content.filter((p) => p && p.type === 'text').map((p) => p.text || '').filter(Boolean).join('\n');
}

async function bargeIn(text, atts) {
  const asst = state.streamAsst;
  if (!asst) throw new Error('no active turn');
  const userMsg = composerUserMessage(text, atts);
  const idx = state.messages.indexOf(asst);
  if (idx >= 0) state.messages.splice(idx, 0, userMsg);
  else state.messages.push(userMsg);
  vlist.setItems(state.messages, { stickToBottom: true });
  await persistMessage(userMsg);
  const plain = composerPlainText(text, atts) || text || '(attachment)';
  await api('/api/v1/agent/input', { method: 'POST', body: JSON.stringify({ text: plain }) });
}

function renderQueuedPreview() {
  const box = $('queued-preview');
  if (!box) return;
  box.replaceChildren();
  const visible = state.queuedSends.filter((q) => !q.chatId || q.chatId === state.activeId);
  for (const q of visible) {
    const chip = document.createElement('div');
    chip.className = 'queued-chip';
    const tag = document.createElement('span');
    tag.className = 'queued-chip-tag';
    tag.textContent = 'Queued';
    const text = document.createElement('span');
    text.className = 'queued-chip-text';
    text.textContent = q.text || (q.atts.length ? `(${q.atts.length} attachment${q.atts.length === 1 ? '' : 's'})` : '');
    const x = document.createElement('button');
    x.type = 'button';
    x.title = 'Remove queued message';
    x.setAttribute('aria-label', 'Remove queued message');
    x.textContent = '×';
    x.onclick = () => {
      state.queuedSends = state.queuedSends.filter((item) => item.id !== q.id);
      renderQueuedPreview();
    };
    chip.append(tag, text, x);
    box.appendChild(chip);
  }
}

function buildApiMessages(history, { currentUserMsgId, currentAtts, excludeId } = {}) {
  const apiMessages = [];
  for (const m of history) {
    if (excludeId && m.id === excludeId) continue;
    if (m.role === 'user' && m.attachments && m.attachments.some((a) => a.type === 'image' || a.type === 'text')) {
      // Re-hydrate from last user message only (current turn) — older image dataUrls stay in stored msg
      const fullAtts = m.id === currentUserMsgId ? currentAtts : (m.attachments || []);
      // For older messages, text files aren't re-inlined (content already has text); images need dataUrl from store
      apiMessages.push({
        role: 'user',
        content: buildUserContent(m.content === '(attachment)' ? '' : m.content, fullAtts),
      });
    } else if (m.role === 'assistant' && messageSegments(m).some((s) => s.kind === 'tool')) {
      // Include a 1-line tool summary on prior assistant turns so inter-turn compaction
      // and the model know which tools/files were already created or run in earlier turns
      const toolNotes = messageSegments(m)
        .filter((s) => s.kind === 'tool')
        .map((t) => {
          const arg = t.args?.path || t.args?.paths || t.args?.command || t.args?.name || '';
          const argStr = typeof arg === 'string' ? arg : JSON.stringify(arg);
          return `${t.name}(${argStr.slice(0, 60)})->${t.status || 'ok'}`;
        })
        .join(', ');
      apiMessages.push({
        role: 'assistant',
        content: `[Tools run: ${toolNotes}]\n${m.content || ''}`.trim(),
      });
    } else {
      apiMessages.push({ role: m.role, content: m.content });
    }
  }
  return apiMessages;
}

function ensureWaiterStatusPoll() {
  if (state.waiterPollTimer) return;
  state.waiterPollTimer = setInterval(() => {
    if (!modelGate.hasWaiters()) {
      clearInterval(state.waiterPollTimer);
      state.waiterPollTimer = null;
      return;
    }
    const hasActiveLocalLoad = Boolean(state.loadAbort && !state.loadAbort.signal.aborted);
    if (!hasActiveLocalLoad) refreshLlamaStatus();
  }, 500);
}

async function executeTurn(turn) {
  state.startingChatId = turn.chatId;
  syncSendEnabled();
  try {
    await runTurn(turn);
  } catch (error) {
    alert('Could not complete the message: ' + error.message);
  } finally {
    if (state.startingChatId === turn.chatId) state.startingChatId = null;
    syncSendEnabled();
  }
}

async function runTurn({ chatId, text, atts, thinkingLevel, draftChat = null }) {
  let targetChatId = chatId || state.activeId;
  if (!targetChatId) {
    await newChat();
    targetChatId = state.activeId;
  }

  const userMsg = composerUserMessage(text, atts);
  let history;
  if (state.activeId === targetChatId) {
    state.messages.push(userMsg);
    updateEmptyState();
    vlist.updateItem(userMsg);
    vlist.scrollToBottom();
    history = state.messages.slice();
  } else {
    if (draftChat && draftChat.id === targetChatId) {
      const saved = await api('/api/chats/ensure', {
        method: 'POST',
        body: JSON.stringify({ chat: draftChat }),
      });
      targetChatId = saved.id;
      await refreshChats();
      history = [...(saved.messages || []), userMsg];
    } else {
      const chat = await api('/api/chats/' + targetChatId);
      history = [...(chat.messages || []), userMsg];
    }
  }

  const persistedChatId = await persistMessage(userMsg, targetChatId);
  const turnChatId = persistedChatId || targetChatId;

  const asst = {
    id: uid(),
    role: 'assistant',
    content: '',
    createdAt: Date.now(),
    timings: null,
    segments: [],
  };
  if (state.activeId === turnChatId) {
    state.messages.push(asst);
    vlist.updateItem(asst);
    vlist.scrollToBottom();
  }

  // Snapshot conversation history before waiting so switching chats mid-load never mixes histories.
  const apiMessages = buildApiMessages(history, {
    currentUserMsgId: userMsg.id,
    currentAtts: atts,
    excludeId: asst.id,
  });

  state.streaming = true;
  state.startingChatId = null;
  state.waitingForModel = false;
  state.streamAsst = asst;
  state.streamChatId = turnChatId;
  syncSendEnabled();
  $('btn-stop').classList.remove('hidden');
  const ac = new AbortController();
  state.abort = ac;

  let unsubGate = null;
  let aborted = false;
  let waitFailed = false;

  try {
    if (!modelGate.ready) {
      state.waitingForModel = true;
      syncSendEnabled();
      setModelWaitNote(asst, modelGate.waitingLabel());
      updateVisibleMessage(asst);
      if (state.messages.includes(asst)) vlist.scrollToBottom();
      setMetrics({ phase: 'loading_model' });
      unsubGate = modelGate.subscribe(() => {
        if (!state.waitingForModel) return;
        setModelWaitNote(asst, modelGate.waitingLabel());
        updateVisibleMessage(asst);
      });
      ensureWaiterStatusPoll();
      try {
        await modelGate.waitUntilReady(ac.signal);
      } catch (err) {
        if (err.name !== 'AbortError') waitFailed = true;
        throw err;
      } finally {
        state.waitingForModel = false;
        syncSendEnabled();
        if (unsubGate) {
          unsubGate();
          unsubGate = null;
        }
        dropModelWaitNote(asst);
        updateVisibleMessage(asst);
      }
    }

    setMetrics({ ttft_ms: null });
    const tSend = performance.now();
    if (state.settings?.mcp_enabled) {
      await streamAgent(apiMessages, asst, tSend, ac.signal, thinkingLevel, turnChatId);
    } else {
      const res = await fetch('/api/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: apiMessages,
          stream: true,
          ...(state.settings?.reasoning && String(state.settings.reasoning).toLowerCase() !== 'off'
            ? { thinking_level: thinkingLevel }
            : {}),
          compaction_notice: true,
        }),
        signal: ac.signal,
      });
      await streamFromResponse(res, asst, tSend);
    }
    await persistMessage(asst, turnChatId);
    await refreshChats();
  } catch (e) {
    dropModelWaitNote(asst);
    if (e.name !== 'AbortError') {
      appendText(asst, `\n\n[error] ${e.message}`);
      updateVisibleMessage(asst);
      await persistMessage(asst, turnChatId);
    } else {
      aborted = true;
      const hasOutput = Boolean(asst.content) || (Array.isArray(asst.segments) && asst.segments.length > 0);
      if (hasOutput) {
        await persistMessage(asst, turnChatId);
      } else if (state.activeId === turnChatId) {
        const idx = state.messages.indexOf(asst);
        if (idx >= 0) {
          state.messages.splice(idx, 1);
          vlist.setItems(state.messages, { stickToBottom: true });
        }
      }
    }
  } finally {
    if (unsubGate) unsubGate();
    state.waitingForModel = false;
    state.streaming = false;
    state.streamAsst = null;
    state.streamChatId = null;
    state.abort = null;
    endThinking(asst);
    updateVisibleMessage(asst);
    $('btn-stop').classList.add('hidden');
    updateEmptyState();
    syncSendEnabled();
    updatePerfHud();
    if (!aborted && !waitFailed && state.queuedSends.length && canSendNow()) {
      const next = state.queuedSends.shift();
      renderQueuedPreview();
      await executeTurn(next);
    }
  }
}

async function sendMessage() {
  if (!canSendNow()) return;
  const text = $('input').value.trim();
  if (!text && !state.attachments.length) return;
  if (!state.activeId) await newChat();

  if (state.streaming) {
    if (!state.waitingForModel && state.settings?.mcp_enabled && state.streamAsst && state.activeId === state.streamChatId) {
      const asst = state.streamAsst;
      const atts = state.attachments.slice();
      state.attachments = [];
      renderAttachPreview();
      $('input').value = '';
      try {
        await bargeIn(text, atts);
      } catch (e) {
        appendText(asst, `\n\n[agent error] ${e.message}`);
        updateVisibleMessage(asst);
      }
      return;
    }
    if (state.waitingForModel) {
      const atts = state.attachments.slice();
      state.attachments = [];
      renderAttachPreview();
      $('input').value = '';
      state.queuedSends.push({
        id: uid(),
        chatId: state.activeId,
        text,
        atts,
        thinkingLevel: state.thinkingLevel,
        draftChat: (state.draftChat && state.draftChat.id === state.activeId)
          ? { ...state.draftChat, _draft: undefined }
          : null,
      });
      renderQueuedPreview();
    }
    return;
  }

  const atts = state.attachments.slice();
  state.attachments = [];
  renderAttachPreview();
  $('input').value = '';

  await executeTurn({
    chatId: state.activeId,
    text,
    atts,
    thinkingLevel: state.thinkingLevel,
  });
}



function parseModelLabel(fileOrPath) {
  const file = String(fileOrPath || '').split(/[/\\]/).pop();
  const base = file.replace(/\.gguf$/i, '');
  const qm = base.match(/[._-](Q[0-9]+(?:_[0-9A-Z]+)+|Q[0-9]+|IQ[0-9]+_[A-Z0-9]+)$/i);
  if (qm) {
    return { file, name: base.slice(0, -qm[0].length).replace(/[._-]+$/, ''), quant: qm[1] };
  }
  return { file, name: base || file || 'Model', quant: '' };
}


function describeOffloadHint(m, mode) {
  const modeLabel = mode === 'manual' ? 'Manual -ngl' : 'Auto';
  if (!m) return modeLabel + ': select a model to see layers / MoE experts / VRAM fit.';
  const bits = [];
  if (m.layers != null) bits.push(m.layers + ' layers');
  if (m.isMoE) bits.push('MoE ' + m.expertCount + ' experts (' + m.expertUsed + ' active)');
  else bits.push('dense');
  bits.push(m.sizeGB + ' GB');
  let line = modeLabel + ' · ' + bits.join(' · ');
  if (m.offloadHint && m.offloadHint.note) line += ' — ' + m.offloadHint.note;
  else if (mode !== 'manual') line += ' — packs into free VRAM after context KV';
  return line;
}

function modelOptionLabel(m) {
  const label = parseModelLabel(m.name || m.path);
  let t = label.name;
  if (m.isMoE) t += ' · MoE ' + m.expertCount + '×' + m.expertUsed;
  else if (m.layers != null) t += ' · ' + m.layers + 'L';
  if (m.visionCapable) t += ' · vision';
  return t;
}

function updateModelQuantTag(path) {
  updateModelSelectFace(path);
}

function updateModelSelectFace(path) {
  const sel = $('model-select');
  const nameEl = $('model-select-name');
  const tag = $('model-quant-tag');
  const raw = path || sel?.value || '';
  const { name, quant } = parseModelLabel(raw);
  if (nameEl) {
    nameEl.textContent = raw ? name : (state.models.length ? 'Select model' : 'No models found');
    nameEl.title = nameEl.textContent;
  }
  if (tag) {
    if (quant) {
      tag.hidden = false;
      tag.textContent = quant;
    } else {
      tag.hidden = true;
      tag.textContent = '';
    }
  }
  const metaEl = $('model-offload-meta');
  if (metaEl) {
    const m = (state.models || []).find((x) => x.path === raw);
    const mode = state.settings?.gpu_layers;
    const isAuto = mode == null || mode === '' || String(mode).toLowerCase() === 'auto' || Number(mode) < 0;
    metaEl.textContent = !raw && !state.models.length
      ? 'Set the models folder in Customize, then save to rescan.'
      : describeOffloadHint(m, isAuto ? 'auto' : 'manual');
  }
}

function setModelStatusDot(stateName, aria) {
  const dot = $('model-status-dot');
  if (!dot) return;
  const s = stateName || 'idle';
  dot.dataset.state = s;
  dot.setAttribute('aria-label', aria || ('Model status: ' + s));
}

function updateModelPickerTooltip({ file, port, health, phase, percent, adopted, runtime } = {}) {
  const tip = [];
  if (file) tip.push('File: ' + file);
  if (port != null && port !== '') tip.push('Port: ' + port);
  if (health) tip.push('Health: ' + health);
  if (phase) tip.push('Phase: ' + phase + (percent != null ? ' ' + percent + '%' : ''));
  if (adopted) tip.push('Adopted');
  if (runtime && (runtime.offloadedLayers != null || runtime.totalGpuMib > 0)) {
    const parts = [];
    if (runtime.offloadedLayers != null && runtime.totalLayers != null) {
      parts.push(`${runtime.offloadedLayers}/${runtime.totalLayers} GPU layers`);
    }
    const usedMib = runtime.totalGpuMib || 0;
    if (usedMib > 0) {
      const freePart = runtime.freeVramMib != null ? `/${Math.round(runtime.freeVramMib)} MiB free` : ' MiB Vulkan';
      parts.push(`${Math.round(usedMib)}${freePart}`);
    }
    if (parts.length) tip.push('Vulkan: ' + parts.join(' · '));
  }
  const text = tip.join(' · ') || 'No model loaded';
  const root = $('model-picker');
  if (root) root.title = text;
  const sel = $('model-select');
  if (sel) sel.title = text;
}

const SESSION_MODEL_KEY = 'localai_session_model';

function getSessionModelPick() {
  // null => fresh session (marker unset); string => path or ''
  if (sessionStorage.getItem(SESSION_MODEL_KEY + '_set') !== '1') return null;
  return sessionStorage.getItem(SESSION_MODEL_KEY) || '';
}

function setSessionModelPick(path) {
  sessionStorage.setItem(SESSION_MODEL_KEY + '_set', '1');
  sessionStorage.setItem(SESSION_MODEL_KEY, path || '');
}

function modelExists(path) {
  if (!path) return false;
  return (state.models || []).some((m) => m.path === path);
}

function preferredPickerPath() {
  const sessionPick = getSessionModelPick();
  if (sessionPick !== null) return sessionPick || null;
  return state.settings?.default_model || null;
}

function showModelInlineError(msg) {
  const err = $('model-load-error');
  if (err) err.textContent = msg || '';
  if (msg) setLoadUi({ phase: 'error', percent: 0, message: msg, error: msg });
}

const SETTINGS_FIELDS = [
  ['temperature', 'number', 'Temperature'],
  ['top_p', 'number', 'Top-p'],
  ['top_k', 'number', 'Top-k'],
  ['min_p', 'number', 'Min-p'],
  ['repeat_penalty', 'number', 'Repeat penalty'],
    ['presence_penalty', 'number', 'Presence penalty'],
  ['max_tokens', 'number', 'Max tokens'],
  ['context_size', 'number', 'Context size'],
  ['ubatch_size', 'number', 'Micro-batch size (-ub)'],
  ['kv_cache_type', 'kv-cache-type', 'KV cache type (-ctk / -ctv)'],
  ['spec_decode', 'spec-decode', 'Speculative decoding'],
  ['gpu_layers', 'gpu-offload', 'GPU offload'],
  ['vulkan_device', 'text', 'Vulkan device (e.g. Vulkan0, auto, none)'],
  ['threads', 'number', 'Threads'],
  ['llama_server_path', 'text', 'llama-server path'],
  ['llama_port', 'number', 'llama-server port'],
  ['models_folder', 'text', 'Models folder'],
  ['mcp_python_path', 'text', 'MCP Python interpreter (python prefers the project .venv)'],
  ['default_model', 'model-default', 'Default model (fresh session)'],
  ['ui_port', 'number', 'UI port (restart required)'],
  ['unload_on_tab_close', 'checkbox', "Unload model when all tabs close (includes adopted server on this UI's port)"],
  ['unload_grace_ms', 'number', 'Unload grace period after last tab closes (ms)'],
];

/** MCP settings: one on/off switch and the server script path. */
function renderMcpToggle(host) {
  const enabled = Boolean(state.settings?.mcp_enabled);
  host.replaceChildren();

  const row = document.createElement('div');
  row.className = 'mcp-toggle';
  row.dataset.on = enabled ? 'true' : 'false';
  const label = document.createElement('label');
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.name = 'mcp_enabled';
  input.checked = enabled;
  const text = document.createElement('span');
  text.textContent = 'MCP tools';
  label.append(input, text);
  const status = document.createElement('span');
  status.className = 'mcp-toggle-state';
  status.textContent = enabled ? 'On' : 'Off';
  input.addEventListener('change', () => {
    row.dataset.on = input.checked ? 'true' : 'false';
    status.textContent = input.checked ? 'On' : 'Off';
  });
  row.append(label, status);
  host.appendChild(row);

  const pathLab = document.createElement('label');
  pathLab.textContent = 'MCP server script path';
  const path = document.createElement('input');
  path.type = 'text';
  path.name = 'mcp_server_path';
  pathLab.htmlFor = path.id = 'setting-mcp-server';
  path.value = state.settings?.mcp_server_path || '';
  host.append(pathLab, path);
}

function openSettings() {
  const form = $('settings-form');
  form.replaceChildren();
  for (const [key, type, label] of SETTINGS_FIELDS) {
    const lab = document.createElement('label');
    lab.textContent = label;
    lab.htmlFor = 'setting-' + key;
    form.appendChild(lab);
    let input;
    if (type === 'model-default') {
      input = document.createElement('select');
      input.name = key;
      const none = document.createElement('option');
      none.value = '';
      none.textContent = 'None';
      input.appendChild(none);
      for (const m of state.models || []) {
        const opt = document.createElement('option');
        opt.value = m.path;
        opt.textContent = m.name || m.path.split(/[/\\]/).pop();
        input.appendChild(opt);
      }
      const cur = state.settings?.default_model || '';
      input.value = cur;
      if (cur && input.value !== cur) {
        const stub = document.createElement('option');
        stub.value = cur;
        stub.textContent = '(missing) ' + cur.split(/[/\\]/).pop();
        input.appendChild(stub);
        input.value = cur;
      }
    } else if (type === 'kv-cache-type' || type === 'spec-decode') {
      input = document.createElement('select');
      input.name = key;
      const options = type === 'kv-cache-type'
        ? [
            ['f16', 'F16 (fastest Vulkan decode when model fits VRAM)'],
            ['q8_0', 'Q8_0 (halves KV VRAM; fits more layers/experts on GPU)'],
          ]
        : [
            ['none', 'Off (default)'],
            ['ngram-mod', 'n-gram mod (lossless, 0 VRAM; best for repetitive/copy-heavy prompts)'],
          ];
      for (const [val, text] of options) {
        const opt = document.createElement('option');
        opt.value = val;
        opt.textContent = text;
        input.appendChild(opt);
      }
      const fallback = type === 'kv-cache-type' ? 'f16' : 'none';
      const cur = String(state.settings?.[key] || fallback);
      input.value = cur;
      if (cur && input.value !== cur) {
        const custom = document.createElement('option');
        custom.value = cur;
        custom.textContent = cur;
        input.appendChild(custom);
        input.value = cur;
      }
    } else if (type === 'gpu-offload') {
      input = document.createElement('div');
      input.className = 'gpu-offload-field';
      const mode = document.createElement('select');
      mode.id = lab.htmlFor;
      mode.name = 'gpu_layers_mode';
      const optAuto = document.createElement('option');
      optAuto.value = 'auto';
      optAuto.textContent = 'Auto (fill VRAM; whole MoE experts)';
      const optMan = document.createElement('option');
      optMan.value = 'manual';
      optMan.textContent = 'Manual (-ngl)';
      mode.append(optAuto, optMan);
      const cur = state.settings?.gpu_layers;
      const isAuto = cur == null || cur === '' || String(cur).toLowerCase() === 'auto' || Number(cur) < 0;
      mode.value = isAuto ? 'auto' : 'manual';
      const num = document.createElement('input');
      num.type = 'number';
      num.name = 'gpu_layers_manual';
      num.setAttribute('aria-label', 'Manual GPU layers');
      num.min = '0';
      num.step = '1';
      num.value = isAuto ? '99' : String(cur);
      num.disabled = isAuto;
      num.style.marginTop = '6px';
      const hint = document.createElement('div');
      hint.className = 'gpu-offload-hint';
      hint.id = 'gpu-offload-hint';
      const refreshHint = () => {
        const m = (state.models || []).find((x) => x.path === (state.settings?.selected_model || $('model-select')?.value));
        hint.textContent = describeOffloadHint(m, mode.value);
      };
      mode.onchange = () => {
        num.disabled = mode.value === 'auto';
        refreshHint();
      };
      input.append(mode, num, hint);
      refreshHint();
      form.appendChild(input);
      continue;
    } else {
      input = document.createElement('input');
      input.type = type === 'number' ? 'number' : (type === 'checkbox' ? 'checkbox' : 'text');
      if (type === 'number') input.step = 'any';
      if (type === 'checkbox') input.checked = Boolean(state.settings?.[key]);
    }
    input.name = key;
    input.id = lab.htmlFor;
    if (type !== 'checkbox' && type !== 'model-default' && type !== 'kv-cache-type' && type !== 'spec-decode') {
      input.value = state.settings?.[key] ?? '';
    }
    form.appendChild(input);
  }
  let panel = document.getElementById('mcp-panel');
  if (!panel) {
    panel = document.createElement('div');
    panel.id = 'mcp-panel';
    panel.className = 'mcp-panel';
    form.parentElement.insertBefore(panel, form.nextSibling);
  }
  panel.replaceChildren();
  renderMcpToggle(panel);
  const dbgLab = document.createElement('label');
  dbgLab.textContent = 'Show debug telemetry in header';
  const dbg = document.createElement('input');
  dbg.type = 'checkbox';
  dbg.name = 'debug_telemetry';
  dbgLab.htmlFor = dbg.id = 'setting-debug';
  dbg.checked = localStorage.getItem('localai_debug') === '1';
  dbg.onchange = () => {
    localStorage.setItem('localai_debug', dbg.checked ? '1' : '0');
    document.body.classList.toggle('debug-on', dbg.checked);
  };
  form.appendChild(dbgLab);
  form.appendChild(dbg);
  $('settings').showModal();
}

async function saveSettings() {
  const form = $('settings-form');
  if (!form.reportValidity()) return;
  const body = { ...state.settings };
  for (const [key, type] of SETTINGS_FIELDS) {
    if (type === 'gpu-offload') {
      const mode = form.elements.namedItem('gpu_layers_mode');
      const num = form.elements.namedItem('gpu_layers_manual');
      body.gpu_layers = mode && mode.value === 'manual' ? Number(num?.value || 0) : 'auto';
      continue;
    }
    const el = form.elements.namedItem(key);
    if (!el) continue;
    let v = el.type === 'checkbox' ? el.checked : el.value;
    if (type === 'number') v = Number(v);
    if (type === 'model-default') v = v || null;
    body[key] = v;
  }
  // MCP toggle lives in its own row, outside SETTINGS_FIELDS
  const mcpToggle = form.parentElement.querySelector('#mcp-panel input[name="mcp_enabled"]');
  if (mcpToggle) body.mcp_enabled = mcpToggle.checked;
  const mcpPath = form.parentElement.querySelector('#mcp-panel input[name="mcp_server_path"]');
  if (mcpPath) body.mcp_server_path = mcpPath.value;
  state.settings = await api('/api/settings', { method: 'PUT', body: JSON.stringify(body) });
  await loadModels();
  $('settings').close();
}

// ===== Neural Enhancement Pass (GPU Timed RSI Loop) =====
const enhanceUi = {
  es: null,
  status: null,
  models: [],
  historyModelKey: '',
  live: null,
  modelReady: false,
  selectedModel: null,
};

function fmtMmSs(totalSeconds) {
  const s = Math.max(0, Math.round(Number(totalSeconds) || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

function stageLabel(stage, stopping) {
  if (stopping || stage === 'stopping') return 'Stopping safely & computing final score…';
  const map = {
    idle: 'Idle',
    starting: 'Starting GPU enhancement pass…',
    running: 'Running recursive self-learning…',
    pass_start: 'Initializing enhancement pass…',
    measuring_baseline: 'Measuring Start Value baseline…',
    baseline_measured: 'Baseline measured — starting self-play…',
    generation_start: 'Starting next self-learning generation…',
    proposing_task: 'Proposing verifiable self-play task…',
    task_verified: 'Self-play task verified in sandbox…',
    task_rejected: 'Proposal rejected by sandbox — moving to next slot…',
    solving_task: 'Running baseline self-play rollouts…',
    repairing_task: 'Running execution-guided recursive repair…',
    frontier_discovered: 'Frontier task discovered — contrasting traces…',
    distilled: 'Distilling reasoning principles & helpers…',
    evaluating_gate: 'Evaluating candidate bank on monotonic gate…',
    generation_done: 'Generation evaluated against monotonic gate…',
    pass_progress: 'Advancing recursive curriculum…',
    finalizing_score: 'Finalizing Start → End quantification…',
    done: 'Enhancement pass complete',
    error: 'Enhancement pass stopped with error',
  };
  return map[stage] || `Running (${stage})…`;
}

function syncEnhancePresetHighlight(minutes) {
  const wrap = $('enhance-presets');
  if (!wrap) return;
  for (const btn of wrap.querySelectorAll('.enhance-preset')) {
    btn.setAttribute('aria-pressed', String(Number(btn.dataset.minutes) === Number(minutes)));
  }
}

function renderEnhanceMeta() {
  const grid = $('enhance-bank-meta');
  if (!grid) return;
  grid.replaceChildren();
  const st = enhanceUi.status || {};
  const modelName = enhanceUi.selectedModel
    ? (enhanceUi.selectedModel.split(/[\\/]/).pop() || enhanceUi.selectedModel)
    : (enhanceUi.modelReady ? 'Loaded' : 'Not loaded');
  const items = [
    ['GPU Model', modelName],
    ['Generation', `Gen ${Number(st.generation || 0)}`],
    ['Learned Bank', `${Number(st.active_principles || 0)} rules · ${Number(st.active_primitives || 0)} helpers`],
  ];
  for (const [k, v] of items) {
    const pill = document.createElement('div');
    pill.className = 'enhance-meta-pill';
    const ke = document.createElement('div');
    ke.className = 'k';
    ke.textContent = k;
    const ve = document.createElement('div');
    ve.className = 'v';
    ve.textContent = v;
    ve.title = v;
    pill.append(ke, ve);
    grid.appendChild(pill);
  }
}

function renderEnhanceReport(report) {
  const box = $('enhance-result-box');
  if (!box) return;
  if (!report) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const startVal = Number(report.start_value || 0);
  const endVal = Number(report.end_value || 0);
  const delta = Number(report.delta != null ? report.delta : (endVal - startVal));
  const total = Number(report.eval_total || 0);

  $('enhance-result-title').textContent =
    report.stop_reason === 'stopped'
      ? `Pass Stopped Safely (${fmtMmSs(report.elapsed_seconds)}) — Quantified Improvement`
      : `Pass Completed (${fmtMmSs(report.elapsed_seconds)}) — Quantified Improvement`;

  $('enhance-start-val').textContent = `${startVal.toFixed(1)}%`;
  $('enhance-start-sub').textContent = total ? `${report.start_passed}/${total} verified` : 'No verified tasks';

  $('enhance-end-val').textContent = `${endVal.toFixed(1)}%`;
  $('enhance-end-sub').textContent = total ? `${report.end_passed}/${total} verified` : 'No verified tasks';

  const deltaEl = $('enhance-delta-val');
  const sign = delta > 0 ? '+' : '';
  deltaEl.textContent = `${sign}${delta.toFixed(1)}%`;
  deltaEl.classList.toggle('is-positive', delta > 0);
  $('enhance-delta-sub').textContent = `Gen ${report.start_generation} → Gen ${report.end_generation}`;

  const parts = [
    `Promoted ${report.generations_promoted}/${report.generations_attempted} gen(s)`,
    `Principles: ${report.principles_before} → ${report.principles_after}`,
    `Helpers: ${report.primitives_before} → ${report.primitives_after}`,
  ];
  if (Number(report.tasks_proposed || 0) > 0) {
    parts.push(`Tasks: ${report.tasks_verified || 0}/${report.tasks_proposed} verified`);
  }
  if (report.start_mean_tokens > 0) {
    const tSign = report.token_delta_pct > 0 ? '+' : '';
    parts.push(`Tokens/task: ${Math.round(report.start_mean_tokens)} → ${Math.round(report.end_mean_tokens)} (${tSign}${report.token_delta_pct}%)`);
  }
  if (Number(report.tasks_verified || 0) === 0 && report.last_rejection_reason) {
    parts.push(`Last rejection: ${report.last_rejection_reason}`);
  }
  $('enhance-result-details').textContent = parts.join('  ·  ');
}

function fmtPassTimestamp(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso).slice(0, 16);
  try {
    return d.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
  } catch {
    return d.toISOString().slice(0, 16).replace('T', ' ');
  }
}

function renderEnhanceHistoryChart(passes) {
  const host = $('enhance-history-chart');
  if (!host) return;
  host.replaceChildren();
  if (!passes || !passes.length) {
    host.hidden = true;
    return;
  }
  host.hidden = false;
  const ns = 'http://www.w3.org/2000/svg';
  const W = 460;
  const H = 76;
  const padL = 30;
  const padR = 14;
  const padT = 10;
  const padB = 14;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const yFor = (val) => padT + plotH * (1 - Math.max(0, Math.min(100, Number(val) || 0)) / 100);

  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Model enhancement pass score progression');

  for (const tick of [0, 50, 100]) {
    const y = yFor(tick);
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('x1', String(padL));
    line.setAttribute('x2', String(W - padR));
    line.setAttribute('y1', String(y));
    line.setAttribute('y2', String(y));
    line.setAttribute('stroke', 'rgba(28, 71, 60, 0.12)');
    line.setAttribute('stroke-width', '1');
    svg.appendChild(line);

    const lbl = document.createElementNS(ns, 'text');
    lbl.setAttribute('x', String(padL - 4));
    lbl.setAttribute('y', String(y + 3));
    lbl.setAttribute('text-anchor', 'end');
    lbl.setAttribute('font-size', '9');
    lbl.setAttribute('fill', '#546963');
    lbl.textContent = `${tick}%`;
    svg.appendChild(lbl);
  }

  const n = passes.length;
  const xFor = (idx) => (n === 1 ? padL + plotW * 0.5 : padL + (plotW * idx) / (n - 1));

  // Connect end_value trajectory across passes
  if (n > 1) {
    const pts = passes.map((p, i) => `${xFor(i).toFixed(1)},${yFor(p.end_value).toFixed(1)}`).join(' ');
    const poly = document.createElementNS(ns, 'polyline');
    poly.setAttribute('points', pts);
    poly.setAttribute('fill', 'none');
    poly.setAttribute('stroke', '#126453');
    poly.setAttribute('stroke-width', '2');
    poly.setAttribute('stroke-linecap', 'round');
    poly.setAttribute('stroke-linejoin', 'round');
    svg.appendChild(poly);
  }

  passes.forEach((p, i) => {
    const x = xFor(i);
    const ys = yFor(p.start_value);
    const ye = yFor(p.end_value);

    // Vertical improvement segment from start_value to end_value
    const seg = document.createElementNS(ns, 'line');
    seg.setAttribute('x1', x.toFixed(1));
    seg.setAttribute('x2', x.toFixed(1));
    seg.setAttribute('y1', ys.toFixed(1));
    seg.setAttribute('y2', ye.toFixed(1));
    seg.setAttribute('stroke', '#538b7b');
    seg.setAttribute('stroke-width', '2');
    seg.setAttribute('stroke-dasharray', '2 2');
    svg.appendChild(seg);

    const cStart = document.createElementNS(ns, 'circle');
    cStart.setAttribute('cx', x.toFixed(1));
    cStart.setAttribute('cy', ys.toFixed(1));
    cStart.setAttribute('r', '3');
    cStart.setAttribute('fill', '#fff');
    cStart.setAttribute('stroke', '#538b7b');
    cStart.setAttribute('stroke-width', '1.5');
    svg.appendChild(cStart);

    const cEnd = document.createElementNS(ns, 'circle');
    cEnd.setAttribute('cx', x.toFixed(1));
    cEnd.setAttribute('cy', ye.toFixed(1));
    cEnd.setAttribute('r', '3.6');
    cEnd.setAttribute('fill', '#126453');
    svg.appendChild(cEnd);
  });

  host.appendChild(svg);
}

function renderEnhanceHistory() {
  const select = $('enhance-history-model');
  const list = $('enhance-history-list');
  const countEl = $('enhance-history-count');
  if (!select || !list) return;

  const activeKey = enhanceUi.status?.model_key || 'default';
  const byKey = new Map();
  if (enhanceUi.status && enhanceUi.status.model_key) {
    byKey.set(enhanceUi.status.model_key, enhanceUi.status);
  }
  for (const m of (enhanceUi.models || [])) {
    if (m && m.model_key && !byKey.has(m.model_key)) {
      byKey.set(m.model_key, m);
    } else if (m && m.model_key && m.model_key === enhanceUi.status?.model_key) {
      byKey.set(m.model_key, enhanceUi.status);
    }
  }
  if (!enhanceUi.historyModelKey || !byKey.has(enhanceUi.historyModelKey)) {
    enhanceUi.historyModelKey = activeKey;
  }

  select.replaceChildren();
  const keys = [...byKey.keys()];
  keys.sort((a, b) => (a === activeKey ? -1 : b === activeKey ? 1 : a.localeCompare(b)));
  for (const key of keys) {
    const m = byKey.get(key);
    const cnt = Number(m?.pass_count ?? (m?.pass_history?.length || 0));
    const opt = document.createElement('option');
    opt.value = key;
    const suffix = key === activeKey ? ' (active)' : '';
    opt.textContent = `${key}${suffix} · ${cnt} pass${cnt === 1 ? '' : 'es'}`;
    if (key === enhanceUi.historyModelKey) opt.selected = true;
    select.appendChild(opt);
  }
  select.disabled = keys.length <= 1;

  const currentBank = byKey.get(enhanceUi.historyModelKey) || enhanceUi.status || {};
  const passes = Array.isArray(currentBank.pass_history) ? currentBank.pass_history : [];
  if (countEl) {
    const best = currentBank.best_end_value;
    countEl.textContent = passes.length
      ? `(${passes.length} run${passes.length === 1 ? '' : 's'}${best != null ? ` · best ${Number(best).toFixed(1)}%` : ''})`
      : '(0 runs)';
  }

  renderEnhanceHistoryChart(passes);

  list.replaceChildren();
  if (!passes.length) {
    const empty = document.createElement('div');
    empty.className = 'enhance-history-empty';
    empty.textContent = 'No enhancement passes recorded for this model yet.';
    list.appendChild(empty);
    return;
  }

  for (let i = passes.length - 1; i >= 0; i--) {
    const p = passes[i];
    const row = document.createElement('div');
    row.className = 'enhance-history-row';

    const top = document.createElement('div');
    top.className = 'enhance-history-row-top';

    const when = document.createElement('span');
    when.className = 'enhance-history-row-when';
    const stopTag = p.stop_reason === 'stopped' ? 'Stopped safely' : 'Completed';
    when.textContent = `#${i + 1} · ${fmtPassTimestamp(p.finished_at || p.started_at)} · ${fmtMmSs(p.elapsed_seconds)} · ${stopTag}`;

    const scores = document.createElement('span');
    scores.className = 'enhance-history-row-scores';
    const sv = Number(p.start_value || 0).toFixed(1);
    const ev = Number(p.end_value || 0).toFixed(1);
    const d = Number(p.delta != null ? p.delta : (Number(p.end_value || 0) - Number(p.start_value || 0)));
    const scoreText = document.createTextNode(`${sv}% → ${ev}%`);
    const badge = document.createElement('span');
    badge.className = 'enhance-history-delta' + (d > 0 ? ' is-positive' : '');
    badge.textContent = `${d > 0 ? '+' : ''}${d.toFixed(1)}%`;
    scores.append(scoreText, badge);

    top.append(when, scores);

    const sub = document.createElement('div');
    sub.className = 'enhance-history-row-sub';
    const subParts = [
      `Gen ${p.start_generation}→${p.end_generation}`,
      `${p.generations_promoted}/${p.generations_attempted} promoted`,
      `Rules ${p.principles_before}→${p.principles_after}`,
      `Helpers ${p.primitives_before}→${p.primitives_after}`,
    ];
    if (Number(p.eval_total || 0) > 0) {
      subParts.push(`${p.start_passed}/${p.eval_total}→${p.end_passed}/${p.eval_total} verified`);
    }
    if (Number(p.start_mean_tokens || 0) > 0) {
      const ts = Number(p.token_delta_pct || 0) > 0 ? '+' : '';
      subParts.push(`Tok ${Math.round(p.start_mean_tokens)}→${Math.round(p.end_mean_tokens)} (${ts}${p.token_delta_pct}%)`);
    }
    sub.textContent = subParts.join(' · ');

    row.append(top, sub);
    list.appendChild(row);
  }
}

function renderEnhanceLive() {
  const live = enhanceUi.live;
  const running = Boolean(live && live.running);
  const stopping = Boolean(live && live.stopping);
  const dot = $('enhance-live-dot');
  if (dot) dot.hidden = !running;

  const progBox = $('enhance-progress-box');
  const startBtn = $('btn-enhance-start');
  const stopBtn = $('btn-enhance-stop');
  const minInput = $('enhance-minutes');
  const tpgInput = $('enhance-tasks-per-gen');
  const presets = $('enhance-presets');

  if (minInput) minInput.disabled = running;
  if (tpgInput) tpgInput.disabled = running;
  if (presets) {
    for (const b of presets.querySelectorAll('button')) b.disabled = running;
  }

  if (startBtn) {
    startBtn.hidden = running;
    startBtn.disabled = running || !enhanceUi.modelReady;
  }
  if (stopBtn) {
    stopBtn.hidden = !running;
    stopBtn.disabled = stopping;
    stopBtn.textContent = stopping ? 'Stopping safely…' : 'Stop Safely';
  }

  if (progBox) {
    progBox.hidden = !running;
    if (running) {
      $('enhance-stage').textContent = stageLabel(live.stage, stopping);
      const dur = Math.max(1, Number(live.durationSeconds || 1));
      const elapsed = Math.min(dur, Number(live.elapsedSeconds || 0));
      const rem = Math.max(0, Number(live.remainingSeconds != null ? live.remainingSeconds : (dur - elapsed)));
      $('enhance-timer').textContent = `${fmtMmSs(rem)} left`;
      const pct = Math.max(3, Math.min(100, Math.round((elapsed / dur) * 100)));
      $('enhance-prog-bar').style.width = `${pct}%`;

      const meta = [
        `Elapsed ${fmtMmSs(elapsed)} / ${fmtMmSs(dur)}`,
        `Gen ${live.generation || 0} (${live.generationsPromoted || 0}/${live.generationsAttempted || 0} promoted)`,
        `Tasks: ${live.tasksVerified || 0}/${live.tasksProposed || 0} verified` + (live.tasksRejected ? ` (${live.tasksRejected} rejected)` : ''),
        `Frontier: ${live.frontierFound || 0}`,
      ];
      if (live.startValue != null) {
        meta.push(`Start Value: ${Number(live.startValue).toFixed(1)}%`);
      }
      if (live.lastNote) {
        meta.push(live.lastNote);
      }
      $('enhance-live-meta').textContent = meta.join('  ·  ');
    }
  }

  const errEl = $('enhance-error');
  if (errEl) {
    if (live && live.error) {
      errEl.textContent = live.error;
    } else if (!enhanceUi.modelReady && !running) {
      errEl.textContent = 'Load a local GPU model first to run a Neural Enhancement Pass.';
    } else {
      errEl.textContent = '';
    }
  }

  const report = (live && live.report && (!live.modelId || !enhanceUi.selectedModel || live.modelId === enhanceUi.selectedModel))
    ? live.report
    : ((enhanceUi.status && enhanceUi.status.last_pass) || null);
  renderEnhanceReport(report);
  renderEnhanceMeta();
  renderEnhanceHistory();
}

function connectEnhanceStream() {
  if (enhanceUi.es) return;
  const es = new EventSource('/api/v1/rsl/enhance/stream');
  enhanceUi.es = es;
  es.onmessage = (msg) => {
    let ev;
    try { ev = JSON.parse(msg.data); } catch { return; }
    if (ev.live) enhanceUi.live = ev.live;
    if (ev.status) enhanceUi.status = ev.status;
    if (Array.isArray(ev.models)) enhanceUi.models = ev.models;
    if (ev.type === 'rsl_done' && ev.report) {
      if (!enhanceUi.live) enhanceUi.live = {};
      enhanceUi.live.running = false;
      enhanceUi.live.stopping = false;
      enhanceUi.live.report = ev.report;
      if (enhanceUi.status) enhanceUi.status.last_pass = ev.report;
      if (enhanceUi.status?.model_key) enhanceUi.historyModelKey = enhanceUi.status.model_key;
    }
    renderEnhanceLive();
    if (ev.type === 'rsl_done' && !$('enhance-dialog')?.open) {
      disconnectEnhanceStream();
    }
  };
  es.onerror = () => {
    if (!enhanceUi.live?.running) disconnectEnhanceStream();
  };
}

function disconnectEnhanceStream() {
  if (enhanceUi.es) {
    try { enhanceUi.es.close(); } catch { /* */ }
    enhanceUi.es = null;
  }
}

async function refreshEnhanceStatus() {
  try {
    const data = await api('/api/v1/rsl/status');
    enhanceUi.status = data.status || null;
    enhanceUi.models = Array.isArray(data.models) ? data.models : [];
    enhanceUi.historyModelKey = enhanceUi.status?.model_key || '';
    enhanceUi.live = data.live_pass || null;
    enhanceUi.modelReady = Boolean(data.model_ready);
    enhanceUi.selectedModel = data.selected_model || null;
  } catch (err) {
    const errEl = $('enhance-error');
    if (errEl) errEl.textContent = err.message || 'Could not load enhancement status';
  }
  renderEnhanceLive();
}

async function openEnhanceDialog() {
  $('enhance-error').textContent = '';
  $('enhance-dialog').showModal();
  await refreshEnhanceStatus();
  connectEnhanceStream();
}

function closeEnhanceDialog() {
  $('enhance-dialog').close();
  if (!enhanceUi.live?.running) {
    disconnectEnhanceStream();
  }
}

async function startEnhancePass() {
  const errEl = $('enhance-error');
  errEl.textContent = '';
  const mins = Math.max(1, Math.min(240, Number($('enhance-minutes').value) || 5));
  const tasksPerGen = Math.max(1, Math.min(12, Number($('enhance-tasks-per-gen').value) || 3));
  $('btn-enhance-start').disabled = true;
  try {
    connectEnhanceStream();
    const res = await api('/api/v1/rsl/enhance/start', {
      method: 'POST',
      body: JSON.stringify({
        duration_seconds: mins * 60,
        tasks_per_gen: tasksPerGen,
      }),
    });
    if (res.live) enhanceUi.live = res.live;
    renderEnhanceLive();
  } catch (err) {
    errEl.textContent = err.message || 'Failed to start enhancement pass';
    $('btn-enhance-start').disabled = false;
  }
}

async function stopEnhancePass() {
  const errEl = $('enhance-error');
  errEl.textContent = '';
  $('btn-enhance-stop').disabled = true;
  $('btn-enhance-stop').textContent = 'Stopping safely…';
  try {
    const res = await api('/api/v1/rsl/enhance/stop', { method: 'POST', body: '{}' });
    if (res.live) enhanceUi.live = res.live;
    renderEnhanceLive();
  } catch (err) {
    errEl.textContent = err.message || 'Failed to stop enhancement pass';
    $('btn-enhance-stop').disabled = false;
  }
}

// ===== Dedicated NEXUS Neural Engine Workspace =====
const nexusUi = {
  active: false,
  busy: false,
  status: null,
  compiled: { facts: [], edges: [], macros: [] },
  tab: 'facts',
  turns: [],
  prevTitle: 'LocalAI',
};

function setNexusActionMsg(text, isError = false) {
  const el = $('nexus-action-msg');
  if (!el) return;
  el.textContent = text || '';
  el.classList.toggle('is-error', Boolean(isError));
}

function renderNexusCards() {
  const host = $('nexus-cards');
  if (!host) return;
  host.replaceChildren();
  const st = nexusUi.status;
  const plan = st?.gp104_vram_plan || {};
  const loras = st?.micro_loras || {};
  const coreModel = st?.tiny_core_linked
    ? ((st.tiny_core_model || 'Loaded').split(/[\\/]/).pop() || 'Loaded')
    : 'Standalone core';

  const cards = [
    [
      'Engine Core',
      st ? `Online · :${st.port || 8091}` : 'Starting…',
      st ? `${coreModel} · ${st.encoder_backend || 'onnx'} (${st.encoder_dim || 384}d)` : 'Connecting to NEXUS…',
    ],
    [
      'Compiled Memory',
      st ? `${st.facts || 0} facts · ${st.action_edges || 0} paths` : '—',
      st ? `${st.macros || 0} macros · ${st.verbatim_entries || 0} exact · ${Math.round(st.bytes_per_item || 0)} B/item` : '',
    ],
    [
      'Muscle Memory',
      st ? `${loras.clusters || 0} LoRA cluster${(loras.clusters || 0) === 1 ? '' : 's'}` : '—',
      st ? `${((loras.total_adapter_bytes || 0) / 1024).toFixed(1)} KB · M_t ${st.fast_memory_writes || 0}w · Ep ${st.epistemic_net_updates || 0}u` : '',
    ],
    [
      'GP104 8 GiB Plan',
      plan.engine_total_mib ? `${Math.round(plan.engine_total_mib)} MiB` : '—',
      plan.headroom_mib ? `${Math.round(plan.headroom_mib)} MiB free · ~${Math.round(plan.est_parallel_tok_per_s || 0)} tok/s eff` : '',
    ],
  ];

  for (const [k, v, sub] of cards) {
    const card = document.createElement('div');
    card.className = 'nexus-card';
    const ke = document.createElement('div');
    ke.className = 'nexus-card-k';
    ke.textContent = k;
    const ve = document.createElement('div');
    ve.className = 'nexus-card-v';
    ve.textContent = v;
    ve.title = v;
    const se = document.createElement('div');
    se.className = 'nexus-card-sub';
    se.textContent = sub;
    se.title = sub;
    card.append(ke, ve, se);
    host.appendChild(card);
  }
}

function renderNexusInspector() {
  const counts = $('nexus-inspector-counts');
  const body = $('nexus-inspector-body');
  if (!body) return;
  const { facts = [], edges = [], macros = [] } = nexusUi.compiled || {};
  if (counts) counts.textContent = `${facts.length} facts · ${edges.length} paths · ${macros.length} macros`;

  for (const btn of document.querySelectorAll('.nexus-tab')) {
    btn.setAttribute('aria-selected', String(btn.dataset.tab === nexusUi.tab));
  }

  body.replaceChildren();
  const rows = nexusUi.tab === 'facts' ? facts : (nexusUi.tab === 'edges' ? edges : macros);
  if (!rows.length) {
    const empty = document.createElement('div');
    empty.className = 'nexus-item-row';
    empty.textContent = 'No compiled items yet — ask NEXUS a question to trigger cold research & compilation.';
    body.appendChild(empty);
    return;
  }

  for (const item of [...rows].reverse()) {
    const row = document.createElement('div');
    row.className = 'nexus-item-row';
    if (nexusUi.tab === 'facts') {
      const code = document.createElement('code');
      code.textContent = `[${item.topic}] `;
      row.append(code, document.createTextNode(`${item.subject} ${item.relation} ${item.object}`));
    } else if (nexusUi.tab === 'edges') {
      const code = document.createElement('code');
      code.textContent = `[${item.intent_type} → ${item.target_kind}] `;
      row.append(code, document.createTextNode(`${item.topic}: ${item.trigger_pattern} (${Math.round(item.est_latency_ms || 0)} ms · ${item.wins || 0}/${item.uses || 0} wins)`));
    } else {
      const code = document.createElement('code');
      code.textContent = `def ${item.name}(${(item.arg_names || []).join(', ')}) `;
      row.append(code, document.createTextNode(`— ${item.description} (${item.wins || 0}/${item.uses || 0} wins)`));
    }
    body.appendChild(row);
  }
}

function renderNexusFeed() {
  const feed = $('nexus-feed');
  if (!feed) return;
  feed.replaceChildren();

  if (!nexusUi.turns.length) {
    const box = document.createElement('div');
    box.className = 'nexus-empty';
    const t = document.createElement('div');
    t.className = 'nexus-empty-title';
    t.textContent = 'Ask NEXUS about anything in your workspace';
    const s = document.createElement('div');
    s.className = 'nexus-empty-sub';
    s.textContent = 'First-time topics trigger autonomous research + multi-path compilation. Follow-up questions & different angles execute directly from compiled memory in ~1 ms.';
    const chips = document.createElement('div');
    chips.className = 'nexus-sample-chips';
    for (const sample of [
      'What does path_solver do?',
      'Explain twil_rsl',
      'What does fast_memory do?',
      'Explain gp104',
    ]) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'nexus-sample-chip';
      b.textContent = sample;
      b.onclick = () => {
        $('nexus-input').value = sample;
        sendNexusQuery();
      };
      chips.appendChild(b);
    }
    box.append(t, s, chips);
    feed.appendChild(box);
    return;
  }

  for (const turn of nexusUi.turns) {
    const u = document.createElement('div');
    u.className = 'nexus-msg-user';
    u.textContent = turn.query;
    feed.appendChild(u);

    const card = document.createElement('div');
    card.className = 'nexus-msg-engine';

    const meta = turn.meta || {};
    const bar = document.createElement('div');
    bar.className = 'nexus-meta-bar';

    const addPill = (txt, cls = '') => {
      const sp = document.createElement('span');
      sp.className = 'nexus-pill' + (cls ? ' ' + cls : '');
      sp.textContent = txt;
      bar.appendChild(sp);
    };

    if (turn.pending) {
      addPill('Thinking / researching…');
    } else if (turn.error) {
      addPill('Error', 'is-cold');
    } else {
      addPill(meta.was_cold ? 'COLD RESEARCH + COMPILED' : 'WARM COMPILED', meta.was_cold ? 'is-cold' : 'is-warm');
      if (meta.route) addPill(meta.route);
      if (meta.recall_ms != null) addPill(`${Number(meta.recall_ms).toFixed(2)} ms recall`);
      if (meta.total_ms != null) addPill(`${Number(meta.total_ms).toFixed(1)} ms total`);
      if (meta.macro_used) addPill(`macro: ${meta.macro_used} (0 tok)`, 'is-warm');
      if (meta.micro_lora_cluster) addPill(`LoRA: ${meta.micro_lora_cluster}`, 'is-warm');
      if (meta.parallel_decode?.speedup_vs_ar) addPill(`FSM ${meta.parallel_decode.speedup_vs_ar}x`, 'is-warm');
      if (Array.isArray(meta.research_files) && meta.research_files.length) {
        addPill(`researched: ${meta.research_files.join(', ')}`);
      }
    }

    const body = document.createElement('div');
    body.className = 'nexus-msg-body';
    if (turn.pending) {
      body.textContent = 'Checking compiled memory and optimal execution path…';
    } else if (turn.error) {
      body.textContent = turn.error;
    } else if (typeof Markdown !== 'undefined' && typeof Markdown.render === 'function') {
      Markdown.render(body, turn.answer || '');
    } else {
      body.textContent = turn.answer || '';
    }

    card.append(bar, body);
    feed.appendChild(card);
  }
  feed.scrollTop = feed.scrollHeight;
}

async function refreshNexusState() {
  try {
    const [st, comp] = await Promise.all([
      api('/api/v1/nexus/status'),
      api('/api/v1/nexus/compiled'),
    ]);
    nexusUi.status = st;
    nexusUi.compiled = {
      facts: comp.facts || [],
      edges: comp.edges || [],
      macros: comp.macros || [],
    };
    const dot = $('nexus-live-dot');
    if (dot) dot.hidden = false;
    setNexusActionMsg('');
  } catch (err) {
    setNexusActionMsg(err.message || 'Could not reach NEXUS Engine', true);
  }
  renderNexusCards();
  renderNexusInspector();
}

function setNexusMode(active) {
  const on = Boolean(active);
  if (on && !nexusUi.active) {
    nexusUi.prevTitle = $('chat-title')?.textContent || 'LocalAI';
  }
  nexusUi.active = on;
  document.body.classList.toggle('mode-nexus', on);
  $('nexus-view')?.classList.toggle('hidden', !on);
  $('btn-nexus')?.classList.toggle('is-active', on);
  if (on) {
    $('chat-title').textContent = 'NEXUS Neural Engine';
    renderNexusCards();
    renderNexusFeed();
    renderNexusInspector();
    refreshNexusState();
    requestAnimationFrame(() => $('nexus-input')?.focus());
  } else {
    $('chat-title').textContent = nexusUi.prevTitle || 'LocalAI';
  }
}

async function sendNexusQuery() {
  const input = $('nexus-input');
  const query = (input?.value || '').trim();
  if (!query || nexusUi.busy) return;
  input.value = '';
  nexusUi.busy = true;
  $('btn-nexus-send').disabled = true;
  setNexusActionMsg('');

  const turn = { query, pending: true, answer: '', meta: {}, error: null };
  nexusUi.turns.push(turn);
  renderNexusFeed();

  try {
    const res = await api('/api/v1/nexus/ask', {
      method: 'POST',
      body: JSON.stringify({ query }),
    });
    turn.pending = false;
    turn.answer = res.answer || '';
    turn.meta = res.nexus_meta || {};
    if (res.status) {
      nexusUi.status = { ...(nexusUi.status || {}), ...res.status };
    }
    renderNexusFeed();
    renderNexusCards();
    const comp = await api('/api/v1/nexus/compiled');
    nexusUi.compiled = { facts: comp.facts || [], edges: comp.edges || [], macros: comp.macros || [] };
    renderNexusInspector();
  } catch (err) {
    turn.pending = false;
    turn.error = err.message || 'NEXUS query failed';
    renderNexusFeed();
  } finally {
    nexusUi.busy = false;
    $('btn-nexus-send').disabled = false;
    input?.focus();
  }
}

async function runNexusConsolidate() {
  $('btn-nexus-consolidate').disabled = true;
  setNexusActionMsg('Consolidating hot clusters into rank-8 Micro-LoRA adapters…');
  try {
    const res = await api('/api/v1/nexus/consolidate', { method: 'POST', body: JSON.stringify({ rank: 8 }) });
    if (res.status) nexusUi.status = { ...(nexusUi.status || {}), ...res.status };
    const n = (res.consolidated || []).length;
    const kb = (((res.bank_stats || {}).total_adapter_bytes || 0) / 1024).toFixed(1);
    setNexusActionMsg(`Consolidated ${n} Micro-LoRA cluster${n === 1 ? '' : 's'} (${kb} KB total).`);
    renderNexusCards();
  } catch (err) {
    setNexusActionMsg(err.message || 'Consolidation failed', true);
  } finally {
    $('btn-nexus-consolidate').disabled = false;
  }
}

async function runNexusExportGp104() {
  $('btn-nexus-export').disabled = true;
  setNexusActionMsg('Exporting 32-byte aligned NXGP GP104 pack…');
  try {
    const res = await api('/api/v1/nexus/export-gp104', { method: 'POST', body: '{}' });
    const kb = ((res.bytes || 0) / 1024).toFixed(1);
    setNexusActionMsg(`Exported GP104 pack (${kb} KB, 32B-aligned) → ${res.path}`);
  } catch (err) {
    setNexusActionMsg(err.message || 'GP104 export failed', true);
  } finally {
    $('btn-nexus-export').disabled = false;
  }
}

async function runNexusResetMemory() {
  if (!confirm('Clear all NEXUS compiled facts, action paths, macros, and fast weights?')) return;
  $('btn-nexus-reset').disabled = true;
  try {
    const res = await api('/api/v1/nexus/reset', { method: 'POST', body: '{}' });
    if (res.status) nexusUi.status = { ...(nexusUi.status || {}), ...res.status };
    nexusUi.compiled = { facts: [], edges: [], macros: [] };
    renderNexusCards();
    renderNexusInspector();
    setNexusActionMsg('Compiled memory cleared.');
  } catch (err) {
    setNexusActionMsg(err.message || 'Reset failed', true);
  } finally {
    $('btn-nexus-reset').disabled = false;
  }
}

async function loadModels(preloadedData = null) {
  const folder = state.settings?.models_folder;
  const data = preloadedData || await api('/api/models' + (folder ? `?folder=${encodeURIComponent(folder)}` : ''));
  state.models = data.models || [];
  const sel = $('model-select');
  sel.replaceChildren();
  const placeholder = new Option(state.models.length ? 'Select model' : 'No models found', '');
  placeholder.disabled = true;
  sel.appendChild(placeholder);
  sel.disabled = !state.models.length;
  const prefer = preferredPickerPath();
  for (const m of state.models) {
    const opt = document.createElement('option');
    opt.value = m.path;
    const label = parseModelLabel(m.name || m.path);
    opt.textContent = modelOptionLabel(m);
    opt.dataset.quant = label.quant || '';
    opt.dataset.file = label.file || '';
    if (prefer && prefer === m.path) opt.selected = true;
    sel.appendChild(opt);
  }
  sel.value = prefer && modelExists(prefer) ? prefer : '';
  updateModelQuantTag(sel.value);
}

async function refreshLlamaStatus() {
  try {
    const st = await api('/api/llama/status');
    state.vision = Boolean(st.vision);
    const name = st.modelPath ? st.modelPath.split(/[/\\]/).pop() : 'none';
    const hasActiveLocalLoad = Boolean(state.loadAbort && !state.loadAbort.signal.aborted);
    const wasLoading = modelGate.loading;
    modelGate.syncFromStatus(st, { hasActiveLocalLoad });
    syncModelGateState();
    $('model-status').textContent = st.probe?.ok
      ? `Model: ${name} · :${st.port}${st.adopted ? ' (adopted)' : ''}${st.vision ? ' · vision' : ''}${st.phase && st.phase !== 'ready' ? ' · ' + st.phase : ''}`
      : (state.modelLoading ? `Model: loading ${name}` : 'Model: not running');
    if (st.probe?.ok && (st.phase === 'ready' || !st.starting) && (!hasActiveLocalLoad || state.modelReady)) {
      if (wasLoading && !hasActiveLocalLoad) {
        setLoadUi({ phase: 'ready', percent: 100, message: '', error: '' });
      }
      setModelStatusDot('ready', 'Model status: ready');
      if (modelExists(st.modelPath)) $('model-select').value = st.modelPath;
      updateModelQuantTag(st.modelPath || $('model-select')?.value);
      const errEl = $('model-load-error');
      const warnText = st.runtime?.warning || '';
      if (errEl && warnText) {
        errEl.textContent = warnText;
      }
      updateModelPickerTooltip({
        file: name,
        port: st.port,
        health: 'OK',
        phase: st.phase || 'Ready',
        percent: 100,
        adopted: !!st.adopted,
        runtime: st.runtime,
      });
    } else if (!hasActiveLocalLoad && state.modelLoading) {
      setLoadUi({
        phase: modelGate.phase,
        percent: modelGate.percent,
        message: modelGate.message,
        error: '',
      });
    } else if (!state.modelReady && !hasActiveLocalLoad) {
      if (modelGate.phase === 'error') {
        setModelStatusDot('error', 'Model status: error' + (modelGate.error ? ' — ' + modelGate.error : ''));
      } else {
        setModelStatusDot('idle', 'Model status: idle');
      }
      updateModelPickerTooltip({ file: name !== 'none' ? name : undefined, port: st.port, phase: st.phase || 'idle', runtime: st.runtime });
    }
  } catch {
    $('model-status').textContent = 'Model: unreachable';
    if (!(state.loadAbort && !state.loadAbort.signal.aborted)) {
      setModelStatusDot('error', 'Model status: unreachable');
      updateModelPickerTooltip({ health: 'unreachable', phase: 'error' });
    }
  }
}

function canSendNow() {
  if (state.startingChatId || !modelGate.canSend()) return false;
  return !state.streaming || state.waitingForModel ||
    (state.settings?.mcp_enabled && state.activeId === state.streamChatId);
}

function setSendEnabled(on) {
  const btn = $('btn-send');
  btn.disabled = !on;
  btn.classList.toggle('disabled', !on);
}

function syncSendEnabled() {
  const on = canSendNow();
  setSendEnabled(on);
  const btn = $('btn-send');
  if (btn) {
    const waiting = !modelGate.ready && modelGate.loading;
    const label = !modelGate.canSend() ? 'Select a model to send messages'
      : !on ? 'Wait for the current response'
      : waiting ? 'Send (will run once model finishes loading)' : 'Send';
    btn.title = label;
    btn.setAttribute('aria-label', label);
  }
}

function syncModelGateState() {
  state.modelReady = modelGate.ready;
  state.modelLoading = modelGate.loading;
  state.loadToken = modelGate.loadToken;
  syncSendEnabled();
}

/** Thinking level control under the composer: low 512 / medium 1024 / high 2048 / ultra unlimited. */
function initThinkingLevel() {
  const cfg = thinkingConfig();
  const saved = localStorage.getItem(THINKING_LEVEL_KEY);
  state.thinkingLevel = saved && cfg.levels[saved] != null ? saved : cfg.default_level;
  renderThinkingLevels();
}

function renderThinkingLevels() {
  const host = $('think-levels');
  if (!host) return;
  const cfg = thinkingConfig();
  const levels = cfg.levels;
  host.replaceChildren();
  const label = document.createElement('span');
  label.className = 'think-levels-label';
  label.textContent = 'Thinking';
  host.appendChild(label);
  for (const level of THINKING_LEVEL_ORDER) {
    if (levels[level] == null) continue;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'think-level';
    btn.dataset.level = level;
    btn.textContent = level[0].toUpperCase() + level.slice(1);
    btn.title = levels[level] === -1 ? `${btn.textContent} thinking · unlimited tokens` : `${btn.textContent} thinking · ${levels[level]} tokens`;
    btn.setAttribute('aria-pressed', level === state.thinkingLevel ? 'true' : 'false');
    host.appendChild(btn);
  }
}

function setThinkingLevel(level) {
  const cfg = thinkingConfig();
  if (cfg.levels[level] == null) return;
  state.thinkingLevel = level;
  try { localStorage.setItem(THINKING_LEVEL_KEY, level); } catch { /* */ }
  renderThinkingLevels();
}

/** Brief colour-matched particle burst from the Ultra thinking button (no layout impact). */
function playUltraSpark(fromEl) {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const btn = fromEl || document.querySelector('#think-levels button[data-level="ultra"]');
  if (!btn) return;
  const rect = btn.getBoundingClientRect();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  const w = rect.width;
  const h = rect.height;
  const r = h / 2;
  const halfStraight = Math.max(0, (w - h) / 2);
  const layer = document.createElement('div');
  layer.className = 'ultra-spark-layer';
  layer.setAttribute('aria-hidden', 'true');
  layer.style.left = cx + 'px';
  layer.style.top = cy + 'px';
  const color = getComputedStyle(btn).backgroundColor || 'var(--think-ultra)';
  const count = 11;
  for (let i = 0; i < count; i++) {
    const spark = document.createElement('span');
    spark.className = 'ultra-spark';
    const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.35;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    // Stadium/pill edge: segment support + radius along outward normal
    const supportX = cos === 0 ? 0 : Math.sign(cos) * halfStraight;
    const ox = supportX + r * cos;
    const oy = r * sin;
    const dist = 14 + Math.random() * 22;
    const ex = ox + cos * dist;
    const ey = oy + sin * dist;
    spark.style.setProperty('--ox', ox.toFixed(1) + 'px');
    spark.style.setProperty('--oy', oy.toFixed(1) + 'px');
    spark.style.setProperty('--ex', ex.toFixed(1) + 'px');
    spark.style.setProperty('--ey', ey.toFixed(1) + 'px');
    spark.style.background = color;
    spark.style.boxShadow = '0 0 6px ' + color;
    spark.style.animationDelay = (Math.random() * 70).toFixed(0) + 'ms';
    layer.appendChild(spark);
  }
  document.body.appendChild(layer);
  btn.classList.remove('ultra-spark-pulse');
  // reflow so pulse can replay
  void btn.offsetWidth;
  btn.classList.add('ultra-spark-pulse');
  const cleanup = () => {
    layer.remove();
    btn.classList.remove('ultra-spark-pulse');
  };
  window.setTimeout(cleanup, 720);
}


function setLoadUi({ phase, percent, message, error }) {
  const label = $('model-load-label');
  const bar = $('model-load-bar');
  const err = $('model-load-error');
  const prog = $('model-inline-progress');
  const phaseText = {
    idle: 'Idle',
    queued: 'Queued',
    starting: 'Starting',
    stopping_old: 'Stopping previous server',
    loading_weights: 'Loading weights',
    warming: 'Warming / health',
    ready: 'Ready',
    error: 'Error',
    cancelled: 'Cancelled',
  };
  const p = phase || 'idle';
  const pct = percent != null ? Math.max(0, Math.min(100, Number(percent))) : (p === 'ready' ? 100 : null);
  const msg = message || '';
  if (label) label.textContent = `${phaseText[p] || p}${pct != null ? ` ${pct}%` : ''}${msg ? ' — ' + msg : ''}`;
  if (bar) bar.style.width = (pct != null ? pct : (p === 'ready' ? 100 : 8)) + '%';
  const errText = error || '';
  if (err) err.textContent = errText;
  const loading = ['queued', 'starting', 'stopping_old', 'loading_weights', 'warming'].includes(p);
  const ready = p === 'ready' || (pct != null && pct >= 100 && p !== 'error');
  const showProg = loading && pct != null && pct < 100 && !ready;
  if (prog) {
    prog.hidden = !showProg;
    prog.style.display = showProg ? '' : 'none';
    prog.setAttribute('aria-hidden', showProg ? 'false' : 'true');
  }
  if (bar) {
    if (ready || !showProg) {
      bar.style.width = '0%';
      bar.classList.remove('is-active');
    } else {
      bar.classList.add('is-active');
    }
  }
  document.body.classList.toggle('model-ready', ready);
  document.body.classList.toggle('model-loading', showProg);
  if (p === 'ready') setModelStatusDot('ready', 'Model status: ready');
  else if (p === 'error') setModelStatusDot('error', 'Model status: error' + (errText ? ' — ' + errText : ''));
  else if (loading) setModelStatusDot('loading', 'Model status: loading' + (pct != null ? ' ' + pct + '%' : ''));
  else setModelStatusDot('idle', 'Model status: idle');
  const selPath = $('model-select')?.value || '';
  const parsed = parseModelLabel(selPath);
  updateModelPickerTooltip({
    file: parsed.file || undefined,
    phase: phaseText[p] || p,
    percent: pct,
    health: p === 'ready' ? 'OK' : (p === 'error' ? 'Error' : undefined),
  });
}

async function selectModelAuto(modelPath, { reason } = {}) {
  const mod = state.models.find((m) => m.path === modelPath);
  const myToken = modelGate.beginLoad({ message: reason || 'Selecting…' });
  syncModelGateState();
  setLoadUi({ phase: 'queued', percent: 0, message: reason || 'Selecting…', error: '' });
  $('model-status').textContent = 'Loading model…';

  // Cancel prior client stream; /api/llama/select atomically bumps loadGen on the server.
  try { state.loadAbort?.abort(); } catch { /* */ }
  const ac = new AbortController();
  state.loadAbort = ac;

  try {
    const res = await fetch('/api/llama/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({ modelPath, mmprojPath: mod?.mmproj || null, draftModelPath: mod?.draftModel || null }),
      signal: ac.signal,
    });
    if (!res.ok) throw new Error(await res.text());
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let lastGen = null;
    while (true) {
      if (myToken !== modelGate.loadToken) return; // superseded
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n');
      buffer = parts.pop() || '';
      for (const line of parts) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        let ev;
        try { ev = JSON.parse(trimmed.slice(5).trim()); } catch { continue; }
        if (myToken !== modelGate.loadToken) return;
        if (ev.loadGen != null) {
          if (lastGen != null && ev.loadGen < lastGen) continue; // stale
          lastGen = ev.loadGen;
        }
        const errText = ev.error || (ev.phase === 'error' ? ev.message : '');
        setLoadUi({
          phase: ev.phase,
          percent: ev.percent,
          message: ev.message,
          error: errText,
        });
        modelGate.onPhase(myToken, {
          phase: ev.phase,
          percent: ev.percent,
          message: ev.message,
          error: errText,
        });
        syncModelGateState();
        if (ev.phase === 'ready') {
          const mods = ev.props?.modalities || ev.props?.default_generation_settings?.modalities;
          state.vision = Boolean(mod?.mmproj || (mods && (mods.vision || mods.image)));
          const name = (ev.modelPath || modelPath || '').split(/[/\\]/).pop();
          $('model-status').textContent = `Model: ${name} · :${ev.port || ''}${ev.adopted ? ' (adopted)' : ''}${state.vision ? ' · vision' : ''}`;
          updateModelQuantTag(ev.modelPath || modelPath);
          const warnText = ev.runtime?.warning || '';
          if (warnText) {
            const errEl = $('model-load-error');
            if (errEl) errEl.textContent = warnText;
          }
          updateModelPickerTooltip({
            file: name,
            port: ev.port,
            health: 'OK',
            phase: 'Ready',
            percent: 100,
            adopted: !!ev.adopted,
            runtime: ev.runtime,
          });
        }
        if (ev.phase === 'error') {
          $('model-status').textContent = 'Load failed';
        }
      }
    }
  } catch (e) {
    if (e.name === 'AbortError') return;
    if (myToken !== modelGate.loadToken) return;
    modelGate.onPhase(myToken, { phase: 'error', error: e.message, message: e.message });
    syncModelGateState();
    setLoadUi({ phase: 'error', error: e.message, message: e.message });
    $('model-status').textContent = 'Load failed';
  } finally {
    if (myToken === modelGate.loadToken) {
      if (state.loadAbort === ac) state.loadAbort = null;
      if (modelGate.phase === 'error') {
        $('model-select').value = '';
        updateModelQuantTag('');
      }
      if (modelGate.phase !== 'ready') {
        await refreshLlamaStatus();
      }
    }
  }
}

async function loadModel() {
  // retained for benches/scripts; delegates to auto-select
  const modelPath = $('model-select').value;
  if (modelPath) await selectModelAuto(modelPath, { reason: 'manual' });
}

const compactLayout = window.matchMedia('(max-width: 760px)');

function setSidebarOpen(open) {
  $('sidebar').hidden = !open;
  $('sidebar-toggle').setAttribute('aria-expanded', String(open));
  $('main').inert = compactLayout.matches && open;
  if ($('main').inert) $('btn-new').focus();
}

function closeMobileSidebar() {
  if (compactLayout.matches && !$('sidebar').hidden) {
    setSidebarOpen(false);
    $('sidebar-toggle').focus();
  }
}

function wire() {
  setSidebarOpen(!compactLayout.matches);
  compactLayout.addEventListener('change', () => setSidebarOpen(!compactLayout.matches));
  $('sidebar-toggle').onclick = () => setSidebarOpen($('sidebar').hidden);
  $('sidebar-dismiss').onclick = closeMobileSidebar;
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if ($('enhance-dialog')?.open) {
      event.preventDefault();
      closeEnhanceDialog();
    } else if ($('settings').open) {
      event.preventDefault();
      $('settings').close();
    } else if (state.selectMode) setSelectMode(false);
    else if (state.searchOpen) $('btn-search').click();
    else closeMobileSidebar();
  });
  $('btn-select-chats').onclick = () => setSelectMode(!state.selectMode);
  $('btn-select-cancel').onclick = () => setSelectMode(false);
  $('btn-bulk-delete').onclick = async () => {
    const ids = [...state.selectedChatIds];
    if (!ids.length || !confirm(`Delete ${ids.length} selected chat${ids.length === 1 ? '' : 's'}?`)) return;
    try {
      await deleteChats(ids);
    } catch (error) {
      alert('Could not delete chats: ' + error.message);
    }
  };
  $('btn-new').onclick = () => {
    closeMobileSidebar();
    return newChat();
  };
  $('btn-search').onclick = () => {
    state.searchOpen = !state.searchOpen;
    $('search-panel').classList.toggle('hidden', !state.searchOpen);
    if (state.searchOpen) {
      $('search-input').focus();
      runSearch($('search-input').value);
    }
  };
  let searchTimer = null;
  $('search-input').addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => runSearch($('search-input').value), 120);
  });
  $('pinned-toggle').onclick = () => {
    state.pinnedOpen = !state.pinnedOpen;
    $('pinned-toggle').setAttribute('aria-expanded', state.pinnedOpen ? 'true' : 'false');
    refreshChats();
  };
  $('recents-toggle').onclick = () => {
    state.recentsOpen = !state.recentsOpen;
    $('recents-toggle').setAttribute('aria-expanded', state.recentsOpen ? 'true' : 'false');
    refreshChats();
  };
  $('btn-view-all').onclick = () => {
    state.showAllRecents = !state.showAllRecents;
    refreshChats();
  };
  $('btn-send').onclick = () => sendMessage();
  $('model-select').onchange = () => {
    const path = $('model-select').value;
    setSessionModelPick(path || '');
    updateModelQuantTag(path);
    if (path) selectModelAuto(path, { reason: 'picker' });
  };
  $('btn-stop').onclick = () => {
    if (state.queuedSends.length) {
      const chatId = state.streamChatId || state.activeId;
      state.queuedSends = state.queuedSends.filter((q) => q.chatId && q.chatId !== chatId);
      renderQueuedPreview();
    }
    state.abort?.abort();
  };
  $('think-levels')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-level]');
    if (!btn) return;
    const level = btn.dataset.level;
    const already = btn.getAttribute('aria-pressed') === 'true';
    if (already && level !== 'ultra') return;
    if (!already) setThinkingLevel(level);
    if (level === 'ultra') {
      const ultraBtn = $('think-levels')?.querySelector('button[data-level="ultra"]') || btn;
      playUltraSpark(ultraBtn);
    }
  });
  $('empty-prompts')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-prompt]');
    if (!btn) return;
    $('input').value = btn.dataset.prompt || '';
    $('input').dispatchEvent(new Event('input'));
    $('input').focus();
  });
  // debug telemetry: localStorage flag
  if (localStorage.getItem('localai_debug') === '1') document.body.classList.add('debug-on');
  // Copy buttons inside rendered fenced code blocks (delegated: blocks stream in)
  $('messages').addEventListener('click', async (e) => {
    const btn = e.target.closest('.md-copy');
    if (!btn) return;
    const code = btn.closest('.md-code')?.querySelector('code');
    if (!code) return;
    try {
      await copyText(code.textContent || '');
      btn.dataset.copied = 'true';
      btn.textContent = 'Copied';
      setTimeout(() => {
        delete btn.dataset.copied;
        btn.textContent = 'Copy';
      }, 1200);
    } catch {
      btn.textContent = 'Copy failed';
      setTimeout(() => { btn.textContent = 'Copy'; }, 1200);
    }
  });
  $('btn-settings').onclick = () => {
    closeMobileSidebar();
    openSettings();
  };
  $('btn-enhance').onclick = () => {
    closeMobileSidebar();
    openEnhanceDialog();
  };
  $('btn-nexus').onclick = () => {
    closeMobileSidebar();
    setNexusMode(true);
  };
  $('btn-nexus-back').onclick = () => setNexusMode(false);
  $('btn-nexus-refresh').onclick = () => refreshNexusState();
  $('btn-nexus-clear').onclick = () => {
    nexusUi.turns = [];
    renderNexusFeed();
  };
  $('btn-nexus-consolidate').onclick = () => runNexusConsolidate();
  $('btn-nexus-export').onclick = () => runNexusExportGp104();
  $('btn-nexus-reset').onclick = () => runNexusResetMemory();
  $('btn-nexus-send').onclick = () => sendNexusQuery();
  $('nexus-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendNexusQuery();
    }
  });
  for (const tabBtn of document.querySelectorAll('.nexus-tab')) {
    tabBtn.onclick = () => {
      nexusUi.tab = tabBtn.dataset.tab || 'facts';
      renderNexusInspector();
    };
  }
  $('btn-enhance-close').onclick = () => closeEnhanceDialog();
  $('btn-enhance-start').onclick = () => startEnhancePass();
  $('btn-enhance-stop').onclick = () => stopEnhancePass();
  $('enhance-presets').addEventListener('click', (e) => {
    const btn = e.target.closest('.enhance-preset');
    if (!btn) return;
    const mins = Number(btn.dataset.minutes);
    if (!mins) return;
    $('enhance-minutes').value = String(mins);
    syncEnhancePresetHighlight(mins);
  });
  $('enhance-minutes').addEventListener('input', () => {
    syncEnhancePresetHighlight(Number($('enhance-minutes').value));
  });
  $('enhance-history-model').addEventListener('change', (e) => {
    enhanceUi.historyModelKey = e.target.value || '';
    renderEnhanceHistory();
  });
  $('btn-close-settings').onclick = () => $('settings').close();
  $('settings-form').onsubmit = async (event) => {
    event.preventDefault();
    $('btn-save-settings').disabled = true;
    try {
      await saveSettings();
    } catch (error) {
      alert('Settings update failed: ' + error.message);
    } finally {
      $('btn-save-settings').disabled = false;
    }
  };
  $('file-input').onchange = async (e) => {
    await addAttachmentFiles([...e.target.files]);
    e.target.value = '';
  };
  document.addEventListener('paste', async (e) => {
    const input = $('input');
    const target = e.target;
    if (target && target !== input) {
      const tag = target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;
    }
    const data = e.clipboardData;
    const images = clipboardImageFiles(data);
    // Leave text-only paste to the browser. Cancel only when attaching an image.
    if (!images.length) return;
    e.preventDefault();
    if (target === input && data) {
      const text = data.getData('text/plain');
      if (text) {
        const start = input.selectionStart ?? input.value.length;
        const end = input.selectionEnd ?? input.value.length;
        input.setRangeText(text, start, end, 'end');
      }
    }
    // Attach only the first image to avoid duplicate attachments
    await addAttachmentFiles([images[0]]);
  });
  $('input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendMessage();
    }
  });
}


function presenceClientId() {
  // Unique per page-load instance so refreshes and duplicated tabs never collide.
  return uid();
}

function startPresence() {
  if (state.presenceCleanup) {
    try { state.presenceCleanup(); } catch { /* */ }
    state.presenceCleanup = null;
  }
  const id = presenceClientId();
  // Extend any pending unload while this tab connects its SSE stream.
  fetch('/api/presence/cancel-unload', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id }),
  }).catch(() => {});

  if (state.presenceEs) {
    try { state.presenceEs.close(); } catch { /* */ }
  }
  const es = new EventSource('/api/presence/stream?id=' + encodeURIComponent(id));
  state.presenceEs = es;
  state.presenceId = id;
  es.onmessage = () => { /* pings keep connection */ };
  es.onerror = () => {
    // browser will retry EventSource; do not leave here
  };

  let left = false;
  const leave = () => {
    if (left) return;
    left = true;
    const body = JSON.stringify({ id });
    let sent = false;
    try {
      if (navigator.sendBeacon) {
        const blob = new Blob([body], { type: 'text/plain;charset=UTF-8' });
        sent = Boolean(navigator.sendBeacon('/api/presence/leave', blob));
      }
    } catch { /* */ }
    if (!sent) {
      try {
        fetch('/api/presence/leave', {
          method: 'POST',
          body,
          headers: { 'Content-Type': 'application/json' },
          keepalive: true,
        }).catch(() => {});
      } catch { /* */ }
    }
    try { es.close(); } catch { /* */ }
  };
  // pagehide covers refresh + close; grace period prevents unload on quick refresh
  window.addEventListener('pagehide', leave);
  window.addEventListener('beforeunload', leave);
  state.presenceCleanup = () => {
    window.removeEventListener('pagehide', leave);
    window.removeEventListener('beforeunload', leave);
    try { es.close(); } catch { /* */ }
  };
}

window.addEventListener('pageshow', (e) => {
  if (e.persisted) startPresence();
});

async function boot() {
  wire();
  startPresence();
  const [settingsData, modelsData] = await Promise.all([api('/api/settings'), api('/api/models')]);
  state.settings = settingsData;
  initThinkingLevel();
  await loadModels(modelsData);
  syncSendEnabled();
  setLoadUi({ phase: 'idle', percent: 0, message: '', error: '' });
  const sessionPick = getSessionModelPick();
  let toLoad = null;
  if (sessionPick !== null) {
    if (sessionPick) {
      if (modelExists(sessionPick)) toLoad = sessionPick;
      else showModelInlineError('Session model missing from folder: ' + sessionPick.split(/[/\\]/).pop());
    }
  } else {
    const def = state.settings?.default_model || null;
    if (def) {
      if (modelExists(def)) toLoad = def;
      else showModelInlineError('Default model not found in models folder: ' + String(def).split(/[/\\]/).pop());
    }
  }
  // One model is already the picker value, and choosing it again does not fire change.
  if (!toLoad && sessionPick !== '' && state.models.length === 1) {
    toLoad = state.models[0].path;
  }
  if (toLoad) {
    $('model-select').value = toLoad;
    const reason = sessionPick ? 'session' : (state.settings?.default_model ? 'default' : 'only');
    selectModelAuto(toLoad, { reason });
  }
  await refreshChats();
  // Fresh open: no chat selected → centred empty state (do not auto-select first chat)
  await newChat();
  updateEmptyState();
  await refreshLlamaStatus();
  setInterval(refreshLlamaStatus, 10000);
}

boot().catch((e) => {
  console.error(e);
  $('chat-title').textContent = 'Boot error: ' + e.message;
});



