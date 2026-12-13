'use strict';
/**
 * Context Compaction & Tool-Result Clearing (Anthropic + Google ADK guidance).
 *
 * Why two layers, and why at specific boundaries:
 * 1. Intra-turn (inside `runToolLoop` before each model iteration):
 *    - Anthropic `clear_tool_uses` + `clear_thinking`:
 *      Re-fetchable tool outputs (`read`, `search`, `symbol`, `run`, `wait`, `check`)
 *      and earlier thinking traces bloat the 8192-token window fast, while full
 *      whole-transcript compaction mid-loop invalidates llama.cpp's LCP KV cache
 *      and costs an extra generation pass.
 *      So inside a turn we ONLY clear older tool results (keeping the last `keepToolUses`
 *      intact, and only firing when at least `clearAtLeastTokens` can be recovered so we
 *      don't thrash the KV cache on every step) and strip `reasoning_content` from
 *      prior iterations.
 *
 * 2. Inter-turn / Threshold & Overflow Boundary (before a turn starts, or after a turn
 *    finishes when prompt tokens cross the threshold, or as an automatic recovery on
 *    400 `exceed_context_size_error`):
 *    - Google ADK `EventsCompactionConfig(token_threshold, event_retention_size, overlap_size)`
 *      + Anthropic `compact_20260112`:
 *      Summarizes older conversational turns into a structured `[Compacted Session Summary]`
 *      while keeping the most recent `retainTurns` user/assistant exchanges in raw form
 *      for pronoun resolution and immediate continuity.
 *      Crucially (Google ADK principle): compaction replaces older messages in the
 *      prompt (`apiMessages`) or stores a non-destructive `chat.compaction` checkpoint
 *      without deleting the user's visible messages in the UI.
 */

const CHARS_PER_TOKEN = 3.3;

const DEFAULT_CONFIG = {
  // Base token overhead for tool schemas (~1,150 tokens when MCP is enabled)
  toolSchemaTokens: 1150,
  // Reserve at least 2048 tokens for model generation + thinking budget
  minOutputReserveTokens: 2048,
  // Trigger pre-turn whole-transcript compaction at 52% of context (~4,260 tokens on 8192)
  // so there is ~3,900 tokens of headroom for a multi-step tool loop + 2048-token reply.
  compactTriggerRatio: 0.52,
  // Trigger intra-turn tool-result clearing at 58% of context (~4,750 tokens on 8192)
  toolClearTriggerRatio: 0.58,
  // Anthropic `keep`: keep the last N tool results intact in full detail
  keepToolUses: 2,
  // Anthropic `clear_at_least`: only clear when at least this many tokens are saved
  // so llama-server's LCP KV slot cache isn't invalidated for trivial savings
  clearAtLeastTokens: 350,
  // Anthropic `exclude_tools`: never clear memory or recap outputs
  excludeTools: new Set(['memory', 'recap']),
  // Google ADK `event_retention_size`: keep the last N user turns (and their assistant replies) raw
  retainRecentUserTurns: 2,
  // Google ADK `compaction_interval`: also compact pre-turn if there are >4 user turns
  maxUncompactedUserTurns: 4,
};

function estimateStringTokens(s) {
  if (!s) return 0;
  if (typeof s !== 'string') s = JSON.stringify(s);
  return Math.ceil(s.length / CHARS_PER_TOKEN);
}

function estimateMessageTokens(m) {
  if (!m) return 0;
  let toks = 6; // chat template role/framing overhead
  if (typeof m.content === 'string') {
    toks += estimateStringTokens(m.content);
  } else if (Array.isArray(m.content)) {
    for (const part of m.content) {
      if (part.type === 'text') toks += estimateStringTokens(part.text);
      else if (part.type === 'image_url') toks += 512;
    }
  }
  if (m.reasoning_content) toks += estimateStringTokens(m.reasoning_content);
  if (Array.isArray(m.tool_calls)) {
    for (const tc of m.tool_calls) {
      toks += 12 + estimateStringTokens(tc.function?.name) + estimateStringTokens(tc.function?.arguments);
    }
  }
  return toks;
}

function estimatePromptTokens(messages, hasTools = false, cfg = DEFAULT_CONFIG) {
  let total = hasTools ? cfg.toolSchemaTokens : 0;
  for (const m of messages || []) total += estimateMessageTokens(m);
  return total;
}

/**
 * Compact a single cleared tool result into a 1-line breadcrumb so the model
 * retains the record of what happened (exit code, file path, status) without the bulky payload.
 */
function summarizeToolOutput(toolName, content) {
  const raw = String(content || '').trim();
  if (raw.length <= 220) return raw;
  if (raw.charCodeAt(0) === 123) {
    try {
      const j = JSON.parse(raw);
      if (j && typeof j === 'object') {
        const slim = { _cleared: 'old tool result cleared to save context; re-run or read if needed' };
        for (const k of ['status', 'exit_code', 'cmd', 'path', 'job_id', 'error', 'hint', 'reason', 'median_s']) {
          if (j[k] !== undefined) slim[k] = j[k];
        }
        if (Array.isArray(j.errors) && j.errors.length) slim.first_error = j.errors[0];
        return JSON.stringify(slim);
      }
    } catch { /* plain text output */ }
  }
  const nl = raw.indexOf('\n');
  const firstLine = (nl >= 0 ? raw.slice(0, nl).replace(/\r$/, '') : raw).slice(0, 140);
  return `[cleared ${toolName || 'tool'} result (${raw.length} chars): ${firstLine}…]`;
}

/**
 * Layer 1 (Intra-turn): Anthropic `clear_tool_uses` + `clear_thinking`.
 * Mutates a shallow copy of `messages` by:
 *  - Stripping `reasoning_content` from older assistant messages (preserving only the latest if needed)
 *  - Clearing `role: "tool"` payloads older than the last `keepToolUses` tool results when
 *    total prompt tokens exceed `triggerTokens` and at least `clearAtLeastTokens` can be freed.
 */
function clearOlderToolResults(messages, opts = {}) {
  const cfg = opts._cfg || { ...DEFAULT_CONFIG, ...opts };
  const contextSize = Number(opts.contextSize || 8192);
  const hasTools = Boolean(opts.hasTools);
  const force = Boolean(opts.force);
  const triggerTokens = Math.min(
    Math.floor(contextSize * cfg.toolClearTriggerRatio),
    contextSize - cfg.minOutputReserveTokens
  );

  // Single pass: collect tool call names, strip older reasoning_content, and count tokens.
  const len = messages.length;
  const callNameById = new Map();
  const out = new Array(len);
  const msgTokens = new Array(len);
  let freedThinkingTokens = 0;
  let estTotal = hasTools ? cfg.toolSchemaTokens : 0;

  for (let i = 0; i < len; i++) {
    let m = messages[i];
    if (m && Array.isArray(m.tool_calls)) {
      for (const tc of m.tool_calls) {
        if (tc.id && tc.function?.name) callNameById.set(tc.id, tc.function.name);
      }
    }
    const isLastAssistant = i === len - 1 && m && m.role === 'assistant';
    if (m && m.reasoning_content && !isLastAssistant) {
      freedThinkingTokens += estimateStringTokens(m.reasoning_content);
      const copy = { ...m };
      delete copy.reasoning_content;
      m = copy;
    }
    out[i] = m;
    const mt = estimateMessageTokens(m);
    msgTokens[i] = mt;
    estTotal += mt;
  }

  const currentTokens = opts.lastPromptTokens
    ? Math.max(opts.lastPromptTokens - freedThinkingTokens, estTotal)
    : estTotal;

  if (!force && currentTokens < triggerTokens) {
    return { messages: out, clearedCount: 0, freedTokens: freedThinkingTokens, estimatedTokens: currentTokens, _msgTokens: msgTokens };
  }

  // Find all eligible `role: 'tool'` indices
  const toolIndices = [];
  for (let i = 0; i < len; i++) {
    const m = out[i];
    if (m && m.role === 'tool' && !m._cleared) {
      const toolName = callNameById.get(m.tool_call_id) || '';
      if (!cfg.excludeTools.has(toolName)) toolIndices.push(i);
    }
  }

  const keep = force ? Math.min(1, cfg.keepToolUses) : cfg.keepToolUses;
  const clearEnd = Math.max(0, toolIndices.length - keep);
  if (clearEnd === 0) {
    return { messages: out, clearedCount: 0, freedTokens: freedThinkingTokens, estimatedTokens: currentTokens, _msgTokens: msgTokens };
  }

  // Calculate potential savings first (`clear_at_least` check for KV cache stability)
  let potentialSavings = 0;
  const replacements = [];
  for (let k = 0; k < clearEnd; k++) {
    const idx = toolIndices[k];
    const m = out[idx];
    const toolName = callNameById.get(m.tool_call_id) || '';
    const beforeToks = estimateStringTokens(m.content);
    const summary = summarizeToolOutput(toolName, m.content);
    const afterToks = estimateStringTokens(summary);
    const saved = beforeToks - afterToks;
    if (saved > 15) {
      potentialSavings += saved;
      replacements.push([idx, summary, saved]);
    }
  }

  if (!force && potentialSavings < cfg.clearAtLeastTokens) {
    return { messages: out, clearedCount: 0, freedTokens: freedThinkingTokens, estimatedTokens: currentTokens, _msgTokens: msgTokens };
  }

  for (const [idx, summary, saved] of replacements) {
    out[idx] = { ...out[idx], content: summary, _cleared: true };
    msgTokens[idx] = Math.max(6, msgTokens[idx] - saved);
  }

  const afterTokens = Math.max(0, currentTokens - potentialSavings);
  return {
    messages: out,
    clearedCount: replacements.length,
    freedTokens: freedThinkingTokens + potentialSavings,
    estimatedTokens: afterTokens,
    _msgTokens: msgTokens,
  };
}

const RE_MULTI_WS = /\s+/g;
const RE_CODE_FENCE = /```[\s\S]*?```/g;
const RE_TOOLS_RUN = /^\[Tools run:\s*([^\]]+)\]\s*/;

function collapseWsPrefix(s, limit) {
  const trimmed = s.trim();
  if (!trimmed) return '';
  // Fast path: already single-line with no double-spaces or tabs
  if (
    trimmed.indexOf('\n') === -1 &&
    trimmed.indexOf('\r') === -1 &&
    trimmed.indexOf('\t') === -1 &&
    trimmed.indexOf('  ') === -1
  ) {
    return trimmed.length > limit ? trimmed.slice(0, limit) : trimmed;
  }
  return trimmed.replace(RE_MULTI_WS, ' ').slice(0, limit);
}

/**
 * Deterministic structured summary builder (fast, zero-latency fallback or seed
 * that preserves exact file paths, commands, exit codes, and user goals — fixing
 * Google ADK's known pitfall where prose-only summaries lose tool call records).
 */
function buildStructuredDigest(evictedMessages, priorSummary = '') {
  const goals = [];
  const actions = [];
  const findings = [];

  for (let i = 0; i < evictedMessages.length; i++) {
    const m = evictedMessages[i];
    if (m.role === 'user' && m.content) {
      const text = typeof m.content === 'string'
        ? m.content
        : m.content.filter((p) => p.type === 'text').map((p) => p.text).join(' ');
      const clean = collapseWsPrefix(text, 200);
      if (clean && !clean.startsWith('[Compacted Session Summary]')) {
        goals.push(clean);
      }
    } else if (m.role === 'assistant') {
      if (Array.isArray(m.tool_calls)) {
        for (const tc of m.tool_calls) {
          const name = tc.function?.name || 'tool';
          let argSummary = '';
          const rawArgs = tc.function?.arguments;
          if (rawArgs && rawArgs.length > 2) {
            try {
              const a = JSON.parse(rawArgs);
              argSummary = a.path || a.paths || a.command || a.name || a.pattern || '';
              if (typeof argSummary !== 'string') argSummary = JSON.stringify(argSummary);
            } catch { /* */ }
          }
          actions.push(`${name}(${String(argSummary).slice(0, 80)})`);
        }
      }
      const evs = m.tools || m.toolEvents;
      if (Array.isArray(evs)) {
        for (const t of evs) {
          const name = t.name || 'tool';
          const target = t.args?.path || t.args?.paths || t.args?.command || t.args?.name || '';
          const st = t.status || '';
          actions.push(`${name}(${String(target).slice(0, 70)}) -> ${st}`);
        }
      }
      if (m.content && typeof m.content === 'string') {
        let rawText = m.content;
        if (rawText.startsWith('[Tools run:')) {
          const toolsMatch = RE_TOOLS_RUN.exec(rawText);
          if (toolsMatch) {
            for (const part of toolsMatch[1].split(/,\s*/)) {
              const tr = part.trim();
              if (tr) actions.push(tr);
            }
            rawText = rawText.slice(toolsMatch[0].length);
          }
        }
        const strippedCode = rawText.indexOf('```') !== -1
          ? rawText.replace(RE_CODE_FENCE, '[code block]')
          : rawText;
        const withoutCode = collapseWsPrefix(strippedCode, 220);
        if (withoutCode && withoutCode !== '(tool iteration cap reached)') {
          findings.push(withoutCode);
        }
      }
    } else if (m.role === 'tool' && m.content) {
      const s = m._cleared && typeof m.content === 'string'
        ? m.content
        : summarizeToolOutput('tool', m.content);
      if (s.length < 180) actions.push(`result: ${s}`);
    }
  }

  const lines = ['[Compacted Session Summary — earlier turns summarized to preserve context]'];
  if (priorSummary) {
    const stripped = priorSummary
      .replace(/^\[Compacted Session Summary[^\]]*\]\s*/i, '')
      .trim();
    if (stripped) lines.push(`Prior context: ${stripped.slice(0, 600)}`);
  }
  if (goals.length) lines.push(`User requests: ${goals.slice(-5).join(' | ')}`);
  if (actions.length) {
    const uniq = [...new Set(actions)];
    lines.push(`Tools & files touched: ${uniq.slice(-10).join('; ')}`);
  }
  if (findings.length) lines.push(`Key outcomes: ${findings.slice(-4).join(' || ')}`);
  return lines.join('\n');
}

/**
 * Layer 2 (Inter-turn / Threshold & Overflow Boundary):
 * Google ADK `EventsCompactionConfig` + Anthropic `compact_20260112`.
 *
 * Splits `messages` into:
 *  - `system` message (if present)
 *  - older turns to compact
 *  - recent `retainRecentUserTurns` user turns (and all assistant/tool messages belonging to them)
 *
 * Optionally calls `llmSummarize(digestText)` when `useLlm` is true, combining the
 * structured tool/file ledger with a concise LLM summary.
 */
async function compactHistory(messages, opts = {}) {
  const cfg = { ...DEFAULT_CONFIG, ...opts };
  const contextSize = Number(opts.contextSize || 8192);
  const hasTools = Boolean(opts.hasTools);
  const force = Boolean(opts.force);

  // First apply lightweight tool-result + thinking clearing
  const cleared = clearOlderToolResults(messages, { ...opts, force, _cfg: cfg });
  const msgs = cleared.messages;
  const msgTokens = cleared._msgTokens;

  const compactTrigger = Math.min(
    Math.floor(contextSize * cfg.compactTriggerRatio),
    contextSize - cfg.minOutputReserveTokens
  );

  const hasSys = msgs[0]?.role === 'system';
  const sysMsg = hasSys ? msgs[0] : null;
  const bodyOffset = hasSys ? 1 : 0;

  // Extract existing compaction summary if index 0 of body is already a summary
  let priorSummary = '';
  let startIdx = bodyOffset;
  if (msgs[startIdx]?.role === 'user' && typeof msgs[startIdx].content === 'string' && msgs[startIdx].content.startsWith('[Compacted Session Summary')) {
    priorSummary = msgs[startIdx].content;
    startIdx += 1;
    if (msgs[startIdx]?.role === 'assistant' && msgs[startIdx]._compactionAck) startIdx += 1;
  }

  // Locate user turn boundaries so we never split a user->assistant->tool chain mid-turn
  const userTurnStarts = [];
  for (let i = startIdx; i < msgs.length; i++) {
    if (msgs[i].role === 'user') userTurnStarts.push(i);
  }

  const overTokenThreshold = cleared.estimatedTokens >= compactTrigger;
  const overTurnThreshold = userTurnStarts.length > cfg.maxUncompactedUserTurns;

  if (!force && !overTokenThreshold && !overTurnThreshold) {
    return {
      messages: msgs,
      compacted: false,
      clearedCount: cleared.clearedCount,
      freedTokens: cleared.freedTokens,
      estimatedTokens: cleared.estimatedTokens,
    };
  }

  const retainTurns = force ? 1 : cfg.retainRecentUserTurns;
  if (userTurnStarts.length <= retainTurns) {
    const aggressive = clearOlderToolResults(msgs, { ...opts, force: true, keepToolUses: 1, _cfg: cfg });
    return {
      messages: aggressive.messages,
      compacted: false,
      clearedCount: cleared.clearedCount + aggressive.clearedCount,
      freedTokens: cleared.freedTokens + aggressive.freedTokens,
      estimatedTokens: aggressive.estimatedTokens,
    };
  }

  const cutIdx = userTurnStarts[userTurnStarts.length - retainTurns];
  const evicted = msgs.slice(startIdx, cutIdx);
  const retained = msgs.slice(cutIdx);

  let summaryText = buildStructuredDigest(evicted, priorSummary);
  if (typeof opts.llmSummarize === 'function') {
    try {
      const llmText = await opts.llmSummarize(summaryText);
      if (llmText && llmText.trim()) {
        summaryText = `[Compacted Session Summary — earlier turns summarized to preserve context]\n${llmText.trim()}`;
      }
    } catch { /* keep deterministic structured digest */ }
  }

  const summaryUser = { role: 'user', content: summaryText, _compactionSummary: true };
  const summaryAck = { role: 'assistant', content: 'Understood. Continuing from the compacted session summary.', _compactionAck: true };
  const nextMsgs = hasSys
    ? [sysMsg, summaryUser, summaryAck, ...retained]
    : [summaryUser, summaryAck, ...retained];

  const beforeTokens = cleared.estimatedTokens + cleared.freedTokens;
  let afterTokens = (hasTools ? cfg.toolSchemaTokens : 0)
    + (hasSys ? msgTokens[0] : 0)
    + estimateMessageTokens(summaryUser)
    + estimateMessageTokens(summaryAck);
  for (let i = cutIdx; i < msgs.length; i++) afterTokens += msgTokens[i];

  return {
    messages: nextMsgs,
    compacted: true,
    evictedCount: evicted.length,
    summaryText,
    clearedCount: cleared.clearedCount,
    freedTokens: Math.max(0, beforeTokens - afterTokens),
    estimatedTokens: afterTokens,
  };
}

const crypto = require('crypto');

const STABLE_CACHE_CAP = 64;
const stableCheckpoints = new Map();
const msgMetaCache = new WeakMap(); // message obj -> { role, content, tool_call_id, tool_calls, tokens, fp }

function messageFp(m) {
  if (!m || typeof m !== 'object') return { tokens: 6, fp: '' };
  const cached = msgMetaCache.get(m);
  if (
    cached &&
    cached.role === m.role &&
    cached.content === m.content &&
    cached.tool_call_id === m.tool_call_id &&
    cached.tool_calls === m.tool_calls
  ) {
    return cached;
  }
  const tokens = estimateMessageTokens(m);
  const h = crypto.createHash('sha256');
  h.update(String(m.role || ''));
  h.update('\0');
  h.update(typeof m.content === 'string' ? m.content : JSON.stringify(m.content || ''));
  h.update('\0');
  if (m.tool_call_id) {
    h.update(String(m.tool_call_id));
    h.update('\0');
  }
  if (Array.isArray(m.tool_calls)) {
    h.update(JSON.stringify(m.tool_calls));
    h.update('\0');
  }
  const entry = {
    role: m.role,
    content: m.content,
    tool_call_id: m.tool_call_id,
    tool_calls: m.tool_calls,
    tokens,
    fp: h.digest('hex'),
  };
  msgMetaCache.set(m, entry);
  return entry;
}

function evictedMatches(messages, start, end, cp) {
  const len = end - start;
  if (len !== cp.evictedFps.length) return false;
  const refs = cp.evictedRefs;
  const fps = cp.evictedFps;
  for (let i = 0; i < len; i++) {
    const m = messages[start + i];
    const r = refs[i];
    if (m === r && r && m.role === r.role && m.content === r.content && m.tool_calls === r.tool_calls && m.tool_call_id === r.tool_call_id) {
      const cached = msgMetaCache.get(m);
      if (cached && cached.fp === fps[i] && cached.content === m.content && cached.role === m.role && cached.tool_calls === m.tool_calls && cached.tool_call_id === m.tool_call_id) {
        continue;
      }
    }
    if (messageFp(m).fp !== fps[i]) return false;
  }
  return true;
}

function setStableCheckpoint(key, entry) {
  if (stableCheckpoints.has(key)) stableCheckpoints.delete(key);
  stableCheckpoints.set(key, entry);
  if (stableCheckpoints.size > STABLE_CACHE_CAP) {
    const oldest = stableCheckpoints.keys().next().value;
    if (oldest !== undefined) stableCheckpoints.delete(oldest);
  }
}

/**
 * KV-cache-friendly wrapper around compactHistory for stateless clients that resend
 * the full raw history each turn. Compacts only on token pressure (never turn count)
 * and pins the compacted summary prefix until the retained tail crosses the trigger again.
 */
async function compactHistoryStable(messages, opts = {}) {
  const cfg = {
    ...DEFAULT_CONFIG,
    compactTriggerRatio: 0.75,
    maxUncompactedUserTurns: Infinity,
    ...opts,
  };
  const contextSize = Number(cfg.contextSize || 8192);
  const hasTools = Boolean(cfg.hasTools);
  const compactTrigger = Math.min(
    Math.floor(contextSize * cfg.compactTriggerRatio),
    contextSize - cfg.minOutputReserveTokens
  );

  const hasSys = messages[0]?.role === 'system';
  const sysMsg = hasSys ? messages[0] : null;
  const bodyOffset = hasSys ? 1 : 0;
  const alreadySummarized =
    messages[bodyOffset]?.role === 'user' &&
    typeof messages[bodyOffset].content === 'string' &&
    messages[bodyOffset].content.startsWith('[Compacted Session Summary');

  const key =
    !alreadySummarized && messages.length > bodyOffset
      ? `${contextSize}:${hasTools ? 1 : 0}:${hasSys ? messageFp(sysMsg).fp + ':' : ''}${messageFp(messages[bodyOffset]).fp}`
      : null;

  if (key && !opts.force) {
    const cp = stableCheckpoints.get(key);
    if (cp && messages.length > cp.cutIdx && evictedMatches(messages, bodyOffset, cp.cutIdx, cp)) {
      let est = (hasTools ? cfg.toolSchemaTokens : 0)
        + (hasSys ? messageFp(sysMsg).tokens : 0)
        + cp.summaryTokens;
      for (let i = cp.cutIdx; i < messages.length; i++) est += messageFp(messages[i]).tokens;
      if (est < compactTrigger) {
        setStableCheckpoint(key, cp);
        const tailLen = messages.length - cp.cutIdx;
        const reused = new Array((hasSys ? 3 : 2) + tailLen);
        let k = 0;
        if (hasSys) reused[k++] = sysMsg;
        reused[k++] = cp.summaryUser;
        reused[k++] = cp.summaryAck;
        for (let i = cp.cutIdx; i < messages.length; i++) reused[k++] = messages[i];
        return {
          messages: reused,
          compacted: false,
          reusedCheckpoint: true,
          clearedCount: 0,
          freedTokens: 0,
          estimatedTokens: est,
        };
      }
    }
  }

  const res = await compactHistory(messages, {
    ...opts,
    contextSize,
    hasTools,
    compactTriggerRatio: cfg.compactTriggerRatio,
    maxUncompactedUserTurns: cfg.maxUncompactedUserTurns,
  });

  if (key && res.compacted && res.evictedCount > 0) {
    const cutIdx = bodyOffset + res.evictedCount;
    const summaryUser = res.messages[bodyOffset];
    const summaryAck = res.messages[bodyOffset + 1];
    if (summaryUser && summaryAck && cutIdx < messages.length) {
      const evictedLen = cutIdx - bodyOffset;
      const evictedRefs = new Array(evictedLen);
      const evictedFps = new Array(evictedLen);
      for (let i = 0; i < evictedLen; i++) {
        const m = messages[bodyOffset + i];
        evictedRefs[i] = m;
        evictedFps[i] = messageFp(m).fp;
      }
      setStableCheckpoint(key, {
        cutIdx,
        evictedRefs,
        evictedFps,
        summaryUser,
        summaryAck,
        summaryTokens: estimateMessageTokens(summaryUser) + estimateMessageTokens(summaryAck),
      });
    }
  }

  return res;
}

function resetStableCheckpoints() {
  stableCheckpoints.clear();
}

module.exports = {
  DEFAULT_CONFIG,
  estimateStringTokens,
  estimateMessageTokens,
  estimatePromptTokens,
  summarizeToolOutput,
  clearOlderToolResults,
  buildStructuredDigest,
  compactHistory,
  compactHistoryStable,
  resetStableCheckpoints,
};
