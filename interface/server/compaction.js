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
  const firstLine = raw.split(/\r?\n/)[0].slice(0, 140);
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
  const cfg = { ...DEFAULT_CONFIG, ...opts };
  const contextSize = Number(opts.contextSize || 8192);
  const hasTools = Boolean(opts.hasTools);
  const force = Boolean(opts.force);
  const triggerTokens = Math.min(
    Math.floor(contextSize * cfg.toolClearTriggerRatio),
    contextSize - cfg.minOutputReserveTokens
  );

  // Map tool_call_id -> tool name from assistant tool_calls
  const callNameById = new Map();
  for (const m of messages) {
    if (Array.isArray(m.tool_calls)) {
      for (const tc of m.tool_calls) {
        if (tc.id && tc.function?.name) callNameById.set(tc.id, tc.function.name);
      }
    }
  }

  // Always clear `reasoning_content` on assistant messages from earlier turns/iterations
  // (Anthropic thinking-block clearing: reasoning from prior steps isn't needed once the action was taken)
  let freedThinkingTokens = 0;
  const out = messages.map((m, idx) => {
    const isLastAssistant = idx === messages.length - 1 && m.role === 'assistant';
    if (m.reasoning_content && !isLastAssistant) {
      freedThinkingTokens += estimateStringTokens(m.reasoning_content);
      const copy = { ...m };
      delete copy.reasoning_content;
      return copy;
    }
    return m;
  });

  const currentTokens = opts.lastPromptTokens
    ? Math.max(opts.lastPromptTokens - freedThinkingTokens, estimatePromptTokens(out, hasTools, cfg))
    : estimatePromptTokens(out, hasTools, cfg);

  if (!force && currentTokens < triggerTokens) {
    return { messages: out, clearedCount: 0, freedTokens: freedThinkingTokens, estimatedTokens: currentTokens };
  }

  // Find all eligible `role: 'tool'` indices
  const toolIndices = [];
  for (let i = 0; i < out.length; i++) {
    const m = out[i];
    if (m.role === 'tool' && !m._cleared) {
      const toolName = callNameById.get(m.tool_call_id) || '';
      if (!cfg.excludeTools.has(toolName)) toolIndices.push(i);
    }
  }

  const keep = force ? Math.min(1, cfg.keepToolUses) : cfg.keepToolUses;
  const toClear = toolIndices.slice(0, Math.max(0, toolIndices.length - keep));
  if (!toClear.length) {
    return { messages: out, clearedCount: 0, freedTokens: freedThinkingTokens, estimatedTokens: currentTokens };
  }

  // Calculate potential savings first (`clear_at_least` check for KV cache stability)
  let potentialSavings = 0;
  const replacements = new Map();
  for (const idx of toClear) {
    const m = out[idx];
    const toolName = callNameById.get(m.tool_call_id) || '';
    const beforeToks = estimateStringTokens(m.content);
    const summary = summarizeToolOutput(toolName, m.content);
    const afterToks = estimateStringTokens(summary);
    if (beforeToks > afterToks + 15) {
      potentialSavings += (beforeToks - afterToks);
      replacements.set(idx, summary);
    }
  }

  if (!force && potentialSavings < cfg.clearAtLeastTokens) {
    return { messages: out, clearedCount: 0, freedTokens: freedThinkingTokens, estimatedTokens: currentTokens };
  }

  for (const [idx, summary] of replacements.entries()) {
    out[idx] = { ...out[idx], content: summary, _cleared: true };
  }

  const afterTokens = Math.max(0, currentTokens - potentialSavings);
  return {
    messages: out,
    clearedCount: replacements.size,
    freedTokens: freedThinkingTokens + potentialSavings,
    estimatedTokens: afterTokens,
  };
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

  for (const m of evictedMessages) {
    if (m.role === 'user' && m.content) {
      const text = typeof m.content === 'string'
        ? m.content
        : m.content.filter((p) => p.type === 'text').map((p) => p.text).join(' ');
      const clean = text.replace(/\s+/g, ' ').trim();
      if (clean && !clean.startsWith('[Compacted Session Summary]')) {
        goals.push(clean.slice(0, 200));
      }
    } else if (m.role === 'assistant') {
      if (Array.isArray(m.tool_calls)) {
        for (const tc of m.tool_calls) {
          const name = tc.function?.name || 'tool';
          let argSummary = '';
          try {
            const a = JSON.parse(tc.function?.arguments || '{}');
            argSummary = a.path || a.paths || a.command || a.name || a.pattern || '';
            if (typeof argSummary !== 'string') argSummary = JSON.stringify(argSummary);
          } catch { /* */ }
          actions.push(`${name}(${String(argSummary).slice(0, 80)})`);
        }
      }
      if (Array.isArray(m.tools || m.toolEvents)) {
        for (const t of (m.tools || m.toolEvents)) {
          const name = t.name || 'tool';
          const target = t.args?.path || t.args?.paths || t.args?.command || t.args?.name || '';
          const st = t.status || '';
          actions.push(`${name}(${String(target).slice(0, 70)}) -> ${st}`);
        }
      }
      if (m.content && typeof m.content === 'string') {
        let rawText = m.content;
        const toolsMatch = rawText.match(/^\[Tools run:\s*([^\]]+)\]\s*/);
        if (toolsMatch) {
          for (const part of toolsMatch[1].split(/,\s*/)) {
            if (part.trim()) actions.push(part.trim());
          }
          rawText = rawText.slice(toolsMatch[0].length);
        }
        // Strip fenced code blocks from outcome prose so the summary captures decisions/facts, not raw code
        const withoutCode = rawText.replace(/```[\s\S]*?```/g, '[code block]').replace(/\s+/g, ' ').trim();
        if (withoutCode && withoutCode !== '(tool iteration cap reached)') {
          findings.push(withoutCode.slice(0, 220));
        }
      }
    } else if (m.role === 'tool' && m.content) {
      const s = summarizeToolOutput('tool', m.content);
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
  if (actions.length) lines.push(`Tools & files touched: ${[...new Set(actions)].slice(-10).join('; ')}`);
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
  const cleared = clearOlderToolResults(messages, { ...opts, force });
  let msgs = cleared.messages;

  const compactTrigger = Math.min(
    Math.floor(contextSize * cfg.compactTriggerRatio),
    contextSize - cfg.minOutputReserveTokens
  );

  const sysMsg = msgs[0]?.role === 'system' ? msgs[0] : null;
  const body = sysMsg ? msgs.slice(1) : msgs.slice();

  // Extract existing compaction summary if index 0 of body is already a summary
  let priorSummary = '';
  let startIdx = 0;
  if (body[0]?.role === 'user' && typeof body[0].content === 'string' && body[0].content.startsWith('[Compacted Session Summary')) {
    priorSummary = body[0].content;
    startIdx = 1;
    if (body[1]?.role === 'assistant' && body[1]._compactionAck) startIdx = 2;
  }

  // Locate user turn boundaries so we never split a user->assistant->tool chain mid-turn
  const userTurnStarts = [];
  for (let i = startIdx; i < body.length; i++) {
    if (body[i].role === 'user') userTurnStarts.push(i);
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
    // Only 1-2 user turns exist; if still over budget (e.g. a huge single message or long tool chain),
    // aggressively clear all but the very last tool result and truncate oversized single messages.
    const aggressive = clearOlderToolResults(msgs, { ...opts, force: true, keepToolUses: 1 });
    return {
      messages: aggressive.messages,
      compacted: false,
      clearedCount: cleared.clearedCount + aggressive.clearedCount,
      freedTokens: cleared.freedTokens + aggressive.freedTokens,
      estimatedTokens: aggressive.estimatedTokens,
    };
  }

  const cutIdx = userTurnStarts[userTurnStarts.length - retainTurns];
  const evicted = body.slice(startIdx, cutIdx);
  const retained = body.slice(cutIdx);

  let summaryText = buildStructuredDigest(evicted, priorSummary);
  if (typeof opts.llmSummarize === 'function') {
    try {
      const llmText = await opts.llmSummarize(summaryText);
      if (llmText && llmText.trim()) {
        summaryText = `[Compacted Session Summary — earlier turns summarized to preserve context]\n${llmText.trim()}`;
      }
    } catch { /* keep deterministic structured digest */ }
  }

  const summaryPair = [
    { role: 'user', content: summaryText, _compactionSummary: true },
    { role: 'assistant', content: 'Understood. Continuing from the compacted session summary.', _compactionAck: true },
  ];

  const nextMsgs = [
    ...(sysMsg ? [sysMsg] : []),
    ...summaryPair,
    ...retained,
  ];
  const beforeTokens = cleared.estimatedTokens + cleared.freedTokens;
  const afterTokens = estimatePromptTokens(nextMsgs, hasTools, cfg);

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

module.exports = {
  DEFAULT_CONFIG,
  estimateStringTokens,
  estimateMessageTokens,
  estimatePromptTokens,
  summarizeToolOutput,
  clearOlderToolResults,
  buildStructuredDigest,
  compactHistory,
};
