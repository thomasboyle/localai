'use strict';
const http = require('node:http');

const MAX_PARALLEL_SLOTS = 32;
const MAX_MODE_C_WORKERS = 6;

function extractUserText(messages) {
  if (!Array.isArray(messages) || messages.length === 0) return '';
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (!m || m.role !== 'user') continue;
    if (typeof m.content === 'string') return m.content.trim();
    if (Array.isArray(m.content)) {
      return m.content
        .filter((p) => p && p.type === 'text' && typeof p.text === 'string')
        .map((p) => p.text)
        .join('\n')
        .trim();
    }
  }
  return '';
}

function buildRangeShards(start, end, maxBranches) {
  const lo = Math.min(start, end);
  const hi = Math.max(start, end);
  const total = hi - lo + 1;
  if (total <= 1) return [{ start: lo, end: hi }];
  const maxW = Math.max(1, Math.min(MAX_PARALLEL_SLOTS, Number(maxBranches) || 32));
  // Keep shards balanced with >= 2 items/shard unless total is already <= maxW and >= 8.
  const targetW = total >= maxW * 2 ? maxW : Math.min(maxW, Math.max(2, Math.floor(total / 2)));
  const w = Math.max(2, Math.min(targetW, total));
  const base = Math.floor(total / w);
  const rem = total % w;
  const shards = [];
  let cur = lo;
  for (let i = 0; i < w; i++) {
    const len = base + (i < rem ? 1 : 0);
    shards.push({ start: cur, end: cur + len - 1 });
    cur += len;
  }
  return shards;
}

function parseNumberedHeadings(text, maxCount = 24) {
  if (typeof text !== 'string' || !text.trim()) return [];
  // Strip any <think>...</think> reasoning wrapper if the model emitted one.
  const cleaned = text.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
  const lines = cleaned.split(/\r?\n/);
  const out = [];
  const seen = new Set();
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    const m = /^(?:\d+[.)]\s+|[-*•]\s+|#{1,4}\s+)(.+)$/.exec(line);
    if (!m) continue;
    const title = m[1]
      .replace(/^[*_`#]+|[*_`#]+$/g, '')
      .replace(/\s+/g, ' ')
      .trim();
    if (title.length < 2 || title.length > 120) continue;
    const key = title.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(title);
    if (out.length >= maxCount) break;
  }
  return out;
}

function classifyPrompt(payload, opts = {}) {
  const enabled = opts.enabled !== false && payload && payload.twil_parallel !== false && payload.twil_parallel !== 'off';
  if (!enabled) return { mode: 'D', reason: 'disabled' };

  const maxSlots = Math.max(1, Math.min(MAX_PARALLEL_SLOTS, Number(opts.maxSlots) || MAX_PARALLEL_SLOTS));
  if (maxSlots < 4) return { mode: 'D', reason: 'insufficient_slots' };
  if (Array.isArray(payload.tools) && payload.tools.length > 0) return { mode: 'D', reason: 'tool_calling' };
  if (payload.response_format && payload.response_format.type && payload.response_format.type !== 'text') {
    return { mode: 'D', reason: 'structured_response_format' };
  }

  const maxTokens = Number(payload.max_tokens || 1024);
  if (Number.isFinite(maxTokens) && maxTokens < 160) return { mode: 'D', reason: 'short_max_tokens' };

  const userText = extractUserText(payload.messages);
  if (userText.length < 18) return { mode: 'D', reason: 'short_prompt' };

  const forceMode = typeof payload.twil_parallel === 'string' ? payload.twil_parallel.toLowerCase() : null;
  if (forceMode === 'serial' || forceMode === 'd') return { mode: 'D', reason: 'forced_serial' };

  if (!forceMode && /\b(in one sentence|one word|yes or no|single word|briefly|tl;?dr)\b/i.test(userText)) {
    return { mode: 'D', reason: 'atomic_answer_requested' };
  }

  // Mode A: Zero-Skeleton Structural Partition (explicit numeric range or N-item enumeration).
  const rangeMatch = /\b(?:from\s+)?(\d{1,5})\s*(?:through|to|thru|\.\.|-|–)\s*(\d{1,5})\b/i.exec(userText);
  if (rangeMatch && /\b(list|print|output|enumerate|squares|cubes|primes|table|numbers|integers|items|rows|entries|values)\b/i.test(userText)) {
    const start = Number(rangeMatch[1]);
    const end = Number(rangeMatch[2]);
    const span = Math.abs(end - start) + 1;
    if (Number.isInteger(start) && Number.isInteger(end) && span >= 8 && span <= 10000) {
      const shards = buildRangeShards(start, end, maxSlots);
      return {
        mode: 'A',
        reason: 'range_enumeration',
        kind: 'range',
        start: Math.min(start, end),
        end: Math.max(start, end),
        branches: shards.length,
        shards,
      };
    }
  }

  const countListMatch = /\b(?:list|write|generate|give(?:\s+me)?|create|provide)\s+(\d{1,3})\s+(?:distinct\s+|unique\s+|different\s+)?([a-z][a-z0-9\s-]{2,40})/i.exec(userText);
  if (countListMatch) {
    const count = Number(countListMatch[1]);
    if (Number.isInteger(count) && count >= 8 && count <= 500) {
      const shards = buildRangeShards(1, count, maxSlots);
      return {
        mode: 'A',
        reason: 'counted_enumeration',
        kind: 'count_list',
        start: 1,
        end: count,
        branches: shards.length,
        shards,
      };
    }
  }

  // Mode B: Hierarchical Tree Fork (1->4->16/24 for long-form, 1->8 for medium).
  // Check structured guide/implementation prompts before Mode C so prompts like
  // "Implement merge sort and explain its complexity and practical tradeoffs" get full Mode B fan-out.
  const structuredHint = forceMode === 'tree' || forceMode === 'b' ||
    /\b(explain|detailed|guide|tutorial|implement|compare|contrast|architecture|how\s+\w+\s+works?|how\s+\w+\s+form|step[- ]by[- ]step|overview|deep dive|essay|report|walkthrough|complexity)\b/i.test(userText);

  // Mode C: Role-Locked Collaborative Reasoning (capped at W <= 6 for 8B coherence).
  const collaborativeHint = forceMode === 'collaborative' || forceMode === 'c' ||
    (!structuredHint && /\b(prove|proof|debug|root cause|diagnose|audit|security review|derive|verify)\b/i.test(userText)) ||
    /\b(prove\s+why|mathematical\s+proof|debug\s+this|root\s+cause|security\s+audit)\b/i.test(userText);
  if (collaborativeHint && maxTokens >= 512) {
    const workers = Math.min(maxSlots, MAX_MODE_C_WORKERS, 4);
    return {
      mode: 'C',
      reason: forceMode ? 'forced_collaborative' : 'collaborative_reasoning',
      branches: workers,
      roles: [
        { title: 'Primary Analysis & Derivation', focus: 'Provide the main step-by-step derivation, core mechanism, or primary solution clearly and accurately.' },
        { title: 'Verification & Edge Cases', focus: 'Verify correctness, check boundary/failure cases, and highlight subtle pitfalls or counterexamples.' },
        { title: 'Tradeoffs & Alternatives', focus: 'Compare alternative approaches, complexity/performance tradeoffs, and design constraints.' },
        { title: 'Concrete Implementation & Summary', focus: 'Provide the clean, actionable conclusion or concrete implementation tying the solution together.' },
      ].slice(0, workers),
    };
  }

  if (structuredHint || maxTokens >= 512) {
    // Prefer J_TILE-aligned branch counts (8, 16, 24) to maximize GP104 DP4A efficiency.
    let targetBranches = 8;
    let twoLevel = false;
    if (maxTokens >= 2048 && maxSlots >= 24) {
      targetBranches = 24;
      twoLevel = true;
    } else if (maxTokens >= 1024 && maxSlots >= 16) {
      targetBranches = 16;
      twoLevel = true;
    } else {
      targetBranches = Math.min(maxSlots, 8);
      twoLevel = false;
    }
    return {
      mode: 'B',
      reason: structuredHint ? 'structured_long_form' : 'long_max_tokens',
      branches: targetBranches,
      twoLevel,
      pillars: twoLevel ? 4 : targetBranches,
      subPerPillar: twoLevel ? Math.max(2, Math.floor(targetBranches / 4)) : 1,
    };
  }

  return { mode: 'D', reason: 'default_serial' };
}

function buildBaseMessages(payload) {
  return Array.isArray(payload.messages)
    ? payload.messages.map((m) => ({ ...m }))
    : [];
}

function copySamplingParams(payload, overrides = {}) {
  const out = {
    model: payload.model,
    temperature: payload.temperature,
    top_p: payload.top_p,
    top_k: payload.top_k,
    min_p: payload.min_p,
    repeat_penalty: payload.repeat_penalty,
    presence_penalty: payload.presence_penalty,
    seed: payload.seed,
    cache_prompt: true,
    timings_per_token: true,
    stream_options: { include_usage: true },
    reasoning_budget: 0,
    reasoning_budget_tokens: 0,
    chat_template_kwargs: { enable_thinking: false },
    ...overrides,
  };
  for (const k of Object.keys(out)) {
    if (out[k] === undefined) delete out[k];
  }
  return out;
}

function copyCompletionParams(payload, overrides = {}) {
  const out = {
    temperature: payload.temperature,
    top_p: payload.top_p,
    top_k: payload.top_k,
    min_p: payload.min_p,
    repeat_penalty: payload.repeat_penalty,
    presence_penalty: payload.presence_penalty,
    seed: payload.seed,
    cache_prompt: true,
    timings_per_token: true,
    ...overrides,
  };
  for (const k of Object.keys(out)) {
    if (out[k] === undefined) delete out[k];
  }
  return out;
}

function requestUpstreamCompletion({ host = '127.0.0.1', port, endpoint = '/v1/chat/completions', body, signal, onDelta }) {
  return new Promise((resolve, reject) => {
    const rawBody = JSON.stringify(body);
    const streaming = body.stream === true;
    const isRawCompletion = endpoint === '/completion';
    let settled = false;
    const finish = (err, val) => {
      if (settled) return;
      settled = true;
      if (err) reject(err);
      else resolve(val);
    };

    const req = http.request(
      {
        hostname: host,
        port,
        path: endpoint,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json; charset=utf-8',
          'Content-Length': Buffer.byteLength(rawBody),
          Accept: streaming ? 'text/event-stream' : 'application/json',
        },
        timeout: 600000,
      },
      (res) => {
        if ((res.statusCode || 500) >= 400) {
          const errChunks = [];
          res.on('data', (c) => errChunks.push(c));
          res.on('end', () => finish(new Error(`upstream ${res.statusCode}: ${Buffer.concat(errChunks).toString('utf8').slice(0, 300)}`)));
          return;
        }

        if (!streaming) {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () => {
            try {
              const json = JSON.parse(Buffer.concat(chunks).toString('utf8'));
              const content = isRawCompletion
                ? (typeof json.content === 'string' ? json.content : '')
                : (json.choices?.[0]?.message?.content || '');
              const tokens = Number(json.timings?.predicted_n ?? json.tokens_predicted ?? json.usage?.completion_tokens ?? 0);
              const predictedMs = Number(json.timings?.predicted_ms ?? 0);
              const promptMs = Number(json.timings?.prompt_ms ?? 0);
              const promptTokens = Number(json.timings?.prompt_n ?? json.tokens_evaluated ?? json.usage?.prompt_tokens ?? 0);
              finish(null, { content, tokens, predictedMs, promptMs, promptTokens, raw: json });
            } catch (e) {
              finish(e);
            }
          });
          res.on('error', (e) => finish(e));
          return;
        }

        let buf = '';
        let fullText = '';
        let tokens = 0;
        let predictedMs = 0;
        let promptMs = 0;
        let promptTokens = 0;

        const processLine = (line) => {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data:')) return;
          const dataStr = trimmed.slice(5).trim();
          if (!dataStr || dataStr === '[DONE]') return;
          let obj;
          try {
            obj = JSON.parse(dataStr);
          } catch {
            return;
          }
          const delta = isRawCompletion ? obj.content : obj.choices?.[0]?.delta?.content;
          if (typeof delta === 'string' && delta.length > 0) {
            fullText += delta;
            if (onDelta) onDelta(delta);
          }
          if (obj.timings) {
            if (Number.isFinite(obj.timings.predicted_n)) tokens = obj.timings.predicted_n;
            if (Number.isFinite(obj.timings.predicted_ms)) predictedMs = obj.timings.predicted_ms;
            if (Number.isFinite(obj.timings.prompt_ms)) promptMs = obj.timings.prompt_ms;
            if (Number.isFinite(obj.timings.prompt_n)) promptTokens = obj.timings.prompt_n;
          }
          if (isRawCompletion) {
            if (!tokens && Number.isFinite(obj.tokens_predicted)) tokens = obj.tokens_predicted;
            if (!promptTokens && Number.isFinite(obj.tokens_evaluated)) promptTokens = obj.tokens_evaluated;
          }
          if (obj.usage) {
            if (!tokens && Number.isFinite(obj.usage.completion_tokens)) tokens = obj.usage.completion_tokens;
            if (!promptTokens && Number.isFinite(obj.usage.prompt_tokens)) promptTokens = obj.usage.prompt_tokens;
          }
        };

        res.on('data', (chunk) => {
          buf += chunk.toString('utf8');
          let nl;
          while ((nl = buf.indexOf('\n')) !== -1) {
            const line = buf.slice(0, nl);
            buf = buf.slice(nl + 1);
            processLine(line);
          }
        });
        res.on('end', () => {
          if (buf.trim()) processLine(buf);
          if (!tokens && fullText.length > 0) {
            tokens = Math.max(1, Math.round(fullText.length / 4));
          }
          finish(null, { content: fullText, tokens, predictedMs, promptMs, promptTokens });
        });
        res.on('error', (e) => finish(e));
      }
    );

    const onAbort = () => {
      try {
        req.destroy();
      } catch {
        /* */
      }
      finish(new Error('aborted'));
    };
    if (signal) {
      if (signal.aborted) return onAbort();
      signal.addEventListener('abort', onAbort, { once: true });
      req.on('close', () => signal.removeEventListener('abort', onAbort));
    }

    req.on('error', (e) => finish(e));
    req.write(rawBody);
    req.end();
  });
}

function makeSseChunk(id, model, delta, finishReason = null, extra = null) {
  const obj = {
    id,
    object: 'chat.completion.chunk',
    created: Math.floor(Date.now() / 1000),
    model: model || 'twil-8b',
    choices: [{ index: 0, delta, finish_reason: finishReason }],
  };
  if (extra) Object.assign(obj, extra);
  return `data: ${JSON.stringify(obj)}\n\n`;
}

// Run W branches concurrently on llama-server (-np 32 -kvu), streaming branch 0 live and
// flushing branches 1..W-1 in strict logical order the instant their predecessor finishes.
async function runOrderedParallelBranches({ host, port, branchSpecs, stream, res, id, model, signal, compactionEvent }) {
  const n = branchSpecs.length;
  const buffers = Array.from({ length: n }, () => []);
  const done = new Array(n).fill(false);
  const headerEmitted = new Array(n).fill(false);
  let activeIndex = 0;
  let headersSent = false;

  const ensureSseHeaders = () => {
    if (!stream || headersSent) return;
    headersSent = true;
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Accel-Buffering': 'no',
    });
    if (compactionEvent) {
      res.write(`data: ${JSON.stringify(compactionEvent)}\n\n`);
    }
  };

  const emitText = (text) => {
    if (!stream || !text) return;
    ensureSseHeaders();
    res.write(makeSseChunk(id, model, { content: text }, null));
  };

  const flushReady = () => {
    while (activeIndex < n) {
      const spec = branchSpecs[activeIndex];
      if (!headerEmitted[activeIndex] && spec.prefixText) {
        headerEmitted[activeIndex] = true;
        emitText(spec.prefixText);
      }
      if (buffers[activeIndex].length > 0) {
        const joined = buffers[activeIndex].join('');
        buffers[activeIndex].length = 0;
        emitText(joined);
      }
      if (!done[activeIndex]) break;
      if (spec.suffixText) emitText(spec.suffixText);
      activeIndex++;
    }
  };

  const t0 = performance.now();
  const promises = branchSpecs.map((spec, idx) =>
    requestUpstreamCompletion({
      host,
      port,
      endpoint: spec.endpoint || '/v1/chat/completions',
      body: { ...spec.body, stream },
      signal,
      onDelta: stream
        ? (delta) => {
            if (idx === activeIndex) {
              if (!headerEmitted[idx] && spec.prefixText) {
                headerEmitted[idx] = true;
                emitText(spec.prefixText);
              }
              emitText(delta);
            } else {
              buffers[idx].push(delta);
            }
          }
        : null,
    }).then((result) => {
      done[idx] = true;
      if (stream) flushReady();
      return result;
    })
  );

  const results = await Promise.all(promises);
  if (stream) flushReady();
  const parallelMs = Math.max(0.01, performance.now() - t0);
  return { results, parallelMs, headersSent };
}

async function generateModeBHeadings({ host, port, baseMessages, userText, useRaw, payload, plan, signal }) {
  const tSkel0 = performance.now();
  const l1Prompt = plan.twoLevel
    ? `List ${plan.pillars} short numbered major sections (2-4 words each), one per line only.`
    : `List ${plan.branches} short numbered sections (2-4 words each), one per line only.`;

  const l1Req = useRaw
    ? {
        endpoint: '/completion',
        body: copyCompletionParams(payload, {
          prompt: `Topic: ${userText}\n${l1Prompt}\n1. `,
          n_predict: plan.twoLevel ? 32 : 72,
          temperature: Math.min(Number(payload.temperature ?? 0.7), 0.3),
          stop: ['\n\n'],
          stream: false,
        }),
      }
    : {
        endpoint: '/v1/chat/completions',
        body: copySamplingParams(payload, {
          messages: [...baseMessages, { role: 'user', content: l1Prompt }],
          max_tokens: plan.twoLevel ? 32 : 72,
          temperature: Math.min(Number(payload.temperature ?? 0.7), 0.3),
          stream: false,
        }),
      };

  const l1Res = await requestUpstreamCompletion({ host, port, ...l1Req, signal });
  const l1Text = useRaw ? `1. ${l1Res.content}` : l1Res.content;
  const pillars = parseNumberedHeadings(l1Text, plan.twoLevel ? plan.pillars : plan.branches);
  let totalSkeletonTokens = l1Res.tokens || 0;

  if (!plan.twoLevel || pillars.length < 3) {
    const skeletonMs = performance.now() - tSkel0;
    return { headings: pillars, skeletonMs, skeletonTokens: totalSkeletonTokens, outlineText: l1Text };
  }

  // Level-2 (B=4 concurrent): expand each major pillar into balanced sub-headings in one batched pass.
  const subCount = plan.subPerPillar;
  const l2Promises = pillars.map((pillar, idx) => {
    const l2Prompt = `List ${subCount} short numbered sub-headings (2-4 words each) for section ${idx + 1} ("${pillar}"), one per line only.`;
    const reqSpec = useRaw
      ? {
          endpoint: '/completion',
          body: copyCompletionParams(payload, {
            prompt: `Topic: ${userText}\nSection ${idx + 1}: ${pillar}\n${l2Prompt}\n1. `,
            n_predict: 44,
            temperature: Math.min(Number(payload.temperature ?? 0.7), 0.3),
            stop: ['\n\n'],
            stream: false,
          }),
        }
      : {
          endpoint: '/v1/chat/completions',
          body: copySamplingParams(payload, {
            messages: [...baseMessages, { role: 'user', content: l2Prompt }],
            max_tokens: 44,
            temperature: Math.min(Number(payload.temperature ?? 0.7), 0.3),
            stream: false,
          }),
        };
    return requestUpstreamCompletion({ host, port, signal, ...reqSpec });
  });

  const l2Results = await Promise.all(l2Promises);
  const headings = [];
  for (let i = 0; i < pillars.length; i++) {
    totalSkeletonTokens += l2Results[i].tokens || 0;
    const subText = useRaw ? `1. ${l2Results[i].content}` : l2Results[i].content;
    const subs = parseNumberedHeadings(subText, subCount);
    if (subs.length >= 2) {
      for (const s of subs) headings.push(`${pillars[i]} — ${s}`);
    } else {
      headings.push(pillars[i]);
    }
  }
  const skeletonMs = performance.now() - tSkel0;
  return {
    headings: headings.slice(0, plan.branches),
    skeletonMs,
    skeletonTokens: totalSkeletonTokens,
    outlineText: headings.map((h, i) => `${i + 1}. ${h}`).join('\n'),
  };
}

// Execute adaptive single-stream parallel decode. Returns { handled: false } if prompt should
// transparently fall back to normal B=1 proxyChatCompletions (never writes partial headers first).
async function runParallelChat({ host = '127.0.0.1', port, payload, req, res, compactionEvent = null, maxSlots = 32, enabled = true }) {
  const plan = classifyPrompt(payload, { enabled, maxSlots });
  if (plan.mode === 'D') {
    return { handled: false, plan };
  }

  const abortController = new AbortController();
  const onClose = () => abortController.abort();
  if (req && typeof req.on === 'function') {
    req.on('close', onClose);
  }

  const baseMessages = buildBaseMessages(payload);
  const userText = extractUserText(baseMessages);
  // Single-turn prompts use raw /completion to bypass ~80-token Jinja chat boilerplate per branch
  // (cutting 24-32x branch prefill by ~5-8x and preventing hidden <think> reasoning tokens).
  const useRaw = baseMessages.length === 1 && baseMessages[0].role === 'user' && payload.use_chat_workers !== true;
  const maxTokens = Math.max(160, Number(payload.max_tokens || 2048));
  const stream = payload.stream !== false;
  const id = `chatcmpl-twil-${Date.now()}`;
  const model = payload.model || 'twil-8b';

  try {
    let skeletonMs = 0;
    let skeletonTokens = 0;
    let branchSpecs = [];

    if (plan.mode === 'A') {
      // Zero-skeleton deterministic partition with ultra-compact per-shard prompt tokens.
      const perShardBudget = Math.max(24, Math.ceil((maxTokens * 1.2) / plan.shards.length));
      branchSpecs = plan.shards.map((shard, idx) => {
        if (useRaw) {
          const prompt = plan.kind === 'range'
            ? `${userText}\nOnly integers ${shard.start} through ${shard.end}:\n`
            : `${userText}\nOnly numbered items ${shard.start} through ${shard.end}:\n`;
          return {
            endpoint: '/completion',
            prefixText: idx === 0 ? '' : '\n',
            suffixText: '',
            body: copyCompletionParams(payload, {
              prompt,
              n_predict: perShardBudget,
              stop: ['\n\n'],
            }),
          };
        }
        const rangeInstr = plan.kind === 'range'
          ? `Only integers ${shard.start} through ${shard.end}, no intro.`
          : `Only numbered items ${shard.start} through ${shard.end}, no intro.`;
        return {
          endpoint: '/v1/chat/completions',
          prefixText: idx === 0 ? '' : '\n',
          suffixText: '',
          body: copySamplingParams(payload, {
            messages: [...baseMessages, { role: 'user', content: rangeInstr }],
            max_tokens: perShardBudget,
          }),
        };
      });
    } else if (plan.mode === 'B') {
      const skel = await generateModeBHeadings({
        host,
        port,
        baseMessages,
        userText,
        useRaw,
        payload,
        plan,
        signal: abortController.signal,
      });
      skeletonMs = skel.skeletonMs;
      skeletonTokens = skel.skeletonTokens;

      if (skel.headings.length < 2) {
        return { handled: false, plan: { ...plan, fallback: 'insufficient_headings' } };
      }

      // Pass ONLY the branch's own heading (+ prior heading for continuity) instead of pasting
      // all 24 headings into every branch — slashes parallel branch prefill by ~8-10x!
      const perSectionBudget = Math.max(48, Math.ceil((maxTokens * 1.15) / skel.headings.length));
      const userStops = Array.isArray(payload.stop) ? payload.stop : (typeof payload.stop === 'string' ? [payload.stop] : []);
      const stops = [...new Set([...userStops, '\n## ', '\n# '])];

      branchSpecs = skel.headings.map((heading, idx) => {
        const prev = idx > 0 ? ` (after "${skel.headings[idx - 1]}")` : '';
        if (useRaw) {
          return {
            endpoint: '/completion',
            prefixText: `${idx === 0 ? '' : '\n\n'}## ${idx + 1}. ${heading}\n\n`,
            suffixText: '',
            body: copyCompletionParams(payload, {
              prompt: `Request: ${userText}\nWrite section ${idx + 1}${prev} concisely:\n\n## ${idx + 1}. ${heading}\n\n`,
              n_predict: perSectionBudget,
              stop: stops,
            }),
          };
        }
        return {
          endpoint: '/v1/chat/completions',
          prefixText: `${idx === 0 ? '' : '\n\n'}## ${idx + 1}. ${heading}\n\n`,
          suffixText: '',
          body: copySamplingParams(payload, {
            messages: [
              ...baseMessages,
              {
                role: 'user',
                content: `Write ONLY section ${idx + 1} ("${heading}")${prev} in ~${Math.max(35, Math.round(perSectionBudget * 0.7))} words. No heading.`,
              },
            ],
            max_tokens: perSectionBudget,
            stop: stops,
          }),
        };
      });
    } else if (plan.mode === 'C') {
      // Role-Locked Collaborative Reasoning (W <= 6 for 8B coherence).
      const perRoleBudget = Math.max(96, Math.ceil((maxTokens * 1.15) / plan.roles.length));
      const userStops = Array.isArray(payload.stop) ? payload.stop : (typeof payload.stop === 'string' ? [payload.stop] : []);
      const stops = [...new Set([...userStops, '\n## '])];
      branchSpecs = plan.roles.map((role, idx) => ({
        prefixText: `${idx === 0 ? '' : '\n\n'}## ${role.title}\n\n`,
        suffixText: '',
        body: copySamplingParams(payload, {
          messages: [
            ...baseMessages,
            {
              role: 'user',
              content: `Role: ${role.title}. ${role.focus} Write ONLY this section cleanly without repeating the heading.`,
            },
          ],
          max_tokens: perRoleBudget,
          stop: stops,
        }),
      }));
    }

    const { results, parallelMs } = await runOrderedParallelBranches({
      host,
      port,
      branchSpecs,
      stream,
      res,
      id,
      model,
      signal: abortController.signal,
      compactionEvent,
    });

    const parallelTokens = results.reduce((sum, r) => sum + (r.tokens || 0), 0);
    const totalTokens = parallelTokens + (plan.mode === 'B' ? Math.round(skeletonTokens * 0.5) : 0);
    const maxPredMs = results.reduce((mx, r) => Math.max(mx, Number(r.predictedMs || 0)), 0);
    const maxPromptMs = results.reduce((mx, r) => Math.max(mx, Number(r.promptMs || 0)), 0);
    const decodeWindowMs = maxPredMs > 0 ? Math.min(parallelMs, maxPredMs) : parallelMs;
    const prefillWindowMs = Math.max(0, parallelMs - decodeWindowMs);
    const totalWallMs = Math.max(0.01, skeletonMs + parallelMs);
    const effectiveTps = totalTokens / (totalWallMs / 1000);
    const parallelTps = parallelTokens / (parallelMs / 1000);
    const decodeTps = parallelTokens / (Math.max(0.01, decodeWindowMs) / 1000);
    const promptTokens = results.reduce((sum, r) => sum + (r.promptTokens || 0), 0);

    const twilMeta = {
      mode: plan.mode,
      reason: plan.reason,
      branches: branchSpecs.length,
      skeleton_ms: Number(skeletonMs.toFixed(2)),
      prefill_ms: Number(prefillWindowMs.toFixed(2)),
      max_branch_prompt_ms: Number(maxPromptMs.toFixed(2)),
      decode_ms: Number(decodeWindowMs.toFixed(2)),
      parallel_ms: Number(parallelMs.toFixed(2)),
      total_ms: Number(totalWallMs.toFixed(2)),
      parallel_tokens: parallelTokens,
      prompt_tokens_total: promptTokens,
      decode_tps: Number(decodeTps.toFixed(2)),
      parallel_tps: Number(parallelTps.toFixed(2)),
      effective_tps: Number(effectiveTps.toFixed(2)),
    };

    const timings = {
      predicted_n: totalTokens,
      predicted_ms: totalWallMs,
      predicted_per_second: effectiveTps,
      decode_ms: decodeWindowMs,
      decode_per_second: decodeTps,
      prompt_n: promptTokens,
    };
    const usage = {
      prompt_tokens: promptTokens,
      completion_tokens: totalTokens,
      total_tokens: promptTokens + totalTokens,
    };

    if (stream) {
      if (!res.headersSent) {
        res.writeHead(200, {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-store',
          'X-Accel-Buffering': 'no',
        });
      }
      res.write(makeSseChunk(id, model, {}, 'stop', { usage, timings, twil_parallel: twilMeta }));
      res.write('data: [DONE]\n\n');
      res.end();
    } else {
      const fullContent = branchSpecs
        .map((spec, idx) => `${spec.prefixText || ''}${(results[idx]?.content || '').trim()}${spec.suffixText || ''}`)
        .join('');
      const body = JSON.stringify({
        id,
        object: 'chat.completion',
        created: Math.floor(Date.now() / 1000),
        model,
        choices: [{ index: 0, message: { role: 'assistant', content: fullContent }, finish_reason: 'stop' }],
        usage,
        timings,
        twil_parallel: twilMeta,
      });
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(body);
    }

    return { handled: true, plan, twilMeta, timings };
  } catch (err) {
    if (abortController.signal.aborted) {
      try {
        if (!res.writableEnded) res.end();
      } catch {
        /* */
      }
      return { handled: true, aborted: true, plan };
    }
    if (!res.headersSent) {
      return { handled: false, error: err, plan };
    }
    try {
      res.end();
    } catch {
      /* */
    }
    return { handled: true, error: err, plan };
  } finally {
    if (req && typeof req.removeListener === 'function') {
      req.removeListener('close', onClose);
    }
  }
}

module.exports = {
  classifyPrompt,
  buildRangeShards,
  parseNumberedHeadings,
  runParallelChat,
};
