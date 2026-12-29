'use strict';
const http = require('http');
const fs = require('fs');
const path = require('path');
const { URL } = require('url');
const crypto = require('crypto');

const { PUBLIC, ensureDirs, DATA, REPO_ROOT } = require('./paths');
const settingsStore = require('./settings');
const chats = require('./chats');
const models = require('./models');
const llama = require('./llama');
const presence = require('./presence');
const { applyThinkingParams, budgetFor } = require('./reasoning');
const compaction = require('./compaction');
const { buildDatetimeBlock } = require('./datetime');
const { AgentBridge } = require('./agentBridge');
const { NexusManager } = require('./nexus');
const prhVision = require('./prhVision');
const agentBridge = new AgentBridge();
const nexus = new NexusManager();

ensureDirs();

function lastUserText(messages) {
  if (!Array.isArray(messages)) return '';
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (!m || m.role !== 'user') continue;
    if (typeof m.content === 'string') return m.content;
    if (Array.isArray(m.content)) {
      return m.content.map((part) => (part && part.text) || '').filter(Boolean).join('\n');
    }
    return String(m.content || '');
  }
  return '';
}

function userMessageCount(messages) {
  return Array.isArray(messages) ? messages.filter((m) => m && m.role === 'user').length : 0;
}

function historyBeforeLastUser(messages) {
  if (!Array.isArray(messages) || messages.length <= 1) return [];
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i] && messages[i].role === 'user') {
      return messages.slice(0, i);
    }
  }
  return [];
}

function harnessName() {
  return agentBridge.status.live ? 'live.py' : 'agent.py';
}

function scheduleAgentWarmup(s, { force = false } = {}) {
  if (!s || !s.mcp_enabled || process.env.LOCALAI_DISABLE_WARMUP === '1') return;
  if (!llama.status().ready) return;
  const simulate = Boolean(s.mcp_bridge_simulate) || process.env.LOCALAI_AGENT_SIMULATE === '1';
  if (simulate) return;
  ensureAgentBridge(s, { simulate: false })
    .then(() => {
      if (llama.status().ready) agentBridge.warmup({ force });
    })
    .catch(() => { /* best-effort background warmup */ });
}

function samplingFromSettings(s) {
  const out = {};
  for (const k of ['temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty', 'repeat_penalty']) {
    if (s && s[k] != null && Number.isFinite(Number(s[k]))) {
      out[k] = Number(s[k]);
    }
  }
  return out;
}

function activeModelId(s) {
  return (llama.status && llama.status().model) || (s && s.selected_model) || '';
}

function resolvePythonPath(s) {
  const localPython = path.join(REPO_ROOT, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  return (!s.mcp_python_path || s.mcp_python_path === 'python') && fs.existsSync(localPython)
    ? localPython : s.mcp_python_path || 'python';
}

async function ensureNexus(s) {
  const pythonPath = resolvePythonPath(s);
  const workdir = process.env.AI_WORKSPACE || REPO_ROOT;
  const port = Number(process.env.NEXUS_PORT || s.nexus_port || 8091);
  const llamaSt = llama.status ? llama.status() : {};
  const tinyCoreUrl = llamaSt.ready
    ? `http://127.0.0.1:${llamaSt.port || s.llama_port || 8081}/v1`
    : '';
  return nexus.ensureRunning({ pythonPath, workdir, repoRoot: REPO_ROOT, port, tinyCoreUrl });
}

async function ensureAgentBridge(s, { simulate = false } = {}) {
  const localPython = path.join(REPO_ROOT, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const pythonPath = (!s.mcp_python_path || s.mcp_python_path === 'python') && fs.existsSync(localPython)
    ? localPython : s.mcp_python_path || 'python';
  const agentPath = s.mcp_agent_path || path.join(REPO_ROOT, 'mcp', 'agent.py');
  const serverPath = s.mcp_server_path || path.join(path.dirname(agentPath), 'mcp.py');
  const port = (llama.state && llama.state.port) || s.llama_port || 8081;
  const url = 'http://127.0.0.1:' + port + '/v1';
  const ctx = s.context_size || 8192;
  const modelId = activeModelId(s);
  if (
    agentBridge.status.running &&
    agentBridge.status.pythonPath === pythonPath &&
    agentBridge.status.agentPath === agentPath &&
    agentBridge.status.serverPath === serverPath &&
    agentBridge.status.url === url &&
    Number(agentBridge.status.ctx) === Number(ctx) &&
    Boolean(agentBridge.status.simulate) === Boolean(simulate) &&
    agentBridge.status.live &&
    !agentBridge.stale()
  ) {
    if (!agentBridge._rslBusy && (agentBridge.status.modelId || '') !== modelId) {
      agentBridge.setModel(modelId);
    }
    return agentBridge.status;
  }
  if (agentBridge.status.running) await agentBridge.stop();
  const workdir = process.env.AI_WORKSPACE || REPO_ROOT;
  const alwaysAllow = Object.entries(s.mcp_always_allow || {})
    .filter(([, v]) => v)
    .map(([k]) => k);
  await agentBridge.start({
    pythonPath,
    serverPath,
    agentPath,
    workdir,
    url,
    ctx,
    modelId,
    mode: 'ask',
    alwaysAllow,
    datetime: buildDatetimeBlock(),
    simulate,
    noThink: s.reasoning === 'off',
    maxTokens: s.max_tokens,
    thinkBudget: budgetFor(s.thinking_level),
    sampling: samplingFromSettings(s),
  });
  return agentBridge.status;
}


const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
};

/** Ring buffer of proxy overhead samples (ms from upstream chunk to client write) */
const proxyOverhead = [];
const PROXY_CAP = 5000;

function recordProxy(ms) {
  proxyOverhead.push(ms);
  if (proxyOverhead.length > PROXY_CAP) proxyOverhead.splice(0, proxyOverhead.length - PROXY_CAP);
}

function readBody(req, limit = 32 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (c) => {
      size += c.length;
      if (size > limit) {
        reject(new Error('body too large'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function sendJson(res, code, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(code, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function serveStatic(req, res, urlPath) {
  let rel = decodeURIComponent(urlPath.split('?')[0]);
  if (rel === '/' || rel === '') rel = '/index.html';
  const file = path.normalize(path.join(PUBLIC, rel));
  if (!file.startsWith(PUBLIC)) {
    res.writeHead(403);
    return res.end('forbidden');
  }
  if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404);
    return res.end('not found');
  }
  const ext = path.extname(file);
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
}

async function handleApi(req, res, url) {
  const settings = settingsStore.load();
  const p = url.pathname;


  if (req.method === 'GET' && p === '/api/mcp/status') {
    const tools = (agentBridge.status.tools || []).map((name) => ({
      name,
      description: '',
      risky: agentBridge.isRisky(name),
      enabled: (settings.mcp_tools_enabled || {})[name] !== false,
    }));
    return sendJson(res, 200, {
      running: agentBridge.status.running,
      error: agentBridge.status.error,
      serverPath: agentBridge.status.serverPath || settings.mcp_server_path,
      agentPath: agentBridge.status.agentPath || settings.mcp_agent_path || path.join(REPO_ROOT, 'mcp', 'agent.py'),
      simulate: agentBridge.status.simulate,
      live: Boolean(agentBridge.status.live),
      harness: harnessName(),
      tools,
      settings: {
        mcp_enabled: settings.mcp_enabled,
        mcp_server_path: settings.mcp_server_path,
        mcp_agent_path: settings.mcp_agent_path || 'D:\\C++\\LocalAI\\mcp\\agent.py',
        mcp_python_path: settings.mcp_python_path,
        mcp_always_allow: settings.mcp_always_allow || {},
      },
    });
  }

  if (req.method === 'POST' && p === '/api/mcp/start') {
    try {
      const simulate = Boolean(settings.mcp_bridge_simulate) || process.env.LOCALAI_AGENT_SIMULATE === '1';
      const st = await ensureAgentBridge(settings, { simulate });
      if (!simulate && llama.status().ready) agentBridge.warmup({ force: false });
      return sendJson(res, 200, {
        ok: true,
        tools: st.tools || agentBridge.status.tools,
        status: agentBridge.status,
        live: Boolean(agentBridge.status.live),
        harness: harnessName(),
      });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e), status: agentBridge.status });
    }
  }

  if (req.method === 'POST' && p === '/api/mcp/stop') {
    await agentBridge.stop();
    return sendJson(res, 200, { ok: true, status: agentBridge.status });
  }

  if (req.method === 'POST' && p === '/api/mcp/confirm') {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const ok = agentBridge.confirm(body.id, {
      allow: Boolean(body.allow),
      always: Boolean(body.always),
      feedback: body.feedback || '',
    });
    if (ok && body.always && body.tool) {
      const aa = { ...(settings.mcp_always_allow || {}), [body.tool]: true };
      settingsStore.save({ ...settings, mcp_always_allow: aa });
    }
    return sendJson(res, 200, { ok });
  }

  if (req.method === 'POST' && p === '/api/v1/agent/input') {
    const raw = await readBody(req);
    let payload;
    try { payload = JSON.parse(raw.toString('utf8') || '{}'); } catch { return sendJson(res, 400, { error: 'bad json' }); }
    if (!settings.mcp_enabled) return sendJson(res, 400, { error: 'MCP disabled in settings' });
    if (!agentBridge.status.running) return sendJson(res, 409, { error: 'agent bridge not running' });
    const alwaysAllow = Object.entries(settings.mcp_always_allow || {})
      .filter(([, v]) => v)
      .map(([k]) => k);
    try {
      agentBridge.feed({
        text: payload.text || '',
        datetime: buildDatetimeBlock(),
        alwaysAllow,
      });
      return sendJson(res, 200, { ok: true, live: true });
    } catch (e) {
      return sendJson(res, 409, { error: String(e.message || e) });
    }
  }

  if (req.method === 'GET' && p === '/api/v1/nexus/status') {
    try {
      const info = await ensureNexus(settings);
      const st = await nexus.request('GET', '/v1/nexus/status');
      return sendJson(res, 200, {
        ok: true,
        ...st,
        port: info.port,
        tiny_core_linked: Boolean(info.tinyCoreUrl),
        tiny_core_model: info.tinyCoreUrl ? activeModelId(settings) : null,
      });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'GET' && p === '/api/v1/nexus/compiled') {
    try {
      await ensureNexus(settings);
      const data = await nexus.request('GET', '/v1/nexus/compiled');
      return sendJson(res, 200, { ok: true, ...data });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'POST' && p === '/api/v1/nexus/ask') {
    const raw = await readBody(req);
    let payload;
    try { payload = JSON.parse(raw.toString('utf8') || '{}'); } catch { return sendJson(res, 400, { error: 'bad json' }); }
    const query = String(payload.query || '').trim();
    const messages = Array.isArray(payload.messages) && payload.messages.length
      ? payload.messages
      : (query ? [{ role: 'user', content: query }] : []);
    if (!messages.length) return sendJson(res, 400, { error: 'empty query' });
    try {
      await ensureNexus(settings);
      const comp = await nexus.request('POST', '/v1/chat/completions', {
        model: 'nexus-core',
        messages,
        stream: false,
      });
      const answer = comp?.choices?.[0]?.message?.content || '';
      const status = await nexus.request('GET', '/v1/nexus/status');
      return sendJson(res, 200, {
        ok: true,
        answer,
        nexus_meta: comp.nexus_meta || {},
        usage: comp.usage || {},
        status,
      });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'POST' && p === '/api/v1/nexus/consolidate') {
    const raw = await readBody(req);
    let payload;
    try { payload = JSON.parse(raw.toString('utf8') || '{}'); } catch { return sendJson(res, 400, { error: 'bad json' }); }
    try {
      await ensureNexus(settings);
      const out = await nexus.request('POST', '/v1/nexus/consolidate', {
        rank: payload.rank || 8,
        min_facts: payload.min_facts || 1,
      });
      const status = await nexus.request('GET', '/v1/nexus/status');
      return sendJson(res, 200, { ok: true, ...out, status });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'POST' && p === '/api/v1/nexus/export-gp104') {
    try {
      await ensureNexus(settings);
      const out = await nexus.request('POST', '/v1/nexus/export-gp104', {});
      return sendJson(res, 200, { ok: true, ...out });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'POST' && p === '/api/v1/nexus/reset') {
    try {
      await ensureNexus(settings);
      const out = await nexus.request('POST', '/v1/nexus/reset', {});
      const status = await nexus.request('GET', '/v1/nexus/status');
      return sendJson(res, 200, { ok: true, ...out, status });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'GET' && p === '/api/v1/rsl/status') {
    if (!settings.mcp_enabled) return sendJson(res, 400, { error: 'MCP disabled in settings' });
    try {
      const activeId = activeModelId(settings);
      const requestedId = url.searchParams.get('model_id') || activeId;
      await ensureAgentBridge(settings, { simulate: Boolean(settings.mcp_bridge_simulate) });
      const ev = await agentBridge.rslStatus({ modelId: requestedId });
      return sendJson(res, 200, {
        ...ev,
        live_pass: agentBridge.rslLiveState(),
        model_ready: Boolean(llama.status().ready),
        selected_model: activeId || null,
      });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'POST' && p === '/api/v1/rsl/enhance/start') {
    const raw = await readBody(req);
    let payload;
    try { payload = JSON.parse(raw.toString('utf8') || '{}'); } catch { return sendJson(res, 400, { error: 'bad json' }); }
    if (!settings.mcp_enabled) return sendJson(res, 400, { error: 'MCP disabled in settings' });
    const simulate = Boolean(payload.simulate) || Boolean(settings.mcp_bridge_simulate) || process.env.LOCALAI_AGENT_SIMULATE === '1';
    if (!simulate && !llama.status().ready) {
      return sendJson(res, 409, { error: 'No local GPU model is loaded. Select and load a model first.' });
    }
    if (agentBridge._turnBusy || agentBridge._rslBusy) {
      return sendJson(res, 409, { error: agentBridge._rslBusy ? 'neural enhancement pass already running' : 'chat turn already in progress' });
    }
    try {
      const modelId = payload.model_id || activeModelId(settings);
      await ensureAgentBridge(settings, { simulate });
      const live = agentBridge.startEnhancementPass({
        durationSeconds: payload.duration_seconds != null ? Number(payload.duration_seconds) : (Number(payload.duration_minutes || 5) * 60),
        tasksPerGen: payload.tasks_per_gen || 3,
        kRollouts: payload.k_rollouts || 2,
        refineDepth: payload.refine_depth != null ? payload.refine_depth : 2,
        evalSuiteLimit: payload.eval_suite_limit || 12,
        modelId,
      });
      return sendJson(res, 202, { ok: true, live });
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'POST' && p === '/api/v1/rsl/enhance/stop') {
    try {
      const out = agentBridge.stopEnhancementPass();
      return sendJson(res, 200, out);
    } catch (e) {
      return sendJson(res, 500, { error: String(e.message || e) });
    }
  }

  if (req.method === 'GET' && p === '/api/v1/rsl/enhance/stream') {
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Accel-Buffering': 'no',
    });
    const write = (obj) => { try { res.write('data: ' + JSON.stringify(obj) + '\n\n'); } catch {} };
    write({ type: 'rsl_snapshot', live: agentBridge.rslLiveState() });
    const off = agentBridge.onRslEvent((ev) => write(ev));
    const hb = setInterval(() => {
      if (res.writableEnded) return;
      write({ type: 'rsl_tick', live: agentBridge.rslLiveState() });
    }, 1000);
    res.once('close', () => {
      clearInterval(hb);
      off();
    });
    return;
  }

  if (req.method === 'POST' && p === '/api/v1/rsl/evolve') {
    const raw = await readBody(req);
    let payload;
    try { payload = JSON.parse(raw.toString('utf8') || '{}'); } catch { return sendJson(res, 400, { error: 'bad json' }); }
    if (!settings.mcp_enabled) return sendJson(res, 400, { error: 'MCP disabled in settings' });
    if (agentBridge._turnBusy) return sendJson(res, 409, { error: 'turn already in progress' });
    try {
      await ensureAgentBridge(settings, { simulate: Boolean(settings.mcp_bridge_simulate) });
    } catch (e) {
      return sendJson(res, 500, { error: 'agent harness start failed: ' + e.message });
    }
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Accel-Buffering': 'no',
    });
    const write = (obj) => { try { res.write('data: ' + JSON.stringify(obj) + '\n\n'); } catch {} };
    const ac = new AbortController();
    res.once('close', () => {
      if (!res.writableEnded) {
        try { ac.abort(); } catch { /* */ }
      }
    });
    try {
      await agentBridge.rslEvolve({
        generations: payload.generations || 1,
        tasksPerGen: payload.tasks_per_gen || 4,
        kRollouts: payload.k_rollouts || 2,
        refineDepth: payload.refine_depth != null ? payload.refine_depth : 2,
        evalSuiteLimit: payload.eval_suite_limit || 16,
        modelId: payload.model_id || activeModelId(settings),
        emit: (ev) => write(ev),
        signal: ac.signal,
      });
    } catch (e) {
      write({ type: 'error', error: String(e.message || e) });
    } finally {
      try { res.write('data: [DONE]\n\n'); } catch {}
      res.end();
    }
    return;
  }

  // Agent chat with tools (SSE) — live.py core via agent.py --bridge --live when MCP is enabled.
  if (req.method === 'POST' && p === '/api/v1/agent') {
    const raw = await readBody(req);
    let payload;
    try { payload = JSON.parse(raw.toString('utf8')); } catch { return sendJson(res, 400, { error: 'bad json' }); }
    if (!settings.mcp_enabled) return sendJson(res, 400, { error: 'MCP disabled in settings' });
    if (agentBridge._turnBusy) return sendJson(res, 409, { error: 'turn already in progress' });
    const simulate = Boolean(payload.simulate) || Boolean(settings.mcp_bridge_simulate) || process.env.LOCALAI_AGENT_SIMULATE === '1';
    try {
      await ensureAgentBridge(settings, { simulate });
    } catch (e) {
      return sendJson(res, 500, { error: 'agent harness start failed: ' + e.message, status: agentBridge.status });
    }
    if (agentBridge._turnBusy) return sendJson(res, 409, { error: 'turn already in progress' });
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Accel-Buffering': 'no',
    });
    const write = (obj) => { try { res.write('data: ' + JSON.stringify(obj) + '\n\n'); } catch {} };
    const ac = new AbortController();
    res.once('close', () => {
      if (!res.writableEnded) {
        try { ac.abort(); } catch { /* */ }
      }
    });
    let emittedDone = false;
    let emittedError = false;
    try {
      let messages = payload.messages || [];
      const chatId = payload.chat_id ? String(payload.chat_id) : null;
      if (!chatId && userMessageCount(messages) <= 1) {
        try { await agentBridge.reset(); } catch { /* */ }
      }
      try {
        const visionLoaded = Boolean(llama.status().mmprojPath);
        const bridged = await prhVision.applyPrhImageBridge(messages, settings, { visionLoaded });
        messages = bridged.messages;
      } catch (e) {
        emittedError = true;
        write({ type: 'error', error: String(e.message || e) });
        return;
      }
      const textMsg = lastUserText(messages);
      if (!textMsg.trim()) {
        emittedError = true;
        write({ type: 'error', error: 'no user message' });
        return;
      }
      const alwaysAllow = Object.entries(settings.mcp_always_allow || {})
        .filter(([, v]) => v)
        .map(([k]) => k);
      write({ type: 'harness', name: harnessName(), simulate: agentBridge.status.simulate, live: Boolean(agentBridge.status.live) });
      const thinkBudget = llama.isReasoningEnabled(settings)
        && payload.thinking_level != null && String(payload.thinking_level) !== ''
        ? budgetFor(payload.thinking_level)
        : undefined;
      const emitOnce = (ev) => {
        if (ev && ev.type === 'done') {
          if (emittedDone) return;
          emittedDone = true;
        } else if (ev && ev.type === 'error') {
          emittedError = true;
        }
        write(ev);
      };
      const result = await agentBridge.runTurn({
        text: textMsg,
        datetime: buildDatetimeBlock(),
        alwaysAllow,
        thinkBudget,
        noThink: settings.reasoning === 'off',
        maxTokens: payload.max_tokens ?? settings.max_tokens,
        sampling: samplingFromSettings(settings),
        chatId,
        history: chatId ? historyBeforeLastUser(messages) : undefined,
        emit: emitOnce,
        signal: ac.signal,
      });
      if (!emittedDone) {
        write({ type: 'done', content: (result && result.content) || '', simulate: Boolean(result && result.simulate) });
      }
    } catch (e) {
      if (!emittedError) {
        emittedError = true;
        write({ type: 'error', error: String(e.message || e) });
      }
    } finally {
      if (!res.writableEnded && !res.destroyed) res.end();
    }
    return;
  }

  if (req.method === 'GET' && p === '/api/health') {
    return sendJson(res, 200, { ok: true, ui: 'localai-interface', llama: llama.status(), presence: presence.snapshot() });
  }

  if (req.method === 'GET' && p === '/api/presence') {
    return sendJson(res, 200, presence.snapshot());
  }

  // Long-lived SSE heartbeat; disconnect => client gone
  if (req.method === 'GET' && p === '/api/presence/stream') {
    const id = url.searchParams.get('id') || '';
    const cid = presence.connect(id, res);
    if (!cid) {
      res.writeHead(204, { 'Cache-Control': 'no-store' });
      res.end();
      return;
    }
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-store',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });
    try {
      req.socket?.setNoDelay?.(true);
      req.socket?.setKeepAlive?.(true, 10000);
    } catch { /* */ }
    let closed = false;
    let iv = null;
    const cleanup = (reason) => {
      if (closed) return;
      closed = true;
      if (iv) {
        clearInterval(iv);
        iv = null;
      }
      presence.disconnect(cid, reason, res);
    };
    req.on('close', () => cleanup('sse-close'));
    res.on('close', () => cleanup('sse-close'));
    res.on('error', () => cleanup('sse-error'));
    try {
      res.write(`data: ${JSON.stringify({ type: 'hello', id: cid, ...presence.snapshot() })}\n\n`, (err) => {
        if (err) cleanup('sse-write-error');
      });
    } catch {
      cleanup('sse-write-error');
      return;
    }
    iv = setInterval(() => {
      if (closed || res.writableEnded || res.destroyed || !res.socket || res.socket.destroyed) {
        cleanup('sse-dead');
        return;
      }
      try {
        presence.touch(cid);
        res.write(`data: ${JSON.stringify({ type: 'ping', t: Date.now(), clients: presence.clientCount() })}\n\n`, (err) => {
          if (err) cleanup('sse-write-error');
        });
      } catch {
        cleanup('sse-write-error');
      }
    }, 15000);
    return;
  }

  if (req.method === 'POST' && p === '/api/presence/leave') {
    const raw = (await readBody(req, 64 * 1024)).toString('utf8') || '';
    let id = '';
    try {
      const body = JSON.parse(raw || '{}');
      id = body.id || '';
    } catch {
      // sendBeacon may send text/plain id=...
      const m = /(?:^|&)id=([^&]+)/.exec(raw);
      if (m) id = decodeURIComponent(m[1]);
      else id = raw.trim();
    }
    presence.disconnect(id, 'beacon-leave');
    return sendJson(res, 200, { ok: true, ...presence.snapshot() });
  }

  if (req.method === 'POST' && p === '/api/presence/cancel-unload') {
    const raw = (await readBody(req, 64 * 1024)).toString('utf8') || '';
    let id = null;
    try {
      const body = JSON.parse(raw || '{}');
      if (body && body.id) id = String(body.id);
    } catch { /* */ }
    presence.cancelUnload('api', { id });
    return sendJson(res, 200, { ok: true, ...presence.snapshot() });
  }


  if (req.method === 'GET' && p === '/api/settings') {
    return sendJson(res, 200, { ...settings, thinking: settingsStore.THINKING });
  }

  if (req.method === 'PUT' && p === '/api/settings') {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const saved = settingsStore.save(body);
    return sendJson(res, 200, { ...saved, thinking: settingsStore.THINKING });
  }

  if (req.method === 'GET' && p === '/api/models') {
    const folder = url.searchParams.get('folder') || settings.models_folder;
    const { ctk, ctv } = llama.resolveKvCacheTypes(settings);
    const list = models.scan(folder, {
      contextSize: settings.context_size || 32768,
      ctk,
      ctv,
      vramMib: settings.vram_mib || 8192,
    });
    return sendJson(res, 200, { folder, models: list, gpu_layers: settings.gpu_layers });
  }

  if (req.method === 'GET' && p === '/api/llama/status') {
    const st = llama.status();
    const probe = await llama.probe(st.port || settings.llama_port);
    let vision = false;
    if (probe.props) {
      const mods = probe.props.modalities || probe.props.default_generation_settings?.modalities;
      if (mods && (mods.vision || mods.image)) vision = true;
    }
    if (st.mmprojPath) vision = true;
    return sendJson(res, 200, { ...st, probe, vision, baseUrl: llama.baseUrl() });
  }

  if (req.method === 'GET' && p === '/api/llama/discover') {
    const running = await llama.findRunningServers();
    return sendJson(res, 200, { running });
  }

  if (req.method === 'POST' && p === '/api/llama/cancel') {
    const gen = llama.cancelCurrentLoad();
    return sendJson(res, 200, { cancelled: true, loadGen: gen, status: llama.status() });
  }

  // SSE progress stream for model select/load (auto-load from picker)
  if (req.method === 'POST' && (p === '/api/llama/select' || p === '/api/llama/load')) {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const modelPath = body.modelPath;
    const mmprojPath = body.mmprojPath || null;
    const draftModelPath = body.draftModelPath || null;
    const s = settingsStore.save({ ...settings, selected_model: modelPath });

    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-store',
      'Connection': 'keep-alive',
      'X-Accel-Buffering': 'no',
    });
    const writeEv = (obj) => {
      try { res.write(`data: ${JSON.stringify(obj)}\n\n`); } catch { /* */ }
    };

    let closed = false;
    req.on('close', () => { closed = true; });

    const unsub = llama.subscribe((ev) => {
      if (closed) return;
      writeEv(ev);
      if (ev.phase === 'ready' || ev.phase === 'error') {
        try { if (!res.writableEnded) res.end(); } catch { /* */ }
      }
    });

    writeEv({ phase: 'queued', message: 'accepted', status: llama.status() });

    llama.selectModel(s, modelPath, mmprojPath, { draftModelPath })
      .then((result) => {
        if (result && result.cancelled) {
          if (!closed && !res.writableEnded) writeEv({ phase: 'cancelled', ...result });
        } else if (agentBridge.status.running) {
          if (!agentBridge._rslBusy) agentBridge.setModel(modelPath);
          // Warmup fills the shared llama slot with [system + tools] (~2k+ tokens); skip until MCP agent is active.
          scheduleAgentWarmup(s, { force: true });
        }
      })
      .catch((e) => {
        if (!closed && !res.writableEnded) {
          writeEv({ phase: 'error', error: String(e.message || e), message: String(e.message || e) });
        }
      })
      .finally(() => {
        unsub();
        if (!closed && !res.writableEnded) {
          try { res.end(); } catch { /* */ }
        }
      });
    return;
  }

  if (req.method === 'POST' && p === '/api/llama/stop') {
    await llama.stopOwned();
    return sendJson(res, 200, { stopped: true, status: llama.status() });
  }

  if (req.method === 'GET' && p === '/api/chats') {
    const limitParam = url.searchParams.get('limit');
    const all = url.searchParams.get('all') === '1' || url.searchParams.get('all') === 'true';
    const includeEmpty = url.searchParams.get('empty') !== '0';
    const limit = all ? null : (limitParam != null ? Number(limitParam) : 80);
    const list = chats.list({ limit, includeEmpty });
    return sendJson(res, 200, { chats: list, truncated: !all && limit != null });
  }

  if (req.method === 'POST' && p === '/api/chats') {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const chat = chats.create(body.title);
    return sendJson(res, 200, chat);
  }

  if (req.method === 'POST' && p === '/api/chats/delete') {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const ids = Array.isArray(body.ids) ? body.ids : (body.id ? [body.id] : []);
    const removed = chats.removeMany ? chats.removeMany(ids) : ids.map((id) => (chats.remove(id), id));
    return sendJson(res, 200, { removed });
  }

  if (req.method === 'POST' && p === '/api/chats/ensure') {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const saved = chats.ensureDurable(body.chat || body);
    return sendJson(res, 200, saved);
  }

  if (req.method === 'POST' && p === '/api/chats/pin') {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const saved = chats.setPinned(body.id, body.pinned);
    return sendJson(res, 200, { id: saved.id, pinned: saved.pinned, title: saved.title });
  }

  if (req.method === 'GET' && p === '/api/chats/search') {
    const q = url.searchParams.get('q') || '';
    const limit = Number(url.searchParams.get('limit') || 100);
    return sendJson(res, 200, { q, hits: chats.search(q, limit) });
  }

  const chatMatch = p.match(/^\/api\/chats\/([^/]+)$/);
  if (chatMatch) {
    const id = chatMatch[1];
    if (req.method === 'GET') {
      const chat = chats.get(id);
      if (!chat) return sendJson(res, 404, { error: 'not found' });
      return sendJson(res, 200, chat);
    }
    if (req.method === 'DELETE') {
      chats.remove(id);
      return sendJson(res, 200, { deleted: true });
    }
    if (req.method === 'PUT') {
      const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
      body.id = id;
      const saved = chats.save(body);
      return sendJson(res, 200, saved);
    }
  }

  if (req.method === 'POST' && p === '/api/chats/message') {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const saved = chats.upsertMessage(body.chatId, body.message);
    return sendJson(res, 200, saved);
  }


  if (req.method === 'GET' && p === '/api/metrics/proxy') {
    const samples = proxyOverhead.slice();
    return sendJson(res, 200, { n: samples.length, samples: samples.slice(-1000) });
  }

  // Synthetic SSE replay for UI benches (repeatable; no llama-server)
  if (req.method === 'POST' && p === '/api/bench/seed-chats') {
    const { DATA: dataDir, IS_REAL_DATA } = require('./paths');
    if (IS_REAL_DATA && process.env.ALLOW_SEED_REAL !== '1') {
      return sendJson(res, 403, {
        error: 'REFUSING to seed the real data/chats store. Set DATA_DIR to an isolated temp path (and a separate UI_PORT).',
        dataDir,
      });
    }
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    const n = Math.max(1, Math.min(Number(body.n) || 100, 20000));
    const prefix = body.prefix || 'Bench chat';
    let created = 0;
    for (let i = 0; i < n; i++) {
      chats.create(`${prefix} ${i}`);
      created++;
    }
    return sendJson(res, 200, { created, total: chats.list().length });
  }

  if (req.method === 'POST' && p === '/api/bench/synthetic-sse') {
    const body = JSON.parse((await readBody(req)).toString('utf8') || '{}');
    return writeSyntheticSSE(req, res, body);
  }

  // OpenAI-compatible chat completions proxy with SSE + timings
  if (req.method === 'POST' && (p === '/api/v1/chat/completions' || p === '/v1/chat/completions')) {
    return proxyChatCompletions(req, res, settings);
  }

  return sendJson(res, 404, { error: 'unknown api' });
}


function writeSyntheticSSE(req, res, opts) {
  const nTokens = Math.max(1, Math.min(Number(opts.nTokens) || 256, 50000));
  const delayMs = Math.max(0, Number(opts.delayMs) || 0);
  const token = opts.token != null ? String(opts.token) : 'x';
  const batch = Math.max(1, Number(opts.batch) || 1);
  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Accel-Buffering': 'no',
  });
  let i = 0;
  let closed = false;
  req.on('close', () => { closed = true; });
  const t0 = Date.now();
  function tick() {
    if (closed || res.writableEnded) return;
    if (i >= nTokens) {
      const elapsed = Math.max(1, Date.now() - t0);
      const timings = {
        prompt_n: 16,
        predicted_n: nTokens,
        prompt_ms: 10,
        predicted_ms: elapsed,
        prompt_per_second: 1600,
        predicted_per_second: (nTokens / elapsed) * 1000,
      };
      res.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }], timings })}\n\n`);
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }
    let content = '';
    const end = Math.min(nTokens, i + batch);
    for (; i < end; i++) content += token;
    const chunk = { choices: [{ delta: { content } }] };
    if (i % 64 === 0 || i >= nTokens) {
      chunk.timings = {
        predicted_n: i,
        predicted_per_second: (i / Math.max(1, Date.now() - t0)) * 1000,
      };
    }
    res.write(`data: ${JSON.stringify(chunk)}\n\n`);
    if (delayMs > 0) setTimeout(tick, delayMs);
    else setImmediate(tick);
  }
  tick();
}

async function proxyChatCompletions(req, res, settings) {
  const raw = await readBody(req);
  let payload;
  try {
    payload = JSON.parse(raw.toString('utf8'));
  } catch {
    return sendJson(res, 400, { error: 'invalid json' });
  }

  // Thinking level (UI) -> llama.cpp reasoning budget only when reasoning is enabled.
  if (llama.isReasoningEnabled(settings)) {
    applyThinkingParams(payload, payload.thinking_level);
  } else {
    delete payload.thinking_level;
    delete payload.reasoning_budget_tokens;
    if (payload.chat_template_kwargs) delete payload.chat_template_kwargs.enable_thinking;
    if (payload.reasoning_effort == null || payload.reasoning_effort === '') payload.reasoning_effort = 'none';
  }
  // The UI asks for a compaction notice inline in the stream; other clients never see it
  const wantsCompactionNotice = payload.compaction_notice === true;
  delete payload.compaction_notice;

  // Inject generation defaults from settings when omitted
  if (payload.temperature == null) payload.temperature = settings.temperature;
  if (payload.top_p == null) payload.top_p = settings.top_p;
  if (payload.max_tokens == null) payload.max_tokens = settings.max_tokens;
  payload.stream = payload.stream !== false;
  // Ask llama-server for timings
  payload.stream_options = { ...(payload.stream_options || {}), include_usage: true };
  // llama.cpp specific: timings_per_token and explicit prompt KV-cache reuse
  if (payload.timings_per_token == null) payload.timings_per_token = true;
  if (payload.cache_prompt == null) payload.cache_prompt = true;

  // No system prompt is injected here: agent.py (via /api/v1/agent) owns prompt
  // construction. This proxy is a plain pass-through for non-agent callers.

  try {
    const visionLoaded = Boolean(llama.status().mmprojPath);
    const bridged = await prhVision.applyPrhImageBridge(payload.messages, settings, { visionLoaded });
    if (bridged.bridged) payload.messages = bridged.messages;
  } catch (e) {
    const code = e.code === 'PRH_CAPTIONER_MISSING' || e.code === 'VISION_REQUIRED' ? 400 : 502;
    return sendJson(res, code, { error: String(e.message || e) });
  }

  // Inter-turn compaction for non-MCP chat completions when approaching context_size
  let compactionEvent = null;
  if (!payload.synthetic && Array.isArray(payload.messages) && payload.messages.length > 3) {
    const compacted = await compaction.compactHistoryStable(payload.messages, {
      contextSize: llama.effectiveServerContextSize(settings),
      hasTools: false,
    });
    if (compacted.compacted || compacted.reusedCheckpoint || compacted.clearedCount > 0) {
      payload.messages = compacted.messages;
      if (wantsCompactionNotice && (compacted.compacted || compacted.clearedCount > 0)) {
        compactionEvent = {
          type: 'compaction',
          phase: compacted.compacted ? 'pre_turn' : 'intra_turn_tool_clear',
          compacted: Boolean(compacted.compacted),
          clearedCount: compacted.clearedCount || 0,
          freedTokens: compacted.freedTokens || 0,
        };
      }
    }
  }

  // Pass through sampling extras via llama.cpp fields
  if (payload.top_k == null && settings.top_k != null) payload.top_k = settings.top_k;
  if (payload.min_p == null && settings.min_p != null) payload.min_p = settings.min_p;
  if (payload.repeat_penalty == null && settings.repeat_penalty != null) {
    payload.repeat_penalty = settings.repeat_penalty;
  }
  if (payload.presence_penalty == null && settings.presence_penalty != null) {
    payload.presence_penalty = settings.presence_penalty;
  }

  // Bench divert: client can request synthetic stream without llama
  if (payload.synthetic) {
    return writeSyntheticSSE(req, res, {
      nTokens: payload.synthetic.nTokens || payload.max_tokens || 256,
      delayMs: payload.synthetic.delayMs || 0,
      token: payload.synthetic.token || 'x',
      batch: payload.synthetic.batch || 1,
    });
  }

  const port = llama.state.port || settings.llama_port;
  const upstreamBody = JSON.stringify(payload);

  const upstreamReq = http.request(
    {
      hostname: '127.0.0.1',
      port,
      path: '/v1/chat/completions',
      method: 'POST',
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'Content-Length': Buffer.byteLength(upstreamBody),
        Accept: payload.stream ? 'text/event-stream' : 'application/json',
      },
      timeout: 600000,
    },
    (up) => {
      const ct = up.headers['content-type'] || 'application/json';
      res.writeHead(up.statusCode || 502, {
        'Content-Type': ct,
        'Cache-Control': 'no-store',
        'X-Accel-Buffering': 'no',
      });

      // Surface the compaction that happened before generation so the chat can show it
      if (compactionEvent && payload.stream) {
        res.write(`data: ${JSON.stringify(compactionEvent)}\n\n`);
      }

      if (!payload.stream) {
        const chunks = [];
        up.on('data', (c) => chunks.push(c));
        up.on('end', () => res.end(Buffer.concat(chunks)));
        up.on('error', (e) => {
          if (!res.headersSent) sendJson(res, 502, { error: String(e) });
          else res.end();
        });
        return;
      }

      // SSE: measure proxy overhead per chunk
      up.on('data', (chunk) => {
        const t0 = process.hrtime.bigint();
        res.write(chunk);
        const dt = Number(process.hrtime.bigint() - t0) / 1e6;
        recordProxy(dt);
      });
      up.on('end', () => res.end());
      up.on('error', () => {
        try {
          res.end();
        } catch {
          /* */
        }
      });
    }
  );

  upstreamReq.on('error', (e) => {
    if (!res.headersSent) sendJson(res, 502, { error: `upstream: ${e.message}`, hint: 'Is llama-server loaded?' });
  });
  upstreamReq.write(upstreamBody);
  upstreamReq.end();

  req.on('close', () => {
    try {
      upstreamReq.destroy();
    } catch {
      /* */
    }
  });
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || '/', 'http://127.0.0.1');
    if (url.pathname.startsWith('/api/') || url.pathname.startsWith('/v1/')) {
      await handleApi(req, res, url);
      return;
    }
    serveStatic(req, res, url.pathname);
  } catch (e) {
    if (!res.headersSent) sendJson(res, 500, { error: String(e.message || e) });
  }
});

const bootSettings = settingsStore.load();
const UI_PORT = Number(process.env.UI_PORT || bootSettings.ui_port || 3847);


presence.configure({
  getSettings: () => settingsStore.load(),
  unloadServer: async (port) => {
    const ports = new Set();
    if (llama.state && llama.state.port) ports.add(Number(llama.state.port));
    if (port) ports.add(Number(port));
    if (!ports.size) ports.add(8081);
    const results = [];
    for (const p of ports) {
      if (presence.clientCount() > 0 || agentBridge._rslBusy) break;
      const r = await llama.stopServedPort(p);
      results.push(r);
      if (r && r.cancelled) break;
    }
    return results.length === 1 ? results[0] : results;
  },
});

try {
  const tIdx = Date.now();
  chats.rebuildIndex();
  console.log('[localai-interface] chat index ready', chats.list({ limit: 1 }).length >= 0 ? Date.now() - tIdx : '', 'ms');
} catch (e) {
  console.log('[localai-interface] chat index failed:', e.message);
}

server.listen(UI_PORT, '127.0.0.1', async () => {
  console.log(`[localai-interface] http://127.0.0.1:${UI_PORT}/`);
  fs.writeFileSync(path.join(DATA, 'ui.pid'), String(process.pid));
  // Try to adopt an already-running llama-server without starting a new one
  try {
    const adopted = await llama.adoptIfMatching(bootSettings, bootSettings.selected_model);
    if (adopted) {
      console.log('[localai-interface] adopted llama-server', adopted);
      if (agentBridge.status.running) scheduleAgentWarmup(bootSettings, { force: false });
    } else {
      console.log('[localai-interface] no llama-server adopted; load a model from the UI');
    }
  } catch (e) {
    console.log('[localai-interface] adopt skipped:', e.message);
  }
});

function shutdown() {
  console.log('shutting down UI');
  server.close();
  // Do not kill adopted llama-server; only owned children
  Promise.allSettled([llama.stopOwned(), nexus.stop()]).finally(() => process.exit(0));
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
