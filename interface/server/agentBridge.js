'use strict';
/**
 * Spawns the user's Python agent harness (agent.py --bridge --live), which owns
 * mcp.py and the interruptible live core (live.py). Ordinary UI chat
 * (/api/v1/agent) talks to this process over NDJSON.
 */
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const { randomUUID } = require('crypto');

const RISKY = new Set(['write_file', 'edit_file', 'run_command', 'file_ops']);

const INTERNAL = new Set([
  'bridge_hello', 'ready', 'log', 'status', 'reset_ok',
  'heartbeat', 'input_ack', 'interrupt_ack', 'state', 'warmup',
]);

function harnessFiles(agentPath) {
  const dir = path.dirname(agentPath);
  return [
    agentPath,
    path.join(dir, 'live.py'),
    path.join(dir, 'mcp.py'),
    path.join(dir, 'paad.py'),
    path.join(dir, 'rerank.py'),
  ];
}

function newestMtimeMs(files) {
  let t = 0;
  for (const f of files) {
    try {
      const m = fs.statSync(f).mtimeMs;
      if (m > t) t = m;
    } catch {
      /* missing sibling is fine */
    }
  }
  return t;
}

class AgentBridge {
  constructor() {
    this.proc = null;
    this.buf = '';
    this.handlers = new Set(); // (event) => void  — fan-out for active SSE turns
    this.status = {
      running: false,
      error: null,
      serverPath: null,
      agentPath: null,
      url: null,
      ctx: null,
      simulate: false,
      live: false,
      tools: [],
    };
    this._ready = null;
    this._readyWaiters = [];
    this._startPromise = null;
    this._turnBusy = false;
    this._lastOpts = null;
    this._loadedAt = 0;
    this._watcher = null;
    this._reloadTimer = null;
    this._reloadWhenIdle = false;
    this._reloading = false;
  }

  stale() {
    if (!this.status.running || !this.status.agentPath || !this._loadedAt) return false;
    return newestMtimeMs(harnessFiles(this.status.agentPath)) > this._loadedAt;
  }

  isRisky(name) {
    return RISKY.has(name);
  }

  onEvent(fn) {
    this.handlers.add(fn);
    return () => this.handlers.delete(fn);
  }

  _emit(ev) {
    for (const fn of this.handlers) {
      try { fn(ev); } catch { /* */ }
    }
  }

  _write(obj) {
    if (!this.proc || !this.proc.stdin.writable) throw new Error('agent bridge not running');
    this.proc.stdin.write(JSON.stringify(obj) + '\n');
  }

  async start({
    pythonPath,
    serverPath,
    agentPath,
    workdir,
    url,
    ctx,
    mode,
    alwaysAllow,
    datetime,
    simulate,
    noThink,
    maxTokens,
    thinkBudget,
    sampling,
  }) {
    if (this._startPromise) return this._startPromise;
    this._startPromise = this._startInner({
      pythonPath, serverPath, agentPath, workdir, url, ctx, mode, alwaysAllow, datetime,
      simulate, noThink, maxTokens, thinkBudget, sampling,
    }).finally(() => { this._startPromise = null; });
    return this._startPromise;
  }

  async _startInner(opts) {
    this._lastOpts = { ...opts };
    await this.stop();
    const py = opts.pythonPath || 'python';
    const agent = opts.agentPath;
    if (!agent) throw new Error('agent.py path required');
    const args = [agent, '--bridge', '--live'];
    if (opts.simulate) args.push('--simulate');
    this.status = {
      running: false,
      error: null,
      pythonPath: py,
      serverPath: opts.serverPath || path.join(path.dirname(agent), 'mcp.py'),
      agentPath: agent,
      url: opts.url || null,
      ctx: opts.ctx != null ? Number(opts.ctx) : null,
      simulate: Boolean(opts.simulate),
      live: true,
      tools: [],
    };
    this.buf = '';
    this._ready = null;
    this._turnBusy = false;
    const proc = spawn(py, args, {
      cwd: path.dirname(agent),
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        AI_WORKSPACE: opts.workdir || process.env.AI_WORKSPACE || path.resolve(path.dirname(agent), '..'),
      },
    });
    this.proc = proc;
    proc.on('error', (err) => {
      if (this.proc !== proc) return;
      this.status.running = false;
      this.status.live = false;
      this.status.error = String(err.message || err);
      this.proc = null;
      this._turnBusy = false;
      this._emit({ type: 'error', error: this.status.error });
      for (const w of this._readyWaiters) w.reject(err);
      this._readyWaiters = [];
    });
    proc.stdin.on('error', () => {});
    proc.stdout.setEncoding('utf8');
    proc.stderr.setEncoding('utf8');
    proc.stdout.on('data', (chunk) => {
      if (this.proc !== proc) return;
      this._onStdout(chunk);
    });
    proc.stderr.on('data', (chunk) => {
      if (this.proc !== proc) return;
      const s = String(chunk);
      if (s.trim()) console.log('[agent bridge stderr]', s.slice(0, 500));
    });
    proc.on('exit', (code) => {
      if (this.proc !== proc) return;
      this.status.running = false;
      this.status.live = false;
      this.status.error = `exited ${code}`;
      this.proc = null;
      this._turnBusy = false;
      this._emit({ type: 'error', error: `agent bridge exited ${code}` });
      for (const w of this._readyWaiters) w.reject(new Error(this.status.error));
      this._readyWaiters = [];
    });

    const readyPromise = new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('agent bridge ready timeout')), 120000);
      this._readyWaiters.push({
        resolve: (v) => { clearTimeout(timer); resolve(v); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      });
    });

    const init = {
      op: 'init',
      server_path: this.status.serverPath,
      url: opts.url,
      workdir: opts.workdir,
      ctx: opts.ctx,
      mode: opts.mode || 'ask',
      always_allow: opts.alwaysAllow || [],
      datetime: opts.datetime || '',
      no_think: Boolean(opts.noThink),
    };
    if (opts.maxTokens) init.max_tokens = opts.maxTokens;
    if (opts.thinkBudget != null && opts.thinkBudget !== '') init.think_budget = opts.thinkBudget;
    if (opts.sampling && typeof opts.sampling === 'object') init.sampling = opts.sampling;

    // Send init immediately once bridge_hello arrives (with a short fallback timer) — no blind sleep or race.
    let initSent = false;
    const sendInit = () => {
      if (initSent || !this.proc) return;
      initSent = true;
      try { this._write(init); } catch { /* readyPromise rejects on exit/error */ }
    };
    const offHello = this.onEvent((ev) => {
      if (ev.type === 'bridge_hello') {
        offHello();
        sendInit();
      }
    });
    const helloFallback = setTimeout(() => {
      offHello();
      sendInit();
    }, 150);

    let ready;
    try {
      ready = await readyPromise;
    } finally {
      clearTimeout(helloFallback);
      offHello();
    }
    this.status.running = true;
    this.status.error = null;
    this.status.tools = ready.tools || [];
    this.status.simulate = Boolean(ready.simulate);
    this.status.live = ready.live !== false;
    this._loadedAt = Date.now();
    this._watch(agent);
    return ready;
  }

  _watch(agentPath) {
    this._unwatch();
    const dir = path.dirname(agentPath);
    try {
      this._watcher = fs.watch(dir, (event, filename) => {
        if (filename && !String(filename).toLowerCase().endsWith('.py')) return;
        this._scheduleReload();
      });
    } catch {
      /* watch is a convenience; stale() on the next turn is the guarantee */
    }
  }

  _unwatch() {
    if (this._reloadTimer) {
      clearTimeout(this._reloadTimer);
      this._reloadTimer = null;
    }
    if (this._watcher) {
      try { this._watcher.close(); } catch { /* */ }
      this._watcher = null;
    }
  }

  _scheduleReload() {
    if (this._reloadTimer) clearTimeout(this._reloadTimer);
    this._reloadTimer = setTimeout(() => {
      this._reloadTimer = null;
      this._reloadIfNeeded().catch(() => {});
    }, 400);
  }

  async _reloadIfNeeded() {
    if (this._reloading || this._startPromise) return;
    if (!this._lastOpts || !this.status.running) return;
    if (!this.stale()) return;
    if (this._turnBusy) {
      this._reloadWhenIdle = true;
      return;
    }
    this._reloading = true;
    this._reloadWhenIdle = false;
    try {
      console.log('[agent bridge] reloading harness (source changed)');
      await this.start(this._lastOpts);
    } catch (e) {
      console.log('[agent bridge] reload failed:', e && e.message ? e.message : e);
    } finally {
      this._reloading = false;
    }
  }

  _onStdout(chunk) {
    this.buf += chunk;
    let nl;
    while ((nl = this.buf.indexOf('\n')) >= 0) {
      const line = this.buf.slice(0, nl).trim();
      this.buf = this.buf.slice(nl + 1);
      if (!line) continue;
      let ev;
      try { ev = JSON.parse(line); } catch { continue; }
      if (ev.type === 'ready') {
        const waiters = this._readyWaiters.splice(0);
        for (const w of waiters) w.resolve(ev);
      }
      this._emit(ev);
    }
  }

  async stop() {
    this._unwatch();
    this._turnBusy = false;
    this._loadedAt = 0;
    if (!this.proc) {
      this.status.running = false;
      this.status.live = false;
      this.status.tools = [];
      return;
    }
    try { this._write({ op: 'shutdown' }); } catch { /* */ }
    const p = this.proc;
    this.proc = null;
    if (p.exitCode === null) {
      await new Promise((resolve) => {
        let done = false;
        let killWait = null;
        const finish = () => {
          if (done) return;
          done = true;
          clearTimeout(t);
          if (killWait) clearTimeout(killWait);
          resolve();
        };
        const t = setTimeout(() => {
          if (process.platform === 'win32' && p.pid) {
            try {
              const killer = spawn('taskkill', ['/T', '/F', '/PID', String(p.pid)], {
                windowsHide: true,
                stdio: 'ignore',
              });
              killer.on('error', () => { try { p.kill(); } catch { /* */ } });
            } catch {
              try { p.kill(); } catch { /* */ }
            }
          } else {
            try { p.kill('SIGKILL'); } catch {
              try { p.kill(); } catch { /* */ }
            }
          }
          killWait = setTimeout(finish, 300);
        }, 2000);
        p.once('exit', finish);
      });
    }
    this.status.running = false;
    this.status.live = false;
    this.status.tools = [];
  }

  confirm(id, { allow, always, feedback }) {
    if (!this.proc) return false;
    try {
      this._write({ op: 'confirm', id, allow: Boolean(allow), always: Boolean(always), feedback: feedback || '' });
      return true;
    } catch {
      return false;
    }
  }

  interrupt() {
    if (!this.proc) return false;
    try {
      this._write({ op: 'interrupt' });
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Barge-in while a turn is already streaming. Does not wait for done —
   * the active runTurn still owns the SSE.
   */
  feed({ text, datetime, alwaysAllow, id }) {
    if (!this.status.running) throw new Error('agent bridge not running');
    if (!this._turnBusy) throw new Error('no active turn');
    const trimmed = String(text || '').trim();
    if (!trimmed) throw new Error('empty input');
    this._write({
      op: 'input',
      id: id || randomUUID(),
      text: trimmed,
      datetime: datetime || '',
      always_allow: alwaysAllow || [],
    });
    return true;
  }

  async reset() {
    if (!this.status.running) return;
    this._write({ op: 'reset' });
  }

  /**
   * Ask the live harness to pre-warm llama-server's KV cache with [system + tools] while idle.
   * Safe to fire-and-forget: automatically preempted if a user turn arrives.
   */
  warmup({ force = false } = {}) {
    if (!this.status.running || this._turnBusy) return false;
    try {
      this._write({ op: 'warmup', force: Boolean(force) });
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Run one user turn. emit(ev) receives harness SSE-shaped events.
   * No silent fallback — failures throw.
   */
  async runTurn({ text, datetime, alwaysAllow, thinkBudget, noThink, maxTokens, sampling, chatId, history, emit, signal }) {
    if (!this.status.running) throw new Error('agent bridge not running');
    if (this._turnBusy) throw new Error('turn already in progress');
    if (signal && signal.aborted) throw new Error('aborted');
    const turnId = randomUUID();
    let settled = false;
    let interrupted = false;
    let abortTimer = null;
    let resolveTurn;
    let rejectTurn;
    const turnPromise = new Promise((resolve, reject) => {
      resolveTurn = resolve;
      rejectTurn = reject;
    });
    const finishOk = (ev) => {
      if (settled) return;
      settled = true;
      resolveTurn(ev);
    };
    const finishErr = (err) => {
      if (settled) return;
      settled = true;
      rejectTurn(err instanceof Error ? err : new Error(String(err || 'agent error')));
    };
    const onEv = (ev) => {
      if (ev.type === 'heartbeat') {
        if (typeof emit === 'function') emit(ev);
        return;
      }
      if (INTERNAL.has(ev.type)) return;
      if (ev.turn_id && ev.turn_id !== turnId && (ev.type === 'done' || ev.type === 'error')) {
        return;
      }
      if (typeof emit === 'function') emit(ev);
      if (ev.type === 'done' && (!ev.turn_id || ev.turn_id === turnId)) {
        finishOk(ev);
      } else if (ev.type === 'error' && ev.turn_id === turnId) {
        finishErr(ev.error || 'agent error');
      } else if (ev.type === 'error' && !ev.turn_id && !this.proc) {
        finishErr('agent bridge exited during turn');
      }
    };
    const off = this.onEvent(onEv);
    const abort = () => {
      if (interrupted) return;
      interrupted = true;
      this.interrupt();
      abortTimer = setTimeout(() => finishErr('aborted'), 15000);
    };
    if (signal) {
      signal.addEventListener('abort', abort, { once: true });
    }
    this._turnBusy = true;
    try {
      if (!this.proc) throw new Error('agent bridge exited during turn');
      const turnMsg = {
        op: 'turn',
        id: turnId,
        text,
        datetime: datetime || '',
        always_allow: alwaysAllow || [],
      };
      if (thinkBudget != null && thinkBudget !== '') turnMsg.think_budget = thinkBudget;
      if (typeof noThink === 'boolean') turnMsg.no_think = noThink;
      if (maxTokens != null && maxTokens !== '') turnMsg.max_tokens = Number(maxTokens);
      if (sampling && typeof sampling === 'object') turnMsg.sampling = sampling;
      if (chatId) turnMsg.chat_id = String(chatId);
      if (Array.isArray(history)) turnMsg.history = history;
      this._write(turnMsg);
      return await turnPromise;
    } finally {
      this._turnBusy = false;
      if (abortTimer) clearTimeout(abortTimer);
      off();
      if (signal) signal.removeEventListener('abort', abort);
      if (this._reloadWhenIdle) {
        this._reloadWhenIdle = false;
        this._reloadIfNeeded().catch(() => {});
      }
    }
  }
}

module.exports = { AgentBridge, RISKY };
