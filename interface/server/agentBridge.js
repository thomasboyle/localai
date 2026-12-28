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
  'model_set', 'rsl_status', 'rsl_start', 'rsl_event', 'rsl_stopping', 'rsl_done',
]);

function harnessFiles(agentPath) {
  const dir = path.dirname(agentPath);
  return [
    agentPath,
    path.join(dir, 'live.py'),
    path.join(dir, 'mcp.py'),
    path.join(dir, 'paad.py'),
    path.join(dir, 'rerank.py'),
    path.join(dir, 'twil_rsl.py'),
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
    this._rslBusy = false;
    this._rslSubscribers = new Set();
    this._rslLive = {
      running: false,
      stopping: false,
      rslId: null,
      modelId: null,
      startedAtMs: null,
      durationSeconds: 0,
      stage: 'idle',
      generation: 0,
      generationsAttempted: 0,
      generationsPromoted: 0,
      tasksProposed: 0,
      tasksVerified: 0,
      tasksRejected: 0,
      frontierFound: 0,
      lastNote: '',
      startValue: null,
      report: null,
      error: null,
    };
    this._rslOff = null;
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
    modelId,
  }) {
    if (this._startPromise) return this._startPromise;
    this._startPromise = this._startInner({
      pythonPath, serverPath, agentPath, workdir, url, ctx, mode, alwaysAllow, datetime,
      simulate, noThink, maxTokens, thinkBudget, sampling, modelId,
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
      modelId: opts.modelId || null,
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
    if (opts.modelId) init.model_id = String(opts.modelId);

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

  setModel(modelId) {
    const mid = modelId ? String(modelId) : '';
    this.status.modelId = mid || null;
    if (this._lastOpts) this._lastOpts.modelId = mid || null;
    if (!this._rslBusy && this._rslLive.modelId && this._rslLive.modelId !== mid) {
      this._rslLive = {
        ...this._rslLive,
        running: false,
        stopping: false,
        modelId: mid || null,
        stage: 'idle',
        startValue: null,
        report: null,
        error: null,
      };
    }
    if (!this.status.running || !this.proc) return false;
    try {
      this._write({ op: 'set_model', model_id: mid });
      return true;
    } catch {
      return false;
    }
  }

  async rslStatus({ modelId = null, timeoutMs = 10000 } = {}) {
    if (!this.status.running) throw new Error('agent bridge not running');
    return await new Promise((resolve, reject) => {
      let done = false;
      const timer = setTimeout(() => {
        if (done) return;
        done = true;
        off();
        reject(new Error('rsl_status timed out'));
      }, timeoutMs);
      const off = this.onEvent((ev) => {
        if (ev.type === 'rsl_status') {
          if (done) return;
          done = true;
          clearTimeout(timer);
          off();
          resolve(ev);
        }
      });
      try {
        const msg = { op: 'rsl_status' };
        const eff = modelId != null ? modelId : this.status.modelId;
        if (eff) msg.model_id = String(eff);
        this._write(msg);
      } catch (e) {
        done = true;
        clearTimeout(timer);
        off();
        reject(e);
      }
    });
  }

  async rslEvolve({ generations = 1, tasksPerGen = 4, kRollouts = 2, refineDepth = 2, evalSuiteLimit = 16, modelId = null, emit, signal } = {}) {
    if (!this.status.running) throw new Error('agent bridge not running');
    if (this._turnBusy) throw new Error('turn already in progress');
    if (signal && signal.aborted) throw new Error('aborted');
    const rslId = randomUUID();
    let settled = false;
    let resolveEv;
    let rejectEv;
    const promise = new Promise((resolve, reject) => {
      resolveEv = resolve;
      rejectEv = reject;
    });
    const finishOk = (ev) => {
      if (settled) return;
      settled = true;
      resolveEv(ev);
    };
    const finishErr = (err) => {
      if (settled) return;
      settled = true;
      rejectEv(err instanceof Error ? err : new Error(String(err || 'rsl_evolve error')));
    };
    const onEv = (ev) => {
      if (ev.rsl_id && ev.rsl_id !== rslId) return;
      if (ev.type === 'rsl_start' || ev.type === 'rsl_event' || ev.type === 'rsl_done') {
        if (typeof emit === 'function') emit(ev);
        if (ev.type === 'rsl_done') finishOk(ev);
      } else if (ev.type === 'error' && (ev.rsl_id === rslId || (!ev.rsl_id && !this.proc))) {
        finishErr(ev.error || 'rsl_evolve failed');
      }
    };
    const off = this.onEvent(onEv);
    const onAbort = () => finishErr('aborted');
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
    this._turnBusy = true;
    try {
      const msg = {
        op: 'rsl_evolve',
        id: rslId,
        generations: Number(generations),
        tasks_per_gen: Number(tasksPerGen),
        k_rollouts: Number(kRollouts),
        refine_depth: Number(refineDepth),
        eval_suite_limit: Number(evalSuiteLimit),
      };
      const eff = modelId != null ? modelId : this.status.modelId;
      if (eff) msg.model_id = String(eff);
      this._write(msg);
      return await promise;
    } finally {
      this._turnBusy = false;
      off();
      if (signal) signal.removeEventListener('abort', onAbort);
      if (this._reloadWhenIdle) {
        this._reloadWhenIdle = false;
        this._reloadIfNeeded().catch(() => {});
      }
    }
  }

  onRslEvent(fn) {
    this._rslSubscribers.add(fn);
    return () => this._rslSubscribers.delete(fn);
  }

  _emitRsl(ev) {
    for (const fn of this._rslSubscribers) {
      try { fn(ev); } catch { /* */ }
    }
  }

  rslLiveState() {
    const s = this._rslLive;
    const elapsedSeconds = s.running && s.startedAtMs
      ? Math.max(0, (Date.now() - s.startedAtMs) / 1000)
      : (s.report ? Number(s.report.elapsed_seconds || 0) : 0);
    const remainingSeconds = s.running && s.durationSeconds > 0
      ? Math.max(0, s.durationSeconds - elapsedSeconds)
      : 0;
    return {
      ...s,
      elapsedSeconds: Math.round(elapsedSeconds * 10) / 10,
      remainingSeconds: Math.round(remainingSeconds * 10) / 10,
    };
  }

  startEnhancementPass({ durationSeconds = 300, tasksPerGen = 3, kRollouts = 2, refineDepth = 2, evalSuiteLimit = 12, modelId = null } = {}) {
    if (!this.status.running) throw new Error('agent bridge not running');
    if (this._turnBusy || this._rslBusy) throw new Error('model is already busy');
    const dur = Math.max(10, Math.min(14400, Number(durationSeconds) || 300));
    const rslId = randomUUID();
    const effModel = modelId != null ? String(modelId) : (this.status.modelId || '');
    this._turnBusy = true;
    this._rslBusy = true;
    this._rslLive = {
      running: true,
      stopping: false,
      rslId,
      modelId: effModel || null,
      startedAtMs: Date.now(),
      durationSeconds: dur,
      stage: 'starting',
      generation: 0,
      generationsAttempted: 0,
      generationsPromoted: 0,
      tasksProposed: 0,
      tasksVerified: 0,
      tasksRejected: 0,
      frontierFound: 0,
      lastNote: '',
      startValue: null,
      report: null,
      error: null,
    };

    const cleanup = () => {
      if (this._rslOff) {
        this._rslOff();
        this._rslOff = null;
      }
      this._rslBusy = false;
      this._turnBusy = false;
      if (this._reloadWhenIdle) {
        this._reloadWhenIdle = false;
        this._reloadIfNeeded().catch(() => {});
      }
    };

    this._rslOff = this.onEvent((ev) => {
      if (ev.rsl_id && ev.rsl_id !== rslId) return;
      if (ev.type === 'rsl_start') {
        this._rslLive.stage = 'running';
        this._emitRsl({ ...ev, live: this.rslLiveState() });
      } else if (ev.type === 'rsl_stopping') {
        this._rslLive.stopping = true;
        this._rslLive.stage = 'stopping';
        this._emitRsl({ ...ev, live: this.rslLiveState() });
      } else if (ev.type === 'rsl_event') {
        if (ev.stage) this._rslLive.stage = ev.stage;
        if (typeof ev.generation === 'number') this._rslLive.generation = ev.generation;
        if (typeof ev.current_generation === 'number') this._rslLive.generation = ev.current_generation;
        if (typeof ev.generations_attempted === 'number') this._rslLive.generationsAttempted = ev.generations_attempted;
        if (typeof ev.generations_promoted === 'number') this._rslLive.generationsPromoted = ev.generations_promoted;
        if (ev.stage === 'proposing_task') {
          this._rslLive.tasksProposed += 1;
          this._rslLive.lastNote = `${ev.domain || ''}/${ev.task_type || ''} (diff ${ev.difficulty || ''})`;
        } else if (ev.stage === 'task_verified') {
          this._rslLive.tasksVerified += 1;
          this._rslLive.lastNote = `verified ${ev.domain || ''}/${ev.task_type || ''}`;
        } else if (ev.stage === 'task_rejected') {
          this._rslLive.tasksRejected += 1;
          this._rslLive.lastNote = ev.reason ? `rejected: ${ev.reason}` : 'proposal rejected';
        } else if (ev.stage === 'frontier_discovered') {
          this._rslLive.frontierFound += 1;
        }
        if (typeof ev.start_value === 'number') this._rslLive.startValue = ev.start_value;
        this._emitRsl({ ...ev, live: this.rslLiveState() });
      } else if (ev.type === 'rsl_done') {
        this._rslLive.running = false;
        this._rslLive.stopping = false;
        this._rslLive.stage = 'done';
        if (ev.report) {
          this._rslLive.report = ev.report;
          this._rslLive.startValue = ev.report.start_value;
          this._rslLive.generation = ev.report.end_generation;
          this._rslLive.generationsAttempted = ev.report.generations_attempted;
          this._rslLive.generationsPromoted = ev.report.generations_promoted;
        }
        cleanup();
        this._emitRsl({ ...ev, live: this.rslLiveState() });
      } else if (ev.type === 'error' && (ev.rsl_id === rslId || (!ev.rsl_id && !this.proc))) {
        this._rslLive.running = false;
        this._rslLive.stopping = false;
        this._rslLive.stage = 'error';
        this._rslLive.error = ev.error || 'neural enhancement pass failed';
        cleanup();
        this._emitRsl({ ...ev, live: this.rslLiveState() });
      }
    });

    try {
      const msg = {
        op: 'rsl_enhance',
        id: rslId,
        duration_seconds: dur,
        tasks_per_gen: Number(tasksPerGen),
        k_rollouts: Number(kRollouts),
        refine_depth: Number(refineDepth),
        eval_suite_limit: Number(evalSuiteLimit),
      };
      if (effModel) msg.model_id = effModel;
      this._write(msg);
    } catch (e) {
      this._rslLive.running = false;
      this._rslLive.stage = 'error';
      this._rslLive.error = String(e.message || e);
      cleanup();
      throw e;
    }

    const snap = this.rslLiveState();
    this._emitRsl({ type: 'rsl_snapshot', live: snap });
    return snap;
  }

  stopEnhancementPass() {
    if (!this._rslBusy || !this.proc) {
      return { ok: true, running: false, stopping: false, live: this.rslLiveState() };
    }
    this._rslLive.stopping = true;
    this._rslLive.stage = 'stopping';
    this._write({ op: 'rsl_stop' });
    const snap = this.rslLiveState();
    this._emitRsl({ type: 'rsl_stopping', rsl_id: this._rslLive.rslId, running: true, live: snap });
    return { ok: true, running: true, stopping: true, live: snap };
  }
}

module.exports = { AgentBridge, RISKY };
