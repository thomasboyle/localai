'use strict';
const { spawn, execFile } = require('child_process');
const http = require('http');
const fs = require('fs');
const path = require('path');
const { DATA } = require('./paths');

const state = {
  child: null,
  adopted: false,
  modelPath: null,
  mmprojPath: null,
  port: 8081,
  starting: false,
  lastError: null,
  startedAt: null,
  loadGen: 0,
  phase: 'idle',
  percent: null,
  message: '',
  logPath: path.join(DATA, 'server.log'),
};

/** @type {Set<(ev: object) => void>} */
const listeners = new Set();

function emit(ev) {
  const event = {
    ts: Date.now(),
    loadGen: state.loadGen,
    phase: state.phase,
    percent: state.percent,
    message: state.message,
    modelPath: state.modelPath,
    port: state.port,
    ready: state.phase === 'ready',
    ...ev,
  };
  if (ev.phase) state.phase = ev.phase;
  if (ev.percent != null) state.percent = ev.percent;
  if (ev.message != null) state.message = ev.message;
  for (const fn of listeners) {
    try { fn(event); } catch { /* */ }
  }
}

function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function httpGetJson(url, timeoutMs = 3000) {
  return new Promise((resolve, reject) => {
    const req = http.get(url, { timeout: timeoutMs }, (res) => {
      let buf = '';
      res.on('data', (c) => (buf += c));
      res.on('end', () => {
        try {
          resolve({ status: res.statusCode, body: JSON.parse(buf || '{}') });
        } catch (e) {
          resolve({ status: res.statusCode, body: buf, parseError: String(e) });
        }
      });
    });
    req.on('error', reject);
    req.on('timeout', () => {
      req.destroy();
      reject(new Error('timeout'));
    });
  });
}

async function probe(port) {
  try {
    const health = await httpGetJson(`http://127.0.0.1:${port}/health`);
    let props = null;
    try {
      const p = await httpGetJson(`http://127.0.0.1:${port}/props`);
      props = p.body;
    } catch {
      /* optional */
    }
    return { ok: health.status === 200, health: health.body, props };
  } catch {
    return { ok: false };
  }
}

function findRunningServers() {
  return new Promise((resolve) => {
    if (process.platform !== 'win32') return resolve([]);
    const ps = `
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -match 'llama-server' } |
  Select-Object ProcessId,Name,CommandLine |
  ConvertTo-Json -Compress
`;
    execFile(
      'powershell.exe',
      ['-NoProfile', '-Command', ps],
      { timeout: 15000, windowsHide: true },
      (err, stdout) => {
        if (err || !stdout.trim()) return resolve([]);
        try {
          const raw = JSON.parse(stdout);
          const arr = Array.isArray(raw) ? raw : [raw];
          resolve(arr.filter(Boolean));
        } catch {
          resolve([]);
        }
      }
    );
  });
}

function parsePortFromCmd(cmd) {
  if (!cmd) return null;
  const m = cmd.match(/--port\s+(\d+)/i) || cmd.match(/-p\s+(\d+)/);
  return m ? Number(m[1]) : null;
}

function parseModelFromCmd(cmd) {
  if (!cmd) return null;
  const m = cmd.match(/(?:^|\s)-m\s+"?([^"\s]+)"?/i) || cmd.match(/--model\s+"?([^"\s]+)"?/i);
  return m ? m[1] : null;
}

function samePath(a, b) {
  if (!a || !b) return false;
  return path.resolve(a).toLowerCase() === path.resolve(b).toLowerCase();
}

async function adoptIfMatching(settings, modelPath) {
  const servers = await findRunningServers();
  for (const s of servers) {
    const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
    const model = parseModelFromCmd(s.CommandLine);
    const probeResult = await probe(port);
    if (!probeResult.ok) continue;
    const sameModel = !modelPath || (model && samePath(model, modelPath));
    if (sameModel || !modelPath) {
      state.child = null;
      state.adopted = true;
      state.modelPath = model || modelPath;
      state.port = port;
      state.startedAt = Date.now();
      state.lastError = null;
      state.phase = 'ready';
      state.percent = 100;
      state.message = 'Adopted';
      return { adopted: true, pid: s.ProcessId, port, model: state.modelPath, props: probeResult.props };
    }
  }
  const p = await probe(settings.llama_port);
  if (p.ok) {
    // Only treat as adopt-for-model if props/model match or modelPath unset
    const propsPath = p.props && (p.props.model_path || p.props.model_alias);
    if (!modelPath || (propsPath && samePath(propsPath, modelPath))) {
      state.adopted = true;
      state.child = null;
      state.port = settings.llama_port;
      state.modelPath = modelPath || propsPath || state.modelPath;
      state.startedAt = Date.now();
      state.phase = 'ready';
      state.percent = 100;
      state.message = 'Adopted by port';
      return { adopted: true, port: state.port, props: p.props, note: 'adopted by port health' };
    }
  }
  return null;
}

function isGpuLayersAuto(v) {
  if (v == null || v === '') return true;
  if (typeof v === 'string') {
    const s = v.trim().toLowerCase();
    return s === 'auto' || s === 'default' || s === '-1';
  }
  if (typeof v === 'number') return v < 0;
  return false;
}

function extrasHasFlag(extras, names) {
  const set = new Set(names);
  return extras.some((a) => set.has(String(a)));
}

function stripExtrasFlags(extras, names, { stripValues = true } = {}) {
  const set = new Set(names);
  const out = [];
  for (let i = 0; i < extras.length; i++) {
    const a = String(extras[i]);
    if (set.has(a)) {
      if (stripValues && i + 1 < extras.length && !String(extras[i + 1]).startsWith('-')) i++;
      continue;
    }
    // Also drop -ot patterns that pin all MoE experts to CPU (defeats auto packing).
    if ((a === '-ot' || a === '--override-tensor') && i + 1 < extras.length) {
      const val = String(extras[i + 1]);
      if (/exps\s*=\s*CPU/i.test(val) || /ffn_.*exps.*=\s*CPU/i.test(val)) {
        i++;
        continue;
      }
    }
    out.push(extras[i]);
  }
  return out;
}

/**
 * Auto GPU offload policy:
 * - Default gpu_layers=auto → pass -ngl auto and keep -fit on so llama.cpp packs
 *   dense tensors first, then WHOLE MoE expert layers into remaining VRAM.
 * - Context (-c) is already set to settings.context_size (Thomas uses 32768); fit
 *   budgets KV for that. We also force -fitc >= context so fit will not shrink ctx,
 *   and keep a small -fitt compute/fragmentation margin (not a substitute for 32k KV).
 * - Dense models: same -ngl auto + -fit path.
 * - Manual numeric gpu_layers: pass -ngl N and turn fit off (fit aborts when ngl is set).
 */
function buildArgs(settings, modelPath, mmprojPath) {
  const ctx = Number(settings.context_size) || 32768;
  const isInkling2Loop = /inkling-2-mini/i.test(path.basename(modelPath || ''));
  const autoNgl = isGpuLayersAuto(settings.gpu_layers) && !isInkling2Loop;
  const nglArg = isInkling2Loop ? '99' : (autoNgl ? 'auto' : String(settings.gpu_layers));

  const args = [
    '-m', modelPath,
    '--host', '127.0.0.1',
    '--port', String(settings.llama_port),
    '-c', String(ctx),
    '-ngl', nglArg,
    '-t', String(settings.threads),
    '--metrics',
    '--no-ui',
  ];
  if (settings.flash_attn) args.push('-fa', 'on');
  if (settings.parallel_slots) args.push('-np', String(settings.parallel_slots));
  if (settings.reasoning) args.push('--reasoning', String(settings.reasoning));
  // Extract <think>/channel thought into reasoning_content for every thinking model.
  // Skip if the user already set --reasoning-format in extra_args.
  const extrasHasReasonFmt = Array.isArray(settings.extra_args) && settings.extra_args.some((a) => a === '--reasoning-format');
  if (!extrasHasReasonFmt) args.push('--reasoning-format', 'deepseek');
  if (mmprojPath) args.push('--mmproj', mmprojPath);
  // Pioneer: MTP pairing. Prefer the MTP head embedded in the main GGUF (blk.N.nextn.*):
  // it shares the main output head + embeddings (no duplicate 1.3 GB sidecar in VRAM), and
  // -fit fills back-to-front (output head, then the MTP block) so the MTP lands on the GPU first.
  // Fall back to a sidecar mtp-<model>.gguf only when the main file has no embedded head.
  try {
    const pth = require('path');
    const fsx = require('fs');
    let embedded = false;
    try {
      const fd = fsx.openSync(modelPath, 'r');
      const buf = Buffer.alloc(32 * 1024 * 1024); // header incl. ~11 MB vocab precedes tensor names
      const n = fsx.readSync(fd, buf, 0, buf.length, 0);
      fsx.closeSync(fd);
      embedded = buf.subarray(0, n).includes('.nextn.eh_proj');
    } catch (e) { /* unreadable header: treat as no embedded head */ }
    const mtpPath = pth.join(pth.dirname(modelPath), 'mtp-' + pth.basename(modelPath));
    if (embedded) {
      args.push('--spec-type', 'draft-mtp', '--spec-draft-n-max', '1'); // Pioneer 2026-11-04: measured best on 27B
    } else if (fsx.existsSync(mtpPath)) {
      args.push('-md', mtpPath, '--spec-type', 'draft-mtp', '--spec-draft-n-max', '1', '-ngld', 'all');
    }
  } catch (e) { /* no MTP pairing */ }

  let extrasRaw = Array.isArray(settings.extra_args) ? settings.extra_args.slice() : [];
  if (isInkling2Loop) {
    extrasRaw = stripExtrasFlags(extrasRaw, ['-fit', '--fit', '-fitt', '--fit-target', '-fitc', '--fit-ctx', '-ub', '--ubatch-size', '-tb', '--threads-batch', '-ot', '--override-tensor', '-lm', '--load-mode', '--no-op-offload', '--spec-type', '--spec-ngram-simple-size-n', '--spec-ngram-simple-size-m', '-ctk', '--cache-type-k', '-ctv', '--cache-type-v']);
    extrasRaw.push(
      '-fit', 'off',
      '--no-op-offload',
      '--load-mode', 'none',
      '-tb', '16',
      '-ub', '512',
      '-ctk', 'q4_0',
      '-ctv', 'q4_0',
      '-ot', 'blk\\.([0-5]|1[5-9]|2[0-3])\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU',
      // size_m must be >= size_n or ngram-simple never emits a draft. 48-token
      // verifies stall a ~15 t/s model for several seconds on a miss.
      '--spec-type', 'ngram-simple',
      '--spec-ngram-simple-size-n', '4',
      '--spec-ngram-simple-size-m', '4'
    );
  } else if (autoNgl) {
    // Auto mode: let fit pack whole MoE experts. Drop flags that force all experts onto CPU.
    extrasRaw = stripExtrasFlags(extrasRaw, ['-cmoe', '--cpu-moe', '-ncmoe', '--n-cpu-moe', '--moe-cache-mib']);
    // Fit installs tensor overrides for partial MoE offload; mmap+overrides is slower.
    // load-mode none for MoE auto path.
    try {
      const { readGgufMeta } = require('./ggufMeta');
      const meta = readGgufMeta(modelPath);
      if (meta && meta.isMoE && !extrasHasFlag(extrasRaw, ['-lm', '--load-mode'])) {
        extrasRaw.push('--load-mode', 'none');
      }
    } catch (e) { /* meta unreadable: skip */ }
  }

  // Ensure jinja
  const extras = extrasRaw.includes('--jinja') ? extrasRaw.slice() : extrasRaw.concat(['--jinja']);

  // Inject / normalize fit policy for auto offload.
  // -fit on + -ngl auto: llama.cpp fills dense, then converts dense-only layers into full
  // MoE layers (whole experts) until VRAM is used, reserving KV for -c.
  if (autoNgl) {
    if (!extrasHasFlag(extras, ['-fit', '--fit'])) {
      extras.push('-fit', 'on');
    } else {
      // Force on if user left a stale "off"
      for (let i = 0; i < extras.length; i++) {
        if ((extras[i] === '-fit' || extras[i] === '--fit') && i + 1 < extras.length) {
          extras[i + 1] = 'on';
        }
      }
    }
    // Keep context at Thomas's size — fit must not shrink below -c.
    if (!extrasHasFlag(extras, ['-fitc', '--fit-ctx'])) {
      extras.push('-fitc', String(ctx));
    } else {
      for (let i = 0; i < extras.length; i++) {
        if ((extras[i] === '-fitc' || extras[i] === '--fit-ctx') && i + 1 < extras.length) {
          const cur = Number(extras[i + 1]);
          if (!Number.isFinite(cur) || cur < ctx) extras[i + 1] = String(ctx);
        }
      }
    }
    // Small compute/fragmentation margin only. 32k KV is covered by -c / -fitc, not -fitt.
    if (!extrasHasFlag(extras, ['-fitt', '--fit-target'])) {
      extras.push('-fitt', '256');
    }
  } else {
    // Manual -ngl: fit cannot adjust n_gpu_layers (aborts). Prefer fit off unless user set it.
    if (!extrasHasFlag(extras, ['-fit', '--fit'])) {
      extras.push('-fit', 'off');
    }
  }

  const skip = new Set([
    '-m', '--host', '--port', '-c', '-ngl', '--gpu-layers', '--n-gpu-layers',
    '-t', '--metrics', '--no-ui', '-fa', '-np', '--reasoning', '--reasoning-format', '--mmproj',
  ]);
  for (let i = 0; i < extras.length; i++) {
    const a = extras[i];
    if (skip.has(a)) {
      if (i + 1 < extras.length && !String(extras[i + 1]).startsWith('-')) i++;
      continue;
    }
    args.push(a);
  }
  return args;
}
function parseServerLine(line, gen) {
  if (gen !== state.loadGen) return;
  const s = line.trim();
  if (!s) return;
  let percent = null;
  const pct = s.match(/(\d{1,3})\s*%/);
  if (pct) percent = Math.min(100, Number(pct[1]));

  if (/loading model|llama_model_loader|load model/i.test(s)) {
    emit({ loadGen: gen, phase: 'loading_weights', percent: percent ?? state.percent ?? 0, message: s.slice(0, 200) });
  } else if (/load_tensors|loading.*tensor|ggml_backend/i.test(s)) {
    emit({ loadGen: gen, phase: 'loading_weights', percent: percent ?? state.percent, message: s.slice(0, 200) });
  } else if (/model loaded|finished.*load/i.test(s)) {
    emit({ loadGen: gen, phase: 'warming', percent: percent ?? 95, message: s.slice(0, 200) });
  } else if (/listening on|server is listening|http:\/\//i.test(s)) {
    emit({ loadGen: gen, phase: 'warming', percent: 98, message: s.slice(0, 200) });
  } else if (percent != null && state.phase === 'loading_weights') {
    emit({ loadGen: gen, phase: 'loading_weights', percent, message: s.slice(0, 200) });
  }
}

function killPid(pid) {
  return new Promise((resolve) => {
    if (!pid) return resolve();
    if (process.platform === 'win32') {
      execFile('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true }, () => resolve());
    } else {
      try { process.kill(pid, 'SIGTERM'); } catch { /* */ }
      resolve();
    }
  });
}

async function stopOwned() {
  if (state.child && !state.adopted) {
    const c = state.child;
    const pid = c.pid;
    try { c.kill(); } catch { /* */ }
    await killPid(pid);
    state.child = null;
    await sleep(800);
  }
}

async function stopServerOnPort(port, gen) {
  if (gen !== state.loadGen) return;
  emit({ loadGen: gen, phase: 'stopping_old', message: `Stopping process on port ${port}Ã¢â‚¬Â¦` });
  if (gen !== state.loadGen) return;
  await stopOwned();
  if (gen !== state.loadGen) return;
  const servers = await findRunningServers();
  for (const s of servers) {
    if (gen !== state.loadGen) return;
    const p = parsePortFromCmd(s.CommandLine);
    if (p === port || (!p && port === 8081)) {
      // Never kill a server that already matches the *current* (newer) desired model
      const model = parseModelFromCmd(s.CommandLine);
      if (model && state.modelPath && samePath(model, state.modelPath) && gen !== state.loadGen) return;
      if (gen !== state.loadGen) return;
      await killPid(s.ProcessId);
    }
  }
  for (let i = 0; i < 30; i++) {
    if (gen !== state.loadGen) return;
    const pr = await probe(port);
    if (!pr.ok) break;
    await sleep(500);
  }
  if (gen === state.loadGen) state.adopted = false;
  await sleep(200);
}

/**
 * Begin a model select/load. Returns loadGen immediately semantics via emit.
 * Stale gens are ignored.
 */
async function selectModel(settings, modelPath, mmprojPath) {
  const gen = ++state.loadGen;
  state.starting = true;
  state.lastError = null;
  state.percent = 0;
  state.modelPath = modelPath;
  state.mmprojPath = mmprojPath || null;
  state.port = settings.llama_port;
  emit({ loadGen: gen, phase: 'queued', percent: 0, message: 'QueuedÃ¢â‚¬Â¦' });

  try {
    if (!modelPath) throw new Error('No model path');
    if (!fs.existsSync(modelPath)) throw new Error(`model not found: ${modelPath}`);

    // Adopt if already serving this model
    emit({ loadGen: gen, phase: 'starting', percent: 5, message: 'Checking for running llama-serverÃ¢â‚¬Â¦' });
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    const servers = await findRunningServers();
    for (const s of servers) {
      const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
      const model = parseModelFromCmd(s.CommandLine);
      if (model && samePath(model, modelPath)) {
        const pr = await probe(port);
        if (pr.ok) {
          if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
          state.child = null;
          state.adopted = true;
          state.port = port;
          state.modelPath = modelPath;
          state.mmprojPath = mmprojPath || null;
          state.startedAt = Date.now();
          state.starting = false;
          emit({ loadGen: gen, phase: 'ready', percent: 100, message: `Adopted pid ${s.ProcessId} on :${port}`, adopted: true, ready: true, props: pr.props });
          return { adopted: true, loadGen: gen, port, pid: s.ProcessId };
        }
      }
    }

    // Also adopt via /props on configured port
    const portProbe = await probe(settings.llama_port);
    if (portProbe.ok) {
      const propsPath = portProbe.props && (portProbe.props.model_path || portProbe.props.model_alias);
      if (propsPath && samePath(propsPath, modelPath)) {
        if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
        state.adopted = true;
        state.child = null;
        state.port = settings.llama_port;
        state.startedAt = Date.now();
        state.starting = false;
        emit({ loadGen: gen, phase: 'ready', percent: 100, message: `Adopted existing server on :${settings.llama_port}`, adopted: true, ready: true, props: portProbe.props });
        return { adopted: true, loadGen: gen, port: settings.llama_port };
      }
    }

    // Different model (or nothing) Ã¢â€ â€™ stop whatever holds the port, then start
    if (portProbe.ok || servers.length) {
      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
      await stopServerOnPort(settings.llama_port, gen);
      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
      // If a newer load already finished, stop.
      if (state.phase === 'ready' && state.loadGen !== gen) return { cancelled: true, loadGen: gen };
    }

    if (!fs.existsSync(settings.llama_server_path)) {
      throw new Error(`llama-server not found: ${settings.llama_server_path}`);
    }

    emit({ loadGen: gen, phase: 'starting', percent: 10, message: 'Starting llama-serverÃ¢â‚¬Â¦' });
    const args = buildArgs(settings, modelPath, mmprojPath);
    const binDir = path.dirname(settings.llama_server_path);
    fs.mkdirSync(DATA, { recursive: true });
    const logPath = state.logPath;
    fs.appendFileSync(logPath, `\n==== start gen=${gen} ${new Date().toISOString()} ====\n${settings.llama_server_path} ${args.join(' ')}\n`);

    const cudaCandidates = [
      'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.9\\bin',
      'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin',
      'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.4\\bin',
      'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.1\\bin',
    ];
    let pathExtra = '';
    for (const c of cudaCandidates) {
      if (fs.existsSync(c)) { pathExtra = c; break; }
    }
    const childEnv = { ...process.env };
    if (pathExtra) {
      childEnv.PATH = pathExtra + (process.platform === 'win32' ? ';' : ':') + (childEnv.PATH || '');
    }
    childEnv.PATH = binDir + (process.platform === 'win32' ? ';' : ':') + (childEnv.PATH || '');

    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    const child = spawn(settings.llama_server_path, args, {
      cwd: binDir,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: childEnv,
    });
    state.child = child;
    state.adopted = false;
    state.startedAt = Date.now();

    let lineBuf = '';
    const onChunk = (buf) => {
      const text = buf.toString('utf8');
      try { fs.appendFileSync(logPath, text); } catch { /* */ }
      lineBuf += text;
      const parts = lineBuf.split(/\r?\n/);
      lineBuf = parts.pop() || '';
      for (const line of parts) parseServerLine(line, gen);
    };
    child.stdout.on('data', onChunk);
    child.stderr.on('data', onChunk);

    child.on('exit', (code, signal) => {
      try {
        fs.appendFileSync(path.join(DATA, 'server.exit'), `${code} ${signal || ''} gen=${gen} ${new Date().toISOString()}\n`);
      } catch { /* */ }
      if (state.child === child) state.child = null;
      if (gen === state.loadGen && state.phase !== 'ready') {
        state.lastError = `llama-server exited early code=${code}`;
        state.starting = false;
        emit({ loadGen: gen, phase: 'error', message: state.lastError, error: state.lastError, ready: false });
      }
    });

    emit({ loadGen: gen, phase: 'loading_weights', percent: 15, message: 'Process started; loading weightsÃ¢â‚¬Â¦', pid: child.pid });

    const deadline = Date.now() + 300000;
    while (Date.now() < deadline) {
      if (gen !== state.loadGen) {
        try { child.kill(); } catch { /* */ }
        await killPid(child.pid);
        return { cancelled: true, loadGen: gen };
      }
      if (child.exitCode != null) {
        throw new Error(`llama-server exited early code=${child.exitCode}; see data/server.log`);
      }
      const p = await probe(state.port);
      if (p.ok) {
        if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
        state.starting = false;
        state.phase = 'ready';
        emit({ loadGen: gen, phase: 'ready', percent: 100, message: 'Health OK', ready: true, props: p.props, pid: child.pid });
        return { started: true, loadGen: gen, pid: child.pid, port: state.port, props: p.props, args };
      }
      emit({ loadGen: gen, phase: state.phase === 'warming' ? 'warming' : 'loading_weights', message: state.message || 'Waiting for healthÃ¢â‚¬Â¦' });
      await sleep(500);
    }
    throw new Error('llama-server health timeout');
  } catch (e) {
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
    state.lastError = String(e.message || e);
    state.starting = false;
    emit({ loadGen: gen, phase: 'error', percent: null, message: state.lastError, error: state.lastError, ready: false });
    throw e;
  } finally {
    if (gen === state.loadGen) state.starting = state.phase !== 'ready' && state.phase !== 'error' ? state.starting : false;
  }
}

/** Bump gen so in-flight selectModel cancels. */
function cancelCurrentLoad() {
  state.loadGen += 1;
  const child = state.child;
  if (child && state.phase !== 'ready') {
    try { child.kill(); } catch { /* */ }
    if (child.pid) killPid(child.pid);
    state.child = null;
  }
  emit({ loadGen: state.loadGen, phase: 'idle', message: 'Cancelled', ready: false });
  return state.loadGen;
}


/**
 * Stop only the llama-server bound to `port` (owned child or adopted).
 * Does not kill unrelated llama-server / bench processes on other ports.
 */
async function stopServedPort(port) {
  const target = Number(port) || state.port || 8081;
  const before = await findRunningServers();
  const matched = [];
  for (const s of before) {
    const p = parsePortFromCmd(s.CommandLine);
    if (p === target) matched.push(s);
  }
  // Also stop owned child if it matches
  if (state.child && state.child.pid && (!state.port || state.port === target)) {
    matched.push({ ProcessId: state.child.pid, CommandLine: '(owned child)' });
  }
  const killed = [];
  const seen = new Set();
  for (const s of matched) {
    const pid = s.ProcessId;
    if (!pid || seen.has(pid)) continue;
    seen.add(pid);
    await killPid(pid);
    killed.push(pid);
  }
  if (state.child && seen.has(state.child.pid)) state.child = null;
  state.adopted = false;
  if (state.port === target) {
    state.phase = 'idle';
    state.ready = false;
    state.message = 'Unloaded (no UI clients)';
    state.percent = null;
  }
  // wait until probe fails
  for (let i = 0; i < 40; i++) {
    const pr = await probe(target);
    if (!pr.ok) break;
    await sleep(250);
  }
  emit({ phase: 'idle', message: 'Unloaded (no UI clients)', ready: false, percent: null });
  return { port: target, killed, remaining: (await findRunningServers()).map((s) => s.ProcessId) };
}

function status() {
  return {
    running: Boolean(state.child) || state.adopted || state.phase === 'ready',
    adopted: state.adopted,
    pid: state.child ? state.child.pid : null,
    modelPath: state.modelPath,
    mmprojPath: state.mmprojPath,
    port: state.port,
    starting: state.starting,
    lastError: state.lastError,
    startedAt: state.startedAt,
    loadGen: state.loadGen,
    phase: state.phase,
    percent: state.percent,
    message: state.message,
    ready: state.phase === 'ready' && !state.starting,
  };
}

function baseUrl() {
  return `http://127.0.0.1:${state.port || 8081}`;
}

// Back-compat wrappers
async function start(settings, modelPath, mmprojPath) {
  return selectModel(settings, modelPath, mmprojPath);
}
async function forceSwap(settings, modelPath, mmprojPath) {
  return selectModel(settings, modelPath, mmprojPath);
}

module.exports = {
  state,
  probe,
  findRunningServers,
  adoptIfMatching,
  start,
  forceSwap,
  selectModel,
  cancelCurrentLoad,
  stopOwned,
  stopServedPort,
  status,
  baseUrl,
  buildArgs,
  subscribe,
  emit,
};
