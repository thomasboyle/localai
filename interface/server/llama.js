'use strict';
const { spawn, execFile } = require('child_process');
const http = require('http');
const fs = require('fs');
const path = require('path');
const { DATA } = require('./paths');
const {
  readGgufMeta,
  isInklingBnl,
  planInklingBnlLaunch,
  planLoopedMoePlacement,
  planFullGpuLaunch,
  planDenseFullGpuLaunch,
} = require('./ggufMeta');
const {
  draftPairsWithTarget,
  findPairedDraftForTarget,
  inferChainedSpecFromDraftFilename,
  inferDraftSpecType,
} = require('./models');

const state = {
  child: null,
  adopted: false,
  adoptedPid: null,
  modelPath: null,
  mmprojPath: null,
  serverPath: null,
  runtime: null,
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
    serverPath: state.serverPath,
    runtime: state.runtime,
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

let activeLoadWake = null;

function wakeActiveLoad() {
  const fn = activeLoadWake;
  if (fn) {
    activeLoadWake = null;
    try { fn(); } catch { /* */ }
  }
}

function sleepInterruptible(ms) {
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      if (activeLoadWake === finish) activeLoadWake = null;
      resolve();
    };
    const timer = setTimeout(finish, ms);
    activeLoadWake = finish;
  });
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

async function probe(port, { includeProps = true, timeoutMs = 3000 } = {}) {
  try {
    const health = await httpGetJson(`http://127.0.0.1:${port}/health`, timeoutMs);
    let props = null;
    if (includeProps && health.status === 200) {
      try {
        const p = await httpGetJson(`http://127.0.0.1:${port}/props`, timeoutMs);
        props = p.body;
      } catch {
        /* optional */
      }
    }
    return { ok: health.status === 200, status: health.status, health: health.body, props };
  } catch {
    return { ok: false };
  }
}

function isLlamaProbe(pr) {
  if (!pr) return false;
  if (pr.ok) {
    if (pr.health && typeof pr.health === 'object' && 'status' in pr.health) return true;
    if (pr.props && typeof pr.props === 'object' && (
      'model_path' in pr.props ||
      'model_alias' in pr.props ||
      'default_generation_settings' in pr.props ||
      'total_slots' in pr.props ||
      'build_info' in pr.props
    )) return true;
  }
  // llama-server returns 503 {"error":{"message":"Loading model",...}} while loading weights.
  if (pr.status === 503 && pr.health && typeof pr.health === 'object') {
    const msg = String(pr.health.error?.message || pr.health.status || '');
    if (/loading model/i.test(msg)) return true;
  }
  return false;
}

function parsePosixPsOutput(stdout) {
  const out = [];
  for (const rawLine of String(stdout || '').split(/\r?\n/)) {
    const m = rawLine.match(/^\s*(\d+)\s+(.*)$/);
    if (!m) continue;
    const pid = Number(m[1]);
    const cmd = m[2].trim();
    if (!pid || !cmd || pid === process.pid) continue;
    const head = cmd.replace(/\s+-.*/, '').trim().replace(/^["']|["']$/g, '');
    const base = path.basename(head);
    if (!/^llama-server(?:\.exe)?$/i.test(base)) continue;
    if (/\s/.test(head) && !/^(\/|\.\.?\/)/.test(head)) continue;
    out.push({
      ProcessId: pid,
      Name: base,
      ExecutablePath: head,
      CommandLine: cmd,
    });
  }
  return out;
}

function parseWinTasklistOutput(stdout) {
  const pids = [];
  for (const rawLine of String(stdout || '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || !line.startsWith('"')) continue;
    const m = line.match(/^"([^"]+)","(\d+)"/);
    if (!m) continue;
    if (!/^llama-server(?:\.exe)?$/i.test(m[1])) continue;
    const pid = Number(m[2]);
    if (Number.isInteger(pid) && pid > 0 && pid !== process.pid) pids.push(pid);
  }
  return pids;
}

function findRunningServers() {
  return new Promise((resolve) => {
    if (process.platform === 'win32') {
      // Fast pre-check via tasklist (~35ms) avoids spawning PowerShell (~2-3s) when no llama-server is running.
      execFile(
        'tasklist.exe',
        ['/FI', 'IMAGENAME eq llama-server.exe', '/FO', 'CSV', '/NH'],
        { timeout: 3000, windowsHide: true },
        (tlErr, tlOut) => {
          if (!tlErr && parseWinTasklistOutput(tlOut).length === 0) {
            return resolve([]);
          }
          const ps = `
$ProgressPreference = 'SilentlyContinue'
Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" |
  Select-Object ProcessId,Name,ExecutablePath,CommandLine |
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
        }
      );
      return;
    }
    execFile(
      'ps',
      ['-ax', '-o', 'pid=,args='],
      { timeout: 10000 },
      (err, stdout) => {
        if (err || !stdout.trim()) return resolve([]);
        resolve(parsePosixPsOutput(stdout));
      }
    );
  });
}

function findListeningPidsOnPort(port) {
  return new Promise((resolve) => {
    const target = Number(port);
    if (!Number.isInteger(target) || target <= 0) return resolve([]);
    if (process.platform === 'win32') {
      const ps = `
$ProgressPreference = 'SilentlyContinue'
Get-NetTCPConnection -LocalPort ${target} -State Listen -ErrorAction SilentlyContinue |
  Select-Object -ExpandProperty OwningProcess -Unique
`;
      execFile(
        'powershell.exe',
        ['-NoProfile', '-Command', ps],
        { timeout: 10000, windowsHide: true },
        (err, stdout) => {
          const pids = String(stdout || '')
            .split(/\r?\n/)
            .map((s) => Number(s.trim()))
            .filter((n) => Number.isInteger(n) && n > 0 && n !== process.pid);
          if (!err && pids.length) return resolve([...new Set(pids)]);
          execFile('netstat', ['-ano', '-p', 'TCP'], { timeout: 10000, windowsHide: true }, (nErr, nOut) => {
            if (nErr || !nOut) return resolve([]);
            const found = new Set();
            const portSuffix = `:${target}`;
            for (const line of nOut.split(/\r?\n/)) {
              if (!/\bLISTENING\b/i.test(line)) continue;
              const cols = line.trim().split(/\s+/);
              if (cols.length >= 5 && cols[1].endsWith(portSuffix)) {
                const pid = Number(cols[cols.length - 1]);
                if (Number.isInteger(pid) && pid > 0 && pid !== process.pid) found.add(pid);
              }
            }
            resolve([...found]);
          });
        }
      );
      return;
    }
    execFile(
      'lsof',
      ['-nP', `-iTCP:${target}`, '-sTCP:LISTEN', '-t'],
      { timeout: 5000 },
      (err, stdout) => {
        if (err || !stdout.trim()) return resolve([]);
        const pids = stdout
          .split(/\r?\n/)
          .map((s) => Number(s.trim()))
          .filter((n) => Number.isInteger(n) && n > 0 && n !== process.pid);
        resolve([...new Set(pids)]);
      }
    );
  });
}

function parsePortFromCmd(cmd) {
  if (!cmd) return null;
  const m = cmd.match(/(?:^|\s)--port(?:=|\s+)(\d+)\b/i) || cmd.match(/(?:^|\s)-p(?:=|\s+)(\d+)\b/);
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
  // Fast path: probe the configured localhost port (~1-2ms) before scanning OS processes.
  const p = await probe(settings.llama_port, { includeProps: true, timeoutMs: 1500 });
  if (p.ok) {
    const propsPath = p.props && (p.props.model_path || p.props.model_alias);
    const effectiveModel = modelPath || propsPath || state.modelPath;
    if (!modelPath || (propsPath && samePath(propsPath, modelPath))) {
      const listening = await findListeningPidsOnPort(settings.llama_port);
      state.adopted = true;
      state.adoptedPid = listening[0] || null;
      state.child = null;
      state.port = settings.llama_port;
      state.modelPath = effectiveModel;
      state.serverPath = settings.llama_server_path;
      state.startedAt = Date.now();
      state.lastError = null;
      state.phase = 'ready';
      state.percent = 100;
      state.message = 'Adopted by port';
      return { adopted: true, pid: state.adoptedPid, port: state.port, props: p.props, note: 'adopted by port health' };
    }
  }
  const servers = await findRunningServers();
  for (const s of servers) {
    const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
    const model = parseModelFromCmd(s.CommandLine);
    const probeResult = await probe(port, { includeProps: true, timeoutMs: 1500 });
    if (!probeResult.ok) continue;
    const sameModel = !modelPath || (model && samePath(model, modelPath));
    if (!sameModel && modelPath) continue;

    const effectiveModel = model || modelPath || probeResult.props?.model_path;
    state.serverPath = s.ExecutablePath || settings.llama_server_path;
    state.child = null;
    state.adopted = true;
    state.adoptedPid = s.ProcessId || null;
    state.runtime = null;
    state.modelPath = effectiveModel;
    state.port = port;
    state.startedAt = Date.now();
    state.lastError = null;
    state.phase = 'ready';
    state.percent = 100;
    state.message = 'Adopted';
    return { adopted: true, pid: s.ProcessId, port, model: state.modelPath, props: probeResult.props };
  }
  return null;
}

function inferLlamaBackend(serverPath) {
  const p = String(serverPath || '').toLowerCase().replace(/\\/g, '/');
  if (p.includes('cuda') || p.includes('cublas')) return 'cuda';
  if (p.includes('vulkan')) return 'vulkan';
  if (serverPath) {
    const bin = path.dirname(serverPath);
    if (fs.existsSync(path.join(bin, 'ggml-cuda.dll')) && !fs.existsSync(path.join(bin, 'ggml-vulkan.dll'))) return 'cuda';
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
  return extras.some((a) => {
    const s = String(a);
    if (set.has(s)) return true;
    const eq = s.indexOf('=');
    return eq > 0 && set.has(s.slice(0, eq));
  });
}

function extrasGetFlagValue(extras, names) {
  const set = new Set(names);
  for (let i = 0; i < extras.length; i++) {
    const s = String(extras[i]);
    if (set.has(s) && i + 1 < extras.length) {
      return String(extras[i + 1]).trim();
    }
    const eq = s.indexOf('=');
    if (eq > 0 && set.has(s.slice(0, eq))) {
      return s.slice(eq + 1).trim();
    }
  }
  return null;
}

function normalizeKvCacheType(v) {
  const s = v == null ? '' : String(v).trim().toLowerCase();
  return s || 'f16';
}

function resolveKvCacheTypes(settings, extras = null) {
  const ex = Array.isArray(extras) ? extras : (Array.isArray(settings?.extra_args) ? settings.extra_args : []);
  const rawConfigured = normalizeKvCacheType(settings?.kv_cache_type);
  const splitParts = rawConfigured.split(/[/:,]/).map((s) => s.trim()).filter(Boolean);
  const configuredK = splitParts[0] || 'f16';
  const configuredV = splitParts[1] || configuredK;
  const flashAttn = settings?.flash_attn !== false;
  const unquantizedV = configuredV === 'f16' || configuredV === 'bf16' || configuredV === 'f32';
  const defaultCtk = configuredK;
  const defaultCtv = (!flashAttn && !unquantizedV) ? 'f16' : configuredV;
  let ctk = extrasGetFlagValue(ex, ['-ctk', '--cache-type-k']) || defaultCtk;
  let ctv = extrasGetFlagValue(ex, ['-ctv', '--cache-type-v']) || defaultCtv;
  // CUDA flash-attn has no vec kernel for q8_0 K + q5_1 V; llama promotes both to f16 (slow).
  if (flashAttn && ctk === 'q8_0' && ctv === 'q5_1') {
    ctv = 'q8_0';
  }
  return { ctk, ctv };
}

function specUsesDraftModel(settings, opts = null) {
  const spec = settings.spec_decode == null ? '' : String(settings.spec_decode).trim().toLowerCase();
  const specOff = spec === 'off' || spec === 'false';
  if (specOff) return false;
  if (opts && opts.draftModelPath) return true;
  if (spec.includes('draft-dflash') || spec.includes('draft-dspark') || spec === 'draft' || spec.includes('ngram-mod,draft')) return true;
  if (settings.draft_model) return true;
  return false;
}

/** Reserve KV slots below -c for DFlash verify batches (avoids "memory slot for batch of size 8" at ctx fill). */
function effectiveServerContextSize(settings, opts = null) {
  const ctx = Number(settings.context_size) || 32768;
  if (!specUsesDraftModel(settings, opts)) return ctx;
  const reserveRaw = settings.spec_ctx_reserve;
  const reserve = reserveRaw == null || reserveRaw === ''
    ? 128
    : Number(reserveRaw);
  const r = Number.isFinite(reserve) && reserve >= 0 ? reserve : 128;
  return Math.max(2048, ctx - r);
}

function isReasoningEnabled(settings) {
  const mode = settings.reasoning == null ? '' : String(settings.reasoning).trim().toLowerCase();
  return Boolean(mode) && !['off', 'false', '0', 'none'].includes(mode);
}

function effectiveSpecType(extras, settings) {
  const fromExtras = extrasGetFlagValue(extras, ['--spec-type']);
  if (fromExtras) return fromExtras.trim().toLowerCase();
  const specDecode = settings.spec_decode == null ? 'none' : String(settings.spec_decode).trim().toLowerCase();
  if (specDecode && specDecode !== 'none' && specDecode !== 'off' && specDecode !== 'false') return specDecode;
  return 'none';
}

function parseSpecTypes(specTypeStr) {
  return String(specTypeStr || '')
    .split(',')
    .map((s) => s.trim().toLowerCase())
    .filter((s) => s && s !== 'none' && s !== 'off' && s !== 'false');
}

/**
 * Defaults when ngram-mod is active (override via extra_args).
 * When chained before DFlash/DFlash2, require n_min=8 so short matches fall through
 * to DFlash2's 7-token block while >=8-token exact repeats skip the draft model and
 * verify up to 16 tokens in one target pass.
 */
function appendNgramModDefaults(extras, { chainedWithDflash = false } = {}) {
  const defaults = chainedWithDflash
    ? [
      [['--spec-ngram-mod-n-match'], '12'],
      [['--spec-ngram-mod-n-min'], '8'],
      [['--spec-ngram-mod-n-max'], '16'],
    ]
    : [
      [['--spec-ngram-mod-n-match'], '12'],
      [['--spec-ngram-mod-n-min'], '3'],
      [['--spec-ngram-mod-n-max'], '6'],
    ];
  for (const [names, val] of defaults) {
    if (!extrasHasFlag(extras, names)) {
      extras.push(names[0], val);
    }
  }
}

const VALID_LOAD_MODES = new Set(['auto', 'none', 'mmap', 'mlock', 'mmap+mlock', 'dio']);

function normalizeLoadMode(v) {
  if (v == null || v === '') return 'mmap';
  const s = String(v).trim().toLowerCase();
  return VALID_LOAD_MODES.has(s) ? s : 'mmap';
}

const BOOLEAN_EXTRA_FLAGS = new Set([
  '--no-op-offload',
  '--op-offload',
  '-cmoe',
  '--cpu-moe',
  '--no-ui',
  '--metrics',
  '--jinja',
  '--spec-default',
  '--no-warmup',
  '--warmup',
  '--no-mmap',
  '--mmap',
  '--mlock',
]);

function stripSidecarDraftFromExtras(extras) {
  let out = stripExtrasFlags(extras, [
    '-md', '--model-draft',
    '-ngld', '--gpu-layers-draft', '--n-gpu-layers-draft',
    '-ctkd', '--spec-draft-type-k', '--cache-type-k-draft',
    '-ctvd', '--spec-draft-type-v', '--cache-type-v-draft',
    '--spec-draft-n-max', '--draft-max',
    '--spec-ngram-mod-n-match',
    '--spec-ngram-mod-n-min',
    '--spec-ngram-mod-n-max',
  ]);
  const specIdx = out.findIndex((a) => a === '--spec-type');
  if (specIdx >= 0 && specIdx + 1 < out.length) {
    const types = parseSpecTypes(out[specIdx + 1])
      .filter((t) => !t.startsWith('draft') && !t.startsWith('eagle'));
    if (types.length === 0) {
      out.splice(specIdx, 2);
    } else {
      out[specIdx + 1] = types.join(',');
    }
  }
  return out;
}

/** Merge tensor override patterns into one -ot value (llama.cpp rejects duplicate -ot). */
function appendTensorOverrides(extras, overrides) {
  const patterns = (overrides || []).map((s) => String(s).trim()).filter(Boolean);
  if (patterns.length === 0) return;
  const stripped = stripExtrasFlags(extras, ['-ot', '--override-tensor']);
  extras.length = 0;
  extras.push(...stripped, '-ot', patterns.join(','));
}

function stripExtrasFlags(extras, names, { stripValues = true, dropCpuExpsOt = false } = {}) {
  const set = new Set(names);
  const out = [];
  for (let i = 0; i < extras.length; i++) {
    const a = String(extras[i]);
    if (set.has(a)) {
      if (stripValues && !BOOLEAN_EXTRA_FLAGS.has(a) && i + 1 < extras.length && (!String(extras[i + 1]).startsWith('-') || /^-\d+(?:\.\d+)?$/.test(String(extras[i + 1])))) i++;
      continue;
    }
    // In auto-fit mode, drop -ot patterns that pin all MoE experts to CPU (defeats auto packing).
    if (dropCpuExpsOt && (a === '-ot' || a === '--override-tensor') && i + 1 < extras.length) {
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

function discoverVulkanBinDirs(baseEnv = process.env, platform = process.platform) {
  const dirs = [];
  const seen = new Set();
  const pushIfDir = (p) => {
    if (!p) return;
    const norm = platform === 'win32' ? p.toLowerCase() : p;
    if (seen.has(norm)) return;
    try {
      if (fs.existsSync(p) && fs.statSync(p).isDirectory()) {
        seen.add(norm);
        dirs.push(p);
      }
    } catch { /* ignore */ }
  };

  if (platform !== 'win32') return dirs;

  for (const [k, v] of Object.entries(baseEnv || {})) {
    if (v && /^VULKAN_SDK$/i.test(k)) {
      pushIfDir(path.win32.join(String(v), 'Bin'));
    }
  }
  return dirs;
}

function discoverCudaBinDirs(baseEnv = process.env, platform = process.platform) {
  const dirs = [];
  const seen = new Set();
  const pushIfDir = (p) => {
    if (!p) return;
    const norm = platform === 'win32' ? p.toLowerCase() : p;
    if (seen.has(norm)) return;
    try {
      if (fs.existsSync(p) && fs.statSync(p).isDirectory()) {
        seen.add(norm);
        dirs.push(p);
      }
    } catch { /* ignore */ }
  };

  if (platform !== 'win32') return dirs;

  for (const [k, v] of Object.entries(baseEnv || {})) {
    if (v && /^CUDA_PATH(?:_V\d+_\d+)?$/i.test(k)) {
      pushIfDir(path.win32.join(String(v), 'bin'));
    }
  }
  return dirs;
}

function hasEnvKey(env, name) {
  const low = name.toLowerCase();
  return Object.keys(env).some((k) => k.toLowerCase() === low && env[k] != null && String(env[k]).trim() !== '');
}

/**
 * Build the child process environment for the llama-server (Vulkan or CUDA).
 * - Preserves existing Windows `Path` case-insensitively without creating duplicate `PATH` keys
 *   that shadow system directories or GPU runtime DLLs.
 * - On CUDA builds, opts into Pascal CUDA graphs (`GGML_CUDA_ALLOW_PASCAL_GRAPHS=1`) and
 *   bounded Windows WDDM spin-poll (`GGML_CUDA_WDDM_SPIN_US=2000`) when not already overridden.
 */
function buildChildEnv(baseEnv, binDir, {
  platform = process.platform,
  vulkanDirs = null,
  cudaDirs = null,
  backend = null,
  inklingBnl = null,
} = {}) {
  const childEnv = { ...(baseEnv || {}) };
  const sep = platform === 'win32' ? ';' : ':';

  let pathKey = platform === 'win32' ? 'Path' : 'PATH';
  const existingParts = [];
  for (const k of Object.keys(childEnv)) {
    if (platform === 'win32' ? /^path$/i.test(k) : k === 'PATH') {
      pathKey = k;
      if (childEnv[k]) existingParts.push(String(childEnv[k]));
      delete childEnv[k];
    }
  }

  const isCuda = backend === 'cuda';
  const extraBackendDirs = isCuda
    ? (Array.isArray(cudaDirs) ? cudaDirs : discoverCudaBinDirs(baseEnv, platform))
    : (Array.isArray(vulkanDirs) ? vulkanDirs : discoverVulkanBinDirs(baseEnv, platform));
  const prepend = [];
  if (binDir) prepend.push(binDir);
  for (const d of extraBackendDirs) {
    if (d) prepend.push(d);
  }
  const merged = [];
  const seen = new Set();
  for (const chunk of [...prepend, ...existingParts]) {
    for (const entry of String(chunk).split(sep)) {
      const trimmed = entry.trim();
      if (!trimmed) continue;
      const key = platform === 'win32' ? trimmed.toLowerCase() : trimmed;
      if (seen.has(key)) continue;
      seen.add(key);
      merged.push(trimmed);
    }
  }
  childEnv[pathKey] = merged.join(sep);

  if (isCuda) {
    if (!hasEnvKey(childEnv, 'GGML_CUDA_ALLOW_PASCAL_GRAPHS')) {
      childEnv.GGML_CUDA_ALLOW_PASCAL_GRAPHS = '1';
    }
    if (platform === 'win32' && !hasEnvKey(childEnv, 'GGML_CUDA_WDDM_SPIN_US')) {
      childEnv.GGML_CUDA_WDDM_SPIN_US = '2000';
    }
    if (platform === 'win32' && !hasEnvKey(childEnv, 'GGML_CUDA_CACHE_SAME_STREAM')) {
      childEnv.GGML_CUDA_CACHE_SAME_STREAM = '1';
    }
    if (platform === 'win32' && !hasEnvKey(childEnv, 'GGML_CUDA_CACHE_FILL_BLOCKS')) {
      childEnv.GGML_CUDA_CACHE_FILL_BLOCKS = '8';
    }
    if (!hasEnvKey(childEnv, 'LLAMA_SPEC_DFLASH_NGRAM_EXTEND')) {
      childEnv.LLAMA_SPEC_DFLASH_NGRAM_EXTEND = '1';
    }
    // Prevent NVIDIA's 32 MiB default JIT cache from evicting compiled kernels and re-JITting on every launch.
    if (!hasEnvKey(childEnv, 'CUDA_CACHE_MAXSIZE')) {
      childEnv.CUDA_CACHE_MAXSIZE = '2147483648';
    }
    if (!hasEnvKey(childEnv, 'CUDA_CACHE_DISABLE')) {
      childEnv.CUDA_CACHE_DISABLE = '0';
    }
    if (inklingBnl && inklingBnl.enabled) {
      if (!hasEnvKey(childEnv, 'GGML_CUDA_BNL_MICROLOOP')) {
        childEnv.GGML_CUDA_BNL_MICROLOOP = '1';
      }
      if (!hasEnvKey(childEnv, 'GGML_CUDA_BNL_SOA32')) {
        childEnv.GGML_CUDA_BNL_SOA32 = '1';
      }
      if (!hasEnvKey(childEnv, 'GGML_CUDA_BNL_SVD_HEAD')) {
        childEnv.GGML_CUDA_BNL_SVD_HEAD = '1';
      }
      if (!hasEnvKey(childEnv, 'GGML_CUDA_BNL_AITKEN_GATE')) {
        childEnv.GGML_CUDA_BNL_AITKEN_GATE = inklingBnl.adaptiveGate === false ? '0' : '1';
      }
      if (!hasEnvKey(childEnv, 'GGML_CUDA_BNL_NUCLEUS_P')) {
        const np = Number(inklingBnl.nucleusP);
        childEnv.GGML_CUDA_BNL_NUCLEUS_P = (Number.isFinite(np) && np > 0 && np <= 1) ? String(np) : '0.96';
      }
    }
  }
  return childEnv;
}

function queryGpuFreeVramMib() {
  return new Promise((resolve) => {
    const exe = process.platform === 'win32' ? 'nvidia-smi.exe' : 'nvidia-smi';
    execFile(
      exe,
      ['--query-gpu=memory.free,memory.total,name', '--format=csv,noheader,nounits'],
      { timeout: 2500, windowsHide: true },
      (err, stdout) => {
        if (err || !stdout) return resolve(null);
        const first = String(stdout).trim().split(/\r?\n/)[0];
        if (!first) return resolve(null);
        const parts = first.split(',').map((s) => s.trim());
        const freeMib = Number(parts[0]);
        const totalMib = Number(parts[1]);
        const name = parts.slice(2).join(', ') || null;
        if (!Number.isFinite(freeMib) || freeMib <= 0) return resolve(null);
        resolve({
          freeMib,
          totalMib: Number.isFinite(totalMib) && totalMib > 0 ? totalMib : null,
          name,
        });
      }
    );
  });
}

function createRuntimeState(preLaunchVram = null, backend = 'vulkan') {
  return {
    backend: backend || 'vulkan',
    gpuDevices: null,
    gpuDeviceName: preLaunchVram?.name || null,
    vramTotalMib: preLaunchVram?.totalMib || null,
    vramFreeMib: null,
    preLaunchVramFreeMib: preLaunchVram?.freeMib || null,
    offloadedLayers: null,
    totalLayers: null,
    gpuModelMib: 0,
    cpuModelMib: 0,
    gpuKvMib: 0,
    gpuComputeMib: 0,
    gpuOtherMib: 0,
    totalGpuMib: 0,
    freeVramMib: preLaunchVram?.freeMib || null,
    warning: null,
  };
}

function updateRuntimeFromLogLine(runtime, line) {
  if (!runtime || !line) return;
  const s = String(line).replace(/\x1b\[[0-9;]*[a-zA-Z]/g, '').trim();
  if (!s) return;

  let m = s.match(/ggml_(?:vulkan|cuda_init):\s+found\s+(\d+)\s+(Vulkan|CUDA)\s+devices?/i);
  if (m) {
    runtime.gpuDevices = Number(m[1]);
    runtime.backend = m[2].toLowerCase();
    return;
  }

  m = s.match(/ggml_vulkan:\s+0\s*=\s*([^|]+?)(?:\s*\||$)/i);
  if (m) {
    runtime.backend = 'vulkan';
    runtime.gpuDeviceName = m[1].trim();
    return;
  }

  m = s.match(/Device\s+0:\s+([^,]+),\s+compute\s+capability\s+[\d.]+/i);
  if (m) {
    runtime.backend = 'cuda';
    runtime.gpuDeviceName = m[1].trim();
    return;
  }

  m = s.match(/using\s+device\s+(Vulkan|CUDA)\d+\s*\(([^)]+)\).*?(\d+)\s*MiB\s+free/i);
  if (m) {
    runtime.backend = m[1].toLowerCase();
    runtime.gpuDeviceName = m[2].trim();
    runtime.vramFreeMib = Number(m[3]);
    runtime.freeVramMib = runtime.vramFreeMib;
    return;
  }

  m = s.match(/\b(Vulkan|CUDA)\d+\b.*?(\d+)\s*MiB\s+total.*?(\d+)\s*MiB\s+free/i);
  if (m) {
    runtime.backend = m[1].toLowerCase();
    runtime.vramTotalMib = Number(m[2]);
    runtime.vramFreeMib = Number(m[3]);
    runtime.freeVramMib = runtime.vramFreeMib;
    return;
  }

  m = s.match(/offloaded\s+(\d+)\s*\/\s*(\d+)\s+layers\s+to\s+GPU/i);
  if (m) {
    runtime.offloadedLayers = Number(m[1]);
    runtime.totalLayers = Number(m[2]);
    return;
  }

  m = s.match(/\b(Vulkan|CUDA)\d+\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.backend = m[1].toLowerCase();
    runtime.gpuModelMib += Number(m[2]);
    runtime.totalGpuMib = runtime.gpuModelMib + runtime.gpuKvMib + runtime.gpuComputeMib + runtime.gpuOtherMib;
    return;
  }

  m = s.match(/\b(?:CPU(?:_Mapped)?|Vulkan_Host|CUDA_Host)\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cpuModelMib += Number(m[1]);
    return;
  }

  m = s.match(/\b(Vulkan|CUDA)\d+\s+(?:KV|RS|SWA|recurrent|memory)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.backend = m[1].toLowerCase();
    runtime.gpuKvMib += Number(m[2]);
    runtime.totalGpuMib = runtime.gpuModelMib + runtime.gpuKvMib + runtime.gpuComputeMib + runtime.gpuOtherMib;
    return;
  }

  m = s.match(/\b(Vulkan|CUDA)\d+\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.backend = m[1].toLowerCase();
    runtime.gpuComputeMib = Math.max(runtime.gpuComputeMib, Number(m[2]));
    runtime.totalGpuMib = runtime.gpuModelMib + runtime.gpuKvMib + runtime.gpuComputeMib + runtime.gpuOtherMib;
    return;
  }

  m = s.match(/\b(Vulkan|CUDA)\d+\s+(?:(?:output|layer input|h_nextn)\s+buffer|MoE cache)\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.backend = m[1].toLowerCase();
    runtime.gpuOtherMib += Number(m[2]);
    runtime.totalGpuMib = runtime.gpuModelMib + runtime.gpuKvMib + runtime.gpuComputeMib + runtime.gpuOtherMib;
  }
}

function evaluateRuntimeHealth(runtime) {
  const totalGpuMib = runtime
    ? (runtime.gpuModelMib + runtime.gpuKvMib + runtime.gpuComputeMib + runtime.gpuOtherMib)
    : 0;
  const freeMib = runtime ? (runtime.vramFreeMib ?? runtime.preLaunchVramFreeMib) : null;
  if (runtime) {
    runtime.totalGpuMib = totalGpuMib;
    runtime.freeVramMib = freeMib;
  }

  const cpuFallback = Boolean(
    runtime && (
      runtime.gpuDevices === 0 ||
      runtime.offloadedLayers === 0 ||
      (runtime.totalLayers != null && runtime.totalLayers > 0 && runtime.gpuModelMib === 0)
    )
  );

  let vramOverflowMib = 0;
  if (freeMib != null && totalGpuMib > 0 && totalGpuMib > freeMib - 128) {
    vramOverflowMib = Math.round(totalGpuMib - (freeMib - 256));
  }

  const isCuda = runtime && runtime.backend === 'cuda';
  const backendLabel = isCuda ? 'CUDA' : 'Vulkan';
  const devLabel = isCuda ? 'CUDA0' : 'Vulkan0';
  const dllHint = isCuda ? 'ggml-cuda.dll and CUDA drivers' : 'ggml-vulkan.dll and Vulkan drivers';

  let warning = null;
  if (cpuFallback) {
    warning = `GPU offload failed (0 layers on ${backendLabel} — running on CPU). Verify ${dllHint} in data/server.log.`;
  } else if (vramOverflowMib > 0) {
    warning = `VRAM overflow: ${devLabel} allocated ${Math.round(totalGpuMib)} MiB vs ${Math.round(freeMib)} MiB free VRAM (Windows WDDM spills over PCIe, collapsing prefill/decode). Reduce context_size or GPU layers.`;
  }

  return {
    cpuFallback,
    totalGpuMib,
    freeMib,
    vramOverflowMib,
    warning,
  };
}

/**
 * Uniform Vulkan auto-offload policy for all models:
 * - Default gpu_layers=auto → pass -ngl auto and keep -fit on so llama.cpp packs
 *   dense tensors first, then WHOLE MoE expert layers into remaining VRAM.
 * - Manual numeric gpu_layers: pass -ngl N and turn fit off (fit aborts when ngl is set).
 * - Uses Vulkan via `--device <vulkan_device>` (default `Vulkan0`, unless overridden in extra_args
 *   or set to empty/'auto').
 */
function buildArgs(settings, modelPath, mmprojPath, opts = null) {
  const ctx = Number(settings.context_size) || 32768;
  const serverCtx = effectiveServerContextSize(settings, opts);
  const autoNgl = isGpuLayersAuto(settings.gpu_layers);
  const nglArg = autoNgl ? 'auto' : String(settings.gpu_layers);

  const args = [
    '-m', modelPath,
    '--host', '127.0.0.1',
    '--port', String(settings.llama_port),
    '-c', String(serverCtx),
    '-ngl', nglArg,
    '-t', String(settings.threads),
    '--metrics',
    '--no-ui',
  ];
  if (settings.flash_attn) args.push('-fa', 'on');

  let extrasRaw = Array.isArray(settings.extra_args) ? settings.extra_args.slice() : [];
  const backend = inferLlamaBackend(settings.llama_server_path);
  const vulkanDevice = settings.vulkan_device == null ? 'Vulkan0' : String(settings.vulkan_device).trim();
  if (
    backend !== 'cuda'
    && vulkanDevice
    && vulkanDevice.toLowerCase() !== 'auto'
    && !extrasHasFlag(extrasRaw, ['-dev', '--device'])
  ) {
    args.push('--device', vulkanDevice);
  }

  let ggufInfo = opts && opts.meta !== undefined ? opts.meta : null;
  if (!ggufInfo) {
    try {
      ggufInfo = readGgufMeta(modelPath);
    } catch (e) { /* unreadable header */ }
  }

  if (settings.parallel_slots) args.push('-np', String(settings.parallel_slots));
  if (isReasoningEnabled(settings)) {
    args.push('--reasoning', String(settings.reasoning));
    const extrasHasReasonFmt = extrasHasFlag(extrasRaw, ['--reasoning-format']);
    if (!extrasHasReasonFmt) args.push('--reasoning-format', 'deepseek');
  } else if (!extrasHasFlag(extrasRaw, ['--no-reasoning-preserve', '--reasoning-preserve'])) {
    // Template defaults to preserving reasoning, which spends the decode budget on a hidden thinking block.
    extrasRaw.push('--no-reasoning-preserve');
  }
  if (!isReasoningEnabled(settings) && !extrasHasFlag(extrasRaw, ['--reasoning-effort'])) {
    // Inkling's template otherwise injects thinking effort 0.9 on every turn.
    extrasRaw.push('--reasoning-effort', 'none');
  }
  if (mmprojPath) args.push('--mmproj', mmprojPath);

  let autoInjectedMoeCacheFit = false;
  let autoInjectedNoOpOffload = false;
  if (autoNgl) {
    // Auto mode: let fit (or looped-core planner) pack whole MoE experts into VRAM.
    extrasRaw = stripExtrasFlags(extrasRaw, ['-cmoe', '--cpu-moe', '-ncmoe', '--n-cpu-moe'], { dropCpuExpsOt: true });
    if (ggufInfo && ggufInfo.isMoE) {
      if (!extrasHasFlag(extrasRaw, ['--no-op-offload', '--op-offload'])) {
        extrasRaw.push('--no-op-offload');
        autoInjectedNoOpOffload = true;
      }
      if (!extrasHasFlag(extrasRaw, ['--moe-cache-fit', '--moe-cache-mib'])) {
        extrasRaw.push('--moe-cache-fit');
        autoInjectedMoeCacheFit = true;
      }
    }
  }

  // Ensure jinja
  const extras = extrasRaw.includes('--jinja') ? extrasRaw.slice() : extrasRaw.concat(['--jinja']);

  // Fast weight loading: default to mmap (zero-copy CPU tensors + OS page-cache reuse on warm loads)
  // and skip llama-server's throwaway startup warmup pass unless explicitly overridden.
  if (!extrasHasFlag(extras, ['-lm', '--load-mode', '--no-mmap', '--mmap'])) {
    extras.push('--load-mode', normalizeLoadMode(settings.load_mode));
  }
  if (settings.skip_warmup !== false && !extrasHasFlag(extras, ['--no-warmup', '--warmup'])) {
    extras.push('--no-warmup');
  }

  // Maximize prompt/KV-cache reuse across turns and chat switches.
  if (!extrasHasFlag(extras, ['-cms', '--checkpoint-min-step'])) {
    extras.push('--checkpoint-min-step', '512');
  }
  if (!mmprojPath && !extrasHasFlag(extras, ['--cache-reuse'])) {
    extras.push('--cache-reuse', '256');
  }

  // Opt-in lossless speculative decoding (n-gram, draft / DFlash2 sidecar, or hybrid ngram-mod,draft-dflash2).
  const rawSpecSetting = settings.spec_decode == null ? 'none' : String(settings.spec_decode).trim().toLowerCase();
  const specExplicitlyDisabled = rawSpecSetting === 'off' || rawSpecSetting === 'false';
  let draftModelPath = specExplicitlyDisabled
    ? null
    : ((opts && opts.draftModelPath) || settings.draft_model || null);
  let effectiveSpecSetting = rawSpecSetting;
  if (
    draftModelPath
    && modelPath
    && !draftPairsWithTarget(modelPath, draftModelPath)
  ) {
    draftModelPath = null;
    const withoutDraft = parseSpecTypes(effectiveSpecSetting)
      .filter((t) => !t.startsWith('draft') && !t.startsWith('eagle'));
    effectiveSpecSetting = withoutDraft.length ? withoutDraft.join(',') : 'none';
  }
  const specRequestsSidecarDraft = parseSpecTypes(rawSpecSetting)
    .some((t) => t.startsWith('draft') || t.startsWith('eagle'));
  if (
    !draftModelPath
    && modelPath
    && !specExplicitlyDisabled
    && (specRequestsSidecarDraft || settings.draft_model)
  ) {
    const paired = findPairedDraftForTarget(modelPath, settings.models_folder);
    if (paired) draftModelPath = paired.path;
  }
  if (draftModelPath && modelPath && draftPairsWithTarget(modelPath, draftModelPath)) {
    const draftType = inferDraftSpecType(path.basename(draftModelPath));
    const types = parseSpecTypes(effectiveSpecSetting);
    const draftTypes = types.filter((t) => t.startsWith('draft') || t.startsWith('eagle'));
    const hasNgramInSettings = types.includes('ngram-mod');
    if (
      (draftTypes.length === 0 || !draftTypes.includes(draftType))
      && (specRequestsSidecarDraft || settings.draft_model || (opts && opts.draftModelPath))
    ) {
      effectiveSpecSetting = hasNgramInSettings || draftType !== 'draft'
        ? inferChainedSpecFromDraftFilename(path.basename(draftModelPath))
        : draftType;
    }
  }
  if (
    draftModelPath
    && modelPath
    && !draftPairsWithTarget(modelPath, draftModelPath)
  ) {
    draftModelPath = null;
    const withoutDraft = parseSpecTypes(effectiveSpecSetting)
      .filter((t) => !t.startsWith('draft') && !t.startsWith('eagle'));
    effectiveSpecSetting = withoutDraft.length ? withoutDraft.join(',') : 'none';
  }
  const hasExplicitDraftFlag = extrasHasFlag(extras, ['-md', '--model-draft']);
  if (!extrasHasFlag(extras, ['--spec-type', '--spec-default'])) {
    if (effectiveSpecSetting && effectiveSpecSetting !== 'none' && !specExplicitlyDisabled) {
      extras.push('--spec-type', effectiveSpecSetting);
    } else if (draftModelPath && !hasExplicitDraftFlag) {
      extras.push('--spec-type', inferChainedSpecFromDraftFilename(path.basename(draftModelPath)));
    }
  }
  const activeSpecType = effectiveSpecType(extras, settings);
  const activeSpecTypes = parseSpecTypes(activeSpecType);
  const hasBlockDraftSpec = activeSpecTypes.some(
    (t) => t === 'draft-dflash2' || t === 'draft-dflash' || t === 'draft-dspark',
  );
  const hasNgramModSpec = activeSpecTypes.includes('ngram-mod');
  const isDraftSpec = activeSpecTypes.some((t) => t.startsWith('draft') || t.startsWith('eagle'));
  if (hasNgramModSpec) {
    appendNgramModDefaults(extras, { chainedWithDflash: hasBlockDraftSpec });
  }
  if (draftModelPath && !hasExplicitDraftFlag && isDraftSpec) {
    extras.push('-md', String(draftModelPath));
    if (!extrasHasFlag(extras, ['-ngld', '--gpu-layers-draft', '--n-gpu-layers-draft'])) {
      extras.push('-ngld', '99');
    }
    if (hasBlockDraftSpec && !extrasHasFlag(extras, ['--spec-draft-n-max', '--draft-max'])) {
      extras.push('--spec-draft-n-max', '7');
    }
    if (settings.flash_attn !== false) {
      if (!extrasHasFlag(extras, ['-ctkd', '--spec-draft-type-k', '--cache-type-k-draft'])) {
        extras.push('-ctkd', 'q8_0');
      }
      if (!extrasHasFlag(extras, ['-ctvd', '--spec-draft-type-v', '--cache-type-v-draft'])) {
        extras.push('-ctvd', 'q8_0');
      }
    }
  }

  // Micro-batch size (default 512 avoids splitting prompts across CPU-offloaded MoE layers).
  let effectiveUb = 512;
  if (!extrasHasFlag(extras, ['-ub', '--ubatch-size'])) {
    const ub = settings.ubatch_size == null ? 512 : Number(settings.ubatch_size);
    if (Number.isInteger(ub) && ub > 0) {
      effectiveUb = ub;
      extras.push('-ub', String(ub));
    }
  } else {
    const parsedUb = Number(extrasGetFlagValue(extras, ['-ub', '--ubatch-size']));
    if (Number.isInteger(parsedUb) && parsedUb > 0) effectiveUb = parsedUb;
  }

  // Matched KV cache types aligned with the UI/models fit estimator (default f16/f16 on Vulkan).
  const { ctk, ctv } = resolveKvCacheTypes(settings, extras);
  if (!extrasHasFlag(extras, ['-ctk', '--cache-type-k'])) {
    extras.push('-ctk', ctk);
  }
  if (!extrasHasFlag(extras, ['-ctv', '--cache-type-v'])) {
    extras.push('-ctv', ctv);
  }

  const isBnlModel = isInklingBnl(ggufInfo);
  const isLoopedMoe = Boolean(
    !isBnlModel && ggufInfo && ggufInfo.isMoE && ggufInfo.loopCount != null && ggufInfo.loopCount > 1
  );
  // Looped-MoE prefill is PCIe-bound at ub=512. Raise the launch ubatch and plan
  // expert placement with that same ub so the compute buffer stays inside VRAM.
  if (isLoopedMoe && effectiveUb < 2048) {
    effectiveUb = 2048;
    const ubIdxPre = extras.indexOf('-ub');
    if (ubIdxPre >= 0 && ubIdxPre + 1 < extras.length) {
      extras[ubIdxPre + 1] = '2048';
    } else if (!extrasHasFlag(extras, ['-ub', '--ubatch-size'])) {
      extras.push('-ub', '2048');
    }
  }
  // Generic looped-MoE core-first placement: stock -fit ignores loop_count > 1 and
  // aborts when -ot is set, so when a looped MoE model exceeds free VRAM, compute an
  // exact -ot plan that fills VRAM with contiguous looped-core experts first.
  const userHasOt = extrasHasFlag(extras, ['-ot', '--override-tensor']);
  const freeVramMib = opts && opts.freeVramMib != null ? Number(opts.freeVramMib) : null;
  const fittOverride = Number(extrasGetFlagValue(extras, ['-fitt', '--fit-target']));
  const fitTargetMib = Number.isFinite(fittOverride) && fittOverride > 0 ? fittOverride : 256;
  let draftReserveMib = 0;
  const effectiveDraftPath = draftModelPath || extrasGetFlagValue(extras, ['-md', '--model-draft']);
  if (effectiveDraftPath) {
    let draftBytes = opts && opts.draftFileSizeBytes != null ? Number(opts.draftFileSizeBytes) : null;
    if (draftBytes == null) {
      try { draftBytes = fs.statSync(effectiveDraftPath).size; } catch { /* ignore */ }
    }
    if (Number.isFinite(draftBytes) && draftBytes > 0) {
      draftReserveMib = Math.round(draftBytes / (1024 * 1024)) + 180;
    }
  }
  let bnlPlan = null;
  let loopPlan = null;
  let denseFullGpu = null;
  if (autoNgl && !userHasOt && ggufInfo && freeVramMib != null && freeVramMib > 0) {
    let fileSizeBytes = opts && opts.fileSizeBytes != null ? Number(opts.fileSizeBytes) : null;
    if (fileSizeBytes == null && modelPath) {
      try { fileSizeBytes = fs.statSync(modelPath).size; } catch { /* ignore */ }
    }
    if (isBnlModel) {
      bnlPlan = planInklingBnlLaunch(ggufInfo, {
        freeVramMib,
        ctx,
        ctk,
        ctv,
        fitTargetMib: Math.max(400, fitTargetMib),
        fileSizeBytes,
      });
    }
    const sidecarDraftPlanned = Boolean(draftReserveMib > 0 && (draftModelPath || effectiveDraftPath));
    const blockDraft = sidecarDraftPlanned && !hasExplicitDraftFlag && serverCtx === ctx
      && rawSpecSetting === 'draft-dspark' && activeSpecTypes.includes('draft-dspark')
      && !extrasHasFlag(settings.extra_args || [], [
        '--spec-type', '--spec-draft-n-max', '--draft-max', '--spec-draft-p-min', '--draft-p-min',
        '--spec-draft-sampling',
      ]);
    const inklingResidency = settings.inkling_decode_residency === true && (backend === 'cuda' || backend === 'vulkan')
      && settings.flash_attn && settings.parallel_slots === 1 && !mmprojPath && (!effectiveDraftPath || blockDraft)
      && !extrasHasFlag(settings.extra_args || [], [
        '-ub', '--ubatch-size', '--op-offload', '--moe-cache-fit', '--moe-cache-mib',
        '--moe-cache-cpu-share', '--swa-full', '--parallel', '--spec-default',
      ]);
    if (!bnlPlan) {
      loopPlan = planLoopedMoePlacement(ggufInfo, {
        freeVramMib: sidecarDraftPlanned
          ? Math.max(512, freeVramMib - draftReserveMib)
          : freeVramMib,
        ctx,
        ctk,
        ctv,
        ubatchSize: effectiveUb,
        inklingResidency,
        expertCacheMib: settings.inkling_expert_cache_mib,
        backend,
        fitTargetMib,
        fileSizeBytes,
      });
    }
    if (loopPlan?.inklingResidency && blockDraft) {
      // Keep verification within three rollback slots; longer n-gram drafts would force checkpoints.
      const stripped = stripExtrasFlags(extras, [
        '--spec-type', '--spec-draft-n-max', '--spec-ngram-mod-n-match',
        '--spec-ngram-mod-n-min', '--spec-ngram-mod-n-max',
      ]);
      extras.length = 0;
      extras.push(...stripped, '--spec-type', 'draft-dspark', '--spec-draft-n-max', '3',
        '--spec-draft-sampling', 'greedy', '--spec-draft-p-min', '0');
    } else if (loopPlan && sidecarDraftPlanned && !hasExplicitDraftFlag) {
      // Unbounded sidecars on partial offload can cost ~10x decode vs ngram-mod alone.
      const replanned = stripSidecarDraftFromExtras(extras);
      extras.length = 0;
      extras.push(...replanned);
      if (parseSpecTypes(extrasGetFlagValue(extras, ['--spec-type']) || '').includes('ngram-mod')) {
        appendNgramModDefaults(extras, { chainedWithDflash: false });
      } else if (!extrasHasFlag(extras, ['--spec-type', '--spec-default'])) {
        extras.push('--spec-type', 'ngram-mod');
        appendNgramModDefaults(extras, { chainedWithDflash: false });
      }
      loopPlan = planLoopedMoePlacement(ggufInfo, {
        freeVramMib,
        ctx,
        ctk,
        ctv,
        ubatchSize: effectiveUb,
        inklingResidency,
        backend,
        fitTargetMib,
        fileSizeBytes,
      });
    }
    if (!bnlPlan && !loopPlan) {
      denseFullGpu = planFullGpuLaunch(ggufInfo, {
        freeVramMib,
        ctx,
        ctk,
        ctv,
        ubatchSize: effectiveUb,
        fitTargetMib,
        draftReserveMib,
        fileSizeBytes,
      });
    }
  }

  // Inject / normalize fit policy for auto offload.
  if (bnlPlan) {
    // Track2_BNL_MicroLoop_Full: 100% VRAM-resident (~2,552 MiB @ 8K ctx on 8 GiB GP104),
    // zero DDR4 MoE spill, no speculative decoding required.
    const nglIdx = args.indexOf('-ngl');
    if (nglIdx >= 0 && nglIdx + 1 < args.length) args[nglIdx + 1] = '999';
    appendTensorOverrides(extras, bnlPlan.overrides);
    const stripBnl = [];
    if (autoInjectedMoeCacheFit) stripBnl.push('--moe-cache-fit');
    if (stripBnl.length) {
      const cleaned = stripExtrasFlags(extras, stripBnl);
      extras.length = 0;
      extras.push(...cleaned);
    }
    if (!extrasHasFlag(extras, ['--no-op-offload', '--op-offload'])) {
      extras.push('--no-op-offload');
    }
    if (!extrasHasFlag(extras, ['--poll'])) {
      extras.push('--poll', '100');
    }
    if (!extrasHasFlag(extras, ['-b', '--batch-size'])) {
      extras.push('-b', '2048');
    }
    if (!extrasHasFlag(extras, ['-fit', '--fit'])) {
      extras.push('-fit', 'off');
    } else {
      for (let i = 0; i < extras.length; i++) {
        if ((extras[i] === '-fit' || extras[i] === '--fit') && i + 1 < extras.length) {
          extras[i + 1] = 'off';
        }
      }
    }
  } else if (loopPlan) {
    const nglIdx = args.indexOf('-ngl');
    // Inkling hybrid offload: ngl 99 + -ot (not 999) avoids WDDM VRAM overcommit on 8GB Pascal.
    if (nglIdx >= 0 && nglIdx + 1 < args.length) args[nglIdx + 1] = '99';
    appendTensorOverrides(extras, loopPlan.overrides);
    // Never let auto-fit resize an explicitly budgeted cache or static expert plan.
    if (autoInjectedMoeCacheFit && !extrasHasFlag(extras, ['--moe-cache-cpu-share', '--moe-cache-mib'])) {
      const strippedCache = stripExtrasFlags(extras, ['--moe-cache-fit']);
      extras.length = 0;
      extras.push(...strippedCache);
    }
    if (loopPlan.expertCacheMib) {
      // On GP104, compute most misses in host RAM instead of uploading every cold expert over PCIe 3.
      extras.push('--moe-cache-mib', String(loopPlan.expertCacheMib), '--moe-cache-cpu-share', '0.75');
    }
    // The residency plan requires CPU embedding lookup and the same micro-batch used to size SWA.
    if (loopPlan.inklingResidency) {
      extras[extras.indexOf('-ub') + 1] = String(loopPlan.ubatchSize);
    }
    const strippedOp = stripExtrasFlags(extras, ['--no-op-offload', '--op-offload']);
    extras.length = 0;
    extras.push(...strippedOp, loopPlan.inklingResidency ? '--no-op-offload' : '--op-offload');
    if (!extrasHasFlag(extras, ['--poll'])) {
      extras.push('--poll', '100');
    }
    if (!extrasHasFlag(extras, ['-b', '--batch-size'])) {
      extras.push('-b', '2048');
    }
    if (!extrasHasFlag(extras, ['-tb', '--threads-batch'])) {
      extras.push('-tb', '16');
    }
    if (!extrasHasFlag(extras, ['-fit', '--fit'])) {
      extras.push('-fit', 'off');
    } else {
      for (let i = 0; i < extras.length; i++) {
        if ((extras[i] === '-fit' || extras[i] === '--fit') && i + 1 < extras.length) {
          extras[i + 1] = 'off';
        }
      }
    }
  } else if (denseFullGpu) {
    const nglIdx = args.indexOf('-ngl');
    if (nglIdx >= 0 && nglIdx + 1 < args.length) args[nglIdx + 1] = '999';
    appendTensorOverrides(extras, denseFullGpu.overrides || []);
    if (denseFullGpu.isMoE) {
      const stripAuto = [];
      if (autoInjectedMoeCacheFit) stripAuto.push('--moe-cache-fit');
      if (autoInjectedNoOpOffload) stripAuto.push('--no-op-offload');
      if (stripAuto.length) {
        const cleaned = stripExtrasFlags(extras, stripAuto);
        extras.length = 0;
        extras.push(...cleaned);
      }
    }
    if (!extrasHasFlag(extras, ['-fit', '--fit'])) {
      extras.push('-fit', 'off');
    } else {
      for (let i = 0; i < extras.length; i++) {
        if ((extras[i] === '-fit' || extras[i] === '--fit') && i + 1 < extras.length) {
          extras[i + 1] = 'off';
        }
      }
    }
    if (!extrasHasFlag(extras, ['--poll'])) {
      extras.push('--poll', '100');
    }
    if (!extrasHasFlag(extras, ['-b', '--batch-size'])) {
      extras.push('-b', '2048');
    }
  } else if (autoNgl) {
    if (!extrasHasFlag(extras, ['-fit', '--fit'])) {
      extras.push('-fit', 'on');
    } else {
      for (let i = 0; i < extras.length; i++) {
        if ((extras[i] === '-fit' || extras[i] === '--fit') && i + 1 < extras.length) {
          extras[i + 1] = 'on';
        }
      }
    }
    if (!extrasHasFlag(extras, ['-fitc', '--fit-ctx'])) {
      extras.push('-fitc', String(serverCtx));
    } else {
      for (let i = 0; i < extras.length; i++) {
        if ((extras[i] === '-fitc' || extras[i] === '--fit-ctx') && i + 1 < extras.length) {
          const cur = Number(extras[i + 1]);
          if (!Number.isFinite(cur) || cur < serverCtx) extras[i + 1] = String(serverCtx);
        }
      }
    }
    if (!extrasHasFlag(extras, ['-fitt', '--fit-target'])) {
      extras.push('-fitt', '256');
    }
  } else {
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
function parseServerLine(line, gen, runtime = null) {
  if (gen !== state.loadGen) return;
  const s = line.trim();
  if (!s) return;
  if (runtime) updateRuntimeFromLogLine(runtime, s);
  let percent = null;
  const pct = s.match(/(\d{1,3})\s*%/);
  if (pct) percent = Math.min(100, Number(pct[1]));

  if (/loading model|llama_model_loader|load model/i.test(s)) {
    emit({ loadGen: gen, phase: 'loading_weights', percent: percent ?? state.percent ?? 0, message: s.slice(0, 200) });
  } else if (/load_tensors|loading.*tensor|ggml_backend/i.test(s)) {
    emit({ loadGen: gen, phase: 'loading_weights', percent: percent ?? state.percent, message: s.slice(0, 200) });
  } else if (/model loaded|finished.*load/i.test(s)) {
    emit({ loadGen: gen, phase: 'warming', percent: percent ?? 95, message: s.slice(0, 200) });
    wakeActiveLoad();
  } else if (/listening on|server is listening|http:\/\//i.test(s)) {
    emit({ loadGen: gen, phase: 'warming', percent: 98, message: s.slice(0, 200) });
    wakeActiveLoad();
  } else if (percent != null && state.phase === 'loading_weights') {
    emit({ loadGen: gen, phase: 'loading_weights', percent, message: s.slice(0, 200) });
  }
}

function isPidAlive(pid) {
  if (!pid) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e && e.code === 'EPERM';
  }
}

async function killPid(pid) {
  if (!pid) return;
  if (process.platform === 'win32') {
    await new Promise((resolve) => {
      execFile('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true }, () => resolve());
    });
    return;
  }
  if (!isPidAlive(pid)) return;
  try { process.kill(pid, 'SIGTERM'); } catch { return; }
  for (let i = 0; i < 200; i++) {
    if (!isPidAlive(pid)) return;
    await sleep(15);
  }
  try { process.kill(pid, 'SIGKILL'); } catch { return; }
  for (let i = 0; i < 50; i++) {
    if (!isPidAlive(pid)) return;
    await sleep(15);
  }
}

async function stopOwned() {
  if (state.child && !state.adopted) {
    const c = state.child;
    const pid = c.pid;
    state.child = null;
    try { c.kill(); } catch { /* */ }
    await killPid(pid);
    for (let i = 0; i < 20 && isPidAlive(pid); i++) {
      await sleep(15);
    }
  }
}

async function stopServerOnPort(port, gen, { knownServers = null } = {}) {
  if (gen !== state.loadGen) return;
  emit({ loadGen: gen, phase: 'stopping_old', message: `Stopping process on port ${port}…` });
  if (gen !== state.loadGen) return;

  const killedPids = new Set();
  const prevChildPid = state.child && !state.adopted ? state.child.pid : null;
  await stopOwned();
  if (prevChildPid) killedPids.add(prevChildPid);
  if (gen !== state.loadGen) return;

  if (state.adoptedPid && (!state.port || Number(state.port) === Number(port)) && !killedPids.has(state.adoptedPid)) {
    const apid = state.adoptedPid;
    killedPids.add(apid);
    await killPid(apid);
    if (gen !== state.loadGen) return;
  }

  // Fast check: if killing our tracked child/adopted PID already freed the port, skip process scanning.
  let portCheck = killedPids.size > 0
    ? await probe(port, { includeProps: false, timeoutMs: 400 })
    : null;
  if (gen !== state.loadGen) return;

  if (!portCheck || portCheck.ok || isLlamaProbe(portCheck)) {
    const servers = Array.isArray(knownServers) ? knownServers : await findRunningServers();
    if (gen !== state.loadGen) return;
    const toKill = [];
    for (const s of servers) {
      if (gen !== state.loadGen) return;
      const p = parsePortFromCmd(s.CommandLine);
      if (p === port || (!p && (port === 8081 || port === 8080))) {
        const model = parseModelFromCmd(s.CommandLine);
        if (model && state.modelPath && samePath(model, state.modelPath) && gen !== state.loadGen) return;
        if (s.ProcessId && !killedPids.has(s.ProcessId)) {
          killedPids.add(s.ProcessId);
          toKill.push(killPid(s.ProcessId));
        }
      }
    }
    if (toKill.length) await Promise.all(toKill);
    if (gen !== state.loadGen) return;

    // Fallback: if a llama server still answers on `port`, kill its listening PID directly.
    portCheck = await probe(port, { includeProps: false, timeoutMs: 400 });
    if (gen !== state.loadGen) return;
    if (portCheck.ok || isLlamaProbe(portCheck)) {
      const listening = await findListeningPidsOnPort(port);
      if (gen !== state.loadGen) return;
      const extraKills = [];
      for (const pid of listening) {
        if (pid && !killedPids.has(pid)) {
          killedPids.add(pid);
          extraKills.push(killPid(pid));
        }
      }
      if (extraKills.length) await Promise.all(extraKills);
    }
  }

  for (let i = 0; i < 60; i++) {
    if (gen !== state.loadGen) return;
    const pr = i === 0 && portCheck && !portCheck.ok && !isLlamaProbe(portCheck)
      ? portCheck
      : await probe(port, { includeProps: false, timeoutMs: 400 });
    if (!pr.ok && !isLlamaProbe(pr)) break;
    await sleep(i < 5 ? 20 : 50);
  }
  if (gen === state.loadGen) {
    state.adopted = false;
    state.adoptedPid = null;
  }
}

/**
 * Begin a model select/load. Returns loadGen immediately semantics via emit.
 * Stale gens are ignored.
 */
async function selectModel(settings, modelPath, mmprojPath, opts = null) {
  const gen = ++state.loadGen;
  wakeActiveLoad();
  const prevChild = state.child;
  const prevPort = state.port;
  const prevAdopted = state.adopted;
  const prevAdoptedPid = state.adoptedPid;

  state.starting = true;
  state.lastError = null;
  state.percent = 0;
  state.modelPath = modelPath;
  state.mmprojPath = mmprojPath || null;
  state.port = settings.llama_port;
  emit({ loadGen: gen, phase: 'queued', percent: 0, message: 'Queued…' });

  try {
    if (!modelPath) throw new Error('No model path');
    if (!fs.existsSync(modelPath)) throw new Error(`model not found: ${modelPath}`);

    const serverPath = settings.llama_server_path;
    state.serverPath = serverPath;

    // Fast path: probe configured localhost port first (~1-2ms) before scanning OS processes.
    emit({ loadGen: gen, phase: 'starting', percent: 5, message: 'Checking for running llama-server…' });
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    const portProbe = await probe(settings.llama_port, { includeProps: true, timeoutMs: 1500 });
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    if (portProbe.ok) {
      const propsPath = portProbe.props && (portProbe.props.model_path || portProbe.props.model_alias);
      if (propsPath && samePath(propsPath, modelPath)) {
        const ownsSamePort = Boolean(prevChild && !prevAdopted && Number(prevPort) === Number(settings.llama_port) && isPidAlive(prevChild.pid));
        let pid = ownsSamePort ? prevChild.pid : (Number(prevPort) === Number(settings.llama_port) ? prevAdoptedPid : null);
        if (!pid) {
          const listening = await findListeningPidsOnPort(settings.llama_port);
          if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
          pid = listening[0] || null;
        }
        if (ownsSamePort) {
          state.child = prevChild;
          state.adopted = false;
          state.adoptedPid = null;
        } else {
          state.adopted = true;
          state.adoptedPid = pid;
          state.child = null;
        }
        state.port = settings.llama_port;
        state.startedAt = Date.now();
        state.starting = false;
        emit({
          loadGen: gen,
          phase: 'ready',
          percent: 100,
          message: `Adopted existing server on :${settings.llama_port}`,
          adopted: true,
          ready: true,
          props: portProbe.props,
        });
        return { adopted: true, loadGen: gen, port: settings.llama_port, pid };
      }
    }

    // Decide whether an existing server holds the target port (switch) vs cold start.
    const portBusy = Boolean(
      portProbe.ok
      || isLlamaProbe(portProbe)
      || (prevChild && Number(prevPort) === Number(settings.llama_port) && isPidAlive(prevChild.pid))
      || (prevAdoptedPid && Number(prevPort) === Number(settings.llama_port) && isPidAlive(prevAdoptedPid))
    );

    let preLaunchVram = null;
    if (portBusy) {
      await stopServerOnPort(settings.llama_port, gen);
      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
      if (state.phase === 'ready' && state.loadGen !== gen) return { cancelled: true, loadGen: gen };
      // Measure VRAM after old server exits so freed VRAM is visible to the planner.
      preLaunchVram = await queryGpuFreeVramMib();
      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
    } else {
      // Cold start: run process discovery and GPU VRAM query in parallel.
      const [servers, vram] = await Promise.all([findRunningServers(), queryGpuFreeVramMib()]);
      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
      preLaunchVram = vram;

      for (const s of servers) {
        const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
        const model = parseModelFromCmd(s.CommandLine);
        if (model && samePath(model, modelPath)) {
          const pr = port === settings.llama_port ? portProbe : await probe(port, { includeProps: true, timeoutMs: 1500 });
          if (pr.ok) {
            if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
            state.child = null;
            state.adopted = true;
            state.adoptedPid = s.ProcessId || null;
            state.runtime = null;
            state.port = port;
            state.modelPath = modelPath;
            state.mmprojPath = mmprojPath || null;
            state.startedAt = Date.now();
            state.starting = false;
            emit({
              loadGen: gen,
              phase: 'ready',
              percent: 100,
              message: `Adopted pid ${s.ProcessId} on :${port}`,
              adopted: true,
              ready: true,
              props: pr.props,
            });
            return { adopted: true, loadGen: gen, port, pid: s.ProcessId };
          }
        }
      }

      if (servers.length) {
        const matchingPort = servers.some((s) => {
          const p = parsePortFromCmd(s.CommandLine);
          return p === settings.llama_port || (!p && (settings.llama_port === 8081 || settings.llama_port === 8080));
        });
        if (matchingPort) {
          await stopServerOnPort(settings.llama_port, gen, { knownServers: servers });
          if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
          preLaunchVram = await queryGpuFreeVramMib();
          if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
        }
      }
    }

    if (!fs.existsSync(serverPath)) {
      throw new Error(`llama-server not found: ${serverPath}`);
    }

    emit({
      loadGen: gen,
      phase: 'starting',
      percent: 10,
      message: `Starting ${inferLlamaBackend(serverPath) || 'GPU'} llama-server…`,
    });
    const binDir = path.dirname(serverPath);
    const logPath = state.logPath;
    fs.mkdirSync(path.dirname(logPath), { recursive: true });

    const backend = inferLlamaBackend(serverPath);
    let modelMeta = null;
    try { modelMeta = readGgufMeta(modelPath); } catch { /* unreadable header */ }
    const inklingBnl = isInklingBnl(modelMeta)
      ? {
          enabled: true,
          adaptiveGate: settings.inkling_bnl_adaptive_gate !== false,
          nucleusP: settings.inkling_bnl_nucleus_p ?? 0.96,
        }
      : null;
    const childEnv = buildChildEnv(process.env, binDir, { backend, inklingBnl });
    const args = buildArgs(settings, modelPath, mmprojPath, {
      meta: modelMeta,
      freeVramMib: preLaunchVram ? preLaunchVram.freeMib : null,
      draftModelPath: (opts && opts.draftModelPath) || settings.draft_model || null,
    });
    const runtime = createRuntimeState(preLaunchVram, backend || 'vulkan');
    state.runtime = runtime;

    const vramNote = preLaunchVram
      ? ` [freeVRAM=${preLaunchVram.freeMib}/${preLaunchVram.totalMib || '?'}MiB]`
      : '';
    const backendTag = backend || 'gpu';
    const logStream = fs.createWriteStream(logPath, { flags: 'a' });
    logStream.on('error', () => { /* ignore log write errors */ });
    const writeLog = (chunk) => {
      try { if (!logStream.destroyed && !logStream.writableEnded) logStream.write(chunk); } catch { /* */ }
    };
    const closeLog = () => {
      try { if (!logStream.destroyed && !logStream.writableEnded) logStream.end(); } catch { /* */ }
    };
    writeLog(`\n==== start gen=${gen} ${new Date().toISOString()} [${backendTag}]${vramNote} ====\n${serverPath} ${args.join(' ')}\n`);

    if (gen !== state.loadGen) {
      closeLog();
      return { cancelled: true, loadGen: gen };
    }

    let intentionalStop = false;
    const child = spawn(serverPath, args, {
      cwd: binDir,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: childEnv,
    });
    state.child = child;
    state.adopted = false;
    state.adoptedPid = null;
    state.startedAt = Date.now();

    let stdoutBuf = '';
    let stderrBuf = '';
    const makeChunkHandler = (isErr) => (buf) => {
      const text = buf.toString('utf8');
      writeLog(text);
      let merged = (isErr ? stderrBuf : stdoutBuf) + text;
      const parts = merged.split(/\r?\n/);
      const tail = parts.pop() || '';
      if (isErr) stderrBuf = tail;
      else stdoutBuf = tail;
      for (const line of parts) parseServerLine(line, gen, runtime);
    };
    child.on('error', (err) => {
      if (state.child === child) state.child = null;
      closeLog();
      wakeActiveLoad();
      if (!intentionalStop && gen === state.loadGen && state.phase !== 'ready') {
        state.lastError = String(err.message || err);
        state.starting = false;
        emit({ loadGen: gen, phase: 'error', message: state.lastError, error: state.lastError, ready: false });
      }
    });
    child.stdout.on('data', makeChunkHandler(false));
    child.stderr.on('data', makeChunkHandler(true));

    child.on('exit', (code, signal) => {
      try {
        fs.appendFileSync(path.join(path.dirname(logPath), 'server.exit'), `${code} ${signal || ''} gen=${gen} ${new Date().toISOString()}\n`);
      } catch { /* */ }
      if (state.child === child) state.child = null;
      closeLog();
      wakeActiveLoad();
      if (!intentionalStop && gen === state.loadGen && state.phase !== 'ready') {
        state.lastError = `llama-server exited early code=${code}`;
        state.starting = false;
        emit({ loadGen: gen, phase: 'error', message: state.lastError, error: state.lastError, ready: false });
      }
    });

    emit({
      loadGen: gen,
      phase: 'loading_weights',
      percent: 15,
      message: 'Process started; loading weights…',
      pid: child.pid,
    });

    let healthyProbe = null;
    const deadline = Date.now() + 300000;
    let pollAttempt = 0;
    while (Date.now() < deadline) {
      if (gen !== state.loadGen) {
        intentionalStop = true;
        try { child.kill(); } catch { /* */ }
        await killPid(child.pid);
        closeLog();
        return { cancelled: true, loadGen: gen };
      }
      if (child.exitCode != null) {
        closeLog();
        throw new Error(`llama-server exited early code=${child.exitCode}; see data/server.log`);
      }
      const p = await probe(state.port, { includeProps: false, timeoutMs: 1000 });
      if (p.ok) {
        let props = null;
        try {
          const propsRes = await httpGetJson(`http://127.0.0.1:${state.port}/props`, 2000);
          props = propsRes.body;
        } catch { /* optional */ }
        healthyProbe = { ...p, props };
        break;
      }
      if (pollAttempt % 5 === 0) {
        emit({ loadGen: gen, phase: state.phase === 'warming' ? 'warming' : 'loading_weights', message: state.message || 'Waiting for health…' });
      }
      pollAttempt += 1;
      await sleepInterruptible(pollAttempt < 6 ? 40 : 100);
    }
    if (!healthyProbe) {
      intentionalStop = true;
      try { child.kill(); } catch { /* */ }
      await killPid(child.pid);
      closeLog();
      throw new Error('llama-server health timeout');
    }
    if (gen !== state.loadGen) {
      intentionalStop = true;
      try { child.kill(); } catch { /* */ }
      await killPid(child.pid);
      if (state.child === child) state.child = null;
      closeLog();
      return { cancelled: true, loadGen: gen };
    }

    if (stdoutBuf.trim()) {
      parseServerLine(stdoutBuf, gen, runtime);
      stdoutBuf = '';
    }
    if (stderrBuf.trim()) {
      parseServerLine(stderrBuf, gen, runtime);
      stderrBuf = '';
    }

    const health = evaluateRuntimeHealth(runtime);

    if (health.warning) {
      runtime.warning = health.warning;
      writeLog(`[runtime-warning] ${health.warning}\n`);
    }

    state.starting = false;
    state.phase = 'ready';
    emit({
      loadGen: gen,
      phase: 'ready',
      percent: 100,
      message: 'Health OK',
      ready: true,
      props: healthyProbe.props,
      pid: child.pid,
      runtime,
    });
    return { started: true, loadGen: gen, pid: child.pid, port: state.port, props: healthyProbe.props, args, runtime };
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
  wakeActiveLoad();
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
 * Stop only the llama-server bound to `port` (owned child or adopted), and cancel
 * any in-flight model load so it cannot spawn after all UI tabs have closed.
 * Does not kill unrelated llama-server / bench processes on other ports.
 */
async function stopServedPort(port) {
  const target = Number(port) || state.port || 8081;
  // Cancel any in-flight selectModel before awaiting process discovery so a load
  // cannot spawn or retry after unload begins.
  const stopGen = ++state.loadGen;
  wakeActiveLoad();
  state.starting = false;

  const ownedChild = state.child;
  const ownedPort = state.port;
  const prevAdoptedPid = state.adoptedPid;

  const before = await findRunningServers();
  if (state.loadGen !== stopGen) {
    return { port: target, killed: [], cancelled: true };
  }

  const matched = [];
  for (const s of before) {
    const p = parsePortFromCmd(s.CommandLine);
    if (p === target || (p == null && target === 8080)) matched.push(s);
  }
  // Also stop owned child / adopted PID if it matches this port.
  if (ownedChild && ownedChild.pid && (!ownedPort || Number(ownedPort) === target)) {
    matched.push({ ProcessId: ownedChild.pid, CommandLine: '(owned child)' });
  }
  if (prevAdoptedPid && (!ownedPort || Number(ownedPort) === target)) {
    matched.push({ ProcessId: prevAdoptedPid, CommandLine: '(adopted)' });
  }

  // Fallback: inspect listener PIDs on `target` when process discovery by CLI flag
  // missed (e.g. LLAMA_ARG_PORT, missing --port, or restricted command line).
  if (matched.length === 0) {
    const knownLlamaPids = new Set(before.map((s) => s.ProcessId).filter(Boolean));
    const [listeningPids, pr] = await Promise.all([
      findListeningPidsOnPort(target),
      probe(target, { includeProps: false, timeoutMs: 1000 }),
    ]);
    if (state.loadGen !== stopGen) {
      return { port: target, killed: [], cancelled: true };
    }
    const verifiedLlama = isLlamaProbe(pr);
    for (const pid of listeningPids) {
      if (verifiedLlama || knownLlamaPids.has(pid)) {
        matched.push({ ProcessId: pid, CommandLine: '(listening port)' });
      }
    }
  }

  const killed = [];
  const seen = new Set();
  const killTasks = [];
  for (const s of matched) {
    const pid = s.ProcessId;
    if (!pid || seen.has(pid)) continue;
    seen.add(pid);
    if (ownedChild && ownedChild.pid === pid) {
      try { ownedChild.kill(); } catch { /* */ }
    }
    killed.push(pid);
    killTasks.push(killPid(pid));
  }
  if (killTasks.length) await Promise.all(killTasks);

  if (state.loadGen !== stopGen) {
    return { port: target, killed, cancelled: true };
  }

  if (state.child && seen.has(state.child.pid)) state.child = null;
  if (!state.port || Number(state.port) === target) {
    state.adopted = false;
    state.adoptedPid = null;
    state.phase = 'idle';
    state.ready = false;
    state.runtime = null;
    state.message = 'Unloaded (no UI clients)';
    state.percent = null;
  }

  // Wait until probe fails; if a llama-server is still answering on `target`,
  // do one final listener lookup (e.g. child wrapper spawned another PID).
  let stillUp = false;
  for (let i = 0; i < 60; i++) {
    if (state.loadGen !== stopGen) {
      return { port: target, killed, cancelled: true };
    }
    const pr = await probe(target, { includeProps: false, timeoutMs: 400 });
    if (!pr.ok && !isLlamaProbe(pr)) {
      stillUp = false;
      break;
    }
    stillUp = true;
    if (i === 4 && isLlamaProbe(pr)) {
      const extraPids = await findListeningPidsOnPort(target);
      const extraKills = [];
      for (const pid of extraPids) {
        if (!pid || seen.has(pid)) continue;
        seen.add(pid);
        killed.push(pid);
        extraKills.push(killPid(pid));
      }
      if (extraKills.length) await Promise.all(extraKills);
    }
    await sleep(i < 5 ? 25 : 75);
  }

  if (state.loadGen === stopGen) {
    emit({ phase: 'idle', message: 'Unloaded (no UI clients)', ready: false, percent: null });
  }
  return { port: target, killed, stillUp, remaining: (await findRunningServers()).map((s) => s.ProcessId) };
}

function status() {
  return {
    running: Boolean(state.child) || state.adopted || state.phase === 'ready',
    adopted: state.adopted,
    pid: state.child ? state.child.pid : (state.adoptedPid || null),
    modelPath: state.modelPath,
    mmprojPath: state.mmprojPath,
    serverPath: state.serverPath,
    runtime: state.runtime,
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
  isLlamaProbe,
  findRunningServers,
  findListeningPidsOnPort,
  parsePortFromCmd,
  parsePosixPsOutput,
  parseWinTasklistOutput,
  normalizeLoadMode,
  discoverVulkanBinDirs,
  buildChildEnv,
  resolveKvCacheTypes,
  queryGpuFreeVramMib,
  createRuntimeState,
  updateRuntimeFromLogLine,
  evaluateRuntimeHealth,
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
  appendTensorOverrides,
  effectiveServerContextSize,
  isReasoningEnabled,
  subscribe,
  emit,
};
