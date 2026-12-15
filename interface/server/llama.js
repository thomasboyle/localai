'use strict';
const { spawn, execFile } = require('child_process');
const http = require('http');
const fs = require('fs');
const path = require('path');
const { DATA, REPO_ROOT, KERNELS_DIR } = require('./paths');
const { readGgufMeta, readInklingWeightLayout } = require('./ggufMeta');
const twil = require('./twil');

const state = {
  child: null,
  adopted: false,
  adoptedPid: null,
  modelPath: null,
  mmprojPath: null,
  serverPath: null,
  inklingKernel: null,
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
    inklingKernel: state.inklingKernel,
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

function findRunningServers() {
  return new Promise((resolve) => {
    if (process.platform === 'win32') {
      const ps = `
$ProgressPreference = 'SilentlyContinue'
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -match 'llama-server' } |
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

/**
 * Detect whether a GGUF is an Inkling 2 model using GGUF metadata first
 * (`general.architecture` = `inkling2` / `inkling2_loop`) with filename fallback.
 */
function detectInklingModel(modelPath) {
  const base = path.basename(modelPath || '');
  let arch = '';
  let layers = null;
  let emb = null;
  if (modelPath && fs.existsSync(modelPath)) {
    try {
      const meta = readGgufMeta(modelPath);
      if (meta) {
        arch = String(meta.architecture || '');
        layers = meta.layers;
        emb = meta.embeddingLength;
      }
    } catch { /* fall back to filename */ }
  }
  const archIsInkling = /^inkling2/i.test(arch);
  const nameIsInkling = /inkling/i.test(base);
  const isInkling = archIsInkling || nameIsInkling;
  const isInkling2Mini =
    /inkling[-_\s]?2[-_\s]?mini/i.test(base) ||
    (/^inkling2_loop$/i.test(arch) && (layers == null || layers === 24) && (emb == null || emb === 2304));
  return { isInkling, isInkling2Mini, architecture: arch || null };
}

function hasCudaBackendLib(serverPath) {
  if (!serverPath) return false;
  const dir = path.dirname(serverPath);
  for (const name of ['ggml-cuda.dll', 'libggml-cuda.so', 'libggml-cuda.dylib']) {
    if (fs.existsSync(path.join(dir, name))) return true;
  }
  return false;
}

function findLlamaCppRoot(serverPath) {
  const candidates = [];
  if (serverPath) {
    let cur = path.dirname(path.resolve(serverPath));
    for (let i = 0; i < 6; i++) {
      if (fs.existsSync(path.join(cur, 'ggml', 'src', 'ggml-cuda'))) {
        candidates.push(cur);
        break;
      }
      const parent = path.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
  }
  const repoLlama = path.join(REPO_ROOT, 'llama.cpp');
  if (fs.existsSync(path.join(repoLlama, 'ggml', 'src', 'ggml-cuda'))) {
    candidates.push(repoLlama);
  }
  return candidates[0] || null;
}

function inspectInklingKernelState(serverPath) {
  const kernelSrc = path.join(KERNELS_DIR, 'inkling2.cu');
  const kernelHdr = path.join(KERNELS_DIR, 'inkling2.cuh');
  const binDir = path.dirname(serverPath);
  const cudaLib = ['ggml-cuda.dll', 'libggml-cuda.so', 'libggml-cuda.dylib']
    .map((n) => path.join(binDir, n))
    .find((p) => fs.existsSync(p)) || null;
  const cudaDllFound = Boolean(cudaLib);
  const llamaRoot = findLlamaCppRoot(serverPath);
  const targetCu = llamaRoot ? path.join(llamaRoot, 'ggml', 'src', 'ggml-cuda', 'inkling2.cu') : null;
  const targetCuh = llamaRoot ? path.join(llamaRoot, 'ggml', 'src', 'ggml-cuda', 'inkling2.cuh') : null;

  let sourceInSync = null;
  let binaryUpToDate = null;
  let warning = null;

  if (fs.existsSync(kernelSrc)) {
    const srcMtime = fs.statSync(kernelSrc).mtimeMs;
    if (targetCu && fs.existsSync(targetCu)) {
      try {
        const sameCu = fs.readFileSync(kernelSrc).equals(fs.readFileSync(targetCu));
        const sameCuh = !fs.existsSync(kernelHdr) || !targetCuh || !fs.existsSync(targetCuh) ||
          fs.readFileSync(kernelHdr).equals(fs.readFileSync(targetCuh));
        sourceInSync = sameCu && sameCuh;
      } catch { /* ignore read error */ }
    }
    const compiledArtifact = cudaLib || serverPath;
    if (compiledArtifact && fs.existsSync(compiledArtifact)) {
      binaryUpToDate = fs.statSync(compiledArtifact).mtimeMs >= srcMtime - 1000;
    }
    if (sourceInSync === false) {
      warning = 'kernels/inkling2.cu differs from llama.cpp/ggml/src/ggml-cuda/inkling2.cu — copy and rebuild build-cuda-inkling2 to activate the latest GP104 kernel';
    } else if (binaryUpToDate === false) {
      warning = 'kernels/inkling2.cu is newer than compiled CUDA binary — rebuild build-cuda-inkling2 to activate the latest GP104 kernel';
    }
  }

  return {
    active: true,
    accelerated: true,
    serverPath,
    cudaDllFound,
    sourceInSync,
    binaryUpToDate,
    warning,
  };
}

/**
 * Always resolve the accelerated Inkling 2 CUDA llama-server binary when an Inkling
 * model is selected, refusing to silently fall back to a CPU-only build.
 */
function resolveServerBinary(settings, inklingInfo) {
  if (!inklingInfo || !inklingInfo.isInkling) {
    return {
      serverPath: settings.llama_server_path,
      inklingKernel: { active: false, accelerated: false },
    };
  }

  const exeName = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server';
  const candidates = [];
  const pushUnique = (p) => {
    if (!p) return;
    if (!candidates.some((x) => samePath(x, p))) candidates.push(p);
  };

  // 1. Explicit Inkling 2 accelerated server path from settings
  if (settings.inkling_llama_server_path) pushUnique(settings.inkling_llama_server_path);

  // 2. Repo-local build-cuda-inkling2 checkout
  pushUnique(path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-inkling2', 'bin', 'Release', exeName));
  pushUnique(path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-inkling2', 'bin', exeName));

  // 3. Sibling build-cuda-inkling2 inside the same llama.cpp tree as settings.llama_server_path
  const configuredRoot = findLlamaCppRoot(settings.llama_server_path);
  if (configuredRoot) {
    pushUnique(path.join(configuredRoot, 'build-cuda-inkling2', 'bin', 'Release', exeName));
    pushUnique(path.join(configuredRoot, 'build-cuda-inkling2', 'bin', exeName));
  }

  for (const cand of candidates) {
    if (fs.existsSync(cand)) {
      const info = inspectInklingKernelState(cand);
      return { serverPath: cand, inklingKernel: info };
    }
  }

  // 4. Fallback to settings.llama_server_path ONLY if it is a CUDA build
  const fallback = settings.llama_server_path;
  if (fallback && fs.existsSync(fallback) && (hasCudaBackendLib(fallback) || /inkling2|cuda/i.test(fallback))) {
    const info = inspectInklingKernelState(fallback);
    if (!/inkling2/i.test(fallback) && !info.warning) {
      info.warning = 'Using CUDA llama-server outside build-cuda-inkling2; verify kernels/inkling2.cu is compiled into this build';
    }
    return { serverPath: fallback, inklingKernel: info };
  }

  const expected = settings.inkling_llama_server_path ||
    path.join(REPO_ROOT, 'llama.cpp', 'build-cuda-inkling2', 'bin', exeName);
  throw new Error(
    `Accelerated Inkling 2 CUDA llama-server not found (expected ${expected}). ` +
    'Build llama.cpp/build-cuda-inkling2 with kernels/inkling2.cu or set inkling_llama_server_path in Settings.'
  );
}

function isAcceleratedInklingProcess(procInfo, expectedServerPath) {
  if (!procInfo || !expectedServerPath) return false;
  if (!procInfo.ExecutablePath || !samePath(procInfo.ExecutablePath, expectedServerPath)) return false;
  const cmd = String(procInfo.CommandLine || '');
  if (/(?:^|\s)(?:-ngl|--n-gpu-layers|--gpu-layers)\s+0(?:\s|$)/i.test(cmd)) return false;
  if (/(?:^|\s)(?:-dev|--device)\s+none(?:\s|$)/i.test(cmd)) return false;
  return true;
}

async function adoptIfMatching(settings, modelPath) {
  if (twil.matches(modelPath)) return null;
  const inklingInfo = detectInklingModel(modelPath);
  let resolved = null;
  if (inklingInfo.isInkling) {
    try {
      resolved = resolveServerBinary(settings, inklingInfo);
    } catch {
      resolved = null;
    }
  }

  const servers = await findRunningServers();
  for (const s of servers) {
    const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
    const model = parseModelFromCmd(s.CommandLine);
    const probeResult = await probe(port);
    if (!probeResult.ok) continue;
    const sameModel = !modelPath || (model && samePath(model, modelPath));
    if (!sameModel && modelPath) continue;

    const effectiveModel = model || modelPath || probeResult.props?.model_path;
    if (twil.matches(effectiveModel) || twil.matches(probeResult.props?.model_path)) continue;
    const effectiveInkling = detectInklingModel(effectiveModel);
    if (effectiveInkling.isInkling) {
      let target = resolved;
      if (!target) {
        try { target = resolveServerBinary(settings, effectiveInkling); } catch { continue; }
      }
      if (!isAcceleratedInklingProcess(s, target.serverPath)) continue;
      state.serverPath = target.serverPath;
      state.inklingKernel = target.inklingKernel;
    } else {
      state.serverPath = s.ExecutablePath || settings.llama_server_path;
      state.inklingKernel = { active: false, accelerated: false };
    }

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
    state.message = effectiveInkling.isInkling ? 'Adopted (Inkling 2 CUDA kernel)' : 'Adopted';
    return { adopted: true, pid: s.ProcessId, port, model: state.modelPath, props: probeResult.props, inklingKernel: state.inklingKernel };
  }
  const p = await probe(settings.llama_port);
  if (p.ok) {
    // Only treat as adopt-for-model if props/model match or modelPath unset.
    // Never blindly adopt an Inkling model by port without verifying the accelerated binary.
    const propsPath = p.props && (p.props.model_path || p.props.model_alias);
    const effectiveModel = modelPath || propsPath || state.modelPath;
    if (twil.matches(effectiveModel) || detectInklingModel(effectiveModel).isInkling) {
      return null;
    }
    if (!modelPath || (propsPath && samePath(propsPath, modelPath))) {
      const listening = await findListeningPidsOnPort(settings.llama_port);
      state.adopted = true;
      state.adoptedPid = listening[0] || null;
      state.child = null;
      state.port = settings.llama_port;
      state.modelPath = effectiveModel;
      state.serverPath = settings.llama_server_path;
      state.inklingKernel = { active: false, accelerated: false };
      state.startedAt = Date.now();
      state.phase = 'ready';
      state.percent = 100;
      state.message = 'Adopted by port';
      return { adopted: true, pid: state.adoptedPid, port: state.port, props: p.props, note: 'adopted by port health' };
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

const BOOLEAN_EXTRA_FLAGS = new Set([
  '--no-cuda-graph',
  '--no-op-offload',
  '--op-offload',
  '-cmoe',
  '--cpu-moe',
  '--no-ui',
  '--metrics',
  '--jinja',
]);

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

/**
 * Build the -ot CPU MoE override regex for Inkling 2 Mini (24 physical layers, 12-layer loop core [6..17]).
 * Offloads prelude [0..5], epilogue [18..23], and token_embd.weight to host memory (pinned CUDA_Host
 * under --load-mode none); keeps the first `gpuCoreCount` loop-core layers [6 .. 6+gpuCoreCount-1] on GPU.
 * Passing gpuCoreCount=0 pins all MoE experts to CUDA_Host for full GPU MoE cache + op-offload prefill.
 */
function buildInkling2MiniMoeOt(gpuCoreCount = 0) {
  const n = Math.max(0, Math.min(12, Math.floor(Number.isFinite(Number(gpuCoreCount)) ? Number(gpuCoreCount) : 0)));
  if (n >= 12) {
    return 'blk\\.([0-5]|1[89]|2[0-3])\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU';
  }
  if (n <= 0) {
    return 'blk\\.\\d+\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU';
  }
  const cpuFrom = 6 + n; // 7..17
  const tail = [];
  if (cpuFrom <= 9) {
    tail.push(cpuFrom === 9 ? '9' : `[${cpuFrom}-9]`);
    tail.push('1[0-9]');
  } else {
    tail.push(`1[${cpuFrom - 10}-9]`);
  }
  tail.push('2[0-3]');
  return `blk\\.([0-5]|${tail.join('|')})\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU`;
}

/**
 * Locate an optional sidecar Inkling 2 DSpark Markov-RNN drafter GGUF beside the model
 * (prefers `*-mainline*.gguf` required by upstream PR #32218).
 */
function findInkling2DsparkDraft(modelPath) {
  if (!modelPath) return null;
  try {
    const dir = path.dirname(modelPath);
    if (!fs.existsSync(dir)) return null;
    const entries = fs.readdirSync(dir).filter((f) => /^dspark[-_]?inkling.*\.gguf$/i.test(f));
    if (!entries.length) return null;
    entries.sort((a, b) => {
      const am = /mainline/i.test(a) ? 0 : 1;
      const bm = /mainline/i.test(b) ? 0 : 1;
      if (am !== bm) return am - bm;
      return a.localeCompare(b);
    });
    return path.join(dir, entries[0]);
  } catch {
    return null;
  }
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

  const envEntries = Object.entries(baseEnv || {});
  const cudaEnvDirs = [];
  for (const [k, v] of envEntries) {
    if (!v) continue;
    if (/^CUDA_PATH$/i.test(k)) {
      cudaEnvDirs.unshift(path.win32.join(String(v), 'bin'));
    } else if (/^CUDA_PATH_V/i.test(k)) {
      cudaEnvDirs.push(path.win32.join(String(v), 'bin'));
    }
  }
  for (const d of cudaEnvDirs) pushIfDir(d);

  const cudaRoot = 'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA';
  try {
    if (fs.existsSync(cudaRoot)) {
      const vers = fs.readdirSync(cudaRoot)
        .filter((name) => /^v\d+(?:\.\d+)?/i.test(name))
        .sort((a, b) => {
          const pa = a.slice(1).split('.').map(Number);
          const pb = b.slice(1).split('.').map(Number);
          for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
            const diff = (pb[i] || 0) - (pa[i] || 0);
            if (diff !== 0) return diff;
          }
          return 0;
        });
      for (const v of vers) pushIfDir(path.win32.join(cudaRoot, v, 'bin'));
    }
  } catch { /* ignore */ }

  for (const c of [
    'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.9\\bin',
    'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin',
    'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.4\\bin',
    'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.1\\bin',
  ]) {
    pushIfDir(c);
  }
  return dirs;
}

/**
 * Build the child process environment for llama-server.
 * - Preserves existing Windows `Path` case-insensitively without creating duplicate `PATH` keys
 *   that shadow system directories or CUDA toolkit DLLs.
 * - Keeps Inkling 2 fused CUDA kernels enabled (deletes GGML_CUDA_DISABLE_FUSION).
 * - When `disableCudaGraphs` is true (Pascal GP104 / cc < 7.0 with hybrid CPU/GPU MoE, where
 *   profiling showed +35% faster decode with graphs off), sets GGML_CUDA_DISABLE_GRAPHS='1';
 *   otherwise removes the variable (because llama.cpp checks `getenv(...) != nullptr`).
 */
function buildChildEnv(baseEnv, binDir, {
  isTwil = false,
  twilMmvq,
  twilBatchDecode,
  twilAmbr,
  isInkling = false,
  disableCudaGraphs = false,
  allowPascalGraphs = false,
  allowPascalFusion = false,
  cudaCacheSameStream = false,
  inklingLoopPasses = null,
  outputShortlistK = null,
  moeDynTopP = null,
  moeDynMinK = null,
  moeCacheLoopedOnly = false,
  moeCacheAffinityBonus = null,
  moeCacheHitOnlyMinWarm = null,
  moeCacheFastWarmRoute = false,
  moeDecodeKCore = null,
  moeDecodeKOuter = null,
  moeDecodeKPass0 = null,
  moeDecodeKPass1 = null,
  moeDecodeKGpuPass0 = null,
  platform = process.platform,
  cudaDirs = null,
} = {}) {
  const childEnv = { ...(baseEnv || {}) };
  if (isTwil) twil.configureEnv(childEnv, twilMmvq, { batchDecode: twilBatchDecode, ambrLevel: twilAmbr });
  const sep = platform === 'win32' ? ';' : ':';

  if (isInkling) {
    for (const k of Object.keys(childEnv)) {
      if (/^GGML_CUDA_DISABLE_(GRAPHS|FUSION)$/i.test(k)) {
        delete childEnv[k];
      }
    }
    if (allowPascalGraphs && !disableCudaGraphs) {
      if (!childEnv.GGML_CUDA_ALLOW_PASCAL_GRAPHS) {
        childEnv.GGML_CUDA_ALLOW_PASCAL_GRAPHS = '1';
      }
    } else if (disableCudaGraphs) {
      childEnv.GGML_CUDA_DISABLE_GRAPHS = '1';
    }
    if (allowPascalFusion && !childEnv.GGML_CUDA_ALLOW_PASCAL_FUSION) {
      childEnv.GGML_CUDA_ALLOW_PASCAL_FUSION = '1';
    }
    if (cudaCacheSameStream && !childEnv.GGML_CUDA_CACHE_SAME_STREAM) {
      childEnv.GGML_CUDA_CACHE_SAME_STREAM = '1';
    }
    if (inklingLoopPasses != null && Number.isInteger(Number(inklingLoopPasses)) && Number(inklingLoopPasses) >= 1 && !childEnv.LLAMA_INKLING_LOOP_PASSES) {
      childEnv.LLAMA_INKLING_LOOP_PASSES = String(inklingLoopPasses);
    }
    if (outputShortlistK != null && Number.isInteger(Number(outputShortlistK)) && Number(outputShortlistK) >= 256 && !childEnv.LLAMA_OUTPUT_SHORTLIST_K) {
      childEnv.LLAMA_OUTPUT_SHORTLIST_K = String(outputShortlistK);
    }
    // Honor explicit caller/parent env overrides; otherwise apply the GPU plan.
    if (moeCacheLoopedOnly && !childEnv.LLAMA_MOE_CACHE_LOOPED_ONLY) {
      childEnv.LLAMA_MOE_CACHE_LOOPED_ONLY = '1';
    }
    if (moeCacheAffinityBonus != null && Number.isFinite(Number(moeCacheAffinityBonus)) && Number(moeCacheAffinityBonus) > 0 && !childEnv.LLAMA_MOE_CACHE_AFFINITY_BONUS) {
      childEnv.LLAMA_MOE_CACHE_AFFINITY_BONUS = String(moeCacheAffinityBonus);
    }
    if (moeCacheHitOnlyMinWarm != null && Number.isInteger(Number(moeCacheHitOnlyMinWarm)) && Number(moeCacheHitOnlyMinWarm) > 0 && !childEnv.LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM) {
      childEnv.LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM = String(moeCacheHitOnlyMinWarm);
    }
    if (moeCacheFastWarmRoute && !childEnv.LLAMA_MOE_CACHE_FAST_WARM_ROUTE) {
      childEnv.LLAMA_MOE_CACHE_FAST_WARM_ROUTE = '1';
    }
    if (moeDecodeKCore != null && Number.isInteger(Number(moeDecodeKCore)) && !childEnv.LLAMA_MOE_DECODE_K_CORE) {
      childEnv.LLAMA_MOE_DECODE_K_CORE = String(moeDecodeKCore);
    }
    if (moeDecodeKOuter != null && Number.isInteger(Number(moeDecodeKOuter)) && !childEnv.LLAMA_MOE_DECODE_K_OUTER) {
      childEnv.LLAMA_MOE_DECODE_K_OUTER = String(moeDecodeKOuter);
    }
    if (moeDecodeKPass0 != null && Number.isInteger(Number(moeDecodeKPass0)) && !childEnv.LLAMA_MOE_DECODE_K_PASS0) {
      childEnv.LLAMA_MOE_DECODE_K_PASS0 = String(moeDecodeKPass0);
    }
    if (moeDecodeKPass1 != null && Number.isInteger(Number(moeDecodeKPass1)) && !childEnv.LLAMA_MOE_DECODE_K_PASS1) {
      childEnv.LLAMA_MOE_DECODE_K_PASS1 = String(moeDecodeKPass1);
    }
    if (moeDecodeKGpuPass0 != null && Number.isInteger(Number(moeDecodeKGpuPass0)) && !childEnv.LLAMA_MOE_DECODE_K_GPU_PASS0) {
      childEnv.LLAMA_MOE_DECODE_K_GPU_PASS0 = String(moeDecodeKGpuPass0);
    }
    if (moeDynTopP != null && Number.isFinite(Number(moeDynTopP)) && Number(moeDynTopP) < 1.0 && !childEnv.LLAMA_MOE_DYN_TOP_P) {
      childEnv.LLAMA_MOE_DYN_TOP_P = String(moeDynTopP);
    }
    if (moeDynMinK != null && Number.isInteger(Number(moeDynMinK)) && !childEnv.LLAMA_MOE_DYN_MIN_K) {
      childEnv.LLAMA_MOE_DYN_MIN_K = String(moeDynMinK);
    }
  }

  let pathKey = platform === 'win32' ? 'Path' : 'PATH';
  const existingParts = [];
  for (const k of Object.keys(childEnv)) {
    if (platform === 'win32' ? /^path$/i.test(k) : k === 'PATH') {
      pathKey = k;
      if (childEnv[k]) existingParts.push(String(childEnv[k]));
      delete childEnv[k];
    }
  }

  const extraCuda = Array.isArray(cudaDirs) ? cudaDirs : discoverCudaBinDirs(baseEnv, platform);
  const prepend = [];
  if (binDir) prepend.push(binDir);
  for (const d of extraCuda) {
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
  return childEnv;
}

function isPascalOrOlderGpu(vramInfo) {
  if (!vramInfo) return false;
  if (vramInfo.computeCap != null && Number.isFinite(vramInfo.computeCap)) {
    return vramInfo.computeCap < 7.0;
  }
  const name = String(vramInfo.name || '');
  return /\bGTX\s*10\d{2}\b|\bGP10\d\b|\bTITAN\s*X[p]?\b|\bP[12456]000\b/i.test(name);
}

/** Looped-core MoE layers on GPU for profiler case A21 (static 4 of 12 on GP104). */
const INKLING2_MINI_A21_GPU_CORES = 4;

/**
 * Inkling 2 Mini launch profile — Static-Core-First + Zero-Sync #33963 In-Graph Borrowed Core:
 * - Profiling proved static GPU core layers beat dynamic core0 by avoiding ~0.40 ms/layer WDDM
 *   host-sync tax. Packs as many static looped-core layers as fit (core4..core7 on 8 GiB, core12
 *   on 16+ GiB) at 100% exact k=8, then runs ALL remaining looped-core layers (`blk.12..17` / `13..17`)
 *   through zero-sync `#33963` in-graph GPU cache (`cpu_share=0`, `LLAMA_MOE_CACHE_LOOPED_ONLY=1`)
 *   so all 36 core virtual layers execute as ONE uninterrupted GPU graph.
 * - Outer 1x prelude/epilogue layers run cleanly on CPU with GPU-native decode k_eff (prefill stays k=8).
 */
function chooseInkling2MiniGpuPlan({
  freeVramMib = null,
  ctx = 8192,
  layout = null,
} = {}) {
  const nonMoeGpuMib = layout?.nonMoeGpuMib > 0 ? layout.nonMoeGpuMib : 1266;
  const coreLayerMib = layout?.coreMoeLayerMib > 0 ? layout.coreMoeLayerMib : 547;
  const free = freeVramMib != null && Number.isFinite(freeVramMib) ? Number(freeVramMib) : null;
  const ctxNum = Number(ctx) || 8192;
  const ctxScale = Math.max(0.25, ctxNum / 8192);
  const ubatch = 2048;
  const batch = 2048;
  const computeMib = 1180; // Measured A28 (#33256, GGML_SCHED_HOST_PREFETCH=0) compute + CUDA runtime overhead
  const kvType = (free != null && free >= 5500 && ctxNum <= 16384) ? 'q8_0' : 'q4_0';
  const kvMib = Math.round((kvType === 'q8_0' ? 344 : 160) * ctxScale);
  const safetyMarginMib = 320;

  let gpuCoreCount = INKLING2_MINI_A21_GPU_CORES;
  let moeCacheMib = -1; // borrow-only (~850 MiB T<=2 borrowed scratch)
  if (free != null) {
    const budget = free - nonMoeGpuMib - kvMib - computeMib - safetyMarginMib;
    gpuCoreCount = Math.max(INKLING2_MINI_A21_GPU_CORES, Math.min(12, Math.floor(budget / coreLayerMib)));
    if (gpuCoreCount < 12) {
      const rem = budget - gpuCoreCount * coreLayerMib;
      const extraCache = Math.floor(rem / 64) * 64;
      moeCacheMib = extraCache >= 256 ? Math.min(extraCache, 1024) : -1;
    } else {
      moeCacheMib = 0; // all 12 core layers are static in VRAM
    }
  }

  const moeCacheCpuShare = 0.0; // enables #33963 zero-sync in-graph GPU lookup + overlapped async fill
  const moeCacheLoopedOnly = gpuCoreCount < 12;
  const moeCacheAffinityBonus = gpuCoreCount < 12 ? 0.06 : null;
  const moeDecodeKCore = 2;
  const moeDecodeKOuter = 2;
  const moeDecodeKGpuPass0 = 4; // matches winning A53 (25.51 t/s): Pass 0 k=4 on static core, Pass 1 & 2 exact k=8
  const allowPascalGraphs = true; // contiguous 36-layer GPU core split captures cleanly into 1 CUDA graph
  const allowPascalFusion = true; // folds NVFP4 weight scales into MMVQ (~350+ fewer scale kernels/tok, 100% lossless)
  const cudaCacheSameStream = true; // avoids WDDM cross-stream cudaStreamWaitEvent KMD flushes in #33963 cache ops
  const estCudaMib = Math.round(nonMoeGpuMib + gpuCoreCount * coreLayerMib + kvMib + Math.max(0, moeCacheMib) + computeMib);
  return {
    profile: 'a21',
    gpuCoreCount,
    kvType,
    ubatch,
    batch,
    moeCacheMib,
    moeCacheCpuShare,
    moeCacheLoopedOnly,
    moeCacheAffinityBonus,
    moeDecodeKCore,
    moeDecodeKOuter,
    moeDecodeKGpuPass0,
    allowPascalGraphs,
    allowPascalFusion,
    cudaCacheSameStream,
    moeDynTopP: null,
    moeDynMinK: null,
    specDecode: false,
    opOffload: true,
    estCudaMib,
    budgetMib: free != null ? Math.round(free) : null,
    moeOt: buildInkling2MiniMoeOt(gpuCoreCount),
  };
}

function queryNvidiaFreeVramMib() {
  return new Promise((resolve) => {
    const exe = process.platform === 'win32' ? 'nvidia-smi.exe' : 'nvidia-smi';
    execFile(
      exe,
      ['--query-gpu=memory.free,memory.total,compute_cap,name', '--format=csv,noheader,nounits'],
      { timeout: 2500, windowsHide: true },
      (err, stdout) => {
        if (err || !stdout) return resolve(null);
        const first = String(stdout).trim().split(/\r?\n/)[0];
        if (!first) return resolve(null);
        const parts = first.split(',').map((s) => s.trim());
        const freeMib = Number(parts[0]);
        const totalMib = Number(parts[1]);
        const computeCap = Number(parts[2]);
        const name = parts.slice(3).join(', ') || null;
        if (!Number.isFinite(freeMib) || freeMib <= 0) return resolve(null);
        resolve({
          freeMib,
          totalMib: Number.isFinite(totalMib) && totalMib > 0 ? totalMib : null,
          computeCap: Number.isFinite(computeCap) ? computeCap : null,
          name,
        });
      }
    );
  });
}

function createRuntimeState(preLaunchVram = null, gpuCoreCount = null, moeOt = null, { kvType = null, moeCacheMib = 0, opOffload = false, estCudaMib = 0, disableCudaGraphs = false } = {}) {
  return {
    cudaDevices: null,
    cudaDeviceName: preLaunchVram?.name || null,
    computeCap: preLaunchVram?.computeCap ?? null,
    vramTotalMib: preLaunchVram?.totalMib || null,
    vramFreeMib: null,
    preLaunchVramFreeMib: preLaunchVram?.freeMib || null,
    offloadedLayers: null,
    totalLayers: null,
    cudaModelMib: 0,
    cpuModelMib: 0,
    cudaKvMib: 0,
    cudaComputeMib: 0,
    cudaOtherMib: 0,
    totalCudaMib: 0,
    estCudaMib,
    freeVramMib: preLaunchVram?.freeMib || null,
    cudaGraphsDisabled: Boolean(disableCudaGraphs),
    gpuCoreCount,
    kvType,
    moeCacheMib,
    opOffload: Boolean(opOffload),
    moeOt,
    autoAdjusted: false,
    warning: null,
  };
}

function updateRuntimeFromLogLine(runtime, line) {
  if (!runtime || !line) return;
  const s = String(line).replace(/\x1b\[[0-9;]*[a-zA-Z]/g, '').trim();
  if (!s) return;

  const twilKernel = s.match(/TwIL: paired MMVQ active \(sm_61, (\w+), mode=(\d+), packed=([01])\)/);
  if (twilKernel) {
    runtime.twilKernelMode = Number(twilKernel[2]);
    if (twilKernel[3] === '1') runtime.twilPacked = true;
    if (s.includes('warp_row=1')) runtime.twilWarpRow = true;
    if (s.includes('vector_load=1')) runtime.twilVectorLoad = true;
    if (s.includes('twil_v2=1')) runtime.twilV2 = true;
    const pcieMatch = s.match(/pcie_pct=(\d+)/);
    if (pcieMatch) runtime.twilPciePct = Number(pcieMatch[1]);
    return;
  }

  const twilGlu = s.match(/TwIL: v2 fused GLU active \(sm_61, (\w+), mode=(\d+), q8_scratch=([01]), pcie_pct=(\d+)\)/);
  if (twilGlu) {
    runtime.twilV2 = true;
    runtime.twilFusedGlu = true;
    if (twilGlu[3] === '1') runtime.twilGluQ8Scratch = true;
    runtime.twilPciePct = Number(twilGlu[4]);
    return;
  }

  if (s.includes('TwIL: v2 fused QKV active')) {
    runtime.twilV2 = true;
    runtime.twilFusedQkv = true;
    return;
  }

  const twilShortlist = s.match(/TwIL: SVD-INT8 Q6_K LM-head shortlist active \(sm_61,.*shortlist=(\d+)\)/);
  if (twilShortlist) {
    runtime.twilShortlistK = Number(twilShortlist[1]);
    const bmaxMatch = s.match(/B_max=(\d+)/);
    if (bmaxMatch) runtime.twilShortlistMaxB = Number(bmaxMatch[1]);
    const unionMatch = s.match(/union_cap=(\d+)/);
    if (unionMatch) runtime.twilShortlistUnionCap = Number(unionMatch[1]);
    return;
  }

  const twilAmbr = s.match(/TwIL: AMBR-Hybrid bitplane Q4_K active \(sm_61, level=(\d+), lambda=([\d.]+)/);
  if (twilAmbr) {
    runtime.twilAmbrActive = true;
    runtime.twilAmbrLevel = Number(twilAmbr[1]);
    runtime.twilAmbrLambda = Number(twilAmbr[2]);
    return;
  }

  const twilSharedFattn = s.match(/TwIL: Double-DP4A shared-KV FlashAttention active \(sm_61, kv=(\w+), W_cap=(\d+), ncols1=(\d+), ncols2=(\d+), kv_rows=([01]), regs=(\d+), local=(\d+)B, smem=(\d+)B\)/);
  if (twilSharedFattn) {
    runtime.twilSharedKvFattn = true;
    runtime.twilSharedKvType = twilSharedFattn[1];
    runtime.twilSharedKvWCap = Math.max(runtime.twilSharedKvWCap || 0, Number(twilSharedFattn[2]));
    runtime.twilSharedKvRegs = Number(twilSharedFattn[6]);
    runtime.twilSharedKvLocalBytes = Number(twilSharedFattn[7]);
    runtime.twilSharedKvSmemBytes = Number(twilSharedFattn[8]);
    return;
  }

  if (s.includes('TwIL: SoA32 in-place repack active')) {
    runtime.twilSoa32 = true;
    return;
  }

  const twilBatched = s.match(/TwIL: DP4A batched decode active \(sm_61, (\w+), J=(\d+), fused_glu=([01]), soa32=([01]), split_k=(\d+), regs=(\d+), local=(\d+)B, smem=(\d+)B\)/);
  if (twilBatched) {
    runtime.twilBatchDecodeActive = true;
    runtime.twilBatchJ = Math.max(runtime.twilBatchJ || 0, Number(twilBatched[2]));
    if (twilBatched[3] === '1') runtime.twilBatchFusedGlu = true;
    if (twilBatched[4] === '1') runtime.twilSoa32 = true;
    runtime.twilBatchSplitK = Math.max(runtime.twilBatchSplitK || 1, Number(twilBatched[5]));
    runtime.twilBatchRegs = Number(twilBatched[6]);
    runtime.twilBatchLocalBytes = Number(twilBatched[7]);
    runtime.twilBatchSmemBytes = Number(twilBatched[8]);
    return;
  }

  const twilPrefill = s.match(/TwIL: DP4A prefill active \(sm_61, (\w+), fused_glu=([01])(?:, regs=(\d+), local=(\d+)B, smem=(\d+)B(?:, soa32=([01]))?)?\)/);
  if (twilPrefill) {
    runtime.twilPrefillActive = true;
    if (twilPrefill[2] === '1') runtime.twilPrefillFusedGlu = true;
    if (twilPrefill[3]) runtime.twilPrefillRegs = Number(twilPrefill[3]);
    if (twilPrefill[4]) runtime.twilPrefillLocalBytes = Number(twilPrefill[4]);
    if (twilPrefill[6] === '1') runtime.twilSoa32 = true;
    return;
  }

  let m = s.match(/ggml_cuda_init:\s+found\s+(\d+)\s+CUDA\s+devices?/i);
  if (m) {
    runtime.cudaDevices = Number(m[1]);
    return;
  }

  m = s.match(/Device\s+0:\s+([^,(]+?)(?:,\s*compute capability|\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB\s+free\))/i);
  if (m) {
    runtime.cudaDeviceName = m[1].trim();
    if (m[2]) runtime.vramTotalMib = Number(m[2]);
    if (m[3]) {
      runtime.vramFreeMib = Number(m[3]);
      runtime.freeVramMib = runtime.vramFreeMib;
    }
    return;
  }

  m = s.match(/CUDA0\b.*?(\d+)\s*MiB\s+total.*?(\d+)\s*MiB\s+free/i);
  if (m) {
    runtime.vramTotalMib = Number(m[1]);
    runtime.vramFreeMib = Number(m[2]);
    runtime.freeVramMib = runtime.vramFreeMib;
    return;
  }

  m = s.match(/offloaded\s+(\d+)\s*\/\s*(\d+)\s+layers\s+to\s+GPU/i);
  if (m) {
    runtime.offloadedLayers = Number(m[1]);
    runtime.totalLayers = Number(m[2]);
    return;
  }

  m = s.match(/\bCUDA0\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cudaModelMib += Number(m[1]);
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib;
    return;
  }

  m = s.match(/\bCPU(?:_Mapped)?\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cpuModelMib += Number(m[1]);
    return;
  }

  m = s.match(/\bCUDA0\s+(?:KV|RS|SWA|recurrent|memory)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cudaKvMib += Number(m[1]);
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib;
    return;
  }

  m = s.match(/\bCUDA0\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cudaComputeMib = Math.max(runtime.cudaComputeMib, Number(m[1]));
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib;
    return;
  }

  m = s.match(/\bCUDA0\s+(?:output|layer input|h_nextn)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cudaOtherMib += Number(m[1]);
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib;
    return;
  }

  m = s.match(/\bCUDA0\s+MoE\s+cache\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cudaOtherMib += Number(m[1]);
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib;
    return;
  }

  if (/disabling\s+CUDA\s+graphs/i.test(s)) {
    runtime.cudaGraphsDisabled = true;
  }
}

function evaluateRuntimeHealth(runtime, { isInkling = false, isInkling2Mini = false, gpuCoreCount = 9, customMoeOt = false } = {}) {
  const totalCudaMib = runtime
    ? (runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib)
    : 0;
  const freeMib = runtime ? (runtime.vramFreeMib ?? runtime.preLaunchVramFreeMib) : null;
  if (runtime) {
    runtime.totalCudaMib = totalCudaMib;
    runtime.freeVramMib = freeMib;
  }

  const cpuFallback = Boolean(
    runtime && (
      runtime.cudaDevices === 0 ||
      runtime.offloadedLayers === 0 ||
      (runtime.totalLayers != null && runtime.totalLayers > 0 && runtime.cudaModelMib === 0)
    )
  );

  let vramOverflowMib = 0;
  if (freeMib != null && totalCudaMib > 0 && totalCudaMib > freeMib - 128) {
    vramOverflowMib = Math.round(totalCudaMib - (freeMib - 256));
  }

  let recommendedGpuCoreCount = null;
  if (isInkling2Mini && !customMoeOt && vramOverflowMib > 0 && gpuCoreCount > 0) {
    const cpuMoeLayers = Math.max(1, 24 - gpuCoreCount);
    const perLayerMib = runtime && runtime.cpuModelMib > 400
      ? Math.max(150, (runtime.cpuModelMib - 300) / cpuMoeLayers)
      : 450;
    const extraOffload = Math.max(1, Math.ceil(vramOverflowMib / perLayerMib));
    recommendedGpuCoreCount = Math.max(0, gpuCoreCount - extraOffload);
  }

  let warning = null;
  if (cpuFallback) {
    warning = 'GPU offload failed (0 layers on CUDA — running on CPU). Verify ggml-cuda.dll and CUDA toolkit DLLs in data/server.log.';
  } else if (vramOverflowMib > 0) {
    warning = `VRAM overflow: CUDA0 allocated ${Math.round(totalCudaMib)} MiB vs ${Math.round(freeMib)} MiB free VRAM (Windows WDDM spills over PCIe, collapsing prefill/decode). Reduce context_size or offload more MoE layers via inkling_moe_ot.`;
  }

  return {
    cpuFallback,
    totalCudaMib,
    freeMib,
    vramOverflowMib,
    recommendedGpuCoreCount,
    warning,
  };
}

/**
 * Auto GPU offload policy:
 * - Default gpu_layers=auto → pass -ngl auto and keep -fit on so llama.cpp packs
 *   dense tensors first, then WHOLE MoE expert layers into remaining VRAM.
 * - Inkling 2 Mini uses a targeted -ngl 99 -fit off -ot split that keeps loop-core
 *   MoE experts on GPU while offloading prelude/epilogue experts + token_embd to CPU.
 * - Non-Mini Inkling 2 variants still use the accelerated CUDA binary + flash attn,
 *   but keep -ngl auto + -fit on so large MoE models never spill into WDDM shared RAM.
 * - Manual numeric gpu_layers: pass -ngl N and turn fit off (fit aborts when ngl is set).
 */
function buildArgs(settings, modelPath, mmprojPath, inklingInfo, opts = {}) {
  const isTwil = twil.matches(modelPath);
  const ctx = isTwil ? twil.effectiveContextSize(settings) : (Number(settings.context_size) || 32768);
  const info = inklingInfo || detectInklingModel(modelPath);
  const isInkling = Boolean(info.isInkling);
  const isInkling2Mini = Boolean(info.isInkling2Mini);
  const autoNgl = isGpuLayersAuto(settings.gpu_layers) && !isInkling2Mini;
  const nglArg = isInkling2Mini ? '99' : (autoNgl ? 'auto' : String(settings.gpu_layers));

  const args = [
    '-m', modelPath,
    '--host', '127.0.0.1',
    '--port', String(settings.llama_port),
    '-c', String(ctx),
    '-ngl', isTwil ? 'all' : nglArg,
    '-t', String(settings.threads),
    '--metrics',
    '--no-ui',
  ];
  // Inkling 2 and TwIL always use GPU flash attention + fused CUDA kernels regardless of settings toggle.
  if (isInkling || isTwil || settings.flash_attn) args.push('-fa', 'on');
  if (isTwil) {
    if (settings.reasoning) args.push('--reasoning', String(settings.reasoning));
    if (mmprojPath) args.push('--mmproj', mmprojPath);
    else args.push('--cache-reuse', '256');
    return args.concat(twil.launchArgs(settings));
  }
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
  let ggufInfo = null;
  try {
    ggufInfo = readGgufMeta(modelPath);
  } catch (e) { /* unreadable header */ }
  try {
    const embedded = Boolean(ggufInfo && ggufInfo.hasEmbeddedMtp);
    if (embedded) {
      args.push('--spec-type', 'draft-mtp', '--spec-draft-n-max', '1'); // Pioneer 2026-11-04: measured best on 27B
    } else {
      const mtpPath = path.join(path.dirname(modelPath), 'mtp-' + path.basename(modelPath));
      if (fs.existsSync(mtpPath)) {
        args.push('-md', mtpPath, '--spec-type', 'draft-mtp', '--spec-draft-n-max', '1', '-ngld', 'all');
      }
    }
  } catch (e) { /* no MTP pairing */ }

  let extrasRaw = Array.isArray(settings.extra_args) ? settings.extra_args.slice() : [];
  if (isInkling) {
    // Strip any flags that could disable GPU execution.
    extrasRaw = stripExtrasFlags(extrasRaw, ['-dev', '--device']);
  }
  if (isInkling2Mini) {
    extrasRaw = stripExtrasFlags(extrasRaw, ['-fit', '--fit', '-fitt', '--fit-target', '-fitc', '--fit-ctx', '-b', '--batch-size', '-ub', '--ubatch-size', '-tb', '--threads-batch', '-ot', '--override-tensor', '-lm', '--load-mode', '--no-op-offload', '--op-offload', '--spec-type', '--spec-draft-n-max', '--spec-ngram-simple-size-n', '--spec-ngram-simple-size-m', '-md', '--model-draft', '-ngld', '--gpu-layers-draft', '-ctk', '--cache-type-k', '-ctv', '--cache-type-v', '--moe-cache-mib', '--moe-cache-cpu-share']);
    const kvType = (opts && opts.kvType) || 'q4_0';
    const ubatch = (opts && opts.ubatch != null) ? Number(opts.ubatch) : 2048;
    const batch = (opts && opts.batch != null) ? Number(opts.batch) : 2048;
    const opOffload = (opts && opts.opOffload != null) ? Boolean(opts.opOffload) : true;
    const moeCacheMib = (opts && opts.moeCacheMib != null) ? Number(opts.moeCacheMib) : 0;
    const moeCacheCpuShare = (opts && opts.moeCacheCpuShare != null) ? Number(opts.moeCacheCpuShare) : 0;
    const moeOt = (opts && opts.moeOtOverride) ||
      buildInkling2MiniMoeOt(opts && opts.gpuCoreCount != null ? opts.gpuCoreCount : INKLING2_MINI_A21_GPU_CORES);
    const dsparkPath = (opts && opts.dsparkPath !== undefined) ? opts.dsparkPath : null;

    // A21: --op-offload + -ub 2048 + Q4_0 KV + 4 static loop-core MoE layers + ngram-mod (no MoE cache).
    extrasRaw.push(
      '-fit', 'off',
      opOffload ? '--op-offload' : '--no-op-offload',
      '--load-mode', 'none',
      '-tb', '16',
      '-b', String(batch),
      '-ub', String(ubatch),
      '-ctk', kvType,
      '-ctv', kvType,
      '-ot', moeOt
    );
    const specDecode = (opts && opts.specDecode != null) ? Boolean(opts.specDecode) : Boolean(dsparkPath);
    if (dsparkPath) {
      extrasRaw.push('-md', dsparkPath, '--spec-type', 'draft-dspark', '--spec-draft-n-max', '1', '-ngld', 'all');
    } else if (specDecode) {
      extrasRaw.push('--spec-type', 'ngram-mod');
    }
    if (moeCacheMib > 0 || moeCacheMib === -1) {
      extrasRaw.push('--moe-cache-mib', String(moeCacheMib), '--moe-cache-cpu-share', String(moeCacheCpuShare));
    }
  } else if (autoNgl) {
    // Auto mode (including non-Mini Inkling 2 variants): let fit pack whole MoE experts into VRAM.
    extrasRaw = stripExtrasFlags(extrasRaw, ['-cmoe', '--cpu-moe', '-ncmoe', '--n-cpu-moe', '--moe-cache-mib'], { dropCpuExpsOt: true });
    // Fit installs tensor overrides for partial MoE offload; mmap+overrides is slower.
    // load-mode none for MoE auto path.
    if (ggufInfo && ggufInfo.isMoE && !extrasHasFlag(extrasRaw, ['-lm', '--load-mode'])) {
      extrasRaw.push('--load-mode', 'none');
    }
  }

  // Ensure jinja
  const extras = extrasRaw.includes('--jinja') ? extrasRaw.slice() : extrasRaw.concat(['--jinja']);

  // Maximize prompt/KV-cache reuse across turns and chat switches:
  // - --checkpoint-min-step 512: llama.cpp's 8192 default skips intermediate turn checkpoints
  //   inside an 8K context on hybrid/recurrent/SWA models (such as Inkling 2).
  // - --cache-reuse 256: reuse surviving KV chunks via KV shifting after mid-prompt edits
  //   (e.g., stripped <think> blocks or compaction) on shiftable non-multimodal models.
  if (!extrasHasFlag(extras, ['-cms', '--checkpoint-min-step'])) {
    extras.push('--checkpoint-min-step', '512');
  }
  if (!isInkling2Mini && !mmprojPath && !extrasHasFlag(extras, ['--cache-reuse'])) {
    extras.push('--cache-reuse', '256');
  }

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
  } else if (/listening on|server is listening|http:\/\//i.test(s)) {
    emit({ loadGen: gen, phase: 'warming', percent: 98, message: s.slice(0, 200) });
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
  for (let i = 0; i < 30; i++) {
    if (!isPidAlive(pid)) return;
    await sleep(100);
  }
  try { process.kill(pid, 'SIGKILL'); } catch { return; }
  for (let i = 0; i < 10; i++) {
    if (!isPidAlive(pid)) return;
    await sleep(100);
  }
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
    if (p === port || (!p && (port === 8081 || port === 8080))) {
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
  if (gen === state.loadGen) {
    state.adopted = false;
    state.adoptedPid = null;
  }
  await sleep(200);
}

/**
 * Begin a model select/load. Returns loadGen immediately semantics via emit.
 * Stale gens are ignored.
 */
async function selectModel(settings, modelPath, mmprojPath, { requireIdle = false } = {}) {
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

    const isTwil = twil.matches(modelPath);
    const inklingInfo = isTwil ? { isInkling: false, isInkling2Mini: false } : detectInklingModel(modelPath);
    const { serverPath, inklingKernel } = resolveServerBinary(settings, inklingInfo);
    state.serverPath = serverPath;
    state.inklingKernel = inklingKernel;

    // Adopt if already serving this model (for Inkling models, only adopt if the running
    // process is verified to be the accelerated Inkling 2 CUDA binary with GPU offload).
    emit({ loadGen: gen, phase: 'starting', percent: 5, message: 'Checking for running llama-serverÃ¢â‚¬Â¦' });
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    const servers = await findRunningServers();
    if (requireIdle && servers.length) throw new Error('Close running llama-server processes before tuning TwIL.');
    for (const s of servers) {
      const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
      const model = parseModelFromCmd(s.CommandLine);
      if (!isTwil && model && samePath(model, modelPath)) {
        if (inklingInfo.isInkling && !isAcceleratedInklingProcess(s, serverPath)) {
          continue;
        }
        const pr = await probe(port);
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
            message: inklingInfo.isInkling
              ? `Adopted accelerated Inkling 2 server pid ${s.ProcessId} on :${port}`
              : `Adopted pid ${s.ProcessId} on :${port}`,
            adopted: true,
            ready: true,
            props: pr.props,
            inklingKernel,
          });
          return { adopted: true, loadGen: gen, port, pid: s.ProcessId, inklingKernel };
        }
      }
    }

    // Also adopt via /props on configured port (skipped for Inkling so we never adopt an unverified binary)
    const portProbe = await probe(settings.llama_port);
    if (requireIdle && portProbe.status != null) throw new Error(`Tuning port ${settings.llama_port} is in use.`);
    if (portProbe.ok && !inklingInfo.isInkling && !isTwil) {
      const propsPath = portProbe.props && (portProbe.props.model_path || portProbe.props.model_alias);
      if (propsPath && samePath(propsPath, modelPath)) {
        if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
        const listening = await findListeningPidsOnPort(settings.llama_port);
        if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
        state.adopted = true;
        state.adoptedPid = listening[0] || null;
        state.child = null;
        state.port = settings.llama_port;
        state.startedAt = Date.now();
        state.starting = false;
        emit({ loadGen: gen, phase: 'ready', percent: 100, message: `Adopted existing server on :${settings.llama_port}`, adopted: true, ready: true, props: portProbe.props });
        return { adopted: true, loadGen: gen, port: settings.llama_port };
      }
    }

    // Different model or unverified Inkling binary Ã¢â€ â€™ stop whatever holds the port, then start
    if (portProbe.ok || servers.length) {
      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
      await stopServerOnPort(settings.llama_port, gen);
      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
      // If a newer load already finished, stop.
      if (state.phase === 'ready' && state.loadGen !== gen) return { cancelled: true, loadGen: gen };
    }

    if (!fs.existsSync(serverPath)) {
      throw new Error(`llama-server not found: ${serverPath}`);
    }

    emit({
      loadGen: gen,
      phase: 'starting',
      percent: 10,
      message: inklingInfo.isInkling
        ? 'Starting llama-server (Inkling 2 GP104 CUDA kernel)…'
        : isTwil ? 'Starting TwIL GP104 CUDA engine…' : 'Starting llama-server…',
      inklingKernel,
    });
    const binDir = path.dirname(serverPath);
    fs.mkdirSync(DATA, { recursive: true });
    const logPath = state.logPath;
    const preLaunchVram = await queryNvidiaFreeVramMib();
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    // With the contiguous zero-sync 36-layer GPU core (no spec decode, fixed T=1), allow Pascal CUDA
    // graphs when the plan enables them; otherwise keep graphs off on Pascal hybrid splits.
    const ctx = Number(settings.context_size) || 8192;
    const inklingLayout = inklingInfo.isInkling2Mini ? readInklingWeightLayout(modelPath) : null;
    const gpuPlan = inklingInfo.isInkling2Mini
      ? chooseInkling2MiniGpuPlan({
          freeVramMib: preLaunchVram?.freeMib ?? null,
          ctx,
          layout: inklingLayout,
        })
      : null;

    const allowPascalGraphs = Boolean(inklingInfo.isInkling2Mini && gpuPlan?.allowPascalGraphs);
    const allowPascalFusion = Boolean(inklingInfo.isInkling2Mini && gpuPlan?.allowPascalFusion);
    const cudaCacheSameStream = Boolean(inklingInfo.isInkling2Mini && gpuPlan?.cudaCacheSameStream);
    const disableCudaGraphs = !allowPascalGraphs && inklingInfo.isInkling && (isPascalOrOlderGpu(preLaunchVram) || (inklingInfo.isInkling2Mini && !preLaunchVram));

    const childEnv = buildChildEnv(process.env, binDir, {
      isTwil,
      twilMmvq: settings.twil_mmvq,
      twilBatchDecode: settings.twil_batch_decode,
      twilAmbr: settings.twil_ambr,
      isInkling: inklingInfo.isInkling,
      disableCudaGraphs,
      allowPascalGraphs,
      allowPascalFusion,
      cudaCacheSameStream,
      moeCacheLoopedOnly: Boolean(gpuPlan?.moeCacheLoopedOnly),
      moeCacheAffinityBonus: gpuPlan?.moeCacheAffinityBonus ?? null,
      moeDecodeKCore: gpuPlan?.moeDecodeKCore ?? null,
      moeDecodeKOuter: gpuPlan?.moeDecodeKOuter ?? null,
      moeDecodeKGpuPass0: gpuPlan?.moeDecodeKGpuPass0 ?? null,
      moeDynTopP: gpuPlan?.moeDynTopP ?? null,
      moeDynMinK: gpuPlan?.moeDynMinK ?? null,
    });

    let gpuCoreCount = gpuPlan ? gpuPlan.gpuCoreCount : 0;
    const kvType = gpuPlan ? gpuPlan.kvType : 'q4_0';
    let ubatch = gpuPlan ? gpuPlan.ubatch : 2048;
    const batch = gpuPlan ? gpuPlan.batch : 2048;
    let moeCacheMib = gpuPlan ? gpuPlan.moeCacheMib : 0;
    const moeCacheCpuShare = gpuPlan ? gpuPlan.moeCacheCpuShare : 0;
    let opOffload = gpuPlan ? gpuPlan.opOffload : true;
    const lockA21Profile = Boolean(inklingInfo.isInkling2Mini && gpuPlan && gpuPlan.profile === 'a21');
    let attempt = 0;
    const maxAttempts = (inklingInfo.isInkling2Mini && (!lockA21Profile || moeCacheMib === -1)) ? 2 : 1;

    while (attempt < maxAttempts) {
      attempt += 1;
      const canFallbackBorrowOnly = Boolean(inklingInfo.isInkling2Mini && moeCacheMib === -1 && attempt < maxAttempts);
      const moeOtForAttempt = inklingInfo.isInkling2Mini
        ? (gpuPlan?.moeOt || buildInkling2MiniMoeOt(gpuCoreCount))
        : null;
      const args = buildArgs(settings, modelPath, mmprojPath, inklingInfo, {
        gpuCoreCount,
        kvType,
        ubatch,
        batch,
        moeCacheMib,
        moeCacheCpuShare,
        opOffload,
        dsparkPath: null,
        moeOtOverride: moeOtForAttempt,
      });
      const estComputeMib = opOffload ? (ubatch >= 2048 ? 1180 : ubatch >= 1024 ? 850 : 500) : 420;
      const estCudaMib = inklingInfo.isInkling2Mini && gpuPlan
        ? Math.round((inklingLayout?.nonMoeGpuMib || 1266) + gpuCoreCount * (inklingLayout?.coreMoeLayerMib || 547) + Math.max(0, moeCacheMib) + Math.round((kvType === 'f16' ? 620 : kvType === 'q8_0' ? 344 : 160) * Math.max(0.25, ctx / 8192)) + estComputeMib)
        : 0;
      const runtime = createRuntimeState(
        preLaunchVram,
        inklingInfo.isInkling2Mini ? gpuCoreCount : null,
        moeOtForAttempt,
        { kvType: inklingInfo.isInkling2Mini ? kvType : null, moeCacheMib, opOffload, estCudaMib, disableCudaGraphs }
      );
      if (attempt > 1) runtime.autoAdjusted = true;
      if (isTwil) {
        runtime.engine = 'twil-gp104';
        runtime.twilMmvq = Number(childEnv.GGML_CUDA_TWIL_MMVQ);
      }
      state.runtime = runtime;

      const kernelNote = inklingInfo.isInkling
        ? ` [inkling2-cuda-kernel${disableCudaGraphs ? ' pascal-no-graphs' : ''}${inklingKernel.warning ? ' WARNING: ' + inklingKernel.warning : ''}]`
        : isTwil ? ' [twil-gp104]' : '';
      const vramNote = preLaunchVram
        ? ` [freeVRAM=${preLaunchVram.freeMib}/${preLaunchVram.totalMib || '?'}MiB cc=${preLaunchVram.computeCap ?? '?'}${inklingInfo.isInkling2Mini ? ` profile=a21 core=${gpuCoreCount}/12 ub=${ubatch} cache=${moeCacheMib === -1 ? 'borrow' : moeCacheMib + 'MiB'} kv=${kvType} opOffload=${opOffload ? 1 : 0} est=${estCudaMib}MiB` : ''}]`
        : '';
      fs.appendFileSync(logPath, `\n==== start gen=${gen} attempt=${attempt} ${new Date().toISOString()}${kernelNote}${vramNote} ====\n${serverPath} ${args.join(' ')}\n`);

      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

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
        try { fs.appendFileSync(logPath, text); } catch { /* */ }
        let merged = (isErr ? stderrBuf : stdoutBuf) + text;
        const parts = merged.split(/\r?\n/);
        const tail = parts.pop() || '';
        if (isErr) stderrBuf = tail;
        else stdoutBuf = tail;
        for (const line of parts) parseServerLine(line, gen, runtime);
      };
      child.on('error', (err) => {
        if (state.child === child) state.child = null;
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
          fs.appendFileSync(path.join(DATA, 'server.exit'), `${code} ${signal || ''} gen=${gen} ${new Date().toISOString()}\n`);
        } catch { /* */ }
        if (state.child === child) state.child = null;
        if (!intentionalStop && !canFallbackBorrowOnly && gen === state.loadGen && state.phase !== 'ready') {
          state.lastError = `llama-server exited early code=${code}`;
          state.starting = false;
          emit({ loadGen: gen, phase: 'error', message: state.lastError, error: state.lastError, ready: false });
        }
      });

      emit({
        loadGen: gen,
        phase: 'loading_weights',
        percent: 15,
        message: attempt > 1
          ? `Retrying with ${gpuCoreCount}/12 core MoE layers on GPU (cache=${moeCacheMib === -1 ? 'borrow' : moeCacheMib + 'MiB'})…`
          : 'Process started; loading weights…',
        pid: child.pid,
      });

      let healthyProbe = null;
      let retryBorrowFallback = false;
      const deadline = Date.now() + 300000;
      while (Date.now() < deadline) {
        if (gen !== state.loadGen) {
          intentionalStop = true;
          try { child.kill(); } catch { /* */ }
          await killPid(child.pid);
          return { cancelled: true, loadGen: gen };
        }
        if (child.exitCode != null) {
          if (canFallbackBorrowOnly) {
            // Older llama-server binaries reject --moe-cache-mib -1; fall back to 256 MiB + borrowed scratch.
            retryBorrowFallback = true;
            moeCacheMib = 256;
            try {
              fs.appendFileSync(logPath, '[a21-fallback] binary exited early with --moe-cache-mib -1; retrying with --moe-cache-mib 256\n');
            } catch { /* */ }
            break;
          }
          throw new Error(`llama-server exited early code=${child.exitCode}; see data/server.log`);
        }
        const p = await probe(state.port);
        if (p.ok) {
          healthyProbe = p;
          break;
        }
        emit({ loadGen: gen, phase: state.phase === 'warming' ? 'warming' : 'loading_weights', message: state.message || 'Waiting for health…' });
        await sleep(500);
      }
      if (retryBorrowFallback) {
        continue;
      }
      if (!healthyProbe) {
        intentionalStop = true;
        try { child.kill(); } catch { /* */ }
        await killPid(child.pid);
        throw new Error('llama-server health timeout');
      }
      if (gen !== state.loadGen) {
        intentionalStop = true;
        try { child.kill(); } catch { /* */ }
        await killPid(child.pid);
        if (state.child === child) state.child = null;
        return { cancelled: true, loadGen: gen };
      }

      if (isTwil) {
        // llama-server's async common_log thread on Windows can flush model-load/offload lines
        // slightly after /health first returns 200; wait up to 1.5s for pipe flush.
        const drainDeadline = Date.now() + 1500;
        while ((!runtime.totalLayers || !runtime.cudaModelMib) && Date.now() < drainDeadline) {
          if (stdoutBuf.trim()) { parseServerLine(stdoutBuf, gen, runtime); stdoutBuf = ''; }
          if (stderrBuf.trim()) { parseServerLine(stderrBuf, gen, runtime); stderrBuf = ''; }
          if (runtime.totalLayers && runtime.cudaModelMib) break;
          await sleep(50);
        }
      }
      if (stdoutBuf.trim()) {
        parseServerLine(stdoutBuf, gen, runtime);
        stdoutBuf = '';
      }
      if (stderrBuf.trim()) {
        parseServerLine(stderrBuf, gen, runtime);
        stderrBuf = '';
      }

      const health = evaluateRuntimeHealth(runtime, {
        isInkling: inklingInfo.isInkling,
        isInkling2Mini: inklingInfo.isInkling2Mini,
        gpuCoreCount,
        customMoeOt: false,
      });

      const twilError = isTwil && twil.offloadError(runtime);
      if (twilError) {
        intentionalStop = true;
        await stopOwned();
        if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
        throw new Error(twilError);
      }
      const canShrinkCore = !lockA21Profile && health.recommendedGpuCoreCount != null && health.recommendedGpuCoreCount < gpuCoreCount;
      const nextUbatch = (!lockA21Profile && !canShrinkCore && health.vramOverflowMib > 0 && opOffload && ubatch > 512)
        ? (ubatch >= 2048 ? 1024 : 512)
        : null;
      const nextCacheMib = (!lockA21Profile && !canShrinkCore && nextUbatch == null && moeCacheMib > 512 && health.vramOverflowMib > 0)
        ? Math.max(256, Math.floor((moeCacheMib - health.vramOverflowMib) / 64) * 64)
        : null;
      const canShrinkCache = nextCacheMib != null && nextCacheMib < moeCacheMib;

      if (attempt < maxAttempts && (canShrinkCore || nextUbatch != null || canShrinkCache)) {
        const nextCore = canShrinkCore ? health.recommendedGpuCoreCount : gpuCoreCount;
        const adjustDesc = canShrinkCore
          ? `${nextCore}/12 core MoE layers on GPU`
          : (nextUbatch != null ? `-ub ${nextUbatch}` : `MoE cache ${nextCacheMib} MiB`);
        const note = `[vram-guard] CUDA0 allocated ${Math.round(health.totalCudaMib)} MiB > ${Math.round(health.freeMib)} MiB free VRAM; restarting with ${adjustDesc} to prevent WDDM PCIe thrashing.\n`;
        try { fs.appendFileSync(logPath, note); } catch { /* */ }
        emit({
          loadGen: gen,
          phase: 'starting',
          percent: 12,
          message: `VRAM tight (${Math.round(health.totalCudaMib)}/${Math.round(health.freeMib)} MiB) — retrying with ${adjustDesc}…`,
        });
        intentionalStop = true;
        try { child.kill(); } catch { /* */ }
        await killPid(child.pid);
        if (state.child === child) state.child = null;
        for (let i = 0; i < 30; i++) {
          if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
          const pr = await probe(state.port);
          if (!pr.ok) break;
          await sleep(250);
        }
        gpuCoreCount = nextCore;
        if (nextUbatch != null) ubatch = nextUbatch;
        if (canShrinkCache) moeCacheMib = nextCacheMib;
        continue;
      }

      if (health.warning) {
        runtime.warning = health.warning;
        if (inklingInfo.isInkling) {
          const updatedKernel = {
            ...inklingKernel,
            accelerated: !health.cpuFallback,
            warning: inklingKernel.warning ? `${inklingKernel.warning}; ${health.warning}` : health.warning,
          };
          state.inklingKernel = updatedKernel;
        }
        try { fs.appendFileSync(logPath, `[runtime-warning] ${health.warning}\n`); } catch { /* */ }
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
        inklingKernel: state.inklingKernel,
        runtime,
      });
      return { started: true, loadGen: gen, pid: child.pid, port: state.port, props: healthyProbe.props, args, runtime };
    }
    throw new Error('llama-server failed to start');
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
 * Stop only the llama-server bound to `port` (owned child or adopted), and cancel
 * any in-flight model load so it cannot spawn after all UI tabs have closed.
 * Does not kill unrelated llama-server / bench processes on other ports.
 */
async function stopServedPort(port) {
  const target = Number(port) || state.port || 8081;
  // Cancel any in-flight selectModel before awaiting process discovery so a load
  // cannot spawn or retry after unload begins.
  const stopGen = ++state.loadGen;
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
    const [listeningPids, pr] = await Promise.all([findListeningPidsOnPort(target), probe(target)]);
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
  for (const s of matched) {
    const pid = s.ProcessId;
    if (!pid || seen.has(pid)) continue;
    seen.add(pid);
    if (ownedChild && ownedChild.pid === pid) {
      try { ownedChild.kill(); } catch { /* */ }
    }
    await killPid(pid);
    killed.push(pid);
  }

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
  for (let i = 0; i < 40; i++) {
    if (state.loadGen !== stopGen) {
      return { port: target, killed, cancelled: true };
    }
    const pr = await probe(target);
    if (!pr.ok && !isLlamaProbe(pr)) {
      stillUp = false;
      break;
    }
    stillUp = true;
    if (i === 4 && isLlamaProbe(pr)) {
      const extraPids = await findListeningPidsOnPort(target);
      for (const pid of extraPids) {
        if (!pid || seen.has(pid)) continue;
        seen.add(pid);
        await killPid(pid);
        killed.push(pid);
      }
    }
    await sleep(250);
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
    inklingKernel: state.inklingKernel,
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
  detectInklingModel,
  resolveServerBinary,
  inspectInklingKernelState,
  isAcceleratedInklingProcess,
  INKLING2_MINI_A21_GPU_CORES,
  buildInkling2MiniMoeOt,
  findInkling2DsparkDraft,
  isPascalOrOlderGpu,
  chooseInkling2MiniGpuPlan,
  discoverCudaBinDirs,
  buildChildEnv,
  queryNvidiaFreeVramMib,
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
  subscribe,
  emit,
};
