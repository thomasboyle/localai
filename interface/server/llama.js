'use strict';
const { spawn, execFile } = require('child_process');
const http = require('http');
const fs = require('fs');
const path = require('path');
const { DATA, REPO_ROOT, KERNELS_DIR } = require('./paths');
const { readGgufMeta } = require('./ggufMeta');

const state = {
  child: null,
  adopted: false,
  modelPath: null,
  mmprojPath: null,
  serverPath: null,
  inklingKernel: null,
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
  if (/(?:^|\s)--no-cuda-graph(?:\s|$)/i.test(cmd)) return false;
  return true;
}

async function adoptIfMatching(settings, modelPath) {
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

    const effectiveModel = model || modelPath;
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
    if (detectInklingModel(effectiveModel).isInkling) {
      return null;
    }
    if (!modelPath || (propsPath && samePath(propsPath, modelPath))) {
      state.adopted = true;
      state.child = null;
      state.port = settings.llama_port;
      state.modelPath = effectiveModel;
      state.serverPath = settings.llama_server_path;
      state.inklingKernel = { active: false, accelerated: false };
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
function buildArgs(settings, modelPath, mmprojPath, inklingInfo) {
  const ctx = Number(settings.context_size) || 32768;
  const info = inklingInfo || detectInklingModel(modelPath);
  const isInkling = Boolean(info.isInkling);
  const isInkling2Mini = Boolean(info.isInkling2Mini);
  const autoNgl = isGpuLayersAuto(settings.gpu_layers) && !isInkling;
  const nglArg = isInkling ? '99' : (autoNgl ? 'auto' : String(settings.gpu_layers));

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
  // Inkling 2 always uses GPU flash attention + fused CUDA kernels regardless of settings toggle.
  if (isInkling || settings.flash_attn) args.push('-fa', 'on');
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
  if (isInkling) {
    // Strip any flags that could disable GPU execution, CUDA graphs, or override Inkling 2 tuning.
    extrasRaw = stripExtrasFlags(extrasRaw, ['-dev', '--device', '--no-cuda-graph']);
  }
  if (isInkling2Mini) {
    extrasRaw = stripExtrasFlags(extrasRaw, ['-fit', '--fit', '-fitt', '--fit-target', '-fitc', '--fit-ctx', '-ub', '--ubatch-size', '-tb', '--threads-batch', '-ot', '--override-tensor', '-lm', '--load-mode', '--no-op-offload', '--spec-type', '--spec-ngram-simple-size-n', '--spec-ngram-simple-size-m', '-ctk', '--cache-type-k', '-ctv', '--cache-type-v']);
    const moeOt = (settings.inkling_moe_ot && String(settings.inkling_moe_ot).trim()) ||
      'blk\\.([0-5]|1[5-9]|2[0-3])\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU';
    extrasRaw.push(
      '-fit', 'off',
      '--no-op-offload',
      '--load-mode', 'none',
      '-tb', '16',
      '-ub', '512',
      '-ctk', 'q4_0',
      '-ctv', 'q4_0',
      '-ot', moeOt,
      // size_m must be >= size_n or ngram-simple never emits a draft. 48-token
      // verifies stall a ~15 t/s model for several seconds on a miss.
      '--spec-type', 'ngram-simple',
      '--spec-ngram-simple-size-n', '4',
      '--spec-ngram-simple-size-m', '4'
    );
  } else if (isInkling) {
    // Non-Mini Inkling 2 variant: keep all layers on GPU with fused CUDA kernels.
    extrasRaw = stripExtrasFlags(extrasRaw, ['-cmoe', '--cpu-moe', '-ncmoe', '--n-cpu-moe']);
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

    const inklingInfo = detectInklingModel(modelPath);
    const { serverPath, inklingKernel } = resolveServerBinary(settings, inklingInfo);
    state.serverPath = serverPath;
    state.inklingKernel = inklingKernel;

    // Adopt if already serving this model (for Inkling models, only adopt if the running
    // process is verified to be the accelerated Inkling 2 CUDA binary with GPU offload).
    emit({ loadGen: gen, phase: 'starting', percent: 5, message: 'Checking for running llama-serverÃ¢â‚¬Â¦' });
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    const servers = await findRunningServers();
    for (const s of servers) {
      const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
      const model = parseModelFromCmd(s.CommandLine);
      if (model && samePath(model, modelPath)) {
        if (inklingInfo.isInkling && !isAcceleratedInklingProcess(s, serverPath)) {
          continue;
        }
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
    if (portProbe.ok && !inklingInfo.isInkling) {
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
        : 'Starting llama-serverÃ¢â‚¬Â¦',
      inklingKernel,
    });
    const args = buildArgs(settings, modelPath, mmprojPath, inklingInfo);
    const binDir = path.dirname(serverPath);
    fs.mkdirSync(DATA, { recursive: true });
    const logPath = state.logPath;
    const kernelNote = inklingInfo.isInkling
      ? ` [inkling2-cuda-kernel${inklingKernel.warning ? ' WARNING: ' + inklingKernel.warning : ''}]`
      : '';
    fs.appendFileSync(logPath, `\n==== start gen=${gen} ${new Date().toISOString()}${kernelNote} ====\n${serverPath} ${args.join(' ')}\n`);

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
    if (inklingInfo.isInkling) {
      // Guarantee fused Inkling 2 CUDA kernels and Pascal CUDA graphs are never disabled by parent env.
      childEnv.GGML_CUDA_DISABLE_FUSION = '0';
      childEnv.GGML_CUDA_DISABLE_GRAPHS = '0';
    }
    if (pathExtra) {
      childEnv.PATH = pathExtra + (process.platform === 'win32' ? ';' : ':') + (childEnv.PATH || '');
    }
    childEnv.PATH = binDir + (process.platform === 'win32' ? ';' : ':') + (childEnv.PATH || '');

    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    const child = spawn(serverPath, args, {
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
    child.on('error', (err) => {
      if (state.child === child) state.child = null;
      if (gen === state.loadGen && state.phase !== 'ready') {
        state.lastError = String(err.message || err);
        state.starting = false;
        emit({ loadGen: gen, phase: 'error', message: state.lastError, error: state.lastError, ready: false });
      }
    });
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
    serverPath: state.serverPath,
    inklingKernel: state.inklingKernel,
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
  detectInklingModel,
  resolveServerBinary,
  inspectInklingKernelState,
  isAcceleratedInklingProcess,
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
