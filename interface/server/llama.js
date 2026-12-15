'use strict';
const { spawn, execFile } = require('child_process');
const http = require('http');
const fs = require('fs');
const path = require('path');
const { DATA } = require('./paths');
const { readGgufMeta } = require('./ggufMeta');
const twil = require('./twil');
const inkling2 = require('./inkling2');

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

async function adoptIfMatching(settings, modelPath) {
  if (twil.matches(modelPath) || inkling2.matches(null, modelPath)) return null;

  const servers = await findRunningServers();
  for (const s of servers) {
    const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
    const model = parseModelFromCmd(s.CommandLine);
    const probeResult = await probe(port);
    if (!probeResult.ok) continue;
    const sameModel = !modelPath || (model && samePath(model, modelPath));
    if (!sameModel && modelPath) continue;

    const effectiveModel = model || modelPath || probeResult.props?.model_path;
    if (
      twil.matches(effectiveModel) || twil.matches(probeResult.props?.model_path) ||
      inkling2.matches(null, effectiveModel) || inkling2.matches(null, probeResult.props?.model_path)
    ) continue;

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
  const p = await probe(settings.llama_port);
  if (p.ok) {
    const propsPath = p.props && (p.props.model_path || p.props.model_alias);
    const effectiveModel = modelPath || propsPath || state.modelPath;
    if (twil.matches(effectiveModel) || inkling2.matches(null, effectiveModel)) {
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
 */
function buildChildEnv(baseEnv, binDir, {
  isTwil = false,
  isInkling2 = false,
  twilMmvq,
  twilBatchDecode,
  twilAmbr,
  platform = process.platform,
  cudaDirs = null,
} = {}) {
  const childEnv = { ...(baseEnv || {}) };
  if (isTwil) twil.configureEnv(childEnv, twilMmvq, { batchDecode: twilBatchDecode, ambrLevel: twilAmbr });
  else if (isInkling2) inkling2.configureEnv(childEnv);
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

function createRuntimeState(preLaunchVram = null) {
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
    moeCacheMib: 0,
    totalCudaMib: 0,
    freeVramMib: preLaunchVram?.freeMib || null,
    cudaGraphsDisabled: false,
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
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib + (runtime.moeCacheMib || 0);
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
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib + (runtime.moeCacheMib || 0);
    return;
  }

  m = s.match(/\bCUDA0\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cudaComputeMib = Math.max(runtime.cudaComputeMib, Number(m[1]));
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib + (runtime.moeCacheMib || 0);
    return;
  }

  m = s.match(/\bCUDA0\s+(?:output|layer input|h_nextn)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
  if (m) {
    runtime.cudaOtherMib += Number(m[1]);
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib + (runtime.moeCacheMib || 0);
    return;
  }

  m = s.match(/MoE\s+cache[^=\r\n]*=\s*([\d.]+)\s*MiB/i) || s.match(/moe_cache[^\r\n]*?([\d.]+)\s*MiB/i);
  if (m) {
    runtime.moeCacheMib = Math.max(runtime.moeCacheMib || 0, Number(m[1]));
    runtime.totalCudaMib = runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib + runtime.moeCacheMib;
    return;
  }

  if (/disabling\s+CUDA\s+graphs/i.test(s)) {
    runtime.cudaGraphsDisabled = true;
  }
}

function evaluateRuntimeHealth(runtime) {
  const totalCudaMib = runtime
    ? (runtime.cudaModelMib + runtime.cudaKvMib + runtime.cudaComputeMib + runtime.cudaOtherMib + (runtime.moeCacheMib || 0))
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

  let warning = null;
  if (cpuFallback) {
    warning = 'GPU offload failed (0 layers on CUDA — running on CPU). Verify ggml-cuda.dll and CUDA toolkit DLLs in data/server.log.';
  } else if (vramOverflowMib > 0) {
    warning = `VRAM overflow: CUDA0 allocated ${Math.round(totalCudaMib)} MiB vs ${Math.round(freeMib)} MiB free VRAM (Windows WDDM spills over PCIe, collapsing prefill/decode). Reduce context_size or GPU layers.`;
  }

  return {
    cpuFallback,
    totalCudaMib,
    freeMib,
    vramOverflowMib,
    warning,
  };
}

/**
 * Auto GPU offload policy:
 * - Default gpu_layers=auto → pass -ngl auto and keep -fit on so llama.cpp packs
 *   dense tensors first, then WHOLE MoE expert layers into remaining VRAM.
 * - Manual numeric gpu_layers: pass -ngl N and turn fit off (fit aborts when ngl is set).
 */
function buildArgs(settings, modelPath, mmprojPath, opts = null) {
  const isTwil = twil.matches(modelPath);
  const ctx = isTwil ? twil.effectiveContextSize(settings) : (Number(settings.context_size) || 32768);
  const autoNgl = isGpuLayersAuto(settings.gpu_layers);
  const nglArg = autoNgl ? 'auto' : String(settings.gpu_layers);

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
  if (isTwil || settings.flash_attn) args.push('-fa', 'on');
  if (isTwil) {
    if (settings.reasoning) args.push('--reasoning', String(settings.reasoning));
    if (mmprojPath) args.push('--mmproj', mmprojPath);
    else args.push('--cache-reuse', '256');
    return args.concat(twil.launchArgs(settings));
  }

  let ggufInfo = opts && opts.meta !== undefined ? opts.meta : null;
  if (!ggufInfo) {
    try {
      ggufInfo = readGgufMeta(modelPath);
    } catch (e) { /* unreadable header */ }
  }

  if (inkling2.matches(ggufInfo, modelPath)) {
    let layout = (opts && opts.layout) || (ggufInfo && ggufInfo.tensorLayout) || null;
    if (!layout) {
      try {
        const fullMeta = readGgufMeta(modelPath, 64 * 1024 * 1024, { includeTensorLayout: true });
        if (fullMeta && fullMeta.tensorLayout) layout = fullMeta.tensorLayout;
      } catch (e) { /* use calibrated default layout */ }
    }
    const dsparkPath = opts && opts.dsparkPath !== undefined ? opts.dsparkPath : inkling2.findDsparkDraft(modelPath);
    const specMode = opts && opts.specMode !== undefined ? opts.specMode : settings.inkling2_spec_mode;
    const plan = (opts && opts.plan) || inkling2.chooseGpuPlan({
      freeVramMib: opts && opts.freeVramMib != null ? opts.freeVramMib : null,
      totalVramMib: opts && opts.totalVramMib != null ? opts.totalVramMib : null,
      ctx: Number(settings.context_size) || 8192,
      layout,
      dsparkPath,
      specMode,
      mode: opts && opts.mode ? opts.mode : 'dyn12',
    });
    return inkling2.launchArgs({
      modelPath,
      mmprojPath,
      settings,
      port: settings.llama_port,
      host: '127.0.0.1',
      plan,
      dsparkPath,
      specMode,
    });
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
  if (autoNgl) {
    // Auto mode: let fit pack whole MoE experts into VRAM.
    extrasRaw = stripExtrasFlags(extrasRaw, ['-cmoe', '--cpu-moe', '-ncmoe', '--n-cpu-moe'], { dropCpuExpsOt: true });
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
  //   inside an 8K context on hybrid/recurrent/SWA models.
  // - --cache-reuse 256: reuse surviving KV chunks via KV shifting after mid-prompt edits
  //   (e.g., stripped <think> blocks or compaction) on shiftable non-multimodal models.
  if (!extrasHasFlag(extras, ['-cms', '--checkpoint-min-step'])) {
    extras.push('--checkpoint-min-step', '512');
  }
  if (!mmprojPath && !extrasHasFlag(extras, ['--cache-reuse'])) {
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
    let ggufMeta = null;
    if (!isTwil) {
      try {
        ggufMeta = readGgufMeta(modelPath);
      } catch { /* unreadable header */ }
    }
    const isInkling2 = !isTwil && inkling2.matches(ggufMeta, modelPath);
    const skipBlindAdopt = isTwil || isInkling2;
    const serverPath = settings.llama_server_path;
    state.serverPath = serverPath;

    // Adopt if already serving this model (skipped for TwIL and Inkling 2 Mini so we never adopt a stale/wrong-flag server).
    emit({ loadGen: gen, phase: 'starting', percent: 5, message: 'Checking for running llama-server…' });
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    const servers = await findRunningServers();
    if (requireIdle && servers.length) throw new Error('Close running llama-server processes before tuning TwIL.');
    for (const s of servers) {
      const port = parsePortFromCmd(s.CommandLine) || settings.llama_port;
      const model = parseModelFromCmd(s.CommandLine);
      if (!skipBlindAdopt && model && samePath(model, modelPath)) {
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
            message: `Adopted pid ${s.ProcessId} on :${port}`,
            adopted: true,
            ready: true,
            props: pr.props,
          });
          return { adopted: true, loadGen: gen, port, pid: s.ProcessId };
        }
      }
    }

    // Also adopt via /props on configured port
    const portProbe = await probe(settings.llama_port);
    if (requireIdle && portProbe.status != null) throw new Error(`Tuning port ${settings.llama_port} is in use.`);
    if (portProbe.ok && !skipBlindAdopt) {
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

    // Different model (or unverified TwIL / Inkling 2 Mini server) → stop whatever holds the port, then start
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
      message: isTwil ? 'Starting TwIL GP104 CUDA engine…' : 'Starting llama-server…',
    });
    const binDir = path.dirname(serverPath);
    fs.mkdirSync(DATA, { recursive: true });
    const logPath = state.logPath;
    const preLaunchVram = await queryNvidiaFreeVramMib();
    if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };

    let inkling2Opts = null;
    if (isInkling2) {
      let layout = ggufMeta && ggufMeta.tensorLayout ? ggufMeta.tensorLayout : null;
      if (!layout) {
        try {
          const fullMeta = readGgufMeta(modelPath, 64 * 1024 * 1024, { includeTensorLayout: true });
          if (fullMeta) {
            ggufMeta = fullMeta;
            layout = fullMeta.tensorLayout || null;
          }
        } catch { /* use calibrated default layout */ }
      }
      const dsparkPath = inkling2.findDsparkDraft(modelPath);
      const specMode = settings.inkling2_spec_mode || 'ngram';
      const plan = inkling2.chooseGpuPlan({
        freeVramMib: preLaunchVram ? preLaunchVram.freeMib : null,
        totalVramMib: preLaunchVram ? preLaunchVram.totalMib : null,
        ctx: Number(settings.context_size) || 8192,
        layout,
        dsparkPath,
        specMode,
      });
      inkling2Opts = {
        meta: ggufMeta,
        layout,
        dsparkPath,
        specMode,
        plan,
        freeVramMib: preLaunchVram ? preLaunchVram.freeMib : null,
        totalVramMib: preLaunchVram ? preLaunchVram.totalMib : null,
      };
    }

    const childEnv = buildChildEnv(process.env, binDir, {
      isTwil,
      isInkling2,
      twilMmvq: settings.twil_mmvq,
      twilBatchDecode: settings.twil_batch_decode,
      twilAmbr: settings.twil_ambr,
    });

    const args = buildArgs(settings, modelPath, mmprojPath, inkling2Opts);
    const runtime = createRuntimeState(preLaunchVram);
    if (isTwil) {
      runtime.engine = 'twil-gp104';
      runtime.twilMmvq = Number(childEnv.GGML_CUDA_TWIL_MMVQ);
    } else if (isInkling2 && inkling2Opts) {
      runtime.engine = 'inkling2-lossless';
      runtime.mode = inkling2Opts.plan.mode;
      runtime.kvType = inkling2Opts.plan.kvType;
      runtime.coreN = inkling2Opts.plan.coreN;
      runtime.moeCachePlanMib = inkling2Opts.plan.moeCacheMib;
      runtime.estSlotsPerBank = inkling2Opts.plan.estSlotsPerBank;
      runtime.opOffload = inkling2Opts.plan.opOffload;
      runtime.specMode = inkling2Opts.plan.specMode;
      runtime.estCudaMib = inkling2Opts.plan.estCudaMib;
    }
    state.runtime = runtime;

    const inklingPlanTag = isInkling2 && inkling2Opts
      ? (inkling2Opts.plan.mode === 'dyn12'
        ? `dyn12 cache=${inkling2Opts.plan.moeCacheMib}M+brw`
        : `core${inkling2Opts.plan.coreN}`)
      : '';
    const engineNote = isTwil
      ? ' [twil-gp104]'
      : (isInkling2 && inkling2Opts
        ? ` [inkling2-lossless ${inklingPlanTag} F16-KV ${inkling2Opts.plan.opOffload ? 'op-offload' : 'no-op-offload'} spec=${inkling2Opts.plan.specMode}]`
        : '');
    const vramNote = preLaunchVram
      ? ` [freeVRAM=${preLaunchVram.freeMib}/${preLaunchVram.totalMib || '?'}MiB cc=${preLaunchVram.computeCap ?? '?'}]`
      : '';
    fs.appendFileSync(logPath, `\n==== start gen=${gen} ${new Date().toISOString()}${engineNote}${vramNote} ====\n${serverPath} ${args.join(' ')}\n`);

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
    while (Date.now() < deadline) {
      if (gen !== state.loadGen) {
        intentionalStop = true;
        try { child.kill(); } catch { /* */ }
        await killPid(child.pid);
        return { cancelled: true, loadGen: gen };
      }
      if (child.exitCode != null) {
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

    const health = evaluateRuntimeHealth(runtime);

    const twilError = isTwil && twil.offloadError(runtime);
    if (twilError) {
      intentionalStop = true;
      await stopOwned();
      if (gen !== state.loadGen) return { cancelled: true, loadGen: gen };
      throw new Error(twilError);
    }

    if (health.warning) {
      runtime.warning = health.warning;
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
