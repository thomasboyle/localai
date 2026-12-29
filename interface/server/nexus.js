'use strict';
/**
 * Managed subprocess controller for the NEXUS Neural Engine (`python -m engine.runtime serve`).
 * Starts on demand when the user opens or queries the NEXUS section in the LocalAI UI,
 * links to the active llama-server Tiny Core when a model is loaded, and cleans up on shutdown.
 */
const { spawn } = require('child_process');
const http = require('http');

function httpJson(port, method, apiPath, body = null, timeoutMs = 60000) {
  return new Promise((resolve, reject) => {
    const payload = body != null ? Buffer.from(JSON.stringify(body), 'utf8') : null;
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port: Number(port),
        path: apiPath,
        method,
        headers: payload
          ? { 'Content-Type': 'application/json', 'Content-Length': String(payload.length) }
          : {},
        timeout: timeoutMs,
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const raw = Buffer.concat(chunks).toString('utf8');
          let parsed = null;
          try { parsed = JSON.parse(raw || '{}'); } catch { parsed = { raw }; }
          if (res.statusCode >= 400) {
            return reject(new Error((parsed && parsed.error) || `NEXUS HTTP ${res.statusCode}`));
          }
          resolve(parsed);
        });
      }
    );
    req.on('timeout', () => {
      req.destroy(new Error('NEXUS request timed out'));
    });
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

class NexusManager {
  constructor() {
    this.proc = null;
    this.port = 8091;
    this.running = false;
    this.tinyCoreUrl = '';
    this.workdir = '';
    this.pythonPath = '';
    this.error = null;
    this._startPromise = null;
  }

  async _waitHealthy(port, timeoutMs = 15000) {
    const deadline = Date.now() + timeoutMs;
    let lastErr = null;
    while (Date.now() < deadline) {
      if (!this.proc || this.proc.exitCode !== null) {
        throw new Error(this.error || 'NEXUS server exited before becoming healthy');
      }
      try {
        const h = await httpJson(port, 'GET', '/health', null, 1500);
        if (h && h.status === 'ok') return h;
      } catch (e) {
        lastErr = e;
      }
      await new Promise((r) => setTimeout(r, 120));
    }
    throw new Error(`NEXUS health check timed out: ${lastErr ? lastErr.message : 'no response'}`);
  }

  async ensureRunning({ pythonPath, workdir, repoRoot, port = 8091, tinyCoreUrl = '' }) {
    const wantUrl = String(tinyCoreUrl || '');
    const wantPort = Number(port || 8091);
    if (
      this.running &&
      this.proc &&
      this.proc.exitCode === null &&
      this.port === wantPort &&
      this.workdir === String(workdir) &&
      this.pythonPath === String(pythonPath) &&
      this.tinyCoreUrl === wantUrl
    ) {
      return { running: true, port: this.port, tinyCoreUrl: this.tinyCoreUrl };
    }
    if (this._startPromise) return this._startPromise;
    this._startPromise = this._startInner({
      pythonPath: String(pythonPath),
      workdir: String(workdir),
      repoRoot: String(repoRoot || workdir),
      port: wantPort,
      tinyCoreUrl: wantUrl,
    }).finally(() => {
      this._startPromise = null;
    });
    return this._startPromise;
  }

  async _startInner({ pythonPath, workdir, repoRoot, port, tinyCoreUrl }) {
    await this.stop();
    this.error = null;
    this.port = port;
    this.workdir = workdir;
    this.pythonPath = pythonPath;
    this.tinyCoreUrl = tinyCoreUrl;

    const args = ['-m', 'engine.runtime', 'serve', '--workspace', workdir, '--host', '127.0.0.1', '--port', String(port)];
    if (tinyCoreUrl) args.push('--url', tinyCoreUrl);

    const proc = spawn(pythonPath, args, {
      cwd: repoRoot,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
    });
    this.proc = proc;

    let stderrTail = '';
    proc.stderr.setEncoding('utf8');
    proc.stderr.on('data', (chunk) => {
      stderrTail = (stderrTail + String(chunk)).slice(-1000);
    });
    proc.on('error', (err) => {
      if (this.proc !== proc) return;
      this.running = false;
      this.error = String(err.message || err);
      this.proc = null;
    });
    proc.on('exit', (code) => {
      if (this.proc !== proc) return;
      this.running = false;
      if (code !== 0 && code !== null) {
        this.error = stderrTail.trim() || `NEXUS exited with code ${code}`;
      }
      this.proc = null;
    });

    await this._waitHealthy(port, 20000);
    this.running = true;
    return { running: true, port: this.port, tinyCoreUrl: this.tinyCoreUrl };
  }

  async request(method, apiPath, body = null, timeoutMs = 60000) {
    if (!this.running || !this.proc) throw new Error('NEXUS engine is not running');
    return httpJson(this.port, method, apiPath, body, timeoutMs);
  }

  async stop() {
    const p = this.proc;
    this.proc = null;
    this.running = false;
    if (!p || p.exitCode !== null) return;
    await new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(t);
        resolve();
      };
      p.once('exit', finish);
      const t = setTimeout(() => {
        if (process.platform === 'win32' && p.pid) {
          try {
            spawn('taskkill', ['/T', '/F', '/PID', String(p.pid)], { windowsHide: true, stdio: 'ignore' });
          } catch { /* */ }
        } else {
          try { p.kill('SIGKILL'); } catch { /* */ }
        }
        setTimeout(finish, 150);
      }, 1000);
      try { p.kill(); } catch { finish(); }
    });
  }
}

module.exports = { NexusManager };
