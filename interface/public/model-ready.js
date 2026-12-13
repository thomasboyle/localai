'use strict';
/**
 * Model load readiness gate for pre-sending messages while llama-server loads.
 *
 * Tracks whether the model is ready, actively loading, or idle/errored, and
 * lets chat turns await readiness (surviving model switches mid-load, failing
 * fast on load errors, and cancelling cleanly via AbortSignal).
 *
 * Safe for Node and browser (app.js) via UMD export.
 */
(function () {
const MODEL_LOADING_PHASES = new Set([
  'queued',
  'starting',
  'stopping_old',
  'loading_weights',
  'warming',
]);

function isLoadingPhase(phase) {
  return MODEL_LOADING_PHASES.has(phase);
}

function makeAbortError() {
  const err = new Error('Aborted');
  err.name = 'AbortError';
  return err;
}

class ModelReadyGate {
  constructor() {
    this.ready = false;
    this.loading = false;
    this.phase = 'idle';
    this.percent = null;
    this.message = '';
    this.error = '';
    this.loadToken = 0;
    this._waiters = new Set();
    this._listeners = new Set();
  }

  canSend() {
    return Boolean(this.ready || this.loading);
  }

  hasWaiters() {
    return this._waiters.size > 0;
  }

  subscribe(fn) {
    this._listeners.add(fn);
    return () => this._listeners.delete(fn);
  }

  _notify() {
    for (const fn of this._listeners) {
      try { fn(this); } catch { /* */ }
    }
  }

  _resolveWaiters() {
    if (!this._waiters.size) return;
    const waiters = [...this._waiters];
    this._waiters.clear();
    for (const w of waiters) w.resolve();
  }

  _rejectWaiters(err) {
    if (!this._waiters.size) return;
    const waiters = [...this._waiters];
    this._waiters.clear();
    for (const w of waiters) w.reject(err);
  }

  /**
   * Starts a new local model load. Existing waiters stay pending so switching
   * models mid-load seamlessly delivers the pre-sent message to the new model.
   */
  beginLoad({ message = '' } = {}) {
    this.loadToken += 1;
    this.ready = false;
    this.loading = true;
    this.phase = 'queued';
    this.percent = 0;
    this.message = message || '';
    this.error = '';
    this._notify();
    return this.loadToken;
  }

  onPhase(token, { phase, percent, message, error } = {}) {
    if (token != null && token !== this.loadToken) return false;
    const p = phase || 'idle';
    this.phase = p;
    if (percent !== undefined) {
      this.percent = percent == null ? null : Math.max(0, Math.min(100, Number(percent)));
    }
    if (message !== undefined) this.message = message || '';

    if (p === 'ready') {
      this.ready = true;
      this.loading = false;
      this.percent = 100;
      this.error = '';
      this._notify();
      this._resolveWaiters();
      return true;
    }

    if (p === 'error') {
      const detail = error || message || 'Model failed to load';
      this.ready = false;
      this.loading = false;
      this.error = detail;
      this._notify();
      this._rejectWaiters(new Error(`Model failed to load: ${detail}`));
      return true;
    }

    if (p === 'cancelled') {
      this.ready = false;
      this.loading = false;
      this.error = '';
      this._notify();
      this._rejectWaiters(new Error('Model load cancelled'));
      return true;
    }

    if (isLoadingPhase(p)) {
      this.ready = false;
      this.loading = true;
      this.error = '';
      this._notify();
      return true;
    }

    this.ready = false;
    this.loading = false;
    this.error = error || '';
    this._notify();
    this._rejectWaiters(new Error(error || 'Model is not loaded'));
    return true;
  }

  /**
   * Reconciles a `/api/llama/status` poll with local state.
   * While a local `selectModelAuto` stream is in flight (`hasActiveLocalLoad`),
   * ignore server polls so an old server being stopped cannot falsely resolve
   * waiters before the newly chosen model finishes loading.
   */
  syncFromStatus(st, { hasActiveLocalLoad = false } = {}) {
    if (!st) return false;
    if (hasActiveLocalLoad && !this.ready) return false;

    const serverReady = Boolean(st.probe?.ok && (st.phase === 'ready' || !st.starting));
    if (serverReady) {
      const changed = !this.ready || this.loading || this.phase !== 'ready';
      this.ready = true;
      this.loading = false;
      this.phase = 'ready';
      this.percent = 100;
      this.error = '';
      if (changed) this._notify();
      this._resolveWaiters();
      return true;
    }

    const serverLoading = Boolean(st.starting || isLoadingPhase(st.phase));
    if (serverLoading) {
      const nextPhase = isLoadingPhase(st.phase) ? st.phase : 'loading_weights';
      const nextPercent = st.percent != null ? Math.max(0, Math.min(100, Number(st.percent))) : this.percent;
      const changed = this.ready || !this.loading || this.phase !== nextPhase || this.percent !== nextPercent;
      this.ready = false;
      this.loading = true;
      this.phase = nextPhase;
      this.percent = nextPercent;
      if (st.message) this.message = st.message;
      this.error = '';
      if (changed) this._notify();
      return true;
    }

    const nextPhase = st.phase === 'error' ? 'error' : 'idle';
    const detail = st.lastError || st.error || '';
    const changed = this.ready || this.loading || this.phase !== nextPhase || this.error !== detail;
    this.ready = false;
    this.loading = false;
    this.phase = nextPhase;
    this.error = detail;
    if (changed) this._notify();
    this._rejectWaiters(new Error(detail ? `Model failed to load: ${detail}` : 'Model is not loaded'));
    return true;
  }

  waitUntilReady(signal) {
    if (signal && signal.aborted) return Promise.reject(makeAbortError());
    if (this.ready) return Promise.resolve();
    if (!this.loading) {
      return Promise.reject(new Error(this.error ? `Model failed to load: ${this.error}` : 'Model is not loaded'));
    }
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        this._waiters.delete(waiter);
        if (signal) signal.removeEventListener('abort', onAbort);
      };
      const onAbort = () => {
        cleanup();
        reject(makeAbortError());
      };
      const waiter = {
        resolve: () => {
          cleanup();
          resolve();
        },
        reject: (err) => {
          cleanup();
          reject(err);
        },
      };
      this._waiters.add(waiter);
      if (signal) signal.addEventListener('abort', onAbort, { once: true });
    });
  }

  waitingLabel() {
    if (this.phase === 'stopping_old') return 'Stopping previous model…';
    if (this.phase === 'warming') return 'Warming up model…';
    if (this.percent != null && this.percent > 0 && this.percent < 100) {
      return `Waiting for model to load… ${Math.round(this.percent)}%`;
    }
    return 'Waiting for model to load…';
  }
}

const exported = { MODEL_LOADING_PHASES, isLoadingPhase, ModelReadyGate };

if (typeof module !== 'undefined' && module.exports) {
  module.exports = exported;
}
if (typeof window !== 'undefined') {
  window.ModelReady = exported;
}
})();
