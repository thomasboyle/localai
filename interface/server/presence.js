'use strict';
/**
 * Tracks UI tab presence. When the last client disconnects, waits
 * unload_grace_ms then asks llama to stop only the served port's process.
 */
const clients = new Map(); // id -> { res?, connectedAt, lastSeen }
const recentlyLeft = new Map(); // id -> timestamp (prevents late SSE/cancel after leave)
const LEFT_TTL_MS = 15000;
let unloadTimer = null;
let lastZeroAt = null;
let hooks = {
  getSettings: () => ({ unload_on_tab_close: true, unload_grace_ms: 8000, llama_port: 8081 }),
  unloadServer: async () => {},
};

function configure(h) {
  hooks = { ...hooks, ...h };
}

function graceMsFrom(s) {
  const raw = Number(s && s.unload_grace_ms);
  return Number.isFinite(raw) ? Math.max(0, raw) : 8000;
}

function pruneRecentlyLeft(now = Date.now()) {
  for (const [id, ts] of recentlyLeft) {
    if (now - ts > LEFT_TTL_MS) recentlyLeft.delete(id);
  }
}

function hasRecentlyLeft(id, now = Date.now()) {
  if (!id) return false;
  pruneRecentlyLeft(now);
  return recentlyLeft.has(id);
}

function clientCount() {
  return clients.size;
}

function snapshot() {
  return {
    clients: clients.size,
    ids: [...clients.keys()],
    unloadScheduled: Boolean(unloadTimer),
    lastZeroAt,
    graceMs: graceMsFrom(hooks.getSettings()),
  };
}

function clearUnloadTimer(reason) {
  if (unloadTimer) {
    clearTimeout(unloadTimer);
    unloadTimer = null;
    if (reason) console.log('[presence] unload cancelled:', reason);
  }
}

function cancelUnload(reason, opts = {}) {
  const { id = null, allowWhenZero = false } = opts || {};
  if (id && hasRecentlyLeft(id)) return;
  // When no live clients are connected, extend a pending unload instead of
  // disarming it permanently so a tab that closes before SSE connects still unloads.
  if (clients.size === 0 && !allowWhenZero) {
    if (unloadTimer) scheduleUnload(reason || 'extend');
    return;
  }
  clearUnloadTimer(reason);
}

function scheduleUnload(reason) {
  const s = hooks.getSettings();
  if (!s.unload_on_tab_close) return;
  const grace = graceMsFrom(s);
  clearUnloadTimer();
  lastZeroAt = Date.now();
  console.log(`[presence] zero clients (${reason}); unload in ${grace}ms`);
  unloadTimer = setTimeout(async () => {
    unloadTimer = null;
    if (clients.size > 0) return;
    const latest = hooks.getSettings();
    if (!latest.unload_on_tab_close) return;
    const port = latest.llama_port || 8081;
    console.log(`[presence] grace elapsed; unloading llama-server on :${port}`);
    try {
      const result = await hooks.unloadServer(port);
      console.log('[presence] unload result', result);
    } catch (e) {
      console.log('[presence] unload error', e.message || e);
    }
  }, grace);
}

function connect(id, res) {
  if (id && hasRecentlyLeft(id)) {
    return null;
  }
  if (!id) id = `anon-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  const prev = clients.get(id);
  const now = Date.now();
  clients.set(id, { res, connectedAt: now, lastSeen: now });
  if (prev && prev.res && prev.res !== res) {
    try { prev.res.end(); } catch { /* */ }
  }
  clearUnloadTimer(`connect ${id}`);
  return id;
}

function touch(id) {
  const c = clients.get(id);
  if (c) c.lastSeen = Date.now();
}

function disconnect(id, reason, expectedRes = null) {
  pruneRecentlyLeft();
  const isBeaconLeave = reason === 'beacon-leave';
  if (id && isBeaconLeave) {
    recentlyLeft.set(id, Date.now());
  }
  const c = id ? clients.get(id) : null;
  if (!c) {
    // Tab may have closed before its SSE stream registered or while reconnecting.
    if (isBeaconLeave && clients.size === 0 && !unloadTimer) {
      scheduleUnload(reason);
    }
    return;
  }
  if (expectedRes && c.res && c.res !== expectedRes) {
    return;
  }
  clients.delete(id);
  if (c.res && c.res !== expectedRes) {
    try { c.res.end(); } catch { /* */ }
  }
  console.log(`[presence] disconnect ${id} (${reason}); remaining=${clients.size}`);
  if (clients.size === 0) scheduleUnload(reason || 'disconnect');
}

function reset() {
  clearUnloadTimer();
  for (const c of clients.values()) {
    if (c.res) {
      try { c.res.end(); } catch { /* */ }
    }
  }
  clients.clear();
  recentlyLeft.clear();
  lastZeroAt = null;
}

module.exports = {
  configure,
  connect,
  disconnect,
  touch,
  clientCount,
  snapshot,
  cancelUnload,
  scheduleUnload,
  reset,
};
