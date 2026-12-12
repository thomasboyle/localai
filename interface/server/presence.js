'use strict';
/**
 * Tracks UI tab presence. When the last client disconnects, waits
 * unload_grace_ms then asks llama to stop only the served port's process.
 */
const clients = new Map(); // id -> { res?, connectedAt, lastSeen }
let unloadTimer = null;
let lastZeroAt = null;
let hooks = {
  getSettings: () => ({ unload_on_tab_close: true, unload_grace_ms: 8000, llama_port: 8081 }),
  unloadServer: async () => {},
};

function configure(h) {
  hooks = { ...hooks, ...h };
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
    graceMs: Number(hooks.getSettings().unload_grace_ms) || 8000,
  };
}

function cancelUnload(reason) {
  if (unloadTimer) {
    clearTimeout(unloadTimer);
    unloadTimer = null;
    console.log('[presence] unload cancelled:', reason);
  }
}

function scheduleUnload(reason) {
  const s = hooks.getSettings();
  if (!s.unload_on_tab_close) return;
  const grace = Math.max(0, Number(s.unload_grace_ms) || 8000);
  cancelUnload('reschedule');
  lastZeroAt = Date.now();
  console.log(`[presence] zero clients (${reason}); unload in ${grace}ms`);
  unloadTimer = setTimeout(async () => {
    unloadTimer = null;
    if (clients.size > 0) return;
    const port = s.llama_port || 8081;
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
  if (!id) id = `anon-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  const prev = clients.get(id);
  if (prev && prev.res && prev.res !== res) {
    try { prev.res.end(); } catch { /* */ }
  }
  clients.set(id, { res, connectedAt: Date.now(), lastSeen: Date.now() });
  cancelUnload(`connect ${id}`);
  return id;
}

function touch(id) {
  const c = clients.get(id);
  if (c) c.lastSeen = Date.now();
}

function disconnect(id, reason) {
  if (!id) return;
  const c = clients.get(id);
  if (!c) return;
  clients.delete(id);
  if (c.res) {
    try { c.res.end(); } catch { /* */ }
  }
  console.log(`[presence] disconnect ${id} (${reason}); remaining=${clients.size}`);
  if (clients.size === 0) scheduleUnload(reason || 'disconnect');
}

module.exports = {
  configure,
  connect,
  disconnect,
  touch,
  clientCount,
  snapshot,
  cancelUnload,
};
