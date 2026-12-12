'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { CHATS_DIR, ensureDirs } = require('./paths');

function chatPath(id) {
  return path.join(CHATS_DIR, `${id}.json`);
}

/** In-memory metadata index — avoids readdir+parse of every chat on each list(). */
let index = null; // Map id -> meta
let sortedCache = null; // cached sorted array of meta values, invalidated on write/delete
let indexMtimeHint = 0;

function metaFromChat(data) {
  return {
    id: data.id,
    title: data.title || 'New chat',
    updatedAt: data.updatedAt || 0,
    createdAt: data.createdAt || 0,
    messageCount: Array.isArray(data.messages) ? data.messages.length : 0,
    pinned: Boolean(data.pinned),
  };
}

function sortMetas(chats) {
  chats.sort((a, b) => {
    if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
    return b.updatedAt - a.updatedAt;
  });
  return chats;
}

function rebuildIndex() {
  ensureDirs();
  const files = fs.readdirSync(CHATS_DIR).filter((f) => f.endsWith('.json'));
  const map = new Map();
  for (const f of files) {
    try {
      const data = JSON.parse(fs.readFileSync(path.join(CHATS_DIR, f), 'utf8'));
      if (!data || !data.id) continue;
      map.set(data.id, metaFromChat(data));
    } catch {
      /* skip corrupt */
    }
  }
  index = map;
  sortedCache = null;
  indexMtimeHint = Date.now();
  return index;
}

function ensureIndex() {
  if (!index) rebuildIndex();
  return index;
}

function invalidate(id, metaOrNull) {
  ensureIndex();
  sortedCache = null;
  if (!id) {
    index = null;
    return;
  }
  if (metaOrNull == null) index.delete(id);
  else index.set(id, metaOrNull);
}

function getSortedMetas() {
  if (!sortedCache) {
    sortedCache = sortMetas([...ensureIndex().values()]);
  }
  return sortedCache;
}

function list({ limit = null, includeEmpty = true } = {}) {
  const base = getSortedMetas();
  if (includeEmpty && (limit == null || Number(limit) <= 0)) {
    return base.slice();
  }
  const lim = limit != null && Number(limit) > 0 ? Number(limit) : Infinity;
  const pinned = [];
  const recents = [];
  for (let i = 0; i < base.length; i++) {
    const c = base[i];
    if (!includeEmpty && (c.messageCount || 0) === 0 && !c.pinned) continue;
    if (c.pinned) {
      pinned.push(c);
    } else if (recents.length < lim) {
      recents.push(c);
    }
  }
  return pinned.length ? pinned.concat(recents) : recents;
}

function get(id) {
  try {
    return JSON.parse(fs.readFileSync(chatPath(id), 'utf8'));
  } catch (e) {
    if (e && e.code === 'ENOENT') return null;
    throw e;
  }
}

function create(title, { persist = true } = {}) {
  ensureDirs();
  const id = crypto.randomBytes(8).toString('hex');
  const now = Date.now();
  const chat = {
    id,
    title: title || 'New chat',
    createdAt: now,
    updatedAt: now,
    pinned: false,
    messages: [],
  };
  if (persist) {
    fs.writeFileSync(chatPath(id), JSON.stringify(chat), 'utf8');
    invalidate(id, metaFromChat(chat));
  }
  return chat;
}

function save(chat) {
  ensureDirs();
  chat.updatedAt = Date.now();
  if (chat.pinned == null) chat.pinned = false;
  fs.writeFileSync(chatPath(chat.id), JSON.stringify(chat), 'utf8');
  invalidate(chat.id, metaFromChat(chat));
  return chat;
}

function remove(id) {
  const p = chatPath(id);
  if (fs.existsSync(p)) fs.unlinkSync(p);
  invalidate(id, null);
  return true;
}

function removeMany(ids) {
  const out = [];
  for (const id of ids || []) {
    remove(id);
    out.push(id);
  }
  return out;
}

function setPinned(id, pinned) {
  const chat = get(id);
  if (!chat) throw new Error('chat not found');
  chat.pinned = Boolean(pinned);
  return save(chat);
}

function upsertMessage(chatId, message) {
  let chat = get(chatId);
  if (!chat) throw new Error('chat not found');
  const idx = chat.messages.findIndex((m) => m.id === message.id);
  if (idx >= 0) chat.messages[idx] = message;
  else chat.messages.push(message);
  if ((chat.title === 'New chat' || !chat.title) && message.role === 'user' && message.content) {
    const t = String(message.content).replace(/\s+/g, ' ').trim().slice(0, 48);
    if (t) chat.title = t + (String(message.content).trim().length > 48 ? 'â€¦' : '');
  }
  return save(chat);
}

/** Create on disk if missing (draft â†’ durable at first message). */
function ensureDurable(chat) {
  if (!chat || !chat.id) throw new Error('invalid chat');
  if (fs.existsSync(chatPath(chat.id))) return get(chat.id);
  chat.pinned = false;
  return save(chat);
}

function search(q, limit = 100) {
  const query = String(q || '').trim().toLowerCase();
  if (!query) return [];
  // Title search from cached index first; raw-text prefilter avoids JSON.parse on non-matching files.
  const metas = getSortedMetas();
  const hits = [];
  const needContent = [];
  for (const m of metas) {
    if (String(m.title || '').toLowerCase().includes(query)) {
      hits.push({ id: m.id, title: m.title || 'New chat', snippet: m.title, updatedAt: m.updatedAt || 0, pinned: Boolean(m.pinned) });
      if (hits.length >= limit) return hits;
    } else {
      needContent.push(m);
    }
  }
  for (const m of needContent) {
    try {
      const raw = fs.readFileSync(chatPath(m.id), 'utf8');
      if (!raw.toLowerCase().includes(query)) continue;
      const data = JSON.parse(raw);
      if (!data || !Array.isArray(data.messages)) continue;
      for (const msg of data.messages) {
        const c = String(msg.content || '');
        const i = c.toLowerCase().indexOf(query);
        if (i >= 0) {
          const snippet = c.slice(Math.max(0, i - 40), i + query.length + 40).replace(/\s+/g, ' ');
          hits.push({ id: data.id, title: data.title || 'New chat', snippet, updatedAt: data.updatedAt || 0, pinned: Boolean(data.pinned) });
          break;
        }
      }
      if (hits.length >= limit) break;
    } catch {
      /* */
    }
  }
  hits.sort((a, b) => b.updatedAt - a.updatedAt);
  return hits;
}

function resetIndex() {
  index = null;
  sortedCache = null;
}

module.exports = {
  list,
  get,
  create,
  save,
  remove,
  removeMany,
  upsertMessage,
  setPinned,
  search,
  ensureDurable,
  rebuildIndex,
  resetIndex,
};
