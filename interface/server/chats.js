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
let recentPage = null;
let indexMtimeHint = 0;
let dirsEnsured = false;

/** Bounded cache of full chat objects (validated by mtimeMs+size on get) + lowercased body text for search. */
const CHAT_CACHE_CAP = 64;
const chatCache = new Map(); // id -> { mtimeMs, size, chat }
const searchTextCache = new Map(); // id -> { lower: string, messages: Array<{ content, lower }> }

function ensureDirsOnce() {
  if (dirsEnsured) return;
  ensureDirs();
  dirsEnsured = true;
}

function buildSearchEntry(data) {
  const msgs = Array.isArray(data && data.messages) ? data.messages : [];
  const entries = new Array(msgs.length);
  const parts = new Array(msgs.length);
  for (let i = 0; i < msgs.length; i++) {
    const content = String((msgs[i] && msgs[i].content) || '');
    const lower = content.toLowerCase();
    entries[i] = { content, lower };
    parts[i] = lower;
  }
  return { lower: parts.join('\n'), messages: entries };
}

function cacheChat(id, chat, st) {
  if (chatCache.has(id)) chatCache.delete(id);
  chatCache.set(id, { mtimeMs: st ? st.mtimeMs : 0, size: st ? st.size : 0, chat });
  if (chatCache.size > CHAT_CACHE_CAP) {
    chatCache.delete(chatCache.keys().next().value);
  }
  searchTextCache.set(id, buildSearchEntry(chat));
}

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
  ensureDirsOnce();
  const files = fs.readdirSync(CHATS_DIR).filter((f) => f.endsWith('.json'));
  const map = new Map();
  searchTextCache.clear();
  chatCache.clear();
  for (const f of files) {
    try {
      const data = JSON.parse(fs.readFileSync(path.join(CHATS_DIR, f), 'utf8'));
      if (!data || !data.id) continue;
      map.set(data.id, metaFromChat(data));
      searchTextCache.set(data.id, buildSearchEntry(data));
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
    chatCache.clear();
    searchTextCache.clear();
    return;
  }
  if (metaOrNull == null) {
    index.delete(id);
    chatCache.delete(id);
    searchTextCache.delete(id);
  } else {
    index.set(id, metaOrNull);
  }
}

function getSortedMetas() {
  if (!sortedCache) {
    sortedCache = sortMetas([...ensureIndex().values()]);
    recentPage = null;
  }
  return sortedCache;
}

function list({ limit = null, includeEmpty = true } = {}) {
  const base = getSortedMetas();
  if (includeEmpty && (limit == null || Number(limit) <= 0)) {
    return base.slice();
  }
  const lim = limit != null && Number(limit) > 0 ? Number(limit) : Infinity;
  if (!includeEmpty && recentPage?.limit === lim) return recentPage.rows.slice();
  const result = [];
  let recentCount = 0;
  for (let i = 0; i < base.length; i++) {
    const c = base[i];
    if (!includeEmpty && (c.messageCount || 0) === 0 && !c.pinned) continue;
    result.push(c);
    // sortMetas places every pin before the first unpinned chat.
    if (!c.pinned && ++recentCount >= lim) break;
  }
  if (!includeEmpty && result.length <= 100) recentPage = { limit: lim, rows: result.slice() };
  return result;
}

function get(id) {
  const p = chatPath(id);
  try {
    const st = fs.statSync(p);
    const cached = chatCache.get(id);
    if (cached && cached.mtimeMs === st.mtimeMs && cached.size === st.size) {
      return cached.chat;
    }
    const chat = JSON.parse(fs.readFileSync(p, 'utf8'));
    cacheChat(id, chat, st);
    return chat;
  } catch (e) {
    if (e && e.code === 'ENOENT') {
      chatCache.delete(id);
      searchTextCache.delete(id);
      return null;
    }
    throw e;
  }
}

function create(title, { persist = true } = {}) {
  ensureDirsOnce();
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
    const p = chatPath(id);
    try {
      fs.writeFileSync(p, JSON.stringify(chat), 'utf8');
    } catch (e) {
      if (e && e.code === 'ENOENT') {
        dirsEnsured = false;
        ensureDirsOnce();
        fs.writeFileSync(p, JSON.stringify(chat), 'utf8');
      } else {
        throw e;
      }
    }
    let st = null;
    try { st = fs.statSync(p); } catch { /* */ }
    cacheChat(id, chat, st);
    invalidate(id, metaFromChat(chat));
  }
  return chat;
}

function save(chat) {
  ensureDirsOnce();
  chat.updatedAt = Date.now();
  if (chat.pinned == null) chat.pinned = false;
  const p = chatPath(chat.id);
  const serialized = JSON.stringify(chat);
  try {
    fs.writeFileSync(p, serialized, 'utf8');
  } catch (e) {
    if (e && e.code === 'ENOENT') {
      dirsEnsured = false;
      ensureDirsOnce();
      fs.writeFileSync(p, serialized, 'utf8');
    } else {
      throw e;
    }
  }
  let st = null;
  try { st = fs.statSync(p); } catch { /* */ }
  cacheChat(chat.id, chat, st);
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
    if (t) chat.title = t + (String(message.content).trim().length > 48 ? '\u2026' : '');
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
  for (let idx = 0; idx < needContent.length; idx++) {
    const m = needContent[idx];
    let entry = searchTextCache.get(m.id);
    if (!entry) {
      try {
        const raw = fs.readFileSync(chatPath(m.id), 'utf8');
        const data = JSON.parse(raw);
        if (!data || !Array.isArray(data.messages)) continue;
        entry = buildSearchEntry(data);
        searchTextCache.set(m.id, entry);
      } catch {
        continue;
      }
    }
    if (entry.lower.indexOf(query) === -1) continue;
    const msgs = entry.messages;
    for (let j = 0; j < msgs.length; j++) {
      const i = msgs[j].lower.indexOf(query);
      if (i >= 0) {
        const c = msgs[j].content;
        const snippet = c.slice(Math.max(0, i - 40), i + query.length + 40).replace(/\s+/g, ' ');
        hits.push({ id: m.id, title: m.title || 'New chat', snippet, updatedAt: m.updatedAt || 0, pinned: Boolean(m.pinned) });
        break;
      }
    }
    if (hits.length >= limit) break;
  }
  hits.sort((a, b) => b.updatedAt - a.updatedAt);
  return hits;
}

function resetIndex() {
  index = null;
  sortedCache = null;
  dirsEnsured = false;
  chatCache.clear();
  searchTextCache.clear();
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
