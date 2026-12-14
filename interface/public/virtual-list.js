'use strict';
/**
 * Lightweight virtualised list.
 * Prefix-sum offsets + binary search; reuse DOM nodes across window moves.
 */
class VirtualList {
  constructor(container, opts = {}) {
    this.el = container;
    this.estimate = opts.estimateHeight || 72;
    this.overscan = opts.overscan || 8;
    this.items = [];
    this.heights = new Map(); // id -> measured height
    this.nodes = new Map(); // id -> HTMLElement
    this.renderItem = opts.renderItem; // (item, node|null) => HTMLElement
    this.getKey = opts.getKey || ((it) => it.id);
    this._onScroll = this._onScroll.bind(this);
    this.el.addEventListener('scroll', this._onScroll, { passive: true });
    this._raf = 0;
    this._topSpacer = document.createElement('div');
    this._bottomSpacer = document.createElement('div');
    this._topSpacer.className = 'vl-spacer';
    this._bottomSpacer.className = 'vl-spacer';
    this._mid = document.createElement('div');
    this.el.appendChild(this._topSpacer);
    this.el.appendChild(this._mid);
    this.el.appendChild(this._bottomSpacer);
    this._visible = [];
    this._visibleSet = new Set();
    this._indexByKey = new Map();
    this._prefix = [0]; // prefix[i] = total height of items[0..i)
    this._prefixDirty = true;
    this.lastRenderMs = 0;
    this.renderSamples = [];
  }

  _rebuildIndex() {
    const map = this._indexByKey;
    map.clear();
    const items = this.items;
    const getKey = this.getKey;
    for (let i = 0; i < items.length; i++) {
      map.set(getKey(items[i]), i);
    }

  }

  destroy() {
    this.el.removeEventListener('scroll', this._onScroll);
    if (this._raf) cancelAnimationFrame(this._raf);
  }

  setItems(items, { stickToBottom } = {}) {
    const nearBottom = this._nearBottom();
    this.items = items;
    this._itemsChanged = true;
    this._rebuildIndex();
    this._prefixDirty = true;
    this._scheduleRender();
    if (stickToBottom ?? nearBottom) this.scrollToBottom();
  }

  updateItem(item) {
    const key = this.getKey(item);
    let idx = this._indexByKey.get(key);
    if (idx === undefined || idx >= this.items.length || this.getKey(this.items[idx]) !== key) {
      idx = this.items.findIndex((it) => this.getKey(it) === key);
      if (idx >= 0) this._indexByKey.set(key, idx);
    }
    if (idx >= 0) this.items[idx] = item;
    else {
      this._indexByKey.set(key, this.items.length);
      this.items.push(item);
      this._prefixDirty = true;
    }
    const node = this.nodes.get(key);
    if (node && this._visibleSet && this._visibleSet.has(key)) {
      const next = this.renderItem(item, node);
      if (next !== node) {
        node.replaceWith(next);
        this.nodes.set(key, next);
      }
      const h = next.offsetHeight;
      if (h) {
        const prev = this.heights.get(key);
        this.heights.set(key, h);
        if (prev !== h) this._prefixDirty = true;
      }
      return;
    }
    this._scheduleRender();
  }

  scrollToBottom() {
    requestAnimationFrame(() => {
      this.el.scrollTop = this.el.scrollHeight;
    });
  }

  _nearBottom() {
    return this.el.scrollHeight - this.el.scrollTop - this.el.clientHeight < 80;
  }

  _scheduleRender() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = 0;
      this._render();
    });
  }

  _onScroll() {
    this._scheduleRender();
  }

  /** Force a synchronous render (for cold hitch measurement). */
  renderNow() {
    if (this._raf) {
      cancelAnimationFrame(this._raf);
      this._raf = 0;
    }
    this._render();
  }

  _heightOf(item) {
    const k = this.getKey(item);
    return this.heights.get(k) || this.estimate;
  }

  _rebuildPrefix() {
    const n = this.items.length;
    const prefix = this._prefix;
    prefix.length = n + 1;
    prefix[0] = 0;
    for (let i = 0; i < n; i++) {
      prefix[i + 1] = prefix[i] + this._heightOf(this.items[i]);
    }
    this._prefixDirty = false;
  }

  _ensurePrefix() {
    if (this._prefixDirty || this._prefix.length !== this.items.length + 1) {
      this._rebuildPrefix();
    }
  }

  /** Largest i with prefix[i] <= y */
  _indexAtOffset(y) {
    this._ensurePrefix();
    const prefix = this._prefix;
    let lo = 0;
    let hi = this.items.length;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (prefix[mid] <= y) lo = mid;
      else hi = mid - 1;
    }
    return Math.min(lo, Math.max(0, this.items.length - 1));
  }

  _render() {
    const t0 = performance.now();
    const scrollTop = this.el.scrollTop;
    const viewH = this.el.clientHeight;
    this._ensurePrefix();
    const prefix = this._prefix;
    const n = this.items.length;

    let start = this._indexAtOffset(scrollTop);
    start = Math.max(0, start - this.overscan);
    const top = prefix[start];

    let end = start;
    const limit = scrollTop + viewH + this.overscan * this.estimate;
    while (end < n && prefix[end] < limit) end++;
    end = Math.min(n, end + this.overscan);
    const bottom = prefix[n] - prefix[end];

    this._topSpacer.style.height = top + 'px';
    this._bottomSpacer.style.height = bottom + 'px';

    const nextKeys = [];
    for (let i = start; i < end; i++) nextKeys.push(this.getKey(this.items[i]));
    const same =
      !this._itemsChanged &&
      nextKeys.length === this._visible.length &&
      nextKeys.every((k, idx) => k === this._visible[idx]);

    if (!same) {
      this._itemsChanged = false;
      const used = new Set(nextKeys);
      // Reuse existing nodes; only rebuild mid children when the window changed
      const frag = document.createDocumentFragment();
      for (let i = start; i < end; i++) {
        const item = this.items[i];
        const key = nextKeys[i - start];
        let node = this.nodes.get(key) || null;
        node = this.renderItem(item, node);
        this.nodes.set(key, node);
        frag.appendChild(node);
      }
      this._mid.replaceChildren(frag);
      for (const [k, node] of this.nodes) {
        if (!used.has(k) && !node.isConnected) this.nodes.delete(k);
      }
      this._visible = nextKeys;
      this._visibleSet = used;
    }

    // Measure once after DOM attach; update prefix only if heights changed
    let heightChanged = false;
    for (const k of nextKeys) {
      const node = this.nodes.get(k);
      if (!node) continue;
      const h = node.offsetHeight || this.estimate;
      const prev = this.heights.get(k);
      if (prev !== h) {
        this.heights.set(k, h);
        heightChanged = true;
      }
    }
    if (heightChanged) this._prefixDirty = true;

    this.lastRenderMs = performance.now() - t0;
    this.renderSamples.push(this.lastRenderMs);
    if (this.renderSamples.length > 2000) this.renderSamples.splice(0, this.renderSamples.length - 2000);
  }
}

window.VirtualList = VirtualList;
