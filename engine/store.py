"""CompiledStore — compact SQLite + INT8 quantized vector bank + Action-Path Graph + Macros.

Stores researched & verified knowledge in four ultra-compact, instant-recall structures:
  1. Canonical Fact Atoms (entity-relation-object tuples, ~200-400 bytes each)
  2. Multi-Path Action Edges (weighted directed graph for explain/diagnose/execute/compose/tool)
  3. Sandbox-Verified Executable Micro-Tools (macros)
  4. Persistent DeltaRuleFastMemory (M_t) + exact VerbatimStore

All vector lookups run over in-memory symmetric INT8 matrices for <1 ms recall,
and every record tracks source_path + source_hash + mtime_ns for automatic freshness
invalidation whenever a workspace file changes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any
import numpy as np

from .embeddings import LocalEncoder, int8_cosine_scores, quantize_int8
from .fast_memory import DeltaRuleFastMemory, VerbatimStore


_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_IDENT_RE = re.compile(r"\b([a-zA-Z][a-zA-Z0-9_]*(?:_[a-zA-Z0-9]+)+|[a-zA-Z][a-zA-Z0-9_-]*\.(?:py|md|js|ts|cu|cuh|json|cmd)|[A-Z]\d{3,4})\b")
_STOP = frozenset(
    "the and for with from that this into when what which where how why can does are was were "
    "not but all any compute calculate evaluate explain error fix run use call implement".split()
)


def _explicit_identifiers(text: str) -> set[str]:
    """Extract explicit filenames, snake_case symbols, or error codes (e.g. path_solver.py, E409)."""
    out: set[str] = set()
    for m in _IDENT_RE.finditer(text or ""):
        tok = m.group(1).lower()
        out.add(tok)
        if "." in tok:
            out.add(tok.rsplit(".", 1)[0])
    return out


def _lex_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for w in _TOKEN_RE.findall((text or "").lower()):
        if w not in _STOP and len(w) >= 3:
            out.add(w)
        if "_" in w:
            for part in w.split("_"):
                if part and part not in _STOP and len(part) >= 3:
                    out.add(part)
    return out


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()[:16]


@dataclass
class FactAtom:
    id: str
    topic: str
    subject: str
    relation: str
    object: str
    preconditions: str = ""
    source_path: str = ""
    source_hash: str = ""
    source_mtime_ns: int = 0
    confidence: float = 0.95
    uses: int = 0
    wins: int = 0

    @property
    def empirical_accuracy(self) -> float:
        return (self.wins + 2.0 * self.confidence) / (self.uses + 2.0)

    def render(self) -> str:
        pre = f" [when: {self.preconditions}]" if self.preconditions else ""
        return f"{self.subject} {self.relation} {self.object}{pre}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActionEdge:
    id: str
    topic: str
    intent_type: str        # explain | diagnose | execute | compose | tool
    trigger_pattern: str
    target_kind: str        # direct_answer | tool_template | macro | subgoal
    payload: dict[str, Any] = field(default_factory=dict)
    est_latency_ms: float = 20.0
    token_cost: int = 64
    uses: int = 0
    wins: int = 0
    source_path: str = ""
    source_hash: str = ""
    next_topic: str = ""

    @property
    def empirical_accuracy(self) -> float:
        return (self.wins + 1.8) / (self.uses + 2.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompiledMacro:
    id: str
    name: str
    description: str
    arg_names: list[str]
    code: str
    self_test: str
    uses: int = 0
    wins: int = 0
    avg_latency_ms: float = 15.0
    source_path: str = ""
    source_hash: str = ""

    @property
    def empirical_accuracy(self) -> float:
        return (self.wins + 1.95) / (self.uses + 2.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScoredItem:
    item: Any
    score: float
    semantic_sim: float
    lexical_overlap: float


@dataclass
class RecallResult:
    facts: list[ScoredItem]
    edges: list[ScoredItem]
    macros: list[ScoredItem]
    verbatim_hits: list[dict[str, Any]]
    fast_memory_vec: np.ndarray
    recall_ms: float


class CompiledStore:
    """Persistent compiled knowledge store with <1 ms INT8 hybrid recall and freshness tracking."""

    def __init__(self, root: Path | str, encoder: LocalEncoder | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.encoder = encoder or LocalEncoder()
        self.db_path = self.root / "compiled.db"
        self.fm_path = self.root / "fast_memory.npz"
        self.vb_path = self.root / "verbatim.json"

        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

        if self.fm_path.is_file():
            try:
                self.fast_memory = DeltaRuleFastMemory.load(self.fm_path)
                if self.fast_memory.dim_k != self.encoder.dim:
                    self.fast_memory = DeltaRuleFastMemory(dim_k=self.encoder.dim, dim_v=self.encoder.dim)
            except Exception:
                self.fast_memory = DeltaRuleFastMemory(dim_k=self.encoder.dim, dim_v=self.encoder.dim)
        else:
            self.fast_memory = DeltaRuleFastMemory(dim_k=self.encoder.dim, dim_v=self.encoder.dim)

        self.verbatim = VerbatimStore.load(self.vb_path)

        # Warm in-memory INT8 vector caches for <1 ms recall
        self._facts: list[FactAtom] = []
        self._fact_toks: list[set[str]] = []
        self._fact_q = np.zeros((0, self.encoder.dim), dtype=np.int8)
        self._fact_s = np.zeros((0,), dtype=np.float32)

        self._edges: list[ActionEdge] = []
        self._edge_toks: list[set[str]] = []
        self._edge_q = np.zeros((0, self.encoder.dim), dtype=np.int8)
        self._edge_s = np.zeros((0,), dtype=np.float32)

        self._macros: list[CompiledMacro] = []
        self._macro_toks: list[set[str]] = []
        self._macro_q = np.zeros((0, self.encoder.dim), dtype=np.int8)
        self._macro_s = np.zeros((0,), dtype=np.float32)

        self._reload_caches()

    def close(self) -> None:
        try:
            self.save_memory()
        finally:
            self.db.close()

    def save_memory(self) -> None:
        self.fast_memory.save(self.fm_path)
        self.verbatim.save(self.vb_path)

    def _init_schema(self) -> None:
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS sources (
                source_path TEXT PRIMARY KEY,
                source_hash TEXT NOT NULL,
                source_mtime_ns INTEGER NOT NULL,
                raw_bytes INTEGER NOT NULL,
                compiled_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS facts (
                id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                subject TEXT NOT NULL,
                relation TEXT NOT NULL,
                object TEXT NOT NULL,
                preconditions TEXT NOT NULL,
                source_path TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                source_mtime_ns INTEGER NOT NULL,
                confidence REAL NOT NULL,
                uses INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                vec_i8 BLOB NOT NULL,
                vec_scale REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS action_edges (
                id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                intent_type TEXT NOT NULL,
                trigger_pattern TEXT NOT NULL,
                target_kind TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                est_latency_ms REAL NOT NULL,
                token_cost INTEGER NOT NULL,
                uses INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                source_path TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                next_topic TEXT NOT NULL DEFAULT '',
                vec_i8 BLOB NOT NULL,
                vec_scale REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS macros (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                arg_names_json TEXT NOT NULL,
                code TEXT NOT NULL,
                self_test TEXT NOT NULL,
                uses INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                avg_latency_ms REAL NOT NULL,
                source_path TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                vec_i8 BLOB NOT NULL,
                vec_scale REAL NOT NULL
            );
            """
        )
        self.db.commit()

    def _reload_caches(self) -> None:
        dim = self.encoder.dim

        # Facts
        f_rows = self.db.execute(
            "SELECT id, topic, subject, relation, object, preconditions, source_path, source_hash, "
            "source_mtime_ns, confidence, uses, wins, vec_i8, vec_scale FROM facts ORDER BY id"
        ).fetchall()
        self._facts = []
        self._fact_toks = []
        fq, fs = [], []
        for r in f_rows:
            fa = FactAtom(*r[:12])
            v = np.frombuffer(r[12], dtype=np.int8)
            if v.size != dim:
                v_fp = self.encoder.embed_one(f"{fa.topic} {fa.render()}")
                q, s = quantize_int8(v_fp)
                v, scale = q[0], float(s[0])
            else:
                scale = float(r[13])
            self._facts.append(fa)
            self._fact_toks.append(_lex_tokens(f"{fa.topic} {fa.render()}"))
            fq.append(v)
            fs.append(scale)
        self._fact_q = np.stack(fq) if fq else np.zeros((0, dim), dtype=np.int8)
        self._fact_s = np.asarray(fs, dtype=np.float32)

        # Action edges
        e_rows = self.db.execute(
            "SELECT id, topic, intent_type, trigger_pattern, target_kind, payload_json, est_latency_ms, "
            "token_cost, uses, wins, source_path, source_hash, next_topic, vec_i8, vec_scale "
            "FROM action_edges ORDER BY id"
        ).fetchall()
        self._edges = []
        self._edge_toks = []
        eq, es = [], []
        for r in e_rows:
            ed = ActionEdge(
                id=r[0], topic=r[1], intent_type=r[2], trigger_pattern=r[3], target_kind=r[4],
                payload=json.loads(r[5] or "{}"), est_latency_ms=float(r[6]), token_cost=int(r[7]),
                uses=int(r[8]), wins=int(r[9]), source_path=r[10], source_hash=r[11], next_topic=r[12],
            )
            v = np.frombuffer(r[13], dtype=np.int8)
            if v.size != dim:
                v_fp = self.encoder.embed_one(f"{ed.topic} {ed.intent_type} {ed.trigger_pattern}")
                q, s = quantize_int8(v_fp)
                v, scale = q[0], float(s[0])
            else:
                scale = float(r[14])
            self._edges.append(ed)
            self._edge_toks.append(_lex_tokens(f"{ed.topic} {ed.intent_type} {ed.trigger_pattern}"))
            eq.append(v)
            es.append(scale)
        self._edge_q = np.stack(eq) if eq else np.zeros((0, dim), dtype=np.int8)
        self._edge_s = np.asarray(es, dtype=np.float32)

        # Macros
        m_rows = self.db.execute(
            "SELECT id, name, description, arg_names_json, code, self_test, uses, wins, avg_latency_ms, "
            "source_path, source_hash, vec_i8, vec_scale FROM macros ORDER BY id"
        ).fetchall()
        self._macros = []
        self._macro_toks = []
        mq, ms = [], []
        for r in m_rows:
            mc = CompiledMacro(
                id=r[0], name=r[1], description=r[2], arg_names=json.loads(r[3] or "[]"),
                code=r[4], self_test=r[5], uses=int(r[6]), wins=int(r[7]),
                avg_latency_ms=float(r[8]), source_path=r[9], source_hash=r[10],
            )
            v = np.frombuffer(r[11], dtype=np.int8)
            if v.size != dim:
                v_fp = self.encoder.embed_one(f"{mc.name} {mc.description}")
                q, s = quantize_int8(v_fp)
                v, scale = q[0], float(s[0])
            else:
                scale = float(r[12])
            self._macros.append(mc)
            self._macro_toks.append(_lex_tokens(f"{mc.name} {mc.description} {' '.join(mc.arg_names)}"))
            mq.append(v)
            ms.append(scale)
        self._macro_q = np.stack(mq) if mq else np.zeros((0, dim), dtype=np.int8)
        self._macro_s = np.asarray(ms, dtype=np.float32)

    # ---- Ingestion & Freshness ----

    def register_source(self, source_path: str, source_hash: str, source_mtime_ns: int, raw_bytes: int) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO sources (source_path, source_hash, source_mtime_ns, raw_bytes, compiled_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (source_path, source_hash, int(source_mtime_ns), int(raw_bytes), time.time()),
        )
        self.db.commit()

    def upsert_facts(self, facts: list[FactAtom]) -> int:
        if not facts:
            return 0
        texts = [f"{f.topic} {f.render()}" for f in facts]
        vecs = self.encoder.embed(texts)
        q_mat, scales = quantize_int8(vecs)
        # Also write surprise-gated associations into neural Fast-Weight Memory M_t
        key_vecs = self.encoder.embed([f"{f.topic} {f.subject} {f.relation}" for f in facts])
        for fa, kv, vv, qv, sc in zip(facts, key_vecs, vecs, q_mat, scales):
            self.db.execute(
                "INSERT OR REPLACE INTO facts "
                "(id, topic, subject, relation, object, preconditions, source_path, source_hash, "
                "source_mtime_ns, confidence, uses, wins, vec_i8, vec_scale) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    fa.id, fa.topic, fa.subject, fa.relation, fa.object, fa.preconditions,
                    fa.source_path, fa.source_hash, int(fa.source_mtime_ns), float(fa.confidence),
                    int(fa.uses), int(fa.wins), qv.tobytes(), float(sc),
                ),
            )
            self.fast_memory.write(kv, vv)
        self.db.commit()
        self.save_memory()
        self._reload_caches()
        return len(facts)

    def upsert_edges(self, edges: list[ActionEdge]) -> int:
        if not edges:
            return 0
        texts = [f"{e.topic} {e.intent_type} {e.trigger_pattern}" for e in edges]
        vecs = self.encoder.embed(texts)
        q_mat, scales = quantize_int8(vecs)
        for ed, qv, sc in zip(edges, q_mat, scales):
            self.db.execute(
                "INSERT OR REPLACE INTO action_edges "
                "(id, topic, intent_type, trigger_pattern, target_kind, payload_json, est_latency_ms, "
                "token_cost, uses, wins, source_path, source_hash, next_topic, vec_i8, vec_scale) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ed.id, ed.topic, ed.intent_type, ed.trigger_pattern, ed.target_kind,
                    json.dumps(ed.payload), float(ed.est_latency_ms), int(ed.token_cost),
                    int(ed.uses), int(ed.wins), ed.source_path, ed.source_hash, ed.next_topic,
                    qv.tobytes(), float(sc),
                ),
            )
        self.db.commit()
        self._reload_caches()
        return len(edges)

    def upsert_macros(self, macros: list[CompiledMacro]) -> int:
        if not macros:
            return 0
        texts = [f"{m.name} {m.description}" for m in macros]
        vecs = self.encoder.embed(texts)
        q_mat, scales = quantize_int8(vecs)
        for mc, qv, sc in zip(macros, q_mat, scales):
            self.db.execute(
                "INSERT OR REPLACE INTO macros "
                "(id, name, description, arg_names_json, code, self_test, uses, wins, avg_latency_ms, "
                "source_path, source_hash, vec_i8, vec_scale) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    mc.id, mc.name, mc.description, json.dumps(mc.arg_names), mc.code, mc.self_test,
                    int(mc.uses), int(mc.wins), float(mc.avg_latency_ms), mc.source_path, mc.source_hash,
                    qv.tobytes(), float(sc),
                ),
            )
        self.db.commit()
        self._reload_caches()
        return len(macros)

    def reset_all(self) -> None:
        """Clear all compiled facts, edges, macros, sources, fast weights, and verbatim entries."""
        for tbl in ("facts", "action_edges", "macros", "sources"):
            self.db.execute(f"DELETE FROM {tbl}")
        self.db.commit()
        self.fast_memory = DeltaRuleFastMemory(dim_k=self.encoder.dim, dim_v=self.encoder.dim)
        self.verbatim = VerbatimStore()
        self.save_memory()
        self._reload_caches()

    def invalidate_source(self, source_path: str) -> int:
        """Delete all compiled facts, edges, macros, and verbatim entries tied to a stale source."""
        rows = self.db.execute("SELECT source_hash FROM sources WHERE source_path = ?", (source_path,)).fetchall()
        removed = 0
        for (sh,) in rows:
            self.verbatim.invalidate_source(sh)
        for tbl in ("facts", "action_edges", "macros", "sources"):
            cur = self.db.execute(f"DELETE FROM {tbl} WHERE source_path = ?", (source_path,))
            removed += cur.rowcount
        self.db.commit()
        self.save_memory()
        self._reload_caches()
        return removed

    def check_and_invalidate_stale(self, workspace_root: Path | str) -> list[str]:
        """Verify tracked file sources against disk mtime/SHA-256 and invalidate any changed files."""
        ws = Path(workspace_root)
        rows = self.db.execute("SELECT source_path, source_hash, source_mtime_ns FROM sources").fetchall()
        stale: list[str] = []
        for sp, sh, mtime_ns in rows:
            if not sp or sp.startswith("http://") or sp.startswith("https://") or sp.startswith("inline:"):
                continue
            p = Path(sp)
            if not p.is_absolute():
                p = ws / p
            if not p.is_file():
                stale.append(sp)
                continue
            try:
                st = p.stat()
                if st.st_mtime_ns != int(mtime_ns):
                    cur_hash = sha256_text(p.read_text(encoding="utf-8", errors="replace"))
                    if cur_hash != sh:
                        stale.append(sp)
                    else:
                        self.db.execute(
                            "UPDATE sources SET source_mtime_ns = ? WHERE source_path = ?",
                            (st.st_mtime_ns, sp),
                        )
                        self.db.commit()
            except OSError:
                stale.append(sp)
        for sp in stale:
            self.invalidate_source(sp)
        return stale

    # ---- Fast <1 ms Hybrid Recall ----

    def _hybrid_rank(
        self,
        q_vec: np.ndarray,
        q_toks: set[str],
        q_idents: set[str],
        items: list[Any],
        item_toks: list[set[str]],
        q_mat: np.ndarray,
        scales: np.ndarray,
        *,
        top_k: int,
        min_score: float,
        intent_filter: str | None = None,
    ) -> list[ScoredItem]:
        if not items:
            return []
        sem = int8_cosine_scores(q_vec, q_mat, scales)
        scored: list[ScoredItem] = []
        q_denom = max(1, len(q_toks))
        for idx, item in enumerate(items):
            s_val = float(sem[idx])
            it_toks = item_toks[idx]
            inter = len(q_toks & it_toks)
            lex = inter / min(q_denom, max(1, len(it_toks))) if inter else 0.0
            # Prevent noisy false positives when query has no meaningful lexical overlap
            if not q_toks and self.encoder.backend == "hashed":
                continue
            if inter == 0 and s_val < 0.72:
                continue
            # Entity/identifier grounding: if query explicitly names a file/symbol/code (e.g. path_solver.py),
            # do not allow an unrelated compiled item lacking that identifier to hijack the warm cache!
            if q_idents:
                item_blob = (
                    f"{getattr(item, 'topic', '')} {getattr(item, 'source_path', '')} "
                    f"{getattr(item, 'name', '')} {getattr(item, 'subject', '')} "
                    f"{getattr(item, 'trigger_pattern', '')}"
                ).lower()
                if not any(ident in item_blob for ident in q_idents):
                    continue
            intent_bonus = 0.08 if (intent_filter and getattr(item, "intent_type", None) == intent_filter) else 0.0
            combined = 0.58 * max(0.0, s_val) + 0.42 * lex + intent_bonus
            if combined >= min_score:
                scored.append(ScoredItem(item=item, score=round(combined, 4), semantic_sim=round(s_val, 4), lexical_overlap=round(lex, 4)))
        scored.sort(key=lambda x: (-x.score, -x.semantic_sim))
        return scored[:top_k]

    def recall(
        self,
        query: str,
        *,
        intent: str | None = None,
        top_k_facts: int = 6,
        top_k_edges: int = 5,
        top_k_macros: int = 3,
        min_score: float = 0.30,
    ) -> RecallResult:
        t0 = time.perf_counter()
        q_vec = self.encoder.embed_one(query)
        q_toks = _lex_tokens(query)
        q_idents = _explicit_identifiers(query)
        fm_vec = self.fast_memory.read(q_vec)
        vb_hits = self.verbatim.match_in_text(query, limit=6)

        facts = self._hybrid_rank(q_vec, q_toks, q_idents, self._facts, self._fact_toks, self._fact_q, self._fact_s, top_k=top_k_facts, min_score=min_score)
        edges = self._hybrid_rank(q_vec, q_toks, q_idents, self._edges, self._edge_toks, self._edge_q, self._edge_s, top_k=top_k_edges, min_score=min_score, intent_filter=intent)
        macros = self._hybrid_rank(q_vec, q_toks, q_idents, self._macros, self._macro_toks, self._macro_q, self._macro_s, top_k=top_k_macros, min_score=min_score)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RecallResult(
            facts=facts,
            edges=edges,
            macros=macros,
            verbatim_hits=vb_hits,
            fast_memory_vec=fm_vec,
            recall_ms=round(elapsed_ms, 3),
        )

    def get_macro(self, macro_id: str) -> CompiledMacro | None:
        for m in self._macros:
            if m.id == macro_id or m.name == macro_id:
                return m
        return None

    def edges_for_topic(self, topic: str) -> list[ActionEdge]:
        t = (topic or "").strip().lower()
        return [e for e in self._edges if e.topic.strip().lower() == t]

    def record_outcome(self, kind: str, item_id: str, *, ok: bool, latency_ms: float) -> None:
        tbl_map = {"fact": "facts", "edge": "action_edges", "macro": "macros"}
        tbl = tbl_map.get(kind)
        if not tbl:
            return
        win_inc = 1 if ok else 0
        if kind == "edge":
            self.db.execute(
                "UPDATE action_edges SET uses = uses + 1, wins = wins + ?, "
                "est_latency_ms = CASE WHEN uses = 0 THEN ? ELSE 0.7 * est_latency_ms + 0.3 * ? END "
                "WHERE id = ?",
                (win_inc, float(latency_ms), float(latency_ms), item_id),
            )
        elif kind == "macro":
            self.db.execute(
                "UPDATE macros SET uses = uses + 1, wins = wins + ?, "
                "avg_latency_ms = CASE WHEN uses = 0 THEN ? ELSE 0.7 * avg_latency_ms + 0.3 * ? END "
                "WHERE id = ?",
                (win_inc, float(latency_ms), float(latency_ms), item_id),
            )
        else:
            self.db.execute(
                "UPDATE facts SET uses = uses + 1, wins = wins + ? WHERE id = ?",
                (win_inc, item_id),
            )
        self.db.commit()
        self._reload_caches()

    def storage_stats(self) -> dict[str, Any]:
        raw_bytes = int(self.db.execute("SELECT COALESCE(SUM(raw_bytes), 0) FROM sources").fetchone()[0] or 0)
        db_bytes = self.db_path.stat().st_size if self.db_path.is_file() else 0
        fm_bytes = self.fm_path.stat().st_size if self.fm_path.is_file() else 0
        vb_bytes = self.vb_path.stat().st_size if self.vb_path.is_file() else 0
        # Payload bytes (actual semantic content stored without SQLite fixed page overhead)
        payload_bytes = sum(
            len(f.topic) + len(f.subject) + len(f.relation) + len(f.object) + len(f.preconditions) + self.encoder.dim
            for f in self._facts
        ) + sum(
            len(e.topic) + len(e.trigger_pattern) + len(json.dumps(e.payload)) + self.encoder.dim
            for e in self._edges
        ) + sum(
            len(m.name) + len(m.description) + len(m.code) + self.encoder.dim
            for m in self._macros
        )
        n_items = len(self._facts) + len(self._edges) + len(self._macros)
        return {
            "encoder_backend": self.encoder.backend,
            "encoder_dim": self.encoder.dim,
            "facts": len(self._facts),
            "action_edges": len(self._edges),
            "macros": len(self._macros),
            "verbatim_entries": len(self.verbatim),
            "fast_memory_writes": self.fast_memory.writes,
            "raw_source_bytes": raw_bytes,
            "compiled_payload_bytes": payload_bytes,
            "bytes_per_item": round(payload_bytes / max(1, n_items), 1),
            "compression_ratio": round(raw_bytes / max(1, payload_bytes), 2) if raw_bytes > 0 else 0.0,
            "disk_bytes": {"sqlite": db_bytes, "fast_memory_npz": fm_bytes, "verbatim_json": vb_bytes},
        }
