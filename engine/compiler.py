"""MultiPathCompiler — compiles verified raw research into compact multi-path memory.

Transforms raw researched documents, code files, or tool outputs into:
  1. Canonical Fact Atoms (typed tuples + INT8 vectors + Delta-Rule Fast-Weight writes)
  2. Multi-Path Action Edges across canonical intents: `explain`, `diagnose`, `execute`, `compose`, `tool`
  3. Sandbox-Verified Executable Micro-Tools (macros) gated by AST safety + self-test assertions
  4. Exact Verbatim entries (symbols, error codes, config keys, CLI commands, file paths)

Combines a deterministic structural compiler (<5 ms, zero hallucination on Python/Markdown/JSON)
with an optional Tiny-Core neural compiler pass when a local 0.5B-1.5B LLM backend is attached.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Protocol

from .store import ActionEdge, CompiledMacro, CompiledStore, FactAtom, sha256_text


def _load_sandbox():
    repo_root = Path(__file__).resolve().parents[1]
    mcp_dir = str(repo_root / "mcp")
    if mcp_dir not in sys.path:
        sys.path.insert(0, mcp_dir)
    import twil_rsl  # type: ignore
    return twil_rsl


_RSL = _load_sandbox()

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_KV_BULLET_RE = re.compile(r"^\s*[-*]\s+\*{0,2}([^:*\n]{2,64})\*{0,2}\s*:\s*(.+?)\s*$")
_ERROR_LINE_RE = re.compile(
    r"(?i)(?:\b(?:error|err|code|fault|status)\s*[:#-]?\s*([A-Z0-9_-]{2,24})|([A-Z][a-zA-Z]+Error))\s*[:—–-]\s*(.+)"
)
_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_INLINE_CMD_RE = re.compile(r"`([^`\n]{4,120})`")


class TinyCoreProtocol(Protocol):
    def complete_json(self, system: str, user: str, *, max_tokens: int = 1024) -> dict[str, Any] | None:
        ...

    def synthesize(self, system: str, user: str, *, max_tokens: int = 512) -> tuple[str, int]:
        ...


@dataclass
class ResearchBundle:
    source_path: str
    content: str
    source_hash: str
    source_mtime_ns: int = 0
    raw_bytes: int = 0
    topic_hint: str = ""

    @classmethod
    def from_file(cls, path: Path | str, *, rel_path: str | None = None, max_chars: int = 40_000) -> ResearchBundle:
        p = Path(path)
        raw = p.read_text(encoding="utf-8", errors="replace")[:max_chars]
        st = p.stat()
        sp = rel_path if rel_path is not None else str(p)
        return cls(
            source_path=sp,
            content=raw,
            source_hash=sha256_text(raw),
            source_mtime_ns=st.st_mtime_ns,
            raw_bytes=len(raw.encode("utf-8", errors="replace")),
            topic_hint=p.stem,
        )


@dataclass
class CompileReport:
    source_path: str
    topic: str
    facts_added: int
    edges_added: int
    macros_added: int
    verbatim_added: int
    raw_bytes: int
    compile_ms: float


_NEURAL_COMPILER_SYSTEM = (
    "You are the Multi-Path Knowledge Compiler for a tiny neural engine. "
    "Given verified source text, extract compact, high-value representations for EVERY way "
    "this knowledge might be used later: explain, diagnose errors, execute calculations, or compose code. "
    "Return ONLY JSON: "
    '{"topic": "...", "facts": [{"subject": "...", "relation": "...", "object": "...", "preconditions": ""}], '
    '"edges": [{"intent_type": "explain|diagnose|execute|compose|tool", "trigger_pattern": "...", '
    '"target_kind": "direct_answer|tool_template", "payload": {...}}], '
    '"macros": [{"name": "...", "description": "...", "arg_names": [...], "code": "def ...", "self_test": "assert ..."}]}'
)


class MultiPathCompiler:
    """Compiles verified raw research into multi-path Facts, Action Edges, Verified Macros, and Fast Weights."""

    def __init__(
        self,
        store: CompiledStore,
        *,
        tiny_core: TinyCoreProtocol | None = None,
        verifier: Any = None,
    ) -> None:
        self.store = store
        self.tiny_core = tiny_core
        self.verifier = verifier or _RSL.SandboxedVerifier(timeout_s=5.0)

    def _compile_python_source(
        self,
        bundle: ResearchBundle,
        topic: str,
    ) -> tuple[list[FactAtom], list[ActionEdge], list[CompiledMacro], int]:
        facts: list[FactAtom] = []
        edges: list[ActionEdge] = []
        macros: list[CompiledMacro] = []
        vb_count = 0

        try:
            tree = ast.parse(bundle.content)
        except SyntaxError:
            return facts, edges, macros, vb_count

        mod_doc = (ast.get_docstring(tree) or "").strip()
        if mod_doc:
            first = mod_doc.splitlines()[0].strip()[:220]
            fid = f"f_{sha256_text(bundle.source_path + '|moddoc')[:12]}"
            facts.append(FactAtom(
                id=fid, topic=topic, subject=topic, relation="is", object=first,
                source_path=bundle.source_path, source_hash=bundle.source_hash,
                source_mtime_ns=bundle.source_mtime_ns,
            ))
            edges.append(ActionEdge(
                id=f"e_{sha256_text(bundle.source_path + '|explain_mod')[:12]}",
                topic=topic, intent_type="explain",
                trigger_pattern=f"what is {topic} explain {topic} overview {first}",
                target_kind="direct_answer",
                payload={"answer": f"{topic} ({bundle.source_path}): {mod_doc[:400]}"},
                est_latency_ms=12.0, token_cost=48,
                source_path=bundle.source_path, source_hash=bundle.source_hash,
            ))

        src_lines = bundle.content.splitlines()

        for node in tree.body:
            # Top-level constants (e.g. MAX_RETRIES = 5)
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name.isupper() and len(name) >= 2:
                    val_src = ast.get_source_segment(bundle.content, node.value) or ""
                    if val_src and len(val_src) <= 120:
                        facts.append(FactAtom(
                            id=f"f_{sha256_text(bundle.source_path + '|const|' + name)[:12]}",
                            topic=topic, subject=f"{topic}.{name}", relation="equals", object=val_src,
                            source_path=bundle.source_path, source_hash=bundle.source_hash,
                            source_mtime_ns=bundle.source_mtime_ns,
                        ))
                        self.store.verbatim.put(name, f"{name} = {val_src} ({bundle.source_path})", kind="constant", source_hash=bundle.source_hash)
                        vb_count += 1

            # Top-level functions -> explain + compose + diagnose (raises) + executable Macro!
            elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                fn_name = node.name
                arg_names = [a.arg for a in node.args.args]
                sig = f"def {fn_name}({', '.join(arg_names)})"
                doc = (ast.get_docstring(node) or "").strip()
                summary = doc.splitlines()[0].strip()[:200] if doc else f"function {sig} in {bundle.source_path}"

                facts.append(FactAtom(
                    id=f"f_{sha256_text(bundle.source_path + '|fn|' + fn_name)[:12]}",
                    topic=topic, subject=fn_name, relation="signature_and_role",
                    object=f"{sig} — {summary}",
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                    source_mtime_ns=bundle.source_mtime_ns,
                ))
                self.store.verbatim.put(fn_name, f"{sig} ({bundle.source_path})", kind="function", source_hash=bundle.source_hash)
                vb_count += 1

                # Explain path
                edges.append(ActionEdge(
                    id=f"e_{sha256_text(bundle.source_path + '|exp|' + fn_name)[:12]}",
                    topic=topic, intent_type="explain",
                    trigger_pattern=f"explain {fn_name} what does {fn_name} do {summary}",
                    target_kind="direct_answer",
                    payload={"answer": f"`{sig}` in `{bundle.source_path}`: {doc or summary}"},
                    est_latency_ms=10.0, token_cost=40,
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                ))

                # Compose path
                edges.append(ActionEdge(
                    id=f"e_{sha256_text(bundle.source_path + '|cmp|' + fn_name)[:12]}",
                    topic=topic, intent_type="compose",
                    trigger_pattern=f"use call implement {fn_name} with {', '.join(arg_names)} {summary}",
                    target_kind="direct_answer",
                    payload={"answer": f"Call `{fn_name}({', '.join(arg_names)})` from `{bundle.source_path}` — {summary}"},
                    est_latency_ms=12.0, token_cost=48,
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                ))

                # Diagnose paths from explicit `raise ...Error(...)` statements inside function
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Raise) and isinstance(sub.exc, ast.Call):
                        err_name = ""
                        if isinstance(sub.exc.func, ast.Name):
                            err_name = sub.exc.func.id
                        err_msg = ""
                        if sub.exc.args and isinstance(sub.exc.args[0], ast.Constant) and isinstance(sub.exc.args[0].value, str):
                            err_msg = sub.exc.args[0].value
                        if err_name or err_msg:
                            self.store.verbatim.put(
                                err_name or err_msg[:32],
                                f"{err_name}('{err_msg}') raised in {fn_name} ({bundle.source_path})",
                                kind="error",
                                source_hash=bundle.source_hash,
                            )
                            vb_count += 1
                            edges.append(ActionEdge(
                                id=f"e_{sha256_text(bundle.source_path + '|diag|' + fn_name + '|' + err_msg)[:12]}",
                                topic=topic, intent_type="diagnose",
                                trigger_pattern=f"error {err_name} {err_msg} fail {fn_name} {topic}",
                                target_kind="direct_answer",
                                payload={
                                    "answer": (
                                        f"`{err_name}('{err_msg}')` is raised by `{sig}` in `{bundle.source_path}` "
                                        f"when its input precondition fails. Check the arguments passed to `{fn_name}` ({summary})."
                                    )
                                },
                                est_latency_ms=12.0, token_cost=48,
                                source_path=bundle.source_path, source_hash=bundle.source_hash,
                            ))

                # Executable Macro compilation if pure & AST-safe!
                fn_code = "\n".join(src_lines[node.lineno - 1: node.end_lineno]) if node.end_lineno else ""
                if fn_code and _RSL.check_safe_ast(fn_code) is None:
                    # Extract explicit `assert fn_name(...)` from module or docstring if present
                    asserts = [
                        ln.strip() for ln in bundle.content.splitlines()
                        if ln.strip().startswith("assert ") and fn_name in ln
                    ]
                    if not asserts and ">>>" in doc:
                        # Doctest pair `>>> fn(1, 2)\n3` -> `assert fn(1, 2) == 3`
                        dlines = [x.strip() for x in doc.splitlines()]
                        for i, dl in enumerate(dlines):
                            if dl.startswith(">>> ") and fn_name in dl and i + 1 < len(dlines) and dlines[i + 1]:
                                call_expr = dl[4:].strip()
                                exp_expr = dlines[i + 1].strip()
                                if not exp_expr.startswith(">>>"):
                                    asserts.append(f"assert ({call_expr}) == ({exp_expr})")
                    if asserts:
                        self_test = "\n".join(asserts[:4])
                        ok, _ = self.verifier.verify_primitive(fn_code, self_test)
                        if ok:
                            mid = f"m_{sha256_text(bundle.source_path + '|' + fn_name)[:12]}"
                            macros.append(CompiledMacro(
                                id=mid,
                                name=fn_name,
                                description=f"{summary} ({sig})",
                                arg_names=arg_names,
                                code=fn_code,
                                self_test=self_test,
                                source_path=bundle.source_path,
                                source_hash=bundle.source_hash,
                            ))
                            edges.append(ActionEdge(
                                id=f"e_{sha256_text(bundle.source_path + '|exec|' + fn_name)[:12]}",
                                topic=topic, intent_type="execute",
                                trigger_pattern=f"compute calculate evaluate run {fn_name} {summary}",
                                target_kind="macro",
                                payload={"macro_id": mid, "macro_name": fn_name, "arg_names": arg_names},
                                est_latency_ms=10.0, token_cost=0,
                                source_path=bundle.source_path, source_hash=bundle.source_hash,
                            ))

        return facts, edges, macros, vb_count

    def _compile_markdown_or_text(
        self,
        bundle: ResearchBundle,
        topic: str,
    ) -> tuple[list[FactAtom], list[ActionEdge], list[CompiledMacro], int]:
        facts: list[FactAtom] = []
        edges: list[ActionEdge] = []
        macros: list[CompiledMacro] = []
        vb_count = 0

        cur_section = topic
        section_lines: dict[str, list[str]] = {topic: []}

        for line in bundle.content.splitlines():
            mh = _HEADING_RE.match(line)
            if mh:
                cur_section = mh.group(2).strip()
                section_lines.setdefault(cur_section, [])
                continue
            section_lines.setdefault(cur_section, []).append(line)

            # Error / Troubleshooting lines -> diagnose ActionEdges + Verbatim error codes!
            me = _ERROR_LINE_RE.search(line)
            if me:
                code_tok = (me.group(1) or me.group(2) or "").strip()
                detail = me.group(3).strip()[:280]
                if code_tok and detail:
                    self.store.verbatim.put(code_tok, detail, kind="error", source_hash=bundle.source_hash)
                    vb_count += 1
                    facts.append(FactAtom(
                        id=f"f_{sha256_text(bundle.source_path + '|err|' + code_tok)[:12]}",
                        topic=topic, subject=f"{topic} error {code_tok}", relation="diagnosis_and_fix",
                        object=detail, source_path=bundle.source_path, source_hash=bundle.source_hash,
                        source_mtime_ns=bundle.source_mtime_ns,
                    ))
                    edges.append(ActionEdge(
                        id=f"e_{sha256_text(bundle.source_path + '|diag|' + code_tok)[:12]}",
                        topic=topic, intent_type="diagnose",
                        trigger_pattern=f"error {code_tok} fix diagnose {topic} {detail}",
                        target_kind="direct_answer",
                        payload={"answer": f"**{code_tok}** ({topic}): {detail}"},
                        est_latency_ms=8.0, token_cost=36,
                        source_path=bundle.source_path, source_hash=bundle.source_hash,
                    ))
                continue

            # Structured `- **Key**: Value` bullets -> Fact Atoms + explain/tool edges
            mk = _KV_BULLET_RE.match(line)
            if mk:
                key = mk.group(1).strip()
                val = mk.group(2).strip()[:260]
                if len(val) >= 3:
                    facts.append(FactAtom(
                        id=f"f_{sha256_text(bundle.source_path + '|kv|' + cur_section + '|' + key)[:12]}",
                        topic=topic, subject=f"{topic} {key}", relation="is", object=val,
                        preconditions=cur_section if cur_section != topic else "",
                        source_path=bundle.source_path, source_hash=bundle.source_hash,
                        source_mtime_ns=bundle.source_mtime_ns,
                    ))
                    self.store.verbatim.put(key, val, kind="fact", source_hash=bundle.source_hash)
                    vb_count += 1
                    edges.append(ActionEdge(
                        id=f"e_{sha256_text(bundle.source_path + '|kvexp|' + cur_section + '|' + key)[:12]}",
                        topic=topic, intent_type="explain",
                        trigger_pattern=f"{topic} {cur_section} {key} {val[:80]}",
                        target_kind="direct_answer",
                        payload={"answer": f"**{key}** ({topic}): {val}"},
                        est_latency_ms=8.0, token_cost=24,
                        source_path=bundle.source_path, source_hash=bundle.source_hash,
                    ))
                    # Detect CLI/tool command in value
                    mc = _INLINE_CMD_RE.search(val)
                    if mc and any(k in key.lower() for k in ("command", "cli", "run", "build", "test", "install", "flag")):
                        edges.append(ActionEdge(
                            id=f"e_{sha256_text(bundle.source_path + '|tool|' + key)[:12]}",
                            topic=topic, intent_type="tool",
                            trigger_pattern=f"run command {key} {topic} {val}",
                            target_kind="tool_template",
                            payload={"tool": "suggest_command", "command": mc.group(1), "description": f"{key}: {val}"},
                            est_latency_ms=10.0, token_cost=24,
                            source_path=bundle.source_path, source_hash=bundle.source_hash,
                        ))

        # Compile section-level `explain` edges from non-empty prose paragraphs
        for sec, lines in section_lines.items():
            prose = " ".join(ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("```") and not ln.strip().startswith("-"))
            prose = re.sub(r"\s+", " ", prose).strip()
            if len(prose) >= 25:
                snippet = prose[:380]
                facts.append(FactAtom(
                    id=f"f_{sha256_text(bundle.source_path + '|secf|' + sec)[:12]}",
                    topic=topic, subject=sec, relation="is", object=snippet[:260],
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                    source_mtime_ns=bundle.source_mtime_ns,
                ))
                edges.append(ActionEdge(
                    id=f"e_{sha256_text(bundle.source_path + '|sec|' + sec)[:12]}",
                    topic=topic, intent_type="explain",
                    trigger_pattern=f"explain what is {topic} {sec} {snippet[:140]}",
                    target_kind="direct_answer",
                    payload={"answer": f"**{sec}** ({topic}): {snippet}"},
                    est_latency_ms=10.0, token_cost=48,
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                ))

        # Compile fenced Python snippets containing `def ...` + `assert ...` into verified Macros!
        for idx, block in enumerate(_PY_BLOCK_RE.findall(bundle.content)):
            block = block.strip()
            if "def " not in block or "assert " not in block:
                continue
            try:
                bt = ast.parse(block)
            except SyntaxError:
                continue
            fns = [n for n in bt.body if isinstance(n, ast.FunctionDef)]
            if not fns:
                continue
            fn = fns[0]
            arg_names = [a.arg for a in fn.args.args]
            doc = (ast.get_docstring(fn) or "").strip()
            code_lines = [ln for ln in block.splitlines() if not ln.strip().startswith("assert ")]
            test_lines = [ln.strip() for ln in block.splitlines() if ln.strip().startswith("assert ")]
            fn_code = "\n".join(code_lines).strip()
            self_test = "\n".join(test_lines).strip()
            ok, _ = self.verifier.verify_primitive(fn_code, self_test)
            if ok:
                mid = f"m_{sha256_text(bundle.source_path + '|pyblk|' + fn.name + '|' + str(idx))[:12]}"
                desc = doc or f"Verified helper `{fn.name}({', '.join(arg_names)})` from {topic}"
                macros.append(CompiledMacro(
                    id=mid, name=fn.name, description=desc, arg_names=arg_names,
                    code=fn_code, self_test=self_test,
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                ))
                edges.append(ActionEdge(
                    id=f"e_{sha256_text(bundle.source_path + '|mexec|' + fn.name)[:12]}",
                    topic=topic, intent_type="execute",
                    trigger_pattern=f"compute calculate convert evaluate {fn.name} {topic} {desc}",
                    target_kind="macro",
                    payload={"macro_id": mid, "macro_name": fn.name, "arg_names": arg_names},
                    est_latency_ms=10.0, token_cost=0,
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                ))
                self.store.verbatim.put(fn.name, f"def {fn.name}({', '.join(arg_names)}) ({bundle.source_path})", kind="macro", source_hash=bundle.source_hash)
                vb_count += 1

        return facts, edges, macros, vb_count

    def _compile_with_tiny_core(
        self,
        bundle: ResearchBundle,
        topic: str,
    ) -> tuple[list[FactAtom], list[ActionEdge], list[CompiledMacro]]:
        """Optional neural compilation pass when a local 0.5B-1.5B Tiny Core is attached."""
        if self.tiny_core is None:
            return [], [], []
        obj = self.tiny_core.complete_json(
            _NEURAL_COMPILER_SYSTEM,
            f"Source: {bundle.source_path}\nTopic hint: {topic}\n\nContent:\n{bundle.content[:6000]}",
            max_tokens=1024,
        )
        if not isinstance(obj, dict):
            return [], [], []
        out_topic = str(obj.get("topic") or topic)[:64]
        facts: list[FactAtom] = []
        edges: list[ActionEdge] = []
        macros: list[CompiledMacro] = []

        for f in (obj.get("facts") or [])[:12]:
            if not isinstance(f, dict):
                continue
            subj = str(f.get("subject") or "").strip()[:120]
            rel = str(f.get("relation") or "is").strip()[:64]
            val = str(f.get("object") or "").strip()[:260]
            if subj and val:
                facts.append(FactAtom(
                    id=f"f_{sha256_text(bundle.source_path + '|nc|' + subj + '|' + val)[:12]}",
                    topic=out_topic, subject=subj, relation=rel, object=val,
                    preconditions=str(f.get("preconditions") or "")[:120],
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                    source_mtime_ns=bundle.source_mtime_ns,
                ))

        for e in (obj.get("edges") or [])[:10]:
            if not isinstance(e, dict):
                continue
            itype = str(e.get("intent_type") or "explain").lower()
            if itype not in ("explain", "diagnose", "execute", "compose", "tool"):
                itype = "explain"
            tkind = str(e.get("target_kind") or "direct_answer").lower()
            if tkind not in ("direct_answer", "tool_template", "macro", "subgoal"):
                tkind = "direct_answer"
            trig = str(e.get("trigger_pattern") or "").strip()[:220]
            payload = e.get("payload") if isinstance(e.get("payload"), dict) else {}
            if trig and payload:
                edges.append(ActionEdge(
                    id=f"e_{sha256_text(bundle.source_path + '|ne|' + itype + '|' + trig)[:12]}",
                    topic=out_topic, intent_type=itype, trigger_pattern=trig, target_kind=tkind,
                    payload=payload, est_latency_ms=15.0, token_cost=48,
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                ))

        for m in (obj.get("macros") or [])[:4]:
            if not isinstance(m, dict):
                continue
            name = re.sub(r"[^a-zA-Z0-9_]", "", str(m.get("name") or ""))[:64]
            code = str(m.get("code") or "").strip()
            st = str(m.get("self_test") or "").strip()
            if not name or not code or not st:
                continue
            ok, _ = self.verifier.verify_primitive(code, st)
            if ok:
                mid = f"m_{sha256_text(bundle.source_path + '|nm|' + name)[:12]}"
                arg_names = [str(a) for a in (m.get("arg_names") or [])][:8]
                desc = str(m.get("description") or name)[:200]
                macros.append(CompiledMacro(
                    id=mid, name=name, description=desc, arg_names=arg_names,
                    code=code, self_test=st,
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                ))
                edges.append(ActionEdge(
                    id=f"e_{sha256_text(bundle.source_path + '|nme|' + name)[:12]}",
                    topic=out_topic, intent_type="execute",
                    trigger_pattern=f"compute calculate execute {name} {out_topic} {desc}",
                    target_kind="macro",
                    payload={"macro_id": mid, "macro_name": name, "arg_names": arg_names},
                    est_latency_ms=10.0, token_cost=0,
                    source_path=bundle.source_path, source_hash=bundle.source_hash,
                ))

        return facts, edges, macros

    def _compile_code_source(
        self,
        bundle: ResearchBundle,
        topic: str,
    ) -> tuple[list[FactAtom], list[ActionEdge], list[CompiledMacro], int]:
        """Lightweight structural compiler for JS/TS/CUDA/C++ sources (avoids Markdown regex mangling)."""
        facts: list[FactAtom] = []
        edges: list[ActionEdge] = []
        vb_count = 0
        fn_re = re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class|__global__\s+void|struct)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)\n]{0,80}\))?")
        syms: list[str] = []
        for ln in bundle.content.splitlines():
            m = fn_re.match(ln.strip())
            if m:
                name = m.group(1)
                sig = f"{name}{m.group(2) or ''}"
                if name not in syms:
                    syms.append(name)
                    self.store.verbatim.put(name, f"{sig} ({bundle.source_path})", kind="symbol", source_hash=bundle.source_hash)
                    vb_count += 1
                    facts.append(FactAtom(
                        id=f"f_{sha256_text(bundle.source_path + '|sym|' + name)[:12]}",
                        topic=topic, subject=name, relation="defined_in", object=f"{bundle.source_path} ({sig})",
                        source_path=bundle.source_path, source_hash=bundle.source_hash,
                        source_mtime_ns=bundle.source_mtime_ns,
                    ))
                if len(syms) >= 12:
                    break
        if syms:
            summary = f"`{bundle.source_path}` defines: " + ", ".join(f"`{s}`" for s in syms[:10])
            edges.append(ActionEdge(
                id=f"e_{sha256_text(bundle.source_path + '|code_exp')[:12]}",
                topic=topic, intent_type="explain",
                trigger_pattern=f"explain {topic} {bundle.source_path} {' '.join(syms[:8])}",
                target_kind="direct_answer",
                payload={"answer": summary},
                est_latency_ms=10.0, token_cost=40,
                source_path=bundle.source_path, source_hash=bundle.source_hash,
            ))
        return facts, edges, [], vb_count

    def compile_bundle(self, bundle: ResearchBundle) -> CompileReport:
        """Compile one verified ResearchBundle into all 4 fast-recall structures atomically."""
        t0 = time.perf_counter()
        topic = bundle.topic_hint or Path(bundle.source_path).stem or "knowledge"

        # Clear any prior compiled entries for this source before re-compiling fresh truth
        self.store.invalidate_source(bundle.source_path)

        low = bundle.source_path.lower()
        if low.endswith(".py"):
            facts, edges, macros, vb_added = self._compile_python_source(bundle, topic)
        elif low.endswith((".js", ".ts", ".cu", ".cuh", ".c", ".cpp", ".h", ".hpp")):
            facts, edges, macros, vb_added = self._compile_code_source(bundle, topic)
        elif low.endswith((".md", ".txt", ".rst")) or low.startswith(("http://", "https://")):
            facts, edges, macros, vb_added = self._compile_markdown_or_text(bundle, topic)
        else:
            facts, edges, macros, vb_added = [], [], [], 0

        # Optional Tiny-Core neural compilation pass (adds semantic multi-path edges/macros)
        n_facts, n_edges, n_macros = self._compile_with_tiny_core(bundle, topic)
        facts.extend(n_facts)
        edges.extend(n_edges)
        macros.extend(n_macros)

        # Guarantee at least a compact source-summary fact so the source is always indexed
        if not facts and bundle.content.strip():
            first_line = " ".join(bundle.content.strip().splitlines()[:2])[:240]
            facts.append(FactAtom(
                id=f"f_{sha256_text(bundle.source_path + '|summary')[:12]}",
                topic=topic, subject=topic, relation="summary", object=first_line,
                source_path=bundle.source_path, source_hash=bundle.source_hash,
                source_mtime_ns=bundle.source_mtime_ns,
            ))

        self.store.register_source(
            bundle.source_path, bundle.source_hash, bundle.source_mtime_ns, bundle.raw_bytes
        )
        f_cnt = self.store.upsert_facts(facts)
        e_cnt = self.store.upsert_edges(edges)
        m_cnt = self.store.upsert_macros(macros)
        self.store.save_memory()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CompileReport(
            source_path=bundle.source_path,
            topic=topic,
            facts_added=f_cnt,
            edges_added=e_cnt,
            macros_added=m_cnt,
            verbatim_added=vb_added,
            raw_bytes=bundle.raw_bytes,
            compile_ms=round(elapsed_ms, 2),
        )
