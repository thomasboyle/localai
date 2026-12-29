"""CoreEngine Runtime — Epistemic Gate -> Research -> Multi-Path Compile -> Fast Execution.

Runs end-to-end on Mac M4 Pro today (with optional tiny 0.5B-1.5B OpenAI-compatible
llama-server/MLX core OR standalone deterministic synthesis), and prepares the exact
runtime contract for the GP104 CUDA port.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from .compiler import CompileReport, MultiPathCompiler, ResearchBundle, TinyCoreProtocol, _RSL
from .embeddings import LocalEncoder
from .mlx_finetune import DatasetExportSummary, export_mlx_dataset, run_mlx_lora
from .neural_core import EpistemicValueNet, MicroLoRABank, ParallelToolDecoder, extract_epistemic_features
from .path_solver import PathDecision, PathSolver, classify_intent
from .store import CompiledMacro, CompiledStore


_SKIP_DIRS = frozenset({".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".agent", "dist", "build"})
_READABLE_EXTS = frozenset({".py", ".md", ".txt", ".json", ".js", ".ts", ".yaml", ".yml", ".toml", ".cfg", ".ini"})
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_NUM_RE = re.compile(r"(?<![a-zA-Z0-9_])-?\d+(?:\.\d+)?(?![a-zA-Z0-9_])")
_LIST_RE = re.compile(r"\[[^\]]+\]")
_QUOTED_RE = re.compile(r"""['"]([^'"]{1,120})['"]""")


class OpenAITinyCore:
    """Thin sync client for any local 0.5B-1.5B OpenAI-compatible server (MLX-LM or llama-server)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8081/v1", model: str = "local", timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)

    def _post(self, system: str, user: str, *, temperature: float, max_tokens: int) -> tuple[str, int]:
        import httpx
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none",
            "reasoning_budget": 128,
        }
        resp = httpx.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        content = str(msg.get("content") or "")
        _, cleaned = _RSL.split_think(content)
        toks = int((data.get("usage") or {}).get("completion_tokens") or max(1, len(cleaned) // 4))
        return cleaned, toks

    def complete_json(self, system: str, user: str, *, max_tokens: int = 1024) -> dict[str, Any] | None:
        try:
            text, _ = self._post(system, user, temperature=0.1, max_tokens=max_tokens)
            return _RSL.extract_json_object(text)
        except Exception:
            return None

    def synthesize(self, system: str, user: str, *, max_tokens: int = 512) -> tuple[str, int]:
        return self._post(system, user, temperature=0.2, max_tokens=max_tokens)


class WorkspaceResearcher:
    """Finds and loads the highest-relevance workspace sources when the Epistemic Gate misses."""

    def research(self, query: str, workspace: Path | str, *, max_files: int = 3) -> list[ResearchBundle]:
        ws = Path(workspace)
        if not ws.is_dir():
            return []
        q_terms = {w for w in _WORD_RE.findall((query or "").lower()) if len(w) >= 3}
        if not q_terms:
            return []

        scored: list[tuple[float, Path, str]] = []
        for root, dirs, files in os.walk(ws):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
            for fn in files:
                p = Path(root) / fn
                if p.suffix.lower() not in _READABLE_EXTS:
                    continue
                try:
                    if p.stat().st_size > 256_000:
                        continue
                except OSError:
                    continue
                rel = str(p.relative_to(ws)).replace("\\", "/")
                name_low = rel.lower()
                score = sum(3.0 for t in q_terms if t in name_low)
                try:
                    head = p.read_text(encoding="utf-8", errors="replace")[:8000].lower()
                except OSError:
                    continue
                score += sum(1.0 for t in q_terms if t in head)
                if score > 0:
                    scored.append((score, p, rel))

        scored.sort(key=lambda x: (-x[0], x[2]))
        bundles: list[ResearchBundle] = []
        for _, p, rel in scored[:max_files]:
            try:
                bundles.append(ResearchBundle.from_file(p, rel_path=rel))
            except OSError:
                continue
        return bundles


@dataclass
class EngineResponse:
    answer: str
    route: str
    intent: str
    was_cold: bool
    recall_ms: float
    total_ms: float
    tokens_used: int
    decision_reason: str
    predicted_accuracy: float
    research_files: list[str] = field(default_factory=list)
    compile_reports: list[dict[str, Any]] = field(default_factory=list)
    invalidated_sources: list[str] = field(default_factory=list)
    macro_used: str = ""
    tool_template: dict[str, Any] | None = None
    parallel_decode: dict[str, Any] | None = None
    micro_lora_cluster: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_macro_args(query: str, arg_names: list[str]) -> list[str] | None:
    """Extract Python literal arguments matching `arg_names` from a natural-language query."""
    n = len(arg_names)
    if n == 0:
        return []

    # 1. Explicit `name=value` pairs (e.g. `principal=1000 rate=0.05 years=3`)
    named: list[str] = []
    for name in arg_names:
        m = re.search(rf"\b{re.escape(name)}\s*=\s*(\[[^\]]+\]|'[^']*'|\"[^\"]*\"|-?\d+(?:\.\d+)?)", query, re.I)
        if m:
            named.append(m.group(1))
    if len(named) == n:
        return named

    # 2. List literals + numbers + quoted strings in order
    list_hits = _LIST_RE.findall(query)
    if n == 1 and list_hits:
        return [list_hits[0]]

    # Remove list spans before scanning standalone numbers
    scrubbed = _LIST_RE.sub(" ", query)
    nums = _NUM_RE.findall(scrubbed)
    if list_hits and len(list_hits) + len(nums) >= n:
        combined = list_hits + nums
        return combined[:n]
    if len(nums) >= n:
        return nums[:n]

    quoted = _QUOTED_RE.findall(query)
    if len(quoted) >= n:
        return [repr(q) for q in quoted[:n]]

    return None


class CoreEngine:
    """Phase 1+2 NEXUS Engine: Epistemic Gate + Active Research + Multi-Path Compiler + Micro-LoRAs + Parallel Tool FSM."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        store_dir: Path | str | None = None,
        encoder: LocalEncoder | None = None,
        tiny_core: TinyCoreProtocol | None = None,
        researcher: WorkspaceResearcher | None = None,
        solver: PathSolver | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.store = CompiledStore(store_dir or (self.workspace / ".agent" / "engine"), encoder=encoder)
        self.tiny_core = tiny_core
        self.verifier = _RSL.SandboxedVerifier(timeout_s=5.0)
        self.compiler = MultiPathCompiler(self.store, tiny_core=tiny_core, verifier=self.verifier)
        self.researcher = researcher or WorkspaceResearcher()
        self.solver = solver or PathSolver()
        self.epistemic_net_path = self.store.root / "epistemic_net.npz"
        self.epistemic_net = EpistemicValueNet.load(self.epistemic_net_path)
        self.micro_loras = MicroLoRABank(self.store.root / "micro_loras", dim=self.store.encoder.dim, default_rank=8)
        self.tool_decoder = ParallelToolDecoder(block_size=4)

    def close(self) -> None:
        try:
            self.epistemic_net.save(self.epistemic_net_path)
        finally:
            self.store.close()

    def consolidate_hot_clusters(self, *, min_facts: int = 1, rank: int = 8) -> dict[str, Any]:
        """Consolidate compiled topic clusters into compact rank-r Micro-LoRA muscle-memory adapters."""
        by_topic: dict[str, list[Any]] = {}
        for f in self.store._facts:
            by_topic.setdefault(f.topic, []).append(f)
        consolidated: list[dict[str, Any]] = []
        for topic, facts in sorted(by_topic.items()):
            if len(facts) < min_facts:
                continue
            keys = self.store.encoder.embed([f"{f.topic} {f.subject} {f.relation}" for f in facts])
            vals = self.store.encoder.embed([f"{f.topic} {f.render()}" for f in facts])
            ad = self.micro_loras.consolidate_cluster(
                topic, keys, vals, base_M=self.store.fast_memory.M, rank=rank
            )
            consolidated.append({
                "cluster_id": ad.cluster_id,
                "rank": ad.rank,
                "concepts": ad.concept_count,
                "bytes": ad.nbytes(),
            })
        return {"consolidated": consolidated, "bank_stats": self.micro_loras.stats()}

    def export_mlx_specialization(self, output_dir: Path | str | None = None) -> DatasetExportSummary:
        out = Path(output_dir) if output_dir else (self.store.root / "mlx_dataset")
        return export_mlx_dataset(self.store, out)

    def _run_macro(self, macro: CompiledMacro, query: str) -> tuple[bool, str, float]:
        args = _extract_macro_args(query, macro.arg_names)
        if args is None:
            return False, f"could not extract {len(macro.arg_names)} arg(s) {macro.arg_names} from query", 0.0
        for a in args:
            if _RSL.check_safe_ast(f"__a = ({a})") is not None:
                return False, f"unsafe argument literal: {a}", 0.0
        t0 = time.perf_counter()
        call_args = ", ".join(args)
        driver = (
            "import json\n"
            f"{macro.code}\n\n"
            f"__res = {macro.name}({call_args})\n"
            "print('__ENG_MACRO__' + json.dumps({'repr': repr(__res)}))\n"
        )
        res = self.verifier.run_python(driver, skip_ast=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not res.ok:
            return False, res.error, elapsed_ms
        for ln in reversed(res.stdout.splitlines()):
            if ln.startswith("__ENG_MACRO__"):
                val = json.loads(ln[len("__ENG_MACRO__"):])["repr"]
                return True, f"`{macro.name}({call_args})` = `{val}`", elapsed_ms
        return False, "macro produced no output", elapsed_ms

    def _synthesize_from_compiled(self, query: str, decision: PathDecision) -> tuple[str, int]:
        # Direct edge answer payload -> near-zero latency when no tiny core is needed!
        if decision.selected_edge and decision.selected_edge.target_kind == "direct_answer":
            direct = str(decision.selected_edge.payload.get("answer") or "").strip()
            if direct and self.tiny_core is None:
                return direct, 0
            if direct and self.tiny_core is not None:
                facts_txt = "\n".join(f"- {f.render()}" for f in decision.supporting_facts[:4])
                ans, toks = self.tiny_core.synthesize(
                    "Answer concisely using ONLY the verified compiled knowledge below.",
                    f"Question: {query}\n\nCompiled path answer:\n{direct}\n\nSupporting facts:\n{facts_txt}",
                    max_tokens=256,
                )
                return (ans or direct), toks

        if self.tiny_core is not None and decision.supporting_facts:
            facts_txt = "\n".join(f"- {f.render()}" for f in decision.supporting_facts[:6])
            vb_txt = "\n".join(f"- {v['key']}: {v['value']}" for v in decision.verbatim_hits[:4])
            ans, toks = self.tiny_core.synthesize(
                "Answer concisely and accurately using ONLY the verified compiled facts below.",
                f"Question: {query}\n\nVerified facts:\n{facts_txt}\n\nExact symbols:\n{vb_txt}",
                max_tokens=320,
            )
            if ans:
                return ans, toks

        # Crisp deterministic fallback when running purely offline without an LLM server
        lines: list[str] = []
        for f in decision.supporting_facts[:5]:
            lines.append(f"- {f.render()}")
        for v in decision.verbatim_hits[:3]:
            entry = f"- {v['key']}: {v['value']}"
            if entry not in lines:
                lines.append(entry)
        return ("\n".join(lines) if lines else "No verified knowledge found for this request."), 0

    def ask(self, query: str) -> EngineResponse:
        t0 = time.perf_counter()
        intent = classify_intent(query)

        # Step 1: Freshness check (auto-invalidates changed workspace files)
        invalidated = self.store.check_and_invalidate_stale(self.workspace)

        # Step 2: Sub-millisecond Hybrid Recall + Hot-Swap Micro-LoRA Check + Shortest-Path / VoC Solve
        recall = self.store.recall(query, intent=intent)
        q_vec = self.store.encoder.embed_one(query)
        hot_adapter, _ = self.micro_loras.route(q_vec)
        micro_lora_cluster = hot_adapter.cluster_id if hot_adapter is not None else ""
        if hot_adapter is not None:
            recall.fast_memory_vec = hot_adapter.apply(q_vec, base_M=self.store.fast_memory.M)

        initial_feats = extract_epistemic_features(query, intent, recall)
        decision = self.solver.select(query, recall, self.store, epistemic_net=self.epistemic_net)

        was_cold = False
        research_files: list[str] = []
        compile_reports: list[dict[str, Any]] = []

        # Step 3: Epistemic Miss -> Autonomous Research -> Verify -> Multi-Path Compile -> Re-Solve!
        if decision.route in ("FULL_RESEARCH_AND_COMPILE", "MICRO_RESEARCH"):
            was_cold = True
            bundles = self.researcher.research(query, self.workspace, max_files=3)
            for b in bundles:
                research_files.append(b.source_path)
                cr = self.compiler.compile_bundle(b)
                compile_reports.append(asdict(cr))
            if bundles:
                recall = self.store.recall(query, intent=intent)
                decision = self.solver.select(query, recall, self.store, epistemic_net=self.epistemic_net)

        # Step 4: Execute the winning path & calibrate empirical (wins, latency_ms)
        answer = ""
        tokens_used = 0
        macro_used = ""
        tool_template: dict[str, Any] | None = None
        parallel_decode: dict[str, Any] | None = None
        route_ok = False

        if decision.route == "EXECUTE_MACRO" and decision.selected_macro is not None:
            ok, out, m_ms = self._run_macro(decision.selected_macro, query)
            route_ok = ok
            self.store.record_outcome("macro", decision.selected_macro.id, ok=ok, latency_ms=m_ms)
            if decision.selected_edge is not None:
                self.store.record_outcome("edge", decision.selected_edge.id, ok=ok, latency_ms=m_ms)
            if ok:
                answer = out
                macro_used = decision.selected_macro.name
            else:
                answer, tokens_used = self._synthesize_from_compiled(query, decision)
                route_ok = bool(answer and "No verified knowledge" not in answer)

        elif decision.route == "EXECUTE_TOOL_TEMPLATE" and decision.selected_edge is not None:
            tool_template = dict(decision.selected_edge.payload)
            tname = str(tool_template.get("tool") or "run_command")
            targs = {k: v for k, v in tool_template.items() if k != "tool"}
            schema = {k: type(v).__name__ for k, v in targs.items()}
            pdec = self.tool_decoder.encode_tool_call(tname, schema, targs)
            parallel_decode = pdec.to_dict()
            cmd = tool_template.get("command") or tname
            desc = tool_template.get("description") or ""
            answer = f"Compiled action: `{cmd}`" + (f" — {desc}" if desc else "")
            route_ok = pdec.valid
            self.store.record_outcome("edge", decision.selected_edge.id, ok=route_ok, latency_ms=decision.est_latency_ms)

        else:
            answer, tokens_used = self._synthesize_from_compiled(query, decision)
            route_ok = bool(answer and "No verified knowledge" not in answer)
            if decision.selected_edge is not None:
                self.store.record_outcome(
                    "edge", decision.selected_edge.id, ok=route_ok, latency_ms=(time.perf_counter() - t0) * 1000.0
                )
            for fa in decision.supporting_facts[:3]:
                self.store.record_outcome("fact", fa.id, ok=route_ok, latency_ms=0.0)

        # Online self-calibration of EpistemicValueNet (<0.2 ms)
        self.epistemic_net.update_online(
            initial_feats, known=(not was_cold and route_ok), route=decision.route, route_ok=route_ok
        )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return EngineResponse(
            answer=answer,
            route=decision.route,
            intent=intent,
            was_cold=was_cold,
            recall_ms=recall.recall_ms,
            total_ms=round(total_ms, 2),
            tokens_used=tokens_used,
            decision_reason=decision.reason,
            predicted_accuracy=decision.predicted_accuracy,
            research_files=research_files,
            compile_reports=compile_reports,
            invalidated_sources=invalidated,
            macro_used=macro_used,
            tool_template=tool_template,
            parallel_decode=parallel_decode,
            micro_lora_cluster=micro_lora_cluster,
        )


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEXUS Phase 1 Neural Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ask = sub.add_parser("ask", help="Query the engine (cold research+compile on miss, fast recall on hit)")
    p_ask.add_argument("query")
    p_ask.add_argument("--workspace", default=".")
    p_ask.add_argument("--url", default="", help="Optional local 0.5B-1.5B OpenAI-compatible server URL")

    p_st = sub.add_parser("status", help="Show compiled memory & compression statistics")
    p_st.add_argument("--workspace", default=".")

    p_bm = sub.add_parser("benchmark", help="Run the Mac M4 Pro Phase 1 proof benchmark")
    p_bm.add_argument("--hashed", action="store_true", help="Force pure-NumPy hashed encoder instead of ONNX")

    p_bm2 = sub.add_parser("benchmark-p2", help="Run the Mac M4 Pro Phase 2 neural specialization benchmark")
    p_bm2.add_argument("--hashed", action="store_true", help="Force pure-NumPy hashed encoder instead of ONNX")

    p_con = sub.add_parser("consolidate", help="Consolidate hot compiled clusters into rank-8 Micro-LoRA adapters")
    p_con.add_argument("--workspace", default=".")
    p_con.add_argument("--rank", type=int, default=8)

    p_fe = sub.add_parser("finetune-export", help="Export verified Phase 2 JSONL dataset for Apple M4 Pro MLX LoRA")
    p_fe.add_argument("--workspace", default=".")
    p_fe.add_argument("--out", default="")

    p_fm = sub.add_parser("finetune-mlx", help="Run Apple M4 Pro MLX LoRA specialization on exported dataset")
    p_fm.add_argument("--workspace", default=".")
    p_fm.add_argument("--model", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    p_fm.add_argument("--iters", type=int, default=200)
    p_fm.add_argument("--rank", type=int, default=8)

    p_vp = sub.add_parser("vram-plan", help="Show 8 GiB GP104 VRAM residency & throughput plan")
    p_vp.add_argument("--tiny-core-b", type=float, default=1.5)
    p_vp.add_argument("--vectors", type=int, default=50000)

    p_ex = sub.add_parser("export-gp104", help="Export 32B-aligned NXGP binary pack for GP104 CUDA kernels")
    p_ex.add_argument("--workspace", default=".")
    p_ex.add_argument("--out", default="")

    p_sv = sub.add_parser("serve", help="Run drop-in OpenAI-compatible NEXUS HTTP/SSE server")
    p_sv.add_argument("--workspace", default=".")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8091)
    p_sv.add_argument("--url", default="", help="Optional 0.5B-1.5B Tiny Core OpenAI URL")

    args = parser.parse_args(argv)

    if args.cmd == "vram-plan":
        from .gp104 import plan_gp104_vram
        print(json.dumps(plan_gp104_vram(tiny_core_params_b=args.tiny_core_b, num_vectors=args.vectors).to_dict(), indent=2))
        return 0

    if args.cmd == "benchmark":
        from .benchmark import run_phase1_benchmark
        rep = run_phase1_benchmark(force_hashed=args.hashed)
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "benchmark-p2":
        from .benchmark import run_phase2_benchmark
        rep = run_phase2_benchmark(force_hashed=args.hashed)
        print(json.dumps(rep, indent=2))
        return 0

    tiny = OpenAITinyCore(base_url=args.url) if getattr(args, "url", "") else None
    eng = CoreEngine(args.workspace, tiny_core=tiny)
    try:
        if args.cmd == "status":
            st = eng.store.storage_stats()
            st["epistemic_net_updates"] = eng.epistemic_net.updates
            st["micro_loras"] = eng.micro_loras.stats()
            print(json.dumps(st, indent=2))
            return 0
        if args.cmd == "consolidate":
            print(json.dumps(eng.consolidate_hot_clusters(rank=args.rank), indent=2))
            return 0
        if args.cmd == "finetune-export":
            summary = eng.export_mlx_specialization(args.out or None)
            print(json.dumps(summary.to_dict(), indent=2))
            return 0
        if args.cmd == "finetune-mlx":
            summary = eng.export_mlx_specialization()
            res = run_mlx_lora(
                model_repo=args.model,
                data_dir=summary.output_dir,
                adapter_dir=eng.store.root / "mlx_adapter",
                iters=args.iters,
                lora_rank=args.rank,
            )
            print(json.dumps({"dataset": summary.to_dict(), "mlx_lora": res}, indent=2))
            return 0 if res.get("ok") else 1
        if args.cmd == "export-gp104":
            from .gp104 import export_gp104_pack
            out_path = args.out or str(eng.store.root / "nexus_gp104.bin")
            print(json.dumps(export_gp104_pack(eng, out_path), indent=2))
            return 0
        if args.cmd == "serve":
            from .server import serve_nexus
            srv = serve_nexus(eng, host=args.host, port=args.port)
            print(f"[nexus] serving OpenAI-compatible API on http://{args.host}:{args.port}/v1", flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
            return 0
        res = eng.ask(args.query)
        print(json.dumps(res.to_dict(), indent=2))
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(_cli_main())
