"""PathSolver — sub-millisecond Value-of-Computation (VoC) & Dijkstra shortest-path planner.

Evaluates compiled candidate routes over the Action-Path Graph and picks the path
minimizing expected cost:
    Cost(pi) = (1 - P_hat(correct | pi)) + alpha * (latency_ms / 1000) + gamma * (tokens / 1000)

Routes:
  - EXECUTE_MACRO:           run a verified executable micro-tool (~1-5 ms, 0 LLM tokens)
  - EXECUTE_TOOL_TEMPLATE:   run a pre-compiled exact tool call directly (0 exploration steps)
  - DIRECT_COMPILED_ANSWER:  answer immediately from fresh compiled Fact Atoms / answer edge
  - MICRO_RESEARCH:          partial compiled hit — research only the missing delta
  - FULL_RESEARCH_AND_COMPILE: epistemic miss — trigger full research -> verify -> multi-path compile
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import re
from typing import Any

from .store import ActionEdge, CompiledMacro, CompiledStore, FactAtom, RecallResult


_DIAGNOSE_RE = re.compile(r"\b(error|fail|failed|failing|bug|crash|exception|traceback|fix|broken|why does|diagnos|timeout|status\s*\d{3})\b", re.I)
_EXECUTE_RE = re.compile(r"\b(calculate|compute|convert|evaluate|solve|parse|format|hash|sum|count|run|execute|what is\s+\d)\b", re.I)
_TOOL_RE = re.compile(r"\b(read|open|list|grep|search|find file|check file|inspect|diff|git)\b", re.I)
_COMPOSE_RE = re.compile(r"\b(build|create|implement|write|generate|combine|integrate|migrate|configure)\b", re.I)


def classify_intent(query: str) -> str:
    """Fast deterministic intent classifier mapping a request to canonical path types."""
    q = query or ""
    if _DIAGNOSE_RE.search(q):
        return "diagnose"
    if _EXECUTE_RE.search(q):
        return "execute"
    if _TOOL_RE.search(q):
        return "tool"
    if _COMPOSE_RE.search(q):
        return "compose"
    return "explain"


@dataclass
class PathDecision:
    route: str
    intent: str
    cost: float
    predicted_accuracy: float
    est_latency_ms: float
    est_tokens: int
    reason: str
    selected_edge: ActionEdge | None = None
    selected_macro: CompiledMacro | None = None
    chain_edges: list[ActionEdge] = field(default_factory=list)
    supporting_facts: list[FactAtom] = field(default_factory=list)
    verbatim_hits: list[dict[str, Any]] = field(default_factory=list)


class PathSolver:
    """Computes the fastest, cheapest, highest-confidence execution path in <1 ms."""

    def __init__(
        self,
        *,
        alpha_latency: float = 0.08,
        gamma_tokens: float = 0.04,
        confidence_threshold: float = 0.44,
        micro_research_threshold: float = 0.30,
    ) -> None:
        self.alpha_latency = float(alpha_latency)
        self.gamma_tokens = float(gamma_tokens)
        self.confidence_threshold = float(confidence_threshold)
        self.micro_research_threshold = float(micro_research_threshold)

    def _voc_cost(self, pred_acc: float, latency_ms: float, tokens: int) -> float:
        risk = max(0.0, 1.0 - min(1.0, pred_acc))
        return round(
            risk + self.alpha_latency * (latency_ms / 1000.0) + self.gamma_tokens * (tokens / 1000.0),
            4,
        )

    def _shortest_chain(self, store: CompiledStore, start_edge: ActionEdge, max_hops: int = 3) -> list[ActionEdge] | None:
        """Dijkstra over `subgoal` edges to find the minimum-cost multi-hop path to a terminal action."""
        if start_edge.target_kind != "subgoal":
            return [start_edge]
        pq: list[tuple[float, int, str, list[ActionEdge]]] = [(start_edge.est_latency_ms, 1, start_edge.next_topic, [start_edge])]
        visited: set[str] = {start_edge.topic.lower()}
        while pq:
            lat, hops, cur_topic, path = heapq.heappop(pq)
            if not cur_topic or hops > max_hops:
                continue
            key = cur_topic.lower()
            if key in visited:
                continue
            visited.add(key)
            for nxt in store.edges_for_topic(cur_topic):
                new_path = path + [nxt]
                if nxt.target_kind != "subgoal":
                    return new_path
                heapq.heappush(pq, (lat + nxt.est_latency_ms, hops + 1, nxt.next_topic, new_path))
        return None

    def select(
        self,
        query: str,
        recall: RecallResult,
        store: CompiledStore,
        *,
        epistemic_net: Any = None,
    ) -> PathDecision:
        intent = classify_intent(query)
        facts = [s.item for s in recall.facts]
        candidates: list[PathDecision] = []

        # Optional calibrated Phase 2 neural prior once EpistemicValueNet has trained (>= 10 updates)
        neural_p_know: float | None = None
        neural_route_probs: dict[str, float] = {}
        if epistemic_net is not None and getattr(epistemic_net, "updates", 0) >= 10:
            from .neural_core import extract_epistemic_features
            feats = extract_epistemic_features(query, intent, recall)
            neural_p_know, neural_route_probs = epistemic_net.predict(feats)

        # 1. Direct verified Macro candidates (deterministic, 0 LLM tokens, ~1-5 ms!)
        q_low = (query or "").lower()
        for sm in recall.macros:
            mc: CompiledMacro = sm.item
            exact_name = mc.name.lower() in q_low
            if exact_name or intent == "execute" or sm.score >= 0.48:
                acc = min(0.99, sm.score * (0.55 + 0.50 * mc.empirical_accuracy) + (0.25 if exact_name else 0.0))
                if intent == "execute":
                    acc = min(0.99, acc + 0.08 * sm.score)
                cost = self._voc_cost(acc, mc.avg_latency_ms, 0)
                candidates.append(PathDecision(
                    route="EXECUTE_MACRO",
                    intent=intent,
                    cost=cost,
                    predicted_accuracy=round(acc, 4),
                    est_latency_ms=mc.avg_latency_ms,
                    est_tokens=0,
                    reason=f"compiled verified macro `{mc.name}` (score={sm.score:.2f}, win_rate={mc.empirical_accuracy:.2f})",
                    selected_macro=mc,
                    supporting_facts=facts[:4],
                    verbatim_hits=recall.verbatim_hits,
                ))

        # 2. Compiled Action-Path Graph edges (single-hop or Dijkstra multi-hop)
        for se in recall.edges:
            ed: ActionEdge = se.item
            chain = self._shortest_chain(store, ed)
            if not chain:
                continue
            terminal = chain[-1]
            total_lat = sum(e.est_latency_ms for e in chain)
            total_tok = sum(e.token_cost for e in chain)
            chain_emp = 1.0
            for e in chain:
                chain_emp *= e.empirical_accuracy
            match_boost = 0.12 * se.score if ed.intent_type == intent else 0.0
            # Multiplicatively gated by retrieval relevance so weak scores cannot pass the Epistemic Gate
            acc = min(0.98, se.score * (0.50 + 0.55 * chain_emp) + match_boost)

            if terminal.target_kind == "macro":
                mc = store.get_macro(str(terminal.payload.get("macro_id") or terminal.payload.get("macro_name") or ""))
                if mc is not None:
                    cost = self._voc_cost(acc, total_lat + mc.avg_latency_ms, 0)
                    candidates.append(PathDecision(
                        route="EXECUTE_MACRO",
                        intent=intent,
                        cost=cost,
                        predicted_accuracy=round(acc, 4),
                        est_latency_ms=total_lat + mc.avg_latency_ms,
                        est_tokens=0,
                        reason=f"action-graph path ({len(chain)} hop) -> verified macro `{mc.name}` (score={se.score:.2f})",
                        selected_edge=ed,
                        selected_macro=mc,
                        chain_edges=chain,
                        supporting_facts=facts[:4],
                        verbatim_hits=recall.verbatim_hits,
                    ))
            elif terminal.target_kind == "tool_template":
                cost = self._voc_cost(acc, total_lat, total_tok)
                candidates.append(PathDecision(
                    route="EXECUTE_TOOL_TEMPLATE",
                    intent=intent,
                    cost=cost,
                    predicted_accuracy=round(acc, 4),
                    est_latency_ms=total_lat,
                    est_tokens=total_tok,
                    reason=f"compiled tool path `{terminal.payload.get('tool', 'tool')}` ({ed.intent_type}, score={se.score:.2f})",
                    selected_edge=terminal,
                    chain_edges=chain,
                    supporting_facts=facts[:4],
                    verbatim_hits=recall.verbatim_hits,
                ))
            elif terminal.target_kind == "direct_answer":
                cost = self._voc_cost(acc, total_lat, total_tok)
                candidates.append(PathDecision(
                    route="DIRECT_COMPILED_ANSWER",
                    intent=intent,
                    cost=cost,
                    predicted_accuracy=round(acc, 4),
                    est_latency_ms=total_lat,
                    est_tokens=total_tok,
                    reason=f"compiled direct-answer path ({ed.intent_type}, score={se.score:.2f})",
                    selected_edge=terminal,
                    chain_edges=chain,
                    supporting_facts=facts[:5],
                    verbatim_hits=recall.verbatim_hits,
                ))

        # 3. Fact-atom synthesis path (when fresh verified facts cover the query directly)
        if recall.facts:
            top_f = recall.facts[0]
            f_acc = min(0.95, top_f.score * 0.65 + top_f.item.empirical_accuracy * 0.35)
            if top_f.score >= self.confidence_threshold:
                cost = self._voc_cost(f_acc, 35.0, 96)
                candidates.append(PathDecision(
                    route="DIRECT_COMPILED_ANSWER",
                    intent=intent,
                    cost=cost,
                    predicted_accuracy=round(f_acc, 4),
                    est_latency_ms=35.0,
                    est_tokens=96,
                    reason=f"direct synthesis from {len(recall.facts)} verified fact atom(s) (top_score={top_f.score:.2f})",
                    supporting_facts=facts[:6],
                    verbatim_hits=recall.verbatim_hits,
                ))

        # Blend calibrated neural route accuracy when EpistemicValueNet is trained
        if neural_route_probs:
            for c in candidates:
                np_r = neural_route_probs.get(c.route)
                if np_r is not None:
                    blended = 0.72 * c.predicted_accuracy + 0.28 * np_r
                    if neural_p_know is not None:
                        blended = min(blended, 0.75 * blended + 0.25 * neural_p_know)
                    c.predicted_accuracy = round(blended, 4)
                    c.cost = self._voc_cost(c.predicted_accuracy, c.est_latency_ms, c.est_tokens)

        # Epistemic Gate: pick lowest-cost candidate ONLY if it clears the minimum confidence floor!
        viable = [c for c in candidates if c.predicted_accuracy >= self.confidence_threshold]
        if viable:
            viable.sort(key=lambda c: (c.cost, -c.predicted_accuracy, c.est_latency_ms))
            return viable[0]

        best_signal = max(
            [s.score for s in recall.facts[:1]] + [s.score for s in recall.edges[:1]] + [s.score for s in recall.macros[:1]] + [0.0]
        )
        if best_signal >= self.micro_research_threshold and facts:
            return PathDecision(
                route="MICRO_RESEARCH",
                intent=intent,
                cost=self._voc_cost(0.85, 450.0, 320),
                predicted_accuracy=0.85,
                est_latency_ms=450.0,
                est_tokens=320,
                reason=f"partial compiled coverage (best_score={best_signal:.2f}); researching missing delta",
                supporting_facts=facts[:3],
                verbatim_hits=recall.verbatim_hits,
            )

        return PathDecision(
            route="FULL_RESEARCH_AND_COMPILE",
            intent=intent,
            cost=self._voc_cost(0.90, 1200.0, 600),
            predicted_accuracy=0.90,
            est_latency_ms=1200.0,
            est_tokens=600,
            reason=f"epistemic cache miss (best_score={best_signal:.2f} < {self.confidence_threshold:.2f}); triggering research + multi-path compile",
            supporting_facts=[],
            verbatim_hits=recall.verbatim_hits,
        )
