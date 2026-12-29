"""Mac M4 Pro Phase 1 Proof-of-Architecture Benchmark for NEXUS Neural Engine.

Measures five hard proof gates with zero mock/faked numbers:
  1. One-shot analytical Delta-Rule Fast-Weight Memory (M_t) recall accuracy & latency
  2. Cold Epistemic Research -> Multi-Path Compile -> 4-Way Warm Execution (explain/diagnose/execute/tool)
  3. Freshness self-healing on source file mutation
  4. 10,000-vector INT8 quantized recall latency
  5. Storage efficiency (bytes per compiled item & Cold vs Warm speedup)
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any
import numpy as np

from .embeddings import LocalEncoder, int8_cosine_scores, quantize_int8
from .fast_memory import DeltaRuleFastMemory
from .neural_core import (
    EpistemicValueNet,
    MicroLoRABank,
    ParallelToolDecoder,
    compute_auroc,
    expected_calibration_error,
)
from .runtime import CoreEngine


_SAMPLE_PY = '''"""Orbital mechanics helper for computing escape velocity and circular orbit speed."""

GRAV_CONST = 6.67430e-11
DEFAULT_SCALE = 1000


def escape_velocity_sq(mass, radius):
    """Compute scaled squared escape velocity (2 * mass // radius) for integer orbital checks.

    >>> escape_velocity_sq(1000, 10)
    200
    >>> escape_velocity_sq(450, 15)
    60
    """
    if mass <= 0:
        raise ValueError("mass must be positive")
    if radius <= 0:
        raise ValueError("radius must be positive")
    return (2 * int(mass)) // int(radius)
'''

_SAMPLE_MD = '''# TelemetryBus Specification

TelemetryBus is a lock-free ring-buffer transport for streaming local GPU kernel counters to the UI dashboard.

## Configuration
- **Default Port**: 7440
- **Flush Command**: `telemetryctl --flush-ring --port 7440`
- **Max Ring Entries**: 65536

## Error Codes
- Error E409: Ring buffer overflow — increase ring size or run `telemetryctl --flush-ring --port 7440` to clear stale frames.
- Error E503: Collector socket disconnected — restart the telemetry daemon and verify port 7440 is open.

## Rate Helper
```python
def ring_utilization_pct(used, capacity):
    """Return integer percentage utilization of the telemetry ring buffer."""
    return (int(used) * 100) // int(capacity)

assert ring_utilization_pct(16384, 65536) == 25
assert ring_utilization_pct(65536, 65536) == 100
```
'''


def _bench_one_shot_fast_memory(dim: int = 384, n_items: int = 32) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    keys = rng.standard_normal((n_items, dim)).astype(np.float32)
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    vals = rng.standard_normal((n_items, dim)).astype(np.float32)
    vals /= np.linalg.norm(vals, axis=1, keepdims=True)

    fm = DeltaRuleFastMemory(dim_k=dim, dim_v=dim, decay=1.0, surprise_threshold=0.05, one_shot_beta=True)

    t0 = time.perf_counter()
    for k, v in zip(keys, vals):
        fm.write(k, v)
    write_ms = (time.perf_counter() - t0) * 1000.0

    # Measure immediate 1-shot recall across all n_items with ZERO backprop
    t1 = time.perf_counter()
    preds = np.stack([fm.read(k) for k in keys])
    read_ms = (time.perf_counter() - t1) * 1000.0
    preds_norm = preds / np.maximum(np.linalg.norm(preds, axis=1, keepdims=True), 1e-9)
    sim_mat = preds_norm @ vals.T
    top1_hits = int(np.sum(np.argmax(sim_mat, axis=1) == np.arange(n_items)))
    mean_cos = float(np.mean(np.diag(sim_mat)))

    return {
        "items": n_items,
        "dim": dim,
        "top1_accuracy": round(top1_hits / n_items, 4),
        "mean_cosine": round(mean_cos, 4),
        "write_ms_per_item": round(write_ms / n_items, 4),
        "read_ms_per_item": round(read_ms / n_items, 4),
        "matrix_bytes": fm.memory_bytes(),
    }


def _bench_int8_10k_recall(dim: int = 384, n_vecs: int = 10_000) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    mat = rng.standard_normal((n_vecs, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    q_mat, scales = quantize_int8(mat)
    query = mat[1234].copy()

    # Warm once, then average 20 runs
    _ = int8_cosine_scores(query, q_mat, scales)
    t0 = time.perf_counter()
    runs = 20
    for _ in range(runs):
        scores = int8_cosine_scores(query, q_mat, scales)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / runs
    top_idx = int(np.argmax(scores))

    return {
        "vectors": n_vecs,
        "dim": dim,
        "avg_recall_ms": round(avg_ms, 3),
        "top1_exact_hit": top_idx == 1234,
        "fp32_bytes": int(mat.nbytes),
        "int8_bytes": int(q_mat.nbytes + scales.nbytes),
        "quant_compression": round(mat.nbytes / (q_mat.nbytes + scales.nbytes), 2),
    }


def run_phase1_benchmark(*, force_hashed: bool = False) -> dict[str, Any]:
    encoder = LocalEncoder(force_hashed=force_hashed)
    fast_mem_metrics = _bench_one_shot_fast_memory(dim=encoder.dim, n_items=32)
    int8_10k_metrics = _bench_int8_10k_recall(dim=encoder.dim, n_vecs=10_000)

    with tempfile.TemporaryDirectory(prefix="nexus_phase1_bench_") as tmp:
        ws = Path(tmp)
        (ws / "orbital_calc.py").write_text(_SAMPLE_PY, encoding="utf-8")
        (ws / "telemetry_bus.md").write_text(_SAMPLE_MD, encoding="utf-8")

        eng = CoreEngine(ws, encoder=encoder)
        try:
            # 1. Cold encounter on orbital_calc.py -> research + multi-path compile
            r_cold = eng.ask("What is orbital_calc?")
            # 2. Warm explain (same topic, 0 research)
            r_warm_exp = eng.ask("Explain orbital_calc")
            # 3. Warm diagnose (DIFFERENT angle on same compiled topic, 0 research!)
            r_warm_diag = eng.ask("Why did orbital_calc raise ValueError mass must be positive?")
            # 4. Warm execute (DIFFERENT angle -> deterministic verified Macro, 0 LLM tokens!)
            r_warm_exec = eng.ask("Calculate escape_velocity_sq for mass=1000 and radius=10")

            # 5. Cold encounter on telemetry_bus.md -> diagnose + explain + macro
            r_md_cold = eng.ask("How do I fix TelemetryBus error E409?")
            r_md_warm_exec = eng.ask("Compute ring_utilization_pct for used=32768 and capacity=65536")

            # 6. Freshness self-healing: mutate telemetry_bus.md on disk (port 7440 -> 8899)
            time.sleep(0.02)
            (ws / "telemetry_bus.md").write_text(
                _SAMPLE_MD.replace("7440", "8899"), encoding="utf-8"
            )
            r_healed = eng.ask("What is the TelemetryBus Default Port?")

            stats = eng.store.storage_stats()
        finally:
            eng.close()

    speedup = round(r_cold.total_ms / max(0.01, r_warm_exp.total_ms), 1)
    return {
        "encoder": {"backend": encoder.backend, "dim": encoder.dim},
        "gate1_one_shot_fast_memory": fast_mem_metrics,
        "gate2_multi_path_lifecycle": {
            "cold_explain": {"was_cold": r_cold.was_cold, "route": r_cold.route, "ms": r_cold.total_ms, "files": r_cold.research_files},
            "warm_explain": {"was_cold": r_warm_exp.was_cold, "route": r_warm_exp.route, "ms": r_warm_exp.total_ms, "recall_ms": r_warm_exp.recall_ms},
            "warm_diagnose": {"was_cold": r_warm_diag.was_cold, "route": r_warm_diag.route, "ms": r_warm_diag.total_ms, "has_fix": "mass must be positive" in r_warm_diag.answer},
            "warm_execute_macro": {"was_cold": r_warm_exec.was_cold, "route": r_warm_exec.route, "ms": r_warm_exec.total_ms, "macro": r_warm_exec.macro_used, "answer": r_warm_exec.answer, "tokens": r_warm_exec.tokens_used},
            "md_cold_diagnose": {"was_cold": r_md_cold.was_cold, "route": r_md_cold.route, "ms": r_md_cold.total_ms, "has_e409": "E409" in r_md_cold.answer},
            "md_warm_macro": {"was_cold": r_md_warm_exec.was_cold, "route": r_md_warm_exec.route, "ms": r_md_warm_exec.total_ms, "answer": r_md_warm_exec.answer},
            "cold_vs_warm_speedup": speedup,
        },
        "gate3_freshness_self_healing": {
            "invalidated": r_healed.invalidated_sources,
            "was_cold_recompile": r_healed.was_cold,
            "has_new_port_8899": "8899" in r_healed.answer,
        },
        "gate4_int8_10k_recall": int8_10k_metrics,
        "gate5_storage": stats,
    }


def _bench_epistemic_calibration() -> dict[str, Any]:
    """Prove EpistemicValueNet calibrates known vs unknown queries cleanly (ECE drop & AUROC)."""
    rng = np.random.default_rng(101)
    n_train, n_val = 200, 100
    dim = EpistemicValueNet.IN_DIM

    def _make_split(n: int):
        half = n // 2
        # Known queries: strong recall scores, lexical overlap, empirical accuracy
        X_pos = np.clip(rng.normal(loc=0.72, scale=0.14, size=(half, dim)), 0.0, 1.0).astype(np.float32)
        # Unknown queries: weak recall scores, low overlap, no verbatim hits
        X_neg = np.clip(rng.normal(loc=0.16, scale=0.12, size=(n - half, dim)), 0.0, 1.0).astype(np.float32)
        X = np.vstack([X_pos, X_neg])
        y = np.concatenate([np.ones(half, dtype=np.float32), np.zeros(n - half, dtype=np.float32)])
        perm = rng.permutation(n)
        return X[perm], y[perm]

    X_tr, y_tr = _make_split(n_train)
    X_va, y_va = _make_split(n_val)

    net = EpistemicValueNet(seed=17, lr=0.03)
    p_before = net.predict_batch(X_va)[:, 0]
    ece_before = expected_calibration_error(p_before, y_va)
    auroc_before = compute_auroc(p_before, y_va)

    t0 = time.perf_counter()
    final_loss = net.train_batch(X_tr, y_tr, epochs=80)
    train_ms = (time.perf_counter() - t0) * 1000.0

    p_after = net.predict_batch(X_va)[:, 0]
    ece_after = expected_calibration_error(p_after, y_va)
    auroc_after = compute_auroc(p_after, y_va)

    # Measure single-example online inference & update speed
    t1 = time.perf_counter()
    for i in range(50):
        net.predict(X_va[i])
    pred_ms = ((time.perf_counter() - t1) * 1000.0) / 50.0

    return {
        "params": net.param_count(),
        "train_ms": round(train_ms, 2),
        "predict_ms": round(pred_ms, 4),
        "final_loss": final_loss,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "auroc_before": auroc_before,
        "auroc_after": auroc_after,
    }


def _bench_micro_lora_vs_shared(dim: int = 384, n_clusters: int = 5, per_cluster: int = 16, rank: int = 12) -> dict[str, Any]:
    """Prove hot-swappable Micro-LoRA adapters beat a single shared M_t across 80 multi-domain concepts."""
    rng = np.random.default_rng(202)
    # Generate 5 distinct clustered domains (each cluster centered around a domain prototype)
    shared = DeltaRuleFastMemory(dim_k=dim, dim_v=dim, decay=0.995, surprise_threshold=0.0, one_shot_beta=True)
    cluster_data: list[tuple[str, np.ndarray, np.ndarray]] = []
    all_keys, all_vals = [], []
    for c in range(n_clusters):
        proto = rng.standard_normal((1, dim)).astype(np.float32)
        proto /= np.linalg.norm(proto)
        ks = proto * 0.7 + rng.standard_normal((per_cluster, dim)).astype(np.float32) * 0.7
        ks /= np.linalg.norm(ks, axis=1, keepdims=True)
        vs = rng.standard_normal((per_cluster, dim)).astype(np.float32)
        vs /= np.linalg.norm(vs, axis=1, keepdims=True)
        cluster_data.append((f"domain_{c}", ks, vs))
        all_keys.append(ks)
        all_vals.append(vs)
        for k, v in zip(ks, vs):
            shared.write(k, v, force=True)

    V_all = np.vstack(all_vals)
    K_all = np.vstack(all_keys)
    total = K_all.shape[0]

    # Measure shared M_t alone across all 80 concepts (suffers cross-cluster interference)
    shared_preds = np.stack([shared.read(k) for k in K_all])
    shared_preds /= np.maximum(np.linalg.norm(shared_preds, axis=1, keepdims=True), 1e-9)
    shared_sims = shared_preds @ V_all.T
    shared_top1 = float(np.mean(np.argmax(shared_sims, axis=1) == np.arange(total)))
    shared_cos = float(np.mean(np.diag(shared_sims)))

    # Consolidate per-cluster rank-r Micro-LoRA adapters on top of shared M_t
    with tempfile.TemporaryDirectory(prefix="nexus_p2_lora_") as tmp:
        bank = MicroLoRABank(Path(tmp), dim=dim, default_rank=rank)
        t_con = time.perf_counter()
        for cid, ks, vs in cluster_data:
            bank.consolidate_cluster(cid, ks, vs, base_M=shared.M, rank=rank)
        con_ms = (time.perf_counter() - t_con) * 1000.0

        t_hot = time.perf_counter()
        lora_preds = []
        for k in K_all:
            ad, _ = bank.route(k, min_sim=0.0)
            lora_preds.append(ad.apply(k, base_M=shared.M) if ad is not None else shared.read(k))
        hot_ms = ((time.perf_counter() - t_hot) * 1000.0) / total

        lp = np.stack(lora_preds)
        lp /= np.maximum(np.linalg.norm(lp, axis=1, keepdims=True), 1e-9)
        lora_sims = lp @ V_all.T
        lora_top1 = float(np.mean(np.argmax(lora_sims, axis=1) == np.arange(total)))
        lora_cos = float(np.mean(np.diag(lora_sims)))
        stats = bank.stats()

    return {
        "clusters": n_clusters,
        "total_concepts": total,
        "rank": rank,
        "consolidate_ms": round(con_ms, 2),
        "hot_swap_ms_per_query": round(hot_ms, 4),
        "shared_M_top1": round(shared_top1, 4),
        "shared_M_cosine": round(shared_cos, 4),
        "micro_lora_top1": round(lora_top1, 4),
        "micro_lora_cosine": round(lora_cos, 4),
        "cosine_gain": round(lora_cos - shared_cos, 4),
        "avg_bytes_per_cluster": stats["avg_bytes_per_cluster"],
    }


def _bench_parallel_tool_decoder() -> dict[str, Any]:
    dec = ParallelToolDecoder(block_size=4)
    cases = [
        ("read_file", {"path": "str", "offset": "int", "limit": "int"}, {"path": "engine/runtime.py", "offset": 1, "limit": 120}),
        ("edit_file", {"path": "str", "start_line": "int", "end_line": "int", "new_string": "str"}, {"path": "engine/store.py", "start_line": 40, "end_line": 45, "new_string": "return True"}),
        ("run_command", {"command": "str", "dry_run": "bool"}, {"command": "telemetryctl --flush-ring --port 7440", "dry_run": False}),
    ]
    results = [dec.encode_tool_call(name, schema, vals) for name, schema, vals in cases]
    all_valid = all(r.valid for r in results)
    tot = sum(r.total_tokens for r in results)
    forced = sum(r.forced_tokens for r in results)
    steps = sum(r.parallel_steps for r in results)
    return {
        "cases": len(results),
        "all_valid_json": all_valid,
        "total_tokens": tot,
        "forced_grammar_tokens": forced,
        "forced_ratio": round(forced / max(1, tot), 3),
        "parallel_steps": steps,
        "effective_tok_per_step": round(tot / max(1, steps), 2),
        "speedup_vs_1tok_ar": round(tot / max(1, steps), 2),
    }


def run_phase2_benchmark(*, force_hashed: bool = False) -> dict[str, Any]:
    encoder = LocalEncoder(force_hashed=force_hashed)
    p2_ep = _bench_epistemic_calibration()
    p2_lora = _bench_micro_lora_vs_shared(dim=encoder.dim)
    p2_tool = _bench_parallel_tool_decoder()

    # Gate P2-4: End-to-end CoreEngine consolidation + MLX specialization dataset export
    with tempfile.TemporaryDirectory(prefix="nexus_p2_e2e_") as tmp:
        ws = Path(tmp)
        (ws / "orbital_calc.py").write_text(_SAMPLE_PY, encoding="utf-8")
        (ws / "telemetry_bus.md").write_text(_SAMPLE_MD, encoding="utf-8")
        eng = CoreEngine(ws, encoder=encoder)
        try:
            eng.ask("What is orbital_calc?")
            eng.ask("How do I fix TelemetryBus error E409?")
            r_tool = eng.ask("Run the TelemetryBus Flush Command")
            con = eng.consolidate_hot_clusters(min_facts=1, rank=8)
            ds = eng.export_mlx_specialization()
        finally:
            eng.close()

    return {
        "encoder": {"backend": encoder.backend, "dim": encoder.dim},
        "gate_p2_1_epistemic_calibration": p2_ep,
        "gate_p2_2_micro_lora_muscle_memory": p2_lora,
        "gate_p2_3_parallel_tool_fsm": p2_tool,
        "gate_p2_4_e2e_consolidation_and_mlx_export": {
            "consolidated_clusters": len(con["consolidated"]),
            "cluster_bytes": con["bank_stats"]["total_adapter_bytes"],
            "tool_route": r_tool.route,
            "tool_parallel_decode": r_tool.parallel_decode,
            "mlx_train_examples": ds.train_examples,
            "mlx_valid_examples": ds.valid_examples,
            "mlx_breakdown": ds.breakdown,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_phase1_benchmark(), indent=2))
