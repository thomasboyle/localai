"""Focused unit & end-to-end tests for NEXUS Phase 1 Neural Engine (engine/)."""
from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from engine import (
    ActionEdge,
    CompiledStore,
    CoreEngine,
    DeltaRuleFastMemory,
    EpistemicValueNet,
    LocalEncoder,
    MicroLoRABank,
    ParallelToolDecoder,
    PathSolver,
    VerbatimStore,
    classify_intent,
    compute_auroc,
    dp4a_int8_reference_scores,
    expected_calibration_error,
    export_gp104_pack,
    int8_cosine_scores,
    load_gp104_pack,
    mlx_lora_command,
    plan_gp104_vram,
    quantize_int8,
    serve_nexus,
)
from engine.benchmark import run_phase1_benchmark, run_phase2_benchmark


def test_int8_quantization_preserves_cosine_ranking():
    rng = np.random.default_rng(123)
    mat = rng.standard_normal((500, 384)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    q, scales = quantize_int8(mat)
    scores = int8_cosine_scores(mat[42], q, scales)
    assert int(np.argmax(scores)) == 42
    assert float(scores[42]) > 0.99


def test_delta_rule_fast_memory_one_shot_learning_and_persistence(tmp_path):
    rng = np.random.default_rng(9)
    dim = 256
    n = 24
    keys = rng.standard_normal((n, dim)).astype(np.float32)
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    vals = rng.standard_normal((n, dim)).astype(np.float32)
    vals /= np.linalg.norm(vals, axis=1, keepdims=True)

    fm = DeltaRuleFastMemory(dim_k=dim, dim_v=dim, decay=1.0, surprise_threshold=0.10, one_shot_beta=True)

    # First-sight write succeeds with high surprise
    w0 = fm.write(keys[0], vals[0])
    assert w0.written is True and w0.surprise > 0.9

    # Repeating the exact same (k, v) has ~0 surprise -> surprise gate skips redundant write!
    w0_dup = fm.write(keys[0], vals[0])
    assert w0_dup.written is False and w0_dup.surprise < 0.01

    for i in range(1, n):
        fm.write(keys[i], vals[i])

    # Persist to disk and reload -> 100% top-1 one-shot recall preserved across sessions!
    out_path = tmp_path / "fast_mem.npz"
    fm.save(out_path)
    loaded = DeltaRuleFastMemory.load(out_path)
    assert loaded.writes == fm.writes

    preds = np.stack([loaded.read(k) for k in keys])
    preds /= np.maximum(np.linalg.norm(preds, axis=1, keepdims=True), 1e-9)
    sims = preds @ vals.T
    assert int(np.sum(np.argmax(sims, axis=1) == np.arange(n))) == n
    assert float(np.mean(np.diag(sims))) > 0.85


def test_verbatim_store_exact_prefix_and_invalidation(tmp_path):
    vb = VerbatimStore()
    vb.put("E409", "Ring buffer overflow", kind="error", source_hash="h1")
    vb.put("telemetryctl", "CLI binary", kind="tool", source_hash="h1")
    vb.put("KEEP_ME", "value", kind="const", source_hash="h2")

    assert vb.get("e409")["value"] == "Ring buffer overflow"
    assert len(vb.match_in_text("Seeing E409 when running telemetryctl")) == 2

    p = tmp_path / "vb.json"
    vb.save(p)
    reloaded = VerbatimStore.load(p)
    assert reloaded.invalidate_source("h1") == 2
    assert reloaded.get("E409") is None
    assert reloaded.get("KEEP_ME") is not None


def test_path_solver_dijkstra_multi_hop_and_voc_selection(tmp_path):
    enc = LocalEncoder(force_hashed=True)
    store = CompiledStore(tmp_path / "store", encoder=enc)
    try:
        # 2-hop graph: subgoal edge -> terminal direct_answer edge
        store.upsert_edges([
            ActionEdge(
                id="e_hop1",
                topic="deploy_pipeline",
                intent_type="compose",
                trigger_pattern="deploy_pipeline release build",
                target_kind="subgoal",
                payload={},
                est_latency_ms=5.0,
                token_cost=10,
                next_topic="deploy_step2",
            ),
            ActionEdge(
                id="e_hop2",
                topic="deploy_step2",
                intent_type="compose",
                trigger_pattern="finalize release step",
                target_kind="direct_answer",
                payload={"answer": "Run release_build.sh then tag v1."},
                est_latency_ms=8.0,
                token_cost=20,
            ),
        ])
        solver = PathSolver()
        rec = store.recall("How do I build and deploy_pipeline release?", intent=classify_intent("build deploy_pipeline release"))
        dec = solver.select("How do I build and deploy_pipeline release?", rec, store)
        assert dec.route == "DIRECT_COMPILED_ANSWER"
        assert len(dec.chain_edges) == 2
        assert dec.chain_edges[-1].id == "e_hop2"
    finally:
        store.close()


def test_core_engine_cold_compile_multipath_warm_and_freshness_healing(tmp_path):
    # Create unseen workspace files
    (tmp_path / "flux_router.py").write_text(
        '"""FluxRouter balances local GPU decode queues."""\n\n'
        'DEFAULT_SLOTS = 4\n\n'
        'def batch_budget(slots, ctx_len):\n'
        '    """Compute total token budget as slots * ctx_len.\n\n'
        '    >>> batch_budget(4, 2048)\n'
        '    8192\n'
        '    """\n'
        '    if slots <= 0:\n'
        '        raise ValueError("slots must be > 0")\n'
        '    return int(slots) * int(ctx_len)\n',
        encoding="utf-8",
    )

    eng = CoreEngine(tmp_path, encoder=LocalEncoder(force_hashed=True))
    try:
        # 1. Cold query -> Epistemic Gate misses -> researches & compiles all paths
        r1 = eng.ask("What is flux_router?")
        assert r1.was_cold is True
        assert "flux_router.py" in r1.research_files
        assert "GPU decode queues" in r1.answer

        # 2. Warm explain -> 0 research
        r2 = eng.ask("Explain flux_router")
        assert r2.was_cold is False
        assert r2.research_files == []

        # 3. Warm diagnose (different path compiled from the same single cold research!)
        r3 = eng.ask("Why does flux_router raise ValueError slots must be > 0?")
        assert r3.was_cold is False
        assert "slots must be > 0" in r3.answer

        # 4. Warm execute -> runs compiled sandbox-verified macro deterministically with 0 LLM tokens!
        r4 = eng.ask("Calculate batch_budget for slots=6 and ctx_len=1024")
        assert r4.was_cold is False
        assert r4.route == "EXECUTE_MACRO"
        assert r4.macro_used == "batch_budget"
        assert "6144" in r4.answer
        assert r4.tokens_used == 0

        # 5. Mutate source file -> engine detects staleness, invalidates, and recompiles fresh value
        time.sleep(0.02)
        (tmp_path / "flux_router.py").write_text(
            '"""FluxRouter v2 balances NVLink and Vulkan decode queues."""\n\n'
            'DEFAULT_SLOTS = 8\n',
            encoding="utf-8",
        )
        r5 = eng.ask("What is flux_router?")
        assert "flux_router.py" in r5.invalidated_sources
        assert r5.was_cold is True
        assert "NVLink" in r5.answer
    finally:
        eng.close()


def test_phase1_benchmark_end_to_end():
    rep = run_phase1_benchmark(force_hashed=True)
    assert rep["gate1_one_shot_fast_memory"]["top1_accuracy"] == 1.0
    assert rep["gate2_multi_path_lifecycle"]["cold_explain"]["was_cold"] is True
    assert rep["gate2_multi_path_lifecycle"]["warm_explain"]["was_cold"] is False
    assert rep["gate2_multi_path_lifecycle"]["warm_diagnose"]["has_fix"] is True
    assert "200" in rep["gate2_multi_path_lifecycle"]["warm_execute_macro"]["answer"]
    assert "50" in rep["gate2_multi_path_lifecycle"]["md_warm_macro"]["answer"]
    assert rep["gate3_freshness_self_healing"]["has_new_port_8899"] is True
    assert rep["gate4_int8_10k_recall"]["top1_exact_hit"] is True


# ---------------------------------------------------------------------------
# Phase 2 Tests: EpistemicValueNet, MicroLoRABank, ParallelToolDecoder, MLX Export
# ---------------------------------------------------------------------------

def test_epistemic_value_net_trains_calibrates_and_persists(tmp_path):
    rng = np.random.default_rng(77)
    X_pos = np.clip(rng.normal(0.75, 0.12, size=(60, 16)), 0.0, 1.0).astype(np.float32)
    X_neg = np.clip(rng.normal(0.15, 0.10, size=(60, 16)), 0.0, 1.0).astype(np.float32)
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(60, dtype=np.float32), np.zeros(60, dtype=np.float32)])

    net = EpistemicValueNet(seed=5, lr=0.03)
    ece_before = expected_calibration_error(net.predict_batch(X)[:, 0], y)
    net.train_batch(X, y, epochs=60)
    probs_after = net.predict_batch(X)[:, 0]
    assert expected_calibration_error(probs_after, y) < ece_before
    assert compute_auroc(probs_after, y) > 0.98

    # Online update & disk round-trip
    loss = net.update_online(X_pos[0], known=True, route="EXECUTE_MACRO", route_ok=True)
    assert loss >= 0.0
    p = tmp_path / "ep_net.npz"
    net.save(p)
    loaded = EpistemicValueNet.load(p)
    assert loaded.updates == net.updates
    p1, _ = net.predict(X_pos[0])
    p2, _ = loaded.predict(X_pos[0])
    assert abs(p1 - p2) < 1e-5


def test_micro_lora_bank_consolidates_hot_swaps_and_beats_shared_M(tmp_path):
    rep = run_phase2_benchmark(force_hashed=True)
    g1 = rep["gate_p2_1_epistemic_calibration"]
    g2 = rep["gate_p2_2_micro_lora_muscle_memory"]
    g3 = rep["gate_p2_3_parallel_tool_fsm"]
    g4 = rep["gate_p2_4_e2e_consolidation_and_mlx_export"]

    assert g1["auroc_after"] >= 0.98
    assert g1["ece_after"] < g1["ece_before"]
    assert g2["micro_lora_cosine"] > g2["shared_M_cosine"]
    assert g2["micro_lora_top1"] >= g2["shared_M_top1"]
    assert g3["all_valid_json"] is True
    assert g3["speedup_vs_1tok_ar"] >= 3.0
    assert g4["consolidated_clusters"] >= 2
    assert g4["mlx_train_examples"] >= 4
    assert g4["mlx_breakdown"]["abstention"] >= 2
    assert g4["mlx_breakdown"]["synthesis"] >= 2

    # MLX LoRA command builder emits exact flags
    cmd = mlx_lora_command(data_dir=tmp_path / "data", adapter_dir=tmp_path / "out", iters=100, lora_rank=8)
    assert "mlx_lm.lora" in cmd and "--train" in cmd and "--iters" in cmd


# ---------------------------------------------------------------------------
# Phase 3 Tests: GP104 VRAM Plan, __dp4a Parity, NXGP Binary Pack, OpenAI Server
# ---------------------------------------------------------------------------

def test_gp104_vram_plan_dp4a_parity_and_binary_pack_roundtrip(tmp_path):
    # 1. GP104 8 GiB VRAM residency plan leaves huge WDDM headroom
    plan = plan_gp104_vram(tiny_core_params_b=1.5, num_vectors=50_000, dim=384, num_micro_loras=32, lora_rank=8)
    assert plan.fits_100pct_vram is True
    assert plan.engine_total_mib < 2000.0
    assert plan.headroom_mib > 5000.0
    assert plan.est_raw_tok_per_s > 150.0
    assert plan.est_parallel_tok_per_s > 450.0

    # 2. __dp4a INT8xINT8 parity vs FP32 cosine
    rng = np.random.default_rng(303)
    mat = rng.standard_normal((1000, 384)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    q_mat, scales = quantize_int8(mat)
    fp_scores = mat @ mat[777]
    dp4a_scores = dp4a_int8_reference_scores(mat[777], q_mat, scales)
    assert int(np.argmax(dp4a_scores)) == 777
    assert float(np.max(np.abs(dp4a_scores - fp_scores))) < 0.025

    # 3. Export & reload 32B-aligned NXGP binary pack bit-for-bit
    (tmp_path / "calc.py").write_text(
        '"""Simple power helper."""\n\n'
        'def cube_val(n):\n'
        '    """Cube integer n.\n\n    >>> cube_val(3)\n    27\n    """\n'
        '    return int(n) ** 3\n',
        encoding="utf-8",
    )
    eng = CoreEngine(tmp_path, encoder=LocalEncoder(force_hashed=True))
    try:
        eng.ask("What is calc?")
        eng.consolidate_hot_clusters(min_facts=1, rank=4)
        pack_path = tmp_path / "nexus_gp104.bin"
        meta = export_gp104_pack(eng, pack_path)
        assert meta["sector_aligned"] is True
        assert meta["facts"] >= 1 and meta["micro_loras"] >= 1

        loaded = load_gp104_pack(pack_path)
        assert loaded["bytes_consumed"] == meta["bytes"]
        assert np.array_equal(loaded["fact_q"], eng.store._fact_q)
        assert np.allclose(loaded["fast_M"], eng.store.fast_memory.M)
        assert np.allclose(loaded["epistemic"]["W1"], eng.epistemic_net.W1)
        assert len(loaded["loras"]) == len(eng.micro_loras.adapters)
    finally:
        eng.close()

    # 4. CUDA kernel & build-script static invariants (Pascal sm_61 rules)
    repo = Path(__file__).resolve().parent.parent
    cuh = (repo / "kernels" / "nexus_gp104.cuh").read_text(encoding="utf-8")
    cu = (repo / "kernels" / "nexus_gp104_bench.cu").read_text(encoding="utf-8")
    cmd = (repo / "scripts" / "build-nexus-gp104.cmd").read_text(encoding="utf-8")
    assert "__dp4a(" in cuh and "0x5047584Eu" in cuh
    assert "__half" not in cuh and "half2" not in cuh  # strict Pascal rule: zero FP16 arithmetic
    assert "nexus_int8_cosine_dp4a_kernel" in cu and "nexus_delta_rule_read_lora_kernel" in cu
    assert "sm_61" in cmd and "nexus_gp104_bench.cu" in cmd


def test_nexus_openai_http_server_json_sse_consolidate_and_export(tmp_path):
    import json
    import threading
    import urllib.request

    (tmp_path / "net_guide.md").write_text(
        "# NetGuide\n\nNetGuide configures local inference sockets.\n\n"
        "- **Listen Port**: 9191\n"
        "- Error E701: Port busy — stop the stale process on port 9191.\n",
        encoding="utf-8",
    )
    eng = CoreEngine(tmp_path, encoder=LocalEncoder(force_hashed=True))
    srv = serve_nexus(eng, host="127.0.0.1", port=0, model_name="nexus-test")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def _get(path: str):
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(path: str, payload: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.read().decode("utf-8")

    try:
        assert _get("/health")["status"] == "ok"
        assert _get("/v1/models")["data"][0]["id"] == "nexus-test"

        # Cold JSON completion
        cold = json.loads(_post("/v1/chat/completions", {
            "model": "nexus-test",
            "messages": [{"role": "user", "content": "How do I fix NetGuide error E701?"}],
        }))
        assert "E701" in cold["choices"][0]["message"]["content"]
        assert cold["nexus_meta"]["was_cold"] is True

        # Warm SSE streaming completion
        sse_raw = _post("/v1/chat/completions", {
            "model": "nexus-test",
            "stream": True,
            "messages": [{"role": "user", "content": "What is the NetGuide Listen Port?"}],
        })
        assert "data: [DONE]" in sse_raw
        assert "9191" in sse_raw

        # Consolidate & Export GP104 pack via HTTP
        con = json.loads(_post("/v1/nexus/consolidate", {"rank": 4}))
        assert len(con["consolidated"]) >= 1
        exp = json.loads(_post("/v1/nexus/export-gp104", {}))
        assert exp["sector_aligned"] is True and Path(exp["path"]).is_file()

        st = _get("/v1/nexus/status")
        assert st["gp104_vram_plan"]["fits_100pct_vram"] is True
        assert st["micro_loras"]["clusters"] >= 1

        comp = _get("/v1/nexus/compiled")
        assert len(comp["facts"]) >= 1 and len(comp["edges"]) >= 1
    finally:
        srv.shutdown()
        srv.server_close()
        eng.close()


def test_innate_skills_and_vendor_exclusion_prevent_junk_crawls(tmp_path):
    # Plant junk vendor/chat directories that MUST be skipped
    (tmp_path / "llama.cpp" / "build-vulkan" / "_deps").mkdir(parents=True)
    (tmp_path / "llama.cpp" / "build-vulkan" / "_deps" / "CONTRIBUTING.md").write_text(
        "# Contributing\nYou must sign the CLA.\n", encoding="utf-8"
    )
    (tmp_path / "interface" / "data" / "chats").mkdir(parents=True)
    (tmp_path / "interface" / "data" / "chats" / "chat1.json").write_text(
        '{"title": "Hello world", "messages": []}', encoding="utf-8"
    )

    eng = CoreEngine(tmp_path, encoder=LocalEncoder(force_hashed=True))
    try:
        r_hi = eng.ask("Hello :)")
        assert r_hi.route == "INNATE_CORE" and r_hi.was_cold is False and "NEXUS" in r_hi.answer

        r_who = eng.ask("What are you?")
        assert r_who.route == "INNATE_CORE" and "NEXUS" in r_who.answer and "CLA" not in r_who.answer

        r_tools = eng.ask("What tools do you have access to?")
        assert r_tools.route == "INNATE_CORE" and "AST-Gated Python Sandbox" in r_tools.answer

        r_math = eng.ask("2+2 =")
        assert r_math.route == "INNATE_MATH" and "`4`" in r_math.answer

        r_pct = eng.ask("15% of 240")
        assert r_pct.route == "INNATE_MATH" and "`36`" in r_pct.answer

        # Researcher must completely ignore llama.cpp/ and interface/data/chats/
        assert eng.researcher.research("Khronos CLA Contributing", tmp_path) == []
        assert eng.researcher.research("Hello world chat1", tmp_path) == []
    finally:
        eng.close()



