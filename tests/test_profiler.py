"""Focused unit tests for scripts/profile_inference.py."""
from __future__ import annotations

import importlib.util
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("profile_inference", ROOT / "scripts" / "profile_inference.py")
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MOD)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def test_parse_llama_log_metrics_and_diagnose():
    log = "\n".join([
        "ggml_cuda_init: found 1 CUDA devices:",
        "  Device 0: NVIDIA GeForce GTX 1080, compute capability 6.1, VMM: yes",
        "system_info: n_threads = 8 | AVX = 1 | AVX2 = 1 | FMA = 1",
        "load_tensors: offloaded 25/25 layers to GPU",
        "load_tensors:        CUDA0 model buffer size =  6800.00 MiB",
        "load_tensors:          CPU model buffer size =  7900.00 MiB",
        "llama_kv_cache:      CUDA0 KV buffer size =   420.00 MiB",
        "llama_context:      CUDA0 compute buffer size =   510.00 MiB",
        "ggml_backend_cuda_graph_compute: CUDA graph warmup complete",
    ])
    m = MOD.parse_llama_log_metrics(log)
    assert m["cuda_devices"] == 1
    assert m["offloaded_layers"] == 25
    assert m["total_layers"] == 25
    assert m["cuda_total_mib"] == 7730.0
    assert m["cpu_model_mib"] == 7900.0
    assert m["cuda_graph_warmup_complete"] == 1
    assert "AVX2 = 1" in (m["cpu_features_line"] or "")

    report = {
        "timestamp": "2026-12-12T16:15:00Z",
        "system": {"os": "Windows", "cpu_logical": 16},
        "ab_results": [
            {
                "id": "A0_ui_exact",
                "desc": "exact",
                "load_s": 5.0,
                "log_metrics": m,
                "bench": {
                    "timings": {"prompt_per_second": 93.0, "predicted_per_second": 0.4},
                    "itl": {"ttft_ms": 5500, "itl_p50_ms": 2500, "itl_max_ms": 2600, "first_16_itl_ms": [2500, 2510]},
                    "telemetry": {"wddm_llama_dedicated_mib": {"min": 7100, "max": 7100}, "wddm_llama_shared_mib": {"min": 650, "max": 980}},
                },
            },
            {
                "id": "A1_no_spec",
                "desc": "no spec",
                "load_s": 5.0,
                "log_metrics": m,
                "bench": {
                    "timings": {"prompt_per_second": 95.0, "predicted_per_second": 0.45},
                    "itl": {"ttft_ms": 5300, "itl_p50_ms": 2200, "itl_max_ms": 2300, "first_16_itl_ms": [2200]},
                    "telemetry": {"wddm_llama_dedicated_mib": {"min": 7100, "max": 7100}, "wddm_llama_shared_mib": {"min": 650, "max": 950}},
                },
            },
            {
                "id": "A4_core4_c4096",
                "desc": "core 4",
                "load_s": 4.0,
                "log_metrics": {**m, "cuda_total_mib": 4800.0},
                "bench": {
                    "timings": {"prompt_per_second": 140.0, "predicted_per_second": 11.2},
                    "itl": {"ttft_ms": 3600, "itl_p50_ms": 89, "itl_max_ms": 105, "first_16_itl_ms": [89]},
                    "telemetry": {"wddm_llama_dedicated_mib": {"min": 4900, "max": 4900}, "wddm_llama_shared_mib": {"min": 0, "max": 0}},
                },
            },
        ],
    }
    findings = MOD.diagnose(report)
    assert any("VRAM OVERSUBSCRIPTION" in f for f in findings)
    md = MOD.render_markdown({**report, "findings": findings})
    assert "A4_core4_c4096" in md
    assert "11.20" in md


def test_inspect_gguf_header_and_regions(tmp_path: Path):
    # Minimal valid GGUF v3 with 2 KVs and 3 tensors (token_embd, core MoE NVFP4, prelude MoE NVFP4)
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, 3, 3)  # version=3, n_tensors=3, n_kv=3
    # KV 1: general.architecture = "inkling2_loop" (type 8)
    out += _pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("inkling2_loop")
    # KV 2: inkling2_loop.loop_start = 6 (type 4 = uint32)
    out += _pack_gguf_str("inkling2_loop.loop_start") + struct.pack("<II", 4, 6)
    # KV 3: inkling2_loop.loop_end = 15 (type 4 = uint32)
    out += _pack_gguf_str("inkling2_loop.loop_end") + struct.pack("<II", 4, 15)
    # Tensor 1: token_embd.weight [2304, 1024] Q8_0 (type 8)
    out += _pack_gguf_str("token_embd.weight") + struct.pack("<IQQIQ", 2, 2304, 1024, 8, 0)
    # Tensor 2: blk.6.ffn_gate_up_exps.weight [2304, 2304, 8] NVFP4 (type 40)
    out += _pack_gguf_str("blk.6.ffn_gate_up_exps.weight") + struct.pack("<IQQQIQ", 3, 2304, 2304, 8, 40, 0)
    # Tensor 3: blk.0.ffn_down_exps.weight [1152, 2304, 8] NVFP4 (type 40)
    out += _pack_gguf_str("blk.0.ffn_down_exps.weight") + struct.pack("<IQQQIQ", 3, 1152, 2304, 8, 40, 0)

    p = tmp_path / "mini.gguf"
    p.write_bytes(bytes(out))

    info = MOD.inspect_gguf(p)
    assert info["meta"]["architecture"] == "inkling2_loop"
    assert info["meta"]["loop_start"] == 6
    assert info["meta"]["loop_end"] == 15
    assert info["moe_exps_dtypes"] == ["NVFP4"]
    assert info["bytes_by_region_mib"]["moe_exps_core_6_14"] > 20.0
    assert info["bytes_by_region_mib"]["moe_exps_prelude_0_5"] > 10.0
    assert info["est_gpu_weights_default_ot_mib"] == info["bytes_by_region_mib"]["moe_exps_core_6_14"]


def test_compute_itl_stats():
    stats = MOD.compute_itl_stats([10.5, 10.6, 10.75, 10.85, 11.35], t_start=10.0)
    assert stats["ttft_ms"] == 500.0
    assert stats["itl_min_ms"] == 100.0
    assert stats["itl_max_ms"] == 500.0
    assert stats["n_chunks"] == 5


def test_inspect_gguf_dot_loop_keys_and_moe_cache_ab(tmp_path: Path):
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, 2, 4)
    out += _pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("inkling2_loop")
    out += _pack_gguf_str("inkling2_loop.loop.start") + struct.pack("<II", 4, 6)
    out += _pack_gguf_str("inkling2_loop.loop.end") + struct.pack("<II", 4, 18)
    out += _pack_gguf_str("inkling2_loop.loop.count") + struct.pack("<II", 4, 3)
    out += _pack_gguf_str("blk.16.ffn_gate_up_exps.weight") + struct.pack("<IQQQIQ", 3, 2304, 2304, 8, 40, 0)
    out += _pack_gguf_str("blk.20.ffn_down_exps.weight") + struct.pack("<IQQQIQ", 3, 1152, 2304, 8, 8, 0)

    p = tmp_path / "Inkling-2-Mini.gguf"
    p.write_bytes(bytes(out))
    info = MOD.inspect_gguf(p)
    assert info["meta"]["loop_start"] == 6
    assert info["meta"]["loop_end"] == 18
    assert info["meta"]["loop_count"] == 3
    assert info["bytes_by_region_mib"]["moe_exps_core_6_17"] > 20.0
    assert info["bytes_by_region_mib"]["moe_exps_epilogue_18_23"] > 10.0

    # Verify MoE cache size parsing and A16-A22 cases (including DSpark auto-detect)
    m = MOD.parse_llama_log_metrics("impl:      CUDA0 MoE cache size =  1792.00 MiB for 14500.00 MiB of host experts")
    assert m["cuda_total_mib"] == 1792.0
    (tmp_path / "dspark-Inkling-2-Mini-BF16-mainline.gguf").write_bytes(b"")
    cases = {c["id"]: c for c in MOD.build_ab_cases(8192, 8, model_path=p)}
    assert "A16_op_offload_ub1024_cache1792_c0" in cases
    assert "A17_op_offload_ub2048_cache1408_c0" in cases
    assert "A22_op_offload_ub1024_cache1536_dspark" in cases
    assert "--op-offload" in cases["A17_op_offload_ub2048_cache1408_c0"]["args"]
    # Verify A23-A26 idle-silicon harvest cases build cleanly on top of A21
    assert "A23_op_offload_ub2048_core4_borrow384_c80" in cases
    a23_args = cases["A23_op_offload_ub2048_core4_borrow384_c80"]["args"]
    assert a23_args[a23_args.index("-ub") + 1] == "2048"
    assert a23_args[a23_args.index("--moe-cache-mib") + 1] == "384"
    assert a23_args[a23_args.index("--moe-cache-cpu-share") + 1] == "0.80"
    assert a23_args[a23_args.index("--spec-type") + 1] == "ngram-mod"
    assert cases["A24_op_offload_ub2048_core4_q8kv"]["args"][cases["A24_op_offload_ub2048_core4_q8kv"]["args"].index("-ctk") + 1] == "q8_0"
    assert "A25_op_offload_ub2048_core4_q8kv_borrow256_c80" in cases
    a26_args = cases["A26_op_offload_ub2048_core5_q4kv"]["args"]
    assert a26_args[a26_args.index("-ot") + 1] == MOD.CORE5_INKLING_MINI_OT
    a27_args = cases["A27_op_offload_ub2048_core4_borrow_only_c80"]["args"]
    assert a27_args[a27_args.index("--moe-cache-mib") + 1] == "-1"
    assert a27_args[a27_args.index("--moe-cache-cpu-share") + 1] == "0.80"
    assert cases["A28_op_offload_ub2048_core4_q4kv_no_host_prefetch"]["env"]["GGML_SCHED_HOST_PREFETCH"] == "0"
    a29_args = cases["A29_op_offload_ub2048_core4_borrow_only_c72"]["args"]
    assert a29_args[a29_args.index("--moe-cache-mib") + 1] == "-1"
    assert a29_args[a29_args.index("--moe-cache-cpu-share") + 1] == "0.72"
    a30_args = cases["A30_op_offload_ub2048_core4_q8kv_borrow_only_c72"]["args"]
    assert a30_args[a30_args.index("-ctk") + 1] == "q8_0"
    a31_args = cases["A31_best_a28_a30_core4_q8kv_cache512_c72"]["args"]
    assert a31_args[a31_args.index("--moe-cache-mib") + 1] == "512"
    assert a31_args[a31_args.index("--moe-cache-cpu-share") + 1] == "0.72"
    a32_args = cases["A32_best_a28_a30_core5_q8kv_borrow_c72"]["args"]
    assert a32_args[a32_args.index("-ot") + 1] == MOD.CORE5_INKLING_MINI_OT
    assert a32_args[a32_args.index("--moe-cache-mib") + 1] == "-1"
    assert "A33_best_a28_a30_core5_q8kv_cache256_c72" in cases
    assert "--spec-type" not in cases["A34_nospec_lossless_core5_q8kv_cache256_c72"]["args"]
    assert cases["A35_nospec_lossless_core6_q8kv_borrow_c72"]["args"][cases["A35_nospec_lossless_core6_q8kv_borrow_c72"]["args"].index("-ot") + 1] == MOD.CORE6_INKLING_MINI_OT
    assert cases["A37_nospec_dynk_p72_k3_core5_q8kv_cache256_c72"]["env"]["LLAMA_MOE_DYN_TOP_P"] == "0.72"
    assert cases["A38_nospec_dynk_p65_k2_core6_q8kv_borrow_c72"]["env"]["LLAMA_MOE_DYN_MIN_K"] == "2"
    a39 = cases["A39_vram2x_dyn12_3584_q8kv_p65_k2_c72"]
    assert a39["args"][a39["args"].index("-ot") + 1] == MOD.ALL_CPU_MOE_OT
    assert a39["args"][a39["args"].index("--moe-cache-mib") + 1] == "3584"
    assert a39["env"]["LLAMA_MOE_DYN_TOP_P"] == "0.65"
    assert "LLAMA_MOE_DYN_TOP_P" not in cases["A42_vram2x_dyn12_3584_q8kv_lossless_c72"]["env"]
    a44 = cases["A44_30tps_core6_cache512_ingraph_k3_outer2"]
    assert a44["args"][a44["args"].index("--moe-cache-cpu-share") + 1] == "0.0"
    assert a44["env"]["LLAMA_MOE_CACHE_LOOPED_ONLY"] == "1"
    assert a44["env"]["LLAMA_MOE_DECODE_K_CORE"] == "3"
    assert a44["env"]["LLAMA_MOE_DECODE_K_OUTER"] == "2"
    a45 = cases["A45_30tps_core7_ingraph_p0k2_p1k3_p2k4_outer2"]
    assert a45["args"][a45["args"].index("-ot") + 1] == MOD.CORE7_INKLING_MINI_OT
    assert a45["env"]["LLAMA_MOE_DECODE_K_PASS0"] == "2"
    assert "A47_30tps_core6_cache512_ingraph_lossless" in cases
    assert "A48_30tps_core7_ingraph_k2_outer2" in cases
    assert cases["A50_a48_plus_pascal_graphs"]["env"]["GGML_CUDA_ALLOW_PASCAL_GRAPHS"] == "1"
    assert "GGML_CUDA_DISABLE_GRAPHS" not in cases["A50_a48_plus_pascal_graphs"]["env"]
    assert cases["A52_30tps_a48_graphs_affinity_06"]["env"]["LLAMA_MOE_CACHE_AFFINITY_BONUS"] == "0.06"
    assert cases["A54_30tps_pure_gpu_48L_single_graph"]["env"]["LLAMA_MOE_CACHE_BORROW_ALL"] == "1"
    assert cases["A55_50tps_a53_pascal_fusion"]["env"]["GGML_CUDA_ALLOW_PASCAL_FUSION"] == "1"
    assert cases["A56_50tps_loop2_core7_k2_fusion_graphs"]["env"]["LLAMA_INKLING_LOOP_PASSES"] == "2"
    a57 = cases["A57_50tps_loop2_core8_ub1024_k1o_k2c_k4g"]
    assert a57["args"][a57["args"].index("-ot") + 1] == MOD.CORE8_INKLING_MINI_OT
    assert a57["env"]["LLAMA_MOE_DECODE_K_OUTER"] == "1"
    a58 = cases["A58_50tps_loop1_core8_k2_gpu8_fusion_graphs"]
    assert a58["env"]["LLAMA_INKLING_LOOP_PASSES"] == "1"
    assert a58["env"]["LLAMA_MOE_DECODE_K"] == "2"
    a60 = cases["A60_50tps_loop1_core9_ub1024_pure_gpu_1graph"]
    assert a60["args"][a60["args"].index("-ot") + 1] == MOD.CORE9_INKLING_MINI_OT
    assert a60["env"]["LLAMA_MOE_CACHE_BORROW_ALL"] == "1"
    a61 = cases["A61_50tps_48L_core0_cache3072_warmlock16_k2"]
    assert a61["args"][a61["args"].index("--moe-cache-mib") + 1] == "3072"
    assert a61["env"]["LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM"] == "16"
    assert cases["A62_50tps_loop2_core0_cache3072_warmlock16_k2"]["env"]["LLAMA_INKLING_LOOP_PASSES"] == "2"
    assert cases["A63_50tps_loop1_core0_cache3072_warmlock16_k4"]["env"]["LLAMA_MOE_DECODE_K"] == "4"
    assert cases["A64_50tps_loop1_core0_cache3072_warmlock16_k2"]["env"]["LLAMA_MOE_DECODE_K"] == "2"
    assert cases["A65_50tps_loop1_core7_nocache_k1h_k4g"]["args"][cases["A65_50tps_loop1_core7_nocache_k1h_k4g"]["args"].index("--moe-cache-mib") + 1] == "0"
    assert "A66_50tps_48L_a55_true_nvfp4_ingraph" in cases
    a67 = cases["A67_coh_48L_core0_cache3072_warmlock24_k2_samestream"]
    assert a67["env"]["GGML_CUDA_CACHE_SAME_STREAM"] == "1"
    assert a67["env"]["LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM"] == "24"
    assert "LLAMA_INKLING_LOOP_PASSES" not in a67["env"]
    assert cases["A69_coh_48L_core0_cache3072_affinity10_k2_samestream"]["env"]["LLAMA_MOE_CACHE_SINGLE_PASS"] == "1"
    assert cases["A71_coh_48L_core0_cache3328_q4kv_warmlock28_k2_samestream"]["args"][cases["A71_coh_48L_core0_cache3328_q4kv_warmlock28_k2_samestream"]["args"].index("-ctk") + 1] == "q4_0"
    assert "A72_coh_36L_loop2_core0_cache3072_warmlock24_k2_samestream" in cases
    assert cases["A73_max_48L_shortlist4k_k2_warmlock24"]["env"]["LLAMA_OUTPUT_SHORTLIST_K"] == "4096"
    assert cases["A75_max_48L_shortlist4k_skip_p0_k2_warmlock24"]["env"]["LLAMA_INKLING_SKIP_MOE_PASS0"] == "1"
    assert "A76_max_48L_shortlist4k_skip_p0_k1_q4kv" in cases
    assert "A77_max_36L_loop2_shortlist4k_k1_q4kv" in cases
    assert cases["A78_75tps_48L_fastwarm_shortlist4k_k2"]["env"]["LLAMA_MOE_CACHE_FAST_WARM_ROUTE"] == "1"
    assert cases["A79_75tps_48L_fastwarm_shortlist4k_skip_p0_k1_q4kv"]["env"]["LLAMA_INKLING_SKIP_MOE_PASS0"] == "1"
    assert cases["A81_75tps_36L_loop2_fastwarm_shortlist4k_k1_q4kv"]["env"]["LLAMA_INKLING_LOOP_PASSES"] == "2"
    assert MOD.check_output_coherence("1. CPU caches store hot tiles of matrices in fast L1 and L2 SRAM to reduce DRAM traffic.")["ok"] is True
    assert MOD.check_output_coherence("the the the the the the the the the the the the the the the the the the")["ok"] is False
    assert MOD.check_output_coherence("@@@ ### $$$ %%% ^^^ &&& *** ((( )))")["ok"] is False
