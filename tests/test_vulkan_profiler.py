from __future__ import annotations

import http.server
import json
import struct
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import profile_vulkan_decode as pvd  # noqa: E402


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_synthetic_gguf(
    path: Path,
    *,
    arch: str = "qwen3moe",
    layers: int = 32,
    emb: int = 4096,
    heads: int = 32,
    kv_heads: int | list[int] = 8,
    expert_count: int = 8,
    expert_used: int = 2,
    tensors: list[tuple[str, list[int], int]] | None = None,
) -> Path:
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str(arch)),
        ("general.name", 8, _pack_str("Synthetic-Test")),
        (f"{arch}.block_count", 4, struct.pack("<I", layers)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", emb)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", heads)),
    ]
    if isinstance(kv_heads, list):
        arr = struct.pack("<IQ", 4, len(kv_heads)) + b"".join(struct.pack("<I", v) for v in kv_heads)
        kvs.append((f"{arch}.attention.head_count_kv", 9, arr))
    else:
        kvs.append((f"{arch}.attention.head_count_kv", 4, struct.pack("<I", kv_heads)))
    if expert_count > 0:
        kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", expert_count)))
        kvs.append((f"{arch}.expert_used_count", 4, struct.pack("<I", expert_used)))
    # Include a tokenizer array to confirm skipping works cleanly.
    tok_arr = struct.pack("<IQ", 8, 2) + _pack_str("hello") + _pack_str("world")
    kvs.append(("tokenizer.ggml.tokens", 9, tok_arr))

    if tensors is None:
        # (name, dims, ggml_type_id): 12 = Q4_K (144 B / 256 elems), 14 = Q6_K (210 B / 256 elems)
        tensors = [
            ("token_embd.weight", [4096, 32768], 12),
            ("blk.0.attn_q.weight", [4096, 4096], 12),
            ("blk.0.ffn_gate_exps.weight", [4096, 2048, 8], 12),
            ("output.weight", [4096, 32768], 14),
            ("blk.32.nextn.eh_proj.weight", [4096, 4096], 12),
        ]

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, vb in kvs:
        header += _pack_str(k) + struct.pack("<I", vt) + vb
    offset = 0
    for tname, dims, ttype in tensors:
        header += _pack_str(tname)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ttype, offset)
        offset += 1024
    path.write_bytes(bytes(header))
    return path


def test_inspect_gguf_moe_and_hybrid_physics(tmp_path: Path) -> None:
    gguf_path = _build_synthetic_gguf(
        tmp_path / "moe.gguf",
        arch="qwen3moe",
        layers=4,
        emb=4096,
        heads=32,
        kv_heads=[8, 0, 8, 0],  # hybrid: 2 attention layers, 2 recurrent layers
        expert_count=8,
        expert_used=2,
    )
    info = pvd.inspect_gguf_model(gguf_path)
    assert info["is_moe"] is True
    assert info["expert_count"] == 8
    assert info["expert_used"] == 2
    assert info["is_hybrid_recurrent"] is True
    assert info["attention_layers"] == 2
    assert info["total_kv_head_layers"] == 16.0
    assert info["has_embedded_mtp"] is True
    # Active weights exclude token_embd and MTP, and scale routed experts by 2/8.
    attn_b = ((4096 * 4096) // 256) * 144
    out_b = ((4096 * 32768) // 256) * 210
    exps_b = ((4096 * 2048 * 8) // 256) * 144
    expected_active = attn_b + out_b + int(round(exps_b * (2 / 8)))
    assert info["active_weight_bytes_per_token"] == expected_active

    # KV bytes read at ctx_pos=1024 with f16 vs q8_0
    kv_f16 = pvd.estimate_kv_read_bytes_per_token(info, 1024, "f16", "f16")
    kv_q8 = pvd.estimate_kv_read_bytes_per_token(info, 1024, "q8_0", "q8_0")
    assert kv_f16 == int(16 * 1024 * (128 * 2 + 128 * 2))
    assert kv_q8 < kv_f16 * 0.6


def test_parse_vulkan_log_and_roofline_split_vs_full() -> None:
    sample_log = "\n".join([
        "ggml_vulkan: Found 1 Vulkan devices:",
        "ggml_vulkan: 0 = NVIDIA GeForce GTX 1070 Ti (NVIDIA) | uma: 0 | fp16: 1 | bf16: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: none",
        "llama_model_load_from_file_impl: using device Vulkan0 (NVIDIA GeForce GTX 1070 Ti) (0000:01:00.0) - 7420 MiB free",
        "load_tensors: offloaded 20/32 layers to GPU",
        "load_tensors:      Vulkan0 model buffer size =  4000.00 MiB",
        "load_tensors:  Vulkan_Host model buffer size =  2000.00 MiB",
        "llama_kv_cache:      Vulkan0 KV buffer size =   512.00 MiB",
        "llama_context:      Vulkan0 compute buffer size =   240.00 MiB",
        "statistics ngram_mod: #calls = 120, #gen drafts = 10, #acc drafts = 2, #gen tokens = 480, #acc tokens = 12",
    ])
    rt = pvd.parse_llama_server_log(sample_log)
    assert rt["gpu_devices"] == 1
    assert rt["fp16"] == 1
    assert rt["int_dot"] == 1
    assert rt["matrix_cores"] == "none"
    assert rt["offloaded_layers"] == 20
    assert rt["total_layers"] == 32
    assert rt["gpu_model_mib"] == 4000.0
    assert rt["cpu_model_mib"] == 2000.0
    assert rt["total_gpu_mib"] == 4752.0
    assert len(rt["spec_stats"]) == 1

    model_info = {
        "is_moe": False,
        "active_weight_bytes_per_token": 6000 * 1024 * 1024,
        "total_kv_head_layers": 256,
        "key_dim": 128,
        "val_dim": 128,
    }
    hw = {"gpu_peak_bw_gbs": 256.3, "ram_peak_bw_gbs": 51.2}
    rf = pvd.compute_roofline(model_info, rt, hw, ctx_pos=512, ctk="f16", ctv="f16", measured_tok_s=8.7)
    # All-GPU ceiling should be much higher than split GPU+CPU ceiling
    assert rf["all_gpu_roofline_tok_s"] > 35.0
    assert rf["split_roofline_tok_s"] < 20.0
    assert rf["pct_of_split_roofline"] > 40.0
    assert rf["t_cpu_floor_ms"] > rf["t_gpu_floor_ms"]


def test_variant_matrix_and_findings_report() -> None:
    base = [
        "-m", "/models/m.gguf", "--host", "127.0.0.1", "--port", "8091",
        "-c", "8192", "-ngl", "999", "-t", "8", "--metrics", "--no-ui",
        "-fa", "on", "--device", "Vulkan0", "-np", "1", "--jinja",
        "--load-mode", "none", "--no-op-offload",
        "-ub", "512", "-ctk", "f16", "-ctv", "f16",
        "-ot", "^blk\\.(0|1|2)\\.ffn_.*_exps\\.=CPU",
        "-fit", "off",
    ]
    variants = pvd.build_variant_matrix(base, {"has_embedded_mtp": True}, mode="full")
    by_name = {v["name"]: v for v in variants}
    assert {"current_defaults", "stock_fit_baseline", "kv_q8", "fa_off", "threads_6",
            "poll100", "op_offload_on", "ub256", "vk_no_host_vis_vidmem",
            "ngram_small_8_16", "load_mode_none", "draft_mtp"}.issubset(by_name.keys())
    assert "-ot" not in by_name["stock_fit_baseline"]["args"]
    assert by_name["stock_fit_baseline"]["args"][by_name["stock_fit_baseline"]["args"].index("-ngl") + 1] == "auto"
    assert by_name["stock_fit_baseline"]["args"][by_name["stock_fit_baseline"]["args"].index("-fitt") + 1] == "256"
    assert by_name["kv_q8"]["args"][by_name["kv_q8"]["args"].index("-ctk") + 1] == "q8_0"
    assert by_name["fa_off"]["args"][by_name["fa_off"]["args"].index("-fa") + 1] == "off"
    assert by_name["threads_6"]["args"][by_name["threads_6"]["args"].index("-t") + 1] == "6"
    assert by_name["vk_no_host_vis_vidmem"]["env"]["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"] == "1"

    # Verify VRAM-delta fallback infers partial CPU offload when log_runtime has 0/0.
    inferred_rf = pvd.compute_roofline(
        {
            "is_moe": True, "layers": 24, "expert_count": 128, "expert_used": 8,
            "loop_start": 6, "loop_end": 18, "loop_count": 3,
            "tensor_bytes": 16 * 1024 ** 3, "non_emb_dense_mib": 1266.0, "routed_experts_mib": 14094.0,
            "active_weight_bytes_per_token": 3825 * 1024 ** 2,
            "total_kv_head_layers": 192.0, "key_dim": 128, "val_dim": 128, "sliding_window": 1024,
        },
        {"gpu_model_mib": 0.0, "cpu_model_mib": 0.0},
        {"gpu_peak_bw_gbs": 256.3, "ram_peak_bw_gbs": 51.2, "nvidia_smi": {"vram_used_mib": 850.0, "max_mem_clock_mhz": 4004.0}},
        ctx_pos=256, ctk="f16", ctv="f16", measured_tok_s=10.2,
        gpu_telemetry={"vram_used_mib": {"median": 7800.0}, "mem_clock_mhz": {"median": 4455.0}},
    )
    assert inferred_rf["inferred_split"] is True
    assert inferred_rf["cpu_read_mib_per_tok"] > 100.0
    assert inferred_rf["gpu_peak_bw_gbs"] > 280.0  # reflects OC 4455 MHz VRAM clock

    # Verify automated root-cause analyzer flags core-first -ot gain & full GPU offload cleanly.
    fake_report = {
        "timestamp": "2026-12-16T15:20:00+00:00",
        "mode": "standard",
        "hardware": {"gpu_name": "GTX 1070 Ti", "gpu_peak_bw_gbs": 256.3, "ram_peak_bw_gbs": 51.2, "nvidia_smi": {"max_mem_clock_mhz": 4004}},
        "model": {"path": "/models/m.gguf", "file_gib": 6.0, "shards": 1, "architecture": "qwen3", "layers": 32, "attention_layers": 32,
                  "is_hybrid_recurrent": False, "active_weight_mib_per_token": 5500, "active_weight_gib_per_token": 5.37,
                  "non_emb_dense_mib": 5500, "routed_experts_mib": 0, "quant_mib": {"Q4_K": 5500}},
        "variants": [
            {
                "name": "stock_fit_baseline", "ctk": "f16", "ctv": "f16",
                "log_runtime": {"offloaded_layers": 28, "total_layers": 32, "gpu_model_mib": 4900, "cpu_model_mib": 600, "gpu_kv_mib": 512, "gpu_compute_mib": 240},
                "prose_probe": {"decode_tok_s": 10.2, "itl_ms": {"p50": 98.0, "p99": 104.0}},
                "code_probe": {"decode_tok_s": 10.0},
                "roofline": {"split_roofline_tok_s": 25.0, "pct_of_split_roofline": 40.8, "all_gpu_roofline_tok_s": 44.0},
            },
            {
                "name": "current_defaults", "ctk": "f16", "ctv": "f16",
                "log_runtime": {"offloaded_layers": 32, "total_layers": 32, "gpu_model_mib": 5500, "cpu_model_mib": 0, "gpu_kv_mib": 512, "gpu_compute_mib": 240},
                "prose_probe": {"decode_tok_s": 39.5, "itl_ms": {"p50": 25.1, "p99": 28.0},
                                "gpu_telemetry": {"sample_count": 5, "gpu_util_pct": {"median": 96.0}, "mem_clock_mhz": {"median": 3802.0}, "vram_used_mib": {"max": 6800.0}, "vram_total_mib": 8192.0}},
                "code_probe": {"decode_tok_s": 39.2},
                "roofline": {"split_roofline_tok_s": 44.0, "pct_of_split_roofline": 89.8, "all_gpu_roofline_tok_s": 44.0, "pct_of_all_gpu_roofline": 89.8, "effective_bw_gbs": 230.0, "gpu_peak_bw_gbs": 256.3},
            },
        ],
        "depth_sweep": [
            {"actual_prompt_tokens": 128, "prefill_tok_s": 400.0, "decode_tok_s": 39.5, "itl_p50_ms": 25.1, "itl_p99_ms": 28.0},
            {"actual_prompt_tokens": 4128, "prefill_tok_s": 360.0, "decode_tok_s": 30.0, "itl_p50_ms": 33.1, "itl_p99_ms": 36.0},
        ],
        "depth_sweep_variant": "current_defaults",
    }
    findings = pvd.analyze_bottlenecks(fake_report)
    joined = "\n".join(findings)
    assert "CORE-FIRST -OT VS STOCK -FIT" in joined
    assert "FULL GPU OFFLOAD" in joined
    assert "CONTEXT DEPTH SCALING" in joined

    fake_report["findings"] = findings
    md = pvd.render_markdown_report(fake_report)
    assert "# LocalAI Vulkan Decode Roofline Profile" in md
    assert "`current_defaults`" in md
    assert "39.50" in md


def test_nanbeige_loop_physics_cuda_logs_and_live_only_roofline(tmp_path: Path) -> None:
    # Synthetic Nanbeige whole-model 2x looped transformer (num_loops=2, no loop.start/end).
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str("nanbeige")),
        ("general.name", 8, _pack_str("Nanbeige4.3-3B-Test")),
        ("nanbeige.block_count", 4, struct.pack("<I", 22)),
        ("nanbeige.num_loops", 4, struct.pack("<I", 2)),
        ("nanbeige.embedding_length", 4, struct.pack("<I", 3072)),
        ("nanbeige.attention.head_count", 4, struct.pack("<I", 48)),
        ("nanbeige.attention.head_count_kv", 4, struct.pack("<I", 8)),
        ("nanbeige.attention.key_length", 4, struct.pack("<I", 128)),
        ("nanbeige.attention.value_length", 4, struct.pack("<I", 128)),
    ]
    tensors = [
        ("token_embd.weight", [3072, 166144], 8),  # Q8_0 (34 B / 32 elems)
        ("blk.0.attn_q.weight", [3072, 6144], 8),
        ("blk.0.ffn_gate.weight", [3072, 8192], 8),
        ("output.weight", [3072, 166144], 8),
    ]
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, vb in kvs:
        header += _pack_str(k) + struct.pack("<I", vt) + vb
    offset = 0
    for tname, dims, ttype in tensors:
        header += _pack_str(tname) + struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ttype, offset)
        offset += 1024
    gguf_path = tmp_path / "nanbeige.gguf"
    gguf_path.write_bytes(bytes(header))

    info = pvd.inspect_gguf_model(gguf_path)
    assert info["loop_count"] == 2
    assert info["total_kv_head_layers"] == 22 * 8 * 2  # 44 effective KV layers
    attn_b = ((3072 * 6144) // 32) * 34
    ffn_b = ((3072 * 8192) // 32) * 34
    out_b = ((3072 * 166144) // 32) * 34
    # Layers run 2x, output head runs 1x, token_embd excluded.
    assert info["active_weight_bytes_per_token"] == out_b + (attn_b + ffn_b) * 2
    assert pvd.estimate_kv_read_bytes_per_token(info, 8192, "f16", "f16") == 1408 * 1024 * 1024

    # CUDA log parsing + --live-only must not falsely infer CPU offload when nvidia-smi reflects live server VRAM.
    cuda_log = "\n".join([
        "ggml_cuda_init: found 1 CUDA devices:",
        "  Device 0: NVIDIA GeForce GTX 1070 Ti, compute capability 6.1",
        "load_tensors: offloaded 45/45 layers to GPU",
        "load_tensors:        CUDA0 model buffer size =  4225.56 MiB",
        "llama_kv_cache:      CUDA0 KV buffer size =   748.00 MiB",
        "llama_context:      CUDA0 compute buffer size =   320.00 MiB",
    ])
    rt = pvd.parse_llama_server_log(cuda_log)
    assert rt["backend"] == "cuda"
    assert "# LocalAI CUDA Decode Roofline Profile" in pvd.render_markdown_report({
        "variants": [{"name": "inkling_residency", "log_runtime": rt}],
    })
    (tmp_path / "ggml-cuda.dll").touch()
    assert pvd._infer_backend(str(tmp_path / "llama-server.exe")) == "cuda"
    assert rt["gpu_devices"] == 1
    assert rt["gpu_device_name"] == "NVIDIA GeForce GTX 1070 Ti"
    assert rt["gpu_model_mib"] == 4225.56
    assert rt["gpu_kv_mib"] == 748.0

    live_rf = pvd.compute_roofline(
        info,
        {"gpu_model_mib": 0.0, "cpu_model_mib": 0.0},
        {"gpu_peak_bw_gbs": 256.3, "ram_peak_bw_gbs": 51.2, "nvidia_smi": {"vram_used_mib": 6625.0, "max_mem_clock_mhz": 4004.0}},
        ctx_pos=132, ctk="f16", ctv="f16", measured_tok_s=26.0,
        gpu_telemetry={"vram_used_mib": {"median": 6614.0}, "mem_clock_mhz": {"median": 4455.0}},
        is_live_only=True,
    )
    assert live_rf["inferred_split"] is False
    assert live_rf["cpu_read_mib_per_tok"] == 0.0

    # CUDA variant matrix includes Pascal CUDA graphs, fusion check, Q8_0/Q5_1 KV, and hybrid ngram-mod,draft-dflash2.
    cuda_vars = pvd.build_variant_matrix(
        ["-m", str(gguf_path), "-c", "8192", "-ngl", "999", "-ctk", "q8_0", "-ctv", "q8_0"],
        info,
        mode="standard",
        backend="cuda",
        draft_model="/models/Nanbeige4.3-3B-Dflash2-Q4_K_M-shortlist32k.gguf",
    )
    by_name = {v["name"]: v for v in cuda_vars}
    assert {
        "cuda_pascal_graphs", "cuda_no_fusion", "kv_f16", "kv_q8_q5_1", "kv_q5_1",
        "draft_dflash2", "draft_dflash2_ngram",
    }.issubset(by_name.keys())
    assert by_name["cuda_pascal_graphs"]["env"]["GGML_CUDA_ALLOW_PASCAL_GRAPHS"] == "1"
    assert by_name["draft_dflash2"]["args"][by_name["draft_dflash2"]["args"].index("--spec-type") + 1] == "draft-dflash2"
    assert by_name["draft_dflash2"]["args"][by_name["draft_dflash2"]["args"].index("-ctkd") + 1] == "q8_0"
    hyb_args = by_name["draft_dflash2_ngram"]["args"]
    assert hyb_args[hyb_args.index("--spec-type") + 1] == "ngram-mod,draft-dflash2"
    assert hyb_args[hyb_args.index("--spec-ngram-mod-n-min") + 1] == "8"
    assert hyb_args[hyb_args.index("--spec-ngram-mod-n-max") + 1] == "16"
    assert by_name["draft_dflash2_ngram"]["env"]["LLAMA_SPEC_DFLASH_NGRAM_EXTEND"] == "1"
    assert pvd._split_kv_type("q8_0/q5_1") == ("q8_0", "q5_1")
    assert "vk_no_host_vis_vidmem" not in by_name


def test_run_decode_probe_against_mock_sse_server() -> None:
    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            prompt = json.loads(self.rfile.read(length))["messages"][0]["content"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"content": "hello", "reasoning_content": prompt}}]},
                {"choices": [{"delta": {"content": " world"}}]},
                {
                    "choices": [{"delta": {"content": "!"}, "finish_reason": "stop"}],
                    "timings": {
                        "prompt_n": 32,
                        "cache_n": 0,
                        "prompt_ms": 40.0,
                        "prompt_per_second": 800.0,
                        "predicted_n": 3,
                        "predicted_ms": 60.0,
                        "predicted_per_second": 50.0,
                    },
                },
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = pvd.run_decode_probe(port, "test prompt", max_tokens=16)
        assert res["error"] is None
        assert res["decode_tok_s"] == 50.0
        assert res["prompt_n"] == 32
        assert res["predicted_n"] == 3
        assert res["stream_chunks"] == 3
        assert res["itl_ms"] is not None
        assert res["itl_ms"]["p50"] >= 0.0
        changed = pvd.run_decode_probe(port, "same length", max_tokens=16)
        assert res["content_chars"] == changed["content_chars"]
        assert res["reasoning_chars"] == changed["reasoning_chars"]
        assert res["output_sha256"] != changed["output_sha256"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_inkling_residency_requires_exact_outputs_and_measured_gains() -> None:
    probe = {"output_sha256": "abc", "content_chars": 4, "finish_reason": "stop", "server_decode_tok_s": 10}
    faster = {**probe, "server_decode_tok_s": 11}
    base = {"prose_probe": probe, "code_probe": probe, "n_ctx_actual": 8192, "log_runtime": {"gpu_model_mib": 5000}}
    candidate = {**base, "prose_probe": faster, "code_probe": faster, "log_runtime": {"gpu_model_mib": 5450}}
    assert not pvd.check_inkling_residency(base, candidate)
    for change in ({"output_sha256": "def"}, {"content_chars": 0}, {"error": "timeout"},
                   {"finish_reason": None}, {"server_decode_tok_s": 10}):
        assert pvd.check_inkling_residency(base, {**candidate, "code_probe": {**faster, **change}})
    assert pvd.check_inkling_residency(base, {**candidate, "log_runtime": base["log_runtime"]})
    assert pvd.check_inkling_residency(base, {**candidate, "n_ctx_actual": 4096})

    twice = {**probe, "server_decode_tok_s": 22}
    blocks = {**base, "prose_probe": twice, "code_probe": twice,
              "metrics": {"llamacpp:spec_decode_num_accepted_tokens_total": 30}}
    assert not pvd.check_inkling_residency(base, blocks, candidate)
    for change in ({"server_decode_tok_s": 21.999}, {"output_sha256": "def"},
                   {"server_decode_tok_s": None, "decode_tok_s": 40}):
        assert pvd.check_inkling_residency(base, {**blocks, "prose_probe": {**twice, **change}}, candidate)
    assert pvd.check_inkling_residency(base, {**blocks, "metrics": {}}, candidate)


def test_inkling_cache_counts_whole_run_memory_and_requires_speed_and_parity() -> None:
    rt = pvd.parse_llama_server_log("\n".join([
        "load_tensors: CUDA0 model buffer size = 1266.29 MiB",
        "init_dev: 20 layers: ubatches of up to 8 tokens look up and fill the cache within the graph",
        "init: CUDA0 MoE cache size = 1276.25 MiB for 14094.02 MiB of host experts, 75% of the misses on the CPU",
        "init: 20 layers, nvfp4:   223 slots (8.7%, 1.4 tokens worth)",
        "init:  4 layers, q8_0:    37 slots (7.2%, 1.2 tokens worth)",
        "borrow: CUDA0: moved 1 layers (q8_0) to the compute buffer, 10 slots, for ubatches of up to 1 tokens",
        "llama_context: CUDA0 compute buffer size = 103.00 MiB",
        "llama_kv_cache: CUDA0 KV buffer size = 470.62 MiB",
        "llama_moe_cache: ubatch <= 8: hits = 120, misses = 40 (30 on the CPU), hit rate = 75.00%, uploaded = 42.71 MiB",
    ]))
    assert rt["total_gpu_mib"] == 3116.16
    assert rt["expert_cache_graph_layers"] == 20
    assert rt["expert_cache_borrowed_slots"] == 10
    assert rt["expert_cache_stats"]["ubatch <= 8"]["uploaded_mib"] == 42.71
    probe = {"output_sha256": "same", "content_chars": 10, "finish_reason": "stop", "server_decode_tok_s": 13,
             "gpu_telemetry": {"vram_used_mib": {"max": 4100}}}
    base = {"prose_probe": probe, "code_probe": probe, "n_ctx_actual": 8192, "peak_vram_mib": 6400,
            "log_runtime": {"backend": "cuda", "gpu_model_mib": 5300}}
    fast = {**probe, "server_decode_tok_s": 65, "gpu_telemetry": {"vram_used_mib": {"max": 4200}}}
    run = {**base, "name": "cache", "log_runtime": rt, "args": ["--moe-cache-mib", "1280"], "code_probe": fast}
    assert pvd.inkling_peak_mib(run, None) is None
    assert pvd.inkling_peak_mib(run, 1200) == 3116.16
    run["peak_vram_mib"] = pvd.inkling_peak_mib(run, 1000)
    assert run["peak_vram_mib"] == 3200
    run["prose_probe"] = fast
    assert pvd.rank_inkling_caches([base, base, run])[1]
    for change in ({"peak_vram_mib": 3200.1}, {"peak_vram_mib": None}, {"log_runtime": {}},
                   {"log_runtime": {**rt, "expert_cache_groups": rt["expert_cache_groups"][:1]}},
                   {"log_runtime": {**rt, "expert_cache_cpu_pct": 0}},
                   {"args": ["-md", "draft.gguf"]},
                   {"prose_probe": {**fast, "output_sha256": "changed"}},
                   {"prose_probe": {**fast, "server_decode_tok_s": 64.999}}):
        assert not pvd.rank_inkling_caches([base, base, {**run, **change}])[1]
    slow = {**run, "name": "slow", "code_probe": {**fast, "server_decode_tok_s": 12.8}}
    partial = {**run, "prose_probe": probe}
    findings, passed = pvd.rank_inkling_caches([base, base, slow, partial])
    assert not passed and "REJECT slow" in findings[0]
    assert partial["efficiency_vs_static"] == {"prose_probe": 2, "code_probe": 10}


def test_cli_live_only_end_to_end(tmp_path: Path) -> None:
    gguf_path = _build_synthetic_gguf(tmp_path / "dense.gguf", arch="llama", layers=4, expert_count=0, expert_used=0)

    class MockLlamaHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/props":
                body = json.dumps({
                    "model_path": str(gguf_path),
                    "build_info": "b9999-test (clang)",
                    "default_generation_settings": {"n_ctx": 8192},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/metrics":
                body = b"# TYPE llamacpp:tokens_predicted_total counter\nllamacpp:tokens_predicted_total 24\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"content": "tok1"}}]},
                {
                    "choices": [{"delta": {"content": " tok2"}, "finish_reason": "stop"}],
                    "timings": {
                        "prompt_n": 24,
                        "cache_n": 0,
                        "prompt_ms": 20.0,
                        "prompt_per_second": 1200.0,
                        "predicted_n": 2,
                        "predicted_ms": 50.0,
                        "predicted_per_second": 40.0,
                    },
                },
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockLlamaHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_dir = tmp_path / "out"
        rc = pvd.main([
            "--live-only",
            "--live-port", str(port),
            "--model", str(gguf_path),
            "--tokens", "8",
            "--out-dir", str(out_dir),
        ])
        assert rc == 0
        json_out = out_dir / "vulkan_decode_profile.json"
        md_out = out_dir / "vulkan_decode_profile.md"
        assert json_out.exists() and md_out.exists()
        data = json.loads(json_out.read_text(encoding="utf-8"))
        assert data["mode"] == "live-only"
        assert data["variants"][0]["prose_probe"]["decode_tok_s"] == 40.0
        assert data["variants"][0]["metrics"]["llamacpp:tokens_predicted_total"] == 24.0
        assert "# LocalAI Vulkan Decode Roofline Profile" in md_out.read_text(encoding="utf-8")
    finally:
        srv.shutdown()
        srv.server_close()
