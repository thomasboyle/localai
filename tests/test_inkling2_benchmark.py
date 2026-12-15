#!/usr/bin/env python3
"""Unit tests for scripts/benchmark_inkling2_lossless.py (pure stdlib unittest)."""
from __future__ import annotations

import importlib.util
import math
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_inkling2_lossless.py"

spec = importlib.util.spec_from_file_location("benchmark_inkling2_lossless", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
spec.loader.exec_module(bench)


class TestInkling2LosslessBenchmark(unittest.TestCase):
    def test_vram_formulas_and_gpu_plan_match_js_module(self) -> None:
        self.assertEqual(bench.estimate_f16_kv_mib(8192, 256), 471.0)
        self.assertEqual(bench.estimate_f16_kv_mib(4096, 256), 343.0)
        self.assertEqual(bench.estimate_f16_kv_mib(8192, 1024), 591.0)
        self.assertEqual(bench.estimate_compute_mib(1024, True, True), 1028)
        self.assertEqual(bench.estimate_compute_mib(2048, True, True), 1228)
        self.assertEqual(bench.estimate_compute_mib(256, False, True), 428)
        self.assertEqual(bench.safe_wddm_cap_mib(6300, 8192), 5900)
        self.assertEqual(bench.safe_wddm_cap_mib(7400, 8192), 7000)
        self.assertEqual(bench.safe_wddm_cap_mib(None, None), 5500)

        p6300 = bench.choose_gpu_plan(6300, ctx=8192, total_vram_mib=8192)
        self.assertEqual(p6300.mode, "dyn12")
        self.assertEqual(p6300.kv_type, "f16")
        self.assertEqual(p6300.core_n, 0)
        self.assertTrue(p6300.op_offload)
        self.assertGreaterEqual(p6300.moe_cache_mib, 2800)
        self.assertEqual(p6300.moe_cache_cpu_share, 0.0)
        self.assertLessEqual(p6300.est_cuda_mib, 6300 - 400)

        p7400 = bench.choose_gpu_plan(7400, ctx=8192, total_vram_mib=8192)
        self.assertEqual(p7400.mode, "dyn12")
        self.assertEqual(p7400.core_n, 0)
        self.assertGreaterEqual(p7400.moe_cache_mib, 4000)
        self.assertLessEqual(p7400.est_cuda_mib, 7400 - 400)

        p_static = bench.choose_gpu_plan(6300, ctx=8192, mode="static", total_vram_mib=8192)
        self.assertEqual(p_static.mode, "static")
        self.assertEqual(p_static.core_n, 5)
        self.assertEqual(p_static.moe_cache_mib, 0)
        self.assertLessEqual(p_static.est_cuda_mib, 5900)

        p_ds = bench.choose_gpu_plan(7000, ctx=8192, dspark_path="dspark-inkling2-bf16.gguf", spec_mode="auto", total_vram_mib=8192)
        self.assertTrue(p_ds.use_dspark)
        self.assertEqual(p_ds.mode, "dyn12")
        self.assertEqual(p_ds.spec_mode, "dspark")

        p_ds_tight = bench.choose_gpu_plan(5800, ctx=8192, dspark_path="dspark-inkling2-bf16.gguf", spec_mode="auto", total_vram_mib=8192)
        self.assertFalse(p_ds_tight.use_dspark)
        self.assertEqual(p_ds_tight.spec_mode, "ngram")

    def test_profile_specs_enforce_f16_kv_and_zero_lossy_flags(self) -> None:
        profiles = bench.build_profile_specs(
            model_path="models/Inkling-2-Mini-UD-Q4_K_M.gguf",
            server_path="llama.cpp/build-cuda/bin/llama-server.exe",
            baseline_server_path=None,
            dspark_path="models/dspark-inkling2-bf16.gguf",
            free_vram_mib=7000.0,
            total_vram_mib=8192.0,
            ctx=8192,
            threads=8,
            port=8091,
        )
        self.assertEqual(
            [p.name for p in profiles],
            [
                "baseline_stock_t1",
                "optimized_static_safe_t1",
                "optimized_dyn12_t1",
                "optimized_dyn12_ngram",
                "optimized_dspark_spec",
            ],
        )
        for p in profiles:
            self.assertEqual(p.args[p.args.index("-ctk") + 1], "f16")
            self.assertEqual(p.args[p.args.index("-ctv") + 1], "f16")
            self.assertEqual(p.args[p.args.index("-tb") + 1], "16")
            joined = " ".join(p.args)
            for forbidden in ("q4_0", "q8_0", "decode-k", "shortlist"):
                self.assertNotIn(forbidden, joined)

        # Baseline disables Pascal opts; static & dyn12 enable them
        self.assertEqual(profiles[0].env_overrides["GGML_CUDA_ALLOW_PASCAL_GRAPHS"], "0")
        self.assertNotIn("--moe-cache-mib", profiles[1].args)
        self.assertEqual(profiles[2].args[profiles[2].args.index("--poll") + 1], "100")
        self.assertEqual(profiles[2].args[profiles[2].args.index("-ub") + 1], "1024")
        self.assertEqual(profiles[2].args[profiles[2].args.index("-b") + 1], "2048")
        self.assertIn("--op-offload", profiles[2].args)
        self.assertGreaterEqual(int(profiles[2].args[profiles[2].args.index("--moe-cache-mib") + 1]), 3500)
        self.assertEqual(profiles[2].args[profiles[2].args.index("--moe-cache-cpu-share") + 1], "0.0")
        self.assertEqual(profiles[2].env_overrides["LLAMA_MOE_CACHE_LOOPED_ONLY"], "1")
        self.assertEqual(profiles[2].env_overrides["LLAMA_MOE_CACHE_SINGLE_PASS"], "1")
        self.assertEqual(profiles[2].env_overrides["GGML_CUDA_CACHE_SAME_STREAM"], "1")
        self.assertEqual(profiles[2].env_overrides["LLAMA_MOE_CACHE_BORROW_TOKENS"], "4")
        self.assertEqual(profiles[2].env_overrides["GGML_CUDA_CACHE_FILL_BLOCKS"], "6")
        self.assertNotIn("--spec-type", profiles[2].args)
        self.assertEqual(profiles[3].args[profiles[3].args.index("--spec-type") + 1], "ngram-mod")
        self.assertEqual(profiles[4].args[profiles[4].args.index("--spec-type") + 1], "ngram-mod,draft-dspark")

        # Without DSpark sidecar, 4 profiles are emitted
        no_ds = bench.build_profile_specs(
            model_path="models/Inkling-2-Mini-UD-Q4_K_M.gguf",
            server_path="llama-server",
            baseline_server_path=None,
            dspark_path=None,
            free_vram_mib=6300.0,
            total_vram_mib=8192.0,
        )
        self.assertEqual(len(no_ds), 4)

        diag = bench.build_diagnostic_specs(
            model_path="models/Inkling-2-Mini-UD-Q4_K_M.gguf",
            server_path="llama-server",
            free_vram_mib=6300.0,
            total_vram_mib=8192.0,
        )
        self.assertEqual(diag[0].name, "diag_dyn12_ref")
        self.assertEqual(diag[0].env_overrides["GGML_CUDA_CACHE_FILL_BLOCKS"], "6")
        self.assertEqual(diag[1].env_overrides["GGML_CUDA_CACHE_FILL_BLOCKS"], "2")
        self.assertEqual(diag[2].env_overrides["GGML_CUDA_CACHE_FILL_BLOCKS"], "12")
        self.assertEqual(diag[3].args[diag[3].args.index("--moe-cache-cpu-share") + 1], "0.72")

    def test_clean_env_strips_twil_and_legacy_lossy_vars(self) -> None:
        cleaned = bench.build_clean_env(
            {
                "PATH": "/usr/bin",
                "GGML_CUDA_TWIL_MMVQ": "9",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DYN_TOP_P": "0.65",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.06",
                "LLAMA_MOE_CACHE_FAST_WARM_ROUTE": "1",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
                "LLAMA_INKLING_LOOP_PASSES": "2",
                "GGML_CUDA_DISABLE_GRAPHS": "1",
            },
            {"GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1", "LLAMA_MOE_CACHE_LOOPED_ONLY": "1"},
            ["GGML_CUDA_DISABLE_GRAPHS"],
        )
        self.assertEqual(cleaned["GGML_CUDA_ALLOW_PASCAL_GRAPHS"], "1")
        self.assertEqual(cleaned["LLAMA_MOE_CACHE_LOOPED_ONLY"], "1")
        self.assertEqual(cleaned["PATH"], "/usr/bin")
        for key in (
            "GGML_CUDA_TWIL_MMVQ",
            "LLAMA_MOE_DECODE_K_CORE",
            "LLAMA_MOE_DYN_TOP_P",
            "LLAMA_MOE_CACHE_AFFINITY_BONUS",
            "LLAMA_MOE_CACHE_FAST_WARM_ROUTE",
            "LLAMA_OUTPUT_SHORTLIST_K",
            "LLAMA_INKLING_LOOP_PASSES",
            "GGML_CUDA_DISABLE_GRAPHS",
        ):
            self.assertNotIn(key, cleaned)

    def test_parity_metrics_pass_warn_and_fail(self) -> None:
        base_payload = {
            "content": "hello world",
            "completion_probabilities": [
                {"id": 10, "token": "hello", "top_logprobs": [{"id": 10, "token": "hello", "logprob": -0.05}, {"id": 11, "token": "hi", "logprob": -3.0}]},
                {"id": 20, "token": " world", "top_logprobs": [{"id": 20, "token": " world", "logprob": -0.10}, {"id": 21, "token": " there", "logprob": -2.4}]},
            ],
        }
        # Exact bit-identical match -> PASS
        exact = bench.compute_parity_metrics(base_payload, base_payload)
        self.assertEqual(exact["exact_token_match_pct"], 100.0)
        self.assertIsNone(exact["first_divergence_idx"])
        self.assertEqual(exact["max_abs_logprob_diff"], 0.0)
        self.assertEqual(exact["mean_kl_divergence"], 0.0)
        self.assertEqual(bench.evaluate_parity_verdict(exact), "PASS")

        # Tiny FMA rounding perturbation (0.002 logprob) -> PASS
        tiny_opt = {
            "content": "hello world",
            "completion_probabilities": [
                {"id": 10, "token": "hello", "top_logprobs": [{"id": 10, "token": "hello", "logprob": -0.052}, {"id": 11, "token": "hi", "logprob": -2.998}]},
                {"id": 20, "token": " world", "top_logprobs": [{"id": 20, "token": " world", "logprob": -0.101}, {"id": 21, "token": " there", "logprob": -2.402}]},
            ],
        }
        m_tiny = bench.compute_parity_metrics(base_payload, tiny_opt)
        self.assertEqual(bench.evaluate_parity_verdict(m_tiny), "PASS")
        self.assertLess(m_tiny["mean_kl_divergence"], 1e-4)

        # Divergent output (wrong token + huge logprob shift) -> FAIL
        bad_opt = {
            "content": "hello earth",
            "completion_probabilities": [
                {"id": 10, "token": "hello", "top_logprobs": [{"id": 10, "token": "hello", "logprob": -0.05}, {"id": 11, "token": "hi", "logprob": -3.0}]},
                {"id": 99, "token": " earth", "top_logprobs": [{"id": 99, "token": " earth", "logprob": -0.02}, {"id": 20, "token": " world", "logprob": -4.0}]},
            ],
        }
        m_bad = bench.compute_parity_metrics(base_payload, bad_opt)
        self.assertEqual(m_bad["first_divergence_idx"], 1)
        self.assertEqual(m_bad["exact_token_match_pct"], 50.0)
        self.assertGreater(m_bad["max_abs_logprob_diff"], 3.0)
        self.assertEqual(bench.evaluate_parity_verdict(m_bad), "FAIL")

    def test_sse_stream_timing_and_wddm_spill_detection(self) -> None:
        # Synthetic deterministic clock: t0=1.0, chunks at 1.10, 1.15, 1.20, 1.25 -> 20.0 steady t/s
        ticks = iter([1.0, 1.10, 1.15, 1.20, 1.25])
        lines = [
            'data: {"content": "A"}\n',
            'data: {"content": "B"}\n',
            'data: {"content": "C"}\n',
            'data: {"content": "D", "stop": true, "timings": {"predicted_n": 4, "prompt_n": 32, "predicted_per_second": 24.5, "prompt_per_second": 160.0, "draft_n": 10, "draft_n_accepted": 7}}\n',
        ]
        res = bench.parse_sse_events(lines, clock=lambda: next(ticks))
        self.assertEqual(res["content"], "ABCD")
        self.assertAlmostEqual(res["ttft_ms"], 100.0, places=1)
        self.assertAlmostEqual(res["steady_tps"], 20.0, places=2)
        self.assertEqual(res["server_tps"], 24.5)
        self.assertEqual(res["accept_pct"], 70.0)

        ok_spill = bench.detect_wddm_spill(
            [{"vram_used_mib": 6400.0, "vram_free_mib": 600.0, "vram_total_mib": 8192.0}],
            [{"dedicated_mib": 6100.0, "shared_mib": 120.0}, {"dedicated_mib": 6120.0, "shared_mib": 140.0}],
            initial_shared_mib=120.0,
        )
        self.assertTrue(ok_spill["zero_spill"])

        bad_spill = bench.detect_wddm_spill(
            [{"vram_used_mib": 8100.0, "vram_free_mib": 92.0, "vram_total_mib": 8192.0}],
            [{"dedicated_mib": 6900.0, "shared_mib": 120.0}, {"dedicated_mib": 6900.0, "shared_mib": 900.0}],
            initial_shared_mib=120.0,
        )
        self.assertFalse(bad_spill["zero_spill"])
        self.assertTrue(bad_spill["wddm_spill"])

    def test_prompts_and_summary_table_render(self) -> None:
        self.assertEqual(len(bench.PROMPTS), 5)
        sample_report = {
            "timestamp": "2026-12-15T18:35:00Z",
            "model_path": "models/Inkling-2-Mini-UD-Q4_K_M.gguf",
            "server_path": "llama.cpp/build-cuda/bin/llama-server.exe",
            "ctx": 8192,
            "tokens": 256,
            "reps": 3,
            "profiles": [
                {
                    "name": "baseline_stock_t1",
                    "plan": {"core_n": 4},
                    "speed": {"server_tps": 12.72, "p50_ms_tok": 78.6, "p95_ms_tok": 92.0, "prefill_tps": 175.0},
                    "telemetry": {"peak_vram_used_mib": 6400.0, "zero_spill": True},
                    "parity": None,
                },
                {
                    "name": "optimized_dyn12_t1",
                    "plan": {"mode": "dyn12", "core_n": 0, "est_slots_per_bank": 73},
                    "speed": {"server_tps": 25.85, "p50_ms_tok": 38.7, "p95_ms_tok": 44.1, "prefill_tps": 190.0},
                    "telemetry": {"peak_vram_used_mib": 5850.0, "zero_spill": True},
                    "parity": {"verdict": "PASS", "mean_exact_token_match_pct": 100.0, "earliest_divergence_idx": None, "max_abs_logprob_diff": 0.0001, "mean_kl_divergence": 0.0},
                },
            ],
        }
        table = bench.render_summary_table(sample_report)
        self.assertIn("2.03x", table)
        self.assertIn("dyn12(73/b)", table)
        self.assertIn("PASS (100.0%)", table)
        md = bench.render_markdown_report(sample_report)
        self.assertIn("# Inkling 2 Mini 100%-Lossless Benchmark", md)


if __name__ == "__main__":
    unittest.main()
