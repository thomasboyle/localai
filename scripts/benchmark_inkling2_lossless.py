#!/usr/bin/env python3
"""
100%-Lossless Inkling 2 Mini GP104 Benchmark & Exactness Verification Harness.

Pure Python 3 stdlib (zero pip dependencies). Ready to run on Windows 11
(i9-9900K + 32GB DDR4 + GTX 1070 Ti 8GB WDDM) or POSIX hosts:

    python scripts/benchmark_inkling2_lossless.py --model models/Inkling-2-Mini-UD-Q4_K_M.gguf

Benchmarks up to 5 strictly 100%-lossless profiles (unquantized F16 KV, k=8, 48 vL):
  1. baseline_stock_t1        : Stock lossless flags (core4, -ub 2048 --op-offload, F16 KV, no spec)
  2. optimized_static_safe_t1 : Non-spilling static coreN (-ub 1024 -b 2048 -tb 16 --op-offload, F16 KV,
                                Pascal graphs + NVFP4 scale-fold + WDDM spin 2000us + poll 100, T=1)
  3. optimized_dyn12_t1       : ALL 12 CORE BANKS in 8 GiB WDDM VRAM! Deduplicated #33963 in-graph
                                MoE cache + #33473 borrowed -ub 1024 prefill scratch (F16 KV, strict T=1)
  4. optimized_dyn12_ngram    : dyn12 + bounded ngram-mod (n_match=12, n_min=3, n_max=3)
  5. optimized_dspark_spec    : (Auto-enabled if BF16 DSpark sidecar present & fits)
                                dyn12 + BF16 DSpark (#34340) + ngram-mod cascade
"""
from __future__ import annotations

import argparse
import datetime
import http.client
import json
import math
import os
import pathlib
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_NON_MOE_GPU_MIB = 1266.3
DEFAULT_CORE_LAYER_MIB = 546.75
DEFAULT_SLOT_MIB = 4.2715
DEFAULT_CORE_START = 6
DEFAULT_CORE_END = 18
DEFAULT_TOTAL_LAYERS = 24
DEFAULT_WDDM_SAFETY_MIB = 400.0
DEFAULT_SAFETY_MIB = DEFAULT_WDDM_SAFETY_MIB
DEFAULT_FALLBACK_SAFE_CAP_MIB = 5500.0
DEFAULT_DYN12_UBATCH = 1024
DEFAULT_DYN12_BATCH = 2048
DEFAULT_DYN12_MIN_CACHE_MIB = 1536
DEFAULT_DYN12_BORROW_MIB = 510
DSPARK_BF16_MIB = 702.0 + 72.0
DSPARK_MIN_CORE_N = 6
DSPARK_MIN_CACHE_MIB = 2048
RECURRENT_SNAPSHOT_MIB = 15.0

PROMPTS: List[Dict[str, str]] = [
    {
        "id": "qa_technical",
        "category": "Direct Technical Q&A",
        "prompt": (
            "<|im_start|>user\n"
            "Explain precisely why a Mixture-of-Experts model running in hybrid CPU+GPU mode on a "
            "GTX 1070 Ti (256 GB/s GDDR5) paired with DDR4-3200 (~45 GB/s) is memory-bandwidth bound "
            "during single-token decode, and quantify how moving one looped core bank from CPU to GPU "
            "changes per-token latency.<|im_end|>\n<|im_start|>assistant\n"
        ),
    },
    {
        "id": "reasoning_algo",
        "category": "Multi-Step Algorithmic Reasoning",
        "prompt": (
            "<|im_start|>user\n"
            "Given an array of N positive integers and an integer K, design an O(N log(sum)) algorithm "
            "to partition the array into at most K contiguous subarrays minimizing the maximum subarray "
            "sum. Prove correctness of the greedy feasibility predicate and walk through an example "
            "with [7, 2, 5, 10, 8] and K = 2.<|im_end|>\n<|im_start|>assistant\n"
        ),
    },
    {
        "id": "codegen_py_cpp",
        "category": "Python / C++ Code Generation",
        "prompt": (
            "<|im_start|>user\n"
            "Write a clean, header-only C++17 single-producer single-consumer lock-free ring buffer "
            "with power-of-two capacity, cache-line padding to prevent false sharing, and acquire/release "
            "atomics. Then provide a concise Python unittest harness structure showing the edge cases "
            "you would validate.<|im_end|>\n<|im_start|>assistant\n"
        ),
    },
    {
        "id": "code_refactor",
        "category": "Iterative Code Refactor (Context Reuse)",
        "prompt": (
            "<|im_start|>user\n"
            "Refactor the following Python module to add explicit type annotations, replace O(n^2) "
            "deduplication with an order-preserving dict, and preserve all function names, field names, "
            "and error messages verbatim:\n\n"
            "```python\n"
            "class CachePlan:\n"
            "    def __init__(self, core_layers, kv_type, ubatch, op_offload, rules):\n"
            "        self.core_layers = core_layers\n"
            "        self.kv_type = kv_type\n"
            "        self.ubatch = ubatch\n"
            "        self.op_offload = op_offload\n"
            "        self.rules = rules\n\n"
            "def normalize_override_rules(raw_rules):\n"
            "    seen = []\n"
            "    for item in raw_rules:\n"
            "        cleaned = item.strip()\n"
            "        if not cleaned:\n"
            "            continue\n"
            "        if '=' not in cleaned:\n"
            "            raise ValueError(f'Invalid override rule: {cleaned}')\n"
            "        if cleaned not in seen:\n"
            "            seen.append(cleaned)\n"
            "    return seen\n\n"
            "def build_cache_plan(free_mib, ctx_len, raw_rules):\n"
            "    rules = normalize_override_rules(raw_rules)\n"
            "    if free_mib <= 0:\n"
            "        raise ValueError('free_mib must be positive')\n"
            "    core_layers = max(0, min(12, int((free_mib - 2500) // 547)))\n"
            "    return CachePlan(core_layers, 'f16', 256, core_layers < 8, rules)\n"
            "```\n"
            "Return the complete refactored module.<|im_end|>\n<|im_start|>assistant\n"
        ),
    },
    {
        "id": "multiturn_debug",
        "category": "Multi-Turn Debugging Chat",
        "prompt": (
            "<|im_start|>user\n"
            "My CUDA graph capture in llama.cpp fails on Windows 11 WDDM after speculative decoding "
            "switches between n_tokens=1 and n_tokens=4. What causes this?<|im_end|>\n"
            "<|im_start|>assistant\n"
            "Two separate mechanisms usually interact there: (1) single-shape graph caches evict and "
            "recapture whenever n_tokens changes between T=1 and T=4, and (2) recurrent short_conv "
            "states must support partial rollback when draft tokens are rejected.<|im_end|>\n"
            "<|im_start|>user\n"
            "Suppose we fix both by keying CUDA graphs on (split_key, n_tokens) for T in 1..4 and "
            "allocating n_rs_seq=3 recurrent state slots. Walk through exactly what happens on a step "
            "where 3 draft tokens are proposed and token #2 is rejected.<|im_end|>\n<|im_start|>assistant\n"
        ),
    },
]


def ceil_to_256(val: float) -> int:
    v = max(0.0, float(val))
    return int(math.ceil(v / 256.0) * 256)


def estimate_f16_kv_mib(ctx: int = 8192, ubatch: int = DEFAULT_DYN12_UBATCH) -> float:
    """Exact hybrid iSWA unquantized F16 KV cache MiB (8 full + 40 SWA virtual layers + 15 MiB RS)."""
    c = max(256, int(ctx))
    ub = max(1, int(ubatch))
    swa_cells = ceil_to_256(1024 + ub)
    kv_bytes = (8 * c + 40 * swa_cells) * 4096
    return round(kv_bytes / 1048576.0 + RECURRENT_SNAPSHOT_MIB, 1)


def estimate_compute_mib(
    ubatch: int = DEFAULT_DYN12_UBATCH,
    op_offload: bool = True,
    pascal_graphs: bool = True,
) -> int:
    """Calibrated GP104 WDDM compute + CUDA runtime (+ Pascal graph pool) overhead MiB."""
    ub = max(1, int(ubatch))
    graph_mib = 100.0 if pascal_graphs else 0.0
    if op_offload:
        return int(round(727.0 + 0.196 * ub + graph_mib))
    return int(round(300.0 + 0.11 * ub + graph_mib))


def safe_wddm_cap_mib(
    free_vram_mib: Optional[float],
    total_vram_mib: Optional[float] = None,
    safety_mib: float = DEFAULT_WDDM_SAFETY_MIB,
) -> int:
    """Zero-spill Windows 11 WDDM safe process VRAM ceiling (MiB)."""
    by_total = float(math.floor(float(total_vram_mib) * 0.88)) if (total_vram_mib is not None and float(total_vram_mib) > 0) else float("inf")
    if free_vram_mib is None or float(free_vram_mib) <= 0:
        return int(min(DEFAULT_FALLBACK_SAFE_CAP_MIB, by_total))
    return int(max(0.0, min(float(free_vram_mib) - float(safety_mib), by_total)))


def build_moe_ot(
    core_n: int,
    core_start: int = DEFAULT_CORE_START,
    core_end: int = DEFAULT_CORE_END,
    total_layers: int = DEFAULT_TOTAL_LAYERS,
) -> str:
    """Build exact -ot CPU override rule keeping core_n looped core layers [core_start..core_start+core_n-1] on GPU."""
    max_core = max(1, core_end - core_start)
    n = max(0, min(max_core, int(core_n)))
    if n == 0:
        return r"blk\.\d+\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"
    gpu_end = core_start + n
    cpu_layers = [str(i) for i in range(total_layers) if i < core_start or i >= gpu_end]
    if not cpu_layers:
        return r"token_embd\.weight=CPU"
    return rf"blk\.({'|'.join(cpu_layers)})\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"


@dataclass
class GpuPlan:
    mode: str
    kv_type: str
    ubatch: int
    batch: int
    op_offload: bool
    core_n: int
    max_core: int
    moe_cache_mib: int
    moe_cache_cpu_share: float
    est_borrow_mib: int
    est_slots_per_bank: int
    use_dspark: bool
    spec_mode: str
    kv_mib: float
    compute_mib: int
    dspark_mib: float
    safe_wddm_cap_mib: int
    est_cuda_mib: int
    free_vram_mib: Optional[float]
    total_vram_mib: Optional[float]
    moe_ot: str


def choose_gpu_plan(
    free_vram_mib: Optional[float],
    ctx: int = 8192,
    dspark_path: Optional[str] = None,
    spec_mode: str = "ngram",
    mode: str = "dyn12",
    total_vram_mib: Optional[float] = None,
    non_moe_gpu_mib: float = DEFAULT_NON_MOE_GPU_MIB,
    core_layer_mib: float = DEFAULT_CORE_LAYER_MIB,
    safety_mib: float = DEFAULT_WDDM_SAFETY_MIB,
) -> GpuPlan:
    """Mirror of interface/server/inkling2.js chooseGpuPlan (100% lossless F16 KV invariant)."""
    ubatch = DEFAULT_DYN12_UBATCH
    batch = DEFAULT_DYN12_BATCH
    max_core = DEFAULT_CORE_END - DEFAULT_CORE_START
    slot_mib = core_layer_mib / 128.0 if core_layer_mib > 0 else DEFAULT_SLOT_MIB
    kv_mib = estimate_f16_kv_mib(ctx, ubatch)
    comp_mib = estimate_compute_mib(ubatch, True, True)
    req_spec = (spec_mode or "ngram").strip().lower()
    req_mode = "static" if (mode or "dyn12").strip().lower() == "static" else "dyn12"
    safe_cap = safe_wddm_cap_mib(free_vram_mib, total_vram_mib, safety_mib)

    def calc_budget(extra_reserved: float = 0.0) -> float:
        return float(safe_cap) - non_moe_gpu_mib - kv_mib - comp_mib - extra_reserved

    def floor64(val: float) -> int:
        return max(0, int(math.floor(val / 64.0)) * 64)

    def try_static(extra_reserved: float = 0.0) -> int:
        return max(0, min(max_core, int(math.floor(calc_budget(extra_reserved) / core_layer_mib))))

    use_dspark = False
    wants_dspark = req_spec in ("auto", "dspark") and bool(dspark_path)
    active_mode = req_mode
    core_n = 0
    moe_cache_mib = 0
    moe_cache_cpu_share = 0.0
    est_borrow_mib = 0
    est_slots_per_bank = 0

    if req_mode == "static":
        if wants_dspark:
            ds_core = try_static(DSPARK_BF16_MIB)
            if ds_core >= DSPARK_MIN_CORE_N:
                use_dspark = True
                core_n = ds_core
        if not use_dspark:
            core_n = try_static(0.0)
        est_slots_per_bank = int(round((core_n / max_core) * 128))
    else:
        full_static_no_ds = try_static(0.0)
        full_static_ds = try_static(DSPARK_BF16_MIB) if wants_dspark else 0
        if wants_dspark and full_static_ds >= max_core:
            use_dspark = True
            active_mode = "static"
            core_n = max_core
            est_slots_per_bank = 128
        elif not wants_dspark and full_static_no_ds >= max_core:
            active_mode = "static"
            core_n = max_core
            est_slots_per_bank = 128
        else:
            ded_cache = 0
            if wants_dspark:
                ds_ded = floor64(calc_budget(DSPARK_BF16_MIB))
                if ds_ded >= DSPARK_MIN_CACHE_MIB:
                    use_dspark = True
                    ded_cache = ds_ded
            if not use_dspark:
                ded_cache = floor64(calc_budget(0.0))
            if ded_cache >= DEFAULT_DYN12_MIN_CACHE_MIB:
                active_mode = "dyn12"
                core_n = 0
                moe_cache_mib = ded_cache
                moe_cache_cpu_share = 0.0
                est_borrow_mib = DEFAULT_DYN12_BORROW_MIB
                est_slots_per_bank = min(128, int(math.floor(((ded_cache + est_borrow_mib) / slot_mib) / max_core)))
            else:
                active_mode = "static"
                use_dspark = False
                core_n = try_static(0.0)
                est_slots_per_bank = int(round((core_n / max_core) * 128))

    effective_spec = "off" if req_spec == "off" else ("dspark" if use_dspark else "ngram")
    ds_mib = DSPARK_BF16_MIB if use_dspark else 0.0
    est_cuda = int(round(non_moe_gpu_mib + core_n * core_layer_mib + moe_cache_mib + kv_mib + comp_mib + ds_mib))
    return GpuPlan(
        mode=active_mode,
        kv_type="f16",
        ubatch=ubatch,
        batch=batch,
        op_offload=True,
        core_n=core_n,
        max_core=max_core,
        moe_cache_mib=moe_cache_mib,
        moe_cache_cpu_share=moe_cache_cpu_share,
        est_borrow_mib=est_borrow_mib,
        est_slots_per_bank=est_slots_per_bank,
        use_dspark=use_dspark,
        spec_mode=effective_spec,
        kv_mib=kv_mib,
        compute_mib=comp_mib,
        dspark_mib=ds_mib,
        safe_wddm_cap_mib=safe_cap,
        est_cuda_mib=est_cuda,
        free_vram_mib=free_vram_mib,
        total_vram_mib=total_vram_mib,
        moe_ot=build_moe_ot(core_n),
    )


def find_dspark_draft(model_path: str) -> Optional[str]:
    """Auto-discover optional BF16 DSpark sidecar GGUF beside the model or in sibling models/."""
    if not model_path:
        return None
    model_dir = pathlib.Path(model_path).resolve().parent
    sibling_models = model_dir.parent / "models"
    dirs = [model_dir]
    if str(sibling_models).lower() != str(model_dir).lower():
        dirs.append(sibling_models)
    pat = re.compile(r"^dspark[-_]?inkling.*\.gguf$", re.IGNORECASE)
    for d in dirs:
        if not d.is_dir():
            continue
        candidates = [p for p in d.iterdir() if p.is_file() and pat.match(p.name)]
        candidates.sort(key=lambda p: (0 if re.search(r"bf16|f16", p.name, re.I) else 1, p.name.lower()))
        if candidates:
            return str(candidates[0])
    return None


@dataclass
class ProfileSpec:
    name: str
    description: str
    server_path: str
    args: List[str]
    env_overrides: Dict[str, str]
    env_strip: List[str]
    plan: Optional[Dict[str, Any]] = None


LOSSY_OR_TWIL_ENV_PATTERNS = (
    "GGML_CUDA_TWIL_",
    "LLAMA_MOE_DECODE_K",
    "LLAMA_MOE_DYN_",
    "LLAMA_MOE_CACHE_AFFINITY_BONUS",
    "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM",
    "LLAMA_MOE_CACHE_FAST_WARM_ROUTE",
    "LLAMA_OUTPUT_SHORTLIST_K",
    "LLAMA_INKLING_LOOP_PASSES",
    "LLAMA_INKLING_SKIP_MOE_PASS0",
    "LLAMA_ARG_SPEC_TYPE",
)


def build_clean_env(base_env: Dict[str, str], overrides: Dict[str, str], strip_keys: Sequence[str]) -> Dict[str, str]:
    env = dict(base_env)
    strip_upper = {k.upper() for k in strip_keys}
    for k in list(env.keys()):
        ku = k.upper()
        if ku in strip_upper or any(ku.startswith(pref) for pref in LOSSY_OR_TWIL_ENV_PATTERNS):
            del env[k]
    env.update(overrides)
    return env


def _append_plan_cache_args(args: List[str], plan: GpuPlan, cpu_share_override: Optional[float] = None) -> None:
    if plan.mode == "dyn12" and plan.moe_cache_mib:
        share = plan.moe_cache_cpu_share if cpu_share_override is None else float(cpu_share_override)
        args.extend([
            "--moe-cache-mib", str(plan.moe_cache_mib),
            "--moe-cache-cpu-share", "0.0" if share == 0.0 else str(share),
        ])


def build_profile_specs(
    model_path: str,
    server_path: str,
    baseline_server_path: Optional[str],
    dspark_path: Optional[str],
    free_vram_mib: Optional[float],
    ctx: int = 8192,
    threads: int = 8,
    port: int = 8091,
    host: str = "127.0.0.1",
    total_vram_mib: Optional[float] = None,
) -> List[ProfileSpec]:
    """Construct up to 5 strictly 100%-lossless Inkling 2 Mini benchmark profiles (all F16 KV, k=8, 48 vL)."""
    base_srv = baseline_server_path or server_path
    threads_batch = max(16, int(threads))
    common_head = [
        "-m", str(model_path),
        "--host", host,
        "--port", str(port),
        "-c", str(ctx),
        "-np", "1",
        "-t", str(threads),
        "-tb", str(threads_batch),
        "-ngl", "99",
        "-fit", "off",
        "-fa", "on",
        "-ctk", "f16",
        "-ctv", "f16",
        "--load-mode", "none",
        "--metrics",
        "--no-ui",
        "--jinja",
    ]

    # 1. baseline_stock_t1: core4, -ub 2048 --op-offload, F16 KV, Pascal opt env OFF, no spec.
    baseline_ot = build_moe_ot(4)
    baseline_args = common_head + [
        "-b", "2048",
        "-ub", "2048",
        "--op-offload",
        "-ot", baseline_ot,
    ]
    baseline_spec = ProfileSpec(
        name="baseline_stock_t1",
        description="Stock lossless baseline (core4, -ub 2048 --op-offload, F16 KV, graphs/fusion/spin OFF, T=1)",
        server_path=str(base_srv),
        args=baseline_args,
        env_overrides={
            "GGML_CUDA_DISABLE_GRAPHS": "1",
            "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "0",
            "GGML_CUDA_ALLOW_PASCAL_FUSION": "0",
            "GGML_CUDA_WDDM_SPIN_US": "0",
            "GGML_CUDA_D2H_STREAM": "0",
            "GGML_SCHED_HOST_PREFETCH": "0",
        },
        env_strip=["GGML_CUDA_DISABLE_FUSION"],
        plan={"mode": "static", "core_n": 4, "kv_type": "f16", "ubatch": 2048, "op_offload": True, "spec_mode": "off"},
    )

    static_opt_env = {
        "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
        "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
        "GGML_CUDA_WDDM_SPIN_US": "2000",
        "GGML_CUDA_D2H_STREAM": "0",
        "GGML_SCHED_HOST_PREFETCH": "0",
    }
    dyn12_opt_env = {
        **static_opt_env,
        "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
        "LLAMA_MOE_CACHE_SINGLE_PASS": "1",
        "GGML_CUDA_CACHE_SAME_STREAM": "1",
        "LLAMA_MOE_CACHE_BORROW_TOKENS": "4",
        "GGML_CUDA_CACHE_FILL_BLOCKS": "6",
    }
    opt_strip = ["GGML_CUDA_DISABLE_GRAPHS", "GGML_CUDA_DISABLE_FUSION"]

    # 2. optimized_static_safe_t1: non-spilling static coreN + --op-offload -ub 1024 -b 2048 -tb 16
    plan_static = choose_gpu_plan(
        free_vram_mib, ctx=ctx, dspark_path=None, spec_mode="off", mode="static", total_vram_mib=total_vram_mib
    )
    static_args = common_head + [
        "--poll", "100",
        "-b", str(plan_static.batch),
        "-ub", str(plan_static.ubatch),
        "--op-offload",
        "-ot", plan_static.moe_ot,
    ]
    static_spec = ProfileSpec(
        name="optimized_static_safe_t1",
        description=(
            f"Non-spilling static lossless T=1 (core{plan_static.core_n}, -ub {plan_static.ubatch} "
            f"--op-offload, F16 KV, Pascal graphs+fusion+spin+poll100)"
        ),
        server_path=str(server_path),
        args=static_args,
        env_overrides=dict(static_opt_env),
        env_strip=list(opt_strip),
        plan=asdict(plan_static),
    )

    # 3. optimized_dyn12_t1: ALL 12 core banks covered in 8 GiB WDDM VRAM (#33963 + #33473), strict T=1
    plan_dyn12_t1 = choose_gpu_plan(
        free_vram_mib, ctx=ctx, dspark_path=None, spec_mode="off", mode="dyn12", total_vram_mib=total_vram_mib
    )
    dyn12_t1_args = common_head + [
        "--poll", "100",
        "-b", str(plan_dyn12_t1.batch),
        "-ub", str(plan_dyn12_t1.ubatch),
        "--op-offload",
        "-ot", plan_dyn12_t1.moe_ot,
    ]
    _append_plan_cache_args(dyn12_t1_args, plan_dyn12_t1)
    dyn12_t1_spec = ProfileSpec(
        name="optimized_dyn12_t1",
        description=(
            f"ALL 12 core banks lossless T=1 ({plan_dyn12_t1.mode}, cache={plan_dyn12_t1.moe_cache_mib}M+"
            f"{plan_dyn12_t1.est_borrow_mib}M brw -> ~{plan_dyn12_t1.est_slots_per_bank}/128 slots/bank, "
            f"-ub {plan_dyn12_t1.ubatch} --op-offload, F16 KV)"
        ),
        server_path=str(server_path),
        args=dyn12_t1_args,
        env_overrides=dict(dyn12_opt_env),
        env_strip=list(opt_strip),
        plan=asdict(plan_dyn12_t1),
    )

    # 4. optimized_dyn12_ngram: dyn12 + bounded lossless ngram-mod
    plan_dyn12_ngram = choose_gpu_plan(
        free_vram_mib, ctx=ctx, dspark_path=None, spec_mode="ngram", mode="dyn12", total_vram_mib=total_vram_mib
    )
    dyn12_ngram_args = common_head + [
        "--poll", "100",
        "-b", str(plan_dyn12_ngram.batch),
        "-ub", str(plan_dyn12_ngram.ubatch),
        "--op-offload",
        "-ot", plan_dyn12_ngram.moe_ot,
    ]
    _append_plan_cache_args(dyn12_ngram_args, plan_dyn12_ngram)
    dyn12_ngram_args.extend([
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "12",
        "--spec-ngram-mod-n-min", "3",
        "--spec-ngram-mod-n-max", "3",
    ])
    dyn12_ngram_spec = ProfileSpec(
        name="optimized_dyn12_ngram",
        description=(
            f"ALL 12 core banks lossless + bounded ngram-mod ({plan_dyn12_ngram.mode}, "
            f"~{plan_dyn12_ngram.est_slots_per_bank}/128 slots/bank, F16 KV, n_match=12 n_min=3 n_max=3)"
        ),
        server_path=str(server_path),
        args=dyn12_ngram_args,
        env_overrides=dict(dyn12_opt_env),
        env_strip=list(opt_strip),
        plan=asdict(plan_dyn12_ngram),
    )

    profiles = [baseline_spec, static_spec, dyn12_t1_spec, dyn12_ngram_spec]

    # 5. optimized_dspark_spec (auto-included only if sidecar present and fits)
    if dspark_path:
        plan_ds = choose_gpu_plan(
            free_vram_mib, ctx=ctx, dspark_path=dspark_path, spec_mode="auto", mode="dyn12", total_vram_mib=total_vram_mib
        )
        if plan_ds.use_dspark:
            ds_args = common_head + [
                "--poll", "100",
                "-b", str(plan_ds.batch),
                "-ub", str(plan_ds.ubatch),
                "--op-offload",
                "-ot", plan_ds.moe_ot,
            ]
            _append_plan_cache_args(ds_args, plan_ds)
            ds_args.extend([
                "--spec-type", "ngram-mod,draft-dspark",
                "-md", str(dspark_path),
                "-ngld", "all",
                "--spec-draft-n-ubatch", "64",
                "--spec-draft-n-max", "3",
                "--spec-draft-n-min", "0",
                "--spec-draft-p-min", "0",
                "--spec-draft-sampling", "greedy",
                "--spec-ngram-mod-n-match", "12",
                "--spec-ngram-mod-n-min", "3",
                "--spec-ngram-mod-n-max", "3",
            ])
            profiles.append(ProfileSpec(
                name="optimized_dspark_spec",
                description=(
                    f"Optimized lossless + BF16 DSpark + ngram-mod cascade ({plan_ds.mode}, F16 KV)"
                ),
                server_path=str(server_path),
                args=ds_args,
                env_overrides=dict(dyn12_opt_env),
                env_strip=list(opt_strip),
                plan=asdict(plan_ds),
            ))
    return profiles


def build_diagnostic_specs(
    model_path: str,
    server_path: str,
    free_vram_mib: Optional[float],
    ctx: int = 8192,
    threads: int = 8,
    port: int = 8091,
    host: str = "127.0.0.1",
    total_vram_mib: Optional[float] = None,
) -> List[ProfileSpec]:
    """Per-lever lossless dyn12 ablation suite to isolate every ms/token on Windows WDDM + Coffee Lake."""
    plan_dyn12 = choose_gpu_plan(
        free_vram_mib, ctx=ctx, dspark_path=None, spec_mode="off", mode="dyn12", total_vram_mib=total_vram_mib
    )
    plan_static = choose_gpu_plan(
        free_vram_mib, ctx=ctx, dspark_path=None, spec_mode="off", mode="static", total_vram_mib=total_vram_mib
    )
    threads_batch = max(16, int(threads))
    base_env = {
        "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
        "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
        "GGML_CUDA_WDDM_SPIN_US": "2000",
        "GGML_CUDA_D2H_STREAM": "0",
        "GGML_SCHED_HOST_PREFETCH": "0",
        "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
        "LLAMA_MOE_CACHE_SINGLE_PASS": "1",
        "GGML_CUDA_CACHE_SAME_STREAM": "1",
        "LLAMA_MOE_CACHE_BORROW_TOKENS": "4",
        "GGML_CUDA_CACHE_FILL_BLOCKS": "6",
    }
    strip = ["GGML_CUDA_DISABLE_GRAPHS", "GGML_CUDA_DISABLE_FUSION"]

    def make_spec(
        name: str,
        desc: str,
        *,
        plan: GpuPlan = plan_dyn12,
        t: int = threads,
        poll: int = 100,
        cpu_share: Optional[float] = None,
        env_patch: Optional[Dict[str, str]] = None,
    ) -> ProfileSpec:
        env = dict(base_env)
        if env_patch:
            env.update(env_patch)
        args = [
            "-m", str(model_path),
            "--host", host,
            "--port", str(port),
            "-c", str(ctx),
            "-np", "1",
            "-t", str(t),
            "-tb", str(threads_batch),
            "--poll", str(poll),
            "-ngl", "99",
            "-fit", "off",
            "-fa", "on",
            "-ctk", "f16",
            "-ctv", "f16",
            "-b", str(plan.batch),
            "-ub", str(plan.ubatch),
            "--load-mode", "none",
            "--op-offload" if plan.op_offload else "--no-op-offload",
            "-ot", plan.moe_ot,
            "--metrics",
            "--no-ui",
            "--jinja",
        ]
        _append_plan_cache_args(args, plan, cpu_share_override=cpu_share)
        p_dict = asdict(plan)
        if cpu_share is not None:
            p_dict["moe_cache_cpu_share"] = float(cpu_share)
        return ProfileSpec(
            name=name,
            description=desc,
            server_path=str(server_path),
            args=args,
            env_overrides=env,
            env_strip=list(strip),
            plan=p_dict,
        )

    return [
        make_spec(
            "diag_dyn12_ref",
            f"Reference dyn12 T=1 (cache={plan_dyn12.moe_cache_mib}M, fill=6, cpu_share=0.0, graphs=1, spin=2000, poll=100)",
        ),
        make_spec("diag_dyn12_fill2", "Ablation: GGML_CUDA_CACHE_FILL_BLOCKS=2", env_patch={"GGML_CUDA_CACHE_FILL_BLOCKS": "2"}),
        make_spec("diag_dyn12_fill12", "Ablation: GGML_CUDA_CACHE_FILL_BLOCKS=12", env_patch={"GGML_CUDA_CACHE_FILL_BLOCKS": "12"}),
        make_spec("diag_dyn12_cpu_share_72", "Ablation: --moe-cache-cpu-share 0.72 (hybrid CPU miss)", cpu_share=0.72),
        make_spec(
            "diag_dyn12_graphs_off",
            "Ablation: GGML_CUDA_ALLOW_PASCAL_GRAPHS=0",
            env_patch={"GGML_CUDA_ALLOW_PASCAL_GRAPHS": "0", "GGML_CUDA_DISABLE_GRAPHS": "1"},
        ),
        make_spec("diag_dyn12_spin_off", "Ablation: GGML_CUDA_WDDM_SPIN_US=0", env_patch={"GGML_CUDA_WDDM_SPIN_US": "0"}),
        make_spec("diag_dyn12_poll_50", "Ablation: --poll 50 (default threadpool spin)", poll=50),
        make_spec(
            "diag_static_safe_t1",
            f"Comparison: non-spilling static core{plan_static.core_n} T=1 (-ub 1024 --op-offload)",
            plan=plan_static,
        ),
    ]


# ---------------------------------------------------------------------------
# 100%-Lossless Exactness / Quality Parity Analysis
# ---------------------------------------------------------------------------

def parse_completion_probabilities(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Normalize llama-server `/completion` `completion_probabilities` into a uniform list:
      [{"token_id": int|None, "token": str, "top": {key: (prob, logprob)}}]
    Handles both legacy `probs: [{tok_str, prob}]` and OpenAI-style `top_logprobs: [{id, token, logprob}]`.
    """
    raw = payload.get("completion_probabilities") or []
    out: List[Dict[str, Any]] = []
    for pos in raw:
        if not isinstance(pos, dict):
            continue
        tok_id = pos.get("id")
        tok_str = pos.get("token") if "token" in pos else pos.get("content", "")
        entries = pos.get("top_logprobs")
        if entries is None:
            entries = pos.get("probs") or []
        top_map: Dict[str, Tuple[float, float]] = {}
        for item in entries:
            if not isinstance(item, dict):
                continue
            item_id = item.get("id")
            item_str = item.get("token") if "token" in item else item.get("tok_str", "")
            key = f"id:{item_id}" if item_id is not None else f"tok:{item_str}"
            if "logprob" in item and item["logprob"] is not None:
                lp = float(item["logprob"])
                p = math.exp(max(-700.0, min(0.0, lp)))
            elif "prob" in item and item["prob"] is not None:
                p = max(1e-30, float(item["prob"]))
                lp = math.log(p)
            else:
                continue
            top_map[key] = (p, lp)
        # Normalize top-K probability mass for KL calculation
        mass = sum(p for p, _ in top_map.values())
        if mass > 0:
            norm_map = {k: (p / mass, lp) for k, (p, lp) in top_map.items()}
        else:
            norm_map = {}
        out.append({
            "token_id": tok_id,
            "token": str(tok_str),
            "top": norm_map,
        })
    return out


def compute_parity_metrics(
    base_payload: Dict[str, Any],
    opt_payload: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute exact token match %, first-divergence index, max |Δlogprob| over shared top-20 tokens,
    and mean KL divergence D_KL(P_base || P_opt) across all generated positions.
    """
    base_pos = parse_completion_probabilities(base_payload)
    opt_pos = parse_completion_probabilities(opt_payload)
    base_text = str(base_payload.get("content", ""))
    opt_text = str(opt_payload.get("content", ""))

    # Fallback to whitespace/char comparison only if server omitted completion_probabilities
    if not base_pos or not opt_pos:
        same_text = base_text == opt_text
        min_len = min(len(base_text), len(opt_text))
        first_div = None
        for i in range(min_len):
            if base_text[i] != opt_text[i]:
                first_div = i
                break
        if first_div is None and len(base_text) != len(opt_text):
            first_div = min_len
        max_len = max(1, max(len(base_text), len(opt_text)))
        matches = min_len if first_div is None else sum(1 for i in range(min_len) if base_text[i] == opt_text[i])
        return {
            "n_base_tokens": len(base_pos),
            "n_opt_tokens": len(opt_pos),
            "n_compared": max_len,
            "exact_text_match": same_text,
            "exact_token_match_pct": round(100.0 * matches / max_len, 3),
            "first_divergence_idx": first_div,
            "max_abs_logprob_diff": 0.0 if same_text else float("nan"),
            "mean_kl_divergence": 0.0 if same_text else float("nan"),
            "has_logprobs": False,
        }

    n_min = min(len(base_pos), len(opt_pos))
    n_max = max(len(base_pos), len(opt_pos))
    exact_matches = 0
    first_div: Optional[int] = None
    max_abs_lp_diff = 0.0
    kl_values: List[float] = []
    eps = 1e-12

    for i in range(n_min):
        b = base_pos[i]
        o = opt_pos[i]
        same_tok = (
            (b["token_id"] is not None and o["token_id"] is not None and b["token_id"] == o["token_id"])
            or (b["token"] == o["token"])
        )
        if same_tok:
            exact_matches += 1
        elif first_div is None:
            first_div = i

        b_top = b["top"]
        o_top = o["top"]
        if b_top and o_top:
            for k, (_, b_lp) in b_top.items():
                if k in o_top:
                    diff = abs(b_lp - o_top[k][1])
                    if diff > max_abs_lp_diff:
                        max_abs_lp_diff = diff
            kl = 0.0
            for k, (pb, _) in b_top.items():
                if pb <= 0.0:
                    continue
                po = o_top[k][0] if k in o_top else eps
                kl += pb * math.log(max(pb, eps) / max(po, eps))
            kl_values.append(max(0.0, kl))

    if first_div is None and len(base_pos) != len(opt_pos):
        first_div = n_min

    match_pct = 100.0 * exact_matches / max(1, n_max)
    mean_kl = statistics.fmean(kl_values) if kl_values else 0.0
    return {
        "n_base_tokens": len(base_pos),
        "n_opt_tokens": len(opt_pos),
        "n_compared": n_max,
        "exact_text_match": base_text == opt_text,
        "exact_token_match_pct": round(match_pct, 3),
        "first_divergence_idx": first_div,
        "max_abs_logprob_diff": round(max_abs_lp_diff, 6),
        "mean_kl_divergence": round(mean_kl, 8),
        "has_logprobs": bool(kl_values),
    }


def evaluate_parity_verdict(metrics: Dict[str, Any]) -> str:
    """Classify lossless parity as PASS, WARN, or FAIL."""
    match_pct = float(metrics.get("exact_token_match_pct", 0.0))
    kl = metrics.get("mean_kl_divergence", float("nan"))
    lp_diff = metrics.get("max_abs_logprob_diff", float("nan"))
    has_lp = bool(metrics.get("has_logprobs", False))

    if not has_lp:
        return "PASS" if metrics.get("exact_text_match") else ("WARN" if match_pct >= 98.0 else "FAIL")

    if math.isnan(kl) or math.isnan(lp_diff):
        return "FAIL"
    if (metrics.get("first_divergence_idx") is None or match_pct >= 99.0) and kl <= 1e-4 and lp_diff <= 0.05:
        return "PASS"
    if match_pct >= 95.0 and kl <= 1e-3 and lp_diff <= 0.15:
        return "WARN"
    return "FAIL"


def aggregate_parity(prompt_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-prompt parity metrics into a profile-level summary & verdict."""
    if not prompt_results:
        return {"verdict": "SKIP", "prompts": []}
    verdicts = [r["verdict"] for r in prompt_results]
    overall = "FAIL" if "FAIL" in verdicts else ("WARN" if "WARN" in verdicts else "PASS")
    match_pcts = [float(r["exact_token_match_pct"]) for r in prompt_results]
    kls = [float(r["mean_kl_divergence"]) for r in prompt_results if not math.isnan(float(r["mean_kl_divergence"]))]
    lps = [float(r["max_abs_logprob_diff"]) for r in prompt_results if not math.isnan(float(r["max_abs_logprob_diff"]))]
    divs = [r["first_divergence_idx"] for r in prompt_results if r["first_divergence_idx"] is not None]
    return {
        "verdict": overall,
        "mean_exact_token_match_pct": round(statistics.fmean(match_pcts), 3),
        "min_exact_token_match_pct": round(min(match_pcts), 3),
        "earliest_divergence_idx": min(divs) if divs else None,
        "max_abs_logprob_diff": round(max(lps), 6) if lps else None,
        "mean_kl_divergence": round(statistics.fmean(kls), 8) if kls else None,
        "prompts": prompt_results,
    }


# ---------------------------------------------------------------------------
# Hardware & WDDM Zero-Spill Telemetry
# ---------------------------------------------------------------------------

def query_nvidia_smi() -> Optional[Dict[str, Any]]:
    exe = "nvidia-smi.exe" if sys.platform == "win32" else "nvidia-smi"
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu,clocks.gr",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
    except Exception:
        return None
    line = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 6:
        return None
    try:
        return {
            "name": parts[0],
            "vram_used_mib": float(parts[1]),
            "vram_free_mib": float(parts[2]),
            "vram_total_mib": float(parts[3]),
            "gpu_util_pct": float(parts[4]),
            "clock_gr_mhz": float(parts[5]),
        }
    except ValueError:
        return None


def query_windows_gpu_process_memory(pid: int) -> Optional[Dict[str, float]]:
    """Query Windows WDDM per-process Dedicated & Shared GPU Memory (MiB) via PowerShell."""
    if sys.platform != "win32" or not pid:
        return None
    ps = (
        "$ProgressPreference='SilentlyContinue';"
        f"$s=(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage',"
        f"'\\GPU Process Memory(pid_{pid}_*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples;"
        "$ded=($s|Where-Object{$_.Path -like '*dedicated usage'}|Measure-Object CookedValue -Sum).Sum;"
        "$shr=($s|Where-Object{$_.Path -like '*shared usage'}|Measure-Object CookedValue -Sum).Sum;"
        "[PSCustomObject]@{dedicated_mib=[math]::Round(($ded/1MB),1);shared_mib=[math]::Round(($shr/1MB),1)}|ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-Command", ps],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4,
        )
        data = json.loads(out.strip())
        return {
            "dedicated_mib": float(data.get("dedicated_mib", 0.0)),
            "shared_mib": float(data.get("shared_mib", 0.0)),
        }
    except Exception:
        return None


def detect_wddm_spill(
    vram_samples: Sequence[Dict[str, Any]],
    wddm_samples: Sequence[Dict[str, float]],
    initial_shared_mib: Optional[float] = None,
) -> Dict[str, Any]:
    """Determine whether Windows WDDM spilled GPU allocations to shared host RAM."""
    peak_used = max((s["vram_used_mib"] for s in vram_samples), default=None)
    min_free = min((s["vram_free_mib"] for s in vram_samples), default=None)
    vram_total = vram_samples[0]["vram_total_mib"] if vram_samples else None
    peak_ded = max((s["dedicated_mib"] for s in wddm_samples), default=None)
    peak_shr = max((s["shared_mib"] for s in wddm_samples), default=None)
    base_shr = initial_shared_mib if initial_shared_mib is not None else (wddm_samples[0]["shared_mib"] if wddm_samples else 0.0)
    shared_growth = (peak_shr - base_shr) if peak_shr is not None else None

    spill = False
    reasons: List[str] = []
    if min_free is not None and min_free < 128.0:
        spill = True
        reasons.append(f"nvidia-smi free VRAM dipped to {min_free:.0f} MiB (<128 MiB)")
    if shared_growth is not None and shared_growth > 256.0:
        spill = True
        reasons.append(f"WDDM Shared GPU Memory grew by +{shared_growth:.0f} MiB during run")

    return {
        "zero_spill": not spill,
        "wddm_spill": spill,
        "reasons": reasons,
        "peak_vram_used_mib": peak_used,
        "min_vram_free_mib": min_free,
        "vram_total_mib": vram_total,
        "peak_wddm_dedicated_mib": peak_ded,
        "peak_wddm_shared_mib": peak_shr,
        "wddm_shared_growth_mib": round(shared_growth, 1) if shared_growth is not None else None,
    }


class TelemetrySampler:
    def __init__(self, pid: Optional[int], interval_s: float = 0.5) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.vram_samples: List[Dict[str, Any]] = []
        self.wddm_samples: List[Dict[str, float]] = []
        self.initial_shared_mib: Optional[float] = None

    def start(self) -> None:
        if self.pid:
            init_w = query_windows_gpu_process_memory(self.pid)
            if init_w:
                self.initial_shared_mib = init_w["shared_mib"]
                self.wddm_samples.append(init_w)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        tick = 0
        while not self._stop.is_set():
            nv = query_nvidia_smi()
            if nv:
                self.vram_samples.append(nv)
            if self.pid and tick % 2 == 0:
                w = query_windows_gpu_process_memory(self.pid)
                if w:
                    self.wddm_samples.append(w)
            tick += 1
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        return detect_wddm_spill(self.vram_samples, self.wddm_samples, self.initial_shared_mib)


# ---------------------------------------------------------------------------
# llama-server Process Lifecycle & HTTP Completion Client
# ---------------------------------------------------------------------------

def http_json(url: str, body: Optional[Dict[str, Any]] = None, timeout_s: float = 300.0) -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_sse_events(lines: Iterable[str], clock=time.perf_counter) -> Dict[str, Any]:
    """Parse llama-server SSE `/completion` stream into exact client & server timing metrics."""
    t_start = clock()
    token_times: List[float] = []
    chunks: List[str] = []
    timings: Dict[str, Any] = {}

    for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            continue
        try:
            obj = json.loads(payload_str)
        except json.JSONDecodeError:
            continue
        text = obj.get("content", "")
        if text:
            token_times.append(clock())
            chunks.append(text)
        if isinstance(obj.get("timings"), dict):
            timings = obj["timings"]
        if obj.get("stop"):
            break

    n_chunks = len(token_times)
    ttft_ms = (token_times[0] - t_start) * 1000.0 if n_chunks >= 1 else None
    itls_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, n_chunks)]
    if n_chunks >= 2 and token_times[-1] > token_times[0]:
        steady_tps = (n_chunks - 1) / (token_times[-1] - token_times[0])
    else:
        steady_tps = None

    p50_ms = statistics.median(itls_ms) if itls_ms else None
    if itls_ms:
        sorted_itls = sorted(itls_ms)
        idx95 = min(len(sorted_itls) - 1, int(math.ceil(0.95 * len(sorted_itls))) - 1)
        p95_ms = sorted_itls[idx95]
    else:
        p95_ms = None

    draft_n = int(timings.get("draft_n", 0) or 0)
    draft_acc = int(timings.get("draft_n_accepted", 0) or 0)
    accept_pct = round(100.0 * draft_acc / draft_n, 2) if draft_n > 0 else None

    return {
        "content": "".join(chunks),
        "n_stream_chunks": n_chunks,
        "predicted_n": int(timings.get("predicted_n", n_chunks) or n_chunks),
        "prompt_n": int(timings.get("prompt_n", 0) or 0),
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "steady_tps": round(steady_tps, 3) if steady_tps is not None else None,
        "server_tps": round(float(timings["predicted_per_second"]), 3) if timings.get("predicted_per_second") else None,
        "prefill_tps": round(float(timings["prompt_per_second"]), 2) if timings.get("prompt_per_second") else None,
        "p50_ms_tok": round(p50_ms, 2) if p50_ms is not None else None,
        "p95_ms_tok": round(p95_ms, 2) if p95_ms is not None else None,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "accept_pct": accept_pct,
    }


def run_streaming_completion(
    host: str,
    port: int,
    prompt: str,
    n_predict: int,
    seed: int = 42,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    payload = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": 0.0,
        "top_k": 1,
        "seed": int(seed),
        "cache_prompt": False,
        "stream": True,
    }
    try:
        conn.request("POST", "/completion", body=json.dumps(payload), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"/completion HTTP {resp.status}: {body[:300]}")

        def _iter_lines():
            while True:
                raw = resp.readline()
                if not raw:
                    break
                yield raw.decode("utf-8", errors="replace")

        return parse_sse_events(_iter_lines())
    finally:
        conn.close()


def run_parity_completion(
    host: str,
    port: int,
    prompt: str,
    n_predict: int,
    seed: int = 42,
    n_probs: int = 20,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    url = f"http://{host}:{port}/completion"
    payload = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": 0.0,
        "top_k": 1,
        "seed": int(seed),
        "cache_prompt": False,
        "n_probs": int(n_probs),
        "stream": False,
    }
    return http_json(url, payload, timeout_s=timeout_s)


def wait_for_health(host: str, port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    url = f"http://{host}:{port}/health"
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            res = http_json(url, timeout_s=2.0)
            if isinstance(res, dict) and str(res.get("status", "")).lower() == "ok":
                return round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Report Formatting
# ---------------------------------------------------------------------------

def summarize_speed_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _mean(key: str) -> Optional[float]:
        vals = [float(r[key]) for r in runs if r.get(key) is not None]
        return round(statistics.fmean(vals), 3) if vals else None

    draft_n = sum(int(r.get("draft_n", 0) or 0) for r in runs)
    draft_acc = sum(int(r.get("draft_n_accepted", 0) or 0) for r in runs)
    return {
        "n_runs": len(runs),
        "server_tps": _mean("server_tps"),
        "steady_tps": _mean("steady_tps"),
        "prefill_tps": _mean("prefill_tps"),
        "ttft_ms": _mean("ttft_ms"),
        "p50_ms_tok": _mean("p50_ms_tok"),
        "p95_ms_tok": _mean("p95_ms_tok"),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "accept_pct": round(100.0 * draft_acc / draft_n, 2) if draft_n > 0 else None,
    }


def render_summary_table(report: Dict[str, Any]) -> str:
    profiles = report.get("profiles", [])
    base_tps = None
    for p in profiles:
        if p["name"] == "baseline_stock_t1":
            base_tps = p.get("speed", {}).get("server_tps") or p.get("speed", {}).get("steady_tps")
            break

    headers = [
        "Profile", "CoreN", "Decode t/s", "Speedup", "p50/p95 ms",
        "Prefill t/s", "Accept %", "Peak VRAM", "Spill?", "Parity",
    ]
    rows: List[List[str]] = []
    for p in profiles:
        sp = p.get("speed") or {}
        tel = p.get("telemetry") or {}
        par = p.get("parity") or {}
        plan = p.get("plan") or {}
        tps = sp.get("server_tps") or sp.get("steady_tps")
        speedup = f"{(tps / base_tps):.2f}x" if (tps and base_tps) else "-"
        p50 = f"{sp['p50_ms_tok']:.1f}" if sp.get("p50_ms_tok") is not None else "-"
        p95 = f"{sp['p95_ms_tok']:.1f}" if sp.get("p95_ms_tok") is not None else "-"
        vram = f"{tel['peak_vram_used_mib']:.0f}M" if tel.get("peak_vram_used_mib") is not None else "-"
        if tel.get("peak_wddm_dedicated_mib") is not None:
            vram = f"{tel['peak_wddm_dedicated_mib']:.0f}M ded"
        spill = "OK (0)" if tel.get("zero_spill", True) else "SPILL!"
        verdict = par.get("verdict", "BASE" if p["name"] == "baseline_stock_t1" else "SKIP")
        if par.get("mean_exact_token_match_pct") is not None:
            verdict = f"{verdict} ({par['mean_exact_token_match_pct']:.1f}%)"
        core_label = (
            f"dyn12({plan.get('est_slots_per_bank', '?')}/b)"
            if plan.get("mode") == "dyn12"
            else f"core{plan.get('core_n', '?')}"
        )
        rows.append([
            p["name"],
            core_label,
            f"{tps:.2f}" if tps is not None else "ERR",
            speedup,
            f"{p50}/{p95}",
            f"{sp['prefill_tps']:.1f}" if sp.get("prefill_tps") is not None else "-",
            f"{sp['accept_pct']:.1f}%" if sp.get("accept_pct") is not None else "-",
            vram,
            spill,
            verdict,
        ])

    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt_row = lambda cols: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"
    lines = [sep, fmt_row(headers), sep]
    lines.extend(fmt_row(r) for r in rows)
    lines.append(sep)
    return "\n".join(lines)


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        "# Inkling 2 Mini 100%-Lossless Benchmark & Exactness Report",
        "",
        f"- **Timestamp**: `{report.get('timestamp')}`",
        f"- **Model**: `{report.get('model_path')}`",
        f"- **Server**: `{report.get('server_path')}`",
        f"- **Context**: `{report.get('ctx')}` | **KV Cache**: `F16` (unquantized, 100% lossless) | **Tokens/run**: `{report.get('tokens')}` | **Reps**: `{report.get('reps')}`",
    ]
    nv = report.get("initial_gpu")
    if nv:
        lines.append(
            f"- **GPU**: `{nv['name']}` — `{nv['vram_free_mib']:.0f} / {nv['vram_total_mib']:.0f} MiB` free before run"
        )
    lines.extend(["", "## Summary", "", "```", render_summary_table(report), "```", "", "## Quality Parity Details", ""])
    lines.append("| Profile | Verdict | Exact Tok Match % | Earliest Div | Max |Δlogprob| | Mean KL |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for p in report.get("profiles", []):
        par = p.get("parity")
        if not par:
            continue
        lines.append(
            f"| `{p['name']}` | **{par.get('verdict')}** | "
            f"{par.get('mean_exact_token_match_pct', '-')} | "
            f"{par.get('earliest_divergence_idx')} | "
            f"{par.get('max_abs_logprob_diff', '-')} | "
            f"{par.get('mean_kl_divergence', '-')} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_reports(out_dir: pathlib.Path, report: Dict[str, Any]) -> Tuple[pathlib.Path, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def default_server_path() -> str:
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    return str(pathlib.Path("llama.cpp") / "build-cuda" / "bin" / exe)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="100%-Lossless Inkling 2 Mini GP104 Benchmark & Parity Harness")
    ap.add_argument("--model", default=str(pathlib.Path("models") / "Inkling-2-Mini-UD-Q4_K_M.gguf"))
    ap.add_argument("--server", default=default_server_path())
    ap.add_argument("--baseline-server", default=None, help="Optional unpatched llama-server binary for baseline_stock_t1")
    ap.add_argument("--dspark", default=None, help="Optional BF16 DSpark sidecar GGUF (auto-discovered if omitted)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--parity-tokens", type=int, default=96)
    ap.add_argument("--quick", action="store_true", help="Fast 1-rep / 96-token sanity run")
    ap.add_argument("--diagnose", action="store_true", help="Run per-lever ablation suite (d2h, spin, graphs, fusion, poll, threads)")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--strict-parity", action="store_true", help="Exit code 1 if any profile fails parity gate")
    ap.add_argument("--profiles", default=None, help="Comma-separated subset of profile names to run")
    ap.add_argument("--out", default=None, help="Output directory (relative to CWD; never /tmp)")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.diagnose:
        args.reps = 1
        args.tokens = min(args.tokens, 128)
        args.skip_parity = True
    elif args.quick:
        args.reps = 1
        args.tokens = min(args.tokens, 96)
        args.parity_tokens = min(args.parity_tokens, 48)

    model_path = pathlib.Path(args.model)
    server_path = pathlib.Path(args.server)
    if not model_path.is_file():
        print(f"[ERROR] Model not found: {model_path}", file=sys.stderr)
        return 2
    if not server_path.is_file():
        print(f"[ERROR] llama-server binary not found: {server_path}", file=sys.stderr)
        return 2

    dspark_path = args.dspark or find_dspark_draft(str(model_path))
    initial_gpu = query_nvidia_smi()
    free_vram = initial_gpu["vram_free_mib"] if initial_gpu else None
    total_vram = initial_gpu["vram_total_mib"] if initial_gpu else None

    if args.diagnose:
        specs = build_diagnostic_specs(
            model_path=str(model_path),
            server_path=str(server_path),
            free_vram_mib=free_vram,
            total_vram_mib=total_vram,
            ctx=args.ctx,
            threads=args.threads,
            port=args.port,
            host=args.host,
        )
    else:
        specs = build_profile_specs(
            model_path=str(model_path),
            server_path=str(server_path),
            baseline_server_path=args.baseline_server,
            dspark_path=dspark_path,
            free_vram_mib=free_vram,
            total_vram_mib=total_vram,
            ctx=args.ctx,
            threads=args.threads,
            port=args.port,
            host=args.host,
        )
    if args.profiles:
        wanted = {s.strip() for s in args.profiles.split(",") if s.strip()}
        specs = [sp for sp in specs if sp.name in wanted]

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.out) if args.out else pathlib.Path("benchmark_results") / f"inkling2_lossless_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    active_prompts = PROMPTS[:1] if args.diagnose else (PROMPTS[:2] if args.quick else PROMPTS)
    baseline_parity_outputs: Dict[str, Dict[str, Any]] = {}
    profile_reports: List[Dict[str, Any]] = []
    any_parity_fail = False

    for sp in specs:
        print(f"\n=== Running profile: {sp.name} ===")
        print(f"    {sp.description}")
        env = build_clean_env(dict(os.environ), sp.env_overrides, sp.env_strip)
        log_path = out_dir / f"{sp.name}.log"
        log_fp = log_path.open("w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            [sp.server_path, *sp.args],
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(pathlib.Path(sp.server_path).resolve().parent),
        )
        sampler = TelemetrySampler(proc.pid)
        try:
            load_s = wait_for_health(args.host, args.port, proc)
            print(f"    Healthy in {load_s:.1f}s (pid={proc.pid})")
            sampler.start()

            # Warmup (excluded from timing)
            run_streaming_completion(args.host, args.port, active_prompts[0]["prompt"], n_predict=16)

            # Speed benchmark across prompts x reps
            speed_runs: List[Dict[str, Any]] = []
            for rep in range(args.reps):
                for pr in active_prompts:
                    res = run_streaming_completion(
                        args.host, args.port, pr["prompt"], n_predict=args.tokens, seed=42 + rep
                    )
                    res["prompt_id"] = pr["id"]
                    res["rep"] = rep
                    speed_runs.append(res)
                    print(
                        f"    [rep {rep + 1}/{args.reps} {pr['id']}] "
                        f"decode={res.get('server_tps') or res.get('steady_tps')} t/s, "
                        f"pp={res.get('prefill_tps')} t/s, ttft={res.get('ttft_ms')} ms"
                        + (f", accept={res['accept_pct']}%" if res.get("accept_pct") is not None else "")
                    )

            # 100%-Lossless Parity Gate
            parity_summary = None
            if not args.skip_parity:
                per_prompt_parity: List[Dict[str, Any]] = []
                for pr in active_prompts:
                    p_out = run_parity_completion(
                        args.host, args.port, pr["prompt"], n_predict=args.parity_tokens, seed=42, n_probs=20
                    )
                    if sp.name == "baseline_stock_t1":
                        baseline_parity_outputs[pr["id"]] = p_out
                    elif pr["id"] in baseline_parity_outputs:
                        m = compute_parity_metrics(baseline_parity_outputs[pr["id"]], p_out)
                        m["prompt_id"] = pr["id"]
                        m["verdict"] = evaluate_parity_verdict(m)
                        per_prompt_parity.append(m)
                if per_prompt_parity:
                    parity_summary = aggregate_parity(per_prompt_parity)
                    if parity_summary["verdict"] == "FAIL":
                        any_parity_fail = True
                    print(
                        f"    [PARITY {parity_summary['verdict']}] "
                        f"match={parity_summary['mean_exact_token_match_pct']}% "
                        f"max|Δlp|={parity_summary['max_abs_logprob_diff']} "
                        f"meanKL={parity_summary['mean_kl_divergence']}"
                    )

            telemetry = sampler.stop()
            profile_reports.append({
                "name": sp.name,
                "description": sp.description,
                "load_s": load_s,
                "plan": sp.plan,
                "args": sp.args,
                "env_overrides": sp.env_overrides,
                "speed": summarize_speed_runs(speed_runs),
                "runs": speed_runs,
                "telemetry": telemetry,
                "parity": parity_summary,
                "log_file": str(log_path),
            })
        finally:
            sampler.stop()
            stop_process(proc)
            log_fp.close()
            time.sleep(1.0)

    report = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_path": str(model_path),
        "server_path": str(server_path),
        "dspark_path": dspark_path,
        "ctx": args.ctx,
        "threads": args.threads,
        "reps": args.reps,
        "tokens": args.tokens,
        "initial_gpu": initial_gpu,
        "profiles": profile_reports,
    }
    json_path, md_path = save_reports(out_dir, report)
    print("\n" + render_summary_table(report))
    print(f"\nSaved reports:\n  JSON: {json_path}\n  MD:   {md_path}")

    if args.strict_parity and any_parity_fail:
        print("[FAIL] Strict 100%-lossless parity gate failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
