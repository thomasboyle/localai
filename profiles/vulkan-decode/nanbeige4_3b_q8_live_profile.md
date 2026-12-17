# LocalAI Vulkan Decode Roofline Profile
- **Timestamp:** 2026-12-17T00:07:33.950483+00:00
- **Mode:** live-only

## Hardware & Roofline Ceilings
- **GPU:** NVIDIA GeForce GTX 1070 Ti | Peak VRAM BW: **256.3 GB/s**
- **NVIDIA:** driver `582.78` | VRAM `1436.0/8192.0 MiB free` | PCIe `Gen3/3 x16/16` | Max Clocks `gr=1923.0 MHz, mem=4004.0 MHz` | Power Limit `180.0 W`
- **Vulkan:** API `1.4.312` | Driver `582.78`
- **CPU / RAM:** Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz (8C/16T) | RAM `31.92 GiB` (4 DIMMs @ 3200 MT/s, est peak BW **51.2 GB/s**)
- **Windows Power Plan:** Power Scheme GUID: a7c223fd-e761-44a7-b965-77746d255305  (Ultimate Performance)
- **llama-server:** `version: 1.1.1-dev (build 327, commit 45ada8cc3)` (compiler: Clang)

## Model Physics (GGUF)
- **Model:** `Nanbeige4.3-3B-Q8_0.gguf` (4.13 GiB, 1 shard(s), arch=`nanbeige`)
- **Shape:** 22 layers (22 attn), emb=3072, heads=48 (kv_avg=8.0, kdim=128, vdim=128), dense
- **Active weights/token:** **3708.39 MiB** (3.621 GiB) | Dense non-emb: 3708.39 MiB, Routed experts total: 0.0 MiB
- **Quant mix:** Q8_0: 4225.03 MiB, F32: 0.53 MiB

## A/B Decode Matrix
| Variant | Layers GPU | GPU / CPU Weights (MiB) | KV / Comp (MiB) | Prose tok/s | Code tok/s | ITL p50/p99 (ms) | Roofline % | GPU Util / MemClk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `live_server` | ? | 0 / 0 | 0 / 0 | **41.53** | 38.29 | 34.84 / 50.1 | 315.6% (13.16) | 96% / 4455MHz |

- **Server build_info:** `b327-45ada8cc3`

## Automated Root-Cause & Roofline Findings
- Roofline inferred CPU split when load logs omit buffer lines; **launch uses `-ngl 999` with ~6625 MiB VRAM under load** — treat as **full-GPU weights** for optimization.
- All-GPU weight-bandwidth ceiling ≈ **73 tok/s**; sustained chat decode **~24 tok/s** (~39 ms/token) is **VRAM-bandwidth limited** on Pascal + Q8_0 + reasoning/spec overhead.

## Live launch (gen 22)
- **Args:** Vulkan `llama-server`, `-ngl 999 -fit off --load-mode none`, `-ub 512 -b 2048`, `-ctk/-ctv f16`, `-fa on`, `--spec-type ngram-mod` (12/3/3), `--device Vulkan0`.
- **VRAM:** ~6144 MiB free at start; **~6625 MiB used** during probes (weights ~4.2 GiB + KV @ 8192 f16 + graphs/compute).

## Prefill vs decode (measured)
| Scenario | tok/s | Notes |
|---|---:|---|
| Cold ~568 tok prompt | **281** | `cache_n=0`, see `prefill_512_probe` in JSON |
| Warm chat (LCP / cache-reuse) | 120–220 | High `prompt_tokens_cached` in metrics |
| Sustained chat `tg` / eval | **23–26** | ITL p50 ~**35–39 ms** |
| Short profiler bursts (36 tok) | 38–42 | Includes reasoning stream batching |
| Session spec acceptance | **83.8%** | 1156/1380 draft tokens; mean draft len ~3.5 |

## Optimization levers (this machine)
1. **Q4_K_M** (or similar) — largest decode win vs Q8_0 on 1070 Ti bandwidth.
2. **Shorter context / new chat** — slot `n_tokens` 4k–7k adds KV read cost.
3. **Disable thinking** when latency matters — TTFT dominated by hidden `<think>` tokens.
4. Keep **ngram-mod** when acceptance stays high; session average ~84%.
