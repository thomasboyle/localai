# LocalAI Vulkan Decode Roofline Profile
- **Timestamp:** 2026-12-16T15:01:10.348011+00:00
- **Mode:** standard

## Hardware & Roofline Ceilings
- **GPU:** NVIDIA GeForce GTX 1070 Ti | Peak VRAM BW: **256.3 GB/s**
- **NVIDIA:** driver `582.78` | VRAM `7204.0/8192.0 MiB free` | PCIe `Gen3/3 x16/16` | Max Clocks `gr=1923.0 MHz, mem=4004.0 MHz` | Power Limit `180.0 W`
- **Vulkan:** API `1.4.312` | Driver `582.78`
- **CPU / RAM:** Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz (8C/16T) | RAM `31.92 GiB` (4 DIMMs @ 3200 MT/s, est peak BW **51.2 GB/s**)
- **Windows Power Plan:** Power Scheme GUID: a7c223fd-e761-44a7-b965-77746d255305  (Ultimate Performance)
- **llama-server:** `version: 1.1.1-dev (build 327, commit 45ada8cc3)` (compiler: MSVC)

## Model Physics (GGUF)
- **Model:** `Inkling-2-Mini-UD-Q4_K_M.gguf` (15.47 GiB, 1 shard(s), arch=`inkling2_loop`)
- **Shape:** 24 layers (24 attn), emb=2304, heads=24 (kv_avg=8.0, kdim=128, vdim=128), MoE=8/128 active
- **Active weights/token:** **4294.33 MiB** (4.194 GiB) | Dense non-emb: 1266.29 MiB, Routed experts total: 14094.02 MiB
- **Quant mix:** NVFP4: 10935.0 MiB, Q8_0: 2968.26 MiB, Q5_K: 1782.0 MiB, F32: 140.71 MiB, BF16: 3.66 MiB

## A/B Decode Matrix
| Variant | Layers GPU | GPU / CPU Weights (MiB) | KV / Comp (MiB) | Prose tok/s | Code tok/s | ITL p50/p99 (ms) | Roofline % | GPU Util / MemClk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `current_defaults` | ? | 0 / 0 | 0 / 0 | **9.61** | 9.58 | 103.81 / 110.53 | 17.0% (56.66) | 33% / 4455MHz |
| `no_spec` | ? | 0 / 0 | 0 / 0 | **9.78** | 9.69 | 101.71 / 109.24 | 17.3% (56.66) | 33% / 4455MHz |
| `fitt256_ub256` | ? | 0 / 0 | 0 / 0 | **10.10** | 9.98 | 98.81 / 103.7 | 17.8% (56.66) | 34% / 4455MHz |
| `pre_change_baseline` | ? | 0 / 0 | 0 / 0 | **10.12** | 10.04 | 98.43 / 106.73 | 17.9% (56.66) | 34% / 4455MHz |
| `kv_q8_fitt256` | ? | 0 / 0 | 0 / 0 | **9.87** | 9.78 | 100.8 / 107.61 | 17.4% (56.78) | 34% / 4455MHz |
| `poll100` | ? | 0 / 0 | 0 / 0 | **10.12** | 9.98 | 98.12 / 105.25 | 17.9% (56.66) | 34% / 4455MHz |
| `vk_no_host_vis_vidmem` | ? | 0 / 0 | 0 / 0 | **10.07** | 9.98 | 99.13 / 107.49 | 17.8% (56.66) | 34% / 4455MHz |
| `no_op_offload` | ? | 0 / 0 | 0 / 0 | **10.22** | 10.01 | 97.35 / 104.24 | 18.0% (56.66) | 34% / 4455MHz |
| `ngram_small_8_16` | ? | 0 / 0 | 0 / 0 | **10.07** | 8.98 | 99.08 / 104.1 | 17.8% (56.66) | 34% / 4455MHz |

- **Server build_info:** `b327-45ada8cc3`

## Context-Depth Scaling (`no_op_offload`)
| Prompt Tokens | Prefill tok/s | Decode tok/s | ITL p50 (ms) | ITL p99 (ms) |
|---:|---:|---:|---:|---:|
| 85 | 21.17 | **10.3** | 96.38 | 105.88 |
| 1901 | 36.91 | **9.67** | 103.48 | 109.02 |
| 7823 | 37.49 | **9.84** | 101.1 | 108.07 |
| 6144 | — | **ERR** | — | — |

## Automated Root-Cause & Roofline Findings
- TUNED NGRAM (8..16): prose -0.3% (10.07 tok/s), code-edit -10.0% (8.98 vs 9.98 tok/s).
- FULL GPU OFFLOAD: best variant `no_op_offload` achieved 10.22 tok/s (18.0% of 56.66 tok/s VRAM roofline; effective BW 46.23 GB/s vs 256.3 GB/s peak).
- LOW GPU UTILIZATION (34% median) despite 100% GPU weights: indicates Vulkan dispatch/sync overhead, CPU sampling/driver stall, or MSVC build issue.
- BUILD NOTE: `llama-server` appears MSVC-built — check `ggml-org/llama.cpp#28219` if speculative decoding stalls.
- CONTEXT DEPTH SCALING: 10.30 tok/s @ 85 tok -> 9.84 tok/s @ 7823 tok (+0.59 ms/tok per 1K context).
