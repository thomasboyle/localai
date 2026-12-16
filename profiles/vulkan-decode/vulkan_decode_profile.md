# LocalAI Vulkan Decode Roofline Profile
- **Timestamp:** 2026-12-16T15:37:53.900516+00:00
- **Mode:** standard

## Hardware & Roofline Ceilings
- **GPU:** NVIDIA GeForce GTX 1070 Ti | Peak VRAM BW: **256.3 GB/s**
- **NVIDIA:** driver `582.78` | VRAM `6756.0/8192.0 MiB free` | PCIe `Gen3/3 x16/16` | Max Clocks `gr=1923.0 MHz, mem=4004.0 MHz` | Power Limit `180.0 W`
- **Vulkan:** API `1.4.312` | Driver `582.78`
- **CPU / RAM:** Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz (8C/16T) | RAM `31.92 GiB` (4 DIMMs @ 3200 MT/s, est peak BW **51.2 GB/s**)
- **Windows Power Plan:** Power Scheme GUID: a7c223fd-e761-44a7-b965-77746d255305  (Ultimate Performance)
- **llama-server:** `version: 1.1.1-dev (build 327, commit 45ada8cc3)` (compiler: MSVC)

## Model Physics (GGUF)
- **Model:** `Inkling-2-Mini-UD-Q4_K_M.gguf` (15.47 GiB, 1 shard(s), arch=`inkling2_loop`)
- **Shape:** 24 layers (24 attn), emb=2304, heads=24 (kv_avg=8.0, kdim=128, vdim=128), MoE=8/128 active
- **Active weights/token:** **3825.02 MiB** (3.735 GiB) | Dense non-emb: 1266.29 MiB, Routed experts total: 14094.02 MiB
- **Quant mix:** NVFP4: 10935.0 MiB, Q8_0: 2968.26 MiB, Q5_K: 1782.0 MiB, F32: 140.71 MiB, BF16: 3.66 MiB

## A/B Decode Matrix
| Variant | Layers GPU | GPU / CPU Weights (MiB) | KV / Comp (MiB) | Prose tok/s | Code tok/s | ITL p50/p99 (ms) | Roofline % | GPU Util / MemClk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `current_defaults` | 49/49 | 5640 / 10189 | 471 / 103 | **9.87** | 10.21 | 101.37 / 110.95 | 35.8% (27.56) | 50% / 4455MHz |
| `stock_fit_baseline` | 49/49 | 6552 / 9278 | 460 / 93 | **8.87** | 8.27 | 110.23 / 168.78 | 30.5% (29.1) | 38% / 4455MHz |
| `kv_q8` | 49/49 | 5640 / 10189 | 257 / 100 | **10.25** | 9.48 | 97.0 / 107.22 | 37.1% (27.59) | 46% / 4455MHz |
| `fa_off` | 49/49 | 5640 / 10189 | 471 / 701 | **10.17** | 9.57 | 97.06 / 120.96 | 36.9% (27.56) | 47% / 4455MHz |
| `threads_6` | 49/49 | 5640 / 10189 | 471 / 103 | **10.21** | 8.93 | 96.31 / 116.41 | 37.0% (27.56) | 46% / 4455MHz |
| `poll100` | 49/49 | 5640 / 10189 | 471 / 103 | **10.55** | 9.93 | 94.09 / 103.31 | 38.3% (27.56) | 47% / 4455MHz |
| `op_offload_on` | 49/49 | 5640 / 10189 | 471 / 658 | **11.01** | 10.17 | 89.01 / 110.3 | 39.9% (27.56) | 45% / 4455MHz |
| `ub256` | 49/49 | 5640 / 10189 | 471 / 103 | **10.95** | 9.12 | 89.57 / 112.06 | 39.7% (27.56) | 43% / 4455MHz |
| `vk_no_host_vis_vidmem` | 49/49 | 5640 / 10189 | 471 / 103 | **9.56** | 11.29 | 104.01 / 142.27 | 34.7% (27.56) | 45% / 4455MHz |

- **Server build_info:** `b327-45ada8cc3`

## Context-Depth Scaling (`op_offload_on`)
| Prompt Tokens | Prefill tok/s | Decode tok/s | ITL p50 (ms) | ITL p99 (ms) |
|---:|---:|---:|---:|---:|
| 85 | 14.41 | **11.56** | 85.89 | 97.51 |
| 1062 | 37.54 | **9.51** | 87.38 | 308.18 |
| 4332 | 37.66 | **6.56** | 91.14 | 191.01 |
| 6493 | 38.11 | **6.29** | 87.77 | 306.54 |

## Automated Root-Cause & Roofline Findings
- CORE-FIRST -OT VS STOCK -FIT: `current_defaults` = 9.87 tok/s vs `stock_fit_baseline` = 8.87 tok/s (+11.3%).
- CPU-RAM BOUND (PARTIAL OFFLOAD): best variant `op_offload_on` has 10189 MiB weights on CPU (49/49 layers on GPU). All-GPU roofline = 70.74 tok/s vs split roofline = 27.56 tok/s (measured 11.01 tok/s, 39.9% of split ceiling).
- Q8_0 KV cache: +3.9% vs `current_defaults` (10.25 vs 9.87 tok/s).
- -fa off: +3.0% vs `current_defaults` (10.17 vs 9.87 tok/s).
- -t 6: +3.4% vs `current_defaults` (10.21 vs 9.87 tok/s).
- --poll 100: +6.9% vs `current_defaults` (10.55 vs 9.87 tok/s).
- --op-offload ON: +11.6% vs `current_defaults` (11.01 vs 9.87 tok/s).
- -ub 256: +10.9% vs `current_defaults` (10.95 vs 9.87 tok/s).
- GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1: -3.1% vs `current_defaults` (9.56 vs 9.87 tok/s).
- BUILD NOTE: `llama-server` appears MSVC-built — check `ggml-org/llama.cpp#28219` if speculative decoding stalls.
- CONTEXT DEPTH SCALING: 11.56 tok/s @ 85 tok -> 6.29 tok/s @ 6493 tok (+11.31 ms/tok per 1K context).
