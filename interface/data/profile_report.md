# LocalAI Inference Diagnostic Profile (2026-12-14T14:31:17.876022+00:00)

## Automated Findings
- Review the A/B table, WDDM Shared GPU Memory, GPU clocks, and `server.log` metrics below.

## 1. System & GPU Snapshot
- OS: `Windows-11-10.0.26300-SP0` | Logical CPUs: `16` | Git HEAD: `47e7cbd` (dirty=False)
- CPU: `Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz` (8C/16T) | RAM: free 19653 / 32684 MiB
- GPU 0: `NVIDIA GeForce GTX 1070 Ti` | Driver `582.78` | P-state `P0` | VRAM `2859/8192` MiB (`5202` free) | Clocks `1620/4455` MHz (max `1923/4004`) | PCIe Gen`3`x`16` | Power `42.67/180.0` W | Temp `32` C | Throttle `0x0000000000000001`
- Windows RAM/Pagefile: free `19572/32684` MiB | pagefile used `1796/10240` MiB
- Top GPU processes (WDDM): pid=9116(ded=634.6M,shr=1.7M), pid=2044(ded=1434.9M,shr=5M), pid=12744(ded=267.5M,shr=14.6M), pid=13260(ded=33.2M,shr=0.2M), pid=3116(ded=14.5M,shr=0M), pid=3112(ded=608.2M,shr=108.9M)

## 2. Binaries & GGUF Layout
- `llama_server`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama-server.exe` (0.01 MiB, mtime `2026-12-14T14:30:48.233839+00:00`, sha `b56ee8351a3eabf3`)
- `llama_dll`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama.dll` (3.5 MiB, mtime `2026-12-14T14:30:45.148740+00:00`, sha `7c22b07a48e9c3c2`)
- `ggml_cuda`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cuda.dll` (45.34 MiB, mtime `2026-12-14T14:30:44.531742+00:00`, sha `8e4893eb0dd7599b`)
- `ggml_cpu`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cpu.dll` (1.1 MiB, mtime `2026-12-14T14:27:58.972425+00:00`, sha `ed8cdca24f6be819`)
- `repo_inkling2_cu`: `D:\C++\LocalAI\localai\kernels\inkling2.cu` (0.13 MiB, mtime `2026-12-14T14:22:03.084542+00:00`, sha `f9100863ab148057`)
- `llama_inkling2_cu`: `D:\C++\LocalAI\localai\llama.cpp\ggml\src\ggml-cuda\inkling2.cu` (0.13 MiB, mtime `2026-12-14T14:22:03.084542+00:00`, sha `f9100863ab148057`)
- `kernels/inkling2.cu` == `llama.cpp/.../inkling2.cu`: **True**
- Model: `D:\C++\LocalAI\localai\models\Inkling-2-Mini-UD-Q4_K_M.gguf` (15841.05 MiB) | arch=`inkling2_loop` | layers=`24` emb=`2304` experts=`8/128` loop=`[6,18) x3`
- Tensor dtypes (MiB): `{"NVFP4": 10935.0, "Q8_0": 2968.26, "Q5_K": 1782.0, "F32": 140.71, "BF16": 3.66}`
- Weight regions (MiB): `{"token_embd": 469.31, "output_head": 469.33, "loop_ctrl": 108.42, "dense_non_exps": 688.55, "moe_exps_prelude_0_5": 3280.51, "moe_exps_core_6_17": 6561.01, "moe_exps_epilogue_18_23": 4252.5}`
- Default `-ot` split estimate: **GPU weights `7827.31` MiB**, CPU weights `8002.32` MiB | loop_ctrl dtypes=`['F32']`, moe_exps dtypes=`['F32', 'NVFP4', 'Q5_K', 'Q8_0']`

## 3. Live Running Server Probe
- No running `llama-server` detected on configured port.

## 4. Controlled A/B Isolation Matrix
| Case | Offload | CUDA0 MiB (M/KV/C) | WDDM Ded / Shr MiB | GPU% / Clk MHz | PP t/s | TG t/s | TTFT ms | ITL p50/max ms | Graph ok/fail | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A16_op_offload_ub1024_cache1792_c0` | None/None | 0 (0/0/0) | n/a | 82% / 1936 | 155.7 | 9.43 | 3691 | 103.8/119.2 | 0/0 |  |
| `A17_op_offload_ub2048_cache1408_c0` | None/None | 0 (0/0/0) | n/a | 82% / 1936 | 165.7 | 8.81 | 3467 | 112.8/134.6 | 0/0 |  |
| `A18_op_offload_ub1024_cache2560_c0` | None/None | 0 (0/0/0) | 4912 / 14712 | 83% / 1923 | 159.0 | 10.42 | 3614 | 92.5/113.8 | 0/0 |  |
| `A19_op_offload_ub1024_cache1792_c50` | None/None | 0 (0/0/0) | 4152 / 14712 | 68% / 1923 | 158.5 | 9.40 | 3617 | 107.1/130.2 | 0/0 |  |
| `A20_op_offload_ub1024_cache1792_c80` | None/None | 0 (0/0/0) | 4152 / 14712 | 53% / 1923 | 177.1 | 11.35 | 3244 | 86.7/105.1 | 0/0 |  |
| `A21_op_offload_ub2048_core4_q4kv` | None/None | 0 (0/0/0) | 4790 / 12614 | 37% / 1923 | 193.0 | 11.50 | 2975 | 85.5/102.3 | 0/0 |  |

### A/B Per-Token Latencies & Log Details
- **`A16_op_offload_ub1024_cache1792_c0`** (#33256 --op-offload + -ub 1024 + Q4_0 KV (#31234) + 1792 MiB in-graph MoE cache (#33963/#33130/#33473) cpu_share=0): load=16.18s | ITLs=[113.8, 103.8, 91.3, 96.1, 118.0, 118.0, 103.7, 119.2, 101.1, 103.3, 106.8, 95.6, 109.8, 97.1, 112.9]
- **`A17_op_offload_ub2048_cache1408_c0`** (#33256 --op-offload + -ub 2048 (max prefill) + Q4_0 KV + 1408 MiB cache + #33473 borrowed scratch cpu_share=0): load=16.82s | ITLs=[121.4, 106.8, 91.5, 93.8, 122.9, 117.4, 110.0, 134.6, 111.1, 102.8, 125.1, 112.8, 118.3, 106.3, 128.3]
- **`A18_op_offload_ub1024_cache2560_c0`** (#33256 --op-offload + -ub 1024 + Q4_0 KV + 2560 MiB in-graph MoE cache (for >=7 GiB free VRAM) cpu_share=0): load=15.83s | ITLs=[108.1, 102.3, 82.6, 89.9, 113.8, 113.6, 105.9, 108.7, 90.8, 79.1, 91.4, 81.3, 92.5, 85.9, 93.5]
- **`A19_op_offload_ub1024_cache1792_c50`** (#33256 --op-offload + -ub 1024 + Q4_0 KV + 1792 MiB staged dedup MoE cache cpu_share=0.50): load=15.51s | ITLs=[130.2, 104.5, 90.3, 101.5, 114.0, 108.5, 113.5, 108.1, 111.6, 107.1, 111.4, 94.6, 96.6, 97.3, 106.8]
- **`A20_op_offload_ub1024_cache1792_c80`** (#33256 --op-offload + -ub 1024 + Q4_0 KV + 1792 MiB staged dedup MoE cache cpu_share=0.80): load=16.02s | ITLs=[105.1, 86.9, 81.0, 81.1, 85.1, 94.4, 93.2, 84.9, 83.7, 77.6, 86.7, 85.3, 88.0, 100.0, 88.7]
- **`A21_op_offload_ub2048_core4_q4kv`** (#33256 --op-offload + -ub 2048 + Q4_0 KV + static 4 core GPU layers + ngram-mod (no MoE cache)): load=14.38s | ITLs=[102.3, 77.7, 78.5, 79.4, 83.1, 85.8, 85.1, 84.0, 97.8, 85.5, 94.1, 85.5, 92.2, 84.9, 88.5]
