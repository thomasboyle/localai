# LocalAI Inference Diagnostic Profile (2026-12-14T16:07:22.894136+00:00)

## Automated Findings
- Review the A/B table, WDDM Shared GPU Memory, GPU clocks, and `server.log` metrics below.

## 1. System & GPU Snapshot
- OS: `Windows-11-10.0.26300-SP0` | Logical CPUs: `16` | Git HEAD: `c40ccee` (dirty=True)
- CPU: `Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz` (8C/16T) | RAM: free 20028 / 32684 MiB
- GPU 0: `NVIDIA GeForce GTX 1070 Ti` | Driver `582.78` | P-state `P8` | VRAM `1606/8192` MiB (`6455` free) | Clocks `607/405` MHz (max `1923/4004`) | PCIe Gen`3`x`16` | Power `17.52/180.0` W | Temp `31` C | Throttle `0x0000000000000001`
- Windows RAM/Pagefile: free `19999/32684` MiB | pagefile used `1541/10240` MiB
- Top GPU processes (WDDM): pid=2044(ded=1347.3M,shr=2.7M), pid=3116(ded=14.5M,shr=0M), pid=13260(ded=33.2M,shr=0.2M), pid=9116(ded=506.6M,shr=1.5M), pid=14876(ded=288.8M,shr=61.3M), pid=22940(ded=96.4M,shr=8.7M)

## 2. Binaries & GGUF Layout
- `llama_server`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama-server.exe` (0.01 MiB, mtime `2026-12-14T16:05:22.826077+00:00`, sha `b1627072a9b4bf8c`)
- `llama_dll`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama.dll` (3.51 MiB, mtime `2026-12-14T16:05:19.905366+00:00`, sha `892907f888c2ae12`)
- `ggml_cuda`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cuda.dll` (45.33 MiB, mtime `2026-12-14T16:05:19.323000+00:00`, sha `4012fea39070b03a`)
- `ggml_cpu`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cpu.dll` (1.1 MiB, mtime `2026-12-14T16:03:35.632096+00:00`, sha `7ec472867c40131a`)
- `repo_inkling2_cu`: `D:\C++\LocalAI\localai\kernels\inkling2.cu` (0.13 MiB, mtime `2026-12-14T15:59:05.340488+00:00`, sha `c85679568380628b`)
- `llama_inkling2_cu`: `D:\C++\LocalAI\localai\llama.cpp\ggml\src\ggml-cuda\inkling2.cu` (0.13 MiB, mtime `2026-12-14T15:59:05.340488+00:00`, sha `c85679568380628b`)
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
| `A21_op_offload_ub2048_core4_q4kv` | None/None | 0 (0/0/0) | 5340 / 12614 | 31% / 1936 | 175.2 | 12.49 | 3271 | 77.7/103.0 | 0/0 |  |
| `A23_op_offload_ub2048_core4_borrow384_c80` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=3221225477 |
| `A24_op_offload_ub2048_core4_q8kv` | None/None | 0 (0/0/0) | 5524 / 12614 | 30% / 1923 | 172.8 | 12.83 | 3318 | 75.5/105.5 | 0/0 |  |
| `A25_op_offload_ub2048_core4_q8kv_borrow256_c80` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=3221225477 |
| `A26_op_offload_ub2048_core5_q4kv` | None/None | 0 (0/0/0) | n/a | 33% / 1923 | 179.5 | 13.13 | 3195 | 75.5/93.6 | 0/0 |  |
| `A27_op_offload_ub2048_core4_borrow_only_c80` | None/None | 0 (0/0/0) | 5340 / 12662 | 59% / 1923 | 174.5 | 12.47 | 3289 | 78.4/117.3 | 0/0 |  |
| `A28_op_offload_ub2048_core4_q4kv_no_host_prefetch` | None/None | 0 (0/0/0) | n/a | 30% / 1923 | 195.5 | 12.26 | 2917 | 78.9/104.4 | 0/0 |  |
| `A29_op_offload_ub2048_core4_borrow_only_c72` | None/None | 0 (0/0/0) | 5340 / 12662 | 66% / 1923 | 172.4 | 12.91 | 3332 | 74.0/128.4 | 0/0 |  |
| `A30_op_offload_ub2048_core4_q8kv_borrow_only_c72` | None/None | 0 (0/0/0) | 5524 / 12662 | 68% / 1923 | 178.0 | 13.58 | 3218 | 71.6/125.1 | 0/0 |  |

### A/B Per-Token Latencies & Log Details
- **`A21_op_offload_ub2048_core4_q4kv`** (#33256 --op-offload + -ub 2048 + Q4_0 KV + static 4 core GPU layers + ngram-mod (no MoE cache)): load=14.83s | ITLs=[103.0, 77.5, 80.5, 76.4, 80.0, 75.9, 74.3, 75.7, 77.2, 85.3, 74.7, 80.1, 77.7, 84.8, 77.9]
- **`A23_op_offload_ub2048_core4_borrow384_c80`** (A21 + #33473 borrow idle -ub 2048 prefill scratch (~750+ MiB) + 384 MiB cache c80 + idle H2D DMA/SMs): load=27.32s | ITLs=[]
- **`A24_op_offload_ub2048_core4_q8kv`** (A21 + Q8_0 KV (uses ~140 MiB free VRAM + idle GDDR5 BW to cut Q4_0 KV dequant decode overhead)): load=14.33s | ITLs=[105.5, 80.4, 75.0, 72.0, 80.9, 74.4, 72.8, 76.4, 74.6, 76.0, 74.3, 74.6, 75.5, 75.6, 81.0]
- **`A25_op_offload_ub2048_core4_q8kv_borrow256_c80`** (A21 + Q8_0 KV + #33473 borrowed -ub 2048 scratch + 256 MiB cache c80 (fits inside ~540 MiB free VRAM)): load=23.9s | ITLs=[]
- **`A26_op_offload_ub2048_core5_q4kv`** (A21 + 5th static core GPU layer blk.10 (cuts 3 CPU virtual layers/tok + 1.64 GiB prefill PCIe; needs >=5.6 GiB free)): load=13.48s | ITLs=[93.6, 76.5, 75.0, 73.0, 75.5, 79.7, 70.6, 71.2, 70.3, 71.1, 79.7, 77.0, 76.1, 77.6, 75.4]
- **`A27_op_offload_ub2048_core4_borrow_only_c80`** (Part 2: A21 + --moe-cache-mib -1 (0 MiB extra VRAM, loop-priority borrow of ~950 MiB prefill scratch) + c80 + Copy Engine prefetch): load=14.36s | ITLs=[117.3, 82.4, 74.3, 71.3, 82.0, 82.7, 78.4, 75.8, 78.5, 80.2, 72.0, 74.0, 80.6, 76.0, 77.4]
- **`A28_op_offload_ub2048_core4_q4kv_no_host_prefetch`** (A21 control with GGML_SCHED_HOST_PREFETCH=0 (isolates Part 2 Copy Engine async H2D prefill speedup vs A21)): load=14.6s | ITLs=[104.4, 82.6, 78.9, 78.2, 79.7, 78.6, 80.6, 75.5, 80.8, 76.1, 72.2, 72.3, 89.2, 99.5, 74.5]
- **`A29_op_offload_ub2048_core4_borrow_only_c72`** (Full GP104: multi-group tiered borrow (-1, all 48 virtual layers) + c72 DDR4/PCIe equilibrium + H2D/D2H dual Copy Engines): load=14.62s | ITLs=[128.4, 79.8, 70.5, 66.6, 80.1, 74.0, 71.1, 73.1, 75.7, 74.0, 71.0, 70.2, 74.0, 77.3, 75.8]
- **`A30_op_offload_ub2048_core4_q8kv_borrow_only_c72`** (Full GP104 + Q8_0 KV: multi-group tiered borrow (-1) + c72 + dual Copy Engines (needs >=5.8 GiB free VRAM)): load=14.75s | ITLs=[125.1, 74.7, 68.7, 66.0, 73.5, 72.0, 66.2, 67.6, 71.9, 72.1, 67.8, 68.5, 71.6, 66.1, 72.5]
