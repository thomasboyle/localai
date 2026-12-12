# LocalAI Inference Diagnostic Profile (2026-12-12T16:22:55.020522+00:00)

## Automated Findings
- Review the A/B table, WDDM Shared GPU Memory, GPU clocks, and `server.log` metrics below.

## 1. System & GPU Snapshot
- OS: `Windows-11-10.0.26300-SP0` | Logical CPUs: `16` | Git HEAD: `a121251` (dirty=False)
- CPU: `Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz` (8C/16T) | RAM: free 17336 / 32684 MiB
- GPU 0: `NVIDIA GeForce GTX 1070 Ti` | Driver `582.78` | P-state `P0` | VRAM `1683/8192` MiB (`6378` free) | Clocks `1088/4455` MHz (max `1923/4004`) | PCIe Gen`3`x`16` | Power `40.0/180.0` W | Temp `34` C | Throttle `0x0000000000000001`
- Windows RAM/Pagefile: free `17272/32684` MiB | pagefile used `2183/10240` MiB
- Top GPU processes (WDDM): pid=1416(ded=68.9M,shr=22M), pid=10820(ded=5.4M,shr=0M), pid=8924(ded=68.8M,shr=5.1M), pid=20576(ded=149.4M,shr=10M), pid=2040(ded=805.4M,shr=7.3M), pid=9084(ded=7.3M,shr=0M)

## 2. Binaries & GGUF Layout
- `llama_server`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama-server.exe` (0.01 MiB, mtime `2026-12-12T14:17:16.086900+00:00`, sha `cc6f85d18617fe6d`)
- `ggml_cuda`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cuda.dll` (38.74 MiB, mtime `2026-12-12T15:37:02.703743+00:00`, sha `b8d641081df38575`)
- `ggml_cpu`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cpu.dll` (1.07 MiB, mtime `2026-12-12T14:14:22.890967+00:00`, sha `d39162fa086051d0`)
- `repo_inkling2_cu`: `D:\C++\LocalAI\localai\kernels\inkling2.cu` (0.09 MiB, mtime `2026-12-12T15:09:31.125067+00:00`, sha `bc6ec69e113a221a`)
- `llama_inkling2_cu`: `D:\C++\LocalAI\localai\llama.cpp\ggml\src\ggml-cuda\inkling2.cu` (0.09 MiB, mtime `2026-12-12T15:09:31.125067+00:00`, sha `bc6ec69e113a221a`)
- `kernels/inkling2.cu` == `llama.cpp/.../inkling2.cu`: **True**
- Model: `D:\C++\LocalAI\localai\models\Inkling-2-Mini-UD-Q4_K_M.gguf` (15841.05 MiB) | arch=`inkling2_loop` | layers=`24` emb=`2304` experts=`8/128` loop=`[None,None) xNone`
- Tensor dtypes (MiB): `{"NVFP4": 10935.0, "Q8_0": 2968.26, "Q5_K": 1782.0, "F32": 140.71, "BF16": 3.66}`
- Weight regions (MiB): `{"token_embd": 469.31, "output_head": 469.33, "loop_ctrl": 108.42, "dense_non_exps": 688.55, "moe_exps_prelude_0_5": 3280.51, "moe_exps_core_6_14": 4920.76, "moe_exps_epilogue_15_23": 5892.75}`
- Default `-ot` split estimate: **GPU weights `6187.05` MiB**, CPU weights `9642.57` MiB | loop_ctrl dtypes=`['F32']`, moe_exps dtypes=`['F32', 'NVFP4', 'Q5_K', 'Q8_0']`

## 3. Live Running Server Probe
- No running `llama-server` detected on configured port.

## 4. Controlled A/B Isolation Matrix
| Case | Offload | CUDA0 MiB (M/KV/C) | WDDM Ded / Shr MiB | GPU% / Clk MHz | PP t/s | TG t/s | TTFT ms | ITL p50/max ms | Graph ok/fail | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A0_ui_exact` | None/None | 0 (0/0/0) | 6616 / 10008 | 93% / 1923 | 33.7 | 14.84 | 16917 | 64.2/103.6 | 0/0 |  |
| `A1_no_spec` | None/None | 0 (0/0/0) | 6616 / 9944 | 32% / 1923 | 85.5 | 11.32 | 6671 | 84.5/112.1 | 0/0 |  |
| `A2_no_cuda_graphs` | None/None | 0 (0/0/0) | 6724 / 9944 | 53% / 1923 | 71.8 | 15.26 | 7952 | 64.0/82.8 | 0/0 |  |
| `A3_no_fusion` | None/None | 0 (0/0/0) | 6599 / 10072 | 96% / 1923 | 27.7 | 9.88 | 20575 | 98.0/125.2 | 0/0 |  |
| `A4_core4_c4096` | None/None | 0 (0/0/0) | 3952 / 12538 | 16% / 1620 | 79.4 | 11.60 | 7200 | 83.0/114.3 | 0/0 |  |
| `A5_all_cpu_moe_c4096` | None/None | 0 (0/0/0) | 1768 / 14726 | 21% / 923 | 60.6 | 9.10 | 9461 | 108.6/131.8 | 0/0 |  |
| `A6_core4_f16kv` | None/None | 0 (0/0/0) | 4180 / 12538 | 14% / 1923 | 77.0 | 12.72 | 7423 | 76.1/106.3 | 0/0 |  |
| `A7_core4_t4` | None/None | 0 (0/0/0) | 3952 / 12538 | 14% / 1923 | 75.3 | 11.17 | 7573 | 85.3/109.0 | 0/0 |  |

### A/B Per-Token Latencies & Log Details
- **`A0_ui_exact`** (Exact UI Inkling 2 Mini flags (ngram-4 spec, CUDA graphs ON, 9 core GPU layers, Q4_0 KV) + GRAPH_DEBUG): load=21.93s | ITLs=[103.6, 84.0, 67.0, 65.2, 61.1, 63.6, 65.1, 62.3, 64.2, 64.3, 61.1, 61.2, 64.1, 64.3, 59.9]
- **`A1_no_spec`** (Disable speculative decoding (isolates ngram-4 / T=5 spec verify)): load=23.12s | ITLs=[112.1, 98.8, 84.3, 83.4, 90.2, 84.3, 86.9, 82.8, 82.5, 81.6, 94.3, 89.5, 85.8, 84.5, 84.2]
- **`A2_no_cuda_graphs`** (Disable CUDA graphs (isolates Pascal sm_61 CUDA graph overhead/re-capture)): load=20.68s | ITLs=[82.8, 68.0, 63.7, 63.8, 63.4, 64.0, 64.6, 65.3, 65.8, 64.9, 60.1, 63.2, 62.7, 63.9, 66.3]
- **`A3_no_fusion`** (Disable CUDA fusion (isolates inkling2.cu / fusion.cu kernels)): load=22.28s | ITLs=[125.2, 125.1, 94.7, 95.6, 93.4, 96.1, 96.3, 98.4, 98.0, 98.0, 97.1, 98.9, 98.4, 101.9, 100.5]
- **`A4_core4_c4096`** (Only 4 core MoE layers on GPU + ctx 4096 (~2+ GB less VRAM; isolates WDDM PCIe spill)): load=21.58s | ITLs=[114.3, 99.3, 83.7, 85.1, 82.0, 83.0, 91.6, 88.1, 83.0, 81.7, 80.8, 80.6, 78.8, 80.8, 80.3]
- **`A5_all_cpu_moe_c4096`** (ALL MoE experts on CPU + ctx 4096 (isolates CPU MoE kernel vs GPU MoE / VRAM)): load=22.88s | ITLs=[131.8, 121.7, 102.0, 101.4, 115.2, 112.5, 115.9, 113.6, 102.6, 108.6, 107.0, 110.0, 99.2, 102.6, 104.7]
- **`A6_core4_f16kv`** (4 core GPU layers + F16 KV cache (isolates Q4_0 KV / fattn-vec)): load=21.63s | ITLs=[106.3, 85.8, 75.7, 79.0, 78.1, 77.5, 74.3, 77.0, 74.6, 76.1, 74.6, 74.3, 75.8, 76.5, 73.3]
- **`A7_core4_t4`** (4 core GPU layers + -t 4 -tb 8 (isolates CPU thread oversubscription)): load=21.09s | ITLs=[106.0, 99.0, 91.0, 88.8, 87.5, 109.0, 94.8, 82.0, 84.5, 81.9, 85.3, 84.3, 84.6, 81.4, 82.5]
