# LocalAI Inference Diagnostic Profile (2026-12-14T17:14:29.137892+00:00)

## Automated Findings
- Review the A/B table, WDDM Shared GPU Memory, GPU clocks, and `server.log` metrics below.

## 1. System & GPU Snapshot
- OS: `Windows-11-10.0.26300-SP0` | Logical CPUs: `16` | Git HEAD: `190bbf5` (dirty=False)
- CPU: `Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz` (8C/16T) | RAM: free 21525 / 32684 MiB
- GPU 0: `NVIDIA GeForce GTX 1070 Ti` | Driver `582.78` | P-state `P0` | VRAM `1814/8192` MiB (`6247` free) | Clocks `1620/4455` MHz (max `1923/4004`) | PCIe Gen`3`x`16` | Power `43.47/180.0` W | Temp `34` C | Throttle `0x0000000000000001`
- Windows RAM/Pagefile: free `21525/32684` MiB | pagefile used `2730/10240` MiB
- Top GPU processes (WDDM): pid=2044(ded=1354.6M,shr=2.7M), pid=3116(ded=14.5M,shr=0M), pid=13260(ded=17.3M,shr=0.2M), pid=9116(ded=502.6M,shr=1.5M), pid=14876(ded=647.1M,shr=116.5M), pid=22940(ded=80.5M,shr=4.6M)

## 2. Binaries & GGUF Layout
- `llama_server`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama-server.exe` (0.01 MiB, mtime `2026-12-14T17:14:25.974793+00:00`, sha `72aa272967ccbaf9`)
- `llama_dll`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama.dll` (3.52 MiB, mtime `2026-12-14T17:14:23.077211+00:00`, sha `d0c0ad14d6e50a97`)
- `ggml_cuda`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cuda.dll` (45.34 MiB, mtime `2026-12-14T17:14:22.473400+00:00`, sha `83cae6f8fa4fc33c`)
- `ggml_cpu`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cpu.dll` (1.1 MiB, mtime `2026-12-14T17:12:30.701971+00:00`, sha `bf2265a0466b68e2`)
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
| `A38_nospec_dynk_p65_k2_core6_q8kv_borrow_c72` | None/None | 0 (0/0/0) | 6066 / 11520 | 51% / 1936 | 229.3 | 16.16 | 2517 | 58.7/111.4 | 0/0 |  |
| `A39_vram2x_dyn12_3584_q8kv_p65_k2_c72` | None/None | 0 (0/0/0) | 6372 / 14802 | 56% / 1936 | 214.5 | 15.19 | 2686 | 63.9/101.9 | 0/0 |  |
| `A40_vram2x_dyn12_3840_q4kv_p65_k2_c72` | None/None | 0 (0/0/0) | n/a | 57% / 1923 | 215.1 | 14.57 | 2680 | 65.0/97.4 | 0/0 |  |
| `A41_vram2x_dyn12_3584_q8kv_p72_k3_c72` | None/None | 0 (0/0/0) | n/a | 59% / 1923 | 215.3 | 14.98 | 2680 | 64.4/108.0 | 0/0 |  |
| `A42_vram2x_dyn12_3584_q8kv_lossless_c72` | None/None | 0 (0/0/0) | n/a | 55% / 1923 | 216.5 | 13.05 | 2662 | 70.8/137.0 | 0/0 |  |

### A/B Per-Token Latencies & Log Details
- **`A38_nospec_dynk_p65_k2_core6_q8kv_borrow_c72`** (No-spec 2x-target: Cache-Aware Dynamic-k (top_p=0.65, min_k=2, free hits kept) + core6 + Q8_0 KV + borrow c72): load=15.6s | ITLs=[111.4, 70.3, 61.1, 51.3, 69.4, 59.5, 58.7, 57.7, 60.5, 51.7, 53.2, 51.6, 58.7, 55.3, 57.6]
- **`A39_vram2x_dyn12_3584_q8kv_p65_k2_c72`** (2x VRAM efficiency: Dynamic Core-12 (core0 + 3584 MiB persistent + ~850 MiB T<=2 borrow + n_zero=0) + Q8_0 KV + dynk p65 k2 c72): load=16.69s | ITLs=[101.9, 61.9, 58.6, 69.6, 59.5, 66.0, 65.4, 63.8, 60.0, 64.2, 65.6, 63.0, 53.6, 63.9, 70.8]
- **`A40_vram2x_dyn12_3840_q4kv_p65_k2_c72`** (2x VRAM efficiency max-slots: Dynamic Core-12 (3840 MiB persistent + ~850 MiB T<=2 borrow + n_zero=0) + Q4_0 KV + dynk p65 k2 c72): load=15.95s | ITLs=[97.4, 64.8, 69.1, 59.9, 61.4, 62.1, 76.9, 63.3, 66.4, 72.2, 72.0, 60.8, 63.0, 75.5, 65.0]
- **`A41_vram2x_dyn12_3584_q8kv_p72_k3_c72`** (2x VRAM efficiency high-fidelity: Dynamic Core-12 (3584 MiB + ~850 MiB borrow + n_zero=0) + Q8_0 KV + dynk p72 k3 c72): load=15.48s | ITLs=[108.0, 69.2, 58.1, 73.3, 64.4, 60.3, 67.4, 65.5, 61.1, 66.8, 60.1, 62.0, 57.3, 57.6, 70.4]
- **`A42_vram2x_dyn12_3584_q8kv_lossless_c72`** (2x VRAM efficiency 100% lossless (exact k=8): Dynamic Core-12 (3584 MiB + ~850 MiB borrow + n_zero=0) + Q8_0 KV + c72): load=15.54s | ITLs=[137.0, 95.1, 77.4, 81.3, 77.9, 70.8, 73.3, 61.2, 69.9, 69.5, 68.9, 72.5, 61.3, 64.3, 68.7]
