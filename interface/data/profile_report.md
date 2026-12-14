# LocalAI Inference Diagnostic Profile (2026-12-14T13:47:54.694437+00:00)

## Automated Findings
- Review the A/B table, WDDM Shared GPU Memory, GPU clocks, and `server.log` metrics below.

## 1. System & GPU Snapshot
- OS: `Windows-11-10.0.26300-SP0` | Logical CPUs: `16` | Git HEAD: `76399d9` (dirty=False)
- CPU: `Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz` (8C/16T) | RAM: free 18038 / 32684 MiB
- GPU 0: `NVIDIA GeForce GTX 1070 Ti` | Driver `582.78` | P-state `P8` | VRAM `2054/8192` MiB (`6007` free) | Clocks `607/405` MHz (max `1923/4004`) | PCIe Gen`3`x`16` | Power `16.85/180.0` W | Temp `27` C | Throttle `0x0000000000000001`
- Windows RAM/Pagefile: free `18011/32684` MiB | pagefile used `1171/10240` MiB
- Top GPU processes (WDDM): pid=9116(ded=626.6M,shr=1.3M), pid=2044(ded=1289.9M,shr=2.6M), pid=12744(ded=100.3M,shr=0.2M), pid=13260(ded=33.2M,shr=0.2M), pid=3116(ded=14.5M,shr=0M), pid=3112(ded=415.3M,shr=0.6M)

## 2. Binaries & GGUF Layout
- `llama_server`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama-server.exe` (0.01 MiB, mtime `2026-12-12T14:17:16.086900+00:00`, sha `cc6f85d18617fe6d`)
- `llama_dll`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama.dll` (3.41 MiB, mtime `2026-12-13T16:12:34.754352+00:00`, sha `a264ee4b883279c9`)
- `ggml_cuda`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cuda.dll` (39.08 MiB, mtime `2026-12-13T16:12:34.090634+00:00`, sha `4a9c593c4efa66db`)
- `ggml_cpu`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cpu.dll` (1.08 MiB, mtime `2026-12-13T16:10:44.233779+00:00`, sha `6c9e9ff5430be872`)
- `repo_inkling2_cu`: `D:\C++\LocalAI\localai\kernels\inkling2.cu` (0.09 MiB, mtime `2026-12-12T15:09:31.125067+00:00`, sha `bc6ec69e113a221a`)
- `llama_inkling2_cu`: `D:\C++\LocalAI\localai\llama.cpp\ggml\src\ggml-cuda\inkling2.cu` (0.09 MiB, mtime `2026-12-13T16:04:13.083196+00:00`, sha `bc6ec69e113a221a`)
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
| `A10_moe_cache_2048_c80` | None/None | 0 (0/0/0) | n/a | 14% / 1936 | 69.9 | 11.64 | 8172 | 83.8/110.3 | 0/0 |  |
| `A11_moe_cache_2048_c50` | None/None | 0 (0/0/0) | 4162 / 14738 | 12% / 1936 | 67.6 | 10.05 | 8438 | 97.7/137.7 | 0/0 |  |
| `A12_moe_cache_2048_c80_ngram` | None/None | 0 (0/0/0) | 4162 / 14738 | 13% / 1936 | 68.7 | 11.60 | 8311 | 83.4/108.4 | 0/0 |  |
| `A13_hybrid_core4_cache1024` | None/None | 0 (0/0/0) | n/a | 13% / 1936 | 87.0 | 12.61 | 6569 | 77.7/105.5 | 0/0 |  |
| `A14_core4_ngram_mod` | None/None | 0 (0/0/0) | 4302 / 12550 | 13% / 1936 | 86.0 | 12.67 | 6645 | 76.6/103.5 | 0/0 |  |
| `A15_moe_cache_2560_c0` | None/None | 0 (0/0/0) | 4670 / 14738 | 13% / 1936 | 67.8 | 10.50 | 8420 | 94.2/116.0 | 0/0 |  |

### A/B Per-Token Latencies & Log Details
- **`A10_moe_cache_2048_c80`** (Dynamic 2048 MiB GPU MoE cache (cpu_share=0.80) + F16 KV + --no-op-offload + graphs OFF): load=16.47s | ITLs=[110.3, 88.3, 82.1, 80.2, 84.9, 91.8, 88.1, 80.6, 85.2, 82.7, 82.1, 83.8, 83.5, 79.0, 85.6]
- **`A11_moe_cache_2048_c50`** (Dynamic 2048 MiB GPU MoE cache (cpu_share=0.50) + F16 KV + --no-op-offload + graphs OFF): load=15.58s | ITLs=[137.7, 110.4, 89.8, 92.4, 107.3, 104.0, 98.0, 99.0, 94.0, 89.5, 101.4, 92.8, 94.2, 83.8, 97.7]
- **`A12_moe_cache_2048_c80_ngram`** (Dynamic 2048 MiB MoE cache (cpu_share=0.80) + ngram-mod + F16 KV + --no-op-offload + graphs OFF): load=15.17s | ITLs=[108.4, 89.5, 82.7, 80.3, 88.9, 83.4, 83.1, 83.2, 90.1, 86.5, 83.1, 80.7, 84.4, 82.5, 86.4]
- **`A13_hybrid_core4_cache1024`** (Hybrid: static 4 core GPU layers + 1024 MiB MoE cache (cpu_share=0.80) + F16 KV + --no-op-offload): load=14.33s | ITLs=[105.5, 83.1, 77.7, 79.2, 86.6, 78.5, 74.6, 72.8, 81.3, 76.5, 74.5, 70.5, 79.9, 71.3, 77.7]
- **`A14_core4_ngram_mod`** (Static 4 core GPU layers + ngram-mod spec decode + F16 KV + --no-op-offload + graphs OFF): load=14.34s | ITLs=[103.5, 75.9, 80.8, 79.7, 79.4, 74.9, 74.8, 78.3, 77.0, 79.4, 76.2, 76.2, 75.9, 76.6, 75.6]
- **`A15_moe_cache_2560_c0`** (Dynamic 2560 MiB GPU MoE cache (cpu_share=0.0, pure GPU hits/uploads) + F16 KV + --no-op-offload): load=16.35s | ITLs=[116.0, 94.2, 76.5, 82.8, 104.7, 95.5, 93.1, 89.3, 99.7, 89.0, 93.5, 101.0, 103.8, 92.3, 96.6]
