# LocalAI Inference Diagnostic Profile (2026-12-14T13:37:04.879465+00:00)

## Automated Findings
- Review the A/B table, WDDM Shared GPU Memory, GPU clocks, and `server.log` metrics below.

## 1. System & GPU Snapshot
- OS: `Windows-11-10.0.26300-SP0` | Logical CPUs: `16` | Git HEAD: `e5fbecc` (dirty=False)
- CPU: `Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz` (8C/16T) | RAM: free 16835 / 32684 MiB
- GPU 0: `NVIDIA GeForce GTX 1070 Ti` | Driver `582.78` | P-state `P8` | VRAM `2235/8192` MiB (`5826` free) | Clocks `607/405` MHz (max `1923/4004`) | PCIe Gen`3`x`16` | Power `16.91/180.0` W | Temp `28` C | Throttle `0x0000000000000001`
- Windows RAM/Pagefile: free `16697/32684` MiB | pagefile used `354/10240` MiB
- Top GPU processes (WDDM): pid=9116(ded=498.7M,shr=1.7M), pid=2044(ded=1215.5M,shr=3.8M), pid=12744(ded=142.1M,shr=14.2M), pid=13260(ded=33.2M,shr=0.2M), pid=3116(ded=14.5M,shr=0M), pid=3112(ded=400.6M,shr=3.9M)

## 2. Binaries & GGUF Layout
- `llama_server`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama-server.exe` (0.01 MiB, mtime `2026-12-12T14:17:16.086900+00:00`, sha `cc6f85d18617fe6d`)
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
| `A8_new_ui_default` | None/None | 0 (0/0/0) | 4302 / 12550 | 13% / 1936 | 81.4 | 12.33 | 7008 | 80.0/102.9 | 0/0 |  |
| `A9_op_offload_f16kv` | None/None | 0 (0/0/0) | n/a | 95% / 1936 | 69.7 | 11.97 | 8187 | 80.7/110.8 | 0/0 |  |
| `A10_moe_cache_2048_c80` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=1 |
| `A11_moe_cache_2048_c50` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=1 |
| `A12_moe_cache_2048_c80_ngram` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=1 |

### A/B Per-Token Latencies & Log Details
- **`A8_new_ui_default`** (Static 4 core GPU layers, F16 KV, Pascal CUDA graphs OFF, --no-op-offload): load=17.96s | ITLs=[102.9, 80.1, 76.5, 81.4, 79.5, 81.5, 82.2, 73.6, 80.8, 80.0, 79.1, 78.6, 79.4, 79.1, 81.8]
- **`A9_op_offload_f16kv`** (Static 4 core GPU layers, F16 KV, graphs OFF, WITH --op-offload (GPU prefill)): load=16.39s | ITLs=[110.8, 76.0, 80.7, 81.5, 89.6, 75.9, 75.9, 78.7, 80.1, 82.1, 78.0, 84.9, 79.7, 83.2, 96.2]
- **`A10_moe_cache_2048_c80`** (Dynamic 2048 MiB GPU MoE cache (cpu_share=0.80) + F16 KV + --op-offload + graphs OFF): load=18.86s | ITLs=[]
- **`A11_moe_cache_2048_c50`** (Dynamic 2048 MiB GPU MoE cache (cpu_share=0.50) + F16 KV + --op-offload + graphs OFF): load=18.4s | ITLs=[]
- **`A12_moe_cache_2048_c80_ngram`** (Dynamic 2048 MiB MoE cache (cpu_share=0.80) + ngram-mod spec decode + F16 KV + graphs OFF): load=19.17s | ITLs=[]
