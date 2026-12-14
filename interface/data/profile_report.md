# LocalAI Inference Diagnostic Profile (2026-12-14T20:33:55.901238+00:00)

## Automated Findings
- Review the A/B table, WDDM Shared GPU Memory, GPU clocks, and `server.log` metrics below.

## 1. System & GPU Snapshot
- OS: `Windows-11-10.0.26300-SP0` | Logical CPUs: `16` | Git HEAD: `a46f01d` (dirty=False)
- CPU: `Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz` (8C/16T) | RAM: free 21867 / 32684 MiB
- GPU 0: `NVIDIA GeForce GTX 1070 Ti` | Driver `582.78` | P-state `P8` | VRAM `1097/8192` MiB (`6964` free) | Clocks `139/405` MHz (max `1923/4004`) | PCIe Gen`3`x`16` | Power `15.75/180.0` W | Temp `31` C | Throttle `0x0000000000000001`
- Windows RAM/Pagefile: free `21804/32684` MiB | pagefile used `4495/10240` MiB
- Top GPU processes (WDDM): pid=9116(ded=226.5M,shr=1.5M), pid=13260(ded=9.7M,shr=0.2M), pid=11524(ded=12.8M,shr=0.3M), pid=18500(ded=317.4M,shr=0.6M), pid=15100(ded=97.5M,shr=0M), pid=2044(ded=1004.3M,shr=2.8M)

## 2. Binaries & GGUF Layout
- `llama_server`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama-server.exe` (0.01 MiB, mtime `2026-12-14T20:33:52.954364+00:00`, sha `feeac695ad0b3d11`)
- `llama_dll`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\llama.dll` (3.54 MiB, mtime `2026-12-14T20:33:49.907105+00:00`, sha `cc61a210a228acd5`)
- `ggml_cuda`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cuda.dll` (45.39 MiB, mtime `2026-12-14T20:33:49.298162+00:00`, sha `1fec6b9e00d6459c`)
- `ggml_cpu`: `D:\C++\LocalAI\localai\llama.cpp\build-cuda-inkling2\bin\ggml-cpu.dll` (1.1 MiB, mtime `2026-12-14T20:32:07.110579+00:00`, sha `2640cda7cfa5b016`)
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
| `A78_75tps_48L_fastwarm_shortlist4k_k2` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=3221226505 |
| `A79_75tps_48L_fastwarm_shortlist4k_skip_p0_k1_q4kv` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=3221226505 |
| `A80_75tps_36L_loop2_fastwarm_shortlist4k_k2_q4kv` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=3221226505 |
| `A81_75tps_36L_loop2_fastwarm_shortlist4k_k1_q4kv` | None/None | 0 (0/0/0) | n/a | n/a | err | err | n/a | n/a | 0/0 | server start failed: exited early code=3221226505 |

### A/B Per-Token Latencies & Log Details
- **`A78_75tps_48L_fastwarm_shortlist4k_k2`** (CALIBRATED 48L k=2: FULL 48L + FAST_WARM_ROUTE (14->2 kernels/L) + Shortlist(4096) + half-PRMT NVFP4 (~46-52 t/s cal.)): load=40.18s | ITLs=[]
- **`A79_75tps_48L_fastwarm_shortlist4k_skip_p0_k1_q4kv`** (CALIBRATED 48L MAX: FULL 48L + Q4_0 KV + 3328 MiB + FAST_WARM_ROUTE + Shortlist(4096) + Skip-P0-MoE + k=1 (~54-62 t/s cal.)): load=29.01s | ITLs=[]
- **`A80_75tps_36L_loop2_fastwarm_shortlist4k_k2_q4kv`** (CALIBRATED 36L (2x) k=2: n_passes=2 + Q4_0 KV + 3328 MiB (~48 exp/L) + FAST_WARM_ROUTE + Shortlist(4096) (~64-72 t/s cal.)): load=28.13s | ITLs=[]
- **`A81_75tps_36L_loop2_fastwarm_shortlist4k_k1_q4kv`** (CALIBRATED 75tps TARGET (36L 2x): n_passes=2 + Q4_0 KV + 3328 MiB + FAST_WARM_ROUTE + Shortlist(4096) + k=1 (~70-78 t/s cal.)): load=29.49s | ITLs=[]
