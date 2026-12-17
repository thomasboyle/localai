# Nanbeige4.3-3B + DFlash2 — GP104 (GTX 1070 Ti) Setup

High-efficiency single-stream (`B=1`) configuration targeting GP104's physical GDDR5 bus (`256–285 GB/s`) with `<= 0.1%` quality loss.

## 1. Build CUDA `llama-server` for `sm_61` with forced `__dp4a` MMQ

```cmd
scripts\build-cuda-gp104.cmd
```

This applies `patches\nanbeige-dflash2-gp104.patch` (zero-GPU `ngram-mod` tail extension for DFlash2) and compiles `llama.cpp\build-cuda-gp104\bin\llama-server.exe` with `-DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_GRAPHS=ON`.

## 2. Download models into `models\`

1. **Target (recommended `<= 0.1%` quality delta, QAD + RL-QAT):**
   - `Nanbeige/Nanbeige4.3-3B-GGUF` → `Nanbeige4.3-3B-Q6_K.gguf` (`3.47 GiB`, trained for `-ctk q8_0 -ctv q5_1`)
   - *(Optional faster A/B)* `Nanbeige4.3-3B-Q4_K_M.gguf` (`2.60 GiB`, trained for `-ctk q5_1 -ctv q5_1`)
2. **Draft (0.000% target quality impact):**
   - `Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF` → `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (`490 MiB`)

## 3. Build the 32k shortlisted draft LM head (`5.3x` less draft-head VRAM traffic)

```cmd
python scripts\build_dflash2_shortlist.py ^
  --target models\Nanbeige4.3-3B-Q6_K.gguf ^
  --draft  models\Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf ^
  --output models\Nanbeige4.3-3B-Dflash2-Q4_K_M-shortlist32k.gguf ^
  --vocab-size 32768 --quant copy
```

## 4. Activate settings

Copy `profiles\cuda-decode\nanbeige4_3b_q6k_dflash2_gp104_settings.json` to `interface\data\settings.json` (or simply drop the models in `models\` and point `llama_server_path` to `llama.cpp\build-cuda-gp104\bin\llama-server.exe` — LocalAI auto-pairs the shortlisted draft, wires `--spec-type ngram-mod,draft-dflash2`, and injects `GGML_CUDA_ALLOW_PASCAL_GRAPHS=1`, `GGML_CUDA_WDDM_SPIN_US=2000`, and `LLAMA_SPEC_DFLASH_NGRAM_EXTEND=1`).
