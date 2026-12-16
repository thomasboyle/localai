# LocalAI Interface

Fast localhost chat UI for GGUF models via `llama.cpp` `llama-server` using the **Vulkan** backend.

## Start

```bat
D:\C++\LocalAI\interface\start.cmd
```

Or: `npm start` / `node server/index.js`

Bookmark: **http://127.0.0.1:3847/**

## Autostart (optional)

```powershell
powershell -File D:\C++\LocalAI\interface\scripts\install-autostart.ps1
powershell -File D:\C++\LocalAI\interface\scripts\uninstall-autostart.ps1
```

## Vulkan Inference (`llama.cpp`)

LocalAI runs stock upstream `llama.cpp` `llama-server` with the **Vulkan** backend
(`ggml-vulkan`), treating all GGUF models uniformly with no model-specific patches or
custom CUDA kernels.

Build `llama-server` from a clean `llama.cpp` checkout (requires the LunarG Vulkan SDK
with `glslc` on `PATH` / `VULKAN_SDK`):

```sh
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build-vulkan -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build-vulkan --config Release --target llama-server
```

On Windows, prefer **LLVM/Clang (`clang-cl` + Ninja)** over MSVC for substantially faster
AVX2/FMA CPU fallback kernels on partially-offloaded MoE models (especially `NVFP4`/quantized
experts), and so the binary lands directly in `llama.cpp/build-vulkan/bin/llama-server.exe`:

```powershell
cmake -S llama.cpp -B llama.cpp/build-vulkan -G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build-vulkan --target llama-server
```

If you build with Visual Studio multi-config generators instead, set **Customize > llama-server path**
to `llama.cpp\build-vulkan\bin\Release\llama-server.exe`.

- **Device selection**: LocalAI launches `llama-server` with `--device Vulkan0` by default
  (configurable via **Customize > Vulkan device**; set to `auto` to let `llama-server` choose,
  or `Vulkan1`, `none`, etc.). Run `llama-server --list-devices` to inspect available Vulkan GPUs.
- **Auto offload**: With **GPU offload** set to `auto`, LocalAI passes `-ngl auto -fit on -fitt 256 -ub 512`
  so `llama-server` maximizes GPU weight placement without splitting prompts across CPU-offloaded MoE
  layers, and automatically adds `--load-mode none --no-op-offload` for MoE models.
- **Looped MoE core-first placement**: For any looped MoE GGUF (`loop.count > 1`) whose weights exceed
  free VRAM, LocalAI reads the GGUF header and tensor layout to pin 1× outer routed experts (and untied
  `token_embd.weight` when it frees room for an extra core layer) to `CPU` via `-ot`, packing contiguous
  looped-core (`loop.count`×) expert layers into VRAM first.
- **KV cache type**: Defaults to matched `-ctk f16 -ctv f16` (fastest decode on Vulkan FlashAttention when
  the model fits in VRAM). Switch **Customize > KV cache type** to `Q8_0` (`-ctk q8_0 -ctv q8_0`) when a
  model is tight on VRAM and halving KV unlocks an extra GPU layer/expert; the model picker's VRAM fit
  estimate uses the same effective KV type.
- **Speculative decoding**: Defaults to `Off` (`spec_decode: 'none'`) because n-gram drafting can regress
  decode on hybrid/recurrent or partially-offloaded MoE models. Enable `n-gram mod` via **Customize >
  Speculative decoding** for repetitive/copy-heavy workloads, or pass `--spec-type` in `extra_args`.
- **Migrating from an older CUDA settings file**: If `interface/data/settings.json` already
  exists from an earlier CUDA setup, update **Customize > llama-server path** to your
  `build-vulkan` binary and save.
- **Decode roofline & A/B profiler**: Run `python scripts/profile_vulkan_decode.py` (or
  `--quick` / `--full` / `--live-only`) to collect hardware/Vulkan capabilities, GGUF active
  bytes/token, live GPU clocks/utilization, controlled A/B launch variants, and context-depth
  scaling into `interface/data/vulkan_decode_profile.md` and `.json`.

## Notes

- Use the panel button beside the chat title to toggle the sidebar. On smaller screens, Escape or a tap outside closes it.
- The animated welcome screen and interface transitions follow your system's reduced-motion preference.
- **Select** enables bulk deletion. Shift-click selects a range; Escape cancels. Unsent text and attachments stay with each saved chat until the tab closes.
- If the picker says **No models found**, set **Customize > Models folder** to your GGUF folder and save to rescan.
- For MCP tools, create a `.venv` at the repository root with `python -m venv .venv`, activate it and run `python -m pip install "mcp[cli]>=1,<2" httpx jsonschema trafilatura`. The default `python` setting prefers this environment. **Customize** also accepts an explicit Python interpreter and MCP server script path. Turn MCP tools off for direct chat without Python.
- Zero npm dependencies (Node stdlib only).
- Chats persisted under `data/chats/`.
- Settings under `data/settings.json`.
- Does not kill an already-running llama-server unless you force-swap from the API.
