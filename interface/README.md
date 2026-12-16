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
cmake -S llama.cpp -B llama.cpp/build-vulkan -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build-vulkan --config Release --target llama-server
```

On Windows with Visual Studio multi-config generators, either pass `-G Ninja` so the binary
lands in `llama.cpp/build-vulkan/bin/llama-server.exe` (the default **llama-server path**),
or set **Customize > llama-server path** to `llama.cpp\build-vulkan\bin\Release\llama-server.exe`.

- **Device selection**: LocalAI launches `llama-server` with `--device Vulkan0` by default
  (configurable via **Customize > Vulkan device**; set to `auto` to let `llama-server` choose,
  or `Vulkan1`, `none`, etc.). Run `llama-server --list-devices` to inspect available Vulkan GPUs.
- **Auto offload**: With **GPU offload** set to `auto`, LocalAI passes `-ngl auto -fit on -fitt 512 -ub 256`
  so `llama-server` trims Vulkan compute scratch VRAM and keeps a safer Windows WDDM headroom margin while
  fitting dense layers and MoE experts into available Vulkan VRAM.
- **KV cache type**: Defaults to matched `-ctk f16 -ctv f16` (fastest decode on Vulkan FlashAttention when
  the model fits in VRAM). Switch **Customize > KV cache type** to `Q8_0` (`-ctk q8_0 -ctv q8_0`) when a
  model is tight on VRAM or spilling layers/experts to CPU; the model picker's VRAM fit estimate uses the
  same effective KV type.
- **Speculative decoding**: Defaults to `--spec-type ngram-mod` (zero-VRAM, lossless n-gram drafting for
  faster code/tool-call/edit decode). Configurable via **Customize > Speculative decoding** (`Off` disables
  it, or pass an explicit `--spec-type` in `extra_args` to override).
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
