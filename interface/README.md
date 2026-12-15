# LocalAI Interface

Fast localhost chat UI for GGUF models via `llama.cpp` `llama-server`.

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

## TwIL on GP104

Selecting `TwIL-8B-Q4_K_M-balanced.gguf` uses the configured CUDA llama-server
with the TwIL single-slot profile. Use the repository-patched build with CUDA
graphs compiled in for SM 6.1. **Rebuild the CUDA server** from a clean checkout
at the revision in [BASE.txt](../patches/BASE.txt) with the updated patch.
An older binary ignores `GGML_CUDA_TWIL_MMVQ` and runs the stock kernel.
Look for `TwIL: paired MMVQ active` in `interface/data/server.log` after
the first decode; the launcher profile alone does not confirm kernel use.
For an existing CUDA build directory after updating the source:

```sh
cmake --build llama.cpp/build-cuda-inkling2 --config Release --target llama-server
```

The paired-row kernel targets dense, single-token Q4_K, Q5_K and Q6_K
matrix-vector products on SM 6.1. It uses the existing dot products and
two-warp reduction order. Prefill and unsupported shapes use the normal
backend. The profile opts into Pascal graph replay and
requires all layers on CUDA0. It starts a fresh process rather than adopting
an unverified server. If weights, KV and scratch space do not fit, free VRAM
or reduce context size. The profile preserves explicit K/V cache types and
reasoning format, but ignores other extra arguments, including draft models
and placement overrides. It does not requantize the GGUF.

Capture a reference against the original server with TwIL loaded (append
the port to any command if not 8081):

```sh
node scripts/benchmark_twil.js baseline twil-baseline.json
```

With the rebuilt server configured and TwIL selected in the picker, close
the interface and stop llama-server. Run the tuner on the GP104:

```sh
node scripts/benchmark_twil.js tune twil-baseline.json
```

It launches one server at a time using the picker profile. Mode 0 uses the
stock matvec, 1 pairs rows, 2 also reads each aligned Q4_K header in a single
vector load, and 3 applies the packed kernel only to Q4_K. The packed load
changes how existing scale bits are read, not their values. Modes 1-3 require
the server's kernel marker. The tuner rejects token mismatches and repeats
qualifying candidates in descending speed order. It saves `twil_mmvq` in
settings only when a mode clears 50 tok/s on both runs. Otherwise it exits
with an error and leaves the selection unchanged.

Reopen the interface, select TwIL and confirm the result:

```sh
node scripts/benchmark_twil.js check twil-baseline.json
```

Use the same model, context, cache precision and hardware for both runs.
The check requires identical greedy token IDs on three 256-token samples
and median single-stream decode of at least 50 tok/s, excluding prefill.
This is a regression check, not proof of identical output for all prompts.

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
