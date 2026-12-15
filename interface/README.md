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
matrix-vector products on SM 6.1. For prefill (batches > 8), `GGML_CUDA_TWIL_PREFILL=1`
enables the dedicated SM 6.1 DP4A prefill engine (`128x64` / `8x8` register-tiled
Q4_K/Q5_K/Q6_K GEMMs with fused `gate+up+SwiGLU`, unified FP32-scale Q8_1 reuse
across Q/K/V, and fused Granite `SCALE+ADD` residuals). Look for
`TwIL: DP4A prefill active` in `interface/data/server.log` after the first
prefill. Unsupported shapes fall back to the normal backend. The profile forces
`-fa on`, opts into Pascal graph replay and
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

It launches one server at a time using the picker profile. Mode 9 is the
default when there is no saved mode. The tuner runs modes 9, 10, 7, 8, 2, and 0
and prints live GDDR5 clock / pin bandwidth telemetry from `nvidia-smi`.

| Mode | Single-token decode |
| --- | --- |
| 0 | Stock matvec |
| 1 | Paired rows |
| 2 | Paired rows with packed Q4_K header reads |
| 3 | Mode 2 for Q4_K only; stock Q5_K and Q6_K |
| 4 | Mode 2 with one warp per row, avoiding inter-warp synchronization |
| 5 | Mode 4 with vector Q4_K weight reads and register exchange |
| 6 | Mode 2 with the same vector reads, retaining paired rows |
| 7 | TwIL v2 streaming engine: `ld.global.cs` weight bypass + `__ldg` activations, coalesced 32-bit `Q6_K`, full `K=12800` 50-block tail, fused `QKV`, fused `gate+up+SwiGLU -> Q8_1`, fused Granite `SCALE+ADD+RMS_NORM+MUL -> Q8_1` (2 rows/warp) |
| 8 | Mode 7 with 1 row/warp for non-fused projections |
| 9 | Mode 7 + exact-parity 2-stage SVD-INT8 `Q6_K` LM-head shortlist (`337 MB -> ~26 MB`, default) |
| 10 | Mode 9 + Zero-Copy PCIe 3.0 x16 parallel row split (`~4%` interleaved over first 80% of blocks) |

Modes 7–10 cover both `K=4096` (16 blocks) and `K=12800` (50 blocks) while preserving the
exact 2-partial (`a + b`) reduction order. Neither repacks the GGUF nor changes quantization.
On Pascal GP104 under Windows, NVIDIA drivers default `"CUDA - Force P2 State"` to ON,
which downclocks GDDR5 by ~200 MHz (~13 GB/s). Disabling `"CUDA - Force P2 State"` in
NVIDIA Profile Inspector unlocks full P0 memory clocks during CUDA decode.

The table reports decode latency, estimated weight GB/s from the GGUF tensor layout,
and % of live pin bandwidth. This assumes one pass over active weights per token
(with ~310 MB saved on `output.weight` in modes 9–10), excluding the input embedding.
It is not measured DRAM traffic and excludes KV and scratch buffers.

Modes 1–10 require the server's kernel marker. The tuner rejects token mismatches and repeats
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

To verify GP104 prefill throughput (>1000 tok/s target) and greedy output
parity on uncached 512-, 1024-, and 2048-token prompts:

```sh
node scripts/benchmark_twil_prefill.js baseline twil-prefill-baseline.json
node scripts/benchmark_twil_prefill.js check twil-prefill-baseline.json
```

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
