# LocalAI Interface

Fast localhost chat UI for GGUF models via `llama.cpp` `llama-server` using the **Vulkan** backend.

## Start

```bat
D:\C++\LocalAI\interface\start.cmd
```

Or: `npm start` / `node server/index.js`

Bookmark: **http://127.0.0.1:3847/**

## Reading a chat

For multi-step replies, **Activity** shows thinking, messages and tool calls in the
order they happened. Open a thinking step to read it, or a tool to inspect its input
and output. A result updates the original step rather than adding another call.

Collapse **Activity** to focus on the reply. On small screens, saved turns with a
reply start folded; live steps remain visible as they arrive. Use **Enter** or
**Space** on a focused row to open or close it.

## Autostart (optional)

```powershell
powershell -File D:\C++\LocalAI\interface\scripts\install-autostart.ps1
powershell -File D:\C++\LocalAI\interface\scripts\uninstall-autostart.ps1
```

## Indexed workspace search

The agent can call `grep(pattern="E-102.3", mode="index")` for a literal substring
such as an error, identifier or phrase. It returns up to eight `path:line:excerpt`
matches, with the excerpt centred on the hit even on a long line. Use `path`,
`glob_filter` (e.g. `*.py`) or `ignore_case=true` to refine it, then `read_file`
at the reported line for context. Patterns must be 3-200 characters on one line.
Ordinary `grep` still uses regex. Context lines are grouped with their hits and
do not consume the match limit.

For workspace requests the built-in harness retrieves candidate lines **before
inference**. Live chat, the CLI and delegated research use the same lookup without
requiring a tool call from the model. The model can also request a new search with
`grep(mode="ranked", pattern="warehouse retention days")`. The index scores
paths, identifiers, declarations and nearby terms, preferring implementation
over examples and test overrides unless requested. It also follows references to
constants, fields, functions and named resources. For files up to 2 MiB, a
second FTS5 index splits compound identifiers and matches related word forms
in short passages. Named-function searches also check the rest of the request
against passages throughout the function. For parseable Python, the index uses
syntax-tree ranges to retain enclosing functions across nested definitions.
For broader questions, a separate search requires matches in both the path
or enclosing symbol and the passage text, so repeated labels cannot crowd
all implementation candidates out of the initial search. The initial 4,200-character
`path:line:excerpt` budget can grow to 6,400 characters with passage evidence.
These are leads, not proof: ambiguous wording or missing vocabulary can still
produce irrelevant or incomplete evidence.

An ambiguous source classification (for example, "interface" referring to
either hardware or code) no longer automatically blocks local evidence.
Explicit no-tool requests skip the lookup. In the CLI, a match can enable
follow-up workspace reads but cannot grant write or command access.

The automatic lookup has a 180 ms wait budget to keep retrieval under 200 ms.
If it times out or fails the harness reports that on stderr and continues with
the regular tools. In live chat a default read seeks near the strongest hit when
the file will not fit in one page. Explicit `offset` or `limit` requests are
preserved. A preview does not count as a read for editing.

Startup builds an in-memory SQLite FTS5 trigram index using `rg --files` and
the workspace ignore rules. This initial build and model inference are outside
the lookup budget. No embedding service or on-disk cache is needed.
Each process reuses the index, checking the inventory after harness writes
and on the first search after two seconds. Only changed files are reindexed.
External edits can take up to two seconds to become searchable; cached hits are
checked before use. Use regular `grep` for a live regex scan.

Requires `rg` and Python with SQLite FTS5 trigram support. Hidden, ignored, binary
and heavy dependency/model trees are excluded. Files over 16 MiB are skipped.
Ranked search covers up to 64 MiB and 50,000 files. In larger workspaces use
`mode="index"` with a narrower `path`.

### Optional local semantic search

From the repository root, with the harness Python environment activated:

```sh
python -m pip install 'numpy>=1.26,<3' 'onnxruntime>=1.20,<2' 'tokenizers>=0.20,<0.24'
python mcp/rerank.py --install
```

This downloads and verifies pinned Apache-2.0 ONNX weights and tokenizers for
[MiniLM](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2)
and [TinyBERT](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L-2-v2)
in the ignored `models/workspace-reranker/` directory. Restart the harness.
Runtime inference is CPU-only and offline; neither source nor requests are
sent to a model service for retrieval. Removing the directory disables it.

Startup takes longer to encode up to 8,192 source passages in memory. The
retriever combines semantic neighbours with word matches, reranks the combined
passages and includes nearby lines in a budget of up to 8,192 characters.
Larger indexes use word matches plus reranking without the vector index.
Without these optional assets the built-in lexical search remains available.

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
  (or `-ngl 999 -fit off` directly whenever the model fits in free VRAM, skipping `-fit` probing), defaults to
  fast memory-mapped loading (`--load-mode mmap` + `--no-warmup`, configurable via `load_mode` / `skip_warmup`),
  and adds `--no-op-offload` for partially-offloaded MoE models.
- **Looped MoE core-first placement**: For a partially looped MoE GGUF whose weights exceed free VRAM,
  LocalAI uses `-ot` to keep contiguous, repeatedly used expert banks on GPU first. The default hybrid
  launch favors prefill (`-ub 2048 --op-offload`) and keeps the input embedding on GPU unless no core
  bank would fit.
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

### Inkling 2 Mini Q4: experimental decode residency

With the UI server unloaded, run from the repository root on the CUDA machine (Node and `nvidia-smi`
required). Use auto GPU layers, one slot, Flash Attention, F16 K/V, no draft or projector, and no
manual placement, micro-batch or MoE cache overrides. Use your actual CUDA build path, or omit
`--server` if `llama_server_path` already points to it.

```powershell
$server = "llama.cpp/build-cuda-gp104/bin/llama-server.exe"
python scripts/profile_vulkan_decode.py --server $server --inkling-residency --model models/Inkling-2-Mini-UD-Q4_K_M.gguf --tokens 512
```

Despite its historical filename, the profiler supports CUDA and Vulkan. CUDA runs omit `Vulkan0`,
use the same Pascal graph and Windows spin settings across launches, and must log CUDA model buffers.
The CUDA candidate budgets for the graph pool and leaves at least 400 MiB free for Windows.

This compares the normal launch against `-ub 256 --no-op-offload`. The candidate keeps the untied
input embedding on CPU for row lookups and the output head on GPU. After filling whole loop banks,
it fits either gate/up together or down from one additional bank, including its scales. It changes
neither weights, routing, context length nor cache precision. Prefill can slow down, and the split
adds an activation transfer. Different CPU/GPU rounding can change generated text.

The command does not change settings. It exits nonzero unless both greedy prose and code probes
produce matching visible text and reasoning, both decode faster, effective context matches, and GPU
model allocation increases. If only reasoning was generated, increase `--tokens`. Repeat on an idle
card and check representative workloads before setting `"inkling_decode_residency": true` in
`interface/data/settings.json` and reloading. The checks cover the probes, not all prompts. Leave
the setting off (default) if results diverge or speed gains do not repeat.

#### CUDA: measuring decode per GiB with a demand-loaded expert cache

Use a recent CUDA build with `--moe-cache-mib`, `--moe-cache-cpu-share` and support for sharing
physical expert banks across Inkling's loop passes. On an idle single-GPU machine, run:

```powershell
python scripts/profile_vulkan_decode.py --server $server --model models/Inkling-2-Mini-UD-Q4_K_M.gguf --inkling-expert-cache-mib 512 1280 2560 --tokens 512
```

This runs normal and static residency baselines once, then tests each budget without writing settings.
The candidate keeps all 24 complete expert banks in host RAM. CUDA caches individual experts, not
whole banks. Once full, the CPU handles a requested 75% of misses to limit PCIe transfers. The
target, router, context and F16 KV stay unchanged. Cache misses can still make decoding slower.
Use 8 decode threads on the i9-9900K to leave CPU time for CUDA. A matching `--draft-model`
(below) adds verified DSpark blocks to the cache candidates only.

The profiler compares server decode tok/s per GiB against static residency. Memory is the larger of
logged GPU allocations (including the dedicated cache) and the peak sampled board usage during either
probe minus usage immediately before each launch. This is an estimate, not process accounting. Close
other GPU apps. Borrowed compute slots do not count twice. The JSON includes cache groups, graph
support, and hit/upload counters when logged. Builds may not emit counters on Windows shutdown.

Candidates must cover all 24 banks, match both greedy probes and sustain at least 12.9 tok/s and
both baselines' speeds. The report ranks qualifying sizes by the smaller of the two efficiency
gains; exit status is nonzero unless one reaches 10x on **both**. A partial gain is not a pass.
Before using a qualifying size, repeat on representative prompts to check speed and quality.
Set `"inkling_decode_residency": true` and `"inkling_expert_cache_mib": 1280` (replace with your
tested size) in `interface/data/settings.json` and reload. Use `0` to return to static residency.

#### Testing a further 2x with DSpark

This optional experiment requires a matching Inkling 2 Mini DSpark GGUF and a recent CUDA
`llama-server` with DSpark support. The target GGUF alone is enough for the residency test above,
not this one. Substitute your filenames:

```powershell
$server = "llama.cpp/build-cuda-gp104/bin/llama-server.exe"
$target = "models/Inkling-2-Mini-UD-Q4_K_M.gguf"
$draft = "models/dspark-Inkling-2-Mini-Q8_0.gguf"
$compact = "models/dspark-Inkling-2-Mini-shortlist32k.gguf"
python scripts/build_dflash2_shortlist.py --target $target --draft $draft --output $compact --vocab-size 32768 --quant copy
python scripts/profile_vulkan_decode.py --server $server --inkling-residency --model $target --draft-model $compact --tokens 512
```

The optional conversion copies matching rows from the draft output head (or the shared target head),
Markov W2 and its optional bias. W1 still accepts every target token. If the draft already contains
a `d2t` map, skip conversion and pass it directly. A shortlist reduces draft work but can lower
acceptance; a headless draft also needs space for its new head. Compare the original draft too.

This runs **three** launches: normal, residency alone, and residency with up to three greedy proposals
verified together by the full target. It reserves draft memory before packing experts. Success requires
identical greedy output and effective context across all three, recorded draft acceptances, and at least
**2x server-reported decode tok/s on both probes against both baselines**. This is a threshold, not a
predicted speedup. Neither the conversion nor the profiler activates a draft in the UI. Only after
validation, set `inkling_decode_residency` to `true`, `draft_model` to the verified absolute path,
`spec_decode` to `"draft-dspark"`, and `spec_ctx_reserve` to `0`. Reload and check near-full context
before relying on the zero reserve. To revert, clear `draft_model`, set `spec_decode` to `"none"`
and restore `spec_ctx_reserve` to `null`.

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
