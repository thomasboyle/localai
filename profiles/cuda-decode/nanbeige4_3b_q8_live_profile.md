# Nanbeige4.3-3B-Q8_0 — CUDA live setup (snapshot)

Copy `nanbeige4_3b_q8_interface_settings.json` to `interface/data/settings.json` to restore this configuration (`interface/data/` is gitignored).

## Launch (gen=2, 2026-12-17)

- **Backend:** CUDA (`build-cuda-inkling2/bin/llama-server.exe`)
- **Model:** `Nanbeige4.3-3B-Q8_0.gguf`
- **Free VRAM at load:** ~6219 / 8192 MiB

```
-m <models>\Nanbeige4.3-3B-Q8_0.gguf --host 127.0.0.1 --port 8081 -c 8192 -ngl 999 -t 8 --metrics --no-ui -fa on -np 1 --reasoning on --reasoning-format deepseek --jinja --spec-type ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 6 --checkpoint-min-step 512 --cache-reuse 256 -ub 512 -ctk q8_0 -ctv q8_0 -fit off --load-mode none --poll 100 -b 2048
```

Dense full-GPU placement (`planDenseFullGpuLaunch`) supplies `-ngl 999 -fit off --load-mode none --poll 100 -b 2048` when VRAM fits.