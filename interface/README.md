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

## Bench

```bat
node bench\bench.mjs
npm run bench:ui
```

`bench:ui` uses local `puppeteer-core` + installed Edge **headless** (no focus/cursor). Refuses to run if `cs2.exe` is active.


## Notes

- Zero npm dependencies (Node stdlib only).
- Chats persisted under `data/chats/`.
- Settings under `data/settings.json`.
- Does not kill an already-running llama-server unless you force-swap from the API.
