"""Drop-In OpenAI-Compatible Local HTTP/SSE Server for NEXUS Neural Engine (Phase 3).

Works identically on Apple M4 Pro and Windows GP104 with zero third-party web framework deps.
Plugs directly into LocalAI's UI or any OpenAI-compatible client:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions  (JSON & stream=true SSE, attaches `nexus_meta`)
  - GET  /v1/nexus/status      (compiled memory, Micro-LoRAs, GP104 VRAM plan)
  - POST /v1/nexus/consolidate (hot-cluster rank-8 Micro-LoRA consolidation)
  - POST /v1/nexus/export-gp104 (writes 32B-aligned NXGP binary pack)
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from .gp104 import export_gp104_pack, plan_gp104_vram
from .runtime import CoreEngine


class NexusHTTPServer(ThreadingHTTPServer):
    """Thread-safe OpenAI-compatible server wrapping one CoreEngine instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], engine: CoreEngine, *, model_name: str = "nexus-core") -> None:
        self.engine = engine
        self.model_name = model_name
        self.engine_lock = threading.Lock()
        super().__init__(server_address, _NexusHandler)


def _extract_last_user_message(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                return "\n".join(parts).strip()
    return ""


class _NexusHandler(BaseHTTPRequestHandler):
    server: NexusHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # quiet by default

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(min(length, 4 * 1024 * 1024)) if length > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace") or "{}")
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/v1/health"):
            self._send_json(200, {"status": "ok", "engine": "nexus-phase3", "model": self.server.model_name})
            return
        if path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": self.server.model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "localai-nexus",
                }],
            })
            return
        if path == "/v1/nexus/status":
            with self.server.engine_lock:
                st = self.server.engine.store.storage_stats()
                st["epistemic_net_updates"] = self.server.engine.epistemic_net.updates
                st["micro_loras"] = self.server.engine.micro_loras.stats()
                st["gp104_vram_plan"] = plan_gp104_vram(dim=self.server.engine.store.encoder.dim).to_dict()
            self._send_json(200, st)
            return
        if path == "/v1/nexus/compiled":
            with self.server.engine_lock:
                store = self.server.engine.store
                facts = [f.to_dict() for f in store._facts[-60:]]
                edges = [e.to_dict() for e in store._edges[-60:]]
                macros = [m.to_dict() for m in store._macros[-30:]]
            self._send_json(200, {"facts": facts, "edges": edges, "macros": macros})
            return
        self._send_json(404, {"error": f"not found: {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        body = self._read_json()
        if body is None:
            self._send_json(400, {"error": "invalid JSON body"})
            return

        if path == "/v1/nexus/consolidate":
            rank = max(1, min(32, int(body.get("rank") or 8)))
            min_facts = max(1, int(body.get("min_facts") or 1))
            with self.server.engine_lock:
                res = self.server.engine.consolidate_hot_clusters(min_facts=min_facts, rank=rank)
            self._send_json(200, res)
            return

        if path == "/v1/nexus/export-gp104":
            out_path = Path(body.get("out_path") or (self.server.engine.store.root / "nexus_gp104.bin"))
            with self.server.engine_lock:
                res = export_gp104_pack(self.server.engine, out_path)
            self._send_json(200, res)
            return

        if path == "/v1/nexus/reset":
            with self.server.engine_lock:
                self.server.engine.store.reset_all()
                st = self.server.engine.store.storage_stats()
            self._send_json(200, {"ok": True, "status": st})
            return

        if path in ("/v1/chat/completions", "/api/v1/chat/completions"):
            query = _extract_last_user_message(body.get("messages") or [])
            if not query:
                self._send_json(400, {"error": "missing user message"})
                return
            stream = bool(body.get("stream"))
            with self.server.engine_lock:
                er = self.server.engine.ask(query)

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            meta = {
                "route": er.route,
                "intent": er.intent,
                "was_cold": er.was_cold,
                "recall_ms": er.recall_ms,
                "total_ms": er.total_ms,
                "macro_used": er.macro_used,
                "micro_lora_cluster": er.micro_lora_cluster,
                "research_files": er.research_files,
                "parallel_decode": er.parallel_decode,
            }
            comp_tokens = er.tokens_used or max(1, len(er.answer) // 4)
            prompt_tokens = max(1, len(query) // 4)

            if not stream:
                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": self.server.model_name,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": er.answer},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tokens + comp_tokens,
                    },
                    "nexus_meta": meta,
                })
                return

            # OpenAI SSE streaming response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            chunk_size = 48
            text = er.answer
            for i in range(0, max(1, len(text)), chunk_size):
                piece = text[i: i + chunk_size]
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.server.model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": piece}, "finish_reason": None}],
                }
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            final_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.server.model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "nexus_meta": meta,
            }
            self.wfile.write(("data: " + json.dumps(final_chunk) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        self._send_json(404, {"error": f"not found: {path}"})


def serve_nexus(
    engine: CoreEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8091,
    model_name: str = "nexus-core",
) -> NexusHTTPServer:
    srv = NexusHTTPServer((host, int(port)), engine, model_name=model_name)
    return srv
