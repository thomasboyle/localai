"""Drive the live harness on the paste-twice request. Exit 0 if it edits in < 10 tools."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Queue

ROOT = Path(r"D:\C++\LocalAI")
AGENT = ROOT / "mcp" / "agent.py"
PROMPT = "When I attach a pasted image to the chat it pastes twice, please fix"
MAX_TOOLS = 9
TURN_TIMEOUT = 420


class LiveClient:
    def __init__(self, max_steps: int = 12, ctx: int = 16384) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(AGENT), "--bridge", "--live"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(AGENT.parent),
            text=True,
            bufsize=1,
        )
        self.events: Queue = Queue()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()
        self._send({
            "op": "init",
            "url": "http://127.0.0.1:8081/v1",
            "workdir": str(ROOT),
            "ctx": ctx,
            "mode": "yolo",
            "max_steps": max_steps,
            "no_think": False,
            "always_allow": ["run_command", "write_file", "edit_file"],
        })
        self._wait("ready", 90)

    def _read(self) -> None:
        assert self.proc.stdout
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self.events.put(json.loads(line))
            except json.JSONDecodeError:
                self.events.put({"type": "parse_error", "raw": line[:200]})

    def _read_err(self) -> None:
        assert self.proc.stderr
        for line in self.proc.stderr:
            self.events.put({"type": "stderr", "line": line.rstrip()[:400]})

    def _send(self, obj: dict) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _wait(self, typ: str, timeout: float) -> dict:
        t0 = time.time()
        got = []
        while time.time() - t0 < timeout:
            try:
                ev = self.events.get(timeout=1)
            except Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"agent exited {self.proc.returncode}; last={got[-5:]}")
                continue
            got.append(ev)
            if ev.get("type") == typ:
                return ev
        raise TimeoutError(f"wait {typ}; last={got[-8:]}")

    def turn(self, text: str, timeout: float = TURN_TIMEOUT) -> list[dict]:
        self._send({"op": "turn", "id": "sim1", "text": text})
        t0 = time.time()
        collected: list[dict] = []
        while time.time() - t0 < timeout:
            try:
                ev = self.events.get(timeout=1)
            except Empty:
                if self.proc.poll() is not None:
                    break
                continue
            collected.append(ev)
            print(f"  {ev.get('type')} {ev.get('name') or ''} {str(ev.get('status') or ev.get('content') or '')[:80]}",
                  flush=True)
            if ev.get("type") in ("done", "error") and (not ev.get("turn_id") or ev.get("turn_id") == "sim1"):
                if ev.get("type") == "error" and ev.get("turn_id") != "sim1":
                    continue
                break
        return collected

    def close(self) -> None:
        try:
            self._send({"op": "shutdown"})
        except OSError:
            pass
        try:
            self.proc.kill()
        except OSError:
            pass


def summarize(events: list[dict]) -> dict:
    seen: dict[str, dict] = {}
    order: list[str] = []
    for ev in events:
        if ev.get("type") != "tool_call":
            continue
        cid = ev.get("id") or f"anon{len(order)}"
        if cid not in seen:
            order.append(cid)
            seen[cid] = {"id": cid, "name": ev.get("name"), "args": ev.get("args")}
        elif ev.get("status") == "running":
            seen[cid]["name"] = ev.get("name")
            seen[cid]["args"] = ev.get("args")
    tools = [seen[i] for i in order]
    edits = [t for t in tools if t["name"] in ("edit_file", "write_file")]
    done = next((e for e in events if e.get("type") == "done"), {})
    return {
        "n_tools": len(tools),
        "tools": [{"name": t["name"], "args": t.get("args")} for t in tools],
        "edits": edits,
        "content": (done.get("content") or "")[:400],
        "steps": (done.get("stats") or {}).get("steps"),
    }


def main() -> int:
    print("starting live paste sim", flush=True)
    c = LiveClient()
    try:
        events = c.turn(PROMPT)
    finally:
        c.close()
    s = summarize(events)
    print(json.dumps({k: s[k] for k in ("n_tools", "tools", "steps", "content")}, indent=2, default=str)[:4000])
    done = next((e for e in events if e.get("type") == "done"), None)
    ok = (s["n_tools"] < 10 and bool(s["edits"]) and done is not None
          and s["steps"] is not None and not str(s["content"]).startswith("Step limit"))
    print("PASS" if ok else "FAIL", f"tools={s['n_tools']} edits={len(s['edits'])} done={bool(done)} steps={s['steps']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
