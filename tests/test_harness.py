"""Characterization tests for the LocalAI Python harness (mcp.py, agent.py, live.py, levers)."""
from __future__ import annotations

import asyncio
import http.server
import importlib.util
import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_DIR = REPO_ROOT / "mcp"


def _ensure_optional_stubs() -> None:
    """Install minimal shims ONLY when optional SDKs (mcp, openai, jsonschema) are absent locally."""
    if "mcp" not in sys.modules:
        try:
            import mcp.types  # type: ignore
        except Exception:
            mcp_pkg = types.ModuleType("mcp")
            mcp_types = types.ModuleType("mcp.types")
            mcp_srv = types.ModuleType("mcp.server")
            mcp_ms = types.ModuleType("mcp.server.mcpserver")
            mcp_exc = types.ModuleType("mcp.server.mcpserver.exceptions")
            mcp_cli = types.ModuleType("mcp.client")
            mcp_stdio = types.ModuleType("mcp.client.stdio")

            class ToolError(Exception):
                pass

            class ToolAnnotations:
                def __init__(self, **kw):
                    for k, v in kw.items():
                        setattr(self, k, v)

            class FastMCP:
                def __init__(self, name):
                    self.name = name
                    self._tools = {}

                def tool(self, annotations=None):
                    def dec(fn):
                        fn._annotations = annotations
                        self._tools[fn.__name__] = fn
                        return fn
                    return dec

                def run(self):
                    pass

            class ClientSession:
                pass

            class StdioServerParameters:
                def __init__(self, **kw):
                    self.__dict__.update(kw)

            mcp_pkg.ClientSession = ClientSession
            mcp_pkg.StdioServerParameters = StdioServerParameters
            mcp_types.ToolAnnotations = ToolAnnotations
            mcp_ms.MCPServer = FastMCP
            mcp_exc.ToolError = ToolError
            mcp_stdio.stdio_client = None

            sys.modules["mcp"] = mcp_pkg
            sys.modules["mcp.types"] = mcp_types
            sys.modules["mcp.server"] = mcp_srv
            sys.modules["mcp.server.mcpserver"] = mcp_ms
            sys.modules["mcp.server.mcpserver.exceptions"] = mcp_exc
            sys.modules["mcp.client"] = mcp_cli
            sys.modules["mcp.client.stdio"] = mcp_stdio

    if "openai" not in sys.modules:
        try:
            import openai  # type: ignore
        except Exception:
            mod = types.ModuleType("openai")
            class OpenAI:
                def __init__(self, **kw):
                    pass
            mod.OpenAI = OpenAI
            sys.modules["openai"] = mod

    if "jsonschema" not in sys.modules:
        try:
            import jsonschema  # type: ignore
        except Exception:
            mod = types.ModuleType("jsonschema")
            class _Err:
                def __init__(self, path, message):
                    self.path = path
                    self.message = message

            class Draft202012Validator:
                _TYPE_MAP = {
                    "string": (str,),
                    "integer": (int,),
                    "number": (int, float),
                    "boolean": (bool,),
                    "array": (list,),
                    "object": (dict,),
                }
                def __init__(self, schema):
                    self.schema = schema

                def _check(self, schema, inst, path):
                    t = schema.get("type")
                    if t == "integer" and (isinstance(inst, bool) or not isinstance(inst, int)):
                        yield _Err(path, f"{inst!r} is not of type 'integer'")
                        return
                    if t == "number" and (isinstance(inst, bool) or not isinstance(inst, (int, float))):
                        yield _Err(path, f"{inst!r} is not of type 'number'")
                        return
                    if t in self._TYPE_MAP and t not in ("integer", "number") and not isinstance(inst, self._TYPE_MAP[t]):
                        yield _Err(path, f"{inst!r} is not of type '{t}'")
                        return
                    if "enum" in schema and inst not in schema["enum"]:
                        yield _Err(path, f"{inst!r} is not one of {schema['enum']}")
                    if isinstance(inst, dict):
                        for r in schema.get("required", ()):
                            if r not in inst:
                                yield _Err(path, f"'{r}' is a required property")
                        props = schema.get("properties") or {}
                        for k, v in inst.items():
                            if k in props:
                                yield from self._check(props[k], v, path + [k])
                    elif isinstance(inst, list) and "items" in schema:
                        for i, v in enumerate(inst):
                            yield from self._check(schema["items"], v, path + [i])

                def iter_errors(self, instance):
                    return self._check(self.schema, instance, [])

            mod.Draft202012Validator = Draft202012Validator
            sys.modules["jsonschema"] = mod


def _load_mod(name: str, path: Path, env: dict[str, str] | None = None):
    _ensure_optional_stubs()
    old = {}
    if env:
        for k, v in env.items():
            old[k] = os.environ.get(k)
            os.environ[k] = v
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if env:
            for k, prev in old.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev


@pytest.fixture
def ws_env(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")
    (tmp_path / "app" / "util.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / "app" / "big.txt").write_text("\n".join(f"line {i} payload_data_here" for i in range(1, 140)), encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "ignored.py").write_text("IGNORED = True\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    return tmp_path


def test_mcp_tools_characterization(ws_env):
    m = _load_mod("test_mcp_mod", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    # glob skips ignored dirs and normalizes trailing slash
    g_py = m.glob("**/*.py")
    assert "app/main.py" in g_py
    assert "app/util.py" in g_py
    assert "node_modules" not in g_py
    assert "app/" in m.glob("app/", type="dir")
    assert "app/main.py" not in m.glob("app/*", type="dir")

    # list_dir sorts by size and supports recursive + pattern
    ld = m.list_dir(str(ws_env / "app"), sort="size")
    assert "big.txt" in ld.splitlines()[1]
    ld_rec = m.list_dir(str(ws_env), pattern="*.py", recursive=True)
    assert "app/main.py" in ld_rec

    # read_file -> edit_file -> write_file + lint + .agent protection
    rf = m.read_file("app/main.py")
    assert "1\tdef greet(name):" in rf
    res = m.edit_file("app/main.py", "hi {name}", "hello {name}")
    assert "Edited app/main.py" in res
    assert "hello {name}" in (ws_env / "app" / "main.py").read_text(encoding="utf-8")

    # syntax lint warning on broken python
    bad = m.write_file("app/broken.py", "def bad(:\n    pass\n")
    assert "WARNING: Python syntax error" in bad

    # .agent folder is protected
    with pytest.raises(Exception, match="managed by the harness"):
        m.write_file(".agent/secret.txt", "nope")

    # grep works
    gr = m.grep("hello", path="app")
    assert "app/main.py:2:" in gr

    # run_command exit code + unix flag warning
    rc = m.run_command("echo ok")
    assert "[exit code 0]" in rc
    assert "WARNING" in m._unix_flag_warning("mkdir -p foo/bar")


def test_file_paging_preserves_line_boundaries_and_freshness(ws_env):
    m = _load_mod("paging_mcp", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    path = ws_env / "page.txt"
    path.write_bytes(b"first\r\n\rsecond\x0bthird\n" + b"x\n" * 50000 + b"last")
    assert m.read_file("page.txt", 2, 3) == (
        "2\t\n3\tsecond\n4\tthird\n[lines 2-4 of 50005. Use offset=5 to continue.]"
    )
    assert m.read_file("page.txt", 50005) == "50005\tlast\n[lines 50005-50005 of 50005.]"
    path.write_bytes(b"x\n" * 50000 + b"end\n")
    assert m.read_file("page.txt", 2, 1) == "2\tx\n[lines 2-2 of 50001. Use offset=3 to continue.]"
    assert m.read_file("page.txt", 50000) == "50000\tx\n50001\tend\n[lines 50000-50001 of 50001.]"
    assert m.read_file("page.txt", 50002) == "[page.txt has 50001 lines; offset 50002 is past the end]"
    stamp = path.stat().st_mtime_ns
    path.write_bytes(b"y" * 100003 + b"\n")
    os.utime(path, ns=(stamp, stamp))
    assert m.read_file("page.txt") == "1\t" + "y" * 500 + "\n[lines 1-1 of 1.]"
    assert m.read_file("page.txt", 2) == "[page.txt has 1 lines; offset 2 is past the end]"
    path.write_text("new\u2028page\n", encoding="utf-8")
    assert m.read_file("page.txt") == "1\tnew\n2\tpage\n[lines 1-2 of 2.]"


def test_registered_mcp_reads_overlap(ws_env, monkeypatch):
    m = _load_mod("threaded_mcp", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    barrier = threading.Barrier(2, timeout=2)
    original = Path.read_text

    def read(path, *args, **kwargs):
        if path.parent == ws_env / "app":
            barrier.wait()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)

    async def run():
        async def call(path):
            if hasattr(m.mcp, "call_tool"):
                return await m.mcp.call_tool("read_file", {"path": path})
            return await m.mcp._tools["read_file"](path=path)

        results = await asyncio.gather(call("app/main.py"), call("app/util.py"))
        assert "greet" in str(results[0])
        assert "VALUE" in str(results[1])

    asyncio.run(run())


def test_cli_parallel_reads_preserve_order_and_edit_barriers(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")

    async def run():
        cfg = a.Config(workdir=ws_env, light_context=True)
        tb = a.ToolBox()
        agent = a.Agent(cfg, a.Workspace(ws_env), None, tb, a.Permissions("yolo"), out=lambda _: None)
        trace = []
        ready = asyncio.Event()

        async def read(args):
            path = args["path"]
            if path == "first":
                await asyncio.wait_for(ready.wait(), timeout=2)
            elif path == "second":
                ready.set()
            trace.append(path)
            return path, False

        async def edit(args):
            trace.append("edit")
            await asyncio.sleep(0)
            trace.append("edited")
            return "done", False

        schema = {"type": "object", "properties": {"path": {"type": "string"}}}
        tb.add(a.Tool("read_file", "", schema, read, read_only=True))
        tb.add(a.Tool("edit_file", "", schema, edit))
        calls = [{"id": path, "function": {"name": "edit_file" if path == "edit" else "read_file",
                                         "arguments": json.dumps({"path": path})}}
                 for path in ("first", "second", "edit", "last")]
        events = []
        await agent._execute_calls(calls, set(tb.tools), a.LoopGuard(), a.TurnState(), False, events)
        assert trace == ["second", "first", "edit", "edited", "last"]
        assert [e["tool_call_id"] for e in events] == ["first", "second", "edit", "last"]
        assert [e["content"] for e in events] == ["first", "second", "done", "last"]

    asyncio.run(run())


def test_live_parallel_fetches_reserve_remaining_quota(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    async def run():
        fetched = []

        async def fetch(args):
            fetched.append(args["url"])
            await asyncio.sleep(0)
            return "page", False

        tb = a.ToolBox()
        tb.add(a.Tool("web_fetch", "", {"type": "object"}, fetch, read_only=True))
        session = live.LiveSession(a.Config(workdir=ws_env), a.Workspace(ws_env), tb,
                                   a.Permissions("ask"), on_event=lambda _: None)
        session.ledger.located = True
        session.ledger.web_fetches = session.ledger.WEB_FETCHES - 1
        results = await asyncio.gather(*(
            session._run_tool("web_fetch", json.dumps({"url": f"https://example.org/{i}"}), str(i))
            for i in range(2)
        ))
        assert fetched == ["https://example.org/0"]
        assert not results[0][1] and "limit" in results[1][0]

    asyncio.run(run())


def test_live_timeout_is_per_read(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    async def run():
        async def read(args):
            if args["path"] == "slow":
                await asyncio.Event().wait()
            return "ok", False

        tb = a.ToolBox()
        tb.add(a.Tool("read_file", "", {"type": "object"}, read, read_only=True))
        events = []
        session = live.LiveSession(a.Config(workdir=ws_env), a.Workspace(ws_env), tb,
                                   a.Permissions("ask"), on_event=events.append, tool_limit=0.05)
        slow, fast = await asyncio.wait_for(asyncio.gather(
            session._run_tool("read_file", '{"path":"slow"}', "1"),
            session._run_tool("read_file", '{"path":"fast"}', "2"),
        ), timeout=2)
        assert slow[1] and "abandoned" in slow[0]
        assert not fast[1] and "ok" in fast[0]
        assert [e["id"] for e in events if e["type"] == "stalled"] == ["1"]
        assert not session._active_tool_tasks

    asyncio.run(run())


def test_agent_helpers_characterization(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")

    # coerce_args + validate_args
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "limit": {"type": "integer"},
            "flag": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["a", "b"]},
        },
        "required": ["path"],
    }
    coerced = a.coerce_args(schema, {"path": "x.py", "limit": "10", "flag": "true", "mode": "a"})
    assert coerced == {"path": "x.py", "limit": 10, "flag": True, "mode": "a"}
    assert a.validate_args("t", schema, coerced) is None
    assert a.validate_args("t", schema, {"limit": 10}) is not None
    assert a.validate_args("t", schema, {"path": "x", "mode": "z"}) is not None
    assert a.validate_args("update_plan", a.PLAN_SCHEMA, {"steps": [{"step": "do x", "status": "in_progress"}]}) is None
    assert a.validate_args("update_plan", a.PLAN_SCHEMA, {"steps": [{"step": "do x", "status": "bad"}]}) is not None

    # ThinkSplitter
    sp = a.ThinkSplitter()
    parts = sp.push_content("<think>step 1</think>answer") + sp.flush()
    assert "".join(t for k, t in parts if k == "reasoning") == "step 1"
    assert "".join(t for k, t in parts if k == "text") == "answer"

    # classify_source
    assert a.classify_source("What is the latest model release by Anthropic?") == "web"
    assert a.classify_source("Look at my networking setup on this computer") == "live"
    assert a.classify_source("Where is parse_age defined in this repo?") == "workspace"
    assert a.classify_source("Download and extract this archive") == "act"

    # MemoryStore
    ws = a.Workspace(ws_env)
    ws.memory.save("build-tip", "how to build", "run pytest; see [[other]]", "confirmed", "ran pytest")
    assert ws.memory.load("build-tip")["status"] == "confirmed"
    assert "build-tip" in ws.memory.search("pytest")
    assert "other" in ws.memory.lint()["dangling"]["build-tip"]


def test_errfeed_characterization(ws_env):
    ef = _load_mod("test_errfeed", MCP_DIR / "levers" / "lever_errfeed.py")
    log = (
        "Traceback (most recent call last):\n"
        f'  File "{ws_env / "app" / "main.py"}", line 2, in greet\n'
        "    return f'hi {name}'\n"
        "NameError: name 'nam' is not defined\n"
    )
    det = ef.RepeatDetector()
    out1 = ef.format_tool_result("pytest", log, 1, workspace=str(ws_env), cwd=str(ws_env), detector=det)
    assert "ERRORS (1 unique)" in out1
    assert "NameError" in out1
    assert "main.py:2:" in out1
    det.note_edit()
    out2 = ef.format_tool_result("pytest", log, 1, workspace=str(ws_env), cwd=str(ws_env), detector=det)
    assert "REPEATED ERROR" in out2


def test_live_session_end_to_end(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    mcp_mod = _load_mod("test_mcp_live", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env), "AGENT_READ_CHARS": "3276"})

    # Local SSE mock server simulating a 2-step coding turn ending with inline_final
    step_counter = {"n": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            step_counter["n"] += 1
            step = step_counter["n"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if step == 1:
                chunks = [
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": json.dumps({"path": "app/main.py"})}},
                        {"index": 1, "id": "c2", "function": {"name": "read_file", "arguments": json.dumps({"path": "app/util.py"})}},
                    ]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                     "timings": {"prompt_n": 900, "cache_n": 0, "predicted_n": 30, "predicted_per_second": 40.0}},
                ]
            else:
                chunks = [
                    {"choices": [{"delta": {"content": "Updated greet in app/main.py to say hello and verified with python."}}]},
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "c3", "function": {"name": "edit_file", "arguments": json.dumps({
                            "path": "app/main.py", "old_string": "hi {name}", "new_string": "hello {name}",
                        })}},
                        {"index": 1, "id": "c4", "function": {"name": "run_command", "arguments": json.dumps({
                            "command": "python3 -c \"import app.main; print('test pass')\"",
                        })}},
                    ]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                     "timings": {"prompt_n": 150, "cache_n": 900, "predicted_n": 50, "predicted_per_second": 40.0}},
                ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        async def run():
            cfg = a.Config(url=f"http://127.0.0.1:{port}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            ws = a.Workspace(ws_env)
            tb = a.ToolBox()
            for fn_name, ro in [("read_file", True), ("edit_file", False), ("run_command", False), ("grep", True)]:
                fn = getattr(mcp_mod, fn_name)
                async def _wrap(args, _fn=fn):
                    try:
                        return _fn(**args), False
                    except Exception as e:
                        return str(e), True
                tb.add(a.Tool(fn_name, fn.__doc__ or "", {"type": "object", "properties": {}}, _wrap, read_only=ro))
            events = []
            sess = live.LiveSession(cfg, ws, tb, a.Permissions("yolo"), on_event=events.append, think_budget=512)
            sess.feed("Update greet in app/main.py to say hello and test it")
            await sess.wait_idle()
            return events

        evs = asyncio.run(run())
        assert any(e.get("type") == "inline_final" for e in evs)
        done = [e for e in evs if e.get("type") == "done"]
        assert len(done) == 1
        assert "hello" in (ws_env / "app" / "main.py").read_text(encoding="utf-8")
    finally:
        srv.shutdown()
        srv.server_close()


def test_live_session_preserves_kv_cache_prefix_across_short_turns(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    mcp_mod = _load_mod("test_mcp_cache", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    recorded: list[dict] = []
    tool_ran = {"read_file": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded.append(body)
            n = len(recorded)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if n == 1:
                chunks = [
                    {"choices": [{"delta": {"content": "Turn one reply."}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}],
                     "timings": {"prompt_n": 1200, "cache_n": 0, "predicted_n": 4}},
                ]
            elif n == 2:
                # Short low-signal message: model tries calling a workspace tool; harness must
                # still block it via _tool_withheld without mutating payload["tools"].
                chunks = [
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "c_short", "function": {"name": "read_file", "arguments": json.dumps({"path": "app/main.py"})}},
                    ]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                     "timings": {"prompt_n": 20, "cache_n": 1200, "predicted_n": 10}},
                ]
            elif n == 3:
                chunks = [
                    {"choices": [{"delta": {"content": "Could you clarify what you need?"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}],
                     "timings": {"prompt_n": 40, "cache_n": 1230, "predicted_n": 7}},
                ]
            else:
                chunks = [
                    {"choices": [{"delta": {"content": "Turn three reply."}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}],
                     "timings": {"prompt_n": 25, "cache_n": 1270, "predicted_n": 4}},
                ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        async def run():
            cfg = a.Config(url=f"http://127.0.0.1:{port}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            ws = a.Workspace(ws_env)
            tb = a.ToolBox()
            for fn_name, ro in [("read_file", True), ("grep", True), ("web_search", True)]:
                fn = getattr(mcp_mod, fn_name)
                async def _wrap(args, _name=fn_name, _fn=fn):
                    if _name == "read_file":
                        tool_ran["read_file"] += 1
                    return _fn(**args), False
                tb.add(a.Tool(fn_name, fn.__doc__ or "", {"type": "object", "properties": {}}, _wrap, read_only=ro))
            sess = live.LiveSession(cfg, ws, tb, a.Permissions("yolo"), on_event=lambda _: None, think_budget=512)
            sess._post_compact_est = 3200

            sess.feed("Explain how greet works in this project")
            await sess.wait_idle()
            # Hysteresis watermark survives across consecutive bursts
            assert sess._post_compact_est == 3200

            sess.feed("thanks")
            await sess.wait_idle()

            sess.feed("Now explain util in this project please")
            await sess.wait_idle()

            sess.reset()
            assert sess._post_compact_est == 0

        asyncio.run(run())
        assert len(recorded) == 4
        # Every call requests prompt caching and sends the exact same system prompt + tool schemas
        ref_tools = recorded[0]["tools"]
        ref_system = recorded[0]["messages"][0]
        for idx, req in enumerate(recorded):
            assert req.get("cache_prompt") is True
            assert req["tools"] == ref_tools, f"tools mutated on call {idx + 1}"
            assert req["messages"][0] == ref_system, f"system prompt mutated on call {idx + 1}"
            if idx > 0:
                prev_msgs = recorded[idx - 1]["messages"]
                assert req["messages"][:len(prev_msgs)] == prev_msgs, f"prefix diverged on call {idx + 1}"
        # Workspace tool was still blocked on the short low-signal turn
        assert tool_ran["read_file"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_live_session_warmup_and_multi_chat_cache_prefix(ws_env):
    (ws_env / "AGENTS.md").write_text("Always prefer concise British English.\n", encoding="utf-8")
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    mcp_mod = _load_mod("test_mcp_warmup", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    recorded: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            is_warm = body.get("max_tokens") == 1
            text = "." if is_warm else f"Reply #{len(recorded)}."
            chunks = [
                {"choices": [{"delta": {"content": text}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}],
                 "timings": {"prompt_n": 1400 if is_warm else 20, "cache_n": 0 if is_warm else 1400, "predicted_n": 1 if is_warm else 4}},
            ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        async def run():
            cfg = a.Config(url=f"http://127.0.0.1:{port}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            ws = a.Workspace(ws_env)
            tb = a.ToolBox()
            for fn_name, ro in [("read_file", True), ("grep", True)]:
                fn = getattr(mcp_mod, fn_name)
                async def _wrap(args, _fn=fn):
                    return _fn(**args), False
                tb.add(a.Tool(fn_name, fn.__doc__ or "", {"type": "object", "properties": {}}, _wrap, read_only=ro))
            events = []
            sess = live.LiveSession(cfg, ws, tb, a.Permissions("yolo"), on_event=events.append, think_budget=512)

            # 1) Background warmup populates system prompt + tools prefix once (deduplicated until force=True)
            assert sess.warmup() is True
            await sess.warmup_task
            assert sess.warmup() is False

            # 2) Chat A turn 1: clean system -> user alternation (AGENTS.md folded into system, no fake events[0])
            assert sess.switch_chat("chat-a", []) == "new"
            sess.feed("Explain the main module in this project")
            await sess.wait_idle()

            # 3) Switch to Chat B (resumed from saved history)
            assert sess.switch_chat("chat-b", [
                {"role": "user", "content": "Earlier Chat B question"},
                {"role": "assistant", "content": "Earlier Chat B answer"},
            ]) == "hydrated"
            sess.feed("Follow up in Chat B please")
            await sess.wait_idle()

            # 4) Switch back to Chat A: restores exact byte-identical events for llama-server --cache-ram hit
            assert sess.switch_chat("chat-a", [
                {"role": "user", "content": "Explain the main module in this project"},
                {"role": "assistant", "content": "Reply #2."},
            ]) == "restored"
            sess.feed("ok")
            await sess.wait_idle()
            await sess.aclose()
            return events

        evs = asyncio.run(run())
        assert any(e.get("type") == "warmup" and e.get("status") == "ok" for e in evs)
        assert len(recorded) == 4  # warmup, chat-a t1, chat-b t2, chat-a t2

        warm_req, a1_req, b_req, a2_req = recorded
        # Warmup and every real turn share exact same system message (including AGENTS.md) and tool list
        assert "Always prefer concise British English." in warm_req["messages"][0]["content"]
        for req in (a1_req, b_req, a2_req):
            assert req["messages"][0] == warm_req["messages"][0]
            assert req["tools"] == warm_req["tools"]
            assert req["cache_prompt"] is True

        # Clean system -> user alternation on turn 1 (no redundant <session_context> user message)
        assert [m["role"] for m in a1_req["messages"]] == ["system", "user"]
        assert not a1_req["messages"][1]["content"].startswith("<session_context>")

        # Chat B hydrated its prior history before the new message
        assert [m["role"] for m in b_req["messages"]] == ["system", "user", "assistant", "user"]
        assert b_req["messages"][1]["content"] == "Earlier Chat B question"

        # Returning to Chat A kept the exact byte-identical prefix (including original [now: ...] timestamp)
        assert a2_req["messages"][:len(a1_req["messages"])] == a1_req["messages"]
        assert a2_req["messages"][-2]["role"] == "assistant"
        assert a2_req["messages"][-1]["content"].startswith("ok\n\n[now: ")
    finally:
        srv.shutdown()
        srv.server_close()


def test_read_file_rejects_binary_fast_and_streams_large_text(ws_env):
    m = _load_mod("test_mcp_bin", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    mkv = ws_env / "Baby Driver (2017) (1080p).mkv"
    mkv.write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x88matroska\x00\x00" + b"\x00\xff" * 4096)
    with pytest.raises(Exception, match="binary file"):
        m.read_file(str(mkv), offset=1, limit=5)

    # Large text file (> 4 MiB) streams cleanly without blowing RAM
    big = ws_env / "large.log"
    line = "log entry payload 0123456789abcdef\n"
    n_lines = (4 * 1024 * 1024 // len(line)) + 500
    big.write_text(line * n_lines, encoding="utf-8")
    out = m.read_file("large.log", offset=10, limit=3)
    assert out.startswith("10\tlog entry payload")
    assert f"lines 10-12 of {n_lines}." in out


def test_list_dir_max_depth_space_safe_digest_and_compact_schema(ws_env):
    m = _load_mod("test_mcp_depth", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    a = _load_mod("agent", MCP_DIR / "agent.py")

    media = ws_env / "media"
    (media / "Iron Man 3 (2013) [1080p]").mkdir(parents=True)
    (media / "Collections" / "F1 The Movie").mkdir(parents=True)
    (media / "Star Trek" / "Voyager" / "Season 1").mkdir(parents=True)
    (media / "Single Movies").mkdir(parents=True)
    (media / "Single Movies" / "Avatar The Way Of Water (2022) (4K).mkv").write_bytes(b"\x00" * 16)
    (media / "Single Movies" / "Baby Driver (2017) (1080p).mkv").write_bytes(b"\x00" * 16)

    # max_depth=2 shows depth 1 and 2, NOT depth 3
    d2 = m.list_dir(str(media), max_depth=2)
    assert "Collections/F1 The Movie/" in d2
    assert "Star Trek/Voyager/" in d2
    assert "Star Trek/Voyager/Season 1/" not in d2
    # max_depth=3 reaches Season 1 in one call
    d3 = m.list_dir(str(media), max_depth=3)
    assert "Star Trek/Voyager/Season 1/" in d3

    # digest_result preserves full filenames containing spaces (never truncates to '[1080p]/' or '(4K).mkv')
    top = m.list_dir(str(media))
    dig_top = a.digest_result("list_dir", {"path": str(media)}, top)
    assert "Iron Man 3 (2013) [1080p]/" in dig_top
    single = m.list_dir(str(media / "Single Movies"))
    dig_single = a.digest_result("list_dir", {"path": str(media / "Single Movies")}, single)
    assert "Avatar The Way Of Water (2022) (4K).mkv" in dig_single
    assert "Baby Driver (2017) (1080p).mkv" in dig_single

    # _compact_schema removes Pydantic 'title' & nullable anyOf; coerce_args strips None optional args
    raw_schema = {
        "title": "edit_fileArguments",
        "type": "object",
        "properties": {
            "path": {"title": "Path", "type": "string"},
            "start_line": {"title": "Start Line", "anyOf": [{"type": "integer"}, {"type": "null"}], "default": None},
        },
        "required": ["path"],
    }
    comp = a._compact_schema(raw_schema)
    assert "title" not in comp and "title" not in comp["properties"]["path"]
    assert comp["properties"]["start_line"] == {"type": "integer"}
    coerced = a.coerce_args(comp, {"path": "a.py", "start_line": None})
    assert coerced == {"path": "a.py"}
    assert a.validate_args("edit_file", comp, coerced) is None
    assert a.coerce_args(comp, {"path": "a.py", "start_line": "12"}) == {"path": "a.py", "start_line": 12}


def test_live_media_folder_organisation_unblocked(ws_env, tmp_path_factory):
    """Reproduces the Inkling 2 external media-folder failure mode and verifies all fixes:
    parallel list_dir batching (no skipped calls), no search-without-read block on list_dir,
    no silent run_command -> grep hijacking, and no forced continuation on confirmation plans."""
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    mcp_mod = _load_mod("test_mcp_media", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    media_root = tmp_path_factory.mktemp("external_media")
    for sub in ("Collections", "Single Movies", "Star Trek", "Reacher S02", "Terra Nova S01"):
        d = media_root / sub
        d.mkdir()
        (d / f"{sub} sample.mkv").write_bytes(b"\x00\x01\x02\x03")

    step = {"n": 0}
    observed_tools: list[tuple[str, str]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            step["n"] += 1
            n = step["n"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if n == 1:
                chunks = [
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "l0", "function": {"name": "list_dir", "arguments": json.dumps({"path": str(media_root)})}},
                    ]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            elif n == 2:
                # 5 parallel list_dir calls in one turn: ALL must run (never skipped, never blocked!)
                tcs = [
                    {"index": i, "id": f"l{i+1}", "function": {
                        "name": "list_dir",
                        "arguments": json.dumps({"path": str(media_root / sub)}),
                    }}
                    for i, sub in enumerate(("Collections", "Single Movies", "Star Trek", "Reacher S02", "Terra Nova S01"))
                ]
                chunks = [
                    {"choices": [{"delta": {"tool_calls": tcs}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            elif n == 3:
                # Explore shell command must execute as run_command, NOT be hijacked into grep!
                cmd = f'dir "{media_root}"' if os.name == "nt" else f'ls "{media_root}"'
                chunks = [
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "rc1", "function": {"name": "run_command", "arguments": json.dumps({"command": cmd})}},
                    ]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            else:
                # Proposal asking user to confirm, containing "I'll" and no "?" in last 200 chars:
                # must finish immediately without a forced narration-nudge turn!
                plan = (
                    "Here is the proposed Jellyfin folder structure:\n"
                    "- Movies/ (Collections, Single Movies)\n"
                    "- TV Shows/ (Star Trek, Reacher, Terra Nova)\n\n"
                    "Two things I need from you:\n"
                    "1. Confirm the layout.\n"
                    "2. Confirm whether to keep all variants.\n\n"
                    "I won't move anything until you confirm — and I'll flag any ambiguous files rather than guess."
                )
                chunks = [
                    {"choices": [{"delta": {"content": plan}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        async def run():
            cfg = a.Config(url=f"http://127.0.0.1:{port}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            ws = a.Workspace(ws_env)
            tb = a.ToolBox()
            for fn_name, ro in [("list_dir", True), ("read_file", True), ("grep", True), ("run_command", False)]:
                fn = getattr(mcp_mod, fn_name)
                async def _wrap(args, _name=fn_name, _fn=fn):
                    observed_tools.append((_name, json.dumps(args, sort_keys=True)))
                    try:
                        return _fn(**args), False
                    except Exception as e:
                        return str(e), True
                tb.add(a.Tool(fn_name, fn.__doc__ or "", {"type": "object", "properties": {}}, _wrap, read_only=ro))

            # Verify mid-stream prefetch allows list_dir while keeping grep excluded
            assert live._can_midstream_prefetch(0, "list_dir", [{"function": {"name": "list_dir"}}], tb.tools) is True
            assert live._can_midstream_prefetch(0, "grep", [{"function": {"name": "grep"}}], tb.tools) is False

            events = []
            sess = live.LiveSession(cfg, ws, tb, a.Permissions("yolo"), on_event=events.append, think_budget=512)
            sess.feed(f"Organise my Jellyfin media folder at {media_root}")
            await sess.wait_idle()
            await sess.aclose()
            return events

        evs = asyncio.run(run())
        # Exactly 4 model turns (no forced extra turn after confirmation proposal!)
        assert step["n"] == 4
        # All 6 list_dir calls ran + 1 run_command ran; ZERO phantom grep calls!
        tool_names = [nm for nm, _ in observed_tools]
        assert tool_names.count("list_dir") == 6
        assert tool_names.count("run_command") == 1
        assert tool_names.count("grep") == 0
        # Zero tool errors!
        tool_errors = [e for e in evs if e.get("type") == "tool_result" and e.get("status") == "error"]
        assert tool_errors == []
        done = [e for e in evs if e.get("type") == "done"]
        assert len(done) == 1 and "proposed Jellyfin folder structure" in done[0]["content"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_inproc_mcp_toolbox_and_windows_json_repair(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")

    # 1) In-process ToolBox loads all 10 built-in tools without spawning a subprocess
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    assert set(tb.tools) == {
        "glob", "list_dir", "grep", "read_file", "write_file",
        "edit_file", "file_ops", "run_command", "web_search", "web_fetch", "system_info",
    }
    # Schemas are compact: no Pydantic 'title', nullable start_line collapsed to integer
    assert "title" not in tb.tools["edit_file"].schema
    assert tb.tools["edit_file"].schema["properties"]["start_line"] == {"type": "integer"}

    async def _call():
        txt, err = await tb.tools["list_dir"].run({"path": str(ws_env / "app")})
        assert not err and "main.py" in txt
        # ToolError maps cleanly to (msg, True)
        etxt, is_err = await tb.tools["read_file"].run({"path": "does-not-exist.txt"})
        assert is_err and "does not exist" in etxt

    asyncio.run(_call())

    # 2) repair_json_args fixes Windows backslashes, trailing commas, and missing closing brace
    rep_win = a.repair_json_args(r'{"path": "D:\Videos\Movies\Star Trek"}')
    assert rep_win is not None and json.loads(rep_win) == {"path": r"D:\Videos\Movies\Star Trek"}
    rep_comma = a.repair_json_args('{"path": "app/main.py", "limit": 20,}')
    assert rep_comma is not None and json.loads(rep_comma) == {"path": "app/main.py", "limit": 20}
    rep_brace = a.repair_json_args('{"path": "app/main.py"')
    assert rep_brace is not None and json.loads(rep_brace) == {"path": "app/main.py"}
    assert a.repair_json_args('{"path": "unterminated') is None


def test_live_resilience_overflow_503_repetition_and_sae_tier0(ws_env):
    """Verifies automatic recovery from HTTP 503, HTTP 400 context overflow, streaming reasoning
    repetition loops, and Windows-backslash malformed tool JSON, plus Tier-0 fast follow-ups."""
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    # Unit checks on new SAE-Think fast paths
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=2,
        located=False, did_edit=False, verify_state="none", last_finish="length",
    ) == (True, 0, 0)
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=2,
        located=False, did_edit=False, verify_state="none", last_step_kind="command_ok",
    ) == (True, 0, 0)

    calls_seen: list[dict] = []
    tool_invoked: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            calls_seen.append(body)
            n = len(calls_seen)
            if n == 1:
                # Transient HTTP 503 -> must auto-retry without failing the turn
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":"Loading model"}')
                return
            if n == 2:
                # Emit a tool call with invalid unescaped Windows-style backslash JSON!
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                bad_json = r'{"path": "app\main.py"}'
                ch = {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "c_win", "function": {"name": "read_file", "arguments": bad_json}},
                ]}, "finish_reason": "tool_calls"}]}
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if n == 3:
                # Simulate HTTP 400 context overflow -> must compact & auto-retry!
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"request exceeds the available context size (n_ctx=8192)"}')
                return
            if n == 4:
                # Simulate stuck repetition loop inside reasoning -> stream_async must cut early!
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                loop_phrase = "Let me reconsider the directory structure and check every single detail again carefully. " * 2
                for _ in range(18):
                    ch = {"choices": [{"delta": {"reasoning_content": loop_phrase}}]}
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            # n == 5: after repetition cut, harness must drop to Tier 0 (enable_thinking=False) and finish cleanly
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            ch = {"choices": [{"delta": {"content": "Recovered cleanly and finished."}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        async def run():
            cfg = a.Config(url=f"http://127.0.0.1:{port}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            ws = a.Workspace(ws_env)
            tb = a.ToolBox()

            async def _fake_read(args):
                tool_invoked.append(args)
                return ("line1\n" * 120), False

            tb.add(a.Tool("read_file", "read", {"type": "object", "properties": {"path": {"type": "string"}}}, _fake_read, read_only=True))
            events = []
            sess = live.LiveSession(cfg, ws, tb, a.Permissions("yolo"), on_event=events.append, think_budget=1024)
            sess.feed("Check the file and summarise its contents")
            await sess.wait_idle()
            await sess.aclose()
            return events

        evs = asyncio.run(run())
        # All 5 requests executed: 503 -> repaired tool call -> 400 overflow -> repetition cut -> Tier-0 finish!
        assert len(calls_seen) == 5
        assert tool_invoked == [{"path": r"app\main.py"}]
        assert any(e.get("type") == "repetition_cut" and e.get("where") == "reasoning" for e in evs)
        # Final recovery request forced Tier 0 (enable_thinking=False)
        assert calls_seen[4].get("chat_template_kwargs") == {"enable_thinking": False}
        done = [e for e in evs if e.get("type") == "done"]
        assert len(done) == 1 and "Recovered cleanly" in done[0]["content"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_live_blocks_artifact_type_loop_dedups_bulky_output_and_forces_ctx_compaction(ws_env):
    """Reproduces the exact 9615>8192 overflow + type .agent\\artifacts\\... loop from live Inkling 2 run."""
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    big_listing = "\n".join(
        f"D:\\Videos\\Movies\\Reacher.S02.ITA.ENG.1080p.AMZN.WEBRip.x265\\Reacher.2x{i:02d}.Episode_{i:02d}.mkv"
        for i in range(1, 120)
    )
    requests_seen: list[dict] = []
    cmd_calls: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            requests_seen.append(body)
            n = len(requests_seen)
            if n == 1:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                # Emit two commands producing identical bulky output
                ch = {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "c1", "function": {"name": "run_command", "arguments": json.dumps({"command": "dir /b /s D:\\Videos\\Movies"})}},
                    {"index": 1, "id": "c2", "function": {"name": "run_command", "arguments": json.dumps({"command": "dir /b /s D:\\Videos\\Movies > out.txt & type out.txt"})}},
                ]}, "finish_reason": "tool_calls"}]}
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if n == 2:
                # Model tries to dump spilled artifact via `type` -> must be intercepted!
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ch = {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "c3", "function": {"name": "run_command", "arguments": json.dumps({"command": r"type .agent\artifacts\0001_run_command.txt"})}},
                ]}, "finish_reason": "tool_calls"}]}
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if n == 3:
                # Even though estimated tokens are < 55% of 8192, server reports real n_prompt_tokens=9615 > 8192.
                # force=True compaction MUST shrink tool outputs and calibrate _tok_ratio!
                self.send_response(400)
                self.end_headers()
                self.wfile.write(json.dumps({
                    "error": {
                        "code": 400,
                        "message": "request (9615 tokens) exceeds the available context size (8192 tokens)",
                        "type": "exceed_context_size_error",
                        "n_prompt_tokens": 9615,
                        "n_ctx": 8192,
                    }
                }).encode("utf-8"))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            ch = {"choices": [{"delta": {"content": "Organised plan ready."}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        async def run():
            cfg = a.Config(url=f"http://127.0.0.1:{port}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            ws = a.Workspace(ws_env)
            tb = a.ToolBox()

            async def _fake_cmd(args):
                cmd_calls.append(args["command"])
                return big_listing + "\n[exit code 0]", False

            tb.add(a.Tool("run_command", "run", {"type": "object", "properties": {"command": {"type": "string"}}}, _fake_cmd, read_only=False))
            events = []
            sess = live.LiveSession(cfg, ws, tb, a.Permissions("yolo"), on_event=events.append, think_budget=512)
            sess.feed("Organise D:\\Videos\\Movies for Jellyfin")
            await sess.wait_idle()
            await sess.aclose()
            return events, sess

        evs, sess = asyncio.run(run())
        assert len(requests_seen) == 4
        # 1) First spill tells model exact read_file(path=..., offset=...) and NOT type/cat
        tr = [e for e in evs if e.get("type") == "tool_result"]
        assert "read_file(path=" in tr[0]["content"] and "do NOT use type/cat" in tr[0]["content"]
        # 2) Second identical bulky output was deduplicated to a compact pointer
        assert "Identical to the output already shown above" in tr[1]["content"]
        assert len(tr[1]["content"]) < 300
        # 3) `type .agent\artifacts\...` was intercepted BEFORE running cmd_calls!
        assert len(cmd_calls) == 2
        assert "Do not dump" in tr[2]["content"] and "read_file" in tr[2]["content"]
        # 4) Forced overflow compaction ACTUALLY shrank the prompt between request #3 (400) and request #4 (200)!
        req3_chars = sum(len(json.dumps(m)) for m in requests_seen[2]["messages"])
        req4_chars = sum(len(json.dumps(m)) for m in requests_seen[3]["messages"])
        assert req4_chars < req3_chars - 1500
        assert sess._tok_ratio > 1.5
        done = [e for e in evs if e.get("type") == "done"]
        assert len(done) == 1 and "Organised plan ready" in done[0]["content"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_fair_budget_list_dir_tree_and_turn1_auto_listing(ws_env, tmp_path_factory):
    """One huge subfolder (Memes/ or Voyager seasons) must never starve sibling folders, and an
    explicit directory in the user's prompt is auto-listed in Turn 1 so 0 exploration calls are needed."""
    m = _load_mod("test_mcp_fair", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    root = tmp_path_factory.mktemp("videos_root")
    memes = root / "Memes"
    memes.mkdir()
    for i in range(70):
        (memes / f"meme_{i:03d}.mp4").write_bytes(b"\x00" * 16)
    movies = root / "Movies"
    (movies / "Collections" / "Pacific Rim").mkdir(parents=True)
    (movies / "Collections" / "Pacific Rim" / "Pacific Rim (2013).mp4").write_bytes(b"\x00" * 16)
    reacher = movies / "Reacher.S02"
    reacher.mkdir()
    for ep in range(1, 9):
        (reacher / f"Reacher.2x{ep:02d}.mkv").write_bytes(b"\x00" * 16)
    for s in range(1, 8):
        sd = movies / "Star Trek" / "Voyager" / f"Season {s}"
        sd.mkdir(parents=True)
        for ep in range(1, 15):
            (sd / f"Voyager.S{s:02d}E{ep:02d}.mkv").write_bytes(b"\x00" * 16)
    (movies / "The Grand Tour S07E01").mkdir()
    (movies / "The Grand Tour S07E01" / "grand_tour.mkv").write_bytes(b"\x00" * 16)

    # 1) Fair-budget max_depth=2 on parent folder: 70 files in Memes/ must NOT starve Movies/!
    parent_tree = m.list_dir(str(root), max_depth=2)
    assert "Memes/ (70 files" in parent_tree
    assert "... (+66 more)" in parent_tree
    assert "Movies/" in parent_tree and "Movies/The Grand Tour S07E01/" in parent_tree

    # 2) Fair-budget max_depth=3 on Movies/: shows Collections, Reacher (first..last), all 7 Voyager seasons, AND Grand Tour in ONE call!
    movies_tree = m.list_dir(str(movies), max_depth=3)
    assert "Collections/Pacific Rim/" in movies_tree
    assert "Reacher.2x01.mkv" in movies_tree and "Reacher.2x08.mkv" in movies_tree
    assert "Star Trek/Voyager/Season 1/" in movies_tree and "Star Trek/Voyager/Season 7/" in movies_tree
    assert "The Grand Tour S07E01/" in movies_tree

    # 3) Depth-1 list_dir includes immediate subfolder peeks
    d1 = m.list_dir(str(movies))
    assert "Reacher.S02/ (8 files" in d1
    assert "Star Trek/ (1 dir: Voyager/)" in d1

    # 4) LiveSession auto-inspects explicit directory path in Turn 1 user message (0 exploration calls!)
    seen_user_msgs: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_user_msgs.append(body["messages"][-1]["content"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            ch = {"choices": [{"delta": {"content": "Ready to organise in one step."}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        async def run():
            cfg = a.Config(url=f"http://127.0.0.1:{port}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            ws = a.Workspace(ws_env)
            tb = a.ToolBox()
            tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
            sess = live.LiveSession(cfg, ws, tb, a.Permissions("yolo"), on_event=lambda _: None, think_budget=512)
            sess.feed(f"Organise my Jellyfin media folder at {movies}")
            await sess.wait_idle()
            clean_req = sess._last_user_text()
            await sess.aclose()
            return clean_req

        clean_req = asyncio.run(run())
        assert len(seen_user_msgs) == 1
        assert "[auto-listing " in seen_user_msgs[0]
        assert "Reacher.S02/" in seen_user_msgs[0]
        assert "Star Trek/Voyager/" in seen_user_msgs[0] and "Season 7/" in seen_user_msgs[0]
        assert "The Grand Tour S07E01/" in seen_user_msgs[0]
        assert "complete exact folder inventory above" in seen_user_msgs[0]
        assert "…" not in seen_user_msgs[0]
        # _last_user_text strips [auto-listing ...] cleanly
        assert "[auto-listing" not in clean_req and str(movies) in clean_req
    finally:
        srv.shutdown()
        srv.server_close()


def test_agnostic_efficiency_monitor_and_done_stats(ws_env):
    """Task-agnostic EfficiencyMonitor catches unbatched trickles (reads/shell/edits), zero-gain spins,
    discovery drift, and context pressure across any task type without hard-blocking tools."""
    live = _load_mod("live", MCP_DIR / "live.py")

    # 1) Batched workflow gets a clean 100 score and zero nudges
    em_good = live.EfficiencyMonitor()
    em_good.record_step([("read_file", False, False, False), ("read_file", False, False, False)])
    assert em_good.check(1, ctx_fill=0.2) == ""
    em_good.record_step([("edit_file", False, True, False), ("run_command", False, True, False)])
    assert em_good.check(2, ctx_fill=0.3) == ""
    s_good = em_good.summary(2)
    assert s_good["score"] == 100 and s_good["batch_ratio"] == 2.0 and s_good["nudges"] == 0

    # 2) Unbatched single-call shell trickle (e.g. mkdir A -> move A -> mkdir B) triggers shell consolidation cue + think cap
    em_shell = live.EfficiencyMonitor()
    for step in range(1, 4):
        em_shell.record_step([("run_command", False, True, False)])
    cue = em_shell.check(3, ctx_fill=0.3)
    assert "[efficiency]" in cue and "ONE single script/command" in cue
    assert em_shell.think_cap() == 256
    # Cooldown prevents prompt spam on step 4
    assert em_shell.check(4, ctx_fill=0.3) == ""

    # 3) Zero-gain spin (errors/empty/dedup) triggers switch-approach cue
    em_spin = live.EfficiencyMonitor()
    em_spin.record_step([("grep", False, False, True)])
    em_spin.record_step([("grep", True, False, True)])
    spin_cue = em_spin.check(2, ctx_fill=0.25)
    assert "[efficiency]" in spin_cue and "no new progress" in spin_cue
    assert em_spin.summary(2)["wasted_calls"] == 2
    assert em_spin.summary(2)["score"] < 100

    # 4) High context fill triggers one-time consolidation cue even within cooldown
    em_ctx = live.EfficiencyMonitor()
    em_ctx.record_step([("list_dir", False, False, False)])
    ctx_cue = em_ctx.check(1, ctx_fill=0.78)
    assert "[efficiency]" in ctx_cue and "78% full" in ctx_cue
    assert em_ctx.check(2, ctx_fill=0.80) == ""

    # 5) select_sae_think respects efficiency_cap on routine post-locate steps without breaking error debugging
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=4,
        located=True, did_edit=False, verify_state="none",
        last_step_kind="read", efficiency_cap=256,
    ) == (False, 256, 1)
    # Failure debugging still keeps full stepped budget
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=4,
        located=True, did_edit=True, verify_state="failed",
        efficiency_cap=256,
    ) == (False, 1024, 2)

    # 6) Repeatedly paging the same file (e.g. _listing.txt) triggers the paging-spiral cue
    em_page = live.EfficiencyMonitor()
    em_page.record_step([("read_file", False, False, False), ("read_file", False, False, False)],
                        read_paths=["D:\\Videos\\Movies\\_listing.txt", "D:\\Videos\\Movies\\_listing.txt"])
    em_page.record_step([("read_file", False, False, False)],
                        read_paths=["D:\\Videos\\Movies\\_listing.txt"])
    page_cue = em_page.check(2, ctx_fill=0.4)
    assert "[efficiency]" in page_cue and "paged" in page_cue and "3+ times" in page_cue
    assert em_page.think_cap() == 256


def test_file_ops_batch_organise_and_run_command_hardening(ws_env, tmp_path_factory):
    """Verifies file_ops organises a media tree in ONE call (move, merge, mkdir, delete, safety)
    and run_command provides sys.executable on PATH, UTF-8 env, and DEVNULL stdin."""
    m = _load_mod("test_mcp_fops", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    media = tmp_path_factory.mktemp("jellyfin_media")
    (media / "Iron Man 3 (2013) [1080p]").mkdir()
    (media / "Iron Man 3 (2013) [1080p]" / "Iron.Man.3.mp4").write_bytes(b"mp4")
    (media / "Reacher.S02").mkdir()
    (media / "Reacher.S02" / "Reacher.2x01.mkv").write_bytes(b"s2")
    (media / "Reacher.S04").mkdir()
    (media / "Reacher.S04" / "Reacher.S04E01.mkv").write_bytes(b"s4")
    (media / "Spider-Man.mkv").write_bytes(b"spidey")
    (media / "_listing.txt").write_text("old", encoding="utf-8")

    # ONE single file_ops call organises everything cleanly
    res = m.file_ops([
        {"op": "move", "src": str(media / "Iron Man 3 (2013) [1080p]"), "dst": str(media / "Movies" / "Iron Man 3 (2013)")},
        {"op": "move", "src": str(media / "Spider-Man.mkv"), "dst": str(media / "Movies" / "Spider-Man (2026)" / "Spider-Man.mkv")},
        {"op": "move", "src": str(media / "Reacher.S02"), "dst": str(media / "TV Shows" / "Reacher" / "Season 02")},
        {"op": "move", "src": str(media / "Reacher.S04"), "dst": str(media / "TV Shows" / "Reacher" / "Season 04")},
        {"op": "delete", "path": str(media / "_listing.txt")},
    ])
    assert "5 succeeded (5 changed), 0 failed" in res
    assert "Result layout" in res
    assert (media / "Movies" / "Iron Man 3 (2013)" / "Iron.Man.3.mp4").is_file()
    assert (media / "Movies" / "Spider-Man (2026)" / "Spider-Man.mkv").is_file()
    assert (media / "TV Shows" / "Reacher" / "Season 02" / "Reacher.2x01.mkv").is_file()
    assert (media / "TV Shows" / "Reacher" / "Season 04" / "Reacher.S04E01.mkv").is_file()
    assert not (media / "_listing.txt").exists()

    # Safety: refuses to modify .agent or delete non-empty dirs without recursive=True
    with pytest.raises(Exception, match="managed by the harness"):
        m.file_ops([{"op": "mkdir", "path": ".agent/evil"}])
    with pytest.raises(Exception, match="0 succeeded \\(0 changed\\), 1 failed"):
        m.file_ops([{"op": "delete", "path": str(media / "Movies")}])

    # run_command: python on PATH, UTF-8 output, stdin closed (never hangs on input())
    rc = m.run_command('python -c "import sys; print(sys.stdin.read(), \'Vis.à.Vis\')"')
    assert "Vis.à.Vis" in rc and "[exit code 0]" in rc


def test_end_to_end_media_organisation_simulation_all_paths(ws_env, tmp_path_factory):
    """Full end-to-end simulation of the 250-file Movies organisation task across 3 scenarios:
    (A) Ideal 1-tool-call flow (Turn-1 auto-listing -> 1 file_ops -> Tier-0 summary),
    (B) Messy model args from real transcript (path+dst mkdir -> path+relative move into existing year dirs),
    (C) Adversarial alternating dir/read loop + compaction (proves zero amnesia & instant 2nd-call block)."""
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    def _build_movies_replica(tag: str) -> Path:
        m = tmp_path_factory.mktemp(tag) / "Movies"
        (m / "Avatar.Fire.And.Ash.2025.2160p").mkdir(parents=True)
        (m / "Avatar.Fire.And.Ash.2025.2160p" / "Avatar.2025.mkv").write_bytes(b"a")
        (m / "Collections" / "F1 The Movie").mkdir(parents=True)
        (m / "Collections" / "F1 The Movie" / "F1.2025.mkv").write_bytes(b"f")
        (m / "Collections" / "Pacific Rim").mkdir(parents=True)
        (m / "Collections" / "Pacific Rim" / "Pacific Rim (2013).mp4").write_bytes(b"p1")
        (m / "Collections" / "Pacific Rim" / "Pacific Rim 2 (2018).mkv").write_bytes(b"p2")
        (m / "Iron Man 3 (2013) [1080p]").mkdir()
        (m / "Iron Man 3 (2013) [1080p]" / "Iron.Man.3.mp4").write_bytes(b"im3")
        (m / "Pulse (2001) [1080p]").mkdir()
        (m / "Pulse (2001) [1080p]" / "Pulse.2001.mp4").write_bytes(b"pu")
        (m / "Pulse (2001) [1080p]" / "Pulse.2001.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nhi\n", encoding="utf-8")
        (m / "Reacher.S02.1080p").mkdir()
        for ep in range(1, 9):
            (m / "Reacher.S02.1080p" / f"Reacher.2x0{ep}.mkv").write_bytes(b"r2")
        (m / "Reacher.S04.1080p").mkdir()
        for ep in range(1, 9):
            (m / "Reacher.S04.1080p" / f"Reacher.S04E0{ep}.mkv").write_bytes(b"r4")
        (m / "Single Movies").mkdir()
        for fn in ("Avatar The Way Of Water (2022).mkv", "Baby Driver (2017).mkv", "Top Gun Maverick (2022).mkv"):
            (m / "Single Movies" / fn).write_bytes(b"sm")
        (m / "Spider-Man.Brand.New.Day.2026.mkv").write_bytes(b"sp")
        (m / "The Odyssey 2026.mkv").write_bytes(b"od")
        (m / "Star Trek" / "Films" / "Star Trek (2009) [1080p]").mkdir(parents=True)
        (m / "Star Trek" / "Films" / "Star Trek (2009) [1080p]" / "Star Trek (2009).mp4").write_bytes(b"st1")
        for s in range(1, 8):
            sd = m / "Star Trek" / "Voyager" / f"Season {s}"
            sd.mkdir(parents=True)
            for ep in range(1, 10):
                (sd / f"Voyager.S0{s}E0{ep}.mkv").write_bytes(b"v")
        (m / "Terra Nova (2011) Season 1").mkdir()
        for ep in range(1, 13):
            (m / "Terra Nova (2011) Season 1" / f"Terra Nova S01E{ep:02d}.mkv").write_bytes(b"tn")
        (m / "www.UIndex.org - The Grand Tour 2016 S07E01").mkdir()
        (m / "www.UIndex.org - The Grand Tour 2016 S07E01" / "Grand Tour S07E01.mkv").write_bytes(b"gt")
        (m / "_listing.txt").write_text("stale listing\n" * 50, encoding="utf-8")
        return m

    # --- SCENARIO A: Ideal 1-tool-call flow ---
    movies_a = _build_movies_replica("sim_ideal")
    reqs_a: list[dict] = []

    class HandlerA(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            reqs_a.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if len(reqs_a) == 1:
                ops = [
                    {"op": "move", "src": "Avatar.Fire.And.Ash.2025.2160p", "dst": "Movies/Avatar Fire and Ash (2025)"},
                    {"op": "move", "src": "Collections/F1 The Movie", "dst": "Movies/F1 The Movie (2025)"},
                    {"op": "move", "src": "Collections/Pacific Rim", "dst": "Movies/Pacific Rim Collection"},
                    {"op": "move", "src": "Iron Man 3 (2013) [1080p]", "dst": "Movies/Iron Man 3 (2013)"},
                    {"op": "move", "src": "Pulse (2001) [1080p]", "dst": "Movies/Pulse (2001)"},
                    {"op": "move", "src": "Single Movies/Avatar The Way Of Water (2022).mkv", "dst": "Movies/Avatar The Way Of Water (2022)/Avatar The Way Of Water (2022).mkv"},
                    {"op": "move", "src": "Single Movies/Baby Driver (2017).mkv", "dst": "Movies/Baby Driver (2017)/Baby Driver (2017).mkv"},
                    {"op": "move", "src": "Single Movies/Top Gun Maverick (2022).mkv", "dst": "Movies/Top Gun Maverick (2022)/Top Gun Maverick (2022).mkv"},
                    {"op": "move", "src": "Spider-Man.Brand.New.Day.2026.mkv", "dst": "Movies/Spider-Man Brand New Day (2026)/Spider-Man.Brand.New.Day.2026.mkv"},
                    {"op": "move", "src": "The Odyssey 2026.mkv", "dst": "Movies/The Odyssey (2026)/The Odyssey 2026.mkv"},
                    {"op": "move", "src": "Star Trek/Films/Star Trek (2009) [1080p]", "dst": "Movies/Star Trek (2009)"},
                    {"op": "move", "src": "Star Trek/Voyager", "dst": "TV Shows/Star Trek Voyager"},
                    {"op": "move", "src": "Reacher.S02.1080p", "dst": "TV Shows/Reacher/Season 02"},
                    {"op": "move", "src": "Reacher.S04.1080p", "dst": "TV Shows/Reacher/Season 04"},
                    {"op": "move", "src": "Terra Nova (2011) Season 1", "dst": "TV Shows/Terra Nova/Season 01"},
                    {"op": "move", "src": "www.UIndex.org - The Grand Tour 2016 S07E01", "dst": "TV Shows/The Grand Tour/Season 07"},
                    {"op": "delete", "path": "_listing.txt"},
                ]
                ch = {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "fo1", "function": {"name": "file_ops", "arguments": json.dumps({"base_dir": str(movies_a), "operations": ops})}},
                ]}, "finish_reason": "tool_calls"}]}
            else:
                ch = {"choices": [{"delta": {"content": "Organised all movies into Movies/ and all series into TV Shows/."}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv_a = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HandlerA)
    threading.Thread(target=srv_a.serve_forever, daemon=True).start()
    try:
        async def _run_a():
            cfg = a.Config(url=f"http://127.0.0.1:{srv_a.server_address[1]}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            tb = a.ToolBox()
            tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
            # Schema for file_ops must expose base_dir AND operations.items!
            fo_schema = tb.tools["file_ops"].schema
            assert "base_dir" in fo_schema["properties"]
            assert "items" in fo_schema["properties"]["operations"]
            evs = []
            sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=evs.append, think_budget=1024)
            sess.feed(f"Organise the files in this folder: {movies_a}")
            await sess.wait_idle()
            await sess.aclose()
            return evs

        evs_a = asyncio.run(_run_a())
        assert len(reqs_a) == 2
        assert "[auto-listing " in reqs_a[0]["messages"][-1]["content"]
        assert "complete exact folder inventory above" in reqs_a[0]["messages"][-1]["content"]
        assert "…" not in reqs_a[0]["messages"][-1]["content"]
        # Tool result includes verified post-op Result layout!
        tr_a = [e for e in evs_a if e.get("type") == "tool_result"]
        assert len(tr_a) == 1 and tr_a[0]["status"] == "ok" and "Result layout" in tr_a[0]["content"]
        # Turn 2 gets Verification Thinking (384-token budget + [verify] cue) so model verifies Result layout accurately
        assert reqs_a[1].get("chat_template_kwargs") == {"enable_thinking": True}
        assert reqs_a[1].get("reasoning_budget_tokens") == 384
        assert "[verify]" in reqs_a[1]["messages"][-1]["content"]
        # Disk state is 100% organised
        assert (movies_a / "Movies" / "Iron Man 3 (2013)" / "Iron.Man.3.mp4").is_file()
        assert (movies_a / "TV Shows" / "Reacher" / "Season 02" / "Reacher.2x01.mkv").is_file()
        assert (movies_a / "TV Shows" / "Star Trek Voyager" / "Season 7" / "Voyager.S07E09.mkv").is_file()
        assert not (movies_a / "_listing.txt").exists()
        done_a = [e for e in evs_a if e.get("type") == "done"][0]
        assert done_a["stats"]["efficiency"]["score"] == 100
        assert done_a["stats"]["efficiency"]["tool_calls"] == 1
    finally:
        srv_a.shutdown()
        srv_a.server_close()

    # --- SCENARIO B: Replays exact quirky path+dst / path+src args from the real failing transcript ---
    movies_b = _build_movies_replica("sim_quirky")
    reqs_b: list[dict] = []

    class HandlerB(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            reqs_b.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            n = len(reqs_b)
            if n == 1:
                # Exact quirky mkdir pattern from transcript line 224: path=<root>, dst=<subdir>
                ops = [
                    {"op": "mkdir", "path": str(movies_b), "src": "", "dst": "Movies/2013"},
                    {"op": "mkdir", "path": str(movies_b), "src": "", "dst": "Series/Reacher"},
                ]
                ch = {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "b1", "function": {"name": "file_ops", "arguments": json.dumps({"operations": ops})}},
                ]}, "finish_reason": "tool_calls"}]}
            elif n == 2:
                # Exact quirky move pattern from transcript line 270: path=<root>, relative src & dst into existing Movies/2013
                ops = [
                    {"op": "move", "path": str(movies_b), "src": "Iron Man 3 (2013) [1080p]", "dst": "Movies/2013"},
                    {"op": "move", "path": str(movies_b), "src": "Collections/Pacific Rim", "dst": "Movies/2013"},
                    {"op": "move", "path": str(movies_b), "src": "Reacher.S02.1080p", "dst": "Series/Reacher/Season 02"},
                ]
                ch = {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "b2", "function": {"name": "file_ops", "arguments": json.dumps({"operations": ops})}},
                ]}, "finish_reason": "tool_calls"}]}
            else:
                ch = {"choices": [{"delta": {"content": "Moved both 2013 movies and Reacher cleanly."}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv_b = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HandlerB)
    threading.Thread(target=srv_b.serve_forever, daemon=True).start()
    try:
        async def _run_b():
            cfg = a.Config(url=f"http://127.0.0.1:{srv_b.server_address[1]}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            tb = a.ToolBox()
            tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
            evs = []
            sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=evs.append, think_budget=1024)
            sess.feed(f"Organise {movies_b}")
            await sess.wait_idle()
            await sess.aclose()
            return evs

        evs_b = asyncio.run(_run_b())
        # Scenario B intentionally left 12 items unmoved at root -> _audit_file_ops_layout + _completion_gaps()
        # catches the leftovers and triggers 1 automatic self-correction turn (4 total requests).
        assert len(reqs_b) == 4
        # Step 2 (after mkdir-only step 1) MUST keep thinking enabled
        assert reqs_b[1].get("chat_template_kwargs") == {"enable_thinking": True}
        # Step 3 (after move step 2 with [check] unmoved warnings) keeps full Tier-2 think budget to fix them!
        assert reqs_b[2].get("chat_template_kwargs") == {"enable_thinking": True}
        assert reqs_b[2].get("reasoning_budget_tokens") == 1024
        # Both 2013 movies landed in their own subfolders inside Movies/2013 without mixing files!
        assert (movies_b / "Movies" / "2013" / "Iron Man 3 (2013) [1080p]" / "Iron.Man.3.mp4").is_file()
        assert (movies_b / "Movies" / "2013" / "Pacific Rim" / "Pacific Rim (2013).mp4").is_file()
        assert (movies_b / "Series" / "Reacher" / "Season 02" / "Reacher.2x01.mkv").is_file()
        assert [e for e in evs_b if e.get("type") == "tool_result" and e.get("status") == "error"] == []
    finally:
        srv_b.shutdown()
        srv_b.server_close()

    # --- SCENARIO C: Alternating dir -> read_file -> dir loop under compaction ---
    async def _run_c():
        cfg = a.Config(url="http://127.0.0.1:9/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
        tb = a.ToolBox()
        bulky = ("D:\\Videos\\Movies\\Reacher.S02\\Episode.mkv\n" * 60) + "\n[exit code 0]"

        async def _fake_cmd(args):
            return bulky, False

        async def _fake_read(args):
            return "1\tok\n[lines 1-1 of 1.]", False

        tb.add(a.Tool("run_command", "run", {"type": "object", "properties": {"command": {"type": "string"}}}, _fake_cmd, read_only=False))
        tb.add(a.Tool("read_file", "read", {"type": "object", "properties": {"path": {"type": "string"}}}, _fake_read, read_only=True))
        sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
        sess.events.append({"role": "user", "content": "organise"})

        t1, e1 = await sess._run_tool("run_command", json.dumps({"command": "dir /b /s D:\\Videos\\Movies"}), "id1")
        assert not e1
        sess.events.append({"role": "tool", "tool_call_id": "id1", "content": t1, "_meta": {"name": "run_command", "digest": "dir Movies"}})
        # Simulate compaction clearing id1 BEFORE the alternating call!
        sess._compact_events_once(keep=0, min_clear=100, force=True)
        assert "Already inspected" in sess.events[-1]["content"]
        assert "Re-read a file" not in sess.events[-1]["content"]

        # Intervening read_file (the exact alternating pattern that bypassed _recent_calls[-3:]!)
        t2, e2 = await sess._run_tool("read_file", json.dumps({"path": "a.txt"}), "id2")
        assert not e2

        # 2nd identical dir call MUST be blocked immediately even with read_file in between AND after compaction!
        t3, e3 = await sess._run_tool("run_command", json.dumps({"command": "dir /b /s D:\\Videos\\Movies"}), "id3")
        assert e3 and "already ran this exact" in t3

        # Differently-worded dir command returning identical bulky output MUST be caught by _seen_output_heads even after id1 was [cleared]!
        t4, e4 = await sess._run_tool("run_command", json.dumps({"command": "dir /b /s /d D:\\Videos\\Movies"}), "id4")
        assert not e4 and "Identical to the output already shown above" in t4
        await sess.aclose()

    asyncio.run(_run_c())


def test_sampling_forwarding_pattern_glob_tree_heredoc_and_bounded_30turn_compaction(ws_env, tmp_path_factory):
    """Covers the 4 exact failures from the Nanbeige 4.3 3B run:
    1. settings.json sampling params (temperature/top_p/top_k/min_p/presence_penalty) forwarded to llama-server.
    2. list_dir(max_depth=3, pattern='**/*') still uses fair-budget _list_dir_tree (never flat-dumps 82 lines).
    3. run_command unwraps single-line python3 -c AND bash heredoc `python3 - <<'PYEOF'` cleanly.
    4. _view_compacted() keeps 30-turn tool loops mathematically below 8192 tokens."""
    m = _load_mod("test_mcp_nb", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    # 1) list_dir with match-all pattern="**/*" uses fair-budget tree
    folder = tmp_path_factory.mktemp("nb_media")
    reacher = folder / "Reacher.S02"
    reacher.mkdir()
    for i in range(1, 10):
        (reacher / f"Reacher.2x0{i}.mkv").write_bytes(b"x")
    (folder / "Single Movies").mkdir()
    for i in range(1, 10):
        (folder / "Single Movies" / f"Movie_{i}.mkv").write_bytes(b"x")
    tree_out = m.list_dir(str(folder), max_depth=3, pattern="**/*")
    assert "depth<=3)" in tree_out and "... (+1 more)" in tree_out

    # 2) run_command unwraps python3 heredoc AND single-line python3 -c
    heredoc_cmd = "python3 - <<'PYEOF'\nprint('heredoc_ok', 2 + 2)\nPYEOF"
    assert "heredoc_ok 4" in m.run_command(heredoc_cmd)
    unwrapped = m._unwrap_python_command('python3 -c "print(\'single_ok\')"')
    assert unwrapped is not None and unwrapped[0][0] == sys.executable

    # 3) _view_compacted() keeps a 30-turn tool loop strictly under 8192 * 0.85 even at tok_ratio=2.0
    cfg = a.Config(url="http://127.0.0.1:9/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
    sess._tok_ratio = 2.0
    sess.events.append({"role": "user", "content": "Organise D:\\Videos\\Movies"})
    for i in range(30):
        sess.events.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "python -c " + "x" * 350})}},
        ]})
        sess.events.append({"role": "tool", "tool_call_id": f"c{i}", "content": "line\n" * 60, "_meta": {"name": "run_command", "digest": f"run_command step {i} -> ok"}})
    comp_view = sess._view_compacted()
    assert sess._est_tokens(comp_view) * sess._tok_ratio <= int(8192 * 0.85)

    # 4) LiveSession forwards settings.json sampling params into /chat/completions payload
    captured: list[dict] = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            captured.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            ch = {"choices": [{"delta": {"content": "Done."}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        async def _run_sampling():
            c2 = a.Config(url=f"http://127.0.0.1:{srv.server_address[1]}/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
            s2 = live.LiveSession(c2, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
            s2.sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.05, "presence_penalty": 1.0, "repeat_penalty": 1.0}
            s2.feed("hello there friend please explain")
            await s2.wait_idle()
            await s2.aclose()

        asyncio.run(_run_sampling())
        assert len(captured) == 1
        req = captured[0]
        assert req["temperature"] == 0.6
        assert req["top_p"] == 0.95
        assert req["top_k"] == 20
        assert req["min_p"] == 0.05
        assert req["presence_penalty"] == 1.0
        assert req["repeat_penalty"] == 1.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_file_ops_multi_dst_container_and_exact_unclipped_preview(ws_env, tmp_path_factory):
    """Prevents two subtle bugs from the first successful Nanbeige 4.3 3B run:
    1. Moving multiple folders to a non-existent dst='Movies' must create Movies/ as a container
       (never rename the first folder Iron Man 3 into Movies!).
    2. _preview_dir_tree must never clip filenames with '…' (which broke file_ops on Avatar 4K.mkv)."""
    m = _load_mod("test_mcp_cont", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    live = _load_mod("live", MCP_DIR / "live.py")

    root = tmp_path_factory.mktemp("cont_test")
    (root / "Iron Man 3 (2013) [1080p]").mkdir()
    (root / "Iron Man 3 (2013) [1080p]" / "Iron.Man.3.mp4").write_bytes(b"im3")
    (root / "Pulse (2001) [1080p]").mkdir()
    (root / "Pulse (2001) [1080p]" / "Pulse.2001.mp4").write_bytes(b"pu")
    (root / "Single Movies").mkdir()
    long_fn = "Avatar The Way Of Water (2022) (4K).mkv"
    (root / "Single Movies" / long_fn).write_bytes(b"av")
    (root / "Single Movies" / "Baby Driver (2017) (1080p).mkv").write_bytes(b"bd")
    (root / "Spider-Man.Brand.New.Day.2026.mkv").write_bytes(b"sp")

    # 1) _preview_dir_tree never emits '…' in filenames
    preview = live._preview_dir_tree(root, max_depth=3, max_chars=2800)
    assert long_fn in preview and "…" not in preview

    # 2) Moving 2 folders + 1 .mkv file to non-existent container dst="Movies" / "LooseMovies/" keeps every folder intact
    res = m.file_ops([
        {"op": "move", "src": "Iron Man 3 (2013) [1080p]", "dst": "Movies"},
        {"op": "move", "src": "Pulse (2001) [1080p]", "dst": "Movies"},
        {"op": "move", "src": "Spider-Man.Brand.New.Day.2026.mkv", "dst": "LooseMovies/"},
    ], base_dir=str(root))
    assert "3 succeeded (3 changed), 0 failed" in res
    assert (root / "Movies" / "Iron Man 3 (2013) [1080p]" / "Iron.Man.3.mp4").is_file()
    assert (root / "Movies" / "Pulse (2001) [1080p]" / "Pulse.2001.mp4").is_file()
    assert (root / "LooseMovies" / "Spider-Man.Brand.New.Day.2026.mkv").is_file()


def test_file_ops_post_audit_catches_misplacements_and_triggers_self_correction(ws_env, tmp_path_factory):
    """Catches every misclassification from the real Nanbeige 4.3 3B run:
    - video files placed in _meta/
    - episodic/season folders (Reacher S02/S04, Grand Tour S07E01) placed in Movies/
    - Films/ placed in Series/
    - unmoved movie files left at root
    and triggers one automatic self-correction turn via _completion_gaps()."""
    m = _load_mod("test_mcp_audit", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    root = tmp_path_factory.mktemp("audit_media")
    (root / "Baby Driver (2017).mkv").write_bytes(b"bd")
    (root / "Reacher.S02.1080p").mkdir()
    (root / "Reacher.S02.1080p" / "Reacher.2x01.mkv").write_bytes(b"r2")
    (root / "Grand Tour 2016 S07E01").mkdir()
    (root / "Grand Tour 2016 S07E01" / "gt.mkv").write_bytes(b"gt")
    (root / "Star Trek" / "Films").mkdir(parents=True)
    (root / "Star Trek" / "Films" / "Star Trek (2009).mp4").write_bytes(b"st")
    (root / "Star Trek" / "Voyager" / "Season 1").mkdir(parents=True)
    (root / "Star Trek" / "Voyager" / "Season 1" / "V.S01E01.mkv").write_bytes(b"v")
    (root / "Collections" / "F1 The Movie").mkdir(parents=True)
    (root / "Collections" / "F1 The Movie" / "F1.mkv").write_bytes(b"f1")
    (root / "The Odyssey 2026.mkv").write_bytes(b"od")

    # Simulate the exact broken organisation from the transcript (Series/ already existed)
    bad_res = m.file_ops([
        {"op": "mkdir", "dst": "Series"},
        {"op": "move", "src": "Baby Driver (2017).mkv", "dst": "_meta/"},
        {"op": "move", "src": "Reacher.S02.1080p", "dst": "Movies"},
        {"op": "move", "src": "Grand Tour 2016 S07E01", "dst": "Movies"},
        {"op": "move", "src": "Collections/F1 The Movie", "dst": "Movies"},
        {"op": "move", "src": "Star Trek/Films", "dst": "Series"},
        {"op": "move", "src": "Star Trek/Voyager", "dst": "Series"},
    ], base_dir=str(root))

    # Result layout shows ACTUAL child names inside _meta/, Movies/, Series/
    assert "Baby Driver (2017).mkv" in bad_res
    assert "Reacher.S02.1080p/" in bad_res
    # Every single anomaly is flagged with [check] — including lost parent 'Star Trek' (NOT generic 'Collections'!)
    assert "[check] '_meta/' contains 1 video/large file(s)" in bad_res
    assert "[check] 'Movies/' contains episodic/season item(s):" in bad_res
    assert "Reacher.S02.1080p" in bad_res and "Grand Tour 2016 S07E01" in bad_res
    assert "[check] 'Series/' contains film/movie item(s): Films" in bad_res
    assert "lost parent 'Star Trek'" in bad_res and "lost parent 'Collections'" not in bad_res
    assert "[check] Still unmoved at root of" in bad_res and "The Odyssey 2026.mkv" in bad_res

    # Now fix all anomalies in ONE follow-up file_ops call (grouping Voyager under Series/Star Trek/Voyager) -> ZERO [check] warnings!
    clean_res = m.file_ops([
        {"op": "move", "src": "_meta/Baby Driver (2017).mkv", "dst": "Movies"},
        {"op": "move", "src": "The Odyssey 2026.mkv", "dst": "Movies"},
        {"op": "move", "src": "Movies/Reacher.S02.1080p", "dst": "Series/Reacher/Season 02"},
        {"op": "move", "src": "Movies/Grand Tour 2016 S07E01", "dst": "Series/The Grand Tour/Season 07"},
        {"op": "move", "src": "Series/Films", "dst": "Movies/Star Trek"},
        {"op": "move", "src": "Series/Voyager", "dst": "Series/Star Trek/Voyager"},
        {"op": "delete", "path": "Star Trek"},
        {"op": "delete", "path": "Collections"},
    ], base_dir=str(root))
    assert "[check]" not in clean_res

    # Verify _summary_contradictions catches hallucinated deleted folder in final summary
    cfg = a.Config(url="http://127.0.0.1:9/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
    tb = a.ToolBox()
    sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
    sess._record_file_ops_state(clean_res)
    # Collections was deleted and does NOT appear in Result layout -> claiming Movies/Collections/ is caught!
    contras = sess._summary_contradictions("New layout:\nMovies/Collections/\nSeries/Star Trek/Voyager/")
    assert any("Collections" in c for c in contras)
    # Accurate summary referencing only verified layout has zero contradictions
    assert sess._summary_contradictions("Organised into Movies/ and Series/Star Trek/Voyager/.") == []

    # Verify select_sae_think gives Turn 1 with auto-listing AND pending [check]s full Tier-2 budget!
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=1,
        located=False, did_edit=False, verify_state="none", has_auto_listing=True,
    ) == (False, 1024, 2)
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=2,
        located=False, did_edit=False, verify_state="none",
        last_step_kind="file_ops_ok", has_pending_checks=True,
    ) == (False, 1024, 2)


def test_file_ops_hardening_safety_copy_parity_and_agnostic_audit(ws_env, tmp_path_factory):
    """Covers consolidated file_ops hardening:
    - ambiguous delete rejection & symlink unlink without traversing target
    - copy overwrite refusal, container inference, and directory nesting
    - move/copy into self or descendant rejection + moving dir into existing parent skip
    - Dockerfile.txt -> Dockerfile rename does NOT create a folder
    - .ts code files and non-media dirs (Photos 2019, Class12, docs) are never flagged as media
    - op aliases (mv/cp/rm/rename) accepted by validate_args"""
    m = _load_mod("test_mcp_hard", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    a = _load_mod("agent", MCP_DIR / "agent.py")

    root = tmp_path_factory.mktemp("fops_hard")
    # 1) Ambiguous delete (path + absolute src) rejected
    victim = root / "keep.txt"
    victim.write_text("precious", encoding="utf-8")
    with pytest.raises(m.ToolError, match="Ambiguous delete"):
        m.file_ops([{"op": "delete", "path": str(root), "src": str(victim)}])
    assert victim.is_file()

    # 2) Symlink delete unlinks symlink ONLY without traversing into target directory
    target_dir = root / "real_target"
    target_dir.mkdir()
    (target_dir / "important.txt").write_text("do not delete", encoding="utf-8")
    link_dir = root / "link_to_target"
    try:
        os.symlink(str(target_dir), str(link_dir), target_is_directory=True)
        has_symlink = True
    except (OSError, NotImplementedError):
        has_symlink = False
    if has_symlink:
        res_del = m.file_ops([{"op": "delete", "path": "link_to_target", "recursive": True}], base_dir=str(root))
        assert "1 succeeded (1 changed), 0 failed" in res_del
        assert not link_dir.is_symlink() and not link_dir.exists()
        assert (target_dir / "important.txt").read_text(encoding="utf-8") == "do not delete"

    # 3) Dockerfile.txt -> Dockerfile renames file to file (never creates a folder!)
    (root / "Dockerfile.txt").write_text("FROM alpine\n", encoding="utf-8")
    res_df = m.file_ops([{"op": "move", "src": "Dockerfile.txt", "dst": "Dockerfile"}], base_dir=str(root))
    assert "1 succeeded (1 changed), 0 failed" in res_df
    assert (root / "Dockerfile").is_file() and not (root / "Dockerfile").is_dir()

    # 4) Copy parity: container inference (2+ ops to same dst), overwrite refusal unless overwrite=True
    (root / "a.txt").write_text("v1", encoding="utf-8")
    (root / "b.txt").write_text("v2", encoding="utf-8")
    res_cp = m.file_ops([
        {"op": "copy", "src": "a.txt", "dst": "backup"},
        {"op": "copy", "src": "b.txt", "dst": "backup"},
    ], base_dir=str(root))
    assert "2 succeeded (2 changed), 0 failed" in res_cp
    assert (root / "backup" / "a.txt").read_text(encoding="utf-8") == "v1"
    assert (root / "backup" / "b.txt").read_text(encoding="utf-8") == "v2"
    (root / "a.txt").write_text("v1_new", encoding="utf-8")
    with pytest.raises(m.ToolError, match="Destination already exists"):
        m.file_ops([{"op": "copy", "src": "a.txt", "dst": "backup/a.txt"}], base_dir=str(root))
    assert (root / "backup" / "a.txt").read_text(encoding="utf-8") == "v1"
    m.file_ops([{"op": "copy", "src": "a.txt", "dst": "backup/a.txt", "overwrite": True}], base_dir=str(root))
    assert (root / "backup" / "a.txt").read_text(encoding="utf-8") == "v1_new"

    # 5) Move/copy directory into itself or descendant rejected; move into existing parent is no-op skip
    pkg = root / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "sub" / "f.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(m.ToolError, match="Cannot move directory"):
        m.file_ops([{"op": "move", "src": "pkg", "dst": "pkg/sub/nested"}], base_dir=str(root))
    with pytest.raises(m.ToolError, match="Cannot copy directory"):
        m.file_ops([{"op": "copy", "src": "pkg", "dst": "pkg/sub/copy"}], base_dir=str(root))
    res_noop = m.file_ops([{"op": "move", "src": "pkg", "dst": "."}], base_dir=str(root))
    assert "skip (same path)" in res_noop and (pkg / "sub" / "f.py").is_file()

    # 6) TypeScript (.ts) files and non-media folders (docs, Photos 2019, Class12) NOT flagged by audit
    repo = tmp_path_factory.mktemp("ts_repo")
    (repo / "src").mkdir()
    (repo / "docs").mkdir()
    (repo / "Photos 2019").mkdir()
    (repo / "Class12").mkdir()
    (repo / "app.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (repo / "guide.ts").write_text("export const y = 2;\n", encoding="utf-8")
    res_ts = m.file_ops([
        {"op": "move", "src": "app.ts", "dst": "src/app.ts"},
        {"op": "move", "src": "guide.ts", "dst": "docs/guide.ts"},
    ], base_dir=str(repo))
    assert "[check]" not in res_ts

    # 7) Schema accepts op aliases (mv/rename/cp/rm) and action key
    assert a.validate_args("file_ops", m._FILE_OPS_SCHEMA, {
        "operations": [{"op": "mv", "src": "a", "dst": "b"}, {"action": "cp", "src": "c", "dst": "d"}]
    }) is None


def test_run_command_hardening_venv_cd_and_pgroup(ws_env, tmp_path_factory):
    """Covers run_command & _unwrap_python_command hardening:
    - preserves explicit .venv interpreter paths as argv[0]
    - raises ToolError on missing cd target instead of falling back to ROOT
    - refuses to unwrap chained commands (&& / ; / |)
    - terminates POSIX process groups cleanly on timeout"""
    m = _load_mod("test_mcp_cmd_hard", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    # 1) Explicit interpreter preserved; bare python substituted with sys.executable
    unw_venv = m._unwrap_python_command(r'.venv\Scripts\python.exe -c "print(1)"')
    assert unw_venv is not None and unw_venv[0][0] == r".venv\Scripts\python.exe"
    unw_posix = m._unwrap_python_command('.venv/bin/python -c "print(1)"')
    assert unw_posix is not None and unw_posix[0][0] == ".venv/bin/python"
    unw_bare = m._unwrap_python_command('python3 -c "print(1)"')
    assert unw_bare is not None and unw_bare[0][0] == sys.executable

    # 2) Missing cd target raises ToolError
    with pytest.raises(m.ToolError, match="Directory does not exist"):
        m._unwrap_python_command('cd does_not_exist_xyz && python -c "print(1)"')

    # 3) Chained commands are NOT unwrapped (fall back to native shell)
    assert m._unwrap_python_command('python -c "print(1)" && echo "done"') is None
    assert m._unwrap_python_command('python -c "print(1)" ; echo hi') is None
    assert m._unwrap_python_command('python -c "print(1)" | cat') is None

    # 4) POSIX process-group cleanup kills spawned grandchild on timeout
    if os.name != "nt":
        pid_file = tmp_path_factory.mktemp("pg_kill") / "grandchild.pid"
        cmd = (
            f'"{sys.executable}" -c "import subprocess, sys, time; '
            f'p = subprocess.Popen([sys.executable, \'-c\', \'import time; time.sleep(30)\']); '
            f'open({str(pid_file)!r}, \'w\').write(str(p.pid)); time.sleep(30)"'
        )
        with pytest.raises(m.ToolError, match="timed out"):
            m.run_command(cmd, timeout_seconds=1)
        if pid_file.is_file():
            import time as _t
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            # Grandchild must be dead (os.kill(pid, 0) raises ProcessLookupError)
            _t.sleep(0.1)
            with pytest.raises(ProcessLookupError):
                os.kill(gc_pid, 0)


def test_live_hardening_compaction_denied_verify_perms_and_contradictions(ws_env, tmp_path_factory):
    """Covers consolidated live.py & agent.py hardening:
    - forced compaction with edited file does not raise IndexError
    - forced compaction preserves genuine user request over [harness] nudge
    - _view_compacted enforces strict token bound even when len(events) <= 3
    - denied tool call does NOT set acted=True, step_ok=True, or retry streak
    - mutating file_ops invalidates _verify_state ('passed' -> 'stale')
    - revoked always_allow: [] revokes settings_always while keeping session_always
    - _summary_contradictions flags box-drawing tree markers and ignores past-tense 'Deleted ...'"""
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    # 1) Forced compaction with edited file (no IndexError) + preserves genuine user request over [harness] nudge
    (ws_env / "mod.py").write_text("x = 42\n", encoding="utf-8")
    cfg = a.Config(url="http://127.0.0.1:9/v1", ctx=2048, mode="yolo", workdir=ws_env, light_context=True)
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
    sess._tok_ratio = 2.0
    sess.events = [
        {"role": "user", "content": "ORIGINAL_GENUINE_REQUEST: refactor mod.py cleanly"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"mod.py"}'}}
        ]},
        {"role": "tool", "tool_call_id": "r1", "content": "x = 1\n" * 400, "_meta": {"name": "read_file", "path": "mod.py", "digest": "read mod.py"}},
        {"role": "user", "content": "[harness] Please verify the change."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"mod.py"}'}}
        ]},
        {"role": "tool", "tool_call_id": "e1", "content": "Edited mod.py", "_meta": {"name": "edit_file", "path": "mod.py", "digest": "edit mod.py"}},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "run_command", "arguments": '{"command":"echo hi"}'}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "out\n" * 400, "_meta": {"name": "run_command", "digest": "echo"}},
        {"role": "user", "content": "[harness] Another nudge."},
    ]
    sess._compact_events_once(keep=1, min_clear=80, force=True)
    user_texts = [str(m.get("content") or "") for m in sess.events if m.get("role") == "user"]
    assert any("ORIGINAL_GENUINE_REQUEST" in t for t in user_texts)

    # 2) _view_compacted enforces real token bound even when len(events) <= 3
    cfg_8k = a.Config(url="http://127.0.0.1:9/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
    sess2 = live.LiveSession(cfg_8k, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
    sess2._tok_ratio = 2.0
    sess2.events = [
        {"role": "user", "content": ("Inspect this " + ("payload " * 2000)) + "\n\n[auto-listing big]\n" + ("entry.txt\n" * 600)},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "run_command", "arguments": '{"command":"ls"}'}}
        ]},
        {"role": "tool", "tool_call_id": "t1", "content": "A" * 20000, "_meta": {"name": "run_command", "digest": "ls"}},
    ]
    comp = sess2._view_compacted()
    assert sess2._est_tokens(comp) * sess2._tok_ratio <= int(8192 * 0.85)
    assert any("[trimmed to fit context window]" in str(m.get("content") or "") for m in comp)

    # 3) Denied tool call does NOT set acted=True, step_ok=True, or increment retry streak
    async def _test_denied():
        reqs = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                reqs.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if len(reqs) == 1:
                    ch = {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "deny1", "function": {"name": "run_command", "arguments": '{"command":"rm -rf foo"}'}}
                    ]}, "finish_reason": "tool_calls"}]}
                else:
                    ch = {"choices": [{"delta": {"content": "I'll do that now."}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            c = a.Config(url=f"http://127.0.0.1:{srv.server_address[1]}/v1", ctx=8192, mode="ask", workdir=ws_env, light_context=True)
            perms = a.Permissions("ask", ask=lambda name, args: ("n", "not allowed"))
            s = live.LiveSession(c, a.Workspace(ws_env), tb, perms, on_event=lambda _: None)
            s.feed("delete foo using run_command please")
            await s.wait_idle()
            # Denied tool must not increment retry streak and must record denied meta
            assert s._tool_retry_streak == 0
            tool_evs = [e for e in s.events if e.get("role") == "tool"]
            assert tool_evs and tool_evs[0].get("_meta", {}).get("denied") is True
            # Because acted stayed False, the short narration stub on turn 2 triggered the narration nudge (3 requests)
            assert len(reqs) == 3
            await s.aclose()
        finally:
            srv.shutdown()
            srv.server_close()

    asyncio.run(_test_denied())

    # 4) Mutating file_ops invalidates _verify_state ('passed' -> 'stale')
    async def _test_fops_verify():
        s = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
        s._verify_state = "passed"
        d = tmp_path_factory.mktemp("fops_ver")
        (d / "one.txt").write_text("hi", encoding="utf-8")
        _, is_err = await s._run_tool("file_ops", json.dumps({
            "base_dir": str(d),
            "operations": [{"op": "move", "src": "one.txt", "dst": "two.txt"}],
        }), "fo_v1")
        assert not is_err
        assert s._verify_state == "stale"
        await s.aclose()

    asyncio.run(_test_fops_verify())

    # 5) Revoked always_allow: [] revokes settings_always while keeping session_always
    perms = a.Permissions("ask", ask=lambda name, args: ("a", ""))
    perms.set_settings_always(["run_command", "file_ops"])
    assert perms.is_always_allowed("run_command")
    assert perms.is_always_allowed("file_ops")
    fake_edit = a.Tool("edit_file", "edit", {"type": "object"}, lambda _: ("ok", False), read_only=False)
    ok_edit, _ = perms.check(fake_edit, {})
    assert ok_edit and "edit_file" in perms.session_always
    # Now revoke settings always_allow -> run_command & file_ops revoked, session edit_file preserved
    perms.set_settings_always([])
    assert not perms.is_always_allowed("run_command")
    assert not perms.is_always_allowed("file_ops")
    assert perms.is_always_allowed("edit_file")

    # 6) _summary_contradictions catches box-drawing markers and ignores past-tense 'Deleted ...'
    s_con = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
    s_con._file_ops_deleted = {"Collections"}
    s_con._file_ops_layout_entries = {"movies", "series"}
    assert s_con._summary_contradictions("Final tree:\n├── Collections/\n└── Movies/") != []
    assert s_con._summary_contradictions("Final tree:\n▸ Collections/\n└── Movies/") != []
    assert s_con._summary_contradictions("Deleted Collections/ after moving files into Movies/.") == []
    assert s_con._summary_contradictions("Removed empty folder Movies/Collections/ cleanly.") == []

    # 7) select_sae_think gives 384-token budget on did_edit=True + verify_state='stale'
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=3,
        located=True, did_edit=True, verify_state="stale",
    ) == (False, 384, 1)











