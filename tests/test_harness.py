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
