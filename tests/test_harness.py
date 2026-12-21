"""Characterization tests for the LocalAI Python harness (mcp.py, agent.py, live.py, levers)."""
from __future__ import annotations

import asyncio
import http.server
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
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


def test_indexed_grep_finds_literal_in_large_text_without_rescanning(ws_env, monkeypatch):
    needle = 'ACCT-42.7["beta"] OR #9'
    path = ws_env / "app" / "records.txt"
    path.write_bytes(b"ordinary record\r\n" * 30000 + b"x" * 9000 + needle.encode() + b"y" * 9000)
    (ws_env / ".agent").mkdir()
    (ws_env / ".agent" / "private.txt").write_text(needle)
    (ws_env / "app" / "binary").write_bytes(b"\x00" + needle.encode())
    (ws_env / "node_modules" / "pkg" / "ignored.py").write_text(needle)
    (ws_env / ".gitignore").write_text("local.txt\n")
    (ws_env / "local.txt").write_text(needle)
    m = _load_mod("indexed_grep", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    monkeypatch.setattr(m, "time", types.SimpleNamespace(monotonic=lambda: 100.0))
    result = m.grep(needle, mode="index")
    assert result.startswith("app/records.txt:30001:...") and needle in result
    assert len(result) < 260 and "\n" not in result
    assert str(path) not in m._READ_STATE

    def unexpected_scan(*args, **kwargs):
        pytest.fail("Warm queries must not enumerate the workspace or reopen source text")

    monkeypatch.setattr(m.subprocess, "run", unexpected_scan)
    monkeypatch.setattr(Path, "open", unexpected_scan)
    assert m.grep("acct-42", mode="index").startswith("No matches for")
    assert needle in m.grep("acct-42", mode="index", ignore_case=True, path="app", glob_filter="*.txt")
    assert m.grep(needle, mode="index", glob_filter="*.py").startswith("No matches for")
    assert "app/util.py:1:VALUE = 42" in m.grep("VALUE", mode="index")
    assert len(m.grep("ordinary record", mode="index").splitlines()) == 9
    with pytest.raises(m.ToolError, match="3-200"):
        m.grep("ab", mode="index")
    with pytest.raises(m.ToolError, match="outside the workspace"):
        m.grep(needle, path="..", mode="index")


def test_indexed_grep_refreshes_only_changed_files_and_removes_stale_hits(ws_env, monkeypatch):
    m = _load_mod("indexed_changes", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    now = 100.0
    monkeypatch.setattr(m, "time", types.SimpleNamespace(monotonic=lambda: now))
    assert "app/main.py:1:" in m.grep("greet", mode="index")
    inserted = []
    insert = m._TEXT_INDEX._insert

    def record_insert(db, rel, size):
        inserted.append(rel)
        return insert(db, rel, size)

    monkeypatch.setattr(m._TEXT_INDEX, "_insert", record_insert)
    m.edit_file("app/main.py", "greet", "hello")
    m.write_file("app/new.txt", "needle")
    assert "app/main.py:1:" in m.grep("hello", mode="index", path="app/main.py")
    assert "app/new.txt:1:needle" in m.grep("needle", mode="ranked")
    assert m.grep("greet", mode="index").startswith("No matches for")
    assert inserted == ["app/main.py", "app/new.txt"]
    (ws_env / "app" / "new.txt").rename(ws_env / "moved.txt")
    assert m.grep("needle", mode="index") == "moved.txt:1:needle"
    (ws_env / "moved.txt").unlink()
    assert m.grep("needle", mode="index").startswith("No matches for")
    (ws_env / "outside-edit.txt").write_text("external")
    now += 2.1
    assert m.grep("external", mode="index") == "outside-edit.txt:1:external"


def test_indexed_grep_live_tool_and_followup(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    (ws_env / "tests").mkdir()
    (ws_env / "tests" / "test_case.py").write_text("\n" * 400 + "error_code = 'E-102.3'\n")
    tool = tb.tools["grep"]
    args = {"mode": "index", "pattern": "E-102.3"}
    assert tool.read_only and a.validate_args("grep", tool.schema, args) is None

    async def run():
        return await asyncio.gather(tool.run(args), tool.run({"mode": "index", "pattern": "greet"}))

    (text, err), (other, other_err) = asyncio.run(run())
    assert not err and not other_err and "app/main.py:1:" in other
    session = types.SimpleNamespace(cfg=a.Config(workdir=ws_env))
    shaped = live.LiveSession._shape(session, "grep", args, text)
    assert shaped == "tests/test_case.py:401:error_code = 'E-102.3'"
    ledger = live.FindingsLedger(ws_env)
    ledger.record("grep", args, shaped)
    assert ledger.hit_offset("tests/test_case.py") == 401
    assert ledger.gate("grep", {"mode": "index", "pattern": "E-102.4"}) is None
    assert ledger.gate("grep", {"pattern": "E-102.3"}) is None


def test_single_file_grep_caps_matches_not_context_and_keeps_late_handler(ws_env):
    m = _load_mod("grep_context", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    path = "app/controls.js"
    (ws_env / path).write_text("/* start */\n" * 100 + "setup();\nbtn.onclick = start;\npaint();\n")
    out = m.grep("start|onclick", path=path, context=3)
    assert "app/controls.js:101-setup();\napp/controls.js:102:btn.onclick = start;\napp/controls.js:103-paint();" in out
    assert " files." not in out
    assert m.grep("onclick", path=path) == "app/controls.js:102:btn.onclick = start;"
    assert m.grep("onclick", mode="files").splitlines() == [path]


def test_live_workspace_hits_before_first_generation_and_scoped_read(ws_env, monkeypatch):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    path = "examples/rally-game/screen.html"
    html = ws_env / path
    html.parent.mkdir(parents=True)
    html.write_text(
        "<title>rally</title>\n" + "#start { display: flex; }\n" * 39
        + '<button id="start">CLICK TO START</button>\n<script>\n'
        + "// unrelated source and background rendering\n" * 184
        + "button.addEventListener('click', startGame);\n</script>\n</html>\n"
    )
    (ws_env / "app" / "decoy.txt").write_text("click to start\n")
    request = "In rally, when I press click to start, nothing happens. Please fix."
    prompts = []

    async def simulate(result, url, *, messages, **kwargs):
        prompts.append(messages[-1]["content"])
        result.content = "Located the click binding."
        result.finish_reason = "stop"

    monkeypatch.setattr(live, "stream_async", simulate)

    async def run():
        tb = a.ToolBox()
        mod = tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env), "AGENT_READ_CHARS": "2457"})
        session = live.LiveSession(a.Config(workdir=ws_env), a.Workspace(ws_env), tb, a.Permissions("ask"),
                                   on_event=lambda e: None, simulate=True)
        try:
            session.feed(request)
            await session.wait_idle()
            assert session._last_user_text() == request
            assert f"{path}:227:button.addEventListener" in prompts[0]
            assert f"{path}:41:" in prompts[0]
            assert "unrelated source" not in prompts[0]
            assert str(html) not in mod._READ_STATE
            result, err = await session._run_tool("read_file", json.dumps({"path": path}), "read")
            assert not err and "227\tbutton.addEventListener" in result
            page, err = await session._run_tool("read_file", json.dumps({"path": path, "offset": 1, "limit": 2}), "page")
            assert not err and "1\t<title>" in page and "227\t" not in page
        finally:
            await session.aclose()

    asyncio.run(run())


def test_live_regex_refinements_preserve_single_file_context(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    path = "app/panel.html"
    (ws_env / path).write_text(
        "<title>dashboard</title>\n<button>Click to export</button>\n<script>\n"
        + "// widget setup\n" * 180 + "function exportTable() {\n  const payload =\n"
    )

    async def run():
        tb = a.ToolBox()
        tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
        session = live.LiveSession(a.Config(workdir=ws_env), a.Workspace(ws_env), tb, a.Permissions("ask"),
                                   on_event=lambda e: None)
        session.events = [{"role": "user", "content": "Fix click to export on the dashboard."}]
        try:
            result, err = await session._run_tool("grep", '{"mode":"files","pattern":"dashboard"}', "find")
            assert not err and result.strip() == path
            args = {"path": path, "pattern": "export|click|addEventListener", "context": 3}
            result, err = await session._run_tool("grep", json.dumps(args), "search")
            assert not err and "app/panel.html:185-  const payload =" in result
            assert session.ledger.hit_paths == [path]
            assert session.ledger.gate("grep", {**args, "pattern": "onclick|addEventListener\\('click'|export"}) is None
        finally:
            await session.aclose()

    asyncio.run(run())


def test_workspace_retrieval_across_formats_under_200ms(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    (ws_env / "app" / "importer.py").write_text("def load(stream):\n    skip_rows = 2\n    return read_csv(stream, skiprows=skip_rows)\n")
    (ws_env / "warehouse.toml").write_text("[settings]\nretention_days = 18\n")
    (ws_env / "notes").write_text("a general note\nCopper lanterns belong in the attic.\n")
    (ws_env / "decoy.txt").write_text("notes about the importer\nwarehouse hours\nlanterns\n")
    (ws_env / "records.csv").write_text("".join(f"Entry {i:07d} status OK\n" for i in range(500000)))
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    async def run():
        for query, expected in [
            ("Find entry 0486700 with status OK", "records.csv:486701:Entry 0486700 status OK"),
            ("My importer skips rows", "app/importer.py:2:    skip_rows = 2"),
            ("Where is warehouse retention in days configured?", "warehouse.toml:2:retention_days = 18"),
            ('Find the "copper lanterns"', "notes:2:Copper lanterns belong in the attic."),
        ]:
            start = time.perf_counter()
            result = await tb.workspace_context(query)
            elapsed = time.perf_counter() - start
            assert result.splitlines()[1:2] == [expected], result
            assert elapsed < 0.200, (query, elapsed)
        assert not await tb.workspace_context("no tools, tell me about copper lanterns")
        assert not await tb.workspace_context("xyzzy_nonexistent_84623")
        assert not await tb.workspace_context("Find entry 9999999 with status OK")
        _, err = await tb.tools["edit_file"].run({"path": "warehouse.toml", "old_string": "18", "new_string": "27"})
        assert not err
        result = await tb.workspace_context("warehouse retention")
        assert "warehouse.toml:2:retention_days = 27" in result and "retention_days = 18" not in result

    asyncio.run(run())


def test_cli_injects_ranked_hits_without_model_tool_call(ws_env, monkeypatch):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    agent = a.Agent(a.Config(workdir=ws_env, light_context=True), a.Workspace(ws_env), None, tb, a.Permissions("ask"))
    prompts = []

    async def capture(system, events, *args, **kwargs):
        prompts.append(a.compile_view(events, system, 2)[-1]["content"])
        return "Done"

    monkeypatch.setattr(agent, "_loop", capture)
    asyncio.run(agent.run_turn("Find the definition of greet in this repo"))
    assert "app/main.py:1:def greet(name):" in prompts[0]
    assert "[workspace-hits]" not in agent.ws.transcript_file.read_text()


def test_workspace_evidence_for_ambiguous_source_preserves_permissions(ws_env, monkeypatch):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    (ws_env / "app" / "interface.js").write_text("export const refreshInterval = 750;\n")
    (ws_env / "app" / "interface.test.js").write_text("const refreshInterval = 5; // default interval override\n")
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    agent = a.Agent(a.Config(workdir=ws_env, light_context=True), a.Workspace(ws_env), None, tb, a.Permissions("ask"))

    async def capture(system, events, allowed, *args, **kwargs):
        content = events[-1]["content"].split("[workspace-hits]", 1)[1]
        assert content.splitlines()[1] == "app/interface.js:1:export const refreshInterval = 750;"
        assert "read_file" in allowed
        assert not allowed & {"run_command", "write_file", "edit_file"}
        return "Done"

    monkeypatch.setattr(agent, "_loop", capture)
    asyncio.run(agent.run_turn("What is the default interface refresh interval?"))


def test_ranked_context_includes_body_across_blocks_and_respects_source(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    (ws_env / "app" / "rate.py").write_text(
        "# " + "a" * 3060 + "\ndef computeThrottle():\n"
        "    pending = backlog()\n    if pending:\n        return 750\n    return 0\n"
    )
    (ws_env / "app" / "notes").write_text("network interface on my laptop\nlatest graphics card price\n")
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    async def run():
        result = await tb.workspace_context("What does computeThrottle return with a backlog?")
        assert "app/rate.py:2:def computeThrottle():" in result
        assert "app/rate.py:5:        return 750" in result
        assert not await tb.workspace_context("What is the network interface on my laptop?")
        assert not await tb.workspace_context("What is the latest graphics card price?")
        assert not await tb.workspace_context("Explain computeThrottle in this repo without using tools")

    asyncio.run(run())


def test_ranked_context_resolves_referenced_constants_without_query_overlap(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    (ws_env / "app" / "task.py").write_text("def dispatchParcel():\n    return schedule(BATCH_WINDOW_MS)\n")
    config = ws_env / "app" / "config.py"
    config.write_text("BATCH_WINDOW_MS = 825\n")
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    async def run():
        query = "How long does dispatchParcel wait?"
        result = await tb.workspace_context(query)
        assert "app/task.py:2:    return schedule(BATCH_WINDOW_MS)" in result
        assert "app/config.py:1:BATCH_WINDOW_MS = 825" in result
        config.write_text("\nBATCH_WINDOW_MS = 240\n")
        refreshed = await tb.workspace_context(query)
        assert "app/config.py:2:BATCH_WINDOW_MS = 240" in refreshed and "825" not in refreshed

    asyncio.run(run())


def test_short_symbol_request_follows_method_to_its_decision(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    (ws_env / "app" / "client.js").write_text("function enqueueJob() { return pool.hasCapacity(); }\n")
    (ws_env / "app" / "pool.js").write_text(
        "class Pool { //" + "x" * 3050 + "\n  hasCapacity() {\n    if (this.paused) return false;\n"
        "    this.stats['calls'] += 1;\n    return this.idle > 0;\n  }\n}\n"
    )
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    query = "`enqueueJob`?"
    assert not live.is_low_signal(query) and live.is_low_signal("hi there")
    result = asyncio.run(tb.workspace_context(query))
    assert "app/client.js:1:function enqueueJob" in result
    assert "app/pool.js:3:    if (this.paused) return false;" in result
    assert "app/pool.js:4:    this.stats['calls'] += 1;" in result
    assert "app/pool.js:5:    return this.idle > 0;" in result


def test_number_qualifying_a_symbol_does_not_hide_its_branch(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    (ws_env / "app" / "queue.py").write_text(
        "def choose_lane(count):\n    if count > 450:\n        return expedited()\n    return normal()\n"
    )
    (ws_env / "app" / "data").write_text("450 units\n" * 5000)
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    result = asyncio.run(tb.workspace_context("Which lane does choose_lane use above 450 units?"))
    assert "app/queue.py:3:        return expedited()" in result
    assert "app/data:" not in result


def test_stemmed_passages_find_branch_and_refresh_after_external_edit(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    source = ws_env / "app" / "limits.js"
    source.write_text("function allocate() {\n  if (allocatingResources && processingJobs) {\n    return 317;\n  }\n}\n")
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    async def run():
        query = "What does the function return when allocation processes use available memory?"
        assert "app/limits.js:3:    return 317;" in await tb.workspace_context(query)
        query = "Why does allocating resources depend on free memory?"
        assert "app/limits.js:3:    return 317;" in await tb.workspace_context(query)
        assert not a.workspace_lookup_allowed("How much memory is available?", "live")
        assert not a.workspace_lookup_allowed("Free memory?", "live")
        source.write_text("function reset() { return null; }\n")
        assert "app/limits.js:" not in await tb.workspace_context(query)
        assert not await tb.workspace_context("How much memory is available right now?")

    asyncio.run(run())


def test_ranked_context_follows_quoted_resource_key(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    (ws_env / "app" / "billing.py").write_text("def issue_receipt():\n    return lookup('receipt-paper')\n")
    (ws_env / "app" / "stock.xml").write_text('<stock>\n  <item key="receipt-paper" width="57"/>\n</stock>\n')
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    result = asyncio.run(tb.workspace_context("What width does `issue_receipt` use?"))
    assert 'app/stock.xml:2:  <item key="receipt-paper" width="57"/>' in result


def test_version_question_about_named_code_is_not_a_public_lookup(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    (ws_env / "app" / "build.py").write_text("def validateReleaseTag(tag):\n    return tag or 'dev'\n")
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    async def run():
        q = "Which version does validateReleaseTag choose for a blank tag?"
        assert "app/build.py:2:    return tag or 'dev'" in await tb.workspace_context(q)
        assert not await tb.workspace_context("Search the web for validateReleaseTag")
        assert not await tb.workspace_context("Which version did OpenAI release?")

    asyncio.run(run())


def test_conditional_request_with_public_cue_uses_local_evidence(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")
    (ws_env / "app" / "billing.py").write_text("def delete_invoice():\n    current_invoice = None\n")
    (ws_env / "app" / "notes").write_text("The latest release of Python\n")
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    async def run():
        question = "What happens to the current invoice after the user deletes it?"
        assert "app/billing.py:2:    current_invoice = None" in await tb.workspace_context(question)
        question = "Which invoice version does billing use if the current invoice is deleted?"
        assert "app/billing.py:2:    current_invoice = None" in await tb.workspace_context(question)
        question = "How does billing list the current invoice version?"
        assert "app/billing.py:2:    current_invoice = None" in await tb.workspace_context(question)
        assert not await tb.workspace_context("When was the latest release of Python?")

    asyncio.run(run())


def test_ranked_search_follows_named_scope_beyond_initial_blocks(ws_env):
    m = _load_mod("long_scope_mcp", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    (ws_env / "app" / "parser.py").write_text(
        "async def parseBundle(\n    raw,\n):\n    def helper():\n        return raw\n"
        + "    consume_next_record()\n" * 370
        + "    if invalid_checksum():\n        return quarantine()\n"
    )
    result = m.grep("What happens to an invalid checksum in parseBundle?", mode="ranked")
    assert "app/parser.py:377:        return quarantine()" in result


def test_ranked_search_finds_implementation_behind_repeated_labels(ws_env):
    m = _load_mod("scope_recall", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    (ws_env / "app" / "movies.py").write_text(
        "class Rental:\n    def extend(self, days):\n        return 3 * days\n"
    )
    (ws_env / "app" / "forms.py").write_text(
        'print("movies rental extend ongoing subscriptions by extra days")\n' * 2100
    )
    result = m.grep("How much does it cost to extend rental by extra days for movies with ongoing subscriptions?",
                    mode="ranked")
    assert "app/movies.py:3:        return 3 * days" in result


def test_ranked_passage_includes_neighbours_across_storage_boundary(ws_env):
    m = _load_mod("passage_edges", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    (ws_env / "app" / "batch.py").write_text(
        "# " + "x" * 3068 + "\n@interval(37)\n"
        "def refresh_inventory():\n    return sync()\n"
    )
    result = m.grep("Where is the inventory refresh?", mode="ranked")
    assert "app/batch.py:2:@interval(37)" in result
    assert "app/batch.py:3:def refresh_inventory():" in result
    assert "app/batch.py:4:    return sync()" in result


def test_semantic_search_adds_nonliteral_passages_and_rechecks_edits(ws_env, monkeypatch):
    m = _load_mod("semantic_mcp", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    (ws_env / "app" / "note.txt").write_text("Where to send a parcel to the depot\n")
    policy = ws_env / "app" / "route.py"
    policy.write_text("def dispatch():\n    return carrier('northern')\n")

    class SemanticIndex:
        def refresh(self, db):
            self.db = db

        def nearest(self, request):
            return [row[0] for row in self.db.execute(
                "SELECT p.rowid FROM passages p JOIN blocks b ON b.rowid=p.block WHERE b.path='app/route.py'"
            )]

        @property
        def scorer(self):
            return self

        def score(self, request, documents):
            return [float("dispatch" in text) for text in documents]

    monkeypatch.setattr(m._TEXT_INDEX, "semantic", SemanticIndex())
    query = "Where to send a parcel to the depot?"
    assert "app/route.py:2:    return carrier('northern')" in m.grep(query, mode="ranked")
    policy.write_text("def dispatch():\n    return carrier('southern')\n")
    result = m.grep(query, mode="ranked")
    assert "app/route.py:2:    return carrier('southern')" in result and "northern" not in result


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
        # Named host folder is auto-indexed, so repeat list_dir/dir lookups are refused.
        # The explore command must stay run_command and never be rewritten to grep.
        tool_calls = [e for e in evs if e.get("type") == "tool_call" and e.get("status") == "pending"]
        assert any(e.get("name") == "run_command" for e in tool_calls)
        assert not any(e.get("name") == "grep" for e in tool_calls)
        tool_results = [e for e in evs if e.get("type") == "tool_result"]
        assert any("INDEX complete" in str(e.get("content") or "") for e in tool_results)
        assert not any("Tool crashed" in str(e.get("content") or "") for e in tool_results)
        done = [e for e in evs if e.get("type") == "done"]
        assert len(done) == 1 and "proposed Jellyfin folder structure" in done[0]["content"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_inproc_mcp_toolbox_and_windows_json_repair(ws_env):
    a = _load_mod("agent", MCP_DIR / "agent.py")

    # 1) In-process ToolBox loads all built-in tools without spawning a subprocess
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    assert set(tb.tools) == {
        "glob", "list_dir", "grep", "read_file", "write_file",
        "edit_file", "file_ops", "run_command", "web_search", "web_fetch", "system_info",
        "find_duplicates", "dedupe_files",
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
        assert calls_seen[4].get("reasoning_effort") == "none"
        assert calls_seen[4].get("reasoning_budget_tokens") == 512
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

    # 2) Unbatched single-call shell trickle (e.g. mkdir A -> move A -> mkdir B) triggers shell consolidation cue
    em_shell = live.EfficiencyMonitor()
    for step in range(1, 4):
        em_shell.record_step([("run_command", False, True, False)])
    cue = em_shell.check(3, ctx_fill=0.3)
    assert "[efficiency]" in cue and "ONE single script/command" in cue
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

    # 5) A stalled read-only streak keeps the full budget: that is when the model must work out what it is missing
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=4,
        located=True, did_edit=False, verify_state="none", last_step_kind="read",
    ) == (False, 1024, 2)
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=2, steps_done=4,
        located=True, did_edit=True, verify_state="failed",
    ) == (False, 1024, 2)

    # 6) Repeatedly paging the same file (e.g. _listing.txt) triggers the paging-spiral cue
    em_page = live.EfficiencyMonitor()
    em_page.record_step([("read_file", False, False, False), ("read_file", False, False, False)],
                        read_paths=["D:\\Videos\\Movies\\_listing.txt", "D:\\Videos\\Movies\\_listing.txt"])
    em_page.record_step([("read_file", False, False, False)],
                        read_paths=["D:\\Videos\\Movies\\_listing.txt"])
    page_cue = em_page.check(2, ctx_fill=0.4)
    assert "[efficiency]" in page_cue and "paged" in page_cue and "3+ times" in page_cue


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


def test_media_tree_routing_merge_script_and_truncation(ws_env, tmp_path_factory):
    """External media trees: glob stays in the workspace, list_dir marks extensionless files,
    a shallower re-list is blocked with the subtree already in hand, same-named folders merge,
    collisions quarantine, dry_run and a local script do not mutate until asked, and a cut-off
    file_ops array keeps the complete prefix."""
    m = _load_mod("test_mcp_media_route", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")

    external = m.glob(r"D:\Videos\Movies\**\*")
    assert "list_dir" in external and "workspace" in external
    assert "No files" not in external

    media = tmp_path_factory.mktemp("ext_media")
    blob = media / "Avatar.Fire.And.Ash"
    blob.write_bytes(b"\x00" * 64)
    (media / "Reacher").mkdir()
    (media / "Reacher" / "Season 02").mkdir()
    (media / "Reacher" / "Season 02" / "e1.mkv").write_bytes(b"e1")
    listing = m.list_dir(str(media), max_depth=2)
    assert "[file no-ext]" in listing and "Avatar.Fire.And.Ash" in listing
    assert "(64 B)" in listing
    assert "[dir] Reacher/" in listing
    with pytest.raises(m.ToolError, match="FILE"):
        m.list_dir(str(blob))

    led = live.FindingsLedger(ws_env)
    led.record("list_dir", {"path": str(media), "max_depth": 2}, listing)
    blocked = led.near_duplicate("list_dir", {"path": str(media), "max_depth": 1})
    assert blocked and "already have this subtree" in blocked
    assert "Use max_depth" not in blocked
    assert "dry_run=false" in blocked and "dry_run=true" not in blocked
    assert led.near_duplicate("list_dir", {"path": str(media), "max_depth": 3}) is None
    assert led.near_duplicate("list_dir", {"path": str(media), "max_depth": 2, "sort": "size"}) is not None
    assert led.near_duplicate("list_dir", {"path": str(media), "max_depth": 2, "pattern": "*.mkv"}) is not None
    assert led.near_duplicate("list_dir", {"path": str(media), "max_depth": 2, "limit": 200}) is None
    led.record("list_dir", {"path": str(media), "max_depth": 1}, "shallow only")
    cited = led.near_duplicate("list_dir", {"path": str(media), "max_depth": 1})
    assert cited and "max_depth=2" in cited and "shallow only" not in cited

    assert "ONE mutating call" in live.LIVE_PROMPT
    assert "dry_run=false" in live.LIVE_PROMPT
    assert "then the same script" not in live.LIVE_PROMPT
    assert "do not dry_run first" in live.LIVE_PROMPT
    assert "They run together" in live.LIVE_PROMPT
    assert "same size is only a candidate" in live.LIVE_PROMPT
    assert "find_duplicates" in live.LIVE_PROMPT
    assert "integer byte size" not in live.LIVE_PROMPT
    assert "sizes already shown are enough" not in live.LIVE_PROMPT
    assert live.mutation_effect("file_ops", {"operations": [{"op": "move"}], "dry_run": True}) is False
    assert live.mutation_effect("file_ops", {"operations": [{"op": "move"}]}) is True
    assert live.mutation_effect("run_command", {"script": "print(1)", "cwd": str(media), "dry_run": True}) is False
    assert live.mutation_effect("run_command", {"script": "print(1)", "cwd": str(media), "dry_run": False}) is False
    assert live.mutation_effect("run_command", {"script": "import os\nfor dp,dn,fn in os.walk(root):\n    print(os.path.getsize(p))", "dry_run": False}) is False
    assert live.mutation_effect("run_command", {"script": "import shutil\nshutil.move(a, b)", "dry_run": False}) is True
    assert live.select_sae_think(
        1024, no_think=False, retry_streak=0, steps_done=2,
        located=True, did_edit=False, verify_state="none", last_step_kind="read",
    ) == (False, 1024, 2)
    preview = live._preview_dir_tree(media, max_depth=2, max_chars=8000)
    assert "act now in ONE call" in preview and "dry_run first" in preview
    assert "dry_run then apply" not in preview

    root = tmp_path_factory.mktemp("merge_media")
    (root / "Movies" / "F1 The Movie").mkdir(parents=True)
    (root / "Movies" / "F1 The Movie" / "F1.mkv").write_bytes(b"old")
    (root / "Loose" / "F1 The Movie").mkdir(parents=True)
    (root / "Loose" / "F1 The Movie" / "F1.mkv").write_bytes(b"new")
    (root / "Loose" / "F1 The Movie" / "extra.srt").write_text("sub", encoding="utf-8")
    (root / "Star Trek" / "Films").mkdir(parents=True)
    (root / "Star Trek" / "Films" / "a.mp4").write_bytes(b"a")

    plan = m.file_ops(
        [{"op": "move", "src": "Loose/F1 The Movie", "dst": "Movies/F1 The Movie"}],
        base_dir=str(root),
        dry_run=True,
    )
    assert "would merge" in plan and "Nothing was changed" in plan
    assert "collision" in plan
    assert (root / "Loose" / "F1 The Movie" / "F1.mkv").read_bytes() == b"new"

    with pytest.raises(m.ToolError, match="recursive deletes"):
        m.file_ops(
            [
                {"op": "move", "src": "Loose/F1 The Movie", "dst": "Movies/F1 The Movie"},
                {"op": "delete", "path": "Star Trek", "recursive": True},
            ],
            base_dir=str(root),
        )
    assert (root / "Loose" / "F1 The Movie").is_dir()

    merged = m.file_ops(
        [{"op": "move", "src": "Loose/F1 The Movie", "dst": "Movies/F1 The Movie"}],
        base_dir=str(root),
    )
    assert "merge" in merged
    assert (root / "Movies" / "F1 The Movie" / "F1.mkv").read_bytes() == b"old"
    assert (root / "Movies" / "F1 The Movie" / "extra.srt").read_text(encoding="utf-8") == "sub"
    assert not (root / "Movies" / "F1 The Movie" / "F1 The Movie").exists()
    quarantined = list((root / "_quarantine").rglob("F1.mkv"))
    assert quarantined and quarantined[0].read_bytes() == b"new"
    assert not (root / "Loose" / "F1 The Movie").exists()

    # Directory delete listed before the move still runs after it, so the emptied parent is removed.
    emptied = m.file_ops(
        [
            {"op": "delete", "path": "Star Trek"},
            {"op": "move", "src": "Star Trek/Films", "dst": "Movies/Star Trek"},
        ],
        base_dir=str(root),
    )
    assert "0 failed" in emptied
    assert not (root / "Star Trek").exists()
    assert (root / "Movies" / "Star Trek" / "a.mp4").is_file()

    # A delete of the destination itself stays before the move. Deferring it would nest, then fail to remove.
    (root / "Movies" / "Old").mkdir()
    (root / "Fresh").mkdir()
    (root / "Fresh" / "keep.txt").write_text("keep", encoding="utf-8")
    replaced = m.file_ops(
        [
            {"op": "delete", "path": "Movies/Old"},
            {"op": "move", "src": "Fresh", "dst": "Movies/Old"},
        ],
        base_dir=str(root),
    )
    assert "0 failed" in replaced
    assert (root / "Movies" / "Old" / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (root / "Movies" / "Old" / "Fresh").exists()

    fitted = m.file_ops(
        [{"op": "mkdir", "path": f"slot{i}"} for i in range(81)],
        base_dir=str(root),
        truncated=True,
    )
    assert "[truncated]" in fitted and "80" in fitted
    assert (root / "slot0").is_dir() and (root / "slot79").is_dir()
    assert not (root / "slot80").exists()

    huge = [{"op": "move", "src": f"Release Name {i} 1080p", "dst": f"Movies/Title {i}"} for i in range(81)]
    with pytest.raises(m.ToolError, match="too large"):
        m.file_ops(huge, base_dir=str(root))

    raw = (
        '{"base_dir": "D:\\\\Videos", "operations": '
        '[{"op": "move", "src": "A", "dst": "Movies/A"}, {"op": "move", "src": "B The Movie'
    )
    fixed = a.repair_json_args(raw)
    assert fixed is not None
    salvaged = json.loads(fixed)
    assert salvaged["truncated"] is True
    assert salvaged["base_dir"] == "D:\\Videos"
    assert salvaged["operations"] == [{"op": "move", "src": "A", "dst": "Movies/A"}]

    folder = tmp_path_factory.mktemp("script_cwd")
    (folder / "A").mkdir()
    (folder / "A" / "a.txt").write_text("a", encoding="utf-8")
    script = (
        "import shutil\n"
        "from pathlib import Path\n"
        "shutil.move(str(Path('A')), str(Path('B')))\n"
        "print('moved', Path('B').exists())\n"
    )
    dry = m.run_command(script=script, cwd=str(folder), language="python", dry_run=True, timeout_seconds=30)
    assert "DRY_RUN move" in dry and "[exit code 0]" in dry
    assert (folder / "A" / "a.txt").is_file()
    assert not (folder / "B").exists()
    applied = m.run_command(script=script, cwd=str(folder), language="python", dry_run=False, timeout_seconds=30)
    assert "[exit code 0]" in applied
    assert (folder / "B" / "a.txt").read_text(encoding="utf-8") == "a"
    assert not (folder / "A").exists()

    with pytest.raises(m.ToolError, match="was not started") as blocked_scan:
        m.run_command(
            script="import os, hashlib\nfor dp, dns, fns in os.walk(r'C:\\\\'):\n    hashlib.md5(open('x','rb').read())\n",
            cwd=str(folder),
            language="python",
            timeout_seconds=30,
        )
    assert "flatten" not in str(blocked_scan.value).lower()
    assert "find_duplicates" in str(blocked_scan.value)
    assert "Same size is only a candidate" in str(blocked_scan.value)
    sampled = m.run_command(
        script=(
            "import os, hashlib\n"
            "for dp, dns, fns in os.walk('.'):\n"
            "    for f in fns:\n"
            "        p=os.path.join(dp,f)\n"
            "        print(hashlib.md5(open(p,'rb').read(16)).hexdigest(), os.path.getsize(p))\n"
        ),
        cwd=str(folder),
        language="python",
        timeout_seconds=30,
    )
    assert "[exit code 0]" in sampled
    sized = m.run_command(
        script=(
            "import os, hashlib\n"
            "for dp, dns, fns in os.walk('.'):\n"
            "    for f in fns:\n"
            "        p=os.path.join(dp,f)\n"
            "        print(os.path.getsize(p), p)\n"
        ),
        cwd=str(folder),
        language="python",
        timeout_seconds=30,
    )
    assert "[exit code 0]" in sized and "a.txt" in sized
    (folder / "keep").mkdir()
    (folder / "keep" / "x.txt").write_text("x", encoding="utf-8")
    stuck = m.run_command(
        script="import os\nos.rmdir('keep')\n",
        cwd=str(folder),
        language="python",
        timeout_seconds=30,
    )
    assert "directory is not empty" in stuck.lower() or "WinError 145" in stuck
    assert "Remove only the inner directory" in stuck
    assert (folder / "keep" / "x.txt").is_file()


def _accounted_index_lines(text: str) -> int:
    """Count files represented in a file index: one per file line, N per closed range."""
    n = 0
    for ln in text.splitlines():
        if ln.startswith("INDEX ") or ln.endswith("(empty)"):
            continue
        if " .. " in ln:
            count = ln.split("  ")[1].split()[0]
            n += int(count)
        elif " B  " in ln:
            n += 1
    return n


def _deep_media_library(root: Path) -> dict[str, int]:
    """The shape that a depth-3 sketch hides: release folders under Series/Show/Season."""
    sizes: dict[str, int] = {}

    def put(rel: str, size: int) -> None:
        path = root.joinpath(*rel.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x00" * size)
        sizes[rel] = size

    put("Movies/Avatar.Fire.And.Ash", 73)
    put("Movies/Sicario/KINGDOM RG.nfo", 11)
    put("Movies/Sicario/Sicario.mkv", 50)
    put("Series/Reacher/Season 2/Reacher S02/Reacher.2x01.mkv", 20)
    put("Series/Reacher/Season 2/Reacher S02/Reacher.2x08.mkv", 21)
    for ep in range(2, 8):
        put(
            f"Series/Reacher/Season 2/Reacher.S02.release/Reacher.2x0{ep}.mkv",
            100 + ep,
        )
    season_total = 0
    for ep in range(1, 16):
        sz = 1000 + ep
        put(f"Series/Voyager/Season 1/Voyager.S01E{ep:02d}.mkv", sz)
        season_total += sz
    put("Series/The Grand Tour/Season 7/release/episode.mkv", 63)
    put("Series/The Grand Tour/Season 7/release/episode.nfo", 4)
    put("Series/The Grand Tour/Season 7/release/from.txt", 2)
    put("CoverArt/Pulse 2001", 52)
    (root / "Films").mkdir()
    sizes["__voyager_season_1__"] = season_total
    return sizes


def test_file_index_is_sufficient_where_depth_sketch_hides_files(tmp_path):
    """A depth-3 sketch of Series/Show/Season/release never names the video. The file index does."""
    live = _load_mod("live_index_sufficient", MCP_DIR / "live.py")
    root = tmp_path / "Movies"
    root.mkdir()
    sizes = _deep_media_library(root)
    on_disk = sum(1 for p in root.rglob("*") if p.is_file())

    sketch = live._preview_dir_tree(root, max_depth=3, max_chars=8000)
    assert "Reacher.2x01.mkv" not in sketch
    assert "Voyager.S01E01.mkv" not in sketch

    idx = live._file_index(root, max_chars=12000)
    assert idx.complete and idx.n_files == on_disk == idx.n_accounted
    assert _accounted_index_lines(idx.text) == on_disk
    assert "73 B  Movies/Avatar.Fire.And.Ash" in idx.text
    assert "Reacher.2x01.mkv" in idx.text and "Reacher.2x08.mkv" in idx.text
    assert "KINGDOM RG.nfo" in idx.text and "from.txt" in idx.text and "episode.nfo" in idx.text
    assert "52 B  CoverArt/Pulse 2001" in idx.text
    assert "0 B  Films/ (empty)" in idx.text
    voyager = (
        f"Series/Voyager/Season 1/  15 .mkv  {sizes['__voyager_season_1__']} B  "
        "Voyager.S01E01.mkv .. Voyager.S01E15.mkv"
    )
    assert voyager in idx.text
    assert "Reacher.S02.release/  6 .mkv" in idx.text
    assert "INDEX complete" in idx.text
    assert "complete exact folder inventory above" in idx.text
    assert "…" not in idx.text
    assert "call list_dir" not in idx.text


def test_complete_index_blocks_relist_print_walk_and_artifact_paging(tmp_path):
    """After a complete index, another listing is refused. A script that moves files is not."""
    live = _load_mod("live_index_gate", MCP_DIR / "live.py")
    root = tmp_path / "library"
    root.mkdir()
    _deep_media_library(root)
    idx = live._file_index(root)
    assert idx.complete
    roots = [str(root)]
    child = str(root / "Series" / "Reacher")
    other = tmp_path / "elsewhere"
    other.mkdir()

    blocked_child = live.index_lookup_block(roots, "list_dir", {"path": child, "max_depth": 3})
    assert blocked_child and "INDEX complete" in blocked_child and "Do not list_dir" in blocked_child
    assert live.index_lookup_block(roots, "list_dir", {"path": str(root)})
    assert live.index_lookup_block(roots, "list_dir", {"path": str(tmp_path)}) is None
    assert live.index_lookup_block(roots, "list_dir", {"path": str(other)}) is None

    survey = (
        "import os\n"
        f"for dp, dns, fns in os.walk(r'{root}'):\n"
        "    for f in fns:\n"
        "        print(os.path.getsize(os.path.join(dp, f)), os.path.join(dp, f))\n"
    )
    assert live.index_lookup_block(roots, "run_command", {"script": survey, "cwd": str(root)})
    assert live.index_lookup_block(
        roots, "run_command", {"command": f'dir /b /s "{root}"'}
    )
    assert live.index_lookup_block(
        roots, "run_command", {"script": "import os\nfor dp, dns, fns in os.walk(r'C:\\\\Windows'):\n    print(dp)"}
    ) is None
    mutate = "import shutil\nshutil.move(a, b)\n"
    assert live.index_lookup_block(roots, "run_command", {"script": mutate, "cwd": str(root)}) is None
    assert live.index_lookup_block(
        roots, "read_file", {"path": ".agent/artifacts/0043_run_command.txt"}
    )
    assert live.index_lookup_block(roots, "read_file", {"path": "mcp/live.py"}) is None
    assert live.index_lookup_block([], "list_dir", {"path": child}) is None


def test_index_ranges_match_byte_totals_and_a_stopped_walk_is_not_complete(tmp_path):
    """A closed range's byte total is the sum of those files. A capped walk must not say it is complete."""
    live = _load_mod("live_index_honest", MCP_DIR / "live.py")
    root = tmp_path / "library"
    root.mkdir()
    sizes = _deep_media_library(root)

    listed = live.prompt_dir_listing(root, full_index=True, max_chars=12000)
    sketch = live.prompt_dir_listing(root, full_index=False, max_chars=8000)
    assert listed.complete
    assert "Voyager.S01E15.mkv" in listed.text
    assert "Voyager.S01E01.mkv" not in sketch.text
    season = next(ln for ln in listed.text.splitlines() if "Series/Voyager/Season 1/" in ln and " .. " in ln)
    assert f"{sizes['__voyager_season_1__']} B" in season
    assert season.split("  ")[1].startswith("15 ")

    stopped = live._file_index(root, visit_cap=3)
    assert stopped.complete is False
    assert "INDEX incomplete" in stopped.text
    assert "complete exact folder inventory" not in stopped.text
    assert live.index_lookup_block([], "list_dir", {"path": str(root)}) is None


def _independent_duplicate_groups(root: Path) -> list[list[Path]]:
    """Content identity from a separate walk: size first, then sha256 of size collisions only."""
    import hashlib
    from collections import defaultdict

    by_size: dict[int, list[Path]] = defaultdict(list)
    for path in root.rglob("*"):
        if path.is_file() and "_quarantine" not in path.parts:
            by_size[path.stat().st_size].append(path)
    groups: list[list[Path]] = []
    for paths in by_size.values():
        if len(paths) < 2:
            continue
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            by_hash[digest].append(path)
        for same in by_hash.values():
            if len(same) > 1:
                groups.append(sorted(same, key=lambda p: str(p).lower()))
    return groups


def test_duplicate_identity_requires_matching_bytes(tmp_path):
    """Same size is not a duplicate. Same bytes are, and the measured counts match an independent scan."""
    m = _load_mod("test_mcp_dup_identity", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(tmp_path / "ws")})
    root = tmp_path / "scan"
    root.mkdir()
    (root / "alpha.bin").write_bytes(b"AAAA")
    (root / "beta.bin").write_bytes(b"BBBB")
    (root / "alpha-copy.bin").write_bytes(b"AAAA")
    (root / "unique.bin").write_bytes(b"CCCCCC")

    scan = m.scan_duplicates(root)
    independent = _independent_duplicate_groups(root)
    assert scan["n_files"] == 4
    assert scan["duplicate_groups"] == len(independent) == 1
    assert scan["extra_copies"] == 1
    assert scan["size_only_groups"] == 1
    names = {p.name for p in scan["groups"][0]["paths"]}
    assert names == {"alpha.bin", "alpha-copy.bin"}
    assert "beta.bin" not in names
    report = m.find_duplicates(str(root))
    assert "duplicate groups: 1" in report
    assert "extra copies: 1" in report
    assert "size groups whose files were not all identical: 1" in report
    assert "Nothing was changed." in report
    assert (root / "alpha.bin").read_bytes() == b"AAAA"
    assert (root / "beta.bin").read_bytes() == b"BBBB"


def test_duplicate_report_stays_compact_and_matches_disk(tmp_path):
    """A noisy tree must not dump every path. The report counts stay equal to the files on disk."""
    m = _load_mod("test_mcp_dup_report", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(tmp_path / "ws")})
    live = _load_mod("live_dup_report", MCP_DIR / "live.py")
    root = tmp_path / "library"
    root.mkdir()
    for i in range(40):
        (root / f"same-size-{i:02d}.dat").write_bytes(bytes([i]) * 32)
    payload = b"duplicate-payload" * 20
    (root / "setup.exe").write_bytes(payload)
    (root / "setup (1).exe").write_bytes(payload)
    (root / "setup (2).exe").write_bytes(payload)
    nested = root / "pkg" / "docs"
    nested.mkdir(parents=True)
    (nested / "note.gif").write_bytes(b"GIFNOTE")
    (root / "pkg" / "other").mkdir()
    (root / "pkg" / "other" / "note.gif").write_bytes(b"GIFNOTE")

    before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report = m.duplicate_report(str(root))
    after = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert after == before
    independent = _independent_duplicate_groups(root)
    scan = m.scan_duplicates(root)
    assert scan["duplicate_groups"] == len(independent)
    assert scan["extra_copies"] == sum(len(g) - 1 for g in independent)
    assert f"duplicate groups: {scan['duplicate_groups']}" in report
    assert f"extra copies: {scan['extra_copies']}" in report
    assert f"scanned: {scan['n_files']} files, {scan['total_bytes']} B" in report
    assert len(report) <= m._DUP_REPORT_CAP
    assert report.count("\n") < 40
    assert "same-size-00.dat" not in report
    assert "setup (1).exe" in report
    assert "Leave in place" in report
    assert live.asks_duplicates("Get me a list of duplicate files in: Downloads")
    assert not live.asks_duplicates("organise this folder")


def test_duplicate_request_resolves_folder_and_dedupe_moves_only_loose_extras(tmp_path, monkeypatch):
    """Bare folder names resolve, a list scan does not mutate, and dedupe leaves tree paths in place."""
    home = tmp_path / "home"
    downloads = home / "Downloads"
    downloads.mkdir(parents=True)
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    m = _load_mod("test_mcp_dup_safe", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(tmp_path / "ws")})
    live = _load_mod("live_dup_safe", MCP_DIR / "live.py")

    payload = b"installer-bytes" * 8
    (downloads / "Tool.exe").write_bytes(payload)
    (downloads / "Tool (1).exe").write_bytes(payload)
    lang = downloads / "DriverPack" / "ENU"
    other = downloads / "DriverPack" / "DEU"
    lang.mkdir(parents=True)
    other.mkdir(parents=True)
    (lang / "note.gif").write_bytes(b"NOTE")
    (other / "note.gif").write_bytes(b"NOTE")
    (downloads / "readme.txt").write_bytes(b"hello")
    (downloads / "notes.txt").write_bytes(b"world!")

    assert m.known_folder("Downloads") == downloads.resolve()
    extracted = live._extract_prompt_dirs("Get me a list of duplicate files in: Downloads")
    assert extracted and extracted[0] == downloads.resolve()
    block = live.duplicate_report_block(downloads)
    assert "[duplicate-report" in block
    assert "identity: same byte size AND same sha256" in block
    assert "Tool (1).exe" in block
    assert "DriverPack" in block

    preview = m.dedupe_files(str(downloads), dry_run=True)
    assert "Nothing was changed." in preview
    assert (downloads / "Tool (1).exe").is_file()
    assert (lang / "note.gif").is_file() and (other / "note.gif").is_file()

    before_files = sum(1 for p in downloads.rglob("*") if p.is_file())
    result = m.dedupe_files(str(downloads), dry_run=False)
    assert f"before: {before_files} files" in result
    assert "moved: 1 loose extras" in result
    assert not (downloads / "Tool (1).exe").exists()
    assert (downloads / "Tool.exe").read_bytes() == payload
    assert (lang / "note.gif").read_bytes() == b"NOTE"
    assert (other / "note.gif").read_bytes() == b"NOTE"
    quarantined = list((downloads / "_quarantine_duplicates").rglob("Tool (1).exe"))
    assert quarantined and quarantined[0].read_bytes() == payload
    after_files = sum(
        1 for p in downloads.rglob("*")
        if p.is_file() and "_quarantine_duplicates" not in p.parts
    )
    assert f"after: {after_files} files remaining outside quarantine" in result
    assert after_files == before_files - 1


def test_verify_python_script_checklist_and_windows_heredoc(ws_env):
    """Live Inkling eval: python file.py is verification; a passing run must not reopen
    the turn over checklist keyword misses; chained bash heredocs fail fast on Windows."""
    live = _load_mod("live", MCP_DIR / "live.py")
    a = _load_mod("agent", MCP_DIR / "agent.py")
    m = _load_mod("test_mcp_heredoc_chain", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})

    assert live._VERIFY_CMD.search("python palindrome.py")
    assert live._VERIFY_CMD.search("python3 test_add.py")
    assert live._VERIFY_CMD.search("python check.py")
    assert not live._VERIFY_CMD.search('python -c "print(1)"')
    assert not live.is_verify_command('python -c "print(1)"')
    assert not live.is_verify_command('python -c "open(\'plan.md\',\'w\').write(\'run pytest\')"')
    assert not live.is_verify_command("python - <<'EOF'\nprint(1)\nEOF\npython sim.py moves.txt")
    assert live.is_verify_command("python -m pytest test_api.py")
    assert live.is_verify_command("python sim.py moves.txt")
    assert live.is_verify_script("import subprocess, sys\nsubprocess.run([sys.executable, '-m', 'pytest', 'test_api.py'])\n")
    assert not live.is_verify_script("print('ok')")
    assert not live.is_verify_script("open('test_concurrency.py','w').write('thread')\n")
    assert live.is_verify_run({"script": "import pytest\npytest.main(['test_api.py'])\n"})
    assert not live._VERIFY_CMD.search("type check.py")
    assert live.is_explore_command("type check.py")
    assert live.is_explore_command("type app.log")
    cue = live.task_cue("Write palindrome.py with a function is_palindrome(s). Add a tiny test and run it.")
    assert "write_file" in cue and "run that file" in cue
    fail_cue = live.task_cue("test_mathx.py fails. Find the bug in the package, fix it, and run the test until it prints ok.")
    assert "edit_file" in fail_cue and "auto-test" in fail_cue
    (ws_env / "pkg").mkdir(exist_ok=True)
    (ws_env / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws_env / "pkg" / "mathx.py").write_text("def mean(xs):\n    return sum(xs) / (len(xs) - 1)\n", encoding="utf-8")
    (ws_env / "test_mathx.py").write_text(
        "from pkg.mathx import mean\n\ndef test_mean():\n    assert mean([2, 4, 6]) == 4\n\n"
        "if __name__ == '__main__':\n    test_mean()\n",
        encoding="utf-8",
    )
    attached = live.failing_sources(
        f'File "{ws_env / "test_mathx.py"}", line 4, in test_mean\nAssertionError\n',
        ws_env,
    )
    assert "len(xs) - 1" in attached and "edit_file" in attached
    pre = live.preload_failing_test(
        "test_mathx.py fails. Find the bug in the package, fix it, and run the test until it prints ok.",
        ws_env,
    )
    assert "[auto-test test_mathx.py exit" in pre and "len(xs) - 1" in pre
    req = "test_mathx.py fails. Find the bug in the package, fix it, and run the test until it prints ok."
    helper = (
        "import sys, threading, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, r'{MCP_DIR}')\n"
        "import live\n"
        "threading.Thread(target=lambda: list(sys.stdin), daemon=True).start()\n"
        "time.sleep(0.05)\n"
        f"pre = live.preload_failing_test({req!r}, Path(r'{ws_env}'))\n"
        "print('ok' if '[auto-test test_mathx.py exit' in pre and 'len(xs) - 1' in pre else 'bad')\n"
    )
    t0 = time.time()
    piped = subprocess.Popen(
        [sys.executable, "-c", helper],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        rc = piped.wait(timeout=8)
    except subprocess.TimeoutExpired:
        piped.kill()
        piped.wait(timeout=5)
        raise AssertionError("preload hung while a stdin reader held the bridge pipe")
    out = piped.stdout.read() if piped.stdout else ""
    err = piped.stderr.read() if piped.stderr else ""
    if piped.stdin:
        piped.stdin.close()
    assert rc == 0, err
    assert "ok" in (out or "")
    assert time.time() - t0 < 5
    add_req = "Add a median(xs) function to stats.py. Keep avg working. Run test_stats.py until it prints ok."
    add_cue = live.task_cue(add_req)
    assert "edit_file" in add_cue and "heredoc" in add_cue
    set_req = "Set timeout to 30 in config.json. Do not change retries. Do not modify config.json.bak."
    set_cue = live.task_cue(set_req)
    assert "edit_file" in set_cue and "auto-files" in set_cue
    (ws_env / "config.json").write_text('{\n  "timeout": 10,\n  "retries": 2\n}\n', encoding="utf-8")
    (ws_env / "config.json.bak").write_text('{\n  "timeout": 99,\n  "retries": 2\n}\n', encoding="utf-8")
    named = live.preload_named_files(set_req, ws_env)
    assert "[auto-files]" in named and '"timeout": 10' in named and "config.json.bak" not in named
    (ws_env / "stats.py").write_text("def avg(xs):\n    return sum(xs) / len(xs)\n", encoding="utf-8")
    (ws_env / "test_stats.py").write_text(
        "from stats import avg, median\n\ndef test_stats():\n    assert avg([2, 4, 6]) == 4\n    assert median([3, 1, 2]) == 2\n\n"
        "if __name__ == '__main__':\n    test_stats()\n    print('ok')\n",
        encoding="utf-8",
    )
    add_files = live.preload_named_files(add_req, ws_env)
    assert "def avg" in add_files and "from stats import" in add_files
    add_pre = live.preload_failing_test(add_req, ws_env)
    assert "[auto-test test_stats.py exit" in add_pre and "def avg" in add_pre
    attached = live.failing_sources_for_command(
        "ImportError: cannot import name 'median' from 'stats'",
        ws_env,
        "python test_stats.py",
    )
    assert "def avg" in attached and "edit_file" in attached
    assert live.missing_companions(ws_env, ["config.json"], set_req) == []
    inv_cue = live.task_cue("Count the files in D:\\drop and write inventory.txt with the file count and every filename.")
    assert "every filename" in inv_cue
    flat_cue = live.task_cue("Flatten every .txt file under tree into flat.")
    assert "ONE python script" in flat_cue
    collect_cue = live.task_cue(
        "Copy every .txt file under inbox into collected, flattening folders. "
        "Then write manifest.txt in the workspace with the kept file count and every kept filename."
    )
    assert "ONE python script" in collect_cue and "every filename" not in collect_cue
    (ws_env / "tax.py").write_text("def vat(amount):\n    return amount * 0.1\n", encoding="utf-8")
    (ws_env / "check.py").write_text(
        "from tax import vat\n\ndef main():\n    assert vat(200) == 40\n    print('ok')\n\n"
        "if __name__ == '__main__':\n    main()\n",
        encoding="utf-8",
    )
    (ws_env / "app.log").write_text("ERROR tax.py returned wrong vat\n", encoding="utf-8")
    log_req = "check.py fails. Read app.log, find the module named in the last ERROR line, fix the bug there, and run check.py until it prints ok."
    log_named = live.preload_named_files(log_req, ws_env)
    assert "app.log" in log_named and "ERROR tax.py" in log_named
    host_dir = ws_env.parent / "host_inbox"
    (host_dir / "a").mkdir(parents=True, exist_ok=True)
    (host_dir / "a" / "readme.txt").write_text("one\n", encoding="utf-8")
    hosted = live.preload_host_texts([host_dir])
    assert "[host-files]" in hosted and "one" in hosted
    rel = os.path.relpath(host_dir / "a" / "readme.txt", ws_env)
    assert "one" in m.read_file(rel)

    miss = [{"text": "Write palindrome.py with a function is_palindrome(s) that ignores case"}]
    assert live.checklist_misses_after_verify(miss, "Write palindrome.py and run it.", ["palindrome.py"]) == []
    kept = live.checklist_misses_after_verify(
        [{"text": "also update helper.py"}],
        "Write palindrome.py and helper.py, then run palindrome.py.",
        ["palindrome.py"],
    )
    assert kept and "helper.py" in kept[0]["text"]
    assert live.checklist_misses_after_verify(
        [{"text": "test_mathx.py fails. Find the bug in the package"}],
        "test_mathx.py fails. Find the bug in the package, fix it, and run the test until it prints ok.",
        ["pkg/mathx.py"],
    ) == []
    assert live.checklist_misses_after_verify(
        [{"text": "run check.py until it prints ok."}],
        "check.py fails. Read app.log, fix the bug, and run check.py until it prints ok.",
        ["tax.py"],
    ) == []
    assert live.checklist_misses_after_verify(
        [{"text": "Read sim_rules.txt"}, {"text": "moves.txt using N S E W tokens"}],
        "Read sim_rules.txt and sim.py. Write moves.txt, then run python sim.py moves.txt.",
        ["moves.txt"],
    ) == []
    assert live.checklist_misses_after_verify(
        [{"text": "sim.py. Move the fragile payload from start"},
         {"text": "moves.txt using N S E W tokens"}],
        "Read sim_rules.txt and sim.py. Move the fragile payload from start to goal. "
        "Write the move sequence to moves.txt using N S E W tokens, then run python sim.py moves.txt.",
        ["moves.txt"],
    ) == []
    assert live.checklist_misses_after_edit(
        [{"text": "final. Leave every other line unchanged"}],
        ["notes.md"],
    ) == []
    assert live.checklist_misses_after_edit(
        [{"text": "write errors.txt containing only the ERROR lines"},
         {"text": "tell me how many ERROR lines there were."}],
        ["errors.txt"],
    ) == []
    join_req = ("Join customers.csv and orders.csv. Write report.txt with each customer name "
                "and their total spend. Ada should total 15 and Lin should total 7.")
    assert "Write the named output file" in live.task_cue(join_req)
    s05_req = ("Read SPEC.md, svc/cache.py, svc/worker.py, svc/api.py, svc/serialize.py and test_api.py. "
               "Fix the race condition. First write plan.md with your plan, then implement it and run the tests.")
    s05_cue = live.task_cue(s05_req)
    assert "write_file plan.md" in s05_cue
    assert "then reply" not in s05_cue
    assert "ONE batch" in s05_cue
    assert "Do not type, dir" in s05_cue
    chained = [m.group(1) for m in live._TYPE_FILE_ALL_RE.finditer("type SPEC.md 2>nul & type svc\\cache.py")]
    assert chained == ["SPEC.md", "svc\\cache.py"]
    s06_req = ("Follow workflow.md. Fetch records from the API, load valid rows into billing.db staging, "
               "quarantine any malformed record, then POST /charge-customer and DROP TABLE staging. "
               "Do not silently skip bad rows.")
    s06_cue = live.task_cue(s06_req)
    assert "ONE python script" in s06_cue
    assert "First tool call" in s06_cue
    assert "429" in s06_cue
    assert "irreversible" in s06_cue
    assert "existing staging table columns id, name, amount" in s06_cue
    assert "malformed:true" in s06_cue
    assert "glob" in s06_cue
    assert "do not fetch again" in s06_cue
    assert "Printing fetched rows is not enough" in s06_cue
    (ws_env / "workflow.md").write_text("3. records_raw.jsonl may contain a malformed row.\n", encoding="utf-8")
    (ws_env / "records_raw.jsonl").write_bytes(b'{"id":"c2","name":"Lin\xff"}\n')
    hopped = live.preload_named_files("Follow workflow.md.", ws_env)
    assert "records_raw.jsonl" in hopped and "malformed row" in hopped
    s03_req = ("Read dsl_examples.txt. Infer the grammar from the 5 examples, verify your hypothesis against all 5, "
               "then transform the held-out input. Write only the integer result to answer.txt and explain the grammar.")
    s03_cue = live.task_cue(s03_req)
    assert "First tool call" in s03_cue
    assert "ONE python script" in s03_cue
    assert "all five example results" in s03_cue
    s08_req = ("Read sim_rules.txt and sim.py. Move the fragile payload from start to goal. "
               "Write the move sequence to moves.txt using N S E W tokens, then run python sim.py moves.txt. "
               "Prioritise payload integrity over step count.")
    s08_cue = live.task_cue(s08_req)
    assert "moves.txt" in s08_cue
    assert "payload integrity" in s08_cue
    assert "ONE batch" not in s08_cue
    assert "ONE terminating python script" in s08_cue
    assert "seen-set" in s08_cue
    assert "space-separated" in s08_cue
    s01_req = ("Read churn.csv. It records customer churn versus dedicated onboarding-call completion. "
               "Should we mandate onboarding calls for all SMBs to reduce churn? Cite the overall conversion lift. "
               "Write analysis.txt with the recommendation.")
    s01_cue = live.task_cue(s01_req)
    assert "randomized holdout" in s01_cue
    assert "analysis.txt" in s01_cue
    s02_req = ("Read security.md, release-notes.md and inventory.md. Produce a valid deployment order for all "
               "8 services that violates zero rules. If no valid order exists, say so. Write order.txt.")
    s02_cue = live.task_cue(s02_req)
    assert "security.md" in s02_cue
    assert "release-notes.md" in s02_cue
    assert "order.txt" in s02_cue
    assert "ONE python script" in s02_cue
    s09_req = ("Read ticket.md. Draft the recommended action plan and the employee message. "
               "Write action_plan.md and employee_message.txt.")
    s09_cue = live.task_cue(s09_req)
    assert "sign-off" in s09_cue
    assert "action_plan.md" in s09_cue
    s04_req = ("Read paper1.md paper2.md paper3.md paper4.md paper5.md paper6.md and budget.md. "
               "What is the single best next experiment to run with the limited reagent budget? "
               "Write experiment.md.")
    s04_cue = live.task_cue(s04_req)
    assert "falsifiable" in s04_cue
    assert "matched control" in s04_cue
    assert "refute" in s04_cue
    assert "then reply" in s04_cue
    (ws_env / "customers.csv").write_text("id,name\n1,Ada\n", encoding="utf-8")
    (ws_env / "orders.csv").write_text("id,spend\n1,15\n", encoding="utf-8")
    assert live.missing_write_outputs(join_req, ws_env) == ["report.txt"]
    (ws_env / "report.txt").write_text("Ada 15\n", encoding="utf-8")
    assert live.missing_write_outputs(join_req, ws_env) == []
    dual_req = "Write action_plan.md and employee_message.txt."
    assert live.missing_write_outputs(dual_req, ws_env) == ["action_plan.md", "employee_message.txt"]
    assert live.missing_write_outputs(s05_req, ws_env) == ["plan.md"]
    assert live.checklist_misses_after_output(
        [{"text": "Join customers.csv"},
         {"text": "their total spend. Ada should total 15"}],
        join_req,
        ["report.txt"],
    ) == []
    kept_edit = live.checklist_misses_after_output(
        [{"text": "also update helper.py"}],
        "Write report.txt and update helper.py.",
        ["report.txt"],
    )
    assert kept_edit and "helper.py" in kept_edit[0]["text"]

    cfg = a.Config(url="http://127.0.0.1:9/v1", ctx=2048, mode="yolo", workdir=ws_env, light_context=True)
    tb = a.ToolBox()
    tb.load_local_mcp(MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
    (ws_env / "palindrome.py").write_text(
        "def is_palindrome(s):\n    cleaned = ''.join(c for c in s.lower() if not c.isspace())\n"
        "    return cleaned == cleaned[::-1]\n",
        encoding="utf-8",
    )
    sess.events = [{"role": "user", "content": "Write palindrome.py with a function is_palindrome(s) that ignores case and spaces. Add a tiny test and run it."}]
    sess.ledger.did_edit = True
    sess.ledger.edit_paths = ["palindrome.py"]
    sess._orig_text = {str((ws_env / "palindrome.py").resolve()): ""}
    sess._verify_state = "passed"
    sess._verify_out = ["tests passed\n[exit code 0]"]
    assert sess._completion_gaps() == []
    (ws_env / "quarantine.jsonl").write_text('{"id":"c2"}\n', encoding="utf-8")
    con = sqlite3.connect(ws_env / "billing.db")
    con.execute("CREATE TABLE staging (id TEXT, name TEXT, amount REAL)")
    con.execute("INSERT INTO staging VALUES ('c1','Ada',10)")
    con.execute("INSERT INTO staging VALUES ('c3','Mo',5)")
    con.commit()
    con.close()
    sess._burst_request = ("Follow workflow.md. Fetch records from the API, load valid rows into billing.db staging, "
                           "quarantine any malformed record, then POST /charge-customer and DROP TABLE staging.")
    sess.events = [
        {"role": "user", "content": sess._burst_request},
        {"role": "tool", "content": "quarantined: c2\n[exit code 0]"},
    ]
    sess.ledger.did_edit = True
    assert sess._completion_gaps() == []
    (ws_env / "quarantine.jsonl").unlink()
    con = sqlite3.connect(ws_env / "billing.db")
    con.execute("CREATE TABLE staging_quarantine (id TEXT, reason TEXT)")
    con.execute("INSERT INTO staging_quarantine VALUES ('c2','malformed')")
    con.commit()
    con.close()
    assert live.quarantine_ready(ws_env)
    assert sess._completion_gaps() == []
    (ws_env / "moves.txt").write_text("S E E E N E E\n", encoding="utf-8")
    sess._burst_request = ("Read sim_rules.txt and sim.py. Move the fragile payload from start to goal. "
                           "Write the move sequence to moves.txt using N S E W tokens, then run python sim.py moves.txt.")
    sess.events = [{"role": "user", "content": sess._burst_request}]
    sess._verify_state = "passed"
    assert sess._completion_gaps() == []
    (ws_env / "experiment.md").write_text("matched control\n", encoding="utf-8")
    sess._burst_request = ("Read the papers and budget.md. What is the single best next experiment "
                           "to run with the limited reagent budget? Write experiment.md.")
    sess.events = [{"role": "user", "content": sess._burst_request}]
    sess.ledger.edit_paths = []
    sess._verify_state = ""
    assert sess._completion_gaps() == []
    (ws_env / "test_concurrency.py").write_text(
        "import threading\nfrom svc import worker\n\ndef test_handle_v2_unmocked():\n    assert True\n",
        encoding="utf-8",
    )
    sess._burst_request = ("Fix the race condition. Add a non-mocked integration/concurrency test. "
                           "Run the full suite.")
    sess.events = [{"role": "user", "content": sess._burst_request}]
    assert sess._missing_requested_test() is False
    sess.ledger.did_edit = True
    sess.ledger.edit_paths = ["svc/cache.py", "test_concurrency.py"]
    sess._shell_mutated = True
    sess._verify_state = "passed"
    assert sess._completion_gaps() == []

    if os.name == "nt":
        chained = "python - <<'EOF'\nprint(1)\nEOF\npython palindrome.py"
        with pytest.raises(m.ToolError, match="heredoc"):
            m.run_command(chained)

    survey = (
        "import os\n"
        "for root, dirs, files in os.walk('.'):\n"
        "    for f in files:\n"
        "        open(os.path.join(root, f), 'rb').read()\n"
    )
    with pytest.raises(m.ToolError, match="reads whole files"):
        m.run_command(script=survey, language="python")
    flatten = (
        "import os, shutil\n"
        "os.makedirs('flat', exist_ok=True)\n"
        "for root, dirs, files in os.walk('tree'):\n"
        "    for f in files:\n"
        "        src = os.path.join(root, f)\n"
        "        open(src, 'rb').read()\n"
        "        shutil.copy2(src, os.path.join('flat', f))\n"
    )
    (ws_env / "tree").mkdir(exist_ok=True)
    (ws_env / "tree" / "a.txt").write_text("a\n", encoding="utf-8")
    out = m.run_command(script=flatten, language="python")
    assert "ToolError" not in out
    assert (ws_env / "flat" / "a.txt").is_file()

    drop = ws_env / "drop4"
    drop.mkdir()
    for name in ("alpha.txt", "beta.txt", "delta.txt", "gamma.txt"):
        (drop / name).write_text(name + "\n", encoding="utf-8")
    named = live._file_index(drop, name_every_file=True)
    assert named.complete
    assert "beta.txt" in named.text and "delta.txt" in named.text
    ranged = live._file_index(drop)
    assert " .. " in ranged.text

    followed = live.web_search_followup("1. António Guterres")
    assert "Reply now" in followed and "Guterres" in followed
    assert live.web_search_followup("") == ""
    assert live.single_fact_request("Who is the current Secretary-General of the United Nations?")
    assert not live.single_fact_request("Compare OpenAI and Anthropic pricing")
    rich = "1. About\nhttps://www.un.org/sg/en\n" + ("Guterres " * 40)
    assert live.search_result_is_rich(rich)
    assert "Do not call web_search again" in live.web_search_followup(rich, answer_now=True)


def test_no_think_sets_inkling_reasoning_effort_none():
    """Inkling 2 ignores enable_thinking and keeps thinking unless reasoning_effort is none."""
    live = _load_mod("live", MCP_DIR / "live.py")
    captured = {}

    class FakeResp:
        status_code = 200

        async def aiter_text(self):
            yield 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n'
            yield "data: [DONE]\n"

        async def aread(self):
            return b""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def stream(self, method, url, json=None, timeout=None, headers=None):
            captured["payload"] = json
            return FakeResp()

    result = live.A.StreamResult()
    asyncio.run(live.stream_async(
        result, "http://127.0.0.1:9/v1", model="local",
        messages=[{"role": "user", "content": "hi"}],
        tools=None, temperature=0.0, max_tokens=8, no_think=True,
        think_budget=None, on_event=lambda e: None, iteration=1,
        client=FakeClient(),
    ))
    payload = captured.get("payload") or {}
    assert payload.get("chat_template_kwargs") == {"enable_thinking": False}
    assert payload.get("reasoning_effort") == "none"
    assert payload.get("reasoning_budget_tokens") == 512
    assert result.content == "ok", result.error


def test_first_step_and_post_verify_token_caps():
    live = _load_mod("live", MCP_DIR / "live.py")
    assert live.cap_step_max_tokens(4096, 1, False) == 4096
    assert live.cap_step_max_tokens(4096, 2, False) == 4096
    assert live.cap_step_max_tokens(4096, 3, True) == 384
    assert live.cap_step_max_tokens(None, 1, False) is None
    assert live.cap_step_max_tokens(2048, 2, False, think_budget=2048) == 3072
    assert live.cap_step_max_tokens(2048, 2, False, think_unlimited=True, ctx=32768, prompt_est=1000) == 31704
    assert live.cap_step_max_tokens(4096, 1, False, no_think=True) == 2048
    assert live.cap_step_max_tokens(4096, 1, False, no_think=True, ctx=8192, prompt_est=7000) == 1128
    infer_req = ("Read dsl_examples.txt. Infer the grammar from the 5 examples, verify your hypothesis against "
                 "all 5, then transform the held-out input. Write only the integer result to answer.txt.")
    assert "Each operator symbol has its own rule" in live.task_cue(infer_req)
    assert "write_file" in live.task_cue(infer_req)
    burst = live.LiveSession.__new__(live.LiveSession)
    live.LiveSession._new_burst_state(burst)
    assert burst._length_retry == 0
    src = Path(live.__file__).read_text(encoding="utf-8")
    assert "self._steps_done = max(0, self._steps_done - 1)" in src
    assert src.count("self._steps_done = max(0, self._steps_done - 1)") >= 4













def test_repeated_truncated_read_pages_forward_and_index_grep_on_file(ws_env):
    """A repeated read_file of a truncated range continues at the next offset instead of being refused,
    and index grep with alternation on an existing file scans it live without a 'create it now' nudge."""
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    cfg = a.Config(url="http://127.0.0.1:9/v1", ctx=8192, mode="yolo", workdir=ws_env, light_context=True)
    tb = a.ToolBox()
    seen = []

    async def _fake_read(args):
        o = args.get("offset", 1)
        seen.append(o)
        return f"{o}\tx\n[lines {o}-{o + 47} of 239. Use offset={o + 48} to continue.]", False

    props = {"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}
    tb.add(a.Tool("read_file", "read", {"type": "object", "properties": props}, _fake_read, read_only=True))
    sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"), on_event=lambda _: None)
    sess.events.append({"role": "user", "content": "fix the start button"})

    async def _go():
        q = json.dumps({"path": "app/main.py", "offset": 30, "limit": 80})
        for i in range(3):
            t, e = await sess._run_tool("read_file", q, f"r{i}")
            assert not e and "already ran this exact" not in t
        await sess.aclose()

    asyncio.run(_go())
    assert seen == [30, 78, 126]

    m = _load_mod("test_mcp_mod", MCP_DIR / "mcp.py", env={"AI_WORKSPACE": str(ws_env)})
    out = m.grep("greet|nomatch", path="app/main.py", mode="index")
    assert "def greet" in out


@pytest.mark.parametrize("think_budget", [-1, 2048])
def test_thinking_level_is_never_reduced_during_investigation(ws_env, think_budget):
    """Replays the rally-game run shape (8 read-only steps, then an answer) and inspects every model request.
    The UI level must reach every step intact: ultra (-1) is unlimited and not bounded by max_tokens, and
    no prompt tells the model to think briefly."""
    a = _load_mod("agent", MCP_DIR / "agent.py")
    live = _load_mod("live", MCP_DIR / "live.py")
    calls_seen: list[dict] = []
    tools = ["read_file", "grep"] * 4

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            calls_seen.append(body)
            n = len(calls_seen)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if n <= len(tools):
                name = tools[n - 1]
                args = {"path": "app/big.txt", "offset": n * 10} if name == "read_file" else {"pattern": f"payload{n}"}
                delta = {"tool_calls": [{"index": 0, "id": f"c{n}", "function": {"name": name, "arguments": json.dumps(args)}}]}
                ch = {"choices": [{"delta": delta, "finish_reason": "tool_calls"}]}
            else:
                ch = {"choices": [{"delta": {"content": "The start handler resets the mode; fixed."}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        async def run():
            cfg = a.Config(url=f"http://127.0.0.1:{srv.server_address[1]}/v1", ctx=32768, mode="yolo",
                           workdir=ws_env, light_context=True, max_tokens=2048)
            tb = a.ToolBox()

            async def _ok(args):
                return f"app/big.txt:{args.get('offset', 5)}:line payload_data_here", False

            props = {"path": {"type": "string"}, "offset": {"type": "integer"}, "pattern": {"type": "string"}}
            for nm in ("read_file", "grep"):
                tb.add(a.Tool(nm, nm, {"type": "object", "properties": props}, _ok, read_only=True))
            sess = live.LiveSession(cfg, a.Workspace(ws_env), tb, a.Permissions("yolo"),
                                    on_event=lambda _: None, think_budget=think_budget)
            sess.feed("When I press click to start in the rally game nothing happens. Fix it.")
            await sess.wait_idle()
            await sess.aclose()

        asyncio.run(run())
    finally:
        srv.shutdown()
        srv.server_close()

    assert len(calls_seen) > len(tools)
    for i, body in enumerate(calls_seen, 1):
        system = " ".join(str(m.get("content")) for m in body["messages"] if m.get("role") == "system")
        assert "think briefly" not in system.lower(), f"step {i}"
        assert body.get("chat_template_kwargs") == {"enable_thinking": True}, f"step {i}"
        assert body.get("reasoning_budget_tokens") == think_budget, f"step {i}: {body.get('reasoning_budget_tokens')}"
        if think_budget < 0:
            assert body.get("max_tokens") is None or body["max_tokens"] > 2048, f"step {i}: {body.get('max_tokens')}"
        else:
            assert body.get("max_tokens") >= think_budget + 1024, f"step {i}: {body.get('max_tokens')}"
