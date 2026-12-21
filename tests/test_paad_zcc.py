"""Focused unit & async integration tests for PAAD and ZCC-Agent."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_mcp_stubs():
    """Install minimal mcp.server / mcp.types stubs when running standalone without mcp SDK."""
    try:
        import mcp.types  # noqa: F401
        return
    except ImportError:
        pass
    pkg = types.ModuleType("mcp")
    srv = types.ModuleType("mcp.server")
    fsrv = types.ModuleType("mcp.server.fastmcp")
    exc = types.ModuleType("mcp.server.fastmcp.exceptions")
    mtypes = types.ModuleType("mcp.types")

    class ToolError(Exception):
        pass

    class FastMCP:
        def __init__(self, *a, **kw):
            pass

        def tool(self, *a, **kw):
            return lambda fn: fn

    class ToolAnnotations:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    exc.ToolError = ToolError
    fsrv.FastMCP = FastMCP
    mtypes.ToolAnnotations = ToolAnnotations
    sys.modules.setdefault("mcp", pkg)
    sys.modules.setdefault("mcp.server", srv)
    sys.modules.setdefault("mcp.server.fastmcp", fsrv)
    sys.modules.setdefault("mcp.server.fastmcp.exceptions", exc)
    sys.modules.setdefault("mcp.types", mtypes)


def _load_mod(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


paad = _load_mod("_test_paad_mod", "mcp/paad.py")


def test_paad_suffix_automaton_forces_unique_lines():
    sample = (REPO_ROOT / "mcp" / "paad.py").read_text(encoding="utf-8")
    sam = paad.SuffixAutomaton(sample)

    target = "def apply_line_anchor_edit(text: str, start_line: int, end_line: int, new_string: str) -> tuple[str, int]:\n"
    seed = "def apply_line_"
    forced = sam.forced_line_continuation(seed)
    assert seed + forced == target
    assert len(forced) > 70

    # Non-existent substring returns empty continuation (zero speculation).
    assert sam.forced_line_continuation("this_does_not_exist_anywhere_999") == ""

    # Repeated substring that also occurs at EOF must NOT speculate past EOF (out-degree = 2).
    assert paad.SuffixAutomaton("abc\nabc").forced_line_continuation("abc") == ""
    assert paad.SuffixAutomaton("aaaa").forced_line_continuation("a") == ""


def test_paad_workspace_path_trie_forces_unambiguous_suffix():
    trie = paad.WorkspacePathTrie([
        "interface/server/llama.js",
        "interface/server/models.js",
        "mcp/paad.py",
        "mcp/live.py",
    ])
    assert trie.forced_suffix("mcp/p") == "aad.py"
    assert trie.forced_suffix("interface/server/ll") == "ama.js"
    # Ambiguous prefix stops at branch point (never guesses).
    assert trie.forced_suffix("mcp/") == ""
    assert trie.forced_suffix("interface/server/") == ""


def test_paad_anchor_and_copy_in_mcp_tools(tmp_path, monkeypatch):
    _ensure_mcp_stubs()
    monkeypatch.setenv("AI_WORKSPACE", str(tmp_path))
    # Load fresh mcp module bound to tmp_path
    mod_name = f"_test_mcp_paad_{os.getpid()}_{int(time.time() * 1000)}"
    mcp_mod = _load_mod(mod_name, "mcp/mcp.py")

    src = tmp_path / "src.py"
    src.write_text("alpha = 1\nbeta = 2\ngamma = 3\ndelta = 4\n", encoding="utf-8")

    # PAAD-Anchor MUST reject unread file (_READ_STATE guard).
    with pytest.raises(mcp_mod.ToolError):
        mcp_mod.edit_file("src.py", new_string="beta = 20\ngamma = 30", start_line=2, end_line=3)

    # Read first -> PAAD-Anchor succeeds with exact line-range replacement.
    mcp_mod.read_file("src.py", 1, 50)

    # Empty old_string without start_line/end_line MUST be rejected (never text.replace("", ...)).
    with pytest.raises(mcp_mod.ToolError):
        mcp_mod.edit_file("src.py", new_string="X", replace_all=True)

    res = mcp_mod.edit_file("src.py", new_string="beta = 20\ngamma = 30", start_line=2, end_line=3)
    assert "lines 2-3" in res
    assert src.read_text(encoding="utf-8") == "alpha = 1\nbeta = 20\ngamma = 30\ndelta = 4\n"

    # PAAD-Copy splices verified lines from read file into a new file without re-decoding them.
    out_res = mcp_mod.write_file("dst.py", "# header\n<<COPY:src.py:1-3>>\n# footer\n")
    assert "spliced 3 lines" in out_res
    assert (tmp_path / "dst.py").read_text(encoding="utf-8") == "# header\nalpha = 1\nbeta = 20\ngamma = 30\n# footer\n"

    # PAAD-Copy rejects path escape outside workspace & unread files.
    other = tmp_path / "unread.py"
    other.write_text("secret = 1\n", encoding="utf-8")
    with pytest.raises(mcp_mod.ToolError):
        mcp_mod.write_file("bad.py", "<<COPY:unread.py:1-1>>")
    with pytest.raises(mcp_mod.ToolError):
        mcp_mod.write_file("escape.py", "<<COPY:/etc/hosts:1-1>>")


def test_incremental_tool_call_fsm_handles_chunked_nested_json():
    fsm = paad.IncrementalToolCallFSM()
    chunks = ['{"path": "a}', '/b.py", "opts": {"x": "\\"}', '"}, "offset": 1}']
    full = ""
    got = None
    for ch in chunks:
        full += ch
        res = fsm.feed(0, ch, full)
        if res is not None:
            got = res
    assert got == {"path": "a}/b.py", "opts": {"x": '"}'}, "offset": 1}
    # Subsequent feeds on already-completed call return None.
    assert fsm.feed(0, " ", full + " ") is None


def test_zcc_sae_think_tiers_and_midstream_prefetch():
    live_mod = _load_mod("_test_live_zcc", "mcp/live.py")

    # The initial planning step keeps the user's full budget
    nt1, b1, t1 = live_mod.select_sae_think(
        1200, no_think=False, retry_streak=0, steps_done=1,
        located=False, did_edit=False, verify_state="none", enabled=True,
    )
    assert (nt1, b1, t1) == (False, 1200, 2)

    # Tier 2 when debugging failed verification
    nt2, b2, t2 = live_mod.select_sae_think(
        1200, no_think=False, retry_streak=0, steps_done=3,
        located=True, did_edit=True, verify_state="failed", enabled=True,
    )
    assert (nt2, b2, t2) == (False, 1200, 2)

    # Tier 0 direct summary after edits + passing verification
    nt0, b0, t0 = live_mod.select_sae_think(
        1200, no_think=False, retry_streak=0, steps_done=4,
        located=True, did_edit=True, verify_state="passed", enabled=True,
    )
    assert (nt0, b0, t0) == (True, 0, 0)

    # Verify stream_async fires on_tool_call_ready mid-stream BEFORE [DONE]
    async def _run_fsm_stream():
        fired = []

        class _FakeResp:
            status_code = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_text(self):
                yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n\n'
                yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]}}]}\n\n'
                # Mid-stream: second call still decoding while first call already closed!
                assert len(fired) == 1 and fired[0] == (0, "c1", "read_file", '{"path":"a.py"}')
                yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"read_file","arguments":"{\\"path\\":\\"b.py\\"}"}}]}}]}\n\n'
                yield 'data: [DONE]\n\n'

        class _FakeClient:
            def stream(self, *a, **kw):
                return _FakeResp()

        res = live_mod.A.StreamResult()
        await live_mod.stream_async(
            res, "http://127.0.0.1:8081/v1",
            model="twil", messages=[{"role": "user", "content": "hi"}],
            tools=None, temperature=0.0, max_tokens=64, no_think=True,
            think_budget=None, on_event=lambda e: None, iteration=1,
            client=_FakeClient(),
            on_tool_call_ready=lambda idx, cid, nm, args: fired.append((idx, cid, nm, args)),
        )
        assert len(fired) == 2
        assert fired[1] == (1, "c2", "read_file", '{"path":"b.py"}')

    asyncio.run(_run_fsm_stream())


def test_mstd_kv_raw_hazard_blocks_prefetch_after_write(tmp_path):
    live_mod = _load_mod("_test_live_zcc_raw", "mcp/live.py")

    async def _run_raw_check():
        run_order = []

        class _FakeTool:
            def __init__(self, name, read_only):
                self.name = name
                self.read_only = read_only
                self.schema = {"type": "object", "properties": {"path": {"type": "string"}}}

            async def run(self, args):
                run_order.append((self.name, args.get("path")))
                return f"ran {self.name}", False

        class _FakeToolbox:
            def __init__(self):
                self.tools = {
                    "edit_file": _FakeTool("edit_file", False),
                    "read_file": _FakeTool("read_file", True),
                }
                self.openai_tools = []

            def openai_schemas(self, *a, **kw):
                return []

        prefetched_events = []

        class _FakeResp:
            status_code = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_text(self):
                # Slot 0 is an effectful write; slot 1 is a read of the same file.
                yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"w1","function":{"name":"edit_file","arguments":"{\\"path\\":\\"x.py\\"}"}}]}}]}\n\n'
                yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"r1","function":{"name":"read_file","arguments":"{\\"path\\":\\"x.py\\"}"}}]}}]}\n\n'
                yield 'data: [DONE]\n\n'

        class _FakeClient:
            def stream(self, *a, **kw):
                return _FakeResp()

        # Call the real production _can_midstream_prefetch guard:
        # slot 1 must NOT be prefetched because slot 0 is effectful (edit_file).
        toolbox = _FakeToolbox()
        res = live_mod.A.StreamResult()

        def _guarded_midstream(idx, cid, nm, raw_a):
            if live_mod._can_midstream_prefetch(idx, nm, res.tool_calls, toolbox.tools):
                prefetched_events.append((idx, cid, nm))

        await live_mod.stream_async(
            res, "http://127.0.0.1:8081/v1",
            model="twil", messages=[{"role": "user", "content": "hi"}],
            tools=None, temperature=0.0, max_tokens=64, no_think=True,
            think_budget=None, on_event=lambda e: None, iteration=1,
            client=_FakeClient(),
            on_tool_call_ready=_guarded_midstream,
        )
        assert prefetched_events == []
        # By contrast, two leading read_file calls ARE eligible for mid-stream prefetch.
        pure_reads = [
            {"function": {"name": "read_file"}},
            {"function": {"name": "read_file"}},
        ]
        assert live_mod._can_midstream_prefetch(0, "read_file", pure_reads, toolbox.tools) is True
        assert live_mod._can_midstream_prefetch(1, "read_file", pure_reads, toolbox.tools) is True
        assert live_mod._can_midstream_prefetch(0, "grep", [{"function": {"name": "grep"}}], toolbox.tools) is False

    asyncio.run(_run_raw_check())

