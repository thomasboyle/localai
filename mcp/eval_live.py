"""Offline eval for locate-then-read discipline.

16k is blown when the model lists folders and pages files instead of grepping a
word from the request and reading the hit. These tests pin that gate; they are
not about any one UI bug.

Run:  python mcp/eval_live.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import live as L  # noqa: E402

A = L.A


DECOY_MCP = '''\
"""Harness internals. Words like attach, clipboard, paste, image live here as decoys."""
def attach_note(out, note):
    """Attach a clipboard image note to the workbench log."""
    return note + out

def clip(s, n=90):
    """Trim clipboard capture text."""
    return s[:n]

# observe() lets background watchers (clipboard, active file...) drop context notes in.
CLIPBOARD_WATCH = "paste image from clipboard to attach"
'''

DECOY_APP_JS = '''\
function clipboardImageFiles(data) {
  const items = [...(data?.items || [])];
  return items.filter((it) => it.type.startsWith("image/"));
}

async function addAttachmentFiles(files) {
  for (const file of files) attachments.push(file);
}

composer.addEventListener("paste", async (e) => {
  const images = clipboardImageFiles(e.clipboardData);
  if (!images.length) return;
  e.preventDefault();
  await addAttachmentFiles([images[0]]);
});
'''

GREP_CLIPBOARD = """\
mcp/workbench_mcp.py:17:  * attach a clipboard image
mcp/workbench_mcp.py:902:def attach_note(out, note):
mcp/live.py:16:  * observe() lets background watchers (clipboard
interface/public/app.js:1406:function clipboardImageFiles(data) {
interface/public/app.js:2537:    const images = clipboardImageFiles(e.clipboardData);
"""

GREP_PASTE = """\
mcp/workbench_mcp.py:40: paste helper for notes
interface/public/app.js:2534:composer.addEventListener("paste", async (e) => {
"""


def decoy_workspace(root: Path) -> None:
    """A repo that reproduces the paste-twice search trap: harness files stuffed
    with attach/clipboard, real handler in interface/public/app.js."""
    (root / "mcp").mkdir()
    (root / "mcp" / "workbench_mcp.py").write_text(DECOY_MCP, encoding="utf-8")
    (root / "mcp" / "live.py").write_text("# clipboard watcher\n", encoding="utf-8")
    (root / "interface" / "public").mkdir(parents=True)
    (root / "interface" / "public" / "app.js").write_text(DECOY_APP_JS, encoding="utf-8")
    (root / "interface" / "package.json").write_text('{"name":"interface"}', encoding="utf-8")
    (root / "interface" / "server").mkdir()
    (root / "interface" / "server" / "index.js").write_text("// chat server\n", encoding="utf-8")


def test_digest_grep_keeps_ui_path() -> None:
    d = A.digest_result("grep", {"pattern": "clipboard", "path": "."}, GREP_CLIPBOARD)
    assert "interface/public/app.js" in d, d
    assert "mcp/workbench_mcp.py" in d, d
    assert "file(s)" in d, d
    empty = A.digest_result("grep", {"pattern": "zzzz", "path": "."}, "No matches for 'zzzz'.")
    assert "no matches" in empty, empty
    print("digest grep PASS")


def test_digest_read_names_function() -> None:
    d = A.digest_result(
        "read_file",
        {"path": "interface/public/app.js", "offset": 1400},
        "1406\tfunction clipboardImageFiles(data) {\n1428\tasync function addAttachmentFiles(files) {",
    )
    assert "clipboardImageFiles" in d and "addAttachmentFiles" in d, d
    print("digest read PASS")


def test_compile_view_keeps_digest_not_rerun() -> None:
    events = [
        {"role": "user", "content": "fix paste"},
    ]
    bodies = [
        ("grep", GREP_PASTE * 8),
        ("grep", GREP_CLIPBOARD * 8),
        ("grep", "interface/public/app.js:2534: paste\n" * 20),
        ("read_file", "1406\tfunction clipboardImageFiles(data) {\n" * 20),
    ]
    for i, (name, body) in enumerate(bodies, 1):
        events.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}"}]})
        events.append({
            "role": "tool",
            "tool_call_id": f"c{i}",
            "content": body,
            "_meta": {"name": name, "digest": A.digest_result(name, {"pattern": name, "path": "."}, body)},
        })
    view = A.compile_view(events, "sys", keep_results=2, min_clear=80)
    sys_msg = view[0]["content"]
    assert "<findings>" in sys_msg, sys_msg[:400]
    assert "interface/public/app.js" in sys_msg or "clipboard" in sys_msg.lower()
    cleared = [m["content"] for m in view if m["role"] == "tool"]
    assert any(c.startswith("[cleared]") for c in cleared), cleared
    assert all("Re-run the tool" not in c for c in cleared), cleared
    assert all("do not re-run" in c.lower() or not c.startswith("[") for c in cleared)
    print("compile_view digest PASS")


def test_keywords_from_request() -> None:
    pat = L.keywords_from_request(
        "When I attach a pasted image to the chat it pastes twice, please fix"
    )
    assert "attach" in pat, pat
    assert "paste" in pat or "pasted" in pat, pat
    assert "image" not in pat, pat
    assert "please" not in pat and "twice" not in pat, pat
    print("keywords from request PASS")


def test_failed_grep_does_not_near_duplicate() -> None:
    led = L.FindingsLedger()
    led.record(
        "grep",
        {"pattern": "attach|paste", "path": "."},
        "Search timed out. Use a narrower path or glob_filter.",
        True,
    )
    assert not led.did_grep
    assert led.near_duplicate("grep", {"pattern": "attach|paste", "path": "."}) is None
    assert led.gate("grep", {"pattern": "attach|paste", "path": "."}) is None
    print("failed grep does not freeze PASS")


def test_list_dir_result_does_not_freeze_grep() -> None:
    led = L.FindingsLedger()
    led.record("list_dir", {"path": "."}, "interface/\n  public\n  server\n")
    assert not led.pending_read
    assert led.gate("grep", {"pattern": "paste", "path": "."}) is None
    print("list_dir does not freeze grep PASS")


def test_explore_shell_blocked_until_grep() -> None:
    led = L.FindingsLedger()
    msg = led.gate("run_command", {"command": "dir interface"})
    assert msg and "grep" in msg.lower(), msg
    print("explore shell blocked PASS")


def test_list_dir_before_grep_blocked() -> None:
    led = L.FindingsLedger()
    for path in (".", "interface", "interface/server"):
        msg = led.gate("list_dir", {"path": path})
        assert msg and "grep" in msg.lower(), (path, msg)
    assert led.gate("glob", {"pattern": "**/*"}) and "grep" in led.gate("glob", {"pattern": "**/*"}).lower()
    assert led.gate("glob", {"pattern": "**/*.js"}) and "grep" in led.gate("glob", {"pattern": "**/*.js"}).lower()
    assert led.gate("grep", {"pattern": "clipboard", "path": "."}) is None
    assert led.gate("list_dir", {"path": "~"}) is None
    assert led.gate("list_dir", {"path": r"C:\Users\me\Downloads"}) is None
    led_root = L.FindingsLedger(Path(r"D:\C++\LocalAI"))
    assert led_root.gate("list_dir", {"path": r"D:\C++\LocalAI"}) and "grep" in led_root.gate("list_dir", {"path": r"D:\C++\LocalAI"}).lower()
    assert led_root.gate("list_dir", {"path": r"D:\C++\LocalAI\interface"}) and "grep" in led_root.gate("list_dir", {"path": r"D:\C++\LocalAI\interface"}).lower()
    assert led_root.gate("list_dir", {"path": r"C:\Users\me\Downloads"}) is None
    print("list_dir before grep PASS")


def test_hit_seek_overrides_wrong_offset() -> None:
    args, note = L.apply_hit_seek({"path": "interface/public/app.js", "offset": 1380, "limit": 100}, 2531)
    assert args["offset"] == 2506, args
    assert "2531" in note
    same, empty = L.apply_hit_seek({"path": "interface/public/app.js", "offset": 2510, "limit": 80}, 2531)
    assert same["offset"] == 2510 and empty == ""
    print("hit seek PASS")


def test_hit_line_offset() -> None:
    led = L.FindingsLedger()
    led.record(
        "grep",
        {"pattern": "paste", "path": "."},
        "interface/public/app.js:1403:return new File([file], `pasted-image-${index + 1}.png`);\n"
        "interface/public/app.js:2531:document.addEventListener('paste', async (e) => {\n",
    )
    assert led.hit_offset("interface/public/app.js") == 2531, led.hit_lines
    print("hit line offset PASS")


def test_hit_freezes_further_search() -> None:
    """The 16k-timeout shape: grep, then grep again, then list_dir. Must stop after the first hits."""
    led = L.FindingsLedger()
    led.record("grep", {"pattern": "clipboard", "path": "."}, GREP_CLIPBOARD)
    hold = led.gate("grep", {"pattern": "paste", "path": "."})
    assert hold and hold.startswith("Blocked:"), hold
    assert "interface/public/app.js" in hold, hold
    assert led.gate("list_dir", {"path": "interface"}) and "read_file" in led.gate("list_dir", {"path": "interface"})
    print("hit freeze PASS")


def test_read_wrong_file_does_not_unfreeze() -> None:
    led = L.FindingsLedger()
    led.record("grep", {"pattern": "clipboard", "path": "."}, GREP_CLIPBOARD)
    led.record("read_file", {"path": "interface/server/index.js"}, "const http = require('http');")
    hold = led.gate("grep", {"pattern": "paste", "path": "."})
    assert hold and "search already returned" in hold, hold
    print("wrong read keeps freeze PASS")


def test_read_hit_then_no_more_search() -> None:
    """Latest failure: grep found the handler, read it, then grepped until timeout."""
    led = L.FindingsLedger()
    led.record("grep", {"pattern": "clipboard", "path": "."}, GREP_CLIPBOARD)
    led.record("read_file", {"path": "interface/public/app.js"}, "1428\tasync function addAttachmentFiles(files) {")
    hold = led.gate("grep", {"pattern": "addEventListener", "path": "."})
    assert hold and "already read" in hold.lower(), hold
    assert "edit_file" in hold, hold
    assert led.gate("grep", {"pattern": "paste", "path": "interface/public/app.js"})
    led.record("edit_file", {"path": "interface/public/app.js"}, "ok")
    assert led.did_edit
    hold = led.gate("grep", {"pattern": "addAttachmentFiles", "path": "interface/public/app.js"})
    assert hold and "already on disk" in hold.lower(), hold
    print("located freeze PASS")


def test_allowed_tools_after_hit_read() -> None:
    led = L.FindingsLedger()
    assert led.allowed_tools() is None
    led.record("grep", {"pattern": "clipboard", "path": "."}, GREP_CLIPBOARD)
    assert led.allowed_tools() is None
    led.record("read_file", {"path": "interface/public/app.js"}, "function addAttachmentFiles")
    assert led.allowed_tools() == {"read_file", "edit_file", "write_file"}
    led.record("read_file", {"path": "interface/public/app.js"}, "document.addEventListener('paste'")
    assert led.allowed_tools() == {"edit_file", "write_file"}
    led.record("edit_file", {"path": "interface/public/app.js"}, "ok")
    assert led.allowed_tools() == set()
    assert led.edit_path.replace("\\", "/").endswith("interface/public/app.js")
    print("allowed tools after hit PASS")


def test_near_duplicate_after_edit() -> None:
    led = L.FindingsLedger()
    led.record("grep", {"pattern": "clipboard", "path": "."}, GREP_CLIPBOARD)
    led.record("read_file", {"path": "interface/public/app.js"}, "function addAttachmentFiles")
    led.record("edit_file", {"path": "interface/public/app.js"}, "ok")
    dup = led.near_duplicate("grep", {"pattern": "clipboard image attach", "path": "."})
    assert dup and "similar" in dup.lower(), dup
    print("near-dup after edit PASS")


def test_empty_search_cap() -> None:
    led = L.FindingsLedger()
    for i, pat in enumerate(("aaa", "bbb", "ccc")):
        led.record("grep", {"pattern": pat, "path": "."}, f"No matches for '{pat}'.")
        if i < 2:
            assert led.gate("grep", {"pattern": f"next{i}", "path": "."}) is None, i
    hold = led.gate("grep", {"pattern": "ddd", "path": "."})
    assert hold and hold.startswith("Blocked:"), hold
    print("empty search cap PASS")


def test_project_map_decoy() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        decoy_workspace(root)
        pmap = A.project_map(root)
        assert "interface/" in pmap, pmap
        assert "UI" in pmap, pmap
        assert "mcp/" in pmap, pmap
        assert "harness" in pmap.lower(), pmap
        # Chat UI is labelled so the agent does not treat mcp/ as the product.
        iface = [ln for ln in pmap.splitlines() if ln.startswith("interface/")][0]
        mcp = [ln for ln in pmap.splitlines() if ln.startswith("mcp/")][0]
        assert "UI" in iface and "harness" in mcp.lower(), (iface, mcp)
    print("project map decoy PASS")


def test_session_context_light_has_map() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        decoy_workspace(root)
        ws = A.Workspace(root)
        ctx = A.build_session_context(ws, light=True, mem_chars=400)
        assert "Project map" in ctx, ctx
        assert "interface/" in ctx and "mcp/" in ctx, ctx
    print("light session map PASS")


def test_ledger_render_survives_clearing() -> None:
    led = L.FindingsLedger()
    led.record("grep", {"pattern": "clipboard", "path": "."}, GREP_CLIPBOARD)
    led.record("read_file", {"path": "interface/public/app.js"}, "function addAttachmentFiles")
    blob = led.render()
    assert blob.startswith("<findings>")
    assert "interface/public/app.js" in blob
    assert "addAttachmentFiles" in blob or "read " in blob
    print("ledger render PASS")


def main() -> None:
    test_keywords_from_request()
    test_failed_grep_does_not_near_duplicate()
    test_list_dir_result_does_not_freeze_grep()
    test_explore_shell_blocked_until_grep()
    test_digest_grep_keeps_ui_path()
    test_digest_read_names_function()
    test_compile_view_keeps_digest_not_rerun()
    test_list_dir_before_grep_blocked()
    test_hit_seek_overrides_wrong_offset()
    test_hit_line_offset()
    test_hit_freezes_further_search()
    test_read_wrong_file_does_not_unfreeze()
    test_read_hit_then_no_more_search()
    test_allowed_tools_after_hit_read()
    test_near_duplicate_after_edit()
    test_empty_search_cap()
    test_project_map_decoy()
    test_session_context_light_has_map()
    test_ledger_render_survives_clearing()
    print("ALL EVAL_LIVE PASS")


if __name__ == "__main__":
    main()
