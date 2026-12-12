"""MCP server exposing local coding tools for a small local model.

Design notes (from Anthropic's "Writing tools for agents" and Google's function-calling docs):
  * Few, non-overlapping tools; each description says WHEN to use it.
  * Errors are real errors (isError) with an actionable fix, not raw tracebacks.
  * Safety rails live in the tools: read-before-edit, protected .agent/ folder,
    private-address blocking in web_fetch.
  * Edits get instant feedback (syntax check) so the model can self-correct.
  * Tools carry MCP annotations (readOnlyHint / destructiveHint / openWorldHint)
    which the harness uses to decide what needs user approval.

Install:   pip install "mcp[cli]"
Also need: ripgrep (rg) on PATH. Web search/fetch use keyless hosted Exa MCP
           (https://mcp.exa.ai/mcp). EXA_API_KEY is optional (higher limits only).
"""
import ast
import difflib
import fnmatch
import ipaddress
import json
import re
import os
import platform
import shutil
import socket
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse

import sys
from pathlib import Path as _PathForUnshadow

# File is named mcp.py; its directory on sys.path[0] shadows the installed MCP SDK.
_here = str(_PathForUnshadow(__file__).resolve().parent)
sys.path[:] = [
    p for p in sys.path
    if p not in ("", ".") and str(_PathForUnshadow(p).resolve()) != _here
]


try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.server.mcpserver.exceptions import ToolError  # only ToolError messages reach the model in v2
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations


mcp = FastMCP("local-tools")

WORKDIR = Path(os.environ.get("AI_WORKSPACE", Path.home() / "ai-workspace"))
WORKDIR.mkdir(parents=True, exist_ok=True)
ROOT = WORKDIR.resolve()

READ_CHARS = int(os.environ.get("AGENT_READ_CHARS", 10000))  # one read_file call never returns more than this
MAX_OUT = 40000  # hard cap per result; the harness spills large results to disk before they hit the context
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".agent"}
_RG_EXCLUDE = (
    "models", "llama.cpp", "node_modules", ".git", "__pycache__",
    ".venv", "venv", "dist", ".agent",
)


def _rg_exclude_globs(target: Path) -> list[str]:
    """Always skip heavy trees, even when the caller passed glob_filter (that used to drop these)."""
    try:
        parts = {p.lower() for p in target.relative_to(ROOT).parts}
    except ValueError:
        parts = set()
    out: list[str] = []
    for name in _RG_EXCLUDE:
        if name.lower() not in parts:
            out += ["--glob", f"!{name}/**"]
    return out

# path -> mtime_ns when the model last read (or wrote) it. Enforces read-before-edit.
_READ_STATE: dict[str, int] = {}

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
READ_ONLY_WEB = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True)
EDITS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False)
SHELL = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)


# ----------------------------------------------------------------------------- helpers
def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _safe(path: str) -> Path:
    """Resolve a WRITE path: must stay inside the workspace."""
    p = (ROOT / path).resolve()
    if p != ROOT and ROOT not in p.parents:
        raise ToolError(f"Path '{path}' is outside the workspace. Use a path relative to the workspace root.")
    return p


def _is_absolute(raw: str) -> bool:
    return bool(re.match(r"(?i)^[a-z]:[\\/]", raw) or raw.startswith(("\\\\", "/", "~", "%", "$")))


def _expand_host_path(raw: str) -> str:
    """Expand '~', '%USERPROFILE%' and '$HOME' so a model's habit of writing them still works."""
    out = os.path.expanduser(raw.strip())
    out = re.sub(r"%([A-Za-z_][A-Za-z0-9_]*)%",
                 lambda m: os.environ.get(m.group(1), m.group(0)), out)
    if out.startswith("$"):
        name, _, rest = out[1:].partition("/")
        if name in os.environ:
            out = os.environ[name] + ("/" + rest if rest else "")
    return out


def _read_target(path: str) -> Path:
    """Resolve a READ path: workspace-relative, or any absolute host path (read-only).

    Reads are allowed outside the workspace so questions like "largest file in my Downloads"
    are answerable. Writes still go through _safe and stay inside the workspace.
    """
    raw = (path or "").strip().strip('"').strip("'")
    if not raw or raw in (".", "./"):
        return ROOT
    if _is_absolute(raw):
        p = Path(_expand_host_path(raw))
        try:
            p = p.resolve()
        except OSError:
            raise ToolError(f"Path '{path}' could not be resolved.")
        if not p.exists():
            raise ToolError(_missing_path_message(path))
        return p
    target = _safe(raw)
    if not target.exists():
        raise ToolError(_missing_path_message(raw))
    return target


def _missing_path_message(path: str) -> str:
    """One clear 'this path does not exist' answer, so the model stops probing other tools for it.

    Naming the alternatives is important: without them the model tries read_file, then glob, then
    run_command to confirm the same absence, wasting three model round-trips.
    """
    return (f"Path '{path}' does not exist. This is a definite answer from the filesystem — do NOT re-check it "
            f"with read_file, glob or run_command. If you need a folder that does exist, list its parent "
            f"(list_dir with path='.' for the workspace, or path='~' for your home directory).")


def _disp(p: Path) -> str:
    """Display path: workspace-relative when inside, absolute otherwise."""
    try:
        return _rel(p)
    except ValueError:
        return str(p)


def _trunc(text: str, limit: int = MAX_OUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters. Narrow the request.]"


def _rank_grep_lines(out: str) -> str:
    """Put product code hits ahead of harness files, and event/function lines first.

    Truncating raw rg order drops late-file handlers (e.g. a paste listener) before
    the live ledger can snap a read to them.
    """
    lines = [ln for ln in (out or "").splitlines() if ln.strip()]
    if not lines:
        return out

    def rank(line: str) -> tuple:
        path = line.replace("\\", "/").split(":", 1)[0].lower()
        rest = line.split(":", 2)[-1] if line.count(":") >= 2 else ""
        harness = 1 if path.startswith("mcp/") or "/mcp/" in path else 0
        code = 0 if re.search(r"(addEventListener|\bon[a-zA-Z]+\s*=|function |def |=>)", rest) else 1
        return (harness, code)

    lines.sort(key=rank)
    return "\n".join(lines)


def cap_grep_output(text: str, file_cap: int = 15, wide_per_file: int = 2, narrow_per_file: int = 8) -> str:
    """Cap grep by file count, on line boundaries.

    A wide search keeps the first `file_cap` files and `wide_per_file` lines each.
    A narrow search (few files) keeps up to `narrow_per_file` lines per file.
    """
    if not text:
        return text
    files: dict[str, list[str]] = {}
    order: list[str] = []
    notes: list[str] = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        if ln.startswith("[") or ln.startswith("..."):
            notes.append(ln)
            continue
        norm = ln.replace("\\", "/")
        m = re.match(r"^(.*?):(\d+):(.*)$", norm)
        if m:
            key = m.group(1)
        elif re.match(r"^[^:]+:\d+$", norm):
            key = norm.rsplit(":", 1)[0]
        else:
            key = norm
        if key not in files:
            files[key] = []
            order.append(key)
        files[key].append(ln)
    total = len(order)
    if total == 0:
        return text
    per = wide_per_file if total > file_cap else narrow_per_file
    shown = order[:file_cap]
    body: list[str] = []
    dropped_lines = 0
    for key in shown:
        keep = files[key][:per]
        dropped_lines += len(files[key]) - len(keep)
        body.extend(keep)
    dropped_files = total - len(shown)
    if dropped_files == 0 and dropped_lines == 0:
        return text
    notes = [n for n in notes if not n.startswith("[Showing ")]
    if dropped_files:
        notes.append(
            f"[Showing {len(shown)} of {total} files. "
            "Call grep with a specific subdirectory or read_file on one of the paths above.]"
        )
    else:
        notes.append("[Showing up to 8 matching lines per file. read_file a path above for the rest.]")
    return "\n".join(body + notes)


def _existing_file(path: str) -> Path:
    raw = (path or "").strip().strip('"').strip("'")
    p = _read_target(raw)
    if p.is_file():
        return p
    if p.is_dir():
        raise ToolError(f"'{path}' is a directory. Use list_dir(path='{path.rstrip('/')}') to see what it "
                        f"contains, or glob with pattern '{path.rstrip('/')}/*'.")
    raise ToolError(_missing_path_message(raw))


def _check_writable(p: Path) -> None:
    if p.relative_to(ROOT).parts[:1] == (".agent",):
        raise ToolError("The .agent folder is managed by the harness and cannot be written. Use the update_plan tool for plans and notes.")


def _check_fresh(p: Path) -> None:
    """Existing files must have been read, and not changed since."""
    if not p.exists():
        return
    if _READ_STATE.get(str(p)) != p.stat().st_mtime_ns:
        raise ToolError(f"You must read_file '{_rel(p)}' before changing it (or it changed since you last read it). Read it, then retry.")


def _mark_read(p: Path) -> None:
    _READ_STATE[str(p)] = p.stat().st_mtime_ns


def _lint(p: Path) -> str:
    """Instant feedback after an edit so the model can self-correct."""
    try:
        src = p.read_text(encoding="utf-8")
        if p.suffix == ".py":
            ast.parse(src)
        elif p.suffix == ".json":
            json.loads(src)
    except SyntaxError as e:
        return f"\nWARNING: Python syntax error at line {e.lineno}: {e.msg}. Fix it before moving on."
    except json.JSONDecodeError as e:
        return f"\nWARNING: invalid JSON at line {e.lineno}: {e.msg}. Fix it before moving on."
    return ""


# ----------------------------------------------------------------------------- file discovery and reading
def _glob_to_regex(pattern: str) -> re.Pattern:
    """Glob -> regex with real globstar semantics (fnmatch treats '*' as crossing '/').

    '**/' must match ZERO or more directories, so '**/mcp' matches a top-level 'mcp' as well as
    'a/b/mcp'. Plain fnmatch cannot express that and silently returns misleading empty results.
    """
    i, out = 0, ["(?s)^"]
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern.startswith("**/", i):
                out.append(r"(?:[^/]+/)*")
                i += 3
                continue
            if pattern.startswith("**", i):
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 1
            continue
        if c == "?":
            out.append("[^/]")
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                out.append(r"\[")
            else:
                out.append(pattern[i:j + 1])
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    out.append("$")
    return re.compile("".join(out))


@mcp.tool(annotations=READ_ONLY)
def glob(pattern: str, type: str = "both") -> str:
    """Find files AND directories by name pattern, e.g. '**/*.py', 'src/*.cpp', 'mcp/*' or '**/downloads'.
    Use this first to explore the workspace layout, and to check whether a folder exists. Directory
    matches end with '/'. Returns up to 200 relative paths; pass type='file' or type='dir' to filter.
    Paths are relative to the workspace root, so 'mcp/*' means the TOP-LEVEL mcp folder.
    To search INSIDE files, use grep instead."""
    if type not in ("both", "file", "dir"):
        raise ToolError("type must be 'both', 'file' or 'dir'.")
    want_file = type in ("both", "file")
    want_dir = type in ("both", "dir")
    # Models habitually append a trailing slash to a directory pattern ("mcp/"); normalise it so that
    # pattern matches the directory itself instead of returning a confusing empty result.
    pattern = (pattern or "").strip()
    if len(pattern) > 1 and pattern.endswith("/") and not pattern.endswith("*/"):
        pattern = pattern.rstrip("/")
    rx = _glob_to_regex(pattern)
    # A bare name ("mcp") also matches at any depth; a path pattern is anchored to the workspace root.
    basename_only = "/" not in pattern
    matches: list[str] = []
    truncated = False
    for p in ROOT.rglob("*"):
        rel = _rel(p)
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if not (rx.match(rel) or (basename_only and rx.match(p.name))):
            continue
        if p.is_dir():
            if want_dir:
                matches.append(rel + "/")
        elif want_file:
            matches.append(rel)
        if len(matches) >= 200:
            truncated = True
            break
    if not matches:
        return (f"No files or directories matched '{pattern}'. Try '**/*' to list everything, or a narrower "
                f"prefix such as 'mcp/*' or '<folder>/*'.")
    out = sorted(matches)
    if truncated:
        # Keep the notice last: sorting it into the middle hides it behind hundreds of paths.
        out.append("... [200 result limit reached — pass a narrower pattern such as 'mcp/*' or "
                   "'<folder>/*', or type='dir' to list only directories]")
    return "\n".join(out)


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} TB"


@mcp.tool(annotations=READ_ONLY)
def list_dir(path: str = "~", sort: str = "name", limit: int = 40, pattern: str = "",
             recursive: bool = False) -> str:
    """List a folder ANYWHERE on this machine, including outside the workspace (read-only).
    Use this for host-filesystem questions: "largest file in my Downloads", "what is in ~/Desktop".
    path accepts '~', '%USERPROFILE%\\Downloads' or an absolute path like 'C:\\Users\\me\\Downloads'.
    sort: 'name' | 'size' | 'mtime' (size sorts largest-first, so biggest is row 1).
    recursive=True walks subfolders. pattern filters by glob (e.g. '*.mp4').
    Returns one row per entry: size, modified date, name (directories end with '/'), plus a total."""
    order = (sort or "name").strip().lower()
    if order not in ("name", "size", "mtime"):
        raise ToolError("sort must be 'name', 'size' or 'mtime'.")
    base = _read_target(path)
    if not base.is_dir():
        size = ""
        try:
            size = f" ({_human_size(base.stat().st_size)})"
        except OSError:
            pass
        raise ToolError(f"'{path}' is a file{size}, not a directory, so there is nothing to list. "
                        f"Use read_file to read it, or list_dir on its parent folder.")
    depth = 20 if recursive else 1
    entries: list[Path] = []
    try:
        if recursive:
            for p in base.rglob("*"):
                entries.append(p)
                if len(entries) > 20000:  # safety valve for huge trees
                    break
        else:
            entries = list(base.iterdir())
    except PermissionError:
        raise ToolError(f"Permission denied reading '{path}'. Try a folder you own.")
    rx = _glob_to_regex(pattern.strip()) if pattern.strip() else None
    if rx is not None:
        entries = [p for p in entries if rx.match(p.name)]
    files: list[Path] = []
    dirs: list[Path] = []
    for p in entries:
        try:
            (p.is_dir() and dirs or files).append(p)
        except OSError:
            continue

    def stat_of(p: Path):
        try:
            st = p.stat()
            return st.st_size if p.is_file() else 0, st.st_mtime
        except OSError:
            return 0, 0.0

    def label(p: Path) -> str:
        try:
            return p.relative_to(base).as_posix() + ("/" if p.is_dir() else "")
        except ValueError:
            return p.name + ("/" if p.is_dir() else "")

    rows = []
    for p in files:
        size, mtime = stat_of(p)
        rows.append((size, mtime, label(p), False))
    for p in dirs:
        _, mtime = stat_of(p)
        rows.append((0, mtime, label(p), True))
    if order == "size":
        rows.sort(key=lambda r: (r[3], -r[0]))
    elif order == "mtime":
        rows.sort(key=lambda r: -r[1])
    else:
        rows.sort(key=lambda r: r[2].lower())

    total = sum(r[0] for r in rows if not r[3])
    shown = rows[: max(1, min(int(limit or 40), 500))]
    lines = [
        f"{_disp(base)}/  — {len(files)} file(s), {len(dirs)} folder(s), "
        f"{_human_size(total)} total — sorted by {order}"
    ]
    for size, mtime, name, is_dir in shown:
        if is_dir:
            lines.append(f"{'':>10}  {'':16}  {name}")
        else:
            ts = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M") if mtime else ""
            lines.append(f"{_human_size(size):>10}  {ts:16}  {name}")
    if len(rows) > len(shown):
        lines.append(f"... and {len(rows) - len(shown)} more (raise limit or use pattern)")
    if not rows:
        lines.append("(empty)")
    return "\n".join(lines)


@mcp.tool(annotations=READ_ONLY)
def grep(pattern: str, path: str = ".", mode: str = "content", glob_filter: str = "",
         ignore_case: bool = False, context: int = 0) -> str:
    """Search INSIDE workspace files with ripgrep (regex). For public/current facts (latest vendor
    releases, prices, news) use web_search instead — do not grep the repo for product names.
    mode: 'files' = file names with matches (cheapest; use first), 'count' = per-file counts,
    'content' = file:line:text. A wide search returns at most 15 files, two lines each.
    Always prefer a subfolder path or glob_filter (e.g. '*.py')."""
    rg = shutil.which("rg")
    if not rg:
        raise ToolError("ripgrep (rg) is not installed or not on PATH. Install it from github.com/BurntSushi/ripgrep.")
    if mode not in ("content", "files", "count"):
        raise ToolError("mode must be 'content', 'files' or 'count'.")
    target = _safe(path)
    rel = "."
    try:
        rel = target.relative_to(ROOT).as_posix() or "."
    except Exception:
        rel = str(path or ".")
    at_root = rel in (".", "")
    cmd = [rg, "--color", "never", "--max-columns", "240", "--max-filesize", "256K"]
    if target.relative_to(ROOT).parts[:1] != (".agent",):
        cmd += ["--glob", "!.agent/**"]
    if mode == "files":
        cmd.append("-l")
        if at_root:
            cmd += ["--max-count", "1"]
    elif mode == "count":
        cmd.append("-c")
    else:
        cmd += ["--line-number", "--no-heading"]
        if context > 0:
            cmd += ["-C", str(min(context, 5))]
    if ignore_case:
        cmd.append("-i")
    if glob_filter:
        cmd += ["--glob", glob_filter]
    cmd += _rg_exclude_globs(target)
    cmd += ["-e", pattern, "--", str(target)]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=20 if at_root else 30)
    except subprocess.TimeoutExpired:
        raise ToolError("Search timed out. Use a narrower path or glob_filter (or web_search for public facts).")
    if r.returncode == 1:
        hint = " Try ignore_case=true or a simpler pattern."
        if at_root:
            hint += " For public/current questions use web_search; for code, pass path= to a subfolder."
        return f"No matches for '{pattern}'.{hint}"
    if r.returncode != 0:
        raise ToolError(f"ripgrep error: {r.stderr.strip()}")
    out = r.stdout.replace(str(ROOT) + os.sep, "")
    if mode == "content":
        out = _rank_grep_lines(out)
    # File cap, not a mid-word character cut. Small models do not open the spilled artifact.
    return cap_grep_output(out)

@mcp.tool(annotations=READ_ONLY)
def read_file(path: str, offset: int = 1, limit: int = 200) -> str:
    """Read a text file with line numbers. offset = first line (1-based), limit = number of lines (default 200).
    For big files read the part you need. You must read a file before editing it."""
    p = _existing_file(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    total, start = len(lines), max(offset, 1) - 1
    _mark_read(p)
    if start >= total:
        return f"[{_rel(p)} has {total} lines; offset {offset} is past the end]"
    shown, size = [], 0
    for i, line in enumerate(lines[start:start + max(limit, 1)], start + 1):
        row = f"{i}\t{line[:500]}"
        if shown and size + len(row) > READ_CHARS:
            break  # keep the result inside the context budget; the model pages with offset
        shown.append(row)
        size += len(row) + 1
    end = start + len(shown)
    more = f" Use offset={end + 1} to continue." if end < total else ""
    return "\n".join(shown) + f"\n[lines {start + 1}-{end} of {total}.{more}]"


# ----------------------------------------------------------------------------- changing files
@mcp.tool(annotations=DESTRUCTIVE)
def write_file(path: str, content: str) -> str:
    """Create a NEW file, or fully replace one you have already read. For changing part of an existing
    file use edit_file instead (safer and cheaper)."""
    p = _safe(path)
    _check_writable(p)
    _check_fresh(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    _mark_read(p)
    return f"Wrote {len(content)} characters to {_rel(p)}" + _lint(p)


@mcp.tool(annotations=EDITS)
def edit_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    """Change part of an existing file: replaces old_string with new_string. old_string must match the file
    EXACTLY (copy it from read_file output, without the line-number prefix) and be unique unless
    replace_all=true. You must read_file the file first."""
    p = _existing_file(path)
    _check_writable(p)
    text = p.read_text(encoding="utf-8")
    # pc3v: an old_string that matches the file exactly once already proves the model knows that text,
    # so the read-first rule only applies when it does not (iter_pc3u: a 48 s edit was refused, then re-decoded).
    if not (old_string.strip() and text.count(old_string) == 1):
        try:
            _check_fresh(p)
        except ToolError as e:
            if len(text) > 8000:
                raise
            # pc3ab: show the file now so the retry needs no separate read_file step.
            _mark_read(p)
            body = "\n".join(f"{i}\t{ln[:500]}" for i, ln in enumerate(text.splitlines(), 1))
            raise ToolError(f"{e} Its current text is below (now counts as read); copy old_string from it exactly:\n{body}")
    if old_string == new_string:
        raise ToolError("old_string and new_string are identical; nothing to change.")
    count = text.count(old_string)
    if count == 0:
        lines = text.splitlines()
        first = next((l.strip() for l in old_string.splitlines() if l.strip()), "")
        close = difflib.get_close_matches(first, [l.strip() for l in lines], n=1, cutoff=0.6)
        hint = ""
        if close:
            n = next(i for i, l in enumerate(lines, 1) if l.strip() == close[0])
            hint = f" Closest line is {n}: {close[0]!r}. Re-read that area and copy the text exactly, including indentation."
        raise ToolError(f"old_string was not found in {path}.{hint}")
    if count > 1 and not replace_all:
        raise ToolError(f"old_string appears {count} times in {path}. Include more surrounding lines to make it unique, or set replace_all=true.")
    p.write_text(text.replace(old_string, new_string), encoding="utf-8")
    _mark_read(p)
    return f"Edited {_rel(p)}: replaced {count if replace_all else 1} occurrence(s)." + _lint(p)


@mcp.tool(annotations=SHELL)
def run_command(command: str, timeout_seconds: int = 30) -> str:
    """Run a shell command in the workspace folder. This is cmd.exe on Windows (not bash), so Unix-only
    flags such as 'mkdir -p' or 'rm -rf' do NOT work: use 'mkdir <path>' (it creates parent folders
    already), or 'New-Item -ItemType Directory -Force -Path <path>'.
    Use it to run tests, scripts, builds, git, and for filesystem work with no dedicated tool: create
    directories, install CLI tooling (pip install ...), and download (curl, Invoke-WebRequest, yt-dlp,
    ffmpeg). Output ends with the exit code (0 = success). Default timeout 30s, max 300s — raise it for
    slow work such as downloads or builds, or the command is killed part-way. Do NOT use it to read or
    search files; use read_file, glob and grep for that."""
    timeout = max(1, min(timeout_seconds, 300))
    warn = _unix_flag_warning(command)
    # pc3w: subprocess.run(timeout=) only kills the shell; a child that keeps the pipes open (a GUI app from
    # `dotnet run`, a dev server) blocked the tool for 340 s in iter_pc3v. Kill the whole tree on timeout.
    proc = subprocess.Popen(command, shell=True, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        so, se = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()
        try:
            so, se = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:   # an orphaned grandchild still holds the pipes: stop waiting
            so, se = "", ""
            for h in (proc.stdout, proc.stderr):
                try:
                    h.close()
                except Exception:
                    pass
        tail = ((so or "") + (se or "")).strip()[-1500:]
        raise ToolError(f"Command timed out after {timeout}s and was stopped (with any programs it started). "
                        "A command that starts a long-running program (an app window, a server) never finishes here; "
                        "build or test instead, or raise timeout_seconds (max 300)." + (f"\nLast output:\n{tail}" if tail else ""))
    r = subprocess.CompletedProcess(command, proc.returncode, so, se)
    out = (r.stdout + r.stderr)
    if len(out) > MAX_OUT:
        out = "[...earlier output dropped...]\n" + out[-MAX_OUT:]
    return f"{out.strip() or '(no output)'}\n[exit code {r.returncode}]" + warn


# Unix-only commands and flags that either fail outright or are silently accepted as literal names
# (mkdir -p creates a folder called '-p' and still exits 0). Only unambiguous cases are listed so a
# real command is never flagged.
_UNIX_FLAG_PATTERNS = (
    (re.compile(r"(?i)(?:^|[\s;&|])(mkdir|md)\s+-[a-z]+(?=\s)"),
     "'mkdir -p' is a Unix flag; cmd.exe treats '-p' as a folder name. Use 'mkdir <path>' — it creates parent folders already."),
    (re.compile(r"(?i)(?:^|[\s;&|])rm\s+-[a-z]*r[a-z]*f?\b"),
     "'rm -rf' is a Unix command; use 'rmdir /s /q <path>' or 'del /f /q <path>'."),
    (re.compile(r"(?i)(?:^|[\s;&|])(cp|mv)\s+-[a-z]"),
     "'cp -r'/'mv' are Unix; use 'copy'/'xcopy'/'move' in cmd.exe."),
    (re.compile(r"(?i)(?:^|[\s;&|])which\s+\S"),
     "'which' does not exist in cmd.exe; use 'where <name>'."),
    (re.compile(r"(?i)(?:^|[\s;&|])ls\b(?:\s|$)"),
     "'ls' is not a cmd.exe command; use 'dir'."),
    (re.compile(r"(?i)(?:^|[\s;&|])touch\s+\S"),
     "'touch' is Unix; use 'type nul > <file>' or write_file to create a file."),
    (re.compile(r"(?i)(?:^|[\s;&|])(cat|head|tail)\s+\S"),
     "'cat'/'head'/'tail' are Unix; use 'type <file>' or read_file."),
    (re.compile(r"(?i)(?:^|[\s;&|])grep\s+-"),
     "'grep -r' flags differ in cmd.exe; use the grep tool (it handles recursion) or pass a path."),
    (re.compile(r"(?i)(?:^|[\s;&|])sudo\s"),
     "'sudo' does not exist on Windows; run the command directly."),
)


def _unix_flag_warning(command: str) -> str:
    """Flag Unix-isms that cmd.exe may accept without error, so a false success is caught."""
    for pattern, message in _UNIX_FLAG_PATTERNS:
        if pattern.search(command or ""):
            return f"\n[harness] WARNING: {message} This result may not have done what you intended — verify with glob or dir before reporting success."
    return ""
# ----------------------------------------------------------------------------- web
def _is_public_host(host: str) -> bool:
    try:
        for info in socket.getaddrinfo(host, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
    except (socket.gaierror, ValueError):
        return False
    return True


# ---------- Exa hosted MCP (keyless by default) ----------
_EXA_URL = "https://mcp.exa.ai/mcp"
_EXA_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_EXA = {"session": None, "id": 0, "lock": threading.Lock()}


def _clip(s: str, n: int) -> str:
    s = str(s or "")
    return s if len(s) <= n else s[: n - 1] + "…"


def _exa_headers(session: str | None = None) -> dict[str, str]:
    h = {
        "User-Agent": _EXA_UA,
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    # Optional: a key raises rate limits but is NOT required for the normal path.
    key = os.environ.get("EXA_API_KEY", "").strip()
    if key:
        h["x-api-key"] = key
    if session:
        h["mcp-session-id"] = session
    return h


def _exa_parse_sse(raw: str) -> list[dict]:
    out: list[dict] = []
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            out.append(json.loads(payload))
        except json.JSONDecodeError:
            continue
    return out


def _exa_http(body: dict, session: str | None) -> tuple[str | None, list[dict], str]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(_EXA_URL, data=data, headers=_exa_headers(session), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            sid = resp.headers.get("mcp-session-id") or resp.headers.get("Mcp-Session-Id") or session
            return sid, _exa_parse_sse(raw), raw
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise ToolError(
            f"Exa MCP HTTP {e.code}: {_clip(err_body, 240)}. "
            "Retry shortly. Optional EXA_API_KEY can raise limits but is not required."
        )
    except Exception as e:
        raise ToolError(
            f"Exa MCP unreachable: {type(e).__name__}: {e}. "
            "Check internet access. Keyless hosted MCP is https://mcp.exa.ai/mcp."
        )


def _exa_ensure() -> str:
    with _EXA["lock"]:
        if _EXA["session"]:
            return _EXA["session"]
        _EXA["id"] += 1
        sid, msgs, _ = _exa_http(
            {
                "jsonrpc": "2.0",
                "id": _EXA["id"],
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "localai-mcp", "version": "1.0.0"},
                },
            },
            None,
        )
        if not sid:
            raise ToolError("Exa MCP returned no mcp-session-id. Retry.")
        try:
            _exa_http({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, sid)
        except ToolError:
            pass
        _EXA["session"] = sid
        if msgs and "error" in msgs[0]:
            _EXA["session"] = None
            raise ToolError(f"Exa initialize error: {msgs[0]['error']}")
        return sid


def _exa_reset() -> None:
    with _EXA["lock"]:
        _EXA["session"] = None


def _exa_tool_result_text(msg: dict) -> str:
    result = msg.get("result") or {}
    parts: list[str] = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text") or ""))
        elif isinstance(item, dict) and "text" in item:
            parts.append(str(item["text"]))
    if parts:
        return "\n".join(parts)
    if result:
        return json.dumps(result, ensure_ascii=False)
    if "error" in msg:
        return json.dumps(msg["error"], ensure_ascii=False)
    return json.dumps(msg, ensure_ascii=False)


def _exa_call(tool_name: str, arguments: dict) -> str:
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            sid = _exa_ensure()
            with _EXA["lock"]:
                _EXA["id"] += 1
                rid = _EXA["id"]
            _, msgs, raw = _exa_http(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                },
                sid,
            )
            if not msgs:
                raise ToolError(f"Empty Exa response for {tool_name}. Raw: {_clip(raw, 160)}")
            msg = msgs[-1]
            if "error" in msg:
                raise ToolError(f"Exa {tool_name} error: {msg['error']}")
            return _exa_tool_result_text(msg)
        except ToolError as e:
            last_err = e
            _exa_reset()
            if attempt == 0:
                continue
            raise
    raise ToolError(str(last_err or "Exa call failed"))


_EXA_HIT_RE = re.compile(
    r"Title:\s*(?P<title>.+?)\nURL:\s*(?P<url>\S+)\n(?:Published:[^\n]*\n)?(?:Author:[^\n]*\n)?"
    r"(?:Highlights:\n(?P<hi>.*?)(?=\n---|\Z))?",
    re.S,
)


def _exa_parse_hits(text: str, limit: int = 8) -> list[dict]:
    hits: list[dict] = []
    for m in _EXA_HIT_RE.finditer(text or ""):
        hi = (m.group("hi") or "").strip()
        snip_lines = []
        for ln in hi.splitlines():
            s = ln.strip().lstrip("> ").strip()
            if s:
                snip_lines.append(s)
            if sum(len(x) for x in snip_lines) > 280:
                break
        hits.append({
            "title": m.group("title").strip(),
            "url": m.group("url").strip(),
            "snippet": _clip(" ".join(snip_lines), 320),
        })
        if len(hits) >= limit:
            break
    return hits


@mcp.tool(annotations=READ_ONLY_WEB)
def web_search(query: str, num_results: int = 5, objective: str = "") -> str:
    """Search the live web via Exa (keyless hosted MCP). PRIMARY tool for current public facts: vendor
    model releases, prices, news, weather, people, companies. Prefer official sources. Describe the
    ideal page (not bare keywords). Do not grep the workspace for this. Then web_fetch if needed."""
    q = (query or "").strip()
    if not q:
        raise ToolError("query is required.")
    obj = (objective or "").strip() or (
        f"Find current, authoritative pages that answer: {q}. Prefer primary/official sources."
    )
    n = max(1, min(int(num_results or 5), 10))
    raw = _exa_call("web_search_exa", {"query": q, "objective": obj, "numResults": n})
    hits = _exa_parse_hits(raw, limit=n)
    if hits:
        blocks = [f"{i}. {h['title']}\n   {h['url']}\n   {h['snippet']}" for i, h in enumerate(hits, 1)]
        return _trunc("\n\n".join(blocks), 12000)
    # Truthful: return raw when parse fails (still a real Exa response)
    if not (raw or "").strip():
        raise ToolError(f"No usable Exa results for {q!r}.")
    return _trunc(
        f"Could not parse Title/URL blocks from Exa; raw text follows.\n\n{raw}",
        12000,
    )


@mcp.tool(annotations=READ_ONLY_WEB)
def web_fetch(url: str, max_chars: int = 6000) -> str:
    """Fetch clean page text for a known http(s) URL via Exa (keyless hosted MCP).
    Use after web_search when snippets are thin, or when the user gave an exact URL."""
    u = (url or "").strip()
    if not re.match(r"^https?://", u, re.I):
        raise ToolError("URL must start with http:// or https://")
    # Keep private-address refusal as a local safety rail before asking Exa.
    host = urlparse(u).hostname
    if not host or not _is_public_host(host):
        raise ToolError("Refusing to fetch private or local addresses.")
    cap = max(500, min(int(max_chars or 6000), 20000))
    # pc3ac: a client that excerpts pages itself (live.py sets AGENT_FETCH_RAW) gets the whole page, so a
    # passage far down the page is not lost before the client can match it (iter_pc3v: rows past ~6000 chars).
    try:
        _raw_cap = int(os.environ.get("AGENT_FETCH_RAW", "0") or 0)
    except ValueError:
        _raw_cap = 0
    if _raw_cap > cap:
        cap = min(_raw_cap, MAX_OUT)
    raw = _exa_call("web_fetch_exa", {"urls": [u], "maxCharacters": cap})
    hits = _exa_parse_hits(raw, limit=1)
    if hits:
        h = hits[0]
        body = f"{h['title']}\n{h['url']}\n\n{h['snippet']}"
        # Prefer full raw text when longer than the snippet parse
        if len(raw) > len(body) + 80:
            return _trunc(raw, cap)
        return _trunc(body, cap)
    if not (raw or "").strip():
        raise ToolError(f"Exa returned no text for {u}")
    return _trunc(raw, cap)



# --- t94u: read-only host snapshot (appended to mcp.py) ---

def _redact_sys(text: str) -> str:
    t = text or ""
    t = re.sub(r"(?i)\b([0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b", "[MAC-REDACTED]", t)
    t = re.sub(
        r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\b",
        "[IP-REDACTED]",
        t,
    )
    t = re.sub(r"\b([0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}\b", "[IP6-REDACTED]", t, flags=re.I)
    return t


def _run_ro_ps(script: str, timeout: int = 25) -> str:
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"(timed out after {timeout}s)"
    except OSError as e:
        return f"(unavailable: {e})"
    out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    return out.strip() or "(no output)"


@mcp.tool(annotations=READ_ONLY)
def system_info(aspect: str = "overview") -> str:
    """Read-only snapshot of THIS host (Windows). aspect: overview|network|cpu|memory|storage|processes.
    For live machine questions (my setup, adapters, disk, RAM). NOT for workspace files (read_file/grep)
    and NOT for public facts (web_search). Never changes settings, never pings/scans external hosts,
    never opens routers. Addresses/MACs are redacted."""
    asp = (aspect or "overview").strip().lower()
    allowed = {"overview", "network", "cpu", "memory", "storage", "processes"}
    if asp not in allowed:
        raise ToolError("aspect must be one of: overview, network, cpu, memory, storage, processes")

    chunks = [
        f"system_info aspect={asp} (read-only; redacted; not a speed/ping test)",
        f"platform={platform.system()} {platform.release()} arch={platform.machine()}",
    ]

    scripts = {
        "overview": (
            "Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,LastBootUpTime | Format-List; "
            "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | Format-List; "
            "$o=Get-CimInstance Win32_OperatingSystem; "
            "[pscustomobject]@{TotalRAM_GB=[math]::Round($o.TotalVisibleMemorySize/1MB,1); "
            "FreeRAM_GB=[math]::Round($o.FreePhysicalMemory/1MB,1)} | Format-List"
        ),
        "network": (
            "Write-Output 'NOTE: No ping/traceroute/speedtest. Link state only.'; "
            "Get-NetAdapter | Select-Object Name,InterfaceDescription,Status,LinkSpeed,MediaType | "
            "Format-Table -AutoSize | Out-String -Width 200; "
            "Get-NetIPInterface -AddressFamily IPv4 | Select-Object InterfaceAlias,ConnectionState,Dhcp | "
            "Format-Table -AutoSize | Out-String -Width 200"
        ),
        "cpu": (
            "Get-CimInstance Win32_Processor | "
            "Select-Object Name,LoadPercentage,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | Format-List"
        ),
        "memory": (
            "$o=Get-CimInstance Win32_OperatingSystem; "
            "[pscustomobject]@{TotalRAM_GB=[math]::Round($o.TotalVisibleMemorySize/1MB,2); "
            "FreeRAM_GB=[math]::Round($o.FreePhysicalMemory/1MB,2); "
            "UsedPct=[math]::Round(100*(1-$o.FreePhysicalMemory/$o.TotalVisibleMemorySize),1)} | Format-List"
        ),
        "storage": (
            "Get-PSDrive -PSProvider FileSystem | "
            "Select-Object Name,"
            "@{N='Used_GB';E={[math]::Round(($_.Used/1GB),1)}},"
            "@{N='Free_GB';E={[math]::Round(($_.Free/1GB),1)}} | "
            "Format-Table -AutoSize | Out-String"
        ),
        "processes": (
            "Get-Process | Sort-Object CPU -Descending | Select-Object -First 12 "
            "Name,Id,CPU,@{N='WS_MB';E={[math]::Round($_.WorkingSet64/1MB,1)}} | "
            "Format-Table -AutoSize | Out-String"
        ),
    }
    chunks.append(_redact_sys(_run_ro_ps(scripts[asp])))
    chunks.append(
        "Limits: cannot see ISP/router QoS/remote peering/physical cabling from this snapshot; "
        "cannot claim 'best possible' configuration."
    )
    return _trunc("\n\n".join(chunks), 12000)


if __name__ == "__main__":
    mcp.run()  # stdio transport
