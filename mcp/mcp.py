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
import asyncio
import difflib
import fnmatch
from functools import wraps
import hashlib
import inspect
import ipaddress
import io
from itertools import islice
import json
import math
import re
import os
import platform
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse

import importlib.util
import sys
from pathlib import Path as _PathForUnshadow

# File is named mcp.py; its directory on sys.path[0] shadows the installed MCP SDK.
_here = str(_PathForUnshadow(__file__).resolve().parent)
sys.path[:] = [
    p for p in sys.path
    if p not in ("", ".") and str(_PathForUnshadow(p).resolve()) != _here
]


def _load_sibling(name: str):
    key = f"_localai_{name}"
    if key in sys.modules:
        return sys.modules[key]
    path = _PathForUnshadow(_here) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load harness module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


PAAD = _load_sibling("paad")
RERANK = _load_sibling("rerank")


def _schema_from_fn(fn) -> dict:
    """Build a compact JSON schema directly from a Python tool function signature."""
    sig = inspect.signature(fn)
    props: dict[str, dict] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        ann = param.annotation
        if ann is inspect._empty:
            jtype = "string"
        elif ann is int or (isinstance(ann, str) and "int" in ann):
            jtype = "integer"
        elif ann is float or (isinstance(ann, str) and "float" in ann):
            jtype = "number"
        elif ann is bool or (isinstance(ann, str) and "bool" in ann):
            jtype = "boolean"
        elif ann is list or (isinstance(ann, str) and "list" in ann):
            jtype = "array"
        elif ann is dict or (isinstance(ann, str) and "dict" in ann):
            jtype = "object"
        else:
            # Handle `int | None` (types.UnionType) and typing.Optional[int]
            args = getattr(ann, "__args__", ())
            non_none = [a for a in args if a is not type(None)]
            if non_none:
                t0 = non_none[0]
                jtype = "integer" if t0 is int else ("number" if t0 is float else ("boolean" if t0 is bool else "string"))
            else:
                jtype = "string"
        pdef: dict[str, object] = {"type": jtype}
        if param.default is inspect._empty:
            required.append(pname)
        elif param.default is not None:
            pdef["default"] = param.default
        props[pname] = pdef
    out: dict[str, object] = {"type": "object", "properties": props}
    if required:
        out["required"] = required
    return out


_LOCAL_TOOLS: dict[str, dict] = {}
_INPROC_MODE = os.environ.get("LOCALAI_MCP_INPROC") == "1"

if _INPROC_MODE:
    class ToolError(Exception):
        pass

    class ToolAnnotations:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    class FastMCP:
        def __init__(self, name: str):
            self.name = name
            self._tools: dict = {}

        def tool(self, annotations=None):
            def dec(fn):
                self._tools[fn.__name__] = fn
                if fn.__name__ not in _LOCAL_TOOLS:
                    _LOCAL_TOOLS[fn.__name__] = {
                        "fn": fn,
                        "read_only": bool(getattr(annotations, "readOnlyHint", False)),
                        "description": (fn.__doc__ or "").strip(),
                        "schema": _schema_from_fn(fn),
                    }
                return fn
            return dec

        def run(self):
            raise RuntimeError("FastMCP.run() requires stdio mode (unset LOCALAI_MCP_INPROC)")
else:
    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer as FastMCP
        from mcp.server.mcpserver.exceptions import ToolError  # only ToolError messages reach the model in v2
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.exceptions import ToolError
    from mcp.types import ToolAnnotations


mcp = FastMCP("local-tools")
_orig_mcp_tool = mcp.tool


def _register_tool(annotations: ToolAnnotations, schema_override: dict | None = None):
    """Register a tool with FastMCP (or in-process registry) and record direct Python metadata."""
    def dec(fn):
        read_only = bool(getattr(annotations, "readOnlyHint", False))
        if not read_only:
            action = fn

            @wraps(action)
            def fn(*args, **kwargs):
                try:
                    return action(*args, **kwargs)
                finally:
                    # Even a failed command or partial file_ops batch can change the workspace.
                    _TEXT_INDEX.invalidate()

        _LOCAL_TOOLS[fn.__name__] = {
            "fn": fn,
            "read_only": read_only,
            "description": (fn.__doc__ or "").strip(),
            "schema": schema_override if schema_override is not None else _schema_from_fn(fn),
        }
        return _orig_mcp_tool(annotations=annotations)(fn)
    return dec

WORKDIR = Path(os.environ.get("AI_WORKSPACE", Path.home() / "ai-workspace"))
WORKDIR.mkdir(parents=True, exist_ok=True)
ROOT = WORKDIR.resolve()

READ_CHARS = int(os.environ.get("AGENT_READ_CHARS", 10000))  # one read_file call never returns more than this
MAX_OUT = 40000  # hard cap per result; the harness spills large results to disk before they hit the context
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".agent", "llama.cpp", "dist", "models"}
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


def _read_tool(annotations: ToolAnnotations):
    """FastMCP runs synchronous handlers on its event loop. Keep direct Python calls synchronous."""
    def register(fn):
        _LOCAL_TOOLS[fn.__name__] = {
            "fn": fn,
            "read_only": bool(getattr(annotations, "readOnlyHint", False)),
            "description": (fn.__doc__ or "").strip(),
            "schema": _schema_from_fn(fn),
        }
        if _INPROC_MODE:
            mcp._tools[fn.__name__] = fn
            return fn

        @wraps(fn)
        async def run(**kwargs):
            return await asyncio.to_thread(fn, **kwargs)

        _orig_mcp_tool(annotations=annotations)(run)
        return fn

    return register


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


_WIN_CTRL_MAP = str.maketrans({"\t": "\\t", "\n": "\\n", "\r": "\\r", "\b": "\\b", "\f": "\\f"})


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
            p = Path(_expand_host_path(raw))
        if not p.exists() and re.match(r"(?i)^[a-z]:", raw) and any(ch in raw for ch in "\t\n\r\b\f"):
            # Recover Windows paths mangled by unescaped JSON escapes (\t, \n, \r, \b, \f).
            repaired = Path(_expand_host_path(raw.translate(_WIN_CTRL_MAP)))
            try:
                repaired = repaired.resolve()
            except OSError:
                pass
            if repaired.exists():
                return repaired
        if not p.exists():
            raise ToolError(_missing_path_message(path))
        return p
    try:
        target = (ROOT / raw).resolve()
    except OSError:
        raise ToolError(_missing_path_message(raw))
    inside = target == ROOT or ROOT in target.parents
    if not inside:
        if target.exists():
            return target
        raise ToolError(
            f"Path '{path}' is outside the workspace and was not found. "
            "Use the absolute host path from the request, or one run_command python script."
        )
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


_GREP_CODE_RE = re.compile(r"(?:addEventListener|\bon[a-zA-Z]+\s*=|function |def |=>)")
_GREP_LINE_RE = re.compile(r"^(.*?):(\d+):")
_GREP_COUNT_RE = re.compile(r"^[^:]+:\d+$")


def _rank_grep_lines(out: str) -> str:
    """Put product code hits ahead of harness files, and event/function lines first.

    Truncating raw rg order drops late-file handlers (e.g. a paste listener) before
    the live ledger can snap a read to them.
    """
    if not out:
        return out
    buckets: list[list[str]] = [[] for _ in range(4)]
    code_search = _GREP_CODE_RE.search
    harness_cache: dict[str, int] = {}

    for line in out.splitlines():
        if not line or (line[0] <= " " and not line.strip()):
            continue
        c1 = line.find(":")
        if c1 > 0:
            raw_path = line[:c1]
            c2 = line.find(":", c1 + 1)
        else:
            raw_path = line
            c2 = -1
        h = harness_cache.get(raw_path)
        if h is None:
            path = (raw_path.replace("\\", "/") if "\\" in raw_path else raw_path).lower()
            h = 2 if (path.startswith("mcp/") or "/mcp/" in path) else 0
            harness_cache[raw_path] = h
        code = 0 if (c2 >= 0 and code_search(line, c2 + 1)) else 1
        buckets[h | code].append(line)

    return "\n".join(line for bucket in buckets for line in bucket)


def _grep_with_context(out: str, radius: int) -> str:
    """Rank and cap actual hits, not rg group separators or neighbouring source lines."""
    hits = []
    source = {}
    for row in out.rstrip("\n").split("\n"):
        match = _GREP_LINE_RE.match(row)
        if match:
            path, number = match.groups()
            body = row[match.end():]
            hits.append(row)
        else:
            parts = row.split("\x1f", 2)
            if len(parts) != 3 or not parts[1].isdigit():
                raise ToolError("Unexpected ripgrep context format. Retry with context=0.")
            path, number, body = parts
        source[path, int(number)] = body
    selected = cap_grep_output(_rank_grep_lines("\n".join(hits))).splitlines()
    matches = {m.groups() for row in selected if (m := _GREP_LINE_RE.match(row))}
    result = []
    shown = set()
    for row in selected:
        match = _GREP_LINE_RE.match(row)
        if not match:
            result.append(row)
            continue
        path, number = match.groups()
        line = int(number)
        for n in range(line - radius, line + radius + 1):
            key = (path, n)
            if key in source and key not in shown:
                shown.add(key)
                marker = ":" if (path, str(n)) in matches else "-"
                result.append(f"{path}:{n}{marker}{source[key]}")
    return "\n".join(result)


def _grep_file_key(ln: str) -> str:
    norm = ln.replace("\\", "/") if "\\" in ln else ln
    start = 2 if (len(norm) > 2 and norm[1] == ":" and norm[2] == "/") else 0
    c1 = norm.find(":", start)
    if c1 > 0:
        c2 = norm.find(":", c1 + 1)
        if c2 > c1 + 1 and norm[c1 + 1:c2].isdigit():
            return norm[:c1]
        if c2 < 0 and c1 + 1 < len(norm) and norm[c1 + 1:].isdigit():
            return norm[:c1]
    m = _GREP_LINE_RE.match(norm)
    if m:
        return m.group(1)
    if _GREP_COUNT_RE.match(norm):
        return norm.rsplit(":", 1)[0]
    return norm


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
        if not ln or (ln[0] <= " " and not ln.strip()):
            continue
        c0 = ln[0]
        if c0 == "[" or (c0 == "." and ln.startswith("...")):
            notes.append(ln)
            continue
        key = _grep_file_key(ln)
        bucket = files.get(key)
        if bucket is None:
            files[key] = [ln]
            order.append(key)
        else:
            bucket.append(ln)
    total = len(order)
    if total == 0:
        return text
    per = wide_per_file if total > file_cap else (narrow_per_file * 5 if total == 1 else narrow_per_file)
    shown = order[:file_cap]
    body: list[str] = []
    dropped_lines = 0
    for key in shown:
        bucket = files[key]
        if len(bucket) > per:
            dropped_lines += len(bucket) - per
            body.extend(bucket[:per])
        else:
            body.extend(bucket)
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
        notes.append(f"[Showing up to {per} matching lines per file. read_file a path above for the rest.]")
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


_EXTERNAL_GLOB_RE = re.compile(r"(?i)^(?:[a-z]:[\\/]|\\\\|~(?:[\\/]|$)|/)")


@_read_tool(READ_ONLY)
def glob(pattern: str, type: str = "both") -> str:
    """Find workspace files/dirs by glob (e.g. '**/*.py', 'mcp/*'). type: both|file|dir. Dirs end with '/'. Workspace only — for D:\\... or other drives use list_dir, not glob."""
    if type not in ("both", "file", "dir"):
        raise ToolError("type must be 'both', 'file' or 'dir'.")
    want_file = type in ("both", "file")
    want_dir = type in ("both", "dir")
    pattern = (pattern or "").strip().strip('"').strip("'")
    if _EXTERNAL_GLOB_RE.match(pattern):
        return (
            f"glob only searches the workspace ({_disp(ROOT)}). '{pattern}' is outside it. "
            "Use list_dir(path=..., max_depth=2 or 3) for that folder. Do not retry glob. "
            "If that listing is already in the findings ledger, organise now in one "
            "file_ops(dry_run=false) or one run_command script (dry_run=false). Do not dry_run first."
        )
    if len(pattern) > 1 and pattern.endswith("/") and not pattern.endswith("*/"):
        pattern = pattern.rstrip("/")
    rx = _glob_to_regex(pattern)
    basename_only = "/" not in pattern
    pat_low = pattern.lower()
    active_skip = {d for d in SKIP_DIRS if d.lower() not in pat_low}

    # Narrow the walk root if pattern begins with literal directory segments (e.g. "app/*.py")
    start_dir = ROOT
    start_prefix = ""
    if not basename_only:
        parts = pattern.split("/")
        lit: list[str] = []
        for seg in parts[:-1]:
            if any(ch in seg for ch in ("*", "?", "[")):
                break
            lit.append(seg)
        if lit:
            cand = (ROOT / "/".join(lit)).resolve()
            if cand == ROOT or ROOT in cand.parents:
                if cand.is_dir():
                    start_dir = cand
                    start_prefix = "/".join(lit) + "/"
                else:
                    return (f"No files or directories matched '{pattern}'. Try '**/*' to list everything, or a narrower "
                            f"prefix such as 'mcp/*' or '<folder>/*'.")

    matches: list[str] = []
    truncated = False
    stack: list[tuple[str, str]] = [(str(start_dir), start_prefix)]
    while stack and not truncated:
        cur_dir, prefix = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    name = entry.name
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_dir and name in active_skip:
                        continue
                    rel = prefix + name
                    if is_dir:
                        stack.append((entry.path, rel + "/"))
                    if rx.match(rel) or (basename_only and rx.match(name)):
                        if is_dir:
                            if want_dir:
                                matches.append(rel + "/")
                        elif want_file:
                            matches.append(rel)
                        if len(matches) >= 200:
                            truncated = True
                            break
        except OSError:
            continue
    if not matches:
        return (f"No files or directories matched '{pattern}'. Try '**/*' to list everything, or a narrower "
                f"prefix such as 'mcp/*' or '<folder>/*'.")
    out = sorted(matches)
    if truncated:
        out.append("... [200 result limit reached — pass a narrower pattern such as 'mcp/*' or "
                   "'<folder>/*', or type='dir' to list only directories]")
    return "\n".join(out)


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} TB"


# Suffixes that are real file types. Release names like Avatar.Fire.And.Ash are not.
_KNOWN_FILE_EXTS = frozenset({
    ".mkv", ".mp4", ".avi", ".mov", ".m4v", ".wmv", ".webm", ".flv", ".mpg", ".mpeg", ".ts",
    ".srt", ".sub", ".ass", ".ssa", ".vtt", ".idx", ".nfo", ".txt", ".log",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp",
    ".mp3", ".flac", ".aac", ".m4a", ".wav", ".ogg",
    ".zip", ".rar", ".7z", ".iso", ".tar", ".gz",
    ".py", ".js", ".mjs", ".cjs", ".json", ".md", ".html", ".css", ".xml", ".yml", ".yaml",
    ".exe", ".dll", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".csv",
})


def _file_mark(name: str, size: int) -> str:
    """Tag files so an extensionless multi-GB blob is not probed as a directory."""
    base = name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    ext = Path(base).suffix.lower()
    kind = "[file]" if ext in _KNOWN_FILE_EXTS else "[file no-ext]"
    # The rounded label is for reading. The integer is identity: 2.0 GB can hide two different lengths.
    return f"{kind} {_human_size(size)} ({size} B)  {name}"


def _peek_subdir(dir_path: str, max_scan: int = 400) -> str:
    """Fast O(1-scandir) 1-line summary of immediate children for depth-1 list_dir."""
    nf = 0
    nd = 0
    sz = 0
    capped = False
    sample_dirs: list[str] = []
    sample_files: list[str] = []
    try:
        with os.scandir(dir_path) as it:
            for i, entry in enumerate(it):
                if i >= max_scan:
                    capped = True
                    break
                try:
                    is_d = entry.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                if is_d:
                    nd += 1
                    if len(sample_dirs) < 4:
                        sample_dirs.append(entry.name + "/")
                else:
                    nf += 1
                    try:
                        sz += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
                    if len(sample_files) < 3:
                        sample_files.append(entry.name)
    except OSError:
        return ""
    if nf == 0 and nd == 0:
        return " (empty)"
    plus = "+" if capped else ""
    parts: list[str] = []
    if nd:
        parts.append(f"{nd}{plus} dir{'s' if nd != 1 else ''}")
    if nf:
        parts.append(f"{nf}{plus} file{'s' if nf != 1 else ''}")
        if sz:
            parts.append(_human_size(sz))
    summary = ", ".join(parts)
    if nd and not nf and nd <= 4 and not capped:
        sample_dirs.sort(key=str.lower)
        return f" ({summary}: {', '.join(sample_dirs)})"
    if nf and not nd and nf <= 2 and not capped:
        sample_files.sort(key=str.lower)
        return f" ({summary}: {', '.join(sample_files)})"
    return f" ({summary})"


def _list_dir_tree(base: Path, depth_limit: int, limit: int, active_skip: set[str]) -> str:
    """Fair-budget multi-depth tree so one huge subfolder (e.g. Memes/ or Season 1..7/) never
    starves sibling folders or blows past the inline context budget."""
    visited = 0
    total_files = 0
    total_dirs = 0
    total_bytes = 0

    def scan(cur: str, prefix: str, depth: int) -> dict:
        nonlocal visited, total_files, total_dirs, total_bytes
        subdirs: list[tuple[str, str]] = []
        files: list[tuple[str, int]] = []
        dir_bytes = 0
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    visited += 1
                    name = entry.name
                    try:
                        is_d = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_d and active_skip and name in active_skip:
                        continue
                    if is_d:
                        total_dirs += 1
                        subdirs.append((name, entry.path))
                    else:
                        total_files += 1
                        try:
                            sz = entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            sz = 0
                        total_bytes += sz
                        dir_bytes += sz
                        files.append((name, sz))
                    if visited > 15000:
                        break
        except PermissionError:
            if depth == 1:
                raise
        except OSError:
            pass
        subdirs.sort(key=lambda x: x[0].lower())
        files.sort(key=lambda x: x[0].lower())
        children: list[dict] = []
        if depth < depth_limit and visited <= 15000:
            for dname, dpath in subdirs:
                children.append(scan(dpath, prefix + dname + "/", depth + 1))
        return {
            "prefix": prefix,
            "path": cur,
            "depth": depth,
            "subdirs": subdirs,
            "files": files,
            "dir_bytes": dir_bytes,
            "children": children,
        }

    root_node = scan(str(base), "", 1)
    per_dir_files = 8 if total_dirs <= 5 else 4
    lines = [
        f"{_disp(base)}/ ({total_files} files, {total_dirs} dirs, {_human_size(total_bytes)}, depth<={depth_limit})"
    ]
    max_lines = max(10, min(int(limit or 80), 500))
    omitted = 0

    def emit(line: str) -> bool:
        nonlocal omitted
        if len(lines) - 1 >= max_lines:
            omitted += 1
            return False
        lines.append(line)
        return True

    def render(node: dict) -> None:
        indent = "  " * (node["depth"] - 1)
        # Interleave root-level entries alphabetically; inside subdirs show files (fair-sampled) then child dirs.
        if node["depth"] == 1:
            child_map = {c["prefix"]: c for c in node["children"]}
            entries: list[tuple[str, bool, object]] = []
            for dname, dpath in node["subdirs"]:
                entries.append((dname, True, (dname + "/", dpath, child_map.get(dname + "/"))))
            for fname, fsz in node["files"]:
                entries.append((fname, False, (fname, fsz)))
            entries.sort(key=lambda e: e[0].lower())
            for _, is_d, payload in entries:
                if is_d:
                    rel_d, dpath, cnode = payload  # type: ignore[misc]
                    if cnode is not None:
                        meta_parts = []
                        if cnode["subdirs"]:
                            meta_parts.append(f"{len(cnode['subdirs'])} dir{'s' if len(cnode['subdirs']) != 1 else ''}")
                        if cnode["files"]:
                            meta_parts.append(f"{len(cnode['files'])} file{'s' if len(cnode['files']) != 1 else ''}")
                            if cnode["dir_bytes"]:
                                meta_parts.append(_human_size(cnode["dir_bytes"]))
                        suffix = f" ({', '.join(meta_parts)})" if meta_parts else " (empty)"
                        emit(f"[dir] {rel_d}{suffix}")
                        render(cnode)
                    else:
                        emit(f"[dir] {rel_d}{_peek_subdir(dpath)}")
                else:
                    fname, fsz = payload  # type: ignore[misc]
                    emit(_file_mark(fname, fsz))
            return

        # Subfolder files (fairly sampled so one 100-file folder never starves siblings)
        flist = node["files"]
        if len(flist) <= per_dir_files:
            for fname, fsz in flist:
                emit(f"{indent}{_file_mark(fname, fsz)}")
        else:
            head_n = max(1, per_dir_files - 1)
            for fname, fsz in flist[:head_n]:
                emit(f"{indent}{_file_mark(fname, fsz)}")
            emit(f"{indent}... (+{len(flist) - head_n - 1} more)")
            last_name, last_sz = flist[-1]
            emit(f"{indent}{_file_mark(last_name, last_sz)}")

        child_map = {c["prefix"]: c for c in node["children"]}
        for dname, dpath in node["subdirs"]:
            rel_d = node["prefix"] + dname + "/"
            cnode = child_map.get(rel_d)
            if cnode is not None:
                meta_parts = []
                if cnode["subdirs"]:
                    meta_parts.append(f"{len(cnode['subdirs'])} dir{'s' if len(cnode['subdirs']) != 1 else ''}")
                if cnode["files"]:
                    meta_parts.append(f"{len(cnode['files'])} file{'s' if len(cnode['files']) != 1 else ''}")
                    if cnode["dir_bytes"]:
                        meta_parts.append(_human_size(cnode["dir_bytes"]))
                suffix = f" ({', '.join(meta_parts)})" if meta_parts else " (empty)"
                emit(f"{indent}[dir] {rel_d}{suffix}")
                render(cnode)
            else:
                emit(f"{indent}[dir] {rel_d}{_peek_subdir(dpath)}")

    render(root_node)
    if len(lines) == 1:
        lines.append("(empty)")
    elif omitted:
        lines.append(f"... and {omitted} more lines (raise limit or list a specific subfolder)")
    return "\n".join(lines)


_KNOWN_FOLDERS = {
    "downloads": "Downloads",
    "documents": "Documents",
    "desktop": "Desktop",
    "pictures": "Pictures",
    "videos": "Videos",
    "music": "Music",
}
_COPY_STEM_RE = re.compile(
    r"^(?P<stem>.+?)(?: \((\d+)\)|\((\d+)\)| - Copy(?: \((\d+)\))?)$",
    re.I,
)
_DUP_SKIP_DIRS = frozenset({
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "_quarantine", "_quarantine_duplicates",
})
_DUP_REPORT_CAP = 4500
_DUP_LOOSE_SHOW = 16
_DUP_TREE_SHOW = 12


def known_folder(name: str) -> Path | None:
    """Resolve a bare well-known folder name such as Downloads to an existing directory."""
    key = (name or "").strip().strip('"').strip("'").lower().rstrip("\\/")
    folder = _KNOWN_FOLDERS.get(key)
    if not folder:
        return None
    path = Path.home() / folder
    try:
        return path.resolve() if path.is_dir() else None
    except OSError:
        return None


def resolve_scan_dir(path: str) -> Path:
    """Resolve a duplicate-scan path: well-known name, ~, absolute host path, or workspace path."""
    raw = (path or "").strip().strip('"').strip("'")
    known = known_folder(raw)
    if known is not None:
        return known
    if not raw or raw in (".", "./"):
        return ROOT
    target = _read_target(raw)
    if not target.is_dir():
        raise ToolError(f"'{path}' is not a directory.")
    return target


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _copy_stem(name: str) -> str | None:
    match = _COPY_STEM_RE.match(Path(name).stem)
    return match.group("stem") if match else None


def _prefer_keep(paths: list[Path]) -> Path:
    def score(path: Path) -> tuple:
        copy = 1 if _copy_stem(path.name) else 0
        return (copy, len(path.parts), str(path).lower())
    return sorted(paths, key=score)[0]


def scan_duplicates(root: Path) -> dict:
    """Group files by size, then hash only size collisions. Same size alone is not a duplicate."""
    by_size: dict[int, list[Path]] = {}
    n_files = 0
    total_bytes = 0
    skipped = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _DUP_SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            path = Path(dirpath) / name
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                size = path.stat().st_size
            except OSError:
                skipped += 1
                continue
            n_files += 1
            total_bytes += size
            by_size.setdefault(size, []).append(path)

    size_collision_groups = 0
    size_only_groups = 0
    groups: list[dict] = []
    for size, paths in by_size.items():
        if len(paths) < 2:
            continue
        size_collision_groups += 1
        by_hash: dict[str, list[Path]] = {}
        for path in paths:
            try:
                by_hash.setdefault(_sha256_file(path), []).append(path)
            except OSError:
                skipped += 1
        for digest, same in by_hash.items():
            if len(same) < 2:
                continue
            ordered = sorted(same, key=lambda p: str(p).lower())
            keep = _prefer_keep(ordered)
            extras = [p for p in ordered if p != keep]
            groups.append({
                "size": size,
                "hash": digest,
                "paths": ordered,
                "keep": keep,
                "extras": extras,
                "loose": _loose_extras(root, ordered, keep),
            })
        if len(by_hash) > 1:
            size_only_groups += 1

    groups.sort(key=lambda g: (-g["size"] * len(g["extras"]), str(g["keep"]).lower()))
    extra_copies = sum(len(g["extras"]) for g in groups)
    reclaimable = sum(g["size"] * len(g["extras"]) for g in groups)
    loose_groups = [g for g in groups if g["loose"]]
    tree_groups = [g for g in groups if not g["loose"]]
    return {
        "root": root,
        "n_files": n_files,
        "total_bytes": total_bytes,
        "skipped": skipped,
        "size_collision_groups": size_collision_groups,
        "size_only_groups": size_only_groups,
        "groups": groups,
        "duplicate_groups": len(groups),
        "extra_copies": extra_copies,
        "reclaimable": reclaimable,
        "loose_groups": loose_groups,
        "tree_groups": tree_groups,
        "loose_extras": sum(len(g["loose"]) for g in loose_groups),
    }


def _loose_extras(root: Path, paths: list[Path], keep: Path) -> list[Path]:
    """Extras that are safe to set aside: copy-suffix names, or another copy in the same folder."""
    loose: list[Path] = []
    keep_parent = keep.parent
    originals = {p.name.lower() for p in paths if _copy_stem(p.name) is None}
    for path in paths:
        if path == keep:
            continue
        stem = _copy_stem(path.name)
        same_folder = path.parent == keep_parent
        suffix_of_kept = bool(stem) and (
            (keep.parent == path.parent and keep.stem.lower() == stem.lower())
            or any(
                other.parent == path.parent and other.stem.lower() == stem.lower()
                for other in paths
            )
            or stem.lower() + path.suffix.lower() in originals
        )
        if same_folder or suffix_of_kept:
            loose.append(path)
    return loose


def format_duplicate_report(scan: dict, *, limit: int = _DUP_REPORT_CAP) -> str:
    root = scan["root"]
    lines = [
        f"DUPLICATE REPORT {root}",
        f"scanned: {scan['n_files']} files, {scan['total_bytes']} B",
        "identity: same byte size AND same sha256. Same size alone is not a duplicate.",
        f"size groups whose files were not all identical: {scan['size_only_groups']}",
        f"duplicate groups: {scan['duplicate_groups']}",
        f"extra copies: {scan['extra_copies']}",
        f"reclaimable if one copy of each group is kept: {scan['reclaimable']} B",
        f"loose extras (copy-suffix or same folder): {scan['loose_extras']}",
        f"same content across different paths inside trees: {len(scan['tree_groups'])} groups",
    ]
    if scan["skipped"]:
        lines.append(f"skipped unreadable: {scan['skipped']}")
    lines.append("Nothing was changed.")

    loose = scan["loose_groups"]
    if loose:
        lines.append("Loose extras:")
        for group in loose[:_DUP_LOOSE_SHOW]:
            extra_names = ", ".join(p.name for p in group["loose"][:4])
            more = "" if len(group["loose"]) <= 4 else f" (+{len(group['loose']) - 4})"
            lines.append(
                f"  {group['size']} B  keep {group['keep'].relative_to(root).as_posix()}  "
                f"extras {extra_names}{more}"
            )
        if len(loose) > _DUP_LOOSE_SHOW:
            lines.append(f"  ... {len(loose) - _DUP_LOOSE_SHOW} more loose groups")
    else:
        lines.append("Loose extras: none")

    tree = scan["tree_groups"]
    if tree:
        by_top: dict[str, list[dict]] = {}
        for group in tree:
            tops = set()
            for path in group["paths"]:
                rel = path.relative_to(root)
                tops.add(rel.parts[0] if len(rel.parts) > 1 else ".")
            label = ", ".join(sorted(tops, key=str.lower))
            by_top.setdefault(label, []).append(group)
        lines.append("Leave in place (same content at paths a folder tree still needs):")
        shown = 0
        for label, items in sorted(by_top.items(), key=lambda kv: (-len(kv[1]), kv[0].lower())):
            extras = sum(len(g["extras"]) for g in items)
            lines.append(f"  {label}: {len(items)} groups, {extras} extra copies")
            shown += 1
            if shown >= _DUP_TREE_SHOW:
                remain = len(by_top) - shown
                if remain:
                    lines.append(f"  ... {remain} more folders")
                break
    lines.append(
        "A list request stops here. To set aside only loose extras, call dedupe_files. "
        "Do not strip files from inside a program folder, and do not invent counts."
    )
    text = "\n".join(lines)
    if len(text) > limit:
        text = text[: limit - 40].rstrip() + "\n... [report truncated]"
    return text


def duplicate_report(path: str) -> str:
    return format_duplicate_report(scan_duplicates(resolve_scan_dir(path)))


@_read_tool(READ_ONLY)
def find_duplicates(path: str = ".") -> str:
    """List duplicate files. Same size is not enough: size and sha256 must match. Read-only."""
    return duplicate_report(path)


@_register_tool(DESTRUCTIVE)
def dedupe_files(path: str = ".", dry_run: bool = False) -> str:
    """Move only loose extras (copy-suffix or same-folder copies) to _quarantine_duplicates. Tree paths stay. Reports measured counts."""
    root = resolve_scan_dir(path)
    before = scan_duplicates(root)
    planned: list[tuple[Path, Path]] = []
    quar = root / "_quarantine_duplicates"
    for group in before["loose_groups"]:
        for src in group["loose"]:
            rel = src.relative_to(root)
            planned.append((src, quar / rel))
    if dry_run:
        lines = [
            format_duplicate_report(before),
            f"dry_run: would move {len(planned)} loose extras into _quarantine_duplicates/.",
            "Nothing was changed.",
        ]
        return "\n".join(lines)
    moved = 0
    errors: list[str] = []
    for src, dst in planned:
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst = dst.with_name(dst.stem + f".{moved}" + dst.suffix)
            os.replace(src, dst)
            moved += 1
        except OSError as exc:
            errors.append(f"{src}: {exc}")
    after_files = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _DUP_SKIP_DIRS and not d.startswith(".")]
        after_files += len(filenames)
    lines = [
        f"DEDUPE {root}",
        f"before: {before['n_files']} files, {before['duplicate_groups']} duplicate groups, "
        f"{before['loose_extras']} loose extras",
        f"moved: {moved} loose extras into _quarantine_duplicates/",
        f"after: {after_files} files remaining outside quarantine",
        f"left in place: {len(before['tree_groups'])} tree groups whose paths were not loose extras",
    ]
    if errors:
        lines.append("errors: " + "; ".join(errors[:6]))
    lines.append("Counts above were measured. Do not invent a previous total.")
    return "\n".join(lines)


@_read_tool(READ_ONLY)
def list_dir(path: str = "~", sort: str = "name", limit: int = 80, pattern: str = "",
             recursive: bool = False, max_depth: int = 0) -> str:
    """List any host or workspace folder read-only (accepts '~', absolute paths, or relative paths). sort: name|size|mtime. pattern: glob filter. Pass max_depth=2 or 3 (or recursive=true) to inspect subfolders in one call."""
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
        raise ToolError(
            f"'{path}' is a FILE{size}, not a directory. Do not list_dir it again. "
            "Extensionless multi-GB names are files when the parent listing marks them [file no-ext]. "
            "List the parent folder, or read_file only if it is text."
        )
    pat_clean = (pattern or "").strip().replace("\\", "/")
    rx = None if pat_clean in ("", "*", "**", "**/*", "**/*.*", "*.*", ".") else _glob_to_regex(pat_clean)
    need_dir_mtime = order == "mtime"
    try:
        md = int(max_depth or 0)
    except (TypeError, ValueError):
        md = 0
    depth_limit = md if md > 0 else (999 if recursive else 1)
    in_workspace = base == ROOT or ROOT in base.parents
    if in_workspace and depth_limit > 1:
        hint = (str(path or "") + " " + str(pattern or "")).lower()
        active_skip = {d for d in SKIP_DIRS if d.lower() not in hint}
    else:
        active_skip = set()

    # Fair-budget indented tree for multi-depth exploration (prevents one big subfolder starving siblings).
    if md >= 2 and rx is None and order == "name":
        try:
            return _list_dir_tree(base, depth_limit, limit, active_skip)
        except PermissionError:
            raise ToolError(f"Permission denied reading '{path}'. Try a folder you own.")

    rows: list[tuple[int, float, str, bool, str]] = []
    n_files = 0
    n_dirs = 0
    total = 0
    visited = 0
    stack: list[tuple[str, str, int]] = [(str(base), "", 1)]
    try:
        while stack:
            cur_dir, prefix, depth = stack.pop()
            try:
                it = os.scandir(cur_dir)
            except PermissionError:
                if not prefix:
                    raise
                continue
            except OSError:
                continue
            with it:
                for entry in it:
                    visited += 1
                    name = entry.name
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_dir and active_skip and name in active_skip:
                        continue
                    rel = prefix + name
                    if is_dir and depth < depth_limit:
                        stack.append((entry.path, rel + "/", depth + 1))
                    if rx is None or rx.match(name):
                        if is_dir:
                            n_dirs += 1
                            mtime = 0.0
                            if need_dir_mtime:
                                try:
                                    mtime = entry.stat(follow_symlinks=False).st_mtime
                                except OSError:
                                    pass
                            rows.append((0, mtime, rel + "/", True, entry.path))
                        else:
                            n_files += 1
                            try:
                                st = entry.stat(follow_symlinks=False)
                                sz, mtime = st.st_size, st.st_mtime
                            except OSError:
                                sz, mtime = 0, 0.0
                            total += sz
                            rows.append((sz, mtime, rel, False, entry.path))
                    if depth_limit > 1 and visited > 20000:
                        stack.clear()
                        break
    except PermissionError:
        raise ToolError(f"Permission denied reading '{path}'. Try a folder you own.")

    if order == "size":
        rows.sort(key=lambda r: (r[3], -r[0]))
    elif order == "mtime":
        rows.sort(key=lambda r: -r[1])
    else:
        rows.sort(key=lambda r: r[2].lower())

    shown = rows[: max(1, min(int(limit or 80), 500))]
    show_mtime = order == "mtime"
    peek_dirs = depth_limit == 1 and rx is None and order == "name" and n_dirs <= 30
    lines = [
        f"{_disp(base)}/ ({n_files} files, {n_dirs} dirs, {_human_size(total)}, by {order})"
    ]
    for size, mtime, name, is_dir, full_path in shown:
        if is_dir:
            if show_mtime and mtime:
                ts = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
                lines.append(f"{ts}  {name}")
            elif peek_dirs:
                lines.append(f"[dir] {name}{_peek_subdir(full_path)}")
            else:
                lines.append(f"[dir] {name}")
        else:
            mark = _file_mark(name, size)
            if show_mtime and mtime:
                ts = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
                lines.append(f"{ts}  {mark}")
            else:
                lines.append(mark)
    if len(rows) > len(shown):
        lines.append(f"... and {len(rows) - len(shown)} more (raise limit or use pattern)")
    if not rows:
        lines.append("(empty)")
    return "\n".join(lines)


_QUERY_STOP = frozenset("""
    the and for from are was were with this that these those when what where why how who which
    can could should would will have has had does did not into out about only then than there
    you your please help need want find locate show explain tell fix look search check work working file
    files code project workspace repo repository using use our its but all any something nothing
    one two many much long get gets make made take takes part actually give
    happen happens possible same other their while being been currently instead
    must enough again able every rather than before after function method return returns
""".split())

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_DECLARATION = re.compile(
    r"^\s*(?:(?:export|public|private|async|static|default)\s+)*"
    r"(?:def|class|function|func|fn|const|let|var|struct|enum|interface|type)\s+([\w$]+)"
    r"|^\s*['\"]?([\w$.-]+)['\"]?\s*(?::|=(?!=))"
)
_EXAMPLE_PATH = re.compile(r"(?i)(?:^|[/_.-])(?:tests?|specs?|examples?|fixtures?|benchmarks?|mocks?|samples?)(?:[/_.-]|$)")
_FUNCTION = re.compile(
    r"^\s*(?:(?:export|public|private|async|static)\s+)*"
    r"(?:(?:def|function|func|fn|class)\s+([\w$]+)"
    r"|(?!if\b|for\b|switch\b|while\b|catch\b)([\w$]+)\s*\([^;{}]*\)\s*\{)"
)
_VALUE_LINE = re.compile(r"\b(?:return|raise|throw|if|case|true|false|null|none)\b|[=<>?!]|\d", re.I)
_DECISION = re.compile(
    r"\b(?:return|raise|throw|if|else|case|catch|yield)\b|[<>!=]=|&&|\|\||\?.+:|\[[^]]*:"
    r"|(?:\.\w+|\])\s*[+*/|&-]?=(?!=|>)"
)
_CONSTANT = re.compile(r"(?<![\w])\d+|\b(?:true|false|null|none)\b", re.I)
_QUANTITY = re.compile(r"\b(?:how (?:many|much|long|often|far)|number|maximum|minimum|duration|limit|interval|size|threshold)\b", re.I)
_WORD_GROUPS = (
    ("create", "new", "init", "construct"), ("start", "launch", "spawn", "boot"),
    ("stop", "kill", "terminate", "shutdown"), ("cancel", "interrupt", "abort"),
    ("write", "save", "persist", "store"), ("load", "read", "parse", "open"),
    ("drop", "remove", "delete", "clear"), ("directory", "folder", "dir"),
    ("limit", "maximum", "max", "cap", "bound"), ("minimum", "min", "floor"),
    ("delay", "wait", "timeout"), ("duration", "time", "elapsed"),
    ("config", "setting", "option", "preference"), ("default", "fallback", "initial"),
    ("select", "active", "current"), ("show", "display", "render"),
    ("error", "fail", "exception"), ("validate", "check", "verify"),
    ("location", "path", "root"), ("request", "query", "prompt"),
    ("size", "length", "bytes"), ("count", "number", "total"),
)
_RELATED = {word: group for group in _WORD_GROUPS for word in group}
_RANKED_CHARS = 4200
_PASSAGE_LINES = 12
_CONTEXT_CHARS = 6400
_REFERENCE = re.compile(
    r"\b[A-Z][A-Z0-9_]{4,}\b|(?<=\.)[a-zA-Z_]\w{4,}|--[\w-]{4,}|\b\w{6,}(?=\()"
    r"""|(?<=['"])[a-zA-Z]\w*(?:[-._]\w+)+(?=['"])"""
)
_NAMED_RESOURCE = re.compile(r"""\b(?:id|name|key)\s*[:=]\s*['"]([\w.-]+)['"]""")
_SOURCE_LANGUAGE = {
    "py": "python", "js": "javascript", "ts": "typescript", "jsx": "react", "tsx": "react",
    "rb": "ruby", "rs": "rust", "sh": "shell", "ps1": "powershell", "cmd": "windows",
    "bat": "windows", "swift": "swift", "kt": "kotlin", "cpp": "cpp", "cs": "csharp",
    "md": "markdown", "css": "stylesheet", "scss": "stylesheet", "html": "markup", "xml": "markup",
}


def _query_terms(request: str) -> list[str]:
    """Keep literal identifiers and phrases as well as their searchable components."""
    phrases = re.findall(r'''[`"]([^`"\n]{3,96})[`"]''', request)
    words = re.findall(r"\w+(?:[./:-]\w+)*", request.replace("\\", "/"))
    terms = {}
    for word in phrases + words:
        parts = re.split(r"[\W_]+", _CAMEL_BOUNDARY.sub(" ", word))
        # An isolated number inside an identifier is not evidence for that identifier.
        for part in dict.fromkeys([word, *(p for p in parts if p.isalpha())]):
            term = part.lower()
            if not 3 <= len(term) <= 96 or (term in _QUERY_STOP and part not in phrases):
                continue
            if part not in phrases and term.isalpha() and part.islower():
                if len(term) > 6 and term.endswith("ies"):
                    term = term[:-3]
                elif term.endswith("s") and not term.endswith(("ss", "us", "is")) and len(term) > 3:
                    term = term[:-1]
                if len(term) >= 6 and term.endswith(("ing", "ed")) and term not in _RELATED:
                    stem = term[:-3] if term.endswith("ing") else term[:-2]
                    if len(stem) >= 4:
                        term = stem[:-1] if len(stem) > 4 and stem[-1] == stem[-2] else stem
            distinctive = part in phrases or not term.isalpha() or (not part.islower() and not part.istitle())
            terms[term] = (distinctive, len(term))
    return sorted(terms, key=terms.__getitem__, reverse=True)[:12]


def _python_scopes(text: str) -> dict[int, list[str]] | None:
    """Keep enclosing symbols through multiline headers and nested definitions."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        # Incomplete source is common during editing. Use the text scanner instead.
        return None
    scopes: dict[int, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = _CAMEL_BOUNDARY.sub(" ", node.name)
            for n in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                scopes.setdefault(n, []).append(name)
    return scopes


class _WorkspaceTextIndex:
    """Process-local trigram index shared by automatic retrieval and explicit searches."""

    def __init__(self):
        self.lock = threading.Lock()
        self.db: sqlite3.Connection | None = None
        self.semantic = None
        self.scope = ROOT
        self.files: dict[str, tuple[tuple[int, ...], int, int, int, int]] = {}
        self.root_mtime = 0
        self.refresh_at = 0.0
        self.oversized = 0

    def invalidate(self) -> None:
        with self.lock:
            self.refresh_at = 0.0

    @staticmethod
    def _stamp(p: Path) -> tuple[int, ...]:
        s = p.lstat()
        if not stat.S_ISREG(s.st_mode):
            raise ToolError(f"Index path changed or is not a regular workspace file: {p}. Retry the search.")
        return s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino

    @staticmethod
    def _insert(db: sqlite3.Connection, rel: str, size: int) -> tuple[int, int, int, int]:
        p = ROOT / rel
        if p.resolve() != p:
            raise ToolError(f"Index path changed to a link: {rel}. Retry the search.")
        with p.open("rb") as stream:
            sample = stream.read(min(size, _BINARY_SAMPLE_BYTES))
            if _is_binary_sample(sample):
                return 0, 0, 0, 0
            data = sample + stream.read(size + 1 - len(sample))
        if len(data) != size:
            raise ToolError(f"'{rel}' changed during indexing. Retry the search.")
        text = data.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        first = last = start = 0
        first_passage = last_passage = 0
        scope = ""
        scope_indent = 0
        index_passages = size <= 2 * 1024 * 1024
        python_scopes = _python_scopes(text) if index_passages and p.suffix == ".py" else None
        path_terms = _CAMEL_BOUNDARY.sub(" ", rel) + " " + _SOURCE_LANGUAGE.get(p.suffix[1:].lower(), "")
        line = 1
        # Split only at line boundaries: a literal can straddle the nominal block size.
        while start < len(text):
            end = text.find("\n", start + 3072) + 1 or len(text)
            block = text[start:end]
            cursor = db.execute("INSERT INTO blocks VALUES (?, ?, ?)", (rel, line, block))
            if cursor.lastrowid is None:
                raise ToolError(f"Failed to index '{rel}'.")
            last = cursor.lastrowid
            first = first or last
            # The second index is for source-sized files. Large data files still
            # use the trigram index without tokenising millions of records twice.
            if index_passages:
                lines = block.removesuffix("\n").split("\n")
                for offset in range(0, len(lines), _PASSAGE_LINES):
                    window = lines[offset:offset + _PASSAGE_LINES]
                    scopes = {}
                    for number, source in enumerate(window, line + offset):
                        if python_scopes is not None:
                            scopes.update(dict.fromkeys(python_scopes.get(number, [])))
                            continue
                        stripped = source.lstrip()
                        indent = len(source) - len(stripped)
                        if stripped and indent <= scope_indent and not stripped.startswith(("#", "//")):
                            scope = ""
                        if match := _FUNCTION.match(source[:500]):
                            scope = _CAMEL_BOUNDARY.sub(" ", match[1] or match[2])
                            scope_indent = indent
                        if scope:
                            scopes[scope] = None
                    tokens = _CAMEL_BOUNDARY.sub(" ", "\n".join(s[:500] for s in window))
                    cursor = db.execute("INSERT INTO passages VALUES (?, ?, ?, ?, ?)",
                                        (path_terms, " ".join(scopes), tokens, last, offset))
                    if cursor.lastrowid is None:
                        raise ToolError(f"Failed to index source passages for '{rel}'.")
                    last_passage = cursor.lastrowid
                    first_passage = first_passage or last_passage
            line += block.count("\n")
            start = end
        return first, last, first_passage, last_passage

    def _refresh(self, db: sqlite3.Connection, rg: str, scope: Path) -> None:
        # Enumerate from ROOT even for a single file: explicit rg paths override ignore rules.
        root_mtime = ROOT.stat().st_mtime_ns
        cmd = [rg, "--no-config", "--files", "--null"]
        for name in _RG_EXCLUDE:
            cmd += ["--glob", f"!**/{name}/**"]
        listing = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=20)
        if listing.returncode not in (0, 1):
            raise ToolError(f"Index inventory failed: {listing.stderr.decode('utf-8', 'replace').strip()}")
        current = {}
        total = oversized = 0
        for raw in listing.stdout.split(b"\0"):
            if not raw:
                continue
            p = ROOT / raw.decode("utf-8")
            if not p.is_relative_to(scope):
                continue
            stamp = self._stamp(p)
            if stamp[0] > 16 * 1024 * 1024:
                oversized += 1
                continue
            total += stamp[0]
            if total > 64 * 1024 * 1024 or len(current) >= 50000:
                raise ToolError("Index scope exceeds 64 MiB or 50000 files. Narrow path or use regex grep.")
            current[_rel(p)] = stamp

        updated = {}
        with db:
            for rel, (stamp, first, last, p_first, p_last) in self.files.items():
                if current.get(rel) == stamp:
                    updated[rel] = self.files[rel]
                elif first:
                    db.execute("DELETE FROM blocks WHERE rowid BETWEEN ? AND ?", (first, last))
                    if p_first:
                        db.execute("DELETE FROM passages WHERE rowid BETWEEN ? AND ?", (p_first, p_last))
            for rel in sorted(current.keys() - updated.keys()):
                stamp = current[rel]
                updated[rel] = (stamp, *self._insert(db, rel, stamp[0]))
        if self.semantic and updated != self.files:
            self.semantic.refresh(db)
        self.files, self.scope, self.oversized = updated, scope, oversized
        self.root_mtime = root_mtime
        self.refresh_at = time.monotonic() + 2

    def _database(self, rg: str, target: Path) -> sqlite3.Connection:
        if self.db is None:
            db = sqlite3.connect(":memory:", check_same_thread=False)
            db.execute("CREATE VIRTUAL TABLE blocks USING fts5(path, line UNINDEXED, body, tokenize=trigram)")
            db.execute("CREATE VIRTUAL TABLE passages USING fts5("
                       "path, scope, tokens, block UNINDEXED, start UNINDEXED, tokenize='porter unicode61')")
            self.db = db
        if (time.monotonic() >= self.refresh_at or not target.is_relative_to(self.scope)
                or ROOT.stat().st_mtime_ns != self.root_mtime):
            # A narrow literal lookup must not evict a warm workspace before the next turn.
            scope = self.scope if self.files and target.is_relative_to(self.scope) else target
            self._refresh(self.db, rg, scope)
        return self.db

    def ranked(self, rg: str, request: str) -> str:
        """Retrieve a bounded set of blocks, then score exact source lines within them."""
        terms = _query_terms(request)
        if not terms:
            return "No matches for this request: no searchable terms."
        related = {alias: t for t in terms for alias in _RELATED.get(t, ()) if alias not in terms}
        anchors = {t for t in terms if "_" in t or "/" in t or " " in t or any(c.isdigit() for c in t)}
        anchors.update(t.lower() for t in re.findall(r"\b\w*[a-z][A-Z]\w+\b", request) if t.lower() in terms)
        # A number qualifying a named symbol is a ranking clue, not a record ID.
        symbols = {t for t in anchors if not t.isdecimal()}
        if symbols:
            anchors = symbols
        with self.lock:
            for _ in range(2):
                db = self._database(rg, ROOT)
                rows = self._candidates(db, terms, related, anchors)
                hits = self._rank_lines(rows, terms, related, anchors, bool(_QUANTITY.search(request)))
                if hits and not any(t.isdecimal() for t in anchors):
                    hits = self._resolve_references(db, hits, terms)
                if not anchors or (symbols and hits):
                    hits = self._include_passages(db, hits, request, terms, symbols)
                try:
                    if all(self._stamp(ROOT / rel) == self.files[rel][0] and (ROOT / rel).resolve() == ROOT / rel
                           for rel in {path for path, _, _ in hits}):
                        return "\n".join(f"{path}:{n}:{excerpt}" for path, n, excerpt in hits) or "No matches for this request."
                except FileNotFoundError:
                    pass  # Retry against a new inventory rather than cite a removed file.
                self.refresh_at = 0.0
            raise ToolError("Workspace changed during retrieval. Retry the search.")

    def _include_passages(self, db: sqlite3.Connection, hits: list[tuple[str, int, str]],
                          request: str, terms: list[str], symbols: set[str]) -> list[tuple[str, int, str]]:
        """Find complete local decisions even if the answer line shares no literal query words."""
        words = dict.fromkeys(t for t in re.findall(r"[^\W_]{3,}", _CAMEL_BOUNDARY.sub(" ", request).lower())
                              if t not in _QUERY_STOP and not t.isdecimal())
        if len(words) < 2:
            return hits
        # For named functions rank the *rest* of the question within the whole
        # body. Otherwise the signature and call sites crowd out later branches.
        named = [w for w in re.findall(r"\w+", request) if w.lower() in symbols]
        phrases = list(dict.fromkeys(_CAMEL_BOUNDARY.sub(" ", w).replace("_", " ").strip().lower() for w in named))
        other = words.keys() - set(" ".join(phrases).split())
        words.update(dict.fromkeys(w.lower() for w in named if w.isalpha()))
        query = " OR ".join(f'"{t}"' for t in list(words)[:20])
        in_scope = False
        if phrases and other:
            scopes = " OR ".join(f'"{p}"' for p in phrases if p)
            detail = " OR ".join(f'"{w}"' for w in sorted(other)[:20])
            scoped = f"scope : ({scopes})"
            if scopes and db.execute("SELECT 1 FROM passages WHERE passages MATCH ? LIMIT 1", (scoped,)).fetchone():
                # A recognised declaration is still authoritative when none of the
                # descriptive words occur literally in its body.
                query = f"{scoped} AND tokens : ({detail})"
                in_scope = True
        select = (
            "SELECT p.rowid, b.rowid, b.path, b.line, b.body, p.start, highlight(passages, 0, char(1), char(2)), "
            "highlight(passages, 1, char(1), char(2)), highlight(passages, 2, char(1), char(2)), p.rank "
            "FROM passages p JOIN blocks b ON b.rowid=p.block "
            "WHERE passages MATCH ? AND p.rank MATCH 'bm25(0.6,1.2,1.0)' ORDER BY p.rank LIMIT ?"
        )
        rows = db.execute(select, (query, 72 if self.semantic else 30)).fetchall()
        # Repeated prose can fill the entire BM25 shortlist. Retrieve an independent
        # shortlist where the request matches both the enclosing symbol/path and code.
        structural = {}
        if not in_scope:
            constraint = f"{{path scope}} : ({query}) AND tokens : ({query})"
            for row in db.execute(select, (constraint, 12)):
                structural[row[0]] = len(structural)
                rows.append(row)
        examples = any(_EXAMPLE_PATH.search(t) for t in terms)
        passages = {}
        for rowid, block_id, path, first, block, start, filename, scope, marked, rank in rows:
            if rowid in passages:
                continue
            if not examples and _EXAMPLE_PATH.search(path):
                continue
            matched = set(re.findall("\x01([^\x02]+)\x02", marked.lower()))
            context = set(re.findall("\x01([^\x02]+)\x02", (filename + " " + scope).lower()))
            if len(matched | context) < 2 or (not matched and not self.semantic):
                continue
            score = -rank * math.sqrt(len(matched | context))
            if _SOURCE_LANGUAGE.get(path.rsplit(".", 1)[-1].lower()) in words:
                score *= 1.5
            doc = f"{filename} {scope}\n{marked}".replace("\x01", "").replace("\x02", "")
            passages[rowid] = (score, block_id, path, first, block, start, matched, doc)
        ordered = sorted(passages, key=lambda k: passages[k][0], reverse=True)
        if self.semantic:
            # Retrieve independently of BM25, not just rescore the same truncated hit list.
            prior = {k: 1 / (10 + i) for i, k in enumerate(ordered)}
            for k, i in structural.items():
                if k in prior:
                    prior[k] += 1 / (10 + i)
            if hits and not in_scope and other:
                nearest = self.semantic.nearest(request)
                for i, k in enumerate(nearest):
                    if k not in passages:
                        block_id, path, first, block, start, doc = db.execute(
                            "SELECT b.rowid, b.path, b.line, b.body, p.start, p.path || ' ' || p.scope || ' ' || p.tokens "
                            "FROM passages p JOIN blocks b ON b.rowid=p.block WHERE p.rowid=?", (k,)
                        ).fetchone()
                        if not examples and _EXAMPLE_PATH.search(path):
                            continue
                        passages[k] = (0, block_id, path, first, block, start, set(words), doc)
                    prior[k] = prior.get(k, 0) + 1 / (10 + i)
        if not passages:
            return hits
        if self.semantic:
            scores = self.semantic.scorer.score(_CAMEL_BOUNDARY.sub(" ", request), [p[-1] for p in passages.values()])
            # Fuse the two orders instead of comparing unrelated BM25 scores and model logits.
            for rank, (_, k) in enumerate(sorted(zip(scores, passages), reverse=True)):
                prior[k] += 1 / (8 + rank)
            ordered = sorted(prior, key=prior.__getitem__, reverse=True)

        candidates = []
        for priority, k in enumerate(ordered):
            score, block_id, path, first, block, start, matched, _ = passages[k]
            window = []
            lines = block.removesuffix("\n").split("\n")
            # A storage boundary is not a source boundary. Keep neighbours from
            # the same file even when they live in an otherwise unmatched block.
            if start < _PASSAGE_LINES or start + 2 * _PASSAGE_LINES > len(lines):
                adjacent = db.execute(
                    "SELECT rowid, body FROM blocks WHERE rowid IN (?, ?) AND path=?",
                    (block_id - 1, block_id + 1, path),
                )
                for neighbour, body in adjacent:
                    other = body.removesuffix("\n").split("\n")
                    if neighbour < block_id and start < _PASSAGE_LINES:
                        prefix = other[-(_PASSAGE_LINES - start):]
                        first -= len(prefix)
                        start += len(prefix)
                        lines = prefix + lines
                    elif neighbour > block_id:
                        lines.extend(other[:_PASSAGE_LINES])
            begin = max(0, start - _PASSAGE_LINES)
            for i, line in enumerate(lines[begin:start + 2 * _PASSAGE_LINES], begin):
                excerpt = line[:180]
                if len(excerpt.strip()) < 4 or excerpt.lstrip().startswith(("//", "# ", "/*", "*")):
                    continue
                decision = bool(_DECISION.search(excerpt))
                distance = max(start - i, i - (start + _PASSAGE_LINES - 1))
                if distance > 3 and not decision:
                    continue
                value = 1 + 2 * decision + bool(_CONSTANT.search(excerpt))
                if re.search(r"(?:[+*/-]=? |(?:\w|\])\s*=\s*['\"])", excerpt):
                    value += 1
                low = excerpt.lower()
                direct = sum(t in low for t in matched)
                weight = value + min(3, direct)
                if distance > 0:
                    weight /= 1 + distance / _PASSAGE_LINES
                window.append((weight, path, first + i, excerpt))
            # Reserve some space for the strongest lines in independent passages
            # before filling in the rest of the most likely branches.
            for index, (weight, path, n, excerpt) in enumerate(sorted(window, reverse=True)):
                importance = score * weight
                if self.semantic:
                    # Decay within each passage as well as across passages. Otherwise
                    # the first window's incidental neighbours outrank later direct hits.
                    importance = weight / math.sqrt((priority + 1) * (index + 1))
                candidates.append((importance, path, n, excerpt))
        cited = {(p, n) for p, n, _ in hits}
        size = sum(len(p) + len(s) + 10 for p, _, s in hits)
        budget = max(_CONTEXT_CHARS, min(8192, READ_CHARS * 3)) if self.semantic else _CONTEXT_CHARS
        for _, path, n, excerpt in sorted(candidates, reverse=True):
            if (path, n) in cited:
                continue
            cost = len(path) + len(excerpt) + 10
            if size + cost > budget:
                continue
            size += cost
            hits.append((path, n, excerpt))
            cited.add((path, n))
        # Keep each file's strongest lead for auto-seek, then present the supporting lines in order.
        leads = {}
        support = []
        for hit in hits:
            if hit[0] in leads:
                support.append(hit)
            else:
                leads[hit[0]] = hit
        return [*leads.values(), *sorted(support)]

    @staticmethod
    def _resolve_references(db: sqlite3.Connection, hits: list[tuple[str, int, str]],
                            terms: list[str]) -> list[tuple[str, int, str]]:
        """Follow one hop from likely consumers to declarations, within the same prompt budget."""
        refs = {}
        declared = set()
        for path, _, text in hits:
            if match := _DECLARATION.match(text) or _FUNCTION.match(text):
                declared.add(match[1] or match[2])
            for name in _REFERENCE.findall(text):
                if name.islower() and "_" not in name and "-" not in name:
                    continue
                refs.setdefault(name, path)
        for name in declared:
            refs.pop(name, None)
        if not refs:
            return hits
        names = sorted(refs, key=lambda name: sum(t in name.lower() for t in terms), reverse=True)[:24]
        query = " OR ".join(f'"{name}"' for name in names)
        blocks = db.execute("SELECT rowid, path, line, body FROM blocks WHERE body MATCH ? LIMIT 48", (query,))
        definitions = {}
        for block_id, path, first, body in blocks:
            if len(body) > 65536:
                continue
            lines = body.removesuffix("\n").split("\n")
            for i, line in enumerate(lines):
                for resource in _NAMED_RESOURCE.findall(line[:180]):
                    if resource in refs and (path == refs[resource] or not _EXAMPLE_PATH.search(path)):
                        definitions.setdefault(resource, [(path, first + i, line[:180])])
                function = _FUNCTION.match(line[:180])
                match = function or _DECLARATION.match(line[:180])
                if not match:
                    continue
                name = match[1] or match[2]
                if name not in refs or (path != refs[name] and _EXAMPLE_PATH.search(path)):
                    continue
                if name not in definitions or path == refs[name]:
                    definition = [(path, first + i, line[:180])]
                    if function and not line.rstrip().endswith("}"):
                        indent = len(line) - len(line.lstrip())
                        following = lines[i + 1:i + 13]
                        if len(following) < 12:
                            next_block = db.execute(
                                "SELECT body FROM blocks WHERE rowid=? AND path=?", (block_id + 1, path)
                            ).fetchone()
                            if next_block:
                                following.extend(next_block[0].split("\n", 12)[:12 - len(following)])
                        for j, branch in enumerate(following, i + 1):
                            branch = branch[:180]
                            if not branch.strip():
                                continue
                            if _FUNCTION.match(branch) or len(branch) - len(branch.lstrip()) <= indent:
                                break
                            # A guard or success return alone can conceal the fallback.
                            if _DECISION.search(branch) and len(definition) < 5:
                                definition.append((path, first + j, branch))
                    definitions[name] = definition
        cited = {(p, n) for p, n, _ in hits}
        extra = []
        for name in names:
            for row in definitions.get(name, ()):
                if row[:2] not in cited and len(extra) < 8:
                    extra.append(row)
                    cited.add(row[:2])
        if not extra:
            return hits
        combined = hits[:10] + extra + hits[10:]
        size = 0
        for i, (path, _, text) in enumerate(combined):
            size += len(path) + len(text) + 10
            if size > _RANKED_CHARS:
                return combined[:i]
        return combined

    @staticmethod
    def _candidates(db: sqlite3.Connection, terms: list[str], related: dict[str, str],
                    anchors: set[str]) -> list[tuple[str, int, str]]:
        def query(words: list[str]) -> str:
            return " OR ".join('"' + word.replace('"', '""') + '"' for word in words)

        # A rare ID or quoted phrase can locate the answer without scoring every
        # occurrence of surrounding words in, for example, a million-row table.
        if anchors:
            exact = db.execute("SELECT rowid, path, line, body FROM blocks WHERE blocks MATCH ? LIMIT 65",
                               (query(sorted(anchors)),)).fetchall()
            if not exact and any(t.isdecimal() for t in anchors):
                return []
            if 0 < len(exact) <= 64:
                rows = [row[1:] for row in exact]
                if not any(t.isdecimal() for t in anchors):
                    for rowid, path, _, _ in exact[:12]:
                        rows.extend(db.execute("SELECT path,line,body FROM blocks WHERE rowid=? AND path=?",
                                               (rowid + 1, path)))
                return sorted(set(rows))
        sql = ("SELECT path, line, body FROM blocks WHERE blocks MATCH ? "
               "AND rank MATCH 'bm25(2.0, 0.0, 1.0)' ORDER BY rank LIMIT ?")
        rows = db.execute(sql, (query(terms), 40)).fetchall()
        if related:
            rows.extend(db.execute(sql, (query(terms + list(related)), 16)))
        return sorted(set(rows))

    @staticmethod
    def _rank_lines(rows: list[tuple[str, int, str]], terms: list[str],
                    related: dict[str, str], anchors: set[str], quantity: bool) -> list[tuple[str, int, str]]:
        """Rank small source neighbourhoods, keeping declarations ahead of incidental uses."""
        if not rows:
            return []
        examples = any(_EXAMPLE_PATH.search(t) for t in terms)
        words = terms + list(related)
        coverage = [(path + "\n" + body).lower() for path, _, body in rows]
        counts = {t: sum(block.count(t) for block in coverage) for t in terms}
        weights = {t: 1 + math.log1p(len(rows) / (1 + counts[t])) for t in terms}
        weights.update({alias: 0.35 * weights[t] for alias, t in related.items()})
        available = {t for t in terms if counts[t]}
        if not available or (len(terms) >= 3 and len(available) == 1 and not available & anchors):
            return []
        numbers = {t for t in anchors if t.isdecimal()}
        if not numbers <= available:
            return []
        # Restore adjacent blocks so a declaration and its body can straddle an index boundary.
        passages: list[tuple[str, int, list[str]]] = []
        for path, first, block in rows:
            if passages and path == passages[-1][0] and first == passages[-1][1] + len(passages[-1][2]):
                passages[-1][2].extend(block.removesuffix("\n").split("\n"))
            else:
                passages.append((path, first, block.removesuffix("\n").split("\n")))
        candidates = []
        for path, first, lines in passages:
            path_low = path.lower()
            filename = path_low.rsplit("/", 1)[-1]
            language = _SOURCE_LANGUAGE.get(filename.rsplit(".", 1)[-1])
            path_score = sum(weights[t] * (2 if t in filename else 0.65) for t in words if t in path_low)
            prior = 0.48 if not examples and _EXAMPLE_PATH.search(path) else 1.0
            if language in terms:
                prior *= 1.4
            matches = [[t for t in words if t in low] for low in map(str.lower, lines)]
            scope = 0.0
            for i, (line, found) in enumerate(zip(lines, matches)):
                if numbers and not numbers.intersection(found):
                    continue
                head = line[:500]
                function = _FUNCTION.match(head)
                if function:
                    name = (function[1] or function[2]).lower()
                    scope = 10.0 if name in anchors else sum(weights[t] for t in words if t in name)
                constant = bool(_CONSTANT.search(head))
                if not found and not (quantity and constant and (scope or path_score)):
                    continue
                low = line.lower()
                nearby = dict.fromkeys(t for group in matches[max(0, i - 8):i + 9] for t in group)
                support = sum(weights[t] for t in nearby)
                tokens = set(re.split(r"[\W_]+", _CAMEL_BOUNDARY.sub(" ", head).lower()))
                direct = sum(weights[t] * (1.8 if t in tokens else 1.3 if t in anchors or len(t) > 5 else 0.65)
                             for t in found)
                score = support + path_score + scope + direct
                if len(available.intersection(found)) >= 2:
                    score += 0.5 * direct
                if anchors.intersection(found):
                    score += 8
                declaration = function or _DECLARATION.match(head)
                if declaration:
                    name = (declaration[1] or declaration[2]).lower()
                    if any(t in name for t in found):
                        score *= 1.4 if constant else 1.2
                    if name in anchors or (name in terms and len(terms) <= 3):
                        score += 12
                if low.lstrip().startswith(("//", "# ", "/*", "*", '"""')):
                    score *= 0.7
                elif constant and quantity:
                    score *= 1.85
                elif _DECISION.search(head):
                    score *= 1.35
                elif "(" in line:
                    score *= 1.16
                elif _VALUE_LINE.search(line):
                    score *= 1.12
                pos = low.index(max(found, key=lambda t: (t in anchors, weights[t]))) if found else 0
                key = (prior * score, len(found), not low[:pos].strip(), "(" in line, -pos, -first - i)
                candidates.append((key, path, first, lines, i, pos, matches))

        # Select independent leads, then distribute the remaining budget over nearby
        # decisions and values. They often answer the question without repeating its words.
        hits = []
        evidence = []
        size = 0
        candidates.sort(key=lambda c: c[0], reverse=True)
        for key, path, first, lines, i, pos, matches in candidates:
            if len(hits) >= 10 or key[0] < candidates[0][0][0] * 0.2:
                break
            if any(p == path and (abs(n - first - i) < 4 or excerpt == lines[i]) for p, n, excerpt in hits):
                continue
            left = max(0, pos - 60)
            excerpt = ("..." if left else "") + lines[i][left:left + 180]
            size += len(path) + len(excerpt) + 10
            if size > _RANKED_CHARS:
                break
            hits.append((path, first + i, excerpt))
            if numbers:
                continue
            for j in range(max(0, i - 12), min(len(lines), i + 33)):
                s = lines[j][:180].strip()
                if j == i or len(s) < 4 or s.startswith(("//", "# ", "/*", "*")):
                    continue
                weight = 1 + bool(_VALUE_LINE.search(s)) + bool(re.search(r"\d|['\"]", s))
                weight += min(3, sum(weights[t] for t in matches[j]))
                if _DECISION.search(s):
                    weight += 2
                if quantity and _CONSTANT.search(s):
                    weight += 3
                distance = abs(i - j)
                if distance == 1:
                    weight += 2
                elif j < i:
                    distance += 2
                priority = key[0] * weight / (10 + distance)
                evidence.append((priority, path, first + j, lines[j][:180]))
        cited = {(p, n) for p, n, _ in hits}
        for _, path, n, excerpt in sorted(evidence, reverse=True):
            if (path, n) not in cited and size + len(path) + len(excerpt) + 10 <= _RANKED_CHARS:
                hits.append((path, n, excerpt))
                cited.add((path, n))
                size += len(path) + len(excerpt) + 10
        return hits

    def search(self, rg: str, pattern: str, target: Path, glob_filter: str, ignore_case: bool) -> str:
        if not 3 <= len(pattern) <= 200 or not pattern.strip() or any(c in pattern for c in "\r\n\0"):
            raise ToolError("Index mode needs a single-line literal of 3-200 characters. Use content for regex.")
        if not target.exists():
            raise ToolError(_missing_path_message(_rel(target)))
        try:
            glob_rx = _glob_to_regex(glob_filter) if glob_filter else None
        except re.error as e:
            raise ToolError(f"Invalid glob_filter: {e}") from e
        literal = re.compile(re.escape(pattern), re.IGNORECASE if ignore_case else 0)
        phrase = '"' + pattern.replace('"', '""') + '"'
        with self.lock:
            for _ in range(2):
                db = self._database(rg, target)
                hits = self._lookup(db, phrase, literal, target, glob_rx, "/" in glob_filter)
                if hits is not None:
                    if not hits:
                        hits.append(f"No matches for '{pattern}' in indexed workspace text.")
                    if self.oversized:
                        hits.append(f"[Index skipped {self.oversized} files over 16 MiB.]")
                    return "\n".join(hits)
                self.refresh_at = 0.0
            raise ToolError("Workspace changed during both index lookups. Use mode='content' for a live scan.")

    def _lookup(self, db: sqlite3.Connection, phrase: str, literal: re.Pattern, target: Path,
                glob_rx: re.Pattern | None, match_path: bool) -> list[str] | None:
        hits = []
        rows = db.execute("SELECT path, line, body FROM blocks WHERE body MATCH ?", (phrase,))
        for rel, first, block in rows:
            p = ROOT / rel
            if not p.is_relative_to(target) or (glob_rx and not glob_rx.match(rel if match_path else p.name)):
                continue
            # A cached posting is not evidence if an external editor has changed its source.
            try:
                if self._stamp(p) != self.files[rel][0] or p.resolve() != p:
                    return None
            except FileNotFoundError:
                return None
            for number, line in enumerate(block.split("\n"), first):
                match = literal.search(line)
                if not match:
                    continue
                if len(hits) == 8:
                    return hits + ["[More matches; narrow path or glob_filter.]"]
                left = max(0, match.start() - 70)
                right = max(left + 200, match.end() + 40)
                excerpt = ("..." if left else "") + line[left:right] + ("..." if right < len(line) else "")
                hits.append(f"{rel}:{number}:{excerpt}")
        return hits


_TEXT_INDEX = _WorkspaceTextIndex()


def warm_index() -> None:
    """Build before accepting requests. A missing optional index must not disable other tools."""
    rg = shutil.which("rg")
    if not rg:
        print("Workspace index unavailable: ripgrep not found.", file=sys.stderr)
        return
    try:
        with _TEXT_INDEX.lock:
            db = _TEXT_INDEX._database(rg, ROOT)
            if _TEXT_INDEX.semantic is None and (scorer := RERANK.load()):
                semantic = RERANK.PassageIndex(scorer)
                semantic.refresh(db)
                _TEXT_INDEX.semantic = semantic
    except (ToolError, OSError, UnicodeError, subprocess.TimeoutExpired, sqlite3.Error) as e:
        print(f"Workspace index unavailable: {e}", file=sys.stderr)


@_read_tool(READ_ONLY)
def grep(pattern: str, path: str = ".", mode: str = "content", glob_filter: str = "",
         ignore_case: bool = False, context: int = 0) -> str:
    """Workspace search. mode='ranked' finds relevant paths and lines for a request. mode='index' finds literal substrings (3-200 chars). Regex modes: content (default)|files|count. Narrow with path or glob_filter (e.g. '*.py')."""
    rg = shutil.which("rg")
    if not rg:
        raise ToolError("ripgrep (rg) is not installed or not on PATH. Install it from github.com/BurntSushi/ripgrep.")
    if mode not in ("content", "files", "count", "index", "ranked"):
        raise ToolError("mode must be 'content', 'files', 'count', 'index' or 'ranked'.")
    target = _safe(path)
    # Index mode is literal-only; alternation or a single-file target is served by a live scan.
    if mode == "index" and ("|" in pattern or target.is_file()):
        if "|" not in pattern:
            pattern = re.escape(pattern)
        mode = "content"
    if mode in ("index", "ranked"):
        if context:
            raise ToolError("Use read_file at a matching line for context, or grep with mode='content'.")
        try:
            if mode == "ranked":
                if target != ROOT or glob_filter:
                    raise ToolError("Ranked search covers the whole workspace. Omit path and glob_filter.")
                return _TEXT_INDEX.ranked(rg, pattern)
            return _TEXT_INDEX.search(rg, pattern, target, glob_filter, ignore_case)
        except (OSError, UnicodeError, subprocess.TimeoutExpired, sqlite3.Error) as e:
            _TEXT_INDEX.invalidate()
            raise ToolError(f"Workspace index unavailable: {e}. Try a narrower path or mode='content'.") from e
    rel = "."
    try:
        rel = target.relative_to(ROOT).as_posix() or "."
    except Exception:
        rel = str(path or ".")
    at_root = rel in (".", "")
    cmd = [rg, "--color", "never", "--path-separator", "/", "--with-filename",
           "--max-columns", "240", "--max-filesize", "256K"]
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
            cmd += ["-C", str(min(context, 5)), "--field-context-separator", r"\x1f", "--no-context-separator"]
    if ignore_case:
        cmd.append("-i")
    if glob_filter:
        cmd += ["--glob", glob_filter]
    cmd += _rg_exclude_globs(target)
    cmd += ["-e", pattern, "--", rel]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20 if at_root else 30)
    except subprocess.TimeoutExpired:
        raise ToolError("Search timed out. Use a narrower path or glob_filter (or web_search for public facts).")
    if r.returncode == 1:
        hint = " Try ignore_case=true or a simpler pattern."
        if at_root:
            hint += " For public/current questions use web_search; for code, pass path= to a subfolder."
        return f"No matches for '{pattern}'.{hint}"
    if r.returncode != 0:
        raise ToolError(f"ripgrep error: {r.stderr.strip()}")
    out = re.sub(r"(?m)^\./", "", r.stdout)
    if mode == "content":
        if context > 0:
            return _grep_with_context(out, min(context, 5))
        out = _rank_grep_lines(out)
    # File cap, not a mid-word character cut. Small models do not open the spilled artifact.
    return cap_grep_output(out)

# Small 8-file LRU cache for paging calls. Keyed by path -> (blake2b_digest, size, total_lines).
# Verifying exact byte digest guarantees same-mtime / same-size replacements never return stale counts.
_PAGE_CACHE: dict[str, tuple[bytes, int, int]] = {}
_PAGE_CACHE_MAX = 8
_STREAM_THRESHOLD = 4 * 1024 * 1024  # stream files > 4 MiB without loading them whole into RAM
_BINARY_SAMPLE_BYTES = 8192
_TEXT_CONTROLS = frozenset({9, 10, 11, 12, 13, 27})  # \t \n \v \f \r ESC


def _is_binary_sample(sample: bytes) -> bool:
    """Fast O(8 KB) check rejecting binary/media files before any full-file read or UTF-8 decode."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    # Valid UTF-8 with few non-text control bytes is text (allows CJK, emoji, \u2028, \x0b, etc.).
    bad_ctrl = sum(1 for b in sample if b < 32 and b not in _TEXT_CONTROLS)
    if bad_ctrl / len(sample) > 0.15:
        return True
    # Trim up to 3 trailing bytes in case the 8 KB slice cut mid-UTF-8 codepoint.
    trimmed = sample
    for _ in range(3):
        try:
            trimmed.decode("utf-8")
            return False
        except UnicodeDecodeError as e:
            if e.start >= len(trimmed) - 3:
                trimmed = trimmed[: e.start]
                continue
            decoded = sample.decode("utf-8", errors="replace")
            return decoded.count("\ufffd") / max(len(decoded), 1) > 0.10
    return False


def _binary_error(path: str, size: int) -> ToolError:
    return ToolError(
        f"'{path}' is a binary file ({_human_size(size)}), not a text file. "
        "Do not call read_file on binary or media files; use list_dir or run_command instead."
    )


def _file_page(p: Path, path_arg: str, size: int, start: int, stop: int) -> tuple[list[str], int, bool]:
    """Return (page_lines, total_lines, total_is_exact) with single-open binary guard & streaming > 4 MiB."""
    if size > _STREAM_THRESHOLD:
        try:
            with p.open("rb") as fb:
                if _is_binary_sample(fb.read(_BINARY_SAMPLE_BYTES)):
                    raise _binary_error(path_arg, size)
        except OSError as e:
            raise ToolError(f"Could not read '{path_arg}': {e}")
        page: list[str] = []
        total = 0
        exact = True
        with p.open("r", encoding="utf-8", errors="replace", newline=None) as f:
            for idx, raw in enumerate(f):
                total = idx + 1
                if start <= idx < stop:
                    page.append(raw.rstrip("\r\n")[:500])
                elif idx >= stop and size > 32 * 1024 * 1024 and total >= max(stop + 1, 100_000):
                    exact = False
                    break
        return page, total, exact
    if size >= 65536 and stop <= 4096:
        data = p.read_bytes()
        if _is_binary_sample(data[:_BINARY_SAMPLE_BYTES]):
            raise _binary_error(path_arg, size)
        key = str(p)
        digest = hashlib.blake2b(data, digest_size=16).digest()
        cached = _PAGE_CACHE.get(key)
        if cached and cached[0] == digest and cached[1] == size:
            total = cached[2]
        elif data and data.isascii() and not any(sep in data for sep in b"\r\v\f\x1c\x1d\x1e"):
            total = data.count(b"\n") + (not data.endswith(b"\n"))
            if len(_PAGE_CACHE) >= _PAGE_CACHE_MAX:
                _PAGE_CACHE.pop(next(iter(_PAGE_CACHE)))
            _PAGE_CACHE[key] = (digest, size, total)
        else:
            # Release the raw buffer before allocating every Unicode line.
            text = data.decode("utf-8", errors="replace")
            del data
            lines = text.splitlines()
            return lines[start:stop], len(lines), True
        rows = islice(io.BytesIO(data), start, stop)
        return [row[:500].removesuffix(b"\n").decode("ascii") for row in rows], total, True
    if size > 0:
        try:
            with p.open("rb") as fb:
                if _is_binary_sample(fb.read(_BINARY_SAMPLE_BYTES)):
                    raise _binary_error(path_arg, size)
        except OSError as e:
            raise ToolError(f"Could not read '{path_arg}': {e}")
    text = p.read_text(encoding="utf-8", errors="replace")
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.splitlines()
    return lines[start:stop], len(lines), True


@_read_tool(READ_ONLY)
def read_file(path: str, offset: int = 1, limit: int = 200) -> str:
    """Read a text file with 1-based line numbers (default 200 lines). Never call on binary/media files. Read before editing."""
    p = _existing_file(path)
    stat = p.stat()
    start = max(offset, 1) - 1
    lines, total, exact = _file_page(p, path, stat.st_size, start, start + max(limit, 1))
    _READ_STATE[str(p)] = stat.st_mtime_ns
    if start >= total:
        return f"[{_disp(p)} has {total} lines; offset {offset} is past the end]"
    shown, size = [], 0
    for i, line in enumerate(lines, start + 1):
        row = f"{i}\t{line[:500]}"
        if shown and size + len(row) > READ_CHARS:
            break  # keep the result inside the context budget; the model pages with offset
        shown.append(row)
        size += len(row) + 1
    end = start + len(shown)
    total_label = str(total) if exact else f"{total}+"
    more = f" Use offset={end + 1} to continue." if (not exact or end < total) else ""
    return "\n".join(shown) + f"\n[lines {start + 1}-{end} of {total_label}.{more}]"


def _workspace_existing_file(path: str) -> Path:
    """Resolve an existing file strictly inside the workspace ROOT (never external host paths)."""
    p = _safe(path)
    if not p.is_file():
        raise ToolError(f"File not found in workspace: {path}")
    return p


def _expand_paad_copy(text: str) -> tuple[str, int]:
    """Expand «COPY:path:L1-L2» / <<COPY:path:L1-L2>> markers from verified workspace read files."""
    if "COPY:" not in text:
        return text, 0
    try:
        return PAAD.expand_copy_markers(text, _workspace_existing_file, _check_fresh)
    except ValueError as e:
        raise ToolError(str(e))


# ----------------------------------------------------------------------------- changing files
@_register_tool(DESTRUCTIVE)
def write_file(path: str, content: str) -> str:
    """Create a new file or replace a read file. Supports <<COPY:path:L1-L2>>. Use edit_file for partial changes."""
    p = _safe(path)
    _check_writable(p)
    _check_fresh(p)
    content, copied_lines = _expand_paad_copy(content)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    _mark_read(p)
    copy_note = f" (spliced {copied_lines} lines via COPY)" if copied_lines else ""
    return f"Wrote {len(content)} characters to {_rel(p)}{copy_note}" + _lint(p)


@_register_tool(EDITS)
def edit_file(
    path: str,
    old_string: str = "",
    new_string: str = "",
    replace_all: bool = False,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Replace exact old_string OR 1-based inclusive start_line..end_line (after read_file) with new_string. Supports <<COPY:path:L1-L2>>."""
    p = _existing_file(path)
    _check_writable(p)
    raw_text = p.read_text(encoding="utf-8", errors="replace")
    has_bom = raw_text.startswith("\ufeff")
    text = raw_text[1:] if has_bom else raw_text
    new_string, copied_lines = _expand_paad_copy(new_string)
    copy_note = f" (spliced {copied_lines} lines via COPY)" if copied_lines else ""

    # PAAD-Anchor: zero-hash-overhead 1-based line-range edit guarded by _READ_STATE freshness.
    if start_line is not None or end_line is not None:
        if start_line is None or end_line is None:
            raise ToolError("Both start_line and end_line must be provided for line-range edits.")
        _check_fresh(p)
        try:
            updated, replaced_n = PAAD.apply_line_anchor_edit(text, int(start_line), int(end_line), new_string)
        except ValueError as e:
            raise ToolError(str(e))
        if updated == text:
            raise ToolError("Line-range edit produced identical content; nothing to change.")
        p.write_text(("\ufeff" + updated) if has_bom else updated, encoding="utf-8")
        _mark_read(p)
        return f"Edited {_rel(p)}: replaced lines {start_line}-{end_line} ({replaced_n} lines){copy_note}." + _lint(p)

    if not old_string:
        raise ToolError("Provide either non-empty old_string or both start_line and end_line.")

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
    replaced = text.replace(old_string, new_string)
    p.write_text(("\ufeff" + replaced) if has_bom else replaced, encoding="utf-8")
    _mark_read(p)
    return f"Edited {_rel(p)}: replaced {count if replace_all else 1} occurrence(s){copy_note}." + _lint(p)


def _samefile_safe(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _resolve_fs_path(raw: str, base: Path | None = None) -> Path:
    """Resolve a workspace-relative, base-relative, or absolute host path for file_ops (forbids .agent).
    Resolves only the parent directory so symlinks at the final path component are preserved."""
    s = (raw or "").strip().strip('"').strip("'")
    if not s:
        raise ToolError("Empty path in file_ops.")
    if _is_absolute(s):
        raw_p = Path(_expand_host_path(s))
        if (not raw_p.exists() and not raw_p.is_symlink()
                and re.match(r"(?i)^[a-z]:", s) and any(ch in s for ch in "\t\n\r\b\f")):
            repaired = Path(_expand_host_path(s.translate(_WIN_CTRL_MAP)))
            if repaired.exists() or repaired.is_symlink() or repaired.parent.exists():
                raw_p = repaired
    else:
        anchor = base if base is not None else ROOT
        raw_p = anchor / s
    norm = Path(os.path.normpath(str(raw_p)))
    if norm == norm.parent or not norm.name:
        try:
            p = norm.resolve()
        except OSError:
            p = norm
    else:
        try:
            p = norm.parent.resolve() / norm.name
        except OSError:
            p = norm
    try:
        parent_res = p.parent.resolve()
    except OSError:
        parent_res = p.parent
    for cand in (p, parent_res):
        try:
            if cand.relative_to(ROOT).parts[:1] == (".agent",):
                raise ToolError("The .agent folder is managed by the harness and cannot be modified.")
        except ValueError:
            pass
    return p


def _guard_non_root(p: Path, op: str, protected: tuple[Path | None, ...] = ()) -> None:
    if p == p.parent:
        raise ToolError(f"Refusing to {op} filesystem/drive root '{p}'.")
    targets: list[tuple[str, Path]] = [("workspace root", ROOT)]
    try:
        targets.append(("home directory", Path.home().resolve()))
    except OSError:
        pass
    for b in protected:
        if b is not None:
            targets.append(("base directory", b))
    p_norm = os.path.normcase(str(p))
    p_res = None
    if not p.is_symlink():
        try:
            p_res = os.path.normcase(str(p.resolve()))
        except OSError:
            p_res = None
    for label, t in targets:
        try:
            t_res = t.resolve()
        except OSError:
            t_res = t
        for anc in (t_res, *t_res.parents):
            anc_norm = os.path.normcase(str(anc))
            if p_norm == anc_norm or (p_res is not None and p_res == anc_norm):
                if anc == t_res:
                    raise ToolError(f"Refusing to {op} {label} '{p}'.")
                raise ToolError(f"Refusing to {op} ancestor '{p}' of {label} '{t_res}'.")


def _is_same_or_descendant(src: Path, dst: Path) -> bool:
    """True when `dst` is `src` itself or lies strictly inside `src`."""
    s_norm = os.path.normcase(str(src))
    if os.path.normcase(str(dst)) == s_norm:
        return True
    for anc in dst.parents:
        if os.path.normcase(str(anc)) == s_norm:
            return True
    return False


def _preflight_merge_collisions(src: Path, dst: Path) -> None:
    """Recursively check for file/type collisions before mutating any child during merge or copy."""
    for child in src.iterdir():
        target = dst / child.name
        if not (target.exists() or target.is_symlink()):
            continue
        if child.is_dir() and not child.is_symlink() and target.is_dir() and not target.is_symlink():
            _preflight_merge_collisions(child, target)
        else:
            raise FileExistsError(f"Destination already exists: {target}")


def _unique_dest(path: Path) -> Path:
    if not path.exists() and not path.is_symlink():
        return path
    stem, suf = path.stem, path.suffix
    for i in range(1, 1000):
        cand = path.with_name(f"{stem}__dup{i}{suf}")
        if not cand.exists() and not cand.is_symlink():
            return cand
    return path.with_name(f"{path.name}.{uuid.uuid4().hex[:6]}")


def _quarantine_dir(anchor: Path | None, src: Path) -> Path:
    base = anchor if anchor is not None else src.parent
    q = base / "_quarantine"
    if _is_same_or_descendant(src, q) or os.path.normcase(str(q)) == os.path.normcase(str(src)):
        q = src.parent / "_quarantine"
    return q


def _merge_dir_into(
    src: Path,
    dst: Path,
    *,
    quarantine: Path | None = None,
    notes: list[str] | None = None,
    _rel: str = "",
) -> None:
    """Move entries from `src` into `dst`, then remove empty `src`.

    File collisions are quarantined when `quarantine` is set (existing destination is kept).
    Without it, a collision raises FileExistsError before anything is moved.
    """
    if _is_same_or_descendant(src, dst):
        raise ToolError(f"Cannot merge directory '{src}' into itself or its descendant '{dst}'.")
    if quarantine is None and dst.exists() and dst.is_dir() and not dst.is_symlink():
        _preflight_merge_collisions(src, dst)
    dst.mkdir(parents=True, exist_ok=True)
    for child in list(src.iterdir()):
        target = dst / child.name
        rel = f"{_rel}/{child.name}" if _rel else child.name
        if child.is_dir() and not child.is_symlink() and target.is_dir() and not target.is_symlink():
            _merge_dir_into(child, target, quarantine=quarantine, notes=notes, _rel=rel)
        elif target.exists() or target.is_symlink():
            if quarantine is None:
                raise FileExistsError(f"Destination already exists: {target}")
            qdst = _unique_dest(quarantine / rel)
            qdst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(child), str(qdst))
            if notes is not None:
                notes.append(f"quarantine {rel} (kept existing {target.name})")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(child), str(target))
    try:
        src.rmdir()
    except OSError:
        pass


def _collision_names(src: Path, dst: Path, limit: int = 6) -> tuple[int, list[str]]:
    found: list[str] = []
    count = 0

    def walk(s: Path, d: Path, prefix: str) -> None:
        nonlocal count
        try:
            kids = list(s.iterdir())
        except OSError:
            return
        for child in kids:
            rel = f"{prefix}/{child.name}" if prefix else child.name
            target = d / child.name
            if child.is_dir() and not child.is_symlink() and target.is_dir() and not target.is_symlink():
                walk(child, target, rel)
            elif target.exists() or target.is_symlink():
                count += 1
                if len(found) < limit:
                    found.append(rel)

    if dst.exists() and dst.is_dir() and not dst.is_symlink():
        walk(src, dst, "")
    return count, found


def _file_op_kind(item: dict) -> str:
    raw = str(item.get("op") or item.get("action") or "").strip().lower()
    if raw in ("mkdir", "makedirs", "md"):
        return "mkdir"
    if raw in ("move", "mv", "rename", "ren"):
        return "move"
    if raw in ("copy", "cp"):
        return "copy"
    if raw in ("delete", "del", "remove", "rm", "rmdir"):
        return "delete_recursive" if item.get("recursive") is True else "delete"
    return raw


def _delete_target(item: dict, top_base: Path | None) -> Path | None:
    try:
        item_base = top_base
        raw_item_base = str(item.get("base_dir") or item.get("cwd") or "").strip()
        if raw_item_base:
            item_base = _resolve_fs_path(raw_item_base)
        raw_path = str(item.get("path") or "").strip()
        raw_src = str(item.get("src") or item.get("target") or "").strip()
        if raw_path and raw_src:
            if _is_absolute(raw_src):
                return None
            return _resolve_fs_path(raw_src, _resolve_fs_path(raw_path, item_base))
        if not (raw_path or raw_src):
            return None
        return _resolve_fs_path(raw_path or raw_src, item_base)
    except Exception:
        return None


def _move_src(item: dict, top_base: Path | None) -> Path | None:
    try:
        raw_s = str(item.get("src") or item.get("source") or item.get("from") or "").strip()
        raw_d = str(item.get("dst") or item.get("dest") or item.get("destination") or item.get("to") or item.get("target") or "").strip()
        if not raw_s:
            return None
        raw_ib = str(item.get("base_dir") or item.get("cwd") or "").strip()
        item_base = _resolve_fs_path(raw_ib) if raw_ib else top_base
        raw_p = str(item.get("path") or "").strip()
        op_base = _resolve_fs_path(raw_p, item_base) if (raw_p and (not _is_absolute(raw_s) or not _is_absolute(raw_d))) else item_base
        return _resolve_fs_path(raw_s, op_base)
    except Exception:
        return None


def _path_inside(parent: Path, child: Path) -> bool:
    return _is_same_or_descendant(parent, child) and os.path.normcase(str(parent)) != os.path.normcase(str(child))


def _defer_directory_deletes(operations: list, top_base: Path | None) -> list:
    """Delete an emptied parent after its children move out.

    A directory delete that is not an ancestor of a moved source stays in place.
    Postponing it would merge into the folder the model asked to remove first.
    """
    sources = [
        src for item in operations
        if isinstance(item, dict) and _file_op_kind(item) in ("move", "copy")
        for src in (_move_src(item, top_base),) if src is not None
    ]
    early: list = []
    late: list = []
    for item in operations:
        if not isinstance(item, dict) or _file_op_kind(item) != "delete":
            early.append(item)
            continue
        target = _delete_target(item, top_base)
        if (
            target is not None
            and target.is_dir()
            and not target.is_symlink()
            and any(_path_inside(target, src) for src in sources)
        ):
            late.append(item)
        else:
            early.append(item)
    return early + late


def _fit_file_ops(operations: list) -> list:
    """Prefix of a cut-off batch that file_ops will accept."""
    kept: list = []
    size = 2
    for op in operations:
        try:
            piece = len(json.dumps(op, ensure_ascii=False)) + 1
        except (TypeError, ValueError):
            break
        if kept and (len(kept) >= _FILE_OPS_MAX_OPS or size + piece > _FILE_OPS_MAX_CHARS):
            break
        kept.append(op)
        size += piece
    return kept


def _mixes_recursive_delete(operations: list) -> bool:
    kinds = [_file_op_kind(i) for i in operations if isinstance(i, dict)]
    return "delete_recursive" in kinds and ("move" in kinds or "copy" in kinds)


_FILE_OPS_SCHEMA = {
    "type": "object",
    "properties": {
        "base_dir": {
            "type": "string",
            "description": "Optional base folder (e.g. 'D:\\Videos\\Movies') so relative src/dst/path values resolve inside it.",
            "default": "",
        },
        "operations": {
            "type": "array",
            "description": "Ordered list of filesystem operations.",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "description": "mkdir, move, copy, or delete (aliases mv/rename/cp/rm/del/md accepted)"},
                    "action": {"type": "string"},
                    "src": {"type": "string"},
                    "dst": {"type": "string"},
                    "path": {"type": "string"},
                    "recursive": {"type": "boolean"},
                    "overwrite": {"type": "boolean"},
                    "merge": {"type": "boolean"},
                },
            },
        },
        "dry_run": {
            "type": "boolean",
            "description": "Preview only. Omit it so this call performs the changes. Set true only when the user asked to preview.",
            "default": False,
        },
        "truncated": {
            "type": "boolean",
            "description": "Harness-only. Set when a cut-off call was salvaged. Do not set this yourself.",
            "default": False,
        },
    },
    "required": ["operations"],
}

_FILE_OPS_MAX_OPS = 80
_FILE_OPS_MAX_CHARS = 12000


_META_DIR_RE = re.compile(r"(?i)^_?(?:meta|metadata|notes|info|subtitles?|subs|temp|tmp|misc)$")
_MOVIES_DIR_RE = re.compile(r"(?i)^(?:movies?|films?|single[\s._-]*movies?)$")
_SERIES_DIR_RE = re.compile(r"(?i)^(?:series|tv(?:[\s._-]*shows?)?|shows?)$")
_EPISODIC_NAME_RE = re.compile(r"(?i)(?:^|[\s._\-\(\[])(?:s\d{1,2}(?:e\d{1,2})?|season[\s._-]?\d+|\d{1,2}x\d{2})(?:[\s._\-\)\]]|$)")
_FILMS_NAME_RE = re.compile(r"(?i)(?:^|[\s._\-\(\[])(?:films?|movies?)(?:[\s._\-\)\]]|$)")
_VIDEO_EXTS = frozenset({".mkv", ".mp4", ".avi", ".mov", ".m4v", ".wmv", ".webm", ".flv"})
_LEFTOVER_MEDIA_DIR_RE = re.compile(
    r"(?i)(?:[\(\[\.](?:19|20)\d{2}(?:[\)\]\.]|$)|\b(?:1080p|2160p|720p|480p|bluray|webrip|web-dl|remux|season\s*\d+|s\d{1,2}(?:e\d{1,2})?)\b)"
)
_RELEASE_PARENT_RE = re.compile(
    r"(?i)(?:(?:19|20)\d{2}|1080p|2160p|720p|480p|bluray|webrip|web-dl|remux|x264|x265|hevc|h\.?264|h\.?265)"
)


_GENERIC_BUCKET_NAMES = frozenset({
    "collections", "collection", "single movies", "single", "movies", "movie", "films", "film",
    "series", "tv", "tv shows", "shows", "misc", "other", "unsorted", "downloads", "temp", "tmp",
    "_meta", "meta", "metadata", "archive", "new", "incoming", "videos", "media",
})


def _audit_file_ops_layout(
    folder: Path,
    dst_dirs: set[str],
    moved_pairs: list[tuple[Path, Path]] | None = None,
) -> list[str]:
    """Fast, bounded, task-agnostic post-op sanity check catching common organisation mistakes:
    subfolders moved out of named parent groups into generic buckets, and (only when media files
    or media folders are involved) video files dumped into _meta, episodic folders inside Movies/,
    Films/ inside Series/, or unmoved media items left loose at folder root."""
    if not folder.is_dir():
        return []
    checks: list[str] = []
    try:
        with os.scandir(folder) as it:
            top_entries = sorted(islice(it, 200), key=lambda e: e.name.lower())
    except OSError:
        return []

    top_dirs = [e for e in top_entries if e.is_dir(follow_symlinks=False)]
    top_files = [e for e in top_entries if not e.is_dir(follow_symlinks=False)]

    # Check for named parent groups lost when moving nested SUBDIRECTORIES into a generic bucket.
    lost_parents: list[str] = []
    for src_p, dst_p in moved_pairs or ():
        if not (dst_p.is_dir() and not dst_p.is_symlink()):
            continue
        try:
            rel_s = src_p.relative_to(folder)
            rel_d = dst_p.relative_to(folder)
        except ValueError:
            continue
        if len(rel_s.parts) >= 2 and len(rel_d.parts) >= 2 and rel_d.parts[0].lower() in _GENERIC_BUCKET_NAMES:
            orig_parent = rel_s.parts[-2]
            if orig_parent.lower() not in _GENERIC_BUCKET_NAMES and not _RELEASE_PARENT_RE.search(orig_parent):
                dst_low = "/".join(rel_d.parts).lower()
                if orig_parent.lower() not in dst_low:
                    lost_parents.append(f"{rel_s.as_posix()} -> {rel_d.as_posix()} (lost parent '{orig_parent}')")
    if lost_parents:
        checks.append(
            f"[check] Subfolder(s) moved without their parent group: {'; '.join(lost_parents[:4])} — "
            "verify whether keeping them grouped under their parent folder is clearer."
        )

    # Only run media-specific layout checks when the folder or batch actually involves media files or media folders.
    has_media_top_dir = any(_MOVIES_DIR_RE.match(d.name) or _SERIES_DIR_RE.match(d.name) for d in top_dirs)
    has_media_top_file = any(Path(f.name).suffix.lower() in _VIDEO_EXTS for f in top_files)
    has_media_moved = any(
        (sp.suffix.lower() in _VIDEO_EXTS or dp.suffix.lower() in _VIDEO_EXTS)
        for sp, dp in (moved_pairs or ())
    )
    if not (has_media_top_dir or has_media_top_file or has_media_moved):
        return checks

    for d in top_dirs:
        nm = d.name
        is_meta = bool(_META_DIR_RE.match(nm))
        is_movies = bool(_MOVIES_DIR_RE.match(nm))
        is_series = bool(_SERIES_DIR_RE.match(nm))
        if not (is_meta or is_movies or is_series):
            continue
        try:
            with os.scandir(d.path) as kit:
                kids = sorted(islice(kit, 100), key=lambda e: e.name.lower())
        except OSError:
            continue
        if is_meta:
            bad_media = []
            for k in kids:
                if not k.is_dir(follow_symlinks=False):
                    ext = Path(k.name).suffix.lower()
                    try:
                        sz = k.stat(follow_symlinks=False).st_size
                    except OSError:
                        sz = 0
                    if ext in _VIDEO_EXTS or sz >= 50 * 1024 * 1024:
                        bad_media.append(k.name)
            if bad_media:
                sample = ", ".join(bad_media[:4]) + (f", +{len(bad_media) - 4} more" if len(bad_media) > 4 else "")
                checks.append(f"[check] '{nm}/' contains {len(bad_media)} video/large file(s) ({sample}) — metadata folders should NOT hold media files; move them to the right media folder.")
        elif is_movies:
            episodic = [k.name for k in kids if _EPISODIC_NAME_RE.search(k.name)]
            if episodic:
                checks.append(f"[check] '{nm}/' contains episodic/season item(s): {', '.join(episodic[:5])} — move TV shows/seasons to your Series/TV folder.")
        elif is_series:
            films = [k.name for k in kids if _FILMS_NAME_RE.search(k.name)]
            if films:
                checks.append(f"[check] '{nm}/' contains film/movie item(s): {', '.join(films[:5])} — move films/movies to your Movies folder.")

    # Check for unmoved loose video files or release dirs left at root when >= 2 target category dirs exist.
    cat_dirs = {d.name.lower() for d in top_dirs if (_MOVIES_DIR_RE.match(d.name) or _SERIES_DIR_RE.match(d.name) or _META_DIR_RE.match(d.name) or d.name.lower() in dst_dirs)}
    if len(cat_dirs) >= 2:
        leftover: list[str] = []
        for f in top_files:
            if Path(f.name).suffix.lower() in _VIDEO_EXTS:
                leftover.append(f.name)
        for d in top_dirs:
            if d.name.lower() not in cat_dirs:
                if _LEFTOVER_MEDIA_DIR_RE.search(d.name):
                    leftover.append(d.name + "/")
        if leftover:
            checks.append(f"[check] Still unmoved at root of {folder}/: {', '.join(leftover[:6])} — move them into the right category folder so nothing is left behind.")
    return checks


def _compact_post_layout(folder: Path, max_chars: int = 2200, touched_top: set[str] | None = None) -> str:
    """Compact bounded 2-level post-op layout showing child names so the model can verify moves with 0 extra calls."""
    if not folder.is_dir():
        return ""
    lines = [f"Result layout ({folder}/):"]
    used = len(lines[0])
    try:
        with os.scandir(folder) as it:
            top = sorted(islice(it, 150), key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
    except OSError:
        return ""
    _SKIP_HEAVY = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv"})
    for entry in top:
        try:
            is_d = entry.is_dir(follow_symlinks=False)
        except OSError:
            continue
        if is_d:
            if entry.name in _SKIP_HEAVY and (not touched_top or entry.name.lower() not in touched_top):
                ln = f"  {entry.name}/ (skipped)"
            else:
                capped = False
                try:
                    with os.scandir(entry.path) as kit:
                        raw_kids = list(islice(kit, 101))
                    if len(raw_kids) > 100:
                        capped = True
                        raw_kids = raw_kids[:100]
                    kids = sorted(raw_kids, key=lambda k: (not k.is_dir(follow_symlinks=False), k.name.lower()))
                    knames = [(k.name + "/" if k.is_dir(follow_symlinks=False) else k.name) for k in kids]
                except OSError:
                    knames = []
                if not knames:
                    ln = f"  {entry.name}/ (empty)"
                elif len(knames) <= 10 and not capped:
                    ln = f"  {entry.name}/ ({len(knames)}: {', '.join(knames)})"
                else:
                    cnt = f"{len(knames)}+" if capped else str(len(knames))
                    rem = f"+{len(knames) - 8}+ more" if capped else f"+{len(knames) - 8} more"
                    ln = f"  {entry.name}/ ({cnt}: {', '.join(knames[:8])}, {rem})"
        else:
            ln = f"  {entry.name}"
        if used + len(ln) + 1 > max_chars:
            lines.append("  ...")
            break
        lines.append(ln)
        used += len(ln) + 1
    return "\n".join(lines)


def _preview_file_ops(operations: list, top_base: Path | None, container_dsts: set[str]) -> str:
    """Classify a batch (merges, nests, collisions) without touching the filesystem."""
    lines = [f"dry_run: {len(operations)} operations. Nothing was changed."]
    n_coll = 0
    shown = 0
    for idx, item in enumerate(operations, 1):
        if shown >= 60:
            lines.append(f"  ... (+{len(operations) - idx + 1} more)")
            break
        shown += 1
        if not isinstance(item, dict):
            lines.append(f"  #{idx}: expected object")
            continue
        kind = _file_op_kind(item)
        if kind in ("delete", "delete_recursive"):
            target = _delete_target(item, top_base)
            label = _disp(target) if target is not None else "?"
            flag = " recursive" if kind == "delete_recursive" else ""
            lines.append(f"  would delete{flag} {label}")
            continue
        if kind == "mkdir":
            raw_path = str(item.get("path") or item.get("dst") or item.get("target") or "").strip()
            lines.append(f"  would mkdir {raw_path or '?'}")
            continue
        if kind not in ("move", "copy"):
            lines.append(f"  #{idx}: unknown op {kind!r}")
            continue
        raw_s = str(item.get("src") or item.get("source") or item.get("from") or "").strip()
        raw_d = str(item.get("dst") or item.get("dest") or item.get("destination") or item.get("to") or item.get("target") or "").strip()
        raw_p = str(item.get("path") or "").strip()
        raw_ib = str(item.get("base_dir") or item.get("cwd") or "").strip()
        try:
            item_base = _resolve_fs_path(raw_ib) if raw_ib else top_base
            op_base = _resolve_fs_path(raw_p, item_base) if (raw_p and (not _is_absolute(raw_s) or not _is_absolute(raw_d))) else item_base
            src = _resolve_fs_path(raw_s, op_base)
            dst = _resolve_fs_path(raw_d, op_base)
        except Exception as e:
            lines.append(f"  #{idx}: {e}")
            continue
        if not (src.exists() or src.is_symlink()):
            lines.append(f"  #{idx}: missing {raw_s or src.name}")
            continue
        src_is_dir = src.is_dir() and not src.is_symlink()
        dst_exists_dir = dst.exists() and dst.is_dir() and not dst.is_symlink()
        dst_is_container = os.path.normcase(str(dst)) in container_dsts
        same_leaf = src_is_dir and dst_exists_dir and os.path.normcase(dst.name) == os.path.normcase(src.name)
        verb = "copy" if kind == "copy" else "move"
        if same_leaf:
            n_c, names = _collision_names(src, dst)
            n_coll += n_c
            extra = f"; {n_c} collision(s) -> _quarantine/ ({', '.join(names)})" if n_c else ""
            lines.append(f"  would merge {src.name}/ -> {dst.name}/{extra}")
        elif src_is_dir and (dst_exists_dir or dst_is_container):
            sub = dst / src.name
            if sub.exists() and sub.is_dir() and not sub.is_symlink():
                n_c, names = _collision_names(src, sub)
                n_coll += n_c
                extra = f"; {n_c} collision(s) -> _quarantine/" if n_c else ""
                lines.append(f"  would merge {src.name}/ into {dst.name}/{src.name}/{extra}")
            else:
                lines.append(f"  would {verb} {src.name}/ -> {dst.name}/{src.name}/")
        else:
            lines.append(f"  would {verb} {src.name} -> {raw_d}")
    if n_coll:
        lines.append(f"{n_coll} file collision(s) would be quarantined. Existing files stay in place.")
    lines.append(
        "Nothing was changed. Apply these same operations now with dry_run=false. "
        "Do not re-list or dry_run again. A large tree is one run_command script with dry_run=false."
    )
    return "\n".join(lines)


@_register_tool(DESTRUCTIVE, schema_override=_FILE_OPS_SCHEMA)
def file_ops(operations: list, base_dir: str = "", dry_run: bool = False, truncated: bool = False) -> str:
    """Batch mkdir/move/copy/delete in this call (dry_run defaults off). Pass base_dir so relative paths resolve there. Moving a folder onto an existing folder of the same name merges into it; file collisions go to _quarantine/ (existing file kept). Do not mix recursive deletes with moves. For a large tree use one run_command script with dry_run=false instead of a long list. Set dry_run=true only when the user asked to preview."""
    if not isinstance(operations, list) or not operations:
        raise ToolError("operations must be a non-empty list of objects, e.g. [{'op': 'move', 'src': '...', 'dst': '...'}].")
    try:
        payload_chars = len(json.dumps(operations, ensure_ascii=False))
    except (TypeError, ValueError):
        payload_chars = _FILE_OPS_MAX_CHARS + 1
    trimmed_ops = 0
    if len(operations) > _FILE_OPS_MAX_OPS or payload_chars > _FILE_OPS_MAX_CHARS:
        if not truncated:
            raise ToolError(
                f"file_ops payload is too large ({len(operations)} ops, {payload_chars} chars; "
                f"max {_FILE_OPS_MAX_OPS} ops or {_FILE_OPS_MAX_CHARS} chars). Nothing was changed. "
                "Do not retry this list. For a large tree run one script now: "
                "run_command(cwd='<folder>', language='python', script='...', dry_run=false, timeout_seconds=120). "
                "For a short batch, send at most 40 operations in this call. Do not dry_run first."
            )
        fitted = _fit_file_ops(operations)
        trimmed_ops = len(operations) - len(fitted)
        if not fitted:
            raise ToolError(
                "The cut-off file_ops call had no operation that fits the size cap. Nothing was changed. "
                "Run one run_command script with dry_run=false instead."
            )
        operations = fitted
    if _mixes_recursive_delete(operations):
        raise ToolError(
            "Refusing to mix recursive deletes with moves or copies. Nothing was changed. "
            "Merge same-named folders (file collisions go to _quarantine/) instead of pre-deleting, "
            "then delete leftovers in a separate file_ops call."
        )

    top_base: Path | None = _resolve_fs_path(base_dir) if (base_dir or "").strip() else None
    done: list[str] = []
    errors: list[str] = []
    changed_count = 0
    moved_pairs: list[tuple[Path, Path]] = []
    touched_bases: list[Path] = []
    if top_base is not None:
        touched_bases.append(top_base)

    def _fmt(p: Path, anchor: Path | None) -> str:
        if anchor is not None:
            try:
                return p.relative_to(anchor).as_posix()
            except ValueError:
                pass
        return _disp(p)

    # Pre-scan destination paths: if 2+ move/copy ops target the SAME dst (e.g. moving 3 movie folders
    # to dst="Movies"), OR dst ends with '/' or '\', that dst is unmistakably a container directory —
    # never let op #1 rename the first source folder to dst!
    dst_counts: dict[str, int] = {}
    dst_paths: list[Path] = []
    container_dsts: set[str] = set()
    for item in operations:
        if not isinstance(item, dict):
            continue
        rop = str(item.get("op") or item.get("action") or "").strip().lower()
        if rop not in ("move", "mv", "rename", "ren", "copy", "cp"):
            continue
        raw_d = str(item.get("dst") or item.get("dest") or item.get("destination") or item.get("to") or item.get("target") or "").strip()
        if not raw_d:
            continue
        raw_ib = str(item.get("base_dir") or item.get("cwd") or "").strip()
        raw_p = str(item.get("path") or "").strip()
        ib = _resolve_fs_path(raw_ib) if raw_ib else top_base
        ob = _resolve_fs_path(raw_p, ib) if (raw_p and not _is_absolute(raw_d)) else ib
        try:
            dp = _resolve_fs_path(raw_d, ob)
        except Exception:
            continue
        dk = os.path.normcase(str(dp))
        dst_counts[dk] = dst_counts.get(dk, 0) + 1
        dst_paths.append(dp)
        if dst_counts[dk] >= 2 or raw_d.endswith(("/", "\\")):
            container_dsts.add(dk)

    if dry_run:
        plan = _preview_file_ops(operations, top_base, container_dsts)
        if truncated:
            plan += (
                "\n[truncated] This plan is only the complete prefix of a cut-off call. "
                "The incomplete tail was dropped."
            )
        return plan

    operations = _defer_directory_deletes(operations, top_base)
    for idx, item in enumerate(operations, 1):
        if not isinstance(item, dict):
            errors.append(f"#{idx}: expected object")
            continue
        raw_op = str(item.get("op") or item.get("action") or "").strip().lower()
        if raw_op in ("mkdir", "makedirs", "md"):
            op = "mkdir"
        elif raw_op in ("move", "mv", "rename", "ren"):
            op = "move"
        elif raw_op in ("copy", "cp"):
            op = "copy"
        elif raw_op in ("delete", "del", "remove", "rm", "rmdir"):
            op = "delete"
        else:
            errors.append(f"#{idx}: unknown op {raw_op!r} (use mkdir|move|copy|delete)")
            continue

        # Support models passing per-item base folder in `base_dir`/`cwd` OR `path` alongside `src`/`dst`.
        item_base = top_base
        raw_item_base = str(item.get("base_dir") or item.get("cwd") or "").strip()
        if raw_item_base:
            item_base = _resolve_fs_path(raw_item_base)
            touched_bases.append(item_base)

        try:
            if op == "mkdir":
                raw_path = str(item.get("path") or "").strip()
                raw_dst = str(item.get("dst") or item.get("dest") or item.get("target") or "").strip()
                if raw_path and raw_dst and not _is_absolute(raw_dst):
                    anchor = _resolve_fs_path(raw_path, item_base)
                    touched_bases.append(anchor)
                    p = _resolve_fs_path(raw_dst, anchor)
                else:
                    p = _resolve_fs_path(raw_path or raw_dst, item_base)
                existed = p.exists()
                p.mkdir(parents=True, exist_ok=True)
                if not existed:
                    changed_count += 1
                    done.append(f"mkdir {_fmt(p, item_base)}")
                else:
                    done.append(f"mkdir (exists) {_fmt(p, item_base)}")
            elif op == "move":
                raw_s = str(item.get("src") or item.get("source") or item.get("from") or "").strip()
                raw_d = str(item.get("dst") or item.get("dest") or item.get("destination") or item.get("to") or item.get("target") or "").strip()
                raw_p = str(item.get("path") or "").strip()
                op_base = item_base
                if raw_p and (not _is_absolute(raw_s) or not _is_absolute(raw_d)):
                    op_base = _resolve_fs_path(raw_p, item_base)
                    touched_bases.append(op_base)
                src = _resolve_fs_path(raw_s, op_base)
                dst = _resolve_fs_path(raw_d, op_base)
                _guard_non_root(src, "move", (top_base, item_base))
                if not (src.exists() or src.is_symlink()):
                    hint = ""
                    if op_base is None and not _is_absolute(raw_s):
                        hint = " (Pass full absolute paths in src/dst, or pass base_dir='<target folder>'.)"
                    raise FileNotFoundError(f"Source does not exist: {src}{hint}")
                # Support case-only renames on case-insensitive filesystems via a unique temp sibling.
                is_case_only = (
                    src.parent == dst.parent
                    and src.name != dst.name
                    and (
                        os.path.normcase(str(src)) == os.path.normcase(str(dst))
                        or ((dst.exists() or dst.is_symlink()) and _samefile_safe(src, dst))
                    )
                )
                if is_case_only:
                    tmp = src.parent / f".localai_rename_{uuid.uuid4().hex[:8]}_{src.name}"
                    shutil.move(str(src), str(tmp))
                    try:
                        shutil.move(str(tmp), str(dst))
                    except Exception:
                        try:
                            shutil.move(str(tmp), str(src))
                        except Exception:
                            pass
                        raise
                    changed_count += 1
                    moved_pairs.append((src, dst))
                    done.append(f"move {src.name} -> {_fmt(dst, op_base)}")
                    if not touched_bases:
                        touched_bases.append(src.parent)
                    continue
                if src == dst:
                    done.append(f"skip (same path) {_fmt(src, op_base)}")
                    continue
                src_is_dir = src.is_dir() and not src.is_symlink()
                dst_is_container = os.path.normcase(str(dst)) in container_dsts
                dst_is_existing_dir = dst.exists() and dst.is_dir() and not dst.is_symlink()
                # Same leaf name onto an existing directory merges (Reacher -> Series/Reacher).
                # Nesting would create Series/Reacher/Reacher.
                if (
                    src_is_dir
                    and dst_is_existing_dir
                    and os.path.normcase(dst.name) == os.path.normcase(src.name)
                ):
                    if _is_same_or_descendant(src, dst):
                        raise ToolError(
                            f"Cannot move directory '{_fmt(src, op_base)}' into itself or its descendant '{_fmt(dst, op_base)}'."
                        )
                    qroot = _quarantine_dir(top_base or op_base or src.parent, src)
                    notes: list[str] = []
                    _merge_dir_into(src, dst, quarantine=qroot, notes=notes)
                    changed_count += 1
                    moved_pairs.append((src, dst))
                    done.append(f"merge {src.name}/ -> {_fmt(dst, op_base)}/")
                    done.extend(notes[:8])
                    if len(notes) > 8:
                        done.append(f"... (+{len(notes) - 8} more quarantined)")
                    if not touched_bases:
                        touched_bases.append(src.parent)
                    continue
                if src_is_dir:
                    if dst_is_existing_dir or dst_is_container:
                        sub_target = dst / src.name
                        if sub_target == src or ((sub_target.exists() or sub_target.is_symlink()) and _samefile_safe(src, sub_target)):
                            done.append(f"skip (same path) {_fmt(src, op_base)}")
                            continue
                        eff_dst = dst if (item.get("merge") and not (sub_target.exists() or sub_target.is_symlink())) else sub_target
                    else:
                        eff_dst = dst
                    if _is_same_or_descendant(src, dst) or _is_same_or_descendant(src, eff_dst):
                        raise ToolError(f"Cannot move directory '{_fmt(src, op_base)}' into itself or its descendant '{_fmt(eff_dst, op_base)}'.")
                    if not (dst.exists() or dst.is_symlink()) and dst_is_container:
                        dst.mkdir(parents=True, exist_ok=True)
                        dst_is_existing_dir = True
                    if dst_is_existing_dir:
                        sub_target = dst / src.name
                        if item.get("merge") or sub_target.exists() or sub_target.is_symlink():
                            merged_dst = sub_target if (sub_target.exists() or sub_target.is_symlink()) else dst
                            if (merged_dst.exists() or merged_dst.is_symlink()) and not (merged_dst.is_dir() and not merged_dst.is_symlink()):
                                raise FileExistsError(f"Destination already exists: {merged_dst}")
                            qroot = _quarantine_dir(top_base or op_base or src.parent, src)
                            notes: list[str] = []
                            _merge_dir_into(src, merged_dst, quarantine=qroot, notes=notes)
                            changed_count += 1
                            moved_pairs.append((src, merged_dst))
                            done.append(f"merge {src.name}/ -> {_fmt(merged_dst, op_base)}/")
                            done.extend(notes[:8])
                            if len(notes) > 8:
                                done.append(f"... (+{len(notes) - 8} more quarantined)")
                        else:
                            shutil.move(str(src), str(sub_target))
                            changed_count += 1
                            moved_pairs.append((src, sub_target))
                            done.append(f"move {src.name}/ -> {_fmt(sub_target, op_base)}/")
                    else:
                        if dst.exists() or dst.is_symlink():
                            raise FileExistsError(f"Destination already exists: {dst}")
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dst))
                        changed_count += 1
                        moved_pairs.append((src, dst))
                        done.append(f"move {src.name} -> {_fmt(dst, op_base)}")
                else:
                    if not (dst.exists() or dst.is_symlink()) and dst_is_container:
                        dst.mkdir(parents=True, exist_ok=True)
                        dst_is_existing_dir = True
                    if dst_is_existing_dir:
                        target = dst / src.name
                        if target == src or ((target.exists() or target.is_symlink()) and _samefile_safe(src, target)):
                            done.append(f"skip (same path) {_fmt(src, op_base)}")
                            continue
                        if target.exists() or target.is_symlink():
                            raise FileExistsError(f"Destination already exists: {target}")
                        shutil.move(str(src), str(target))
                        changed_count += 1
                        moved_pairs.append((src, target))
                        done.append(f"move {src.name} -> {_fmt(target, op_base)}")
                    else:
                        if dst.exists() or dst.is_symlink():
                            raise FileExistsError(f"Destination already exists: {dst}")
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dst))
                        changed_count += 1
                        moved_pairs.append((src, dst))
                        done.append(f"move {src.name} -> {_fmt(dst, op_base)}")
                if not touched_bases:
                    touched_bases.append(src.parent)
            elif op == "copy":
                raw_s = str(item.get("src") or item.get("source") or item.get("from") or "").strip()
                raw_d = str(item.get("dst") or item.get("dest") or item.get("destination") or item.get("to") or item.get("target") or "").strip()
                raw_p = str(item.get("path") or "").strip()
                op_base = _resolve_fs_path(raw_p, item_base) if (raw_p and (not _is_absolute(raw_s) or not _is_absolute(raw_d))) else item_base
                src = _resolve_fs_path(raw_s, op_base)
                dst = _resolve_fs_path(raw_d, op_base)
                if not (src.exists() or src.is_symlink()):
                    hint = " (Pass full absolute paths or base_dir='<target folder>'.)" if (op_base is None and not _is_absolute(raw_s)) else ""
                    raise FileNotFoundError(f"Source does not exist: {src}{hint}")
                overwrite = item.get("overwrite") is True
                src_is_dir = src.is_dir() and not src.is_symlink()
                dst_is_container = os.path.normcase(str(dst)) in container_dsts
                dst_is_existing_dir = dst.exists() and dst.is_dir() and not dst.is_symlink()
                if src_is_dir:
                    target = (dst / src.name) if (dst_is_existing_dir or dst_is_container) else dst
                    if _is_same_or_descendant(src, dst) or _is_same_or_descendant(src, target):
                        raise ToolError(f"Cannot copy directory '{_fmt(src, op_base)}' into itself or its descendant '{_fmt(target, op_base)}'.")
                    if target.exists() or target.is_symlink():
                        if target.is_dir() and not target.is_symlink():
                            if not overwrite:
                                _preflight_merge_collisions(src, target)
                        else:
                            raise FileExistsError(f"Destination already exists: {target}")
                    if not (dst.exists() or dst.is_symlink()) and dst_is_container:
                        dst.mkdir(parents=True, exist_ok=True)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src, target, dirs_exist_ok=True, symlinks=True)
                    changed_count += 1
                    done.append(f"copy {src.name}/ -> {_fmt(target, op_base)}/")
                else:
                    target = (dst / src.name) if (dst_is_existing_dir or dst_is_container) else dst
                    if target == src or ((target.exists() or target.is_symlink()) and _samefile_safe(src, target)):
                        raise ToolError(f"Cannot copy '{_fmt(src, op_base)}' onto itself.")
                    if (target.exists() or target.is_symlink()) and not overwrite:
                        raise FileExistsError(f"Destination already exists: {target} (pass overwrite=true to replace)")
                    if not (dst.exists() or dst.is_symlink()) and dst_is_container:
                        dst.mkdir(parents=True, exist_ok=True)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if src.is_symlink():
                        if target.exists() or target.is_symlink():
                            target.unlink()
                        os.symlink(os.readlink(src), target)
                    else:
                        shutil.copy2(src, target)
                    changed_count += 1
                    done.append(f"copy {src.name} -> {_fmt(target, op_base)}")
                if not touched_bases:
                    touched_bases.append(src.parent)
            elif op == "delete":
                raw_path = str(item.get("path") or "").strip()
                raw_src = str(item.get("src") or item.get("target") or "").strip()
                if raw_path and raw_src:
                    if _is_absolute(raw_src):
                        raise ToolError("Ambiguous delete arguments: both 'path' and an absolute 'src'/'target' were provided.")
                    p = _resolve_fs_path(raw_src, _resolve_fs_path(raw_path, item_base))
                else:
                    p = _resolve_fs_path(raw_path or raw_src, item_base)
                _guard_non_root(p, "delete", (top_base, item_base))
                if not (p.exists() or p.is_symlink()):
                    done.append(f"skip (already absent) {_fmt(p, item_base)}")
                    continue
                if p.is_symlink():
                    p.unlink()
                elif p.is_dir():
                    if item.get("recursive") is True:
                        shutil.rmtree(p)
                    else:
                        p.rmdir()  # safe: only removes empty directories unless recursive is strictly True
                else:
                    p.unlink()
                changed_count += 1
                done.append(f"delete {_fmt(p, item_base)}")
        except Exception as e:
            errors.append(f"#{idx} ({op}): {e}")

    lines = [f"file_ops: {len(done)} succeeded ({changed_count} changed), {len(errors)} failed (of {len(operations)})."]
    for d in done[:15]:
        lines.append(f"  ok: {d}")
    if len(done) > 15:
        lines.append(f"  ... (+{len(done) - 15} more ok)")
    for er in errors[:20]:
        lines.append(f"  ERR: {er}")
    if errors and not done:
        raise ToolError("\n".join(lines))
    if changed_count > 0 and not errors and touched_bases:
        summary_dir = top_base if top_base is not None else touched_bases[0]
        dst_top_names: set[str] = set()
        for dp in dst_paths:
            try:
                rel_p = dp.relative_to(summary_dir)
                if rel_p.parts:
                    dst_top_names.add(rel_p.parts[0].lower())
            except ValueError:
                pass
        layout = _compact_post_layout(summary_dir, touched_top=dst_top_names)
        if layout:
            lines.append(layout)
        for chk in _audit_file_ops_layout(summary_dir, dst_top_names, moved_pairs=moved_pairs):
            lines.append(chk)
    if truncated:
        dropped = f" {trimmed_ops} later complete ops were over the size cap and were not run." if trimmed_ops else ""
        lines.append(
            f"[truncated] Applied {len(done)} complete operations from a cut-off file_ops call. "
            f"The incomplete tail was not run, and completed ops were not rolled back.{dropped}"
        )
        if done:
            lines.append("Succeeded: " + "; ".join(done[:40]))
        lines.append(
            "Send only the remaining operations, or switch to "
            "one run_command(cwd=..., language='python', script=..., dry_run=false). Do not resend succeeded ops."
        )
    return "\n".join(lines)


def _cmd_env() -> dict[str, str]:
    """Ensure the harness's own Python (and Node if present) sit at the FRONT of PATH (ahead of
    Windows Store WindowsApps stubs) and UTF-8 I/O is enabled."""
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    path_key = next((k for k in env if k.lower() == "path"), "PATH")
    cur_parts = [p for p in env.get(path_key, "").split(os.pathsep) if p]
    front: list[str] = []
    py_dir = os.path.dirname(sys.executable)
    if py_dir:
        front.append(py_dir)
    if os.name == "nt":
        for extra in (r"C:\Program Files\nodejs",):
            if os.path.isdir(extra):
                front.append(extra)
    seen = {p.lower() for p in front}
    merged = front + [p for p in cur_parts if p.lower() not in seen]
    env[path_key] = os.pathsep.join(merged)
    return env


_PY_CMD_PREFIX = (
    r'^\s*(?:cd\s+(?:/[dD]\s+)?(?P<cd>"[^"]+"|[^\s&;]+)\s*&&\s*)?'
    r'(?P<interp>"[^"]*python[^"]*"|[^\s"]*python(?:\d+(?:\.\d+)?)?(?:\.exe)?|py(?:\.exe)?)\s+'
)
_PY_INLINE_HEAD_RE = re.compile(_PY_CMD_PREFIX + r'-c\s+(?P<q>["\'])', re.S | re.I)
_PY_HEREDOC_RE = re.compile(
    _PY_CMD_PREFIX + r'-\s*<<-?\s*["\']?(?P<tag>[A-Za-z_]\w*)["\']?\s*\r?\n(?P<code>.*?)\r?\n(?P=tag)\s*$',
    re.S | re.I,
)
_BARE_PYTHON_RE = re.compile(r'^(?:python(?:\d+(?:\.\d+)?)?|py)(?:\.exe)?$', re.I)
_WIN_PYTHON3_RE = re.compile(r'(?i)(^|[;&|]\s*)python3(?=\s)')


def _resolve_unwrap_cd(cd_raw: str) -> Path | None:
    cd_s = (cd_raw or "").strip().strip('"').strip("'")
    if not cd_s:
        return None
    cand = Path(_expand_host_path(cd_s))
    if not _is_absolute(cd_s) and not cand.is_absolute():
        cand = (ROOT / cand).resolve()
    else:
        cand = cand.resolve()
    if not cand.is_dir():
        raise ToolError(f"Directory does not exist for cd target: {cd_s}")
    return cand


def _resolve_unwrap_interp(raw_interp: str) -> str:
    cleaned = (raw_interp or "").strip().strip('"').strip("'")
    if _BARE_PYTHON_RE.match(cleaned):
        return sys.executable
    return cleaned


def _unwrap_python_command(command: str) -> tuple[list[str], Path | None] | None:
    """Unwrap `python/python3 -c ...` or `python/python3 - <<'EOF' ... EOF` directly to
    [interp, '-c', code] so cmd.exe quoting/newlines and WindowsApps stubs never break it.
    Preserves explicit interpreter paths, validates cd targets, and leaves chained commands to the shell."""
    cmd = command or ""
    m = _PY_HEREDOC_RE.match(cmd)
    if m:
        cd_dir = _resolve_unwrap_cd(m.group("cd") or "")
        interp = _resolve_unwrap_interp(m.group("interp"))
        return [interp, "-c", m.group("code")], cd_dir

    mh = _PY_INLINE_HEAD_RE.match(cmd)
    if not mh:
        return None
    q = mh.group("q")
    i = mh.end()
    n = len(cmd)
    end_idx = -1
    while i < n:
        ch = cmd[i]
        if q == '"' and ch == "\\" and i + 1 < n and cmd[i + 1] in ('"', "\\"):
            i += 2
            continue
        if ch == q:
            end_idx = i
            break
        i += 1
    if end_idx < 0:
        return None
    rest = cmd[end_idx + 1:].strip()
    if rest and rest != "2>&1":
        # Chained/piped command (&&, ||, ;, |, redirection, or extra args): fall back to native shell.
        return None
    code = cmd[mh.end():end_idx]
    if q == '"' and '\\"' in code:
        code = code.replace('\\"', '"')
    cd_dir = _resolve_unwrap_cd(mh.group("cd") or "")
    interp = _resolve_unwrap_interp(mh.group("interp"))
    return [interp, "-c", code], cd_dir


def _resolve_run_cwd(cwd: str) -> Path:
    raw = (cwd or "").strip().strip('"').strip("'")
    if not raw:
        return ROOT
    cand = Path(_expand_host_path(raw))
    if not _is_absolute(raw) and not cand.is_absolute():
        cand = (ROOT / cand).resolve()
    else:
        try:
            cand = cand.resolve()
        except OSError:
            cand = Path(_expand_host_path(raw))
    if not cand.is_dir():
        raise ToolError(f"cwd is not a directory: {raw}")
    return cand


_PY_DRY_PATCH = """
import shutil
from pathlib import Path as _DryPath

def _dry_log(action, *args):
    print("DRY_RUN", action + ":", *args)

def _dry_move(src, dst, *a, **k):
    _dry_log("move", src, "->", dst)
    return dst

shutil.move = _dry_move
shutil.copy = lambda src, dst, *a, **k: (_dry_log("copy", src, "->", dst) or dst)
shutil.copy2 = shutil.copy
shutil.copytree = lambda src, dst, *a, **k: (_dry_log("copytree", src, "->", dst) or dst)
shutil.rmtree = lambda path, *a, **k: _dry_log("rmtree", path)
os.remove = lambda path, *a, **k: _dry_log("remove", path)
os.unlink = os.remove
os.rename = lambda src, dst, *a, **k: _dry_log("rename", src, "->", dst)
os.renames = os.rename
os.replace = lambda src, dst, *a, **k: _dry_log("rename", src, "->", dst)
os.makedirs = lambda path, *a, **k: _dry_log("makedirs", path)

def _dry_mkdir(self, *a, **k):
    _dry_log("mkdir", self)

def _dry_rename(self, target):
    _dry_log("rename", self, "->", target)
    return self

_DryPath.mkdir = _dry_mkdir
_DryPath.rename = _dry_rename
_DryPath.replace = _dry_rename
_DryPath.unlink = lambda self, *a, **k: _dry_log("unlink", self)
_DryPath.rmdir = lambda self: _dry_log("rmdir", self)
"""

_PS_DRY_PATCH = """
if ($DRY_RUN) {
  function Move-Item { param($Path, $Destination, $LiteralPath) Write-Output "DRY_RUN move: $Path $LiteralPath -> $Destination" }
  function Copy-Item { param($Path, $Destination, $LiteralPath) Write-Output "DRY_RUN copy: $Path $LiteralPath -> $Destination" }
  function Remove-Item { param($Path, $LiteralPath, $Recurse) Write-Output "DRY_RUN remove: $Path $LiteralPath" }
  function Rename-Item { param($Path, $NewName, $LiteralPath) Write-Output "DRY_RUN rename: $Path $LiteralPath -> $NewName" }
  function New-Item { param($Path, $ItemType, $Name) Write-Output "DRY_RUN new: $Path $Name" }
}
"""


# A walk plus any hash call is not "reads every byte": a dedupe script must walk, then sample
# the few files that share an exact size. Only an unbounded read (.read() / read_bytes) is a full scan.
_UNBOUNDED_READ_RE = re.compile(
    r"(?is)\.read_bytes\s*\(|\.read\s*\(\s*(?:-1\s*)?\)"
)
_TREE_WALK_RE = re.compile(r"(?i)\bos\s*\.\s*walk\b|\.rglob\s*\(|os\s*\.\s*scandir\s*\(")


_SCRIPT_WRITE_RE = re.compile(
    r"(?i)(\bshutil\s*\.\s*(?:move|copy2?|copytree|rmtree)\b|"
    r"\bos\s*\.\s*(?:rename|replace|remove|unlink|rmdir|removedirs|mkdir|makedirs)\b|"
    r"\.(?:write_text|write_bytes|unlink|rename|rmdir|mkdir)\s*\(|"
    r"\bopen\s*\([^)]*,\s*['\"][wax+]|"
    r"\b(?:Remove-Item|Move-Item|Copy-Item|Rename-Item|New-Item)\b)"
)


def _rejects_byte_scan(script: str) -> bool:
    """True only when a tree walk slurps whole files. A sized .read(n) sample is allowed.
    A script that copies, moves, or writes may read file contents to resolve collisions."""
    text = script or ""
    if _SCRIPT_WRITE_RE.search(text):
        return False
    return bool(_TREE_WALK_RE.search(text) and _UNBOUNDED_READ_RE.search(text))


@_register_tool(SHELL)
def run_command(
    command: str = "",
    timeout_seconds: int = 30,
    cwd: str = "",
    script: str = "",
    language: str = "",
    dry_run: bool = False,
) -> str:
    """Run a shell command, or a python/powershell script with cwd on any local folder (not only the workspace). For a large tree pass language='python', script=<body>, cwd='D:\\\\Videos\\\\Movies', dry_run=false, timeout_seconds=120 — that one call does the work. dry_run=true only previews (LOCALAI_DRY_RUN=1 blocks moves, copies, and deletes). Prefer one script over a giant file_ops list. timeout_seconds: 1-300."""
    if not (command or "").strip() and not (script or "").strip():
        raise ToolError("Pass command (a shell command) or script (a python/powershell body).")
    if (command or "").strip() and (script or "").strip():
        raise ToolError("Pass either command or script, not both.")
    if dry_run and not (script or "").strip():
        raise ToolError("dry_run applies to script= (python or powershell), not a raw shell command.")
    timeout = max(1, min(int(timeout_seconds or 30), 300))
    warn = _unix_flag_warning(command) if os.name == "nt" and (command or "").strip() else ""
    if (os.name == "nt" and (command or "").strip() and "<<" in command
            and _unwrap_python_command(command) is None):
        raise ToolError(
            "cmd.exe cannot run bash heredocs (<<). Put the code in a file with write_file/edit_file, "
            "or pass run_command(language='python', script=...)."
        )
    env = _cmd_env()
    env["LOCALAI_DRY_RUN"] = "1" if dry_run else "0"
    tmp_script: str | None = None
    popen_cmd: object = command
    popen_cwd: Path = _resolve_run_cwd(cwd) if (cwd or "").strip() else ROOT
    use_shell = True

    if (script or "").strip():
        lang = (language or "python").strip().lower()
        if lang in ("py", "python", "python3"):
            lang = "python"
        elif lang in ("ps", "ps1", "powershell", "pwsh"):
            lang = "powershell"
        else:
            raise ToolError("language must be 'python' or 'powershell'.")
        if _rejects_byte_scan(script):
            raise ToolError(
                "This script reads whole files while walking the tree (.read() with no size, or read_bytes) "
                "and was not started. Same size is only a candidate, not a duplicate. "
                "Call find_duplicates(path=...) for a measured list, or hash only the files that share "
                "an exact size, in chunks. Do not delete a file because its size matches another."
            )
        if lang == "python":
            body = "import os\nDRY_RUN = os.environ.get('LOCALAI_DRY_RUN', '0') == '1'\n"
            if dry_run:
                body += _PY_DRY_PATCH
            body += "\n" + script
            fd, tmp_script = tempfile.mkstemp(prefix="localai_", suffix=".py")
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as tf:
                tf.write(body)
            popen_cmd = [sys.executable, tmp_script]
        else:
            body = "$DRY_RUN = $env:LOCALAI_DRY_RUN -eq '1'\n"
            if dry_run:
                body += _PS_DRY_PATCH
            body += "\n" + script.replace("\r\n", "\n")
            fd, tmp_script = tempfile.mkstemp(prefix="localai_", suffix=".ps1")
            with os.fdopen(fd, "w", encoding="utf-8-sig", newline="\n") as tf:
                tf.write(body)
            ps = shutil.which("powershell") or shutil.which("pwsh") or "powershell.exe"
            popen_cmd = [ps, "-NoProfile", "-NonInteractive", "-File", tmp_script]
        use_shell = False
        unwrapped = None
    else:
        unwrapped = _unwrap_python_command(command)
    if unwrapped is not None:
        argv, maybe_cwd = unwrapped
        if maybe_cwd is not None:
            popen_cwd = maybe_cwd
        if argv and not os.path.isabs(argv[0]) and ("/" in argv[0] or "\\" in argv[0]):
            cand_interp = popen_cwd / argv[0]
            if cand_interp.exists():
                argv = [str(cand_interp), *argv[1:]]
        popen_cmd = argv
        use_shell = False
    elif os.name == "nt" and not (script or "").strip():
        py3_path = shutil.which("python3", path=env.get("PATH") or env.get("Path") or "") or ""
        needs_py3_rewrite = (not py3_path) or ("windowsapps" in py3_path.lower())
        if "\n" in (command or ""):
            cmd_fixed = _WIN_PYTHON3_RE.sub(r'\1python', command) if needs_py3_rewrite else command
            fd, tmp_script = tempfile.mkstemp(prefix="localai_", suffix=".cmd")
            with os.fdopen(fd, "w", encoding="utf-8") as tf:
                tf.write("@echo off\r\n" + cmd_fixed.replace("\r\n", "\n").replace("\n", "\r\n") + "\r\n")
            popen_cmd = ["cmd.exe", "/d", "/c", tmp_script]
            use_shell = False
        elif needs_py3_rewrite and _WIN_PYTHON3_RE.search(command or ""):
            popen_cmd = _WIN_PYTHON3_RE.sub(r'\1python', command)

    # pc3w: subprocess.run(timeout=) only kills the shell; a child that keeps the pipes open (a GUI app from
    # `dotnet run`, a dev server) blocked the tool for 340 s in iter_pc3v. Kill the whole tree on timeout.
    # stdin=DEVNULL prevents child processes from inheriting the bridge NDJSON stdin pipe and hanging forever!
    popen_kwargs: dict = dict(
        shell=use_shell,
        cwd=popen_cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(popen_cmd, **popen_kwargs)
    try:
        try:
            so, se = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            so, se = "", ""
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                try:
                    so, se = proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    for h in (proc.stdout, proc.stderr):
                        try:
                            h.close()
                        except Exception:
                            pass
            else:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    so, se = proc.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        so, se = proc.communicate(timeout=2)
                    except subprocess.TimeoutExpired:
                        for h in (proc.stdout, proc.stderr):
                            try:
                                h.close()
                            except Exception:
                                pass
            tail = ((so or "") + (se or "")).strip()[-1500:]
            raise ToolError(f"Command timed out after {timeout}s and was stopped (with any programs it started). "
                            "A command that starts a long-running program (an app window, a server) never finishes here; "
                            "build or test instead, or raise timeout_seconds (max 300)." + (f"\nLast output:\n{tail}" if tail else ""))
    finally:
        if tmp_script:
            try:
                os.unlink(tmp_script)
            except OSError:
                pass
    r = subprocess.CompletedProcess(command, proc.returncode, so, se)
    out = (r.stdout + r.stderr)
    if len(out) > MAX_OUT:
        out = "[...earlier output dropped...]\n" + out[-MAX_OUT:]
    note = ""
    if dry_run and r.returncode == 0:
        note = ("\n[harness] Nothing was changed. Apply now with the same script and dry_run=false. "
                "Do not dry_run again.")
    elif r.returncode != 0 and re.search(r"WinError 145|directory is not empty", out or "", re.I):
        note = (
            "\n[harness] rmdir failed because that folder still has files. "
            "You moved files into it and then tried to remove it. "
            "Remove only the inner directory that is now empty. "
            "Finish what remains in one script; do not repeat this one."
        )
    return f"{out.strip() or '(no output)'}\n[exit code {r.returncode}]" + warn + note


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


@_read_tool(READ_ONLY_WEB)
def web_search(query: str, num_results: int = 5, objective: str = "") -> str:
    """Search the live web via Exa for current public facts (releases, news, prices, weather, people). num_results: 1-10."""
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


@_read_tool(READ_ONLY_WEB)
def web_fetch(url: str, max_chars: int = 6000) -> str:
    """Fetch clean text for a public http(s) URL via Exa when search snippets are thin."""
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
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"(timed out after {timeout}s)"
    except OSError as e:
        return f"(unavailable: {e})"
    out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    return out.strip() or "(no output)"


@_read_tool(READ_ONLY)
def system_info(aspect: str = "overview") -> str:
    """Read-only redacted Windows host snapshot. aspect: overview|network|cpu|memory|storage|processes."""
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
    warm_index()
    mcp.run()  # stdio transport
