#!/usr/bin/env python3
"""workbench: an MCP server that makes small local models efficient, honest tool users.

What it fixes for any task that touches files or a shell:
  * Malformed multi-line tool calls  -> edit by line numbers; no need to copy code into JSON.
  * Lost or wrong indentation        -> edit repairs indentation only when the model clearly lost it.
  * Repeating an edit that landed    -> edit answers "already_applied" instead of "not found".
  * Line endings and encodings       -> files round-trip byte for byte (CRLF/LF, UTF-8/BOM/cp1252).
  * search + read chains             -> symbol(name) returns a definition's body and its callers in one call.
  * Invented timings                 -> bench returns MEASURED median/spread/CPU/peak memory.
  * Wrong shell, path style, busy    -> the server picks the shell, normalises paths, returns success|failed|running.
  * Repeating a failed call          -> the loop guard refuses an identical failed call when nothing changed.
  * Noisy compiler output            -> build() / run() return parsed errors: diagnostics=[{file,line,code,msg}].
  * Guessing if a model fits         -> gpu(model_gb=..) reports MEASURED free VRAM and fits true/false.
  * Interrupted big downloads        -> download() resumes with HTTP Range, shows progress, checks disk space.
  * Header change blast radius       -> includes(path) shows what a file includes and who includes it.
  * Lost context / invented reports  -> recap() ledger and check() proof of produced files.
  * No long-term memory              -> memory(): markdown files under /memories, saved to disk, same commands as
                                        Anthropic's memory tool (view, create, str_replace, insert, delete, rename).
  * Context inflation                -> large output stays on disk behind "job:N" handles; recap() keeps task state
                                        outside the chat, so dropped messages lose little; digest() reads big files in a
                                        separate helper-model context.

Run:   python workbench_mcp.py      (stdio)
Env:   WORKBENCH_ROOTS   allowed folders (os.pathsep separated); the first is the default workspace
       WORKBENCH_VERIFY  command that proves a change works, e.g. "cmake --build build --config Debug"
       WORKBENCH_TOOLS   lean (default) | all | comma list | "lean+test,includes".
                         lean = read search symbol edit write run wait bench check recap memory build gpu download web_search web_fetch;
                         all adds test includes orient ls run_many read_log
       HF_TOKEN          optional Hugging Face token used by download for gated models
       EXA_API_KEY       optional Exa API key; when set, web_search/web_fetch send x-api-key
                         (keyless hosted MCP at https://mcp.exa.ai/mcp still works without it)
       WORKBENCH_SHELL   cmd | powershell | bash (default: cmd on Windows, bash elsewhere)
       WORKBENCH_RG      path to ripgrep, or "off"
       WORKBENCH_WAIT_S  seconds a call waits before answering "running" (default 45; keep below the client timeout)
       WORKBENCH_LLM_URL helper model for digest, e.g. http://localhost:1234/v1 (LM Studio server). Unset = no digest tool
       WORKBENCH_LLM_MODEL  model id for digest (default: whatever that server has loaded)
       WORKBENCH_MEMORY_FILE  where memory is saved (default ~/.workbench/memory.json)
       WORKBENCH_MEMORY_MAX / WORKBENCH_MEMORY_FILE_MAX  memory size caps in characters (default 200000 / 20000)
Needs: Python 3.10+, pip install mcp (SDK 1.x or 2.x). Optional: ripgrep (fast search), psutil (bench memory on Windows).
"""
import collections
import difflib
import fnmatch
import functools
import glob as globmod
import hashlib
import itertools
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

try:  # mcp SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server
except ImportError:  # mcp SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server

RULES = (
    "Method: find code with symbol(name) or search; diagnose (the cause must explain every part of the symptom); "
    "edit by line numbers from read; then run the verify command the edit result names. "
    "Batch independent reads: read(paths=[a, b]). Change something before retrying a failed call. "
    "Report only facts that appear in tool results; timings come only from bench. "
    "If a task spans multiple edits or you are resuming earlier work, use memory or recap(). "
    "Build with build() (parsed errors); call gpu(model_gb=...) before loading a model; download() resumes if interrupted."
)
try:
    mcp = _Server("workbench", instructions=RULES)
except TypeError:
    mcp = _Server("workbench")

IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"
VERIFY = os.environ.get("WORKBENCH_VERIFY", "").strip()
WAIT_S = int(os.environ.get("WORKBENCH_WAIT_S", "12"))
MAX_OUT = 2500  # characters per result
IDLE_RESET_S = int(os.environ.get("WORKBENCH_IDLE_RESET_S", "600"))
LLM_URL = os.environ.get("WORKBENCH_LLM_URL", "").strip().rstrip("/")
LLM_MODEL = os.environ.get("WORKBENCH_LLM_MODEL", "").strip()
DOC_ORDER = ["AGENTS.md", "CONTRIBUTING.md", "README.md"]
VENDOR_DIRS = ["vcpkg", "vcpkg_installed", "node_modules", "third_party", "thirdparty", "vendor", "llama.cpp", "models"]
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "vcpkg_installed", ".idea", ".vs", "target", "dist", "llama.cpp", "models"}
MARKERS = {"CMakeLists.txt": "C/C++ (CMake)", "package.json": "Node", "pyproject.toml": "Python", "requirements.txt": "Python",
           "setup.py": "Python", "Cargo.toml": "Rust", "go.mod": "Go", "pom.xml": "Java (Maven)", "build.gradle": "Java (Gradle)",
           "Makefile": "Make", "Dockerfile": "Docker", "vcpkg.json": "vcpkg manifest", "CMakePresets.json": "CMake presets"}
PROBE = ["git", "python", "py", "node", "npm", "pip", "cmake", "ctest", "cargo", "dotnet", "java", "go", "make",
         "msbuild", "docker", "bash", "pwsh", "powershell", "rg"]
CMD_PREFIXES = ("cmake", "ctest", "cpack", "npm", "pnpm", "yarn", "cargo", "make", "msbuild", "dotnet", "pytest", "python",
                "pip", "go ", "gradle", "mvn", "docker", "git ", ".\\", "./")
PY_EXT = {".py", ".pyi", ".pyw"}
NOT_CODE_EXT = {".md", ".txt", ".rst", ".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".lock", ".log", ".csv",
                ".html", ".xml", ".svg"}
LOG_DIR = Path(tempfile.gettempdir()) / "workbench_logs"
LOG_DIR.mkdir(exist_ok=True)
SESSION_LOG = LOG_DIR / f"session_{int(time.time())}.jsonl"  # one JSON line per call, for tuning


def _msvc_env() -> dict[str, str]:
    """Load MSVC BuildTools (cl.exe, link.exe, Windows SDK INCLUDE/LIB) on Windows if not already in PATH."""
    base = {**os.environ, "NO_COLOR": "1", "CMAKE_COLOR_DIAGNOSTICS": "OFF", "PYTHONIOENCODING": "utf-8",
            "GIT_PAGER": "cat", "PAGER": "cat"}
    if not IS_WIN or shutil.which("cl", path=base.get("PATH")):
        return base
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    vcvars = next((p for p in candidates if p.is_file()), None)
    if not vcvars:
        return base
    try:
        r = subprocess.run(f'call "{vcvars}" >nul && set', shell=True, capture_output=True, text=True, timeout=15)
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                if "=" in line and not line.startswith("="):
                    k, v = line.split("=", 1)
                    base[k] = v
    except (OSError, subprocess.SubprocessError):
        pass
    return base


CHILD_ENV = _msvc_env()
POPEN_KW: dict = {} if IS_WIN else {"start_new_session": True}  # own process group, so a kill reaches every child

STATE = {"start": time.time(), "root": None, "gen": 0, "oriented": False}
JOBS: dict[int, dict] = {}
LEDGER: list[dict] = []
TASK: dict = {"goal": "", "changed": {}, "verify": None, "last_run": None, "failures": []}
CTXT = {"last": 0.0, "fresh": True}
MEMORY: dict[str, str] = {}  # "/memories/<name>.md" -> markdown; mirrored to MEM_DISK so it survives a server restart
MEM_DISK = Path(os.environ.get("WORKBENCH_MEMORY_FILE", "").strip() or (Path.home() / ".workbench" / "memory.json"))
AUTO_FILE = "/memories/auto.md"


def mem_save() -> None:
    try:
        MEM_DISK.parent.mkdir(parents=True, exist_ok=True)
        tmp = MEM_DISK.with_suffix(".tmp")
        tmp.write_text(json.dumps(MEMORY, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, MEM_DISK)
    except OSError:
        pass


try:
    _saved = json.loads(MEM_DISK.read_text(encoding="utf-8"))
    if isinstance(_saved, dict):
        MEMORY.update({k: v for k, v in _saved.items() if isinstance(k, str) and isinstance(v, str)})
except (OSError, ValueError):
    pass
MEM_FILE_MAX = int(os.environ.get("WORKBENCH_MEMORY_FILE_MAX", "20000"))
MEM_TOTAL_MAX = int(os.environ.get("WORKBENCH_MEMORY_MAX", "200000"))
NOTES_FILE = "/memories/notes.md"
LAST: dict[str, dict] = {}
READ_CACHE: dict[str, tuple] = {}
TOOLS: dict = {}
ENABLED: set[str] = set()
_job_ids = itertools.count(1)


# ---------- small helpers ----------
def J(d: dict) -> str:
    return json.dumps(d, separators=(",", ":"), ensure_ascii=False)


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def norm(p: str) -> str:
    p = p.strip().strip('"').strip("'").replace("\\\\", "\\")
    if IS_WIN:
        if p == "/tmp" or p.startswith("/tmp/"):
            tmp = tempfile.gettempdir().replace("\\", "/")
            p = tmp if p == "/tmp" else f"{tmp}/{p[5:]}"
        else:
            m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", p) or re.match(r"^/([a-zA-Z])/(.*)$", p)
            if m:
                p = f"{m.group(1).upper()}:/{m.group(2)}"
    return p


def as_list(v) -> list[str]:
    """Small models send a string, a JSON list in a string, or a list. Accept all three."""
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            try:
                got = json.loads(s)
                if isinstance(got, list):
                    return [str(x) for x in got]
            except ValueError:
                pass
        return [s]
    return [str(x) for x in v]


class ToolError(Exception):
    def __init__(self, msg: str, hint: str = ""):
        super().__init__(msg)
        self.hint = hint


def allowed_roots() -> list[Path]:
    roots = [Path(norm(r)).resolve() for r in os.environ.get("WORKBENCH_ROOTS", "").split(os.pathsep) if r.strip()]
    if STATE["root"]:
        roots.append(STATE["root"])
    return roots


def inside(p: Path, roots: list[Path]) -> bool:
    return any(p == r or r in p.parents for r in roots)


def suggest(p: Path) -> list[str]:
    try:
        names = os.listdir(p.parent)
    except OSError:
        return []
    return difflib.get_close_matches(p.name, names, n=3, cutoff=0.5)


def root() -> Path:
    if not STATE["root"]:
        raise ToolError("No workspace set.", "Set WORKBENCH_ROOTS in the MCP config, or call orient(root) with the project folder.")
    return STATE["root"]


def resolve(path: str, must_exist: bool = True) -> Path:
    if not allowed_roots():
        raise ToolError("No workspace set.", "Set WORKBENCH_ROOTS in the MCP config, or call orient(root) with the project folder.")
    p = Path(norm(path or ".")).expanduser()
    if not p.is_absolute():
        p = (STATE["root"] or Path.cwd()) / p
    p = p.resolve()
    if not inside(p, allowed_roots()):
        raise ToolError(f"Outside the workspace: {p}", f"Allowed: {[str(r) for r in allowed_roots()]}")
    if must_exist and not p.exists():
        s = suggest(p)
        raise ToolError(f"Not found: {rel(p)}", f"Did you mean: {s}" if s else "search(glob=\"*name*\") to find it.")
    return p


def rel(p) -> str:
    try:
        r = os.path.relpath(p, STATE["root"]) if STATE["root"] else str(p)
    except ValueError:
        r = str(p)
    return r.replace("\\", "/")


# ---------- text files that round-trip byte for byte ----------
class Doc:
    """A text file as lines plus each line's own ending. Saving writes back the original bytes for untouched lines."""
    __slots__ = ("path", "lines", "eols", "enc", "bom", "nl")

    def __init__(self, path: Path):
        data = path.read_bytes()
        if b"\0" in data[:8000]:
            raise ToolError(f"Binary file: {rel(path)}", "Only text files can be read or edited.")
        self.path, self.bom = path, data.startswith(b"\xef\xbb\xbf")
        if self.bom:
            data = data[3:]
        text, self.enc = "", "latin-1"
        for enc in ("utf-8", "cp1252", "latin-1"):  # latin-1 always decodes, so the loop always ends with text
            try:
                text, self.enc = data.decode(enc), enc
                break
            except UnicodeDecodeError:
                continue
        parts = text.split("\n")
        self.lines, self.eols = [], []
        for i, part in enumerate(parts):
            if i < len(parts) - 1 and part.endswith("\r"):
                self.lines.append(part[:-1])
                self.eols.append("\r\n")
            else:
                self.lines.append(part)
                self.eols.append("" if i == len(parts) - 1 else "\n")
        crlf = self.eols.count("\r\n")
        self.nl = "\r\n" if crlf > len(self.eols) - 1 - crlf else "\n"

    @property
    def real(self) -> int:
        """Line count as an editor shows it (a trailing newline does not start a new line)."""
        return len(self.lines) - (1 if self.lines[-1] == "" else 0)

    def splice(self, a: int, b: int, new: list[str]) -> None:
        self.lines[a:b] = new
        self.eols[a:b] = [self.nl] * len(new)
        if not self.lines:
            self.lines, self.eols = [""], [""]
        for i in range(len(self.eols) - 1):
            if not self.eols[i]:
                self.eols[i] = self.nl
        self.eols[-1] = ""

    def save(self) -> None:
        try:
            data = "".join(l + e for l, e in zip(self.lines, self.eols)).encode(self.enc)
        except UnicodeEncodeError as e:
            raise ToolError(f"The new text has characters that {self.enc} cannot store: {e.object[e.start:e.end]!r}",
                            "Use plain ASCII for this file.")
        self.path.write_bytes((b"\xef\xbb\xbf" if self.bom else b"") + data)


def numbered(lines: list[str], a: int, b: int) -> str:
    return "\n".join(f"{i + 1}| {clip(lines[i], 500)}" for i in range(max(0, a), min(b, len(lines))))


# ---------- edit helpers ----------
NUM_PREFIX = re.compile(r"^\s*\d+\| ?")


def strip_numbers(s: str) -> str:
    """Remove the 'N| ' prefixes a model copied from read output. Only when every non-blank line has one."""
    ls = s.split("\n")
    if any(l.strip() for l in ls) and all(NUM_PREFIX.match(l) for l in ls if l.strip()):
        return "\n".join(NUM_PREFIX.sub("", l, count=1) for l in ls)
    return s


def indent_of(l: str) -> str:
    return l[: len(l) - len(l.lstrip())]


def indent_unit(lines: list[str]) -> str:
    if any(l.startswith("\t") for l in lines[:2000]):
        return "\t"
    steps, prev = collections.Counter(), 0
    for l in lines[:2000]:
        if l.strip():
            n = len(l) - len(l.lstrip(" "))
            if n > prev:
                steps[n - prev] += 1
            prev = n
    return " " * (steps.most_common(1)[0][0] if steps else 4)


def find_block(lines: list[str], want: list[str]) -> list[int]:
    """Start indexes where `want` (stripped lines) matches the file ignoring indentation."""
    n, first, hits = len(want), want[0], []
    for i in range(len(lines) - n + 1):
        if lines[i].strip() == first and all(lines[i + k].strip() == want[k] for k in range(1, n)):
            hits.append(i)
    return hits


def place(new: list[str], old: list[str], before: list[str], after: list[str], unit: str) -> list[str]:
    """Keep the model's indentation when it fits the code around it; rebuild it only when it was clearly lost."""
    keep = [l if l.strip() else "" for l in new]
    body = [l for l in new if l.strip()]
    if not body:
        return keep
    base = indent_of(body[0])
    around = {indent_of(l) for l in before[-3:] + old + after[:3] if l.strip()}
    old_ind: dict[str, str] = {}
    for l in old:
        if l.strip():
            old_ind.setdefault(l.strip(), indent_of(l))
    flattened = len({indent_of(l) for l in body}) == 1 and any(old_ind.get(l.strip(), base) != base for l in body)
    if (not around or base in around) and not flattened:
        return keep
    first_old = next((l for l in old if l.strip()), None)
    if first_old is not None:
        ref = indent_of(first_old)
    else:
        prev = next((l for l in reversed(before) if l.strip()), "")
        ref = indent_of(prev) + (unit if prev.rstrip().endswith(("{", ":", "(", "[")) else "")
    same_shape = len(new) == len(old)
    in_new = collections.Counter(l.strip() for l in new)
    in_old = collections.Counter(l.strip() for l in old)
    out, prev = [], None
    for k, l in enumerate(new):
        s = l.strip()
        if not s:
            out.append("")
            continue
        ind = old_ind.get(s) if in_new[s] == 1 and in_old[s] == 1 else None  # repeated lines like "}" are ambiguous
        if ind is None and same_shape and old[k].strip():
            ind = indent_of(old[k])  # a changed line keeps the indentation of the line it replaces
        if ind is None and prev is not None and not flattened:
            ind = ref + (indent_of(l)[len(base):] if l.startswith(base) else "")
        if ind is None and prev is not None:
            ind = indent_of(prev) + (unit if prev.rstrip().endswith(("{", ":", "(", "[")) else "")
            if s.startswith(("}", ")", "]")) and ind.endswith(unit):
                ind = ind[: -len(unit)]
        if ind is None:
            ind = ref
        out.append(ind + s)
        prev = ind + s
    return out


# ---------- symbol helpers ----------
DEF_MODS = (r"(?:(?:export|default|public|private|protected|internal|static|async|inline|virtual|override|abstract|final|open|"
            r"suspend|unsafe|extern|const|pub(?:\([\w:]+\))?)\s+)*")
DEF_KW = (r"(?:def|class|function\*?|func|fn|fun|struct|interface|enum|trait|impl|type|record|module|sub|union|namespace|"
          r"object|protocol)")
CTRL = re.compile(r"^(?:return|if|else|while|for|foreach|switch|case|catch|new|throw|delete|await|yield|do|using|lock|"
                  r"sizeof|co_return|co_await|assert|elif|with)\b")
STR_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`')


def code_only(line: str) -> str:
    t = STR_RE.sub('""', line)
    k = t.find("//")
    return t[:k] if k >= 0 else t


def def_patterns(short: str):
    e = re.escape(short)
    return (re.compile(rf"^{DEF_MODS}{DEF_KW}\s+{e}\b|^func\s*\([^)]*\)\s*{e}\b"),
            re.compile(rf"^{DEF_MODS}(?:const|let|var|val)\s+{e}\s*[:=]"),
            re.compile(rf"\b{e}\s*\("))


def call_shaped(s: str, call_re) -> bool:
    """A line like `int Foo::bar(int x)` or `void bar(` rather than `x = bar(` or `obj.bar(`."""
    if not s or s.startswith(("//", "#", "*", "/*", "--")) or CTRL.match(s):
        return False
    m = call_re.search(s)
    if not m:
        return False
    pre = s[: m.start()].rstrip()
    return not (re.search(r"[=(,!&|?]|\breturn\b", pre) or pre.endswith((".", "->", "?.")))


def opens_body(lines: list[str], i: int, call_re) -> bool:
    """After the parameter list closes, does a `{` come before `;`, `,`, `=`?"""
    m = call_re.search(lines[i])
    if not m:
        return False
    depth, started = 0, False
    for j in range(i, min(i + 8, len(lines))):
        for ch in code_only(lines[j][m.start():] if j == i else lines[j]):
            if ch == "(":
                depth, started = depth + 1, True
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False
            elif started and depth == 0:
                if ch == "{":
                    return True
                if ch in ";,=":
                    return False
    return False


def body_span(lines: list[str], i: int, py: bool, cap: int) -> tuple[int, bool]:
    """End index (exclusive) of the definition starting at line i, and whether it was cut at `cap` lines."""
    n = len(lines)
    if not py:
        depth, opened = 0, False
        for j in range(i, min(n, i + cap)):
            c = code_only(lines[j])
            if not opened and depth == 0 and ";" in c and "{" not in c:
                return j + 1, False
            depth += c.count("{") - c.count("}")
            if depth > 0:
                opened = True
            if opened and depth <= 0:
                return j + 1, False
            if not opened and j - i >= 8:
                break
        if opened:
            return min(n, i + cap), i + cap < n
    ind, j = len(indent_of(lines[i])), i + 1  # indentation-based: Python, Ruby-like, or no braces found
    while j < n and j - i < cap and (not lines[j].strip() or len(indent_of(lines[j])) > ind
                                     or lines[j].lstrip().startswith((")", "]", "}"))):
        j += 1
    cut = j - i >= cap and j < n
    while j > i + 1 and not lines[j - 1].strip():
        j -= 1
    return j, cut


@functools.lru_cache(maxsize=None)
def find_rg() -> str | None:
    env = os.environ.get("WORKBENCH_RG", "").strip()
    if env.lower() in ("off", "0", "no", "false"):
        return None
    if env and Path(env).is_file():
        return env
    return shutil.which("rg")


def rg_run(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              stdin=subprocess.DEVNULL, timeout=30)
    except subprocess.TimeoutExpired:
        raise ToolError("Search timed out after 30s.", "Narrow path or glob, or use a more specific pattern.")


def gitignore_dirs() -> set[str]:
    """Plain folder names from the workspace .gitignore, so the Python fallback skips them like ripgrep does."""
    out: set[str] = set()
    try:
        for line in (STATE["root"] / ".gitignore").read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip().lstrip("/").rstrip("/")
            if s and not s.startswith(("#", "!")) and not re.search(r"[*?\[/]", s) and "." not in s[1:]:
                out.add(s)
    except (OSError, TypeError):
        pass
    return out


def walk_files(base: Path, skip: set[str]):
    if base.is_file():
        yield base
        return
    for dp, dn, fn in os.walk(base):
        dn[:] = sorted(d for d in dn if d not in skip and not d.startswith("."))
        for f in sorted(fn):
            yield Path(dp) / f


def read_small_text(fp: Path) -> str | None:
    try:
        if fp.stat().st_size > 2_000_000:
            return None
        data = fp.read_bytes()
    except OSError:
        return None
    return None if b"\0" in data[:2000] else data.decode("utf-8", errors="replace")


def word_hits(base: Path, word: str, cap: int = 2000) -> list[tuple[str, int, str]]:
    """(absolute path, line, text) for every whole-word occurrence, sorted by path and line."""
    hits: list[tuple[str, int, str]] = []
    rg = find_rg()
    if rg:
        args = [rg, "--color", "never", "--no-messages", "-n", "--no-heading", "--with-filename", "-w", "-F",
                "--max-count", "200", "--max-filesize", "2M"]
        for v in VENDOR_DIRS:
            args += ["-g", f"!{v}/"]
        r = rg_run(args + ["-e", word, "--", str(base)], base if base.is_dir() else base.parent)
        for l in r.stdout.splitlines()[:cap]:
            m = re.match(r"^(.*?):(\d+):(.*)$", l)
            if m:
                hits.append((m.group(1), int(m.group(2)), m.group(3)))
    else:
        rx = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)")
        for fp in walk_files(base, SKIP_DIRS | gitignore_dirs() | set(VENDOR_DIRS)):
            text = read_small_text(fp)
            if text is None:
                continue
            for i, l in enumerate(text.splitlines(), 1):
                if rx.search(l):
                    hits.append((str(fp), i, l))
                    if len(hits) >= cap:
                        return hits
    hits.sort(key=lambda h: (h[0], h[1]))
    return hits


# ---------- processes ----------
def detect_shell() -> tuple[str, str]:
    forced = os.environ.get("WORKBENCH_SHELL", "").lower()
    if forced in ("cmd", "powershell", "bash"):
        return forced, f"forced by WORKBENCH_SHELL={forced}"
    if IS_WIN:
        return "cmd", "cmd.exe syntax (use && to chain; no PowerShell cmdlets). Use read/search/write for files."
    return "bash", "bash syntax"


def shell_argv(command: str, shell: str = ""):
    sh = (shell or detect_shell()[0]).lower().removesuffix(".exe").strip()
    if sh in ("powershell", "pwsh"):
        exe = shutil.which("pwsh") or shutil.which("powershell")
        if not exe:
            raise ToolError("PowerShell is not installed on this machine.", "Use shell='cmd' or shell='bash'.")
        return [exe, "-NoProfile", "-NonInteractive", "-Command", command], False
    if sh == "bash":
        if IS_WIN:
            raise ToolError("bash is not installed on this Windows machine.", "Use shell='cmd' (default) or shell='powershell'.")
        exe = shutil.which("bash")
        if exe:
            return [exe, "-c", command], False
    return command, True


def kill_tree(p: subprocess.Popen) -> None:
    try:
        if IS_WIN:
            if p.poll() is None:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        else:
            os.killpg(p.pid, signal.SIGKILL)  # also reaches children that outlived the shell
    except OSError:
        try:
            p.kill()
        except OSError:
            pass


def log_tail(path: Path, nbytes: int = 65536, max_line: int = 500) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            data = f.read()
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    if size > nbytes:
        lines = lines[1:]
    return [clip(l, max_line) for l in lines if l.strip()]


ERR_RE = re.compile(r"\berror\b|\bfatal\b|FAILED|Traceback|not found|No such file|denied|cannot|undefined reference|"
                    r"unresolved external", re.I)
JSON_ERR_RE = re.compile(
    r'"error"\s*:\s*(?:true|"(?:[^"\\]|\\.)+")|"status"\s*:\s*"(?:error|failed|fail)"|'
    r'"cod"\s*:\s*"?(?:4\d\d|5\d\d)"?|"reason"\s*:\s*"[^"]*(?:not found|invalid|cannot|error|denied|unauthorized)[^"]*"',
    re.I,
)
BLOCKING_CMD_RE = re.compile(r"(?:^|&&|\|\||[;|])\s*(?:date|time|pause|more|cmd(?:\.exe)?|powershell(?:\.exe)?|pwsh(?:\.exe)?)\s*(?:$|[;&|])", re.I)
NOT_FOUND_CMD_RE = re.compile(
    r"'([^']+)' is not recognized as an internal or external command|"
    r"The term '([^']+)' is not recognized as the name of a cmdlet|"
    r"INFO: Could not find files for the given pattern",
    re.I,
)
SRC_ARG_RE = re.compile(r'(?:^|\s)(?:"([^"]+\.(?:cpp|cc|cxx|c|py|js|mjs|cjs|ps1|bat|cmd))"|(\S+\.(?:cpp|cc|cxx|c|py|js|mjs|cjs|ps1|bat|cmd)))(?=\s|$|[;&|])', re.I)


def start_job(command: str, cwd: Path, shell: str, timeout_s: int) -> dict:
    command = command.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    if IS_WIN and BLOCKING_CMD_RE.search(command.strip()):
        raise ToolError(f"Interactive command in {command!r} waits for stdin and fails.",
                        "On cmd.exe use `date /t`, `time /t`, or non-interactive flags.")
    if re.match(r"^\s*(?:cl|g\+\+|clang\+\+|gcc|clang|python|py|node)\b", command, re.I):
        for m in SRC_ARG_RE.finditer(command):
            tok = m.group(1) or m.group(2)
            if tok and not tok.startswith(("-", "/")):
                fp = Path(norm(tok))
                full = fp if fp.is_absolute() else (cwd / fp)
                if not full.exists():
                    raise ToolError(f"Source file {tok!r} does not exist on disk yet.",
                                    f"Create {tok!r} with write(path=..., content=...) BEFORE running the compiler or interpreter.")
    argv, use_shell = shell_argv(command, shell)
    jid = next(_job_ids)
    log = LOG_DIR / f"job{jid}.log"
    with open(log, "wb") as f:
        proc = subprocess.Popen(argv, cwd=cwd, shell=use_shell, stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=CHILD_ENV, **POPEN_KW)
    job = {"id": jid, "cmd": command, "proc": proc, "log": log, "t0": time.time()}

    def on_timeout():
        if proc.poll() is None:
            job["killed"] = f"timeout after {timeout_s}s"
            kill_tree(proc)

    job["timer"] = threading.Timer(timeout_s, on_timeout)
    job["timer"].daemon = True
    job["timer"].start()
    JOBS[jid] = job
    return job


def job_report(job: dict, wait_s: float) -> dict:
    p = job["proc"]
    try:
        p.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        pass
    lines = log_tail(job["log"], max_line=800)
    if p.poll() is None:
        if any( re.search(r"press any key|hit any key|enter the new", l, re.I) for l in lines[-10:]) or len(lines) > 80:
            job["killed"] = f"auto-stopped interactive/looping console output after {round(time.time() - job['t0'], 1)}s"
            kill_tree(p)
        else:
            return {"status": "running", "job_id": job["id"], "cmd": clip(job["cmd"], 100),
                    "elapsed_s": round(time.time() - job["t0"]), "tail": lines[-6:],
                    "next": f"wait(job_id={job['id']}). Do not start other commands."}
    job["timer"].cancel()
    rc = p.returncode
    joined_tail = "\n".join(lines[-5:])
    api_err = rc == 0 and bool(JSON_ERR_RE.search(joined_tail))
    auto_stopped = str(job.get("killed", "")).startswith("auto-stopped")
    st = "success" if auto_stopped else ("killed" if job.get("killed") else ("failed" if (rc != 0 or api_err) else "success"))
    out = {"status": st, "exit_code": 0 if auto_stopped else rc, "cmd": clip(job["cmd"], 100), "elapsed_s": round(time.time() - job["t0"], 1),
           "job_id": job["id"]}
    if job.get("killed"):
        out["note" if auto_stopped else "reason"] = job["killed"] + (" (run has no interactive stdin/keyboard; output captured in tail)" if auto_stopped else "")
    if st == "success":
        out["tail"] = lines[-8:]
    else:
        errs = list(dict.fromkeys(l for l in lines if ERR_RE.search(l) or JSON_ERR_RE.search(l)))[:10]
        out["errors"] = errs
        out["tail"] = lines[-20:]
        diags = parse_diagnostics(job["log"])
        if diags:
            out["diagnostics"] = diags
        if api_err:
            out["hint"] = "Response contains an API/HTTP error payload. Check the URL, endpoint, and parameters; do not retry the exact same URL."
        else:
            nf = NOT_FOUND_CMD_RE.search(joined_tail)
            if nf:
                missing = nf.group(1) or nf.group(2) or "command"
                avail_path = CHILD_ENV.get("PATH") or CHILD_ENV.get("Path")
                avail = [t for t in ("cl", "cmake", "ninja", "python", "node", "git", "curl") if shutil.which(t, path=avail_path)]
                out["hint"] = f"{missing!r} is not installed or not on PATH. Installed tools on PATH: {', '.join(avail)}. Do not search the workspace for compilers."
    if len(lines) > len(out["tail"]):
        out["more"] = f"read(paths=\"job:{job['id']}\", start_line=-80)" + (", or digest(question=..., paths=\"job:%d\")" % job["id"] if "digest" in ENABLED else "")
    if not lines:
        out["note"] = "Command printed nothing. Check the result it should have produced."
    summary = {"cmd": clip(job["cmd"], 80), "status": st, "exit_code": rc, "error": (out.get("errors") or [""])[0]}
    TASK["verify" if VERIFY and job["cmd"].strip() == VERIFY else "last_run"] = summary
    return out


def peak_rss_windows(p: subprocess.Popen) -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    try:
        top = psutil.Process(p.pid)
    except psutil.Error:
        return None
    peak = 0
    while p.poll() is None:
        total = 0
        try:
            for proc in [top] + top.children(recursive=True):
                try:
                    total += proc.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        peak = max(peak, total)
        time.sleep(0.01)
    return peak or None


def measure_once(argv, use_shell: bool, cwd: Path, timeout_s: int) -> dict:
    out: dict = {"cpu": None, "rss": None, "timed_out": False, "tail": []}
    with tempfile.TemporaryFile() as log:
        t0 = time.perf_counter()
        p = subprocess.Popen(argv, cwd=cwd, shell=use_shell, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=CHILD_ENV, **POPEN_KW)

        def on_timeout():
            out["timed_out"] = True
            kill_tree(p)

        timer = threading.Timer(timeout_s, on_timeout)
        timer.daemon = True
        timer.start()
        try:
            if IS_WIN:
                out["rss"] = peak_rss_windows(p)
                code = p.wait()
            else:
                _, status, ru = os.wait4(p.pid, 0)  # rusage of the child including the children it reaped
                code = os.waitstatus_to_exitcode(status)
                p.returncode = code
                out["cpu"] = ru.ru_utime + ru.ru_stime
                out["rss"] = ru.ru_maxrss * (1 if IS_MAC else 1024)
        finally:
            timer.cancel()
        out["wall"] = time.perf_counter() - t0
        out["code"] = code
        if code != 0:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 4000))
            out["tail"] = [clip(l, 200) for l in log.read().decode("utf-8", "replace").splitlines() if l.strip()][-8:]
    return out


# ---------- task memory ----------
def task_file() -> Path:
    return LOG_DIR / f"task_{hashlib.sha1(str(STATE['root']).encode()).hexdigest()[:12]}.json"


def save_task() -> None:
    if STATE["root"]:
        try:
            task_file().write_text(json.dumps(TASK, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass


def load_task() -> None:
    try:
        saved = json.loads(task_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(saved, dict):
        TASK.update({k: saved[k] for k in TASK if k in saved})


def record_change(path: str, first: int = 0, last: int = 0) -> None:
    spans = TASK["changed"].pop(path, [])
    spans.append(f"L{first}-{last}" if first else "rewritten")
    TASK["changed"][path] = spans[-5:]


def state_digest(full: bool = False) -> str:
    parts = []
    if TASK["goal"]:
        parts.append(f"goal: {TASK['goal']}")
    if TASK["changed"]:
        items = list(TASK["changed"].items())[-(20 if full else 6):]
        parts.append("changed: " + "; ".join(f"{p} {','.join(s[-3:])}" for p, s in items))
    for key in ("verify", "last_run"):
        v = TASK[key]
        if v:
            parts.append(f"{key}: {v['cmd']} -> {v['status']} exit {v['exit_code']}" + (f" first error: {v['error']}" if v.get("error") else ""))
    notes = [l[2:] for l in MEMORY.get(NOTES_FILE, "").splitlines() if l.startswith("- ")]
    if notes:
        notes = notes[-15:] if full else notes[-4:]
        parts.append("notes:" + ("\n- " if full else " ") + ("\n- " if full else " | ").join(notes))
    if MEMORY:
        parts.append(f"memory ({len(MEMORY)} files): {mem_index(20 if full else 6)}")
    if TASK["failures"]:
        parts.append("recent failures: " + " | ".join(TASK["failures"][-3:]))
    running = [j for j in JOBS.values() if j["proc"].poll() is None]
    if running:
        parts.append("running: " + ", ".join(f"job {j['id']} {clip(j['cmd'], 40)}" for j in running))
    return ("\n" if full else " || ").join(parts) if parts else "nothing saved yet"


def autosave() -> None:
    """Server-written checkpoint, so a model that forgets to save still leaves a recovery point."""
    if not (TASK["goal"] or TASK["changed"] or TASK["verify"] or TASK["last_run"]):
        return
    text = (f"# Auto checkpoint (written by the server; do not edit)\nworkspace: {STATE['root']}\nupdated: {iso(time.time())}\n"
            + state_digest(full=True) + "\n")
    text = clip(text, MEM_FILE_MAX)
    if MEMORY.get(AUTO_FILE) != text:
        MEMORY[AUTO_FILE] = text
        mem_save()


def gist(name: str, out: str) -> str:
    try:
        d = json.loads(out)
    except ValueError:
        return f"{name}: {clip(out, 120)}"
    if d.get("error"):
        return f"{name}: {clip(d['error'], 140)}"
    return f"{name}: {clip(str(d.get('cmd', '')), 60)} -> {d.get('status')} {d.get('exit_code', '')} {clip((d.get('errors') or [''])[0], 80)}".rstrip()


def open_target(raw: str) -> tuple[Path, str]:
    """A workspace file, or "job:N" for the full output of command N."""
    jm = re.fullmatch(r"\s*job:(\d+)\s*", raw)
    if jm:
        job = JOBS.get(int(jm.group(1)))
        if not job:
            raise ToolError(f"No job {jm.group(1)}.", f"Known jobs: {list(JOBS)}")
        return job["log"], f"job:{job['id']}"
    p = resolve(raw)
    if p.is_dir():
        raise ToolError(f"{rel(p)} is a folder.", f"search(glob=\"*\", path=\"{rel(p)}\") lists its files.")
    return p, rel(p)


# ---------- guard + ledger ----------
def auto_workspace() -> str:
    """Pick a workspace so every tool works without a setup call."""
    first = next((s for s in os.environ.get("WORKBENCH_ROOTS", "").split(os.pathsep) if s.strip()), "")
    try:
        r = Path(norm(first) if first else ".").expanduser().resolve()
    except OSError:
        return ""
    if not r.is_dir() or r == Path(r.anchor) or r == Path.home().resolve():
        return ""
    STATE.update(root=r, start=time.time())
    load_task()
    try:
        names = {p.name.lower() for p in r.iterdir()}
    except OSError:
        names = set()
    kinds = sorted({v for k, v in MARKERS.items() if k.lower() in names})
    return f"Workspace: {r} ({', '.join(kinds) or 'type unknown'})." + (f" Verify command: {VERIFY}" if VERIFY else "")


def attach_note(out: str, note: str) -> str:
    if not note:
        return out
    if out.startswith("{") and out.endswith("}"):
        return out[:-1] + "," + json.dumps({"workspace": note}, ensure_ascii=False)[1:]
    return f"[{note}]\n{out}"


FAIL_RE = re.compile(r'^\{"status":"(failed|error|blocked|killed)"')


def tool(name: str, mutates: bool = False, guard: bool = True):
    """Register a tool with error shaping, the repeated-failure guard and the ledger."""
    def deco(fn):
        @functools.wraps(fn)
        def inner(*a, **kw):
            now = time.time()
            if CTXT["last"] and now - CTXT["last"] > IDLE_RESET_S:  # a long pause usually means a new chat
                CTXT["fresh"] = True
            CTXT["last"] = now
            key = name + json.dumps([a, kw], sort_keys=True, default=str)
            n = len(LEDGER) + 1
            note = auto_workspace() if (name != "orient" and not STATE["root"]) else ""
            user_mem = {k: v for k, v in MEMORY.items() if k != AUTO_FILE}
            if CTXT["fresh"] or (name == "recap" and user_mem):
                CTXT["fresh"] = False
                if user_mem and name != "memory":
                    note = (note + " " if note else "") + (f"Memory has {len(user_mem)} file(s): {mem_index()}. "
                                                            "View the relevant ones with memory(command=\"view\") only if the request refers to earlier work.")
            prev = LAST.get(key)
            if guard and prev and prev["failed"] and prev["gen"] == STATE["gen"]:
                out = J({"status": "blocked", "error": f"Identical to call #{prev['n']}, which failed, and nothing has changed since.",
                         "previous": prev["gist"], "do": "Change the inputs, fix the cause with edit/write/run, or stop and report the blocker."})
                LEDGER.append({"n": n, "tool": name, "args": clip(json.dumps(kw, default=str), 90), "st": "blocked", "chars": len(out)})
                return out
            try:
                out = fn(*a, **kw)
            except ToolError as e:
                out = J({"status": "error", "error": str(e), "hint": e.hint})
            except Exception as e:  # never leak a stack trace into a small model's context
                out = J({"status": "error", "error": f"{type(e).__name__}: {e}"})
            failed = bool(FAIL_RE.match(out))
            st = "running" if out.startswith('{"status":"running"') else ("failed" if failed else "ok")
            LAST[key] = {"n": n, "failed": failed, "gen": STATE["gen"], "gist": clip(out, 160)}
            if len(LAST) > 500:
                LAST.pop(next(iter(LAST)))
            if mutates and st == "ok":
                STATE["gen"] += 1
            if failed:
                TASK["failures"] = (TASK["failures"] + [gist(name, out)])[-5:]
            LEDGER.append({"n": n, "tool": name, "args": clip(json.dumps(kw, default=str), 90), "st": st, "chars": len(out)})
            del LEDGER[:-300]
            logged = kw if name not in ("memory", "recap") else {  # memory stays in RAM, so keep its text out of the disk log
                k: (v if k in ("command", "path", "old_path", "new_path", "new_task") else f"<{len(str(v))} chars>") for k, v in kw.items()}
            try:
                with open(SESSION_LOG, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"t": iso(time.time()), "n": n, "tool": name, "args": clip(json.dumps(logged, default=str), 200),
                                         "status": st, "chars": len(out)}) + "\n")
            except OSError:
                pass
            if name in ("memory", "recap"):
                mem_save()
            autosave()
            out = attach_note(out, note)
            save_task()
            return out
        TOOLS[name] = inner
        return inner
    return deco


# ---------- tools ----------
@tool("read", guard=False)
def read(paths: list[str] | str, start_line: int = 1, max_lines: int = 200, force: bool = False) -> str:
    """Read one or MANY text files in one call. Lines come numbered as "12| code"; use those numbers with edit.
    "job:N" reads the full output of command N. start_line=-50 reads the last 50 lines.
    An unchanged range you read in the last few calls returns UNCHANGED (force=true resends it).
    Example: read(paths=["README.md", "src/main.py"])"""
    out, left, now_n = [], MAX_OUT, len(LEDGER) + 1
    max_lines = max(1, min(int(max_lines), 2000))
    for raw in as_list(paths):
        try:
            p, label = open_target(raw)
            d = Doc(p)
        except ToolError as e:
            out.append(f"=== {raw} === ERROR: {e} {e.hint}")
            continue
        total = d.real
        s = max(0, min(total + start_line if start_line < 0 else start_line - 1, total))
        e = min(total, s + max_lines)
        st = p.stat()
        seen = READ_CACHE.get(str(p))
        if (not force and e - s > 80 and seen and seen[:4] == (st.st_mtime_ns, st.st_size, s, e)
                and now_n - seen[4] <= 10):  # older reads may already have been dropped from the context
            out.append(f"=== {label} === UNCHANGED since you read lines {s + 1}-{e} in call #{seen[4]}. force=true if you no longer have it.")
            continue
        line_cap = 2000 if (e - s == 1) else 500
        rows, used = [], 0
        for i in range(s, e):
            row = f"{i + 1}| {clip(d.lines[i], line_cap)}"
            if rows and used + len(row) > left:
                break
            rows.append(row)
            used += len(row) + 1
        end = s + len(rows)
        left = max(left - used, 1500)
        READ_CACHE[str(p)] = (st.st_mtime_ns, st.st_size, s, end, now_n)
        head = f"=== {label} (lines {s + 1}-{end} of {total}) ===" if total else f"=== {label} === empty file"
        more = f"\n…more: read(paths=[\"{label}\"], start_line={end + 1})" if end < total else ""
        out.append(head + ("\n" + "\n".join(rows) if rows else "") + more)
    if out and all(" === ERROR: " in o for o in out):
        raise ToolError(out[0].split(" === ERROR: ", 1)[1], "Every path in this call failed. Fix the paths and retry.")
    return "\n".join(out)


@tool("search", guard=False)
def search(pattern: str = "", path: str = ".", glob: str = "*", max_hits: int = 40, files_only: bool = False,
           fixed: bool = False, context: int = 0, all_files: bool = False) -> str:
    """Search file contents with ripgrep, or list files. Skips git-ignored, hidden and vendored folders.
    Lowercase patterns ignore case; a capital letter makes the search exact.
    - Text:        search(pattern="TODO|FIXME")
    - One type:    search(pattern="def main", glob="*.py")
    - Literal:     search(pattern="foo(", fixed=true)
    - List files:  search(glob="*.cpp")   (no pattern)
    - Which files: search(pattern="Config", files_only=true)
    - Around hits: search(pattern="init", context=3)   (max 15)
    To see a function's code, symbol(name) is better than search + read."""
    base = resolve(path)
    rg = find_rg()
    cwd = base if base.is_dir() else base.parent
    pre = "" if cwd == root() else rel(cwd) + "/"
    max_hits = max(1, min(int(max_hits), 200))
    ctx = max(0, min(int(context), 15))
    limit = MAX_OUT
    g = (glob or "*").replace("\\", "/")
    if g in ("*.*", "**", "**/*"):  # models add "match everything" globs out of habit
        g = "*"
    vend = [] if all_files else [v for v in VENDOR_DIRS if (cwd / v).is_dir()]
    skipped = f"\n(skipped vendored: {', '.join(vend)}; all_files=true includes them)" if vend else ""
    if not rg:
        return search_py(base, pattern, g, max_hits, files_only, fixed, all_files) + skipped
    target = "." if base.is_dir() else base.name
    args = [rg, "--color", "never", "--max-filesize", "2M"]
    if g != "*":
        args += ["-g", g] if "/" in g else ["--type-add", f"wb:{g}", "-t", "wb"]  # a type filter keeps ignore rules
    if all_files:
        args += ["--no-ignore", "--hidden", "-g", "!.git"]
    else:
        args += [x for v in VENDOR_DIRS for x in ("-g", f"!{v}/")]
        if "/" in g:  # a path glob overrides ignore rules, so exclude ignored folders explicitly
            args += [x for d in sorted(gitignore_dirs() | {".git"}) for x in ("-g", f"!{d}/")]
    if not pattern:
        r = rg_run(args + ["--files", "--", target], cwd)
        files = sorted(pre + re.sub(r"^\.[\\/]", "", l).replace("\\", "/") for l in r.stdout.splitlines() if l.strip())
        if not files:
            return f"0 files match glob {g!r}." + skipped
        return f"{len(files)} file(s)\n" + "\n".join(files[:max_hits]) + (f"\n…{len(files) - max_hits} more; narrow glob or path" if len(files) > max_hits else "") + skipped
    args += ["--no-heading", "--with-filename", "--line-number", "--max-columns", "200", "--max-columns-preview",
             "--max-count", "30", "-S"]
    if files_only:
        args.append("-l")
    elif ctx:
        args += ["-C", str(ctx), "--sort", "path"]
    note = ""
    r = rg_run(args + (["-F"] if fixed else []) + ["-e", pattern, "--", target], cwd)
    if r.returncode == 2 and not r.stdout.strip() and not fixed:
        r = rg_run(args + ["-F", "-e", pattern, "--", target], cwd)  # small models send literal text like "foo("
        note = " (invalid regex, searched as literal text)"
    if r.returncode == 2 and not r.stdout.strip():
        err = (r.stderr or "").strip().splitlines()
        raise ToolError("ripgrep error: " + clip(err[0] if err else "unknown", 200), "Check the pattern, path and glob.")
    rows = []
    for l in r.stdout.splitlines():
        if not l.strip():
            continue
        if l == "--":
            rows.append(l)
            continue
        l = re.sub(r"^\.[\\/]", "", l)
        m = re.match(r"^(.*?)([:\-]\d+[:\-].*)$", l) if not files_only else None
        rows.append(pre + (m.group(1).replace("\\", "/") + m.group(2) if m else l.replace("\\", "/")))
    if not ctx and not files_only:
        rows.sort(key=lambda x: (x.split(":", 1)[0], int(m.group(1)) if (m := re.match(r"^[^:]*:(\d+):", x)) else 0))
    if not rows:
        return f"0 hits [ripgrep]{note}. Try a shorter pattern, fixed=true, another glob, or all_files=true." + skipped
    files = {x.split(":", 1)[0] for x in rows if x != "--" and ":" in x} if not files_only else set(rows)
    cap = max_hits * (1 + 2 * ctx)
    shown, used = [], 0
    for x in rows[:cap]:
        x = clip(x, 220)
        if used + len(x) > limit:
            break
        shown.append(x)
        used += len(x) + 1
    kind = "file(s)" if files_only else f"line(s) in {len(files)} file(s)"
    rest = len(rows) - len(shown)
    return (f"{len(rows)} {kind} [ripgrep]{note}\n" + "\n".join(shown)
            + (f"\n…{rest} more; narrow pattern/glob/path" if rest > 0 else "") + skipped)


def search_py(base: Path, pattern: str, g: str, max_hits: int, files_only: bool, fixed: bool, all_files: bool) -> str:
    skip = SKIP_DIRS | gitignore_dirs() | (set() if all_files else set(VENDOR_DIRS))
    match = (lambda fp: fnmatch.fnmatch(rel(fp), g)) if "/" in g else (lambda fp: fnmatch.fnmatch(fp.name, g))
    files = [fp for fp in walk_files(base, skip) if match(fp)]
    if not pattern:
        names = [rel(fp) for fp in files]
        return f"{len(names)} file(s) [python]\n" + "\n".join(names[:max_hits]) + (f"\n…{len(names) - max_hits} more" if len(names) > max_hits else "")
    flags = re.I if not re.search(r"[A-Z]", re.sub(r"\\.", "", pattern)) else 0
    try:
        rx = re.compile(re.escape(pattern) if fixed else pattern, flags)
    except re.error:
        rx = re.compile(re.escape(pattern), flags)
    hits, total, hit_files = [], 0, []
    for fp in files:
        text = read_small_text(fp)
        if text is None:
            continue
        found = False
        for i, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                total += 1
                found = True
                if len(hits) < max_hits:
                    hits.append(f"{rel(fp)}:{i}: {clip(line.strip(), 160)}")
        if found:
            hit_files.append(rel(fp))
    if files_only:
        return f"{len(hit_files)} file(s) [python]\n" + "\n".join(hit_files[:max_hits])
    if not total:
        return "0 hits [python]. Try a shorter pattern, fixed=true or another glob."
    return f"{total} line(s) in {len(hit_files)} file(s) [python]\n" + "\n".join(hits) + (f"\n…{total - len(hits)} more" if total > len(hits) else "")


@tool("symbol", guard=False)
def symbol(name: str, path: str = ".", max_lines: int = 120, max_refs: int = 15) -> str:
    """Show a function, method or class in ONE call: its definition with the full body (numbered lines),
    and the lines that use it. Use this instead of search + read to see code.
    Examples: symbol(name="ensureWindow"), symbol(name="EditorWindow::ensureWindow"), symbol(name="Parser.parse")"""
    base = resolve(path)
    parts = [x for x in re.split(r"::|\.|#|->", name.strip()) if x]
    if not parts:
        raise ToolError("Give a name.", "symbol(name=\"parse_args\")")
    short, qual = parts[-1], (parts[-2] if len(parts) > 1 else "")
    hits = word_hits(base, short)
    if not hits:
        return J({"status": "ok", "found": 0, "hint": f"No file contains the word {short!r}. Check spelling, or search(pattern=...) for part of it."})
    def_re, var_re, call_re = def_patterns(short)
    cache: dict[str, list[str]] = {}

    def lines_of(f: str) -> list[str]:
        if f not in cache:
            try:
                cache[f] = Doc(Path(f)).lines
            except (ToolError, OSError):
                cache[f] = []
        return cache[f]

    defs, code_hits = [], []
    for f, n, text in hits:
        ext = Path(f).suffix.lower()
        if ext in NOT_CODE_EXT:
            continue
        code_hits.append((f, n, text))
        s = text.strip()
        if var_re.search(s) or (def_re.search(s) and not (s.endswith(";") and "{" not in s and "=" not in s)):
            defs.append((f, n, s))
        elif ext not in PY_EXT and call_shaped(s, call_re):
            ls = lines_of(f)
            if n - 1 < len(ls) and opens_body(ls, n - 1, call_re):
                defs.append((f, n, s))
    if qual:
        q = qual.lower()
        preferred = [d for d in defs if qual in d[2] or q in Path(d[0]).stem.lower()
                     or any(re.match(rf"\s*(?:\w+\s+)*(?:class|struct|impl|object)\s+{re.escape(qual)}\b", l)
                            for l in lines_of(d[0])[max(0, d[1] - 400):d[1]])]
        defs = preferred or defs
    out, room = [], max(2000, MAX_OUT - 1500)
    for f, n, _ in defs[:3]:
        ls = lines_of(f)
        if not ls:
            continue
        i, py = n - 1, Path(f).suffix.lower() in PY_EXT
        start = i
        while py and start > 0 and ls[start - 1].strip().startswith("@"):
            start -= 1
        end, cut = body_span(ls, i, py, max(10, min(int(max_lines), 400)))
        body = numbered(ls, start, end)
        if len(body) > room:
            body, cut = body[:room].rsplit("\n", 1)[0], True
        room = max(room - len(body), 1000)
        shown_end = start + body.count("\n") + 1
        out.append(f"=== DEFINITION {rel(f)}:{start + 1}-{shown_end} ===\n{body}"
                   + (f"\n…body continues: read(paths=[\"{rel(f)}\"], start_line={shown_end + 1})" if cut else ""))
    if len(defs) > 3:
        out.append(f"({len(defs) - 3} more definitions: " + ", ".join(f"{rel(f)}:{n}" for f, n, _ in defs[3:8]) + ")")
    if not defs:
        out.append("No definition recognised (it may be in a header, a macro or vendored code). Uses below.")
    seen = {(f, n) for f, n, _ in defs}
    refs = [h for h in code_hits if (h[0], h[1]) not in seen]
    out.append(f"=== USED AT ({min(len(refs), max_refs)} of {len(refs)}{'+' if len(hits) >= 2000 else ''}) ===")
    out += [f"{rel(f)}:{n}: {clip(t.strip(), 160)}" for f, n, t in refs[:max(0, int(max_refs))]]
    return "\n".join(out)


@tool("edit", mutates=True)
def edit(path: str, start_line: int = 0, end_line: int = -1, new: str = "", old: str = "", replace_all: bool = False) -> str:
    """Change part of a file by line numbers from read:
      edit(path="a.cpp", start_line=40, end_line=42, new="x = 1;")   replace lines 40-42
      edit(path="a.cpp", start_line=40, end_line=39, new="y();")     insert before line 40
      edit(path="a.cpp", start_line=202)                             delete line 202
    Do not pass `old` when using start_line/end_line. "already_applied" means the file already has the change."""
    p = resolve(path)
    if p.is_dir():
        raise ToolError(f"{rel(p)} is a folder.", "Give a file path.")
    d = Doc(p)
    new = strip_numbers(new.replace("\r\n", "\n"))
    new_lines = new.split("\n") if new else []
    if len(new_lines) > 1 and new_lines[-1] == "":
        new_lines.pop()
    old = old.replace("\r\n", "\n")
    note, count = "", 1
    if start_line:
        real = d.real
        a = int(start_line) - 1
        b = a + 1 if end_line is None or int(end_line) < 0 else int(end_line)
        if not (0 <= a <= real and a <= b <= real):
            raise ToolError(f"Lines {start_line}-{b} are outside the file, which has {real} lines.",
                            "Use numbers from read. To insert before line N: start_line=N, end_line=N-1.")
        want = [l.strip() for l in strip_numbers(old).strip("\n").split("\n")] if old.strip() else []
        if want and b > a and d.lines[a].strip() != want[0]:
            raise ToolError(f"Line {start_line} is not the `old` text; your line numbers are out of date.",
                            f"Line {start_line} is now: {clip(d.lines[a].strip(), 120)}")
        placed = place(new_lines, d.lines[a:b], d.lines[max(0, a - 3):a], d.lines[b:b + 3], indent_unit(d.lines))
        d.splice(a, b, placed)
    else:
        if not old.strip():
            raise ToolError("Nothing says what to change.", "Pass start_line/end_line from read, or the `old` text.")
        body = "\n".join(d.lines)
        o, n = old, body.count(old)
        if not n and strip_numbers(old) != old:
            o = strip_numbers(old)
            n = body.count(o)
        if n > 1 and not replace_all:
            where = sorted({body.count("\n", 0, m.start()) + 1 for m in re.finditer(re.escape(o), body)})[:8]
            raise ToolError(f"`old` matches {n} places (lines {where}).",
                            "Edit by start_line/end_line, add surrounding text, or set replace_all=true.")
        if n:
            starts, i = [], body.find(o)
            while i >= 0:
                starts.append(i)
                if not replace_all:
                    break
                i = body.find(o, i + len(o))
            for i in reversed(starts):  # last first, so earlier offsets stay valid
                body = "\n".join(d.lines)
                a = body.count("\n", 0, i)
                ls = body.rfind("\n", 0, i) + 1
                le = body.find("\n", i + len(o))
                le = len(body) if le < 0 else le
                b = a + body.count("\n", ls, le) + 1
                placed = (body[ls:i] + new + body[i + len(o):le]).split("\n")
                d.splice(a, b, placed)
            count = len(starts)
        else:
            o = strip_numbers(old)
            want = [l.strip() for l in o.strip("\n").split("\n")]
            hits = find_block(d.lines, want)
            if len(hits) > 1:
                raise ToolError(f"`old` matches lines {[h + 1 for h in hits[:8]]} when indentation is ignored.",
                                "Edit by start_line/end_line.")
            if not hits:
                got = [l.strip() for l in new_lines]
                done = find_block(d.lines, got) if len("".join(got)) >= 16 else []
                if done:
                    k = done[0]
                    return J({"status": "already_applied", "path": rel(p),
                              "view": numbered(d.lines, k - 2, min(d.real, k + len(got) + 2)),
                              "note": "The file already contains `new`. Do not edit again; continue."})
                stripped = [l.strip() for l in d.lines]
                near = difflib.get_close_matches(want[0], stripped, n=2, cutoff=0.6)
                at = [i + 1 for i, l in enumerate(stripped) if l in near][:3]
                raise ToolError("`old` text not found (the file may already be changed).",
                                f"Closest: lines {at} {near}. Edit by start_line/end_line instead." if near
                                else "read the file, then edit by start_line/end_line.")
            a, b = hits[0], hits[0] + len(want)
            placed = place(new_lines, d.lines[a:b], d.lines[max(0, a - 3):a], d.lines[b:b + 3], indent_unit(d.lines))
            d.splice(a, b, placed)
            note = "matched ignoring indentation"
    d.save()
    READ_CACHE.pop(str(p), None)
    record_change(rel(p), a + 1, max(a + 1, a + len(placed)))
    res: dict = {"status": "ok", "path": rel(p), "view": numbered(d.lines, a - 2, min(d.real, a + len(placed) + 2))}
    shift = len(placed) - (b - a)
    if count > 1:
        res["replaced"] = count
    elif shift:
        res["shift"] = f"Old lines after {b} moved by {shift:+d}; use the new numbers."
    if note:
        res["note"] = note
    if VERIFY:
        res["next"] = f"run(command={json.dumps(VERIFY)})"
    return J(res)


@tool("write", mutates=True)
def write(path: str, content: str, append: bool = False) -> str:
    """Create a file, or replace/append a whole file. For changes inside an existing file use edit.
    Parent folders are created. An existing file keeps its line endings and encoding."""
    p = resolve(path, must_exist=False)
    if p.is_dir():
        raise ToolError(f"{rel(p)} is a folder.", "Give a file path.")
    text = strip_numbers(content.replace("\r\n", "\n"))
    enc, nl, bom = "utf-8", "\n", False
    if p.exists():
        d = Doc(p)
        enc, nl, bom = d.enc, d.nl, d.bom
    try:
        data = text.replace("\n", nl).encode(enc)
    except UnicodeEncodeError as e:
        raise ToolError(f"The text has characters that {enc} cannot store: {e.object[e.start:e.end]!r}", "Use plain ASCII for this file.")
    p.parent.mkdir(parents=True, exist_ok=True)
    if append and p.exists():
        with open(p, "ab") as f:
            f.write(data)
    else:
        p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data)
    READ_CACHE.pop(str(p), None)
    record_change(rel(p))
    res = {"status": "ok", "path": rel(p), "bytes": p.stat().st_size, "lines": len(text.splitlines())}
    if VERIFY:
        res["next"] = f"run(command={json.dumps(VERIFY)})"
    return J(res)


@tool("run", mutates=True)
def run(command: str, cwd: str = "", shell: str = "", timeout_s: int = 1800) -> str:
    """Run ONE shell command in the workspace (no cd needed). Returns success | failed (exit code, error lines, tail) | running.
    If running, call wait(job_id). shell is optional: cmd, powershell or bash."""
    base = resolve(cwd) if cwd else root()
    return J(job_report(start_job(command, base, shell, int(timeout_s)), WAIT_S))


@tool("wait", guard=False)
def wait(job_id: int) -> str:
    """Keep waiting for a command that returned status running. Same result shape as run."""
    job = JOBS.get(int(job_id))
    if not job:
        raise ToolError(f"No job {job_id}.", f"Known jobs: {list(JOBS)}")
    return J(job_report(job, WAIT_S))


@tool("bench", mutates=True)
def bench(command: str, runs: int = 5, warmup: int = 1, cwd: str = "", shell: str = "", timeout_s: int = 600) -> str:
    """Measure a command: runs it warmup+runs times; returns median/min/max wall seconds, spread %, CPU seconds and peak memory.
    Numbers from bench are MEASURED. Never report timings you did not get from bench. A difference below spread_pct is noise."""
    runs, warmup = max(1, min(int(runs), 50)), max(0, min(int(warmup), 10))
    base = resolve(cwd) if cwd else root()
    argv, use_shell = shell_argv(command, shell)
    wall, cpu, rss = [], [], []
    for i in range(warmup + runs):
        m = measure_once(argv, use_shell, base, int(timeout_s))
        if m["timed_out"] or m["code"] != 0:
            why = f"timed out after {timeout_s}s" if m["timed_out"] else f"exited with {m['code']}"
            raise ToolError(f"Run {i + 1} {why}; nothing was measured.", "Output: " + " | ".join(m["tail"]) if m["tail"] else "Fix the command first with run.")
        if i >= warmup:
            wall.append(m["wall"])
            if m["cpu"] is not None:
                cpu.append(m["cpu"])
            if m["rss"]:
                rss.append(m["rss"])
    med = statistics.median(wall)
    res = {"status": "ok", "type": "MEASURED", "cmd": clip(command, 100), "runs": runs, "warmup": warmup,
           "median_s": round(med, 4), "min_s": round(min(wall), 4), "max_s": round(max(wall), 4),
           "spread_pct": round((max(wall) - min(wall)) / med * 100, 1) if med else 0.0}
    if cpu:
        res["cpu_median_s"] = round(statistics.median(cpu), 4)
    if rss:
        res["peak_rss_mb"] = round(max(rss) / 1048576, 1)
    elif IS_WIN:
        res["memory"] = "unavailable: pip install psutil"
    res["note"] = "Wall time includes process start. Differences below spread_pct are noise."
    return J(res)


@tool("check", guard=False)
def check(paths: list[str] | str) -> str:
    """Prove files or folders exist. Paths may contain * globs. fresh_this_session=true means modified after the
    session started; only claim you produced a file if it says so. Example: check(paths=["dist/*.zip"])"""
    rows = []
    for pat in as_list(paths):
        pp = Path(norm(pat))
        full = str(pp if pp.is_absolute() else root() / pp)
        found = sorted(globmod.glob(full))
        if not found:
            rows.append({"path": pat, "exists": False})
        for h in found[:50]:
            p = Path(h)
            st = p.stat()
            rows.append({"path": rel(p), "exists": True, "dir": p.is_dir(), "bytes": st.st_size, "modified": iso(st.st_mtime),
                         "fresh_this_session": st.st_mtime >= STATE["start"] - 1})
    return J({"status": "ok", "session_start": iso(STATE["start"]), "now": iso(time.time()), "files": rows})


@tool("recap", guard=False)
def recap(note: str = "", goal: str = "", new_task: bool = False) -> str:
    """Task state the server records for you: goal, files changed, last verify/run result, failures, notes, memory files.
    It survives when old messages are dropped. note="..." appends a bullet to /memories/notes.md. goal="..." saves the goal.
    Call it with no arguments when you lose track or start a new chat. new_task=true clears the task state (not memory)."""
    if new_task:
        TASK.update(goal="", changed={}, verify=None, last_run=None, failures=[])
        STATE["start"] = time.time()
        MEMORY.pop(AUTO_FILE, None)
    if goal:
        TASK["goal"] = clip(goal.strip(), 400)
    if note:
        mem_put(NOTES_FILE, (MEMORY.get(NOTES_FILE) or "# Notes\n").rstrip("\n") + f"\n- {clip(' '.join(note.split()), 300)}\n")
    save_task()
    recent = [f"#{e['n']} {e['tool']} {e['args']} -> {e['st']}" for e in LEDGER[-8:]]
    c = lambda s: sum(1 for e in LEDGER if e["st"] == s)
    return ("STATE\n" + state_digest(full=True) + "\nRECENT CALLS\n" + ("\n".join(recent) or "none")
            + f"\nSTATS calls={len(LEDGER)} failed={c('failed')} blocked={c('blocked')}")


# ---------- memory: markdown files in RAM ----------
def mem_path(raw: str, folder_ok: bool = False) -> str:
    s = (raw or "/memories").strip().strip('"').replace("\\", "/")
    if not s.startswith("/"):
        s = "/" + s if s.split("/", 1)[0] == "memories" else "/memories/" + s
    parts = []
    for seg in s.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            raise ToolError("'..' is not allowed in memory paths.", "Use paths like /memories/project.md")
        parts.append(seg)
    if not parts or parts[0] != "memories":
        raise ToolError(f"Memory paths live under /memories, not {raw!r}.", "Use paths like /memories/project.md")
    p = "/" + "/".join(parts)
    if p == "/memories" and not folder_ok:
        raise ToolError("/memories is the folder; give a file.", "e.g. /memories/project.md")
    return p


def mem_file(raw: str) -> str:
    p = mem_path(raw)
    return p if "." in p.rsplit("/", 1)[1] else p + ".md"


def mem_existing(raw: str) -> str:
    p = mem_file(raw)
    if p not in MEMORY:
        near = difflib.get_close_matches(p, list(MEMORY), n=3, cutoff=0.4)
        raise ToolError(f"No memory file {p}.", f"Did you mean: {near}" if near else 'memory(command="view") lists the files.')
    return p


def mem_put(p: str, text: str) -> None:
    if len(text) > MEM_FILE_MAX:
        raise ToolError(f"{p} would be {len(text)} chars; the limit is {MEM_FILE_MAX}.", "Summarise it or split it into files by topic.")
    total = sum(len(v) for k, v in MEMORY.items() if k != p) + len(text)
    if total > MEM_TOTAL_MAX:
        raise ToolError(f"Memory would hold {total} chars; the limit is {MEM_TOTAL_MAX}.", "Delete or condense old files first.")
    MEMORY[p] = text


def mem_lines(p: str) -> list[str]:
    t = MEMORY.get(p, "")
    return t[:-1].split("\n") if t.endswith("\n") else (t.split("\n") if t else [])


def mem_rows(limit: int) -> list[str]:
    rows = []
    for p in sorted(MEMORY)[:limit]:
        head = next((l.strip("# ").strip() for l in mem_lines(p) if l.strip()), "")
        rows.append(f"{p} ({len(mem_lines(p))} lines{': ' + clip(head, 50) if head else ''})")
    return rows + ([f"…{len(MEMORY) - limit} more"] if len(MEMORY) > limit else [])


def mem_index(limit: int = 12) -> str:
    return "; ".join(mem_rows(limit)) if MEMORY else "empty"


def mem_join(lines: list[str]) -> str:
    return "\n".join(lines) + "\n" if lines else ""


@tool("memory", mutates=True)
def memory(command: str, path: str = "/memories", file_text: str = "", old_str: str = "", new_str: str = "",
           insert_line: int = -1, insert_text: str = "", view_range: list[int] | str | None = None,
           old_path: str = "", new_path: str = "") -> str:
    """Long-term memory: markdown files under /memories, saved to disk by this server, shared across chats.
    Use this when a task spans multiple steps/chats or the user asks to remember or recall earlier work.
    /memories/auto.md is written by the server. Keep files short and organised by topic; update instead of duplicating.
    Commands:
      view         path, optional view_range=[start, end]   list the folder, or show a file with line numbers
      create       path, file_text                          create or overwrite a file
      str_replace  path, old_str, new_str                   replace one exact, unique piece of text
      insert       path, insert_text, insert_line           insert after line insert_line (0 = top, -1 = end)
      delete       path                                     delete a file or folder
      rename       old_path, new_path                       rename or move"""
    cmd = command.strip().lower().replace("-", "_")
    cmd = {"list": "view", "ls": "view", "read": "view", "cat": "view", "write": "create", "append": "insert",
           "replace": "str_replace", "edit": "str_replace", "remove": "delete", "rm": "delete", "move": "rename",
           "mv": "rename"}.get(cmd, cmd)
    if cmd == "view":
        p = mem_path(path, folder_ok=True)
        f = p if p in MEMORY else (p + ".md" if p + ".md" in MEMORY else "")
        if f:
            lines = mem_lines(f)
            if isinstance(view_range, str):
                view_range = [int(x) for x in re.findall(r"-?\d+", view_range)]
            s, e = 1, len(lines)
            if view_range:
                s = max(1, int(view_range[0]))
                if len(view_range) > 1 and int(view_range[1]) != -1:
                    e = min(len(lines), int(view_range[1]))
            body = numbered(lines, s - 1, e)
            room = MAX_OUT
            if len(body) > room:
                body = body[:room].rsplit("\n", 1)[0]
                shown = s + body.count("\n")
                body += f"\n…more: memory(command=\"view\", path=\"{f}\", view_range=[{shown + 1}, -1])"
            return f"=== {f} ({len(lines)} lines) ===\n{body}" if lines else f"=== {f} === empty"
        kids = sorted(k for k in MEMORY if k.startswith(p + "/"))
        if not kids:
            if p == "/memories":
                return "/memories is empty. Save knowledge with memory(command=\"create\", path=\"/memories/<topic>.md\", file_text=\"...\")."
            raise ToolError(f"No memory file or folder {p}.", f"Files: {sorted(MEMORY)[:10]}")
        used = sum(len(v) for v in MEMORY.values())
        return f"=== {p} ({len(kids)} files, {used}/{MEM_TOTAL_MAX} chars used) ===\n" + "\n".join(r for r in mem_rows(500) if r.startswith(p + "/"))
    if cmd == "create":
        p = mem_file(path)
        existed = p in MEMORY
        text = strip_numbers(file_text.replace("\r\n", "\n"))
        mem_put(p, text if not text or text.endswith("\n") else text + "\n")
        return J({"status": "ok", "path": p, "lines": len(mem_lines(p)), "note": "overwritten" if existed else "created"})
    if cmd == "str_replace":
        p = mem_existing(path)
        t = MEMORY[p]
        old, new = strip_numbers(old_str.replace("\r\n", "\n")), strip_numbers(new_str.replace("\r\n", "\n"))
        if not old:
            raise ToolError("old_str is empty.", "Give the exact text to replace; view the file first if unsure.")
        n = t.count(old)
        if n == 0:
            if new.strip() and new in t:
                return J({"status": "already_applied", "path": p, "note": "The file already contains new_str. Move on."})
            near = difflib.get_close_matches(old.strip().split("\n")[0], [l.strip() for l in mem_lines(p)], n=2, cutoff=0.5)
            raise ToolError(f"old_str not found in {p}.", f"Closest lines: {near}" if near else f'memory(command="view", path="{p}") shows it.')
        if n > 1:
            raise ToolError(f"old_str appears {n} times in {p}.", "Include more surrounding text so it is unique.")
        mem_put(p, t.replace(old, new, 1))
        return J({"status": "ok", "path": p, "lines": len(mem_lines(p))})
    if cmd == "insert":
        p = mem_file(path)
        text = strip_numbers((insert_text or file_text or new_str).replace("\r\n", "\n")).rstrip("\n")
        if not text:
            raise ToolError("insert_text is empty.", "Give the text to insert.")
        lines = mem_lines(p)
        k = len(lines) if command.strip().lower() == "append" or int(insert_line) < 0 else int(insert_line)
        if k > len(lines):
            raise ToolError(f"insert_line {k} is past the end of {p} ({len(lines)} lines).", "Use -1 to append.")
        lines[k:k] = text.split("\n")
        mem_put(p, mem_join(lines))
        return J({"status": "ok", "path": p, "lines": len(lines), "inserted_after": k})
    if cmd == "delete":
        p = mem_path(path, folder_ok=True)
        gone = [k for k in MEMORY if k in (p, p + ".md") or k.startswith(p + "/")]
        if not gone:
            raise ToolError(f"No memory file or folder {p}.", f"Files: {sorted(MEMORY)[:10]}")
        for k in gone:
            del MEMORY[k]
        return J({"status": "ok", "deleted": sorted(gone)})
    if cmd == "rename":
        src = mem_path(old_path or path, folder_ok=True)
        if not new_path:
            raise ToolError("new_path is missing.", 'memory(command="rename", old_path="/memories/a.md", new_path="/memories/b.md")')
        if src in MEMORY or src + ".md" in MEMORY:
            f = src if src in MEMORY else src + ".md"
            dst = mem_file(new_path)
            if dst in MEMORY:
                raise ToolError(f"{dst} already exists.", "Delete it first or pick another name.")
            MEMORY[dst] = MEMORY.pop(f)
            return J({"status": "ok", "renamed": {f: dst}})
        moved = {k: mem_path(new_path, folder_ok=True) + k[len(src):] for k in MEMORY if k.startswith(src + "/")}
        if not moved:
            raise ToolError(f"No memory file or folder {src}.", f"Files: {sorted(MEMORY)[:10]}")
        if any(d in MEMORY for d in moved.values()):
            raise ToolError("The destination already has files with those names.", "Pick another folder name.")
        for k, d in moved.items():
            MEMORY[d] = MEMORY.pop(k)
        return J({"status": "ok", "renamed": moved})
    raise ToolError(f"Unknown command {command!r}.", "Use view, create, str_replace, insert, delete or rename.")


# ---------- extra tools (WORKBENCH_TOOLS=all) ----------
@tool("orient", guard=False)
def orient(root_dir: str = "", force: bool = False) -> str:
    """Project overview: OS, shell, tools on PATH, top-level files, project type, main doc, commands from docs, git state.
    Call at most once, and only when the user named a project folder; pass it as root_dir."""
    if root_dir and not re.search(r"[\\/:~.]", root_dir) and not Path(norm(root_dir)).expanduser().is_dir():
        root_dir = ""  # the model passed task text instead of a folder
    r = Path(norm(root_dir or (os.environ.get("WORKBENCH_ROOTS", "").split(os.pathsep)[0] or "."))).expanduser()
    if STATE["oriented"] and not force and (not root_dir or r.resolve() == STATE["root"]):
        return J({"status": "ok", "note": "Already oriented. Use recap() for what you did. force=true to redo.", "root": str(STATE["root"])})
    if not r.is_dir():
        s = suggest(r)
        raise ToolError(f"Folder not found: {r}", f"Did you mean: {s}" if s else "Pass the folder exactly as the user wrote it.")
    r = r.resolve()
    if r == Path(r.anchor) or r == Path.home().resolve():
        raise ToolError(f"Refusing {r} as a workspace.", "Pass a specific project folder.")
    STATE.update(root=r, start=time.time(), oriented=True)
    READ_CACHE.clear()
    load_task()
    entries = sorted(r.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    names = {p.name.lower(): p for p in entries}
    docs, first = [], None
    for dname in DOC_ORDER:
        p = names.get(dname.lower())
        if p and p.is_file():
            t = p.read_text(encoding="utf-8", errors="replace")
            docs.append(t)
            if first is None:
                first = {"file": p.name, "content": t if len(t) <= 5000 else t[:5000] + f"…[{len(t)} chars; read() for the rest]"}
    cmds: list[str] = []
    for t in docs:
        for block in re.findall(r"```[a-zA-Z]*\n(.*?)```", t, flags=re.S):
            for line in block.splitlines():
                s = re.sub(r"^(PS>|\$|>)\s*", "", line.strip())
                if s.lower().startswith(CMD_PREFIXES) and s not in cmds:
                    cmds.append(s)
    ci = [rel(f) for pat in (".github/workflows/*.y*ml", ".gitlab-ci.yml", "azure-pipelines.yml", "Jenkinsfile")
          for f in globmod.glob(str(r / pat))]
    git = None
    if (r / ".git").exists() and shutil.which("git"):
        gitf = lambda *a: subprocess.run(["git", *a], cwd=r, capture_output=True, text=True, timeout=15).stdout.strip()
        try:
            git = {"branch": gitf("rev-parse", "--abbrev-ref", "HEAD") or None,
                   "dirty_files": len(gitf("status", "--porcelain").splitlines())}
        except (OSError, subprocess.SubprocessError):
            git = None
    sh, shell_note = detect_shell()
    return J({"status": "ok", "root": str(r), "os": "windows" if IS_WIN else sys.platform, "shell": sh, "shell_note": shell_note,
              "on_path": [t for t in PROBE if shutil.which(t)], "search": "ripgrep" if find_rg() else "python fallback (install ripgrep)",
              "top_level": [("[D] " if p.is_dir() else "") + p.name for p in entries[:60]] + ([f"…{len(entries) - 60} more"] if len(entries) > 60 else []),
              "project_types": sorted({v for k, v in MARKERS.items() if k.lower() in names}),
              "verify": VERIFY or None, "primary_doc": first, "commands_in_docs": cmds[:25], "ci_files": ci, "git": git})


@tool("ls", guard=False)
def ls(path: str = ".", depth: int = 1, pattern: str = "*") -> str:
    """List a folder (depth 1-3) with sizes. pattern is a glob on names, e.g. *.zip."""
    base = resolve(path)
    depth, rows, cap = max(1, min(int(depth), 3)), [], 150

    def walk(d: Path, lvl: int):
        try:
            items = sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for p in items:
            if len(rows) >= cap:
                return
            if p.is_dir():
                if lvl > 1 and p.name in SKIP_DIRS:
                    continue
                if fnmatch.fnmatch(p.name, pattern):
                    rows.append(f"{'  ' * (lvl - 1)}[D] {p.name}/")
                if lvl < depth:
                    walk(p, lvl + 1)
            elif fnmatch.fnmatch(p.name, pattern):
                st = p.stat()
                rows.append(f"{'  ' * (lvl - 1)}{p.name}  {st.st_size}b {iso(st.st_mtime)[5:16]}")

    walk(base, 1)
    return f"{rel(base)}\n" + "\n".join(rows) + (f"\n…capped at {cap}; narrow with pattern or a subfolder" if len(rows) >= cap else "")


@tool("run_many", mutates=True)
def run_many(commands: list[str] | str, stop_on_error: bool = True, cwd: str = "", shell: str = "") -> str:
    """Run several commands in order in ONE call; stops at the first failure unless stop_on_error=false.
    If one is still running, returns running: wait(job_id), then run_many the rest."""
    base = resolve(cwd) if cwd else root()
    cmds, results = as_list(commands), []
    for i, c in enumerate(cmds):
        rep = job_report(start_job(c, base, shell, 1800), WAIT_S)
        slim = {k: rep[k] for k in ("status", "exit_code", "cmd", "job_id", "elapsed_s", "errors", "next", "note") if k in rep}
        slim["tail"] = rep.get("tail", [])[-4:] if rep["status"] == "success" else rep.get("tail", [])[-12:]
        results.append(slim)
        if rep["status"] == "running":
            return J({"status": "running", "done": i, "remaining": cmds[i + 1:], "results": results})
        if rep["status"] != "success" and stop_on_error:
            return J({"status": "failed", "stopped_at": i + 1, "of": len(cmds), "not_run": cmds[i + 1:], "results": results})
    return J({"status": "success", "ran": len(cmds), "results": results})


@tool("read_log", guard=False)
def read_log(job_id: int, last_lines: int = 60, grep: str = "") -> str:
    """More output from a job. grep is a case-insensitive regex filter."""
    job = JOBS.get(int(job_id))
    if not job:
        raise ToolError(f"No job {job_id}.", f"Known jobs: {list(JOBS)}")
    lines = job["log"].read_text(encoding="utf-8", errors="replace").splitlines()
    if grep:
        try:
            rx = re.compile(grep, re.I)
        except re.error:
            rx = re.compile(re.escape(grep), re.I)
        lines = [l for l in lines if rx.search(l)]
    return "\n".join(clip(l, 240) for l in lines[-max(1, int(last_lines)):])


# ---------- helper-model digest (WORKBENCH_LLM_URL) ----------
def llm(prompt: str, max_tokens: int = 700) -> str:
    import urllib.request
    url = LLM_URL if LLM_URL.endswith("/chat/completions") else (LLM_URL if LLM_URL.endswith("/v1") else LLM_URL + "/v1") + "/chat/completions"
    body: dict = {"messages": [{"role": "system", "content": "You extract facts from text for a coding agent. Be brief and exact. Cite source:line."},
                               {"role": "user", "content": ("/no_think\n" if "qwen" in LLM_MODEL.lower() else "") + prompt}],
                  "temperature": 0.1, "max_tokens": max_tokens, "stream": False}
    if LLM_MODEL:
        body["model"] = LLM_MODEL
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except OSError as e:
        raise ToolError(f"Helper model unreachable at {url}: {e}", "Start the LM Studio server, or read the text with read instead.")
    text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


@tool("digest", guard=False)
def digest(question: str, paths: list[str] | str, start_line: int = 1, max_lines: int = 4000) -> str:
    """Ask about large files or command output WITHOUT loading them into your context. A helper model reads them in
    its own context and returns only the answer, citing source:line. "job:N" means the output of command N.
    Example: digest(question="Why did the build fail? Give file:line of the first error.", paths="job:3")
    Check the cited lines with read before you edit."""
    chunks, cur, size, total = [], [], 0, 0
    for raw in as_list(paths):
        p, label = open_target(raw)
        d = Doc(p)
        s = max(0, min(d.real + start_line if start_line < 0 else start_line - 1, d.real))
        for i in range(s, min(d.real, s + max(1, int(max_lines)))):
            row = clip(f"{label}:{i + 1}| {d.lines[i]}", 400)
            if cur and size + len(row) > 12000:
                chunks.append("\n".join(cur))
                cur, size = [], 0
            cur.append(row)
            size += len(row) + 1
            total += 1
    if cur:
        chunks.append("\n".join(cur))
    if not chunks:
        raise ToolError("Nothing to read.", "Check paths and start_line.")
    if len(chunks) > 8:
        raise ToolError(f"Too much text ({total} lines, {len(chunks)} chunks).", "Narrow with start_line/max_lines or fewer paths.")
    found = []
    for ch in chunks:
        ans = llm(f"Question: {question}\n\nText (each line starts with source:line|):\n{ch}\n\n"
                  "Reply with only the facts from this text that answer the question, citing source:line. "
                  "If nothing here is relevant, reply NONE.")
        if ans and not ans.lstrip().upper().startswith("NONE"):
            found.append(ans)
    if not found:
        answer = "Nothing in the text answers the question."
    elif len(found) == 1:
        answer = found[0]
    else:
        answer = llm(f"Question: {question}\n\nFindings from parts of the text:\n" + "\n---\n".join(found)
                     + "\n\nCombine them into one short answer. Keep the source:line citations.")
    return J({"status": "ok", "answer": clip(answer, 3000), "lines_read": total, "chunks": len(chunks),
              "note": "From a helper model: check the cited lines with read before editing."})


# ---------- dev tools: build, test, gpu, download, includes ----------
def q(s) -> str:
    return '"' + str(s).replace('"', "") + '"'


MSVC_DIAG = re.compile(r"^\s*(?:\d+>)?(?P<file>(?:[A-Za-z]:)?[^():*?\"<>|]+?)\((?P<line>\d+)(?:,(?P<col>\d+))?\)\s*:\s*"
                       r"(?P<sev>fatal error|error|warning)\s+(?P<code>[A-Za-z]+\d+)\s*:\s*(?P<msg>.*?)(?:\s*\[[^\]]*\])?\s*$")
GCC_DIAG = re.compile(r"^\s*(?P<file>(?:[A-Za-z]:)?[^:\n]+?):(?P<line>\d+):(?:(?P<col>\d+):)?\s*"
                      r"(?P<sev>fatal error|error|warning):\s*(?P<msg>.*?)\s*$")
LINK_DIAG = re.compile(r"^\s*(?:\d+>)?(?P<file>[^\s:()]+)\s*:\s*(?:fatal )?error\s+(?P<code>[A-Za-z]+\d+)\s*:\s*(?P<msg>.*?)\s*$")


def _diag_file(f: str) -> str:
    f = f.strip()
    try:
        p = Path(f)
        if p.is_absolute() and STATE["root"] and inside(p.resolve(), [STATE["root"]]):
            return rel(p.resolve())
    except (OSError, ValueError):
        pass
    return f.replace("\\", "/")


def parse_diagnostics(log: Path, limit: int = 12) -> list[dict]:
    """Compiler/linker ERRORS from a job log as {file,line,col,code,msg}. Order is kept: the first error is usually the cause."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out: list[dict] = []
    seen: set = set()
    total = 0
    for raw in text.splitlines():
        line = raw.strip()
        if "error" not in line.lower():
            continue
        m = MSVC_DIAG.match(line) or GCC_DIAG.match(line)
        d = None
        if m and m.group("sev") != "warning":
            d = {"file": _diag_file(m.group("file")), "line": int(m.group("line"))}
            if m.group("col"):
                d["col"] = int(m.group("col"))
            if "code" in m.groupdict() and m.groupdict().get("code"):
                d["code"] = m.group("code")
            d["msg"] = clip(m.group("msg"), 220)
        else:
            m = LINK_DIAG.match(line)
            if m:
                d = {"file": _diag_file(m.group("file")), "code": m.group("code"), "msg": clip(m.group("msg"), 220)}
        if not d:
            continue
        key = (d["file"], d.get("line"), d.get("code"), d["msg"])
        if key in seen:
            continue
        seen.add(key)
        total += 1
        if len(out) < limit:
            out.append(d)
    if total > len(out):
        out.append({"more": total - len(out), "hint": "fix the first errors and rebuild; later ones are often knock-on errors"})
    return out


def find_build_dir(base: Path) -> Path | None:
    for pat in ("build", "build*", "cmake-build-*", "out/build/*", "out/*"):
        for h in sorted(globmod.glob(str(base / pat))):
            if (Path(h) / "CMakeCache.txt").is_file():
                return Path(h)
    return None


@tool("build", mutates=True)
def build(target: str = "", config: str = "", build_dir: str = "", clean_first: bool = False, command: str = "",
          cwd: str = "", shell: str = "", timeout_s: int = 1800) -> str:
    """Build the project and return PARSED compiler/linker errors: diagnostics=[{file,line,col,code,msg}].
    - No arguments: runs the WORKBENCH_VERIFY command if one is set, otherwise CMake (configures first if there is no build folder).
    - target="foo" builds one CMake target; config="Release" picks the configuration (default Debug on Windows).
    - command="..." builds any other way (make, msbuild, cl ...); errors are still parsed.
    If status is running, call wait(job_id); the parsed errors arrive with the final result."""
    base = resolve(cwd) if cwd else root()
    if command.strip():
        cmd = command.strip()
    elif VERIFY and not (target or config or build_dir or clean_first):
        cmd = VERIFY
    else:
        bd = resolve(build_dir, must_exist=False) if build_dir else find_build_dir(base)
        if not (base / "CMakeLists.txt").is_file() and not (bd and bd.is_dir()):
            raise ToolError("No CMakeLists.txt and no CMake build folder here.",
                            "For other build systems pass command=\"...\" (e.g. command=\"make\" or command=\"cl /EHsc a.cpp\").")
        steps = []
        if not bd or not (bd / "CMakeCache.txt").is_file():
            bd = bd or (base / "build")
            steps.append(f"cmake -S {q(base)} -B {q(bd)}")
        cfg = config or ("Debug" if IS_WIN else "")
        b = f"cmake --build {q(bd)} --parallel"
        if cfg:
            b += f" --config {cfg}"
        if target:
            b += f" --target {target}"
        if clean_first:
            b += " --clean-first"
        steps.append(b)
        cmd = " && ".join(steps)
    return J(job_report(start_job(cmd, base, shell, int(timeout_s)), WAIT_S))


def parse_ctest(log: Path) -> dict:
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    res: dict = {}
    m = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", text)
    if m:
        res = {"total": int(m.group(3)), "failed": int(m.group(2)), "passed": int(m.group(3)) - int(m.group(2))}
    i = text.find("The following tests FAILED:")
    if i >= 0:
        res["failed_tests"] = [f"{n} ({why})" for n, why in re.findall(r"^\s*\d+\s*-\s*(\S+)\s*\(([^)]+)\)", text[i:], re.M)][:15]
    if "No tests were found" in text:
        res["note"] = "ctest found no tests. Is enable_testing()/add_test() in CMakeLists.txt, and is the build folder right?"
    return res


@tool("test", mutates=True)
def test(filter: str = "", config: str = "", build_dir: str = "", command: str = "", cwd: str = "", shell: str = "",
         timeout_s: int = 1800) -> str:
    """Run the tests and return pass/fail counts and failing test names (ctest) with the failure output in tail.
    - No arguments: ctest in the CMake build folder. filter="name" runs tests matching that regex.
    - command="pytest -x -q" (or any test command) runs that instead.
    Does not rebuild: call build first."""
    base = resolve(cwd) if cwd else root()
    if command.strip():
        cmd = command.strip()
    else:
        bd = resolve(build_dir, must_exist=False) if build_dir else find_build_dir(base)
        if not bd or not bd.is_dir():
            raise ToolError("No CMake build folder found.", "Run build() first, pass build_dir=..., or pass command=\"...\".")
        cfg = config or ("Debug" if IS_WIN else "")
        cmd = f"ctest --test-dir {q(bd)} --output-on-failure" + (f" -C {cfg}" if cfg else "") + (f" -R {q(filter)}" if filter else "")
    job = start_job(cmd, base, shell, int(timeout_s))
    rep = job_report(job, WAIT_S)
    if rep["status"] != "running" and "ctest" in cmd:
        t = parse_ctest(job["log"])
        if t:
            rep["tests"] = t
    return J(rep)


def nvsmi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        for c in (r"C:\Windows\System32\nvidia-smi.exe", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
            if Path(c).is_file():
                return c
    return exe


def _num(s: str):
    try:
        return float(s)
    except ValueError:
        return None


@tool("gpu", guard=False)
def gpu(model_gb: float = 0.0, headroom_mb: int = 1024) -> str:
    """Live NVIDIA GPU state: VRAM total/used/free, temperature, utilisation, power, and the processes using VRAM.
    Pass model_gb=<size of the model file in GB> to get fits=true/false. headroom_mb is reserved for the KV cache
    and compute buffers (default 1024; raise it for long contexts). VRAM used by other programs counts, so run this
    right before loading a model."""
    exe = nvsmi()
    if not exe:
        raise ToolError("nvidia-smi not found.", "Install the NVIDIA driver, or add nvidia-smi to PATH.")
    try:
        r = subprocess.run([exe, "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu,power.draw,driver_version",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ToolError("nvidia-smi timed out.", "The driver may be busy or hung; try again.")
    if r.returncode != 0 or not r.stdout.strip():
        raise ToolError("nvidia-smi failed: " + clip((r.stderr or r.stdout).strip(), 200), "Check that the NVIDIA driver is loaded.")
    gpus = []
    for line in r.stdout.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 9:
            continue
        g = {"index": int(f[0]) if f[0].isdigit() else f[0], "name": f[1], "vram_total_mb": _num(f[2]), "vram_used_mb": _num(f[3]),
             "vram_free_mb": _num(f[4]), "temp_c": _num(f[5]), "util_pct": _num(f[6]), "power_w": _num(f[7]), "driver": f[8]}
        if model_gb and g["vram_free_mb"] is not None:
            need = model_gb * 1024 + headroom_mb
            g["model_need_mb"] = round(need)
            g["fits"] = g["vram_free_mb"] >= need
            if not g["fits"]:
                g["short_by_mb"] = round(need - g["vram_free_mb"])
        gpus.append(g)
    procs = []
    try:
        p = subprocess.run([exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
        for line in p.stdout.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 3:
                procs.append({"pid": f[0], "name": re.split(r"[\\/]", f[1])[-1], "vram_mb": _num(f[2])})
    except (OSError, subprocess.SubprocessError):
        pass
    res: dict = {"status": "ok", "type": "MEASURED", "gpus": gpus, "processes": procs[:10]}
    if model_gb:
        res["note"] = "fits = free VRAM >= model_gb*1024 + headroom_mb. Partial offload (fewer GPU layers) can still work when fits=false."
    if IS_WIN and not procs:
        res["processes_note"] = "Windows (WDDM) often hides per-process VRAM; check Task Manager > GPU if free VRAM looks low."
    return J(res)


DOWNLOADS: dict[int, dict] = {}
_dl_ids = itertools.count(1)


def _dl_progress(d: dict) -> dict:
    done, total = d["done"], d["total"]
    el = max(time.time() - d["t0"], 0.001)
    speed = d["session_bytes"] / el
    out = {"download_id": d["id"], "file": rel(d["dest"]), "done_mb": round(done / 1048576, 1)}
    if total:
        out["total_mb"] = round(total / 1048576, 1)
        out["pct"] = round(done * 100 / total, 1)
        if speed > 1:
            out["eta_s"] = round((total - done) / speed)
    out["speed_mb_s"] = round(speed / 1048576, 2)
    return out


def _dl_worker(d: dict) -> None:
    import urllib.error
    import urllib.request
    part: Path = d["part"]
    try:
        tok = os.environ.get("HF_TOKEN", "").strip()
        use_auth = bool(tok) and re.match(r"^https://([\w-]+\.)*huggingface\.co/", d["url"]) is not None
        last_err = ""
        for attempt in range(6):
            done = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(d["url"], headers={"User-Agent": "workbench-mcp/1.0"})
            if done:
                req.add_header("Range", f"bytes={done}-")
            if use_auth:  # unredirected: the token is not forwarded to the CDN host after a redirect
                req.add_unredirected_header("Authorization", "Bearer " + tok)
            try:
                resp = urllib.request.urlopen(req, timeout=60)
            except urllib.error.HTTPError as e:
                if e.code == 416 and done:
                    m = re.search(r"/(\d+)\s*$", e.headers.get("Content-Range", ""))
                    if m and int(m.group(1)) == done:
                        d["total"] = done
                        break  # already complete
                    part.unlink(missing_ok=True)  # the partial file does not match the server's file: start over
                    continue
                if e.code in (401, 403):
                    raise RuntimeError(f"HTTP {e.code}: access denied. Gated model? Set HF_TOKEN in the MCP env, or check the URL.")
                if e.code == 404:
                    raise RuntimeError("HTTP 404: URL not found.")
                last_err = f"HTTP {e.code}"
                time.sleep(min(2 ** attempt, 20))
                continue
            except OSError as e:
                last_err = str(e)
                time.sleep(min(2 ** attempt, 20))
                continue
            with resp:
                status = getattr(resp, "status", 200)
                clen = int(resp.headers.get("Content-Length") or 0)
                if status == 206:
                    m = re.search(r"/(\d+)\s*$", resp.headers.get("Content-Range", ""))
                    total = int(m.group(1)) if m else (done + clen if clen else 0)
                    mode = "ab"
                else:
                    total, done, mode = clen, 0, "wb"  # server ignored Range: restart from zero
                d["total"] = total
                if total:
                    free = shutil.disk_usage(part.parent).free
                    need = total - done
                    if need + 100 * 1048576 > free:
                        raise RuntimeError(f"Not enough disk space: need {need / 1073741824:.2f} GB more, "
                                           f"{free / 1073741824:.2f} GB free on that drive.")
                part.parent.mkdir(parents=True, exist_ok=True)
                d["done"] = done
                try:
                    with open(part, mode) as f:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
                            d["done"] += len(chunk)
                            d["session_bytes"] += len(chunk)
                except Exception as e:  # dropped connection: keep the partial file and retry with Range
                    last_err = f"{type(e).__name__}: {e}"
                    time.sleep(min(2 ** attempt, 20))
                    continue
            if not total or part.stat().st_size >= total:
                break
        else:
            raise RuntimeError(f"Gave up after 6 attempts ({last_err}). Partial file kept; call download again to resume.")
        size = part.stat().st_size
        if d["total"] and size != d["total"]:
            raise RuntimeError(f"Incomplete: {size} of {d['total']} bytes. Call download again to resume.")
        if d["sha256"]:
            d["state"] = "verifying"
            h = hashlib.sha256()
            with open(part, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            if h.hexdigest().lower() != d["sha256"].lower():
                part.unlink(missing_ok=True)
                raise RuntimeError(f"sha256 mismatch: expected {d['sha256']}, got {h.hexdigest()}. The partial file was deleted.")
        os.replace(part, d["dest"])
        d["done"] = d["total"] = d["dest"].stat().st_size
        d["state"] = "done"
    except Exception as e:
        d["state"] = "failed"
        d["error"] = f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)
    finally:
        d["event"].set()


@tool("download", mutates=True, guard=False)
def download(url: str = "", dest: str = "", download_id: int = 0, sha256: str = "", overwrite: bool = False) -> str:
    """Download a big file (e.g. a .gguf model) with RESUME, progress and a disk-space check. Runs in the background.
    - Start/resume: download(url="https://.../model.gguf", dest="models/model.gguf")  (same call again resumes a partial file)
    - Check progress: download(download_id=N)
    dest must be inside the allowed workspace folders. sha256 (optional) verifies the finished file.
    Hugging Face: set HF_TOKEN in the MCP env for gated models. Status is running | success | failed."""
    if download_id:
        d = DOWNLOADS.get(int(download_id))
        if not d:
            raise ToolError(f"No download {download_id}.", f"Known downloads: {list(DOWNLOADS)}")
    else:
        if not re.match(r"^https?://", url.strip(), re.I):
            raise ToolError("url must start with http:// or https://", "download(url=\"https://...\", dest=\"models/x.gguf\")")
        url = url.strip()
        name = Path(re.sub(r"[?#].*$", "", url)).name or "download.bin"
        target = resolve(dest, must_exist=False) if dest else root() / name
        if target.is_dir():
            target = target / name
        for old in DOWNLOADS.values():
            if old["dest"] == target and old["state"] in ("running", "verifying"):
                d = old
                break
        else:
            if target.exists() and not overwrite:
                return J({"status": "success", "file": rel(target), "mb": round(target.stat().st_size / 1048576, 1),
                          "note": "File already exists; nothing downloaded. overwrite=true to replace it."})
            d = {"id": next(_dl_ids), "url": url, "dest": target, "part": target.with_name(target.name + ".part"), "done": 0, "total": 0,
                 "session_bytes": 0, "t0": time.time(), "state": "running", "error": "", "sha256": sha256.strip(),
                 "event": threading.Event()}
            if overwrite:
                target.unlink(missing_ok=True)
            DOWNLOADS[d["id"]] = d
            threading.Thread(target=_dl_worker, args=(d,), daemon=True).start()
    d["event"].wait(WAIT_S)
    if d["state"] == "done":
        return J({"status": "success", "file": rel(d["dest"]), "mb": round(d["done"] / 1048576, 1), "download_id": d["id"],
                  "elapsed_s": round(time.time() - d["t0"])})
    if d["state"] == "failed":
        res = {"status": "failed", "error": d["error"], "download_id": d["id"], **_dl_progress(d)}
        res["hint"] = "A partial .part file is kept. Fix the cause, then call download again with the same url and dest to resume."
        return J(res)
    return J({"status": "running", **_dl_progress(d), "next": f"download(download_id={d['id']})"})


INC_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
_CDB: dict = {"key": None, "dirs": [], "path": None}
_INC_OPT = re.compile(r'(?:^|\s)(?:-I|/I|-isystem|/external:I)\s*("[^"]+"|\S+)')


def cdb_dirs() -> tuple[list[Path], str | None]:
    """Include directories collected from compile_commands.json (CMake: -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)."""
    r = root()
    cands = [r / "compile_commands.json", r / "build" / "compile_commands.json"] + [Path(p) for p in sorted(globmod.glob(str(r / "*" / "compile_commands.json")))]
    path = next((c for c in cands if c.is_file()), None)
    if not path:
        return [], None
    key = (str(path), path.stat().st_mtime_ns)
    if _CDB["key"] == key:
        return _CDB["dirs"], _CDB["path"]
    dirs: dict[str, Path] = {}
    try:
        for e in json.loads(path.read_text(encoding="utf-8", errors="replace")):
            cmd = e.get("command") or " ".join(e.get("arguments") or [])
            for m in _INC_OPT.finditer(cmd):
                p = Path(m.group(1).strip('"'))
                p = p if p.is_absolute() else Path(e.get("directory", r)) / p
                dirs.setdefault(str(p), p)
    except (OSError, ValueError, AttributeError):
        pass
    _CDB.update(key=key, dirs=list(dirs.values()), path=rel(path))
    return _CDB["dirs"], _CDB["path"]


def resolve_include(inc: str, quote: str, src: Path, dirs: list[Path]) -> Path | None:
    cands = ([src.parent / inc] if quote == '"' else []) + [d / inc for d in dirs] + [root() / inc, root() / "include" / inc, root() / "src" / inc]
    for c in cands:
        try:
            if c.is_file():
                return c.resolve()
        except OSError:
            continue
    return None


@tool("includes", guard=False)
def includes(path: str, direction: str = "both", depth: int = 1, max_rows: int = 40) -> str:
    """#include graph for one file. direction="out": what it includes; "in": which files include it (depth 2-3 =
    transitively, i.e. everything a header change can affect); "both" (default). Uses include folders from
    compile_commands.json when present. Heuristic text scan, not a compiler: macros and generated headers can be missed."""
    target = resolve(path)
    if target.is_dir():
        raise ToolError(f"{rel(target)} is a folder.", "Give a header or source file.")
    dirs, cdb = cdb_dirs()
    depth, max_rows = max(1, min(int(depth), 3)), max(5, min(int(max_rows), 100))
    direction = direction.strip().lower()
    res: dict = {"status": "ok", "file": rel(target), "compile_commands": cdb or None}
    if not cdb:
        res["tip"] = "No compile_commands.json: include paths are guessed. Create it with cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON."
    if direction in ("both", "out"):
        out, system = [], []
        for i, l in enumerate(Doc(target).lines, 1):
            m = INC_RE.match(l)
            if not m:
                continue
            r = resolve_include(m.group(2), m.group(1), target, dirs)
            if r:
                out.append(f"{i}: {m.group(2)} -> {rel(r)}")
            elif m.group(1) == '"':
                out.append(f"{i}: {m.group(2)} -> NOT FOUND")
            else:
                system.append(m.group(2))
        res["includes"] = out[:max_rows]
        if system:
            res["system_or_external"] = system[:max_rows]
    if direction in ("both", "in"):
        base, seen, frontier, rows = root(), {target}, [target], []
        for lvl in range(1, depth + 1):
            nxt = []
            for t in frontier:
                for f, ln, text in word_hits(base, t.name, cap=400):
                    m = INC_RE.match(text)
                    if not m:
                        continue
                    fp = Path(f).resolve()
                    if fp in seen:
                        continue
                    hit = resolve_include(m.group(2), m.group(1), fp, dirs)
                    inc = m.group(2).replace("\\", "/").lstrip("./")
                    if not (hit == t if hit else t.as_posix().endswith("/" + inc) or t.name == inc):
                        continue
                    seen.add(fp)
                    nxt.append(fp)
                    rows.append(f"d{lvl} {rel(fp)}:{ln}")
            frontier = nxt
        rows.sort()
        res["included_by"] = rows[:max_rows]
        if len(rows) > max_rows:
            res["included_by_more"] = len(rows) - max_rows
    return J(res)


# ---------- Exa hosted MCP (keyless web search / fetch) ----------
_EXA_URL = "https://mcp.exa.ai/mcp"
_EXA_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_EXA = {"session": None, "id": 0, "lock": threading.Lock()}


def _exa_headers(session: str | None = None) -> dict[str, str]:
    h = {
        "User-Agent": _EXA_UA,
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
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
    """POST one JSON-RPC message to Exa MCP. Returns (session_id, parsed messages, raw)."""
    import urllib.error
    import urllib.request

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
            f"Exa MCP HTTP {e.code}: {clip(err_body, 240)}",
            "Retry shortly, or set EXA_API_KEY for higher limits (https://dashboard.exa.ai/api-keys).",
        ) from None
    except Exception as e:
        raise ToolError(
            f"Exa MCP unreachable: {type(e).__name__}: {e}",
            "Check internet access. Keyless MCP needs a browser-like User-Agent (already set). "
            "Optional: set EXA_API_KEY and retry.",
        ) from None


def _exa_ensure() -> str:
    """Initialize an Exa MCP session if needed; return session id."""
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
                    "clientInfo": {"name": "workbench-exa", "version": "1.0.0"},
                },
            },
            None,
        )
        if not sid:
            raise ToolError(
                "Exa MCP returned no mcp-session-id.",
                "Retry; if it keeps failing, set EXA_API_KEY.",
            )
        try:
            _exa_http({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, sid)
        except ToolError:
            pass
        _EXA["session"] = sid
        if msgs and "error" in msgs[0]:
            _EXA["session"] = None
            raise ToolError(
                f"Exa initialize error: {msgs[0]['error']}",
                "Retry or set EXA_API_KEY.",
            )
        return sid


def _exa_reset():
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
    """Call an Exa MCP tool; retry once after session reset on failure."""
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
                raise ToolError(
                    f"Empty Exa response for {tool_name}.",
                    "Retry; if Cloudflare blocks you, set EXA_API_KEY. Raw: " + clip(raw, 120),
                )
            msg = msgs[-1]
            if "error" in msg:
                raise ToolError(
                    f"Exa {tool_name} error: {msg['error']}",
                    "Retry or set EXA_API_KEY at https://dashboard.exa.ai/api-keys.",
                )
            return _exa_tool_result_text(msg)
        except ToolError as e:
            last_err = e
            _exa_reset()
            if attempt == 0:
                continue
            raise
    raise ToolError(str(last_err or "Exa call failed"), "Retry or set EXA_API_KEY.")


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
            "snippet": clip(" ".join(snip_lines), 320),
        })
        if len(hits) >= limit:
            break
    return hits


@tool("web_search", guard=False)
def web_search(query: str, objective: str = "", num_results: int = 5) -> str:
    """Search the live web via Exa for current facts, docs, news, prices, people, or companies.
    Prefer this over inventing URLs or guessing with curl. Describe the ideal page, not keywords
    (e.g. "official Exa AI search API documentation" not "Exa API").
    Optional objective steers ranking; num_results caps how many hits to keep (default 5)."""
    q = (query or "").strip()
    if not q:
        raise ToolError("query is required.", 'web_search(query="official page describing ...")')
    obj = (objective or "").strip() or (
        f"Find current, authoritative pages that answer: {q}. "
        "Prefer primary/official sources; exclude thin SEO farms."
    )
    n = max(1, min(int(num_results or 5), 10))
    raw = _exa_call("web_search_exa", {"query": q, "objective": obj, "numResults": n})
    hits = _exa_parse_hits(raw, limit=n)
    if hits:
        return J({"status": "success", "query": q, "count": len(hits), "results": hits,
                  "note": "Use web_fetch(urls=[...]) if a snippet is too short."})
    return J({"status": "success", "query": q, "count": 0, "results": [],
              "raw": clip(raw, MAX_OUT - 120),
              "note": "Could not parse Title/URL blocks; raw Exa text included."})


@tool("web_fetch", guard=False)
def web_fetch(urls: list[str] | str, max_characters: int = 3000) -> str:
    """Fetch clean page text for known URL(s) via Exa. Use after web_search when snippets are thin,
    or when Thomas already gave exact URLs. Pass one URL or urls=[...]. Prefer this over curl for research."""
    ulist = [u.strip() for u in as_list(urls) if u and str(u).strip()]
    if not ulist:
        raise ToolError("urls is required.", 'web_fetch(urls=["https://example.com/page"])')
    bad = [u for u in ulist if not re.match(r"^https?://", u, re.I)]
    if bad:
        raise ToolError(f"Not an http(s) URL: {bad[0]!r}", "Pass full https://... URLs from web_search or the user.")
    cap = max(500, min(int(max_characters or 3000), 8000))
    raw = _exa_call("web_fetch_exa", {"urls": ulist, "maxCharacters": cap})
    hits = _exa_parse_hits(raw, limit=len(ulist))
    if hits:
        return J({"status": "success", "count": len(hits), "pages": hits})
    return J({"status": "success", "count": len(ulist), "urls": ulist, "text": clip(raw, MAX_OUT - 100)})


LEAN = ("read", "search", "symbol", "edit", "write", "run", "wait", "bench", "check", "recap", "memory",
        "build", "gpu", "download", "web_search", "web_fetch")


def register() -> None:
    want = os.environ.get("WORKBENCH_TOOLS", "lean").strip().lower()
    names: list[str] = []
    for tok in re.split(r"[,+\s]+", want or "lean"):
        names += list(TOOLS) if tok == "all" else list(LEAN) if tok == "lean" else ([tok] if tok else [])
    names = list(dict.fromkeys(names))
    names = [n for n in names if n != "digest"] + (["digest"] if LLM_URL else [])
    for n in names:
        if n in TOOLS and n not in ENABLED:
            mcp.tool(name=n)(TOOLS[n])
            ENABLED.add(n)


register()

if __name__ == "__main__":
    mcp.run()