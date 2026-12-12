"""Request-agnostic command-output error extractor and repeated-error detector.

Pulls exact diagnostic lines (file:line:col and error codes) from compiler,
runtime and test output, de-duplicates them, caps length, and places them at
the top of a tool result. After an edit, if the same error key recurs, tells
the model the fix did not touch the failing line and shows that source line.

No framework- or task-specific hints. Thinking stays on (this module does not
touch inference settings).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

# Caps for the tool-result view. Token budget matters more than line count.
MAX_ERRORS = 20
MAX_EXTRACT_CHARS = 3500
MAX_SOURCE_LINES = 8
RAW_TAIL_CHARS = 800
CONTEXT_LINES = 0  # source line only; no language-specific context window

ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07')
WS = re.compile(r'\s+')
PROJ_SUFFIX = re.compile(
    r'\s+\[(?=[^\]]*(?:[/\\]|\.(?:csproj|vbproj|fsproj|vcxproj|sln|proj)))[^\]]+\]\s*$',
    re.I,
)
MSBUILD_PREFIX = re.compile(r'^\s*\d+>')

# file(line[,col]): error CODE: message   — MSBuild, csc, cl, tsc --pretty false
MSBUILD = re.compile(
    r'^(?P<file>.+?)\((?P<line>\d+)(?:,(?P<col>\d+))?\)\s*:\s*'
    r'(?P<sev>fatal\s+error|error|warning)\s+'
    r'(?P<code>[A-Za-z]{0,7}\d{2,5})?\s*:?\s*'
    r'(?P<msg>.*)$',
    re.I,
)

# file:line[:col]: error: message
# file:line:col - error TS2322: message
# file:line:col: message          (go build; column required, no severity word)
UNIX = re.compile(
    r'^(?P<file>\S+?):(?P<line>\d+)(?::(?P<col>\d+))?\s*(?:[-:]\s*)?'
    r'(?:(?P<sev>fatal\s+error|error|warning|note)\s*:?\s*)?'
    r'(?P<code>TS\d{3,5}|CS\d{3,5}|C\d{3,5}|E\d{3,5}|W\d{3,5}|\[E\d{4}\])?\s*:?\s*'
    r'(?P<msg>.+)$',
    re.I,
)

RUST_HEAD = re.compile(
    # rustc always uses lowercase 'error[' / 'error:'; do not swallow 'Error:' from Node/Python.
    r'^(?P<sev>error|warning|help|note)(?:\[(?P<code>E\d{4})\])?:\s*(?P<msg>.*)$',
)
RUST_LOC = re.compile(r'^\s*-->\s+(?P<file>\S+):(?P<line>\d+):(?P<col>\d+)\s*$')

TB_START = re.compile(r'Traceback \(most recent call last\):')
TB_FILE = re.compile(r'^\s*File "(?P<file>.+)", line (?P<line>\d+)(?:, in (?P<fn>.+))?')
TB_EXC = re.compile(r'^(?P<code>[\w.]+(?:Error|Exception|Exit|Warning|Interrupt))\s*:\s*(?P<msg>.*)$')

NODE_HEADER = re.compile(r'^(?P<file>\S+):(?P<line>\d+)\s*$')
NODE_EXC = re.compile(r'^(?P<code>[\w.]*Error|[\w.]*Exception)(?::\s*(?P<msg>.*))?$')
NODE_AT = re.compile(r'^\s*at\s+(?:(?P<fn>.+?)\s+\()?(?P<file>[^()\s]+):(?P<line>\d+):(?P<col>\d+)\)?\s*$')

PYTEST_LOC = re.compile(r'^(?P<file>\S+):(?P<line>\d+):\s+(?:in\s+(?P<fn>\S+)|(?P<code>[\w.]+))\s*$')
PYTEST_E = re.compile(r'^E\s+(?:(?P<code>[\w.]+Error|[\w.]+Exception)\s*:\s*)?(?P<msg>.*)$')
PYTEST_FAILED = re.compile(
    r'^(?P<sev>FAILED|ERROR)\s+(?P<file>\S+?)(?:::(?P<test>\S+))?(?:\s+-\s+(?P<msg>.*))?$'
)

# Summaries and banners — not diagnostics.
SKIP_LINE = re.compile(
    r'(?x)'
    r'^\s*(?:===+\s*)?(?:stdout|stderr)\s*===|'
    r'^\s*===+\s*$|'
    r'^\s*Build (?:FAILED|succeeded|SUCCEEDED)\.?\s*$|'
    r'^\s*\d+\s+(Warning|Error)\(s\)\s*$|'
    r'^\s*Time Elapsed\b|'
    r'^\s*Done Building Project\b|'
    r'^\s*(?:Compiling|Checking|Downloading|Finished)\b|'
    r'^\s*Some errors have detailed explanations|'
    r'^\s*For more information about an error|'
    r'^\s*error:\s+could not compile\b|'
    r'^\s*error:\s+aborting due to\b|'
    r'^\s*error:\s+could not compile|'
    r'^\s*\d+\s+errors? generated\.|'
    r'^\s*Found \d+ errors?\b|'
    r'^\s*Node\.js v\d|'
    r'^\s*Microsoft \(R\)|'
    r'^\s*Copyright \(C\)|'
    r'^\s*short test summary info|'
    r'^\s*=+\s+(FAILURES|ERRORS|short test summary).*|'
    r'^\s*_+\s+\S|'          # pytest test-name banner
    r'^\s*\[100%\]|'
    r'^\s*[.EF]+\s+\[\s*\d+%\]|'
    r'^\s*->\s+build\s*$'
)

# "error: could not compile" already in SKIP; rust summaries without --> are skipped in try_rust.

SOURCE_EXT = re.compile(
    r'\.(?:c|cc|cpp|cxx|h|hpp|hh|cs|ts|tsx|js|jsx|mjs|cjs|py|rs|go|java|kt|kts|'
    r'm|mm|swift|rb|php|scala|fs|fsx|vb|xaml|json|toml|mod|s|asm)$',
    re.I,
)

DIAG_MSG_START = re.compile(
    r'(?ix)^(cannot|could not|undefined|undeclared|expected|mismatched|'
    r'unknown|use of|implicit|missing|type .+|argument |does not|'
    r'the type |no field|no variant|not found|redefinition|redeclared|'
    r'syntax error|fatal|failed|unresolved|unused |import |module )'
)


def strip_ansi(text: str) -> str:
    return ANSI.sub('', text or '')


def _norm_ws(s: str) -> str:
    return WS.sub(' ', (s or '').strip())


def _basename(path: Optional[str]) -> str:
    if not path:
        return ''
    p = path.replace('\\', '/').rstrip('/')
    return os.path.basename(p)


def _clean_msg(msg: str) -> str:
    return _norm_ws(PROJ_SUFFIX.sub('', msg or ''))


@dataclass
class Diagnostic:
    file: Optional[str]
    line: Optional[int]
    col: Optional[int]
    severity: str
    code: Optional[str]
    message: str
    raw: str
    key: str = field(init=False)

    def __post_init__(self) -> None:
        self.severity = (self.severity or 'error').lower()
        if self.severity.startswith('fatal'):
            self.severity = 'error'
        if self.code:
            self.code = self.code.strip('[]')
            # Compiler codes (CS0246, E0308, TS2322, C2065) are canonicalised;
            # exception names (ReferenceError, MODULE_NOT_FOUND) keep their usual form.
            if re.fullmatch(r'[A-Za-z]{0,7}\d{2,5}', self.code):
                self.code = self.code.upper()
        self.message = _clean_msg(self.message)
        self.message = re.sub(r'^(?:fatal\s+error|error|warning)\s*:\s*', '', self.message, flags=re.I)
        self.raw = _norm_ws(PROJ_SUFFIX.sub('', self.raw))
        self.raw = MSBUILD_PREFIX.sub('', self.raw).strip()
        fname = _basename(self.file).lower()
        code = self.code or ''
        # Stable across path prefixes and MSBuild project suffixes / duplication.
        stem = self.message.lower()
        stem = re.sub(r'are you missing .+?\?', '', stem)
        stem = _norm_ws(stem)[:120]
        self.key = f'{fname}|{self.line or 0}|{code}|{stem}'

    def location(self) -> str:
        if not self.file:
            return ''
        loc = _basename(self.file)
        if self.line:
            loc += f'({self.line}' + (f',{self.col}' if self.col else '') + ')'
        return loc

    def display(self) -> str:
        """Compact exact diagnostic: basename, file:line:col or file(line,col), code, message."""
        name = _basename(self.file) if self.file else ''
        msg = re.sub(r'^(?:fatal\s+error|error|warning)\s*:\s*', '', self.message, flags=re.I)
        if name and self.line is not None:
            if re.search(r'\(\d+(?:,\d+)?\)', self.raw):
                loc = f'{name}({self.line}' + (f',{self.col}' if self.col else '') + ')'
            elif self.col is not None:
                loc = f'{name}:{self.line}:{self.col}'
            else:
                loc = f'{name}:{self.line}'
            if self.code:
                kind = 'warning' if self.severity == 'warning' else 'error'
                return f'{loc}: {kind} {self.code}: {msg}'
            if re.search(r'\b(?:error|warning)\b', self.raw, re.I):
                return f'{loc}: {self.severity}: {msg}'
            return f'{loc}: {msg}'
        return self.raw or (f'{self.code}: {msg}' if self.code else msg)


def _diag(**kw) -> Diagnostic:
    return Diagnostic(
        file=kw.get('file'),
        line=int(kw['line']) if kw.get('line') else None,
        col=int(kw['col']) if kw.get('col') else None,
        severity=kw.get('sev') or kw.get('severity') or 'error',
        code=kw.get('code') or None,
        message=kw.get('msg') or kw.get('message') or '',
        raw=kw.get('raw') or '',
    )


def _is_skip(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if SKIP_LINE.search(line):
        return True
    return False


def _looks_source_path(path: str) -> bool:
    if not path:
        return False
    if SOURCE_EXT.search(path):
        return True
    # go sometimes prints `./main.go`; already covered. `file://` stripped earlier.
    return False


def _try_rust(lines: list[str], i: int) -> tuple[list[Diagnostic], int]:
    m = RUST_HEAD.match(lines[i].strip())
    if not m:
        return [], 0
    sev, code, msg = m.group('sev'), m.group('code'), m.group('msg')
    if sev.lower() in ('help', 'note'):
        return [], 0
    low = (msg or '').lower()
    if low.startswith('could not compile') or low.startswith('aborting due'):
        return [], 1
    raw = lines[i].rstrip()
    file, line, col, consumed = None, None, None, 1
    for j in range(i + 1, min(i + 8, len(lines))):
        loc = RUST_LOC.match(lines[j])
        if loc:
            file, line, col = loc.group('file'), loc.group('line'), loc.group('col')
            consumed = j - i + 1
            break
        if RUST_HEAD.match(lines[j].strip()) and j > i:
            break
    if file is None and not code:
        # A bare "error: ..." with no location and no rustc code is often a summary.
        return [], 1
    return [_diag(file=file, line=line, col=col, sev=sev, code=code, msg=msg, raw=raw)], consumed


def _try_python_tb(lines: list[str], i: int) -> tuple[list[Diagnostic], int]:
    if not TB_START.search(lines[i]):
        return [], 0
    frames = []
    j = i + 1
    while j < len(lines):
        fm = TB_FILE.match(lines[j])
        if fm:
            frames.append(fm)
            j += 1
            continue
        em = TB_EXC.match(lines[j].strip())
        if em and frames:
            last = frames[-1]
            raw = f'{last.group("file")}:{last.group("line")}: {em.group("code")}: {em.group("msg")}'.strip()
            d = _diag(
                file=last.group('file'), line=last.group('line'), col=None,
                sev='error', code=em.group('code'), msg=em.group('msg') or em.group('code'),
                raw=raw,
            )
            return [d], j - i + 1
        if TB_START.search(lines[j]) and j > i:
            break
        j += 1
        if j - i > 80:
            break
    return [], 1


def _is_internal_frame(path: str) -> bool:
    p = (path or '').replace('\\', '/').lower()
    return (
        p.startswith('node:internal') or p.startswith('node:natives')
        or '/node_modules/' in p or p.startswith('node:')
    )


def _try_node(lines: list[str], i: int) -> tuple[list[Diagnostic], int]:
    header = NODE_HEADER.match(lines[i].strip())
    # Skip node:internal header lines; the user frame is further down.
    if header and _is_internal_frame(header.group('file')):
        return [], 0
    exc_idx = None
    file, line, col = None, None, None
    consumed = 0
    if header and i + 1 < len(lines):
        # Typical: path:line / source / caret / blank / Error: ...
        file, line = header.group('file'), header.group('line')
        for j in range(i + 1, min(i + 12, len(lines))):
            if NODE_EXC.match(lines[j].strip()):
                exc_idx = j
                consumed = j - i + 1
                break
            if NODE_HEADER.match(lines[j].strip()) and j > i:
                break
    if exc_idx is None:
        em = NODE_EXC.match(lines[i].strip())
        if not em:
            return [], 0
        exc_idx = i
        consumed = 1
    # Prefer the first non-internal `at` frame; also fill in a missing column.
    start = exc_idx + 1
    for j in range(start, min(exc_idx + 20, len(lines))):
        at = NODE_AT.match(lines[j])
        if at:
            consumed = max(consumed, j - i + 1)
            pth = at.group('file')
            if _is_internal_frame(pth):
                continue
            if file is None or _basename(pth).lower() == _basename(file or '').lower():
                if file is None:
                    file, line = pth, at.group('line')
                if col is None:
                    col = at.group('col')
                break
        t = lines[j].strip()
        if (
            t.startswith('Require stack') or t.startswith('requireStack')
            or t.startswith('- ') or t.startswith('code:')
            or t in ('{', '}', ']', '[', '],') or t.endswith(',') or t.endswith('[')
        ):
            continue
        if t and not lines[j][:1].isspace() and j > exc_idx + 1:
            break
    if file is None:
        blob = '\n'.join(lines[exc_idx:exc_idx + 16])
        mstack = re.search(r'Require stack:\s*-\s+(\S+)', blob)
        if mstack:
            file, line = mstack.group(1), line or '1'
    em = NODE_EXC.match(lines[exc_idx].strip())
    if not em:
        return [], 0
    code = em.group('code')
    msg = em.group('msg') or ''
    for j in range(exc_idx, min(exc_idx + 20, len(lines))):
        cm = re.search(r"code:\s*'([A-Z0-9_]+)'", lines[j])
        if cm:
            code = cm.group(1)
            consumed = max(consumed, j - i + 1)
            break
    raw = lines[exc_idx].strip()
    if file and line:
        raw = f'{_basename(file)}:{line}' + (f':{col}' if col else '') + f': {raw}'
    return [_diag(file=file, line=line, col=col, sev='error', code=code, msg=msg or code, raw=raw)], max(consumed, 1)


def _try_pytest(lines: list[str], i: int) -> tuple[list[Diagnostic], int]:
    m = PYTEST_LOC.match(lines[i].strip())
    if m:
        file, line = m.group('file'), m.group('line')
        code = m.group('code')
        msg = ''
        consumed = 1

        def _e(line: str):
            return PYTEST_E.match(line)

        def _boundary(line: str) -> bool:
            t = line.strip()
            return bool(
                t.startswith('____') or t.startswith('====')
                or PYTEST_LOC.match(t) or PYTEST_FAILED.match(t)
            )

        if code:
            # Long form: `file:line: AssertionError` comes AFTER the E line.
            for j in range(i - 1, max(-1, i - 10), -1):
                em = _e(lines[j])
                if em:
                    code = em.group('code') or code
                    msg = em.group('msg') or msg
                    break
                if _boundary(lines[j]):
                    break
        else:
            # Short form: loc, then source, then E.
            for j in range(i + 1, min(i + 10, len(lines))):
                if _boundary(lines[j]) and not _e(lines[j]):
                    break
                em = _e(lines[j])
                if em:
                    code = em.group('code') or code
                    msg = em.group('msg') or msg
                    consumed = j - i + 1
                    break
        if not msg and code:
            msg = code
        raw = f'{_basename(file)}:{line}: {code or "FAILED"}: {msg}'.strip()
        return [_diag(file=file, line=line, sev='error', code=code, msg=msg, raw=raw)], consumed
    f = PYTEST_FAILED.match(lines[i].strip())
    if f:
        msg = (f.group('msg') or '').rstrip('.')
        raw = lines[i].strip()
        return [_diag(
            file=f.group('file'), line=None, sev='error',
            code=None, msg=msg or f.group('test') or 'FAILED', raw=raw,
        )], 1
    return [], 0


def _try_msbuild(lines: list[str], i: int) -> tuple[list[Diagnostic], int]:
    s = MSBUILD_PREFIX.sub('', lines[i]).strip()
    s = PROJ_SUFFIX.sub('', s)
    m = MSBUILD.match(s)
    if not m:
        return [], 0
    raw = lines[i].rstrip()
    return [_diag(
        file=m.group('file').strip(), line=m.group('line'), col=m.group('col'),
        sev=m.group('sev'), code=m.group('code'), msg=m.group('msg'), raw=raw,
    )], 1


def _try_unix(lines: list[str], i: int) -> tuple[list[Diagnostic], int]:
    s = lines[i].rstrip()
    # gcc "file: In function ‘main’:" is not a diagnostic.
    if re.search(r':\s*In function\b', s):
        return [], 0
    m = UNIX.match(s.strip())
    if not m:
        return [], 0
    sev = (m.group('sev') or '').lower()
    if sev == 'note':
        return [], 0
    file, line, col = m.group('file'), m.group('line'), m.group('col')
    code, msg = m.group('code'), m.group('msg') or ''
    if not sev and not code:
        # go-style: require a column and a source-looking path, and a diagnostic-ish message.
        if not col or not _looks_source_path(file):
            return [], 0
        if not (DIAG_MSG_START.match(msg) or 'error' in msg.lower()):
            return [], 0
        sev = 'error'
    if not _looks_source_path(file) and not sev:
        return [], 0
    return [_diag(file=file, line=line, col=col, sev=sev or 'error', code=code, msg=msg, raw=s)], 1


# pc3ac: a compiler/tool error that names no source file, or puts free text before "error"
# (MSBuild: "X.targets(609,9): Xaml Internal Error error WMC9999: msg [proj]", "CSC : error CS5001: msg",
# "MSBUILD : error MSB1009: msg", "foo: error: msg"). Generic CODE + message; the path, if any, is a
# build-system file, so it is not used as the error location.
GENERIC_CODED = re.compile(
    r'(?:^|[\s:])(?P<sev>fatal\s+error|error)\s+(?P<code>[A-Za-z]{1,7}\d{2,5})\s*:\s*(?P<msg>\S.*)$', re.I)
GENERIC_PLAIN = re.compile(r'^(?P<pre>[^\n]{1,200}?)\s:\s*(?P<sev>fatal error|error)\s*:\s*(?P<msg>\S.*)$')


def _try_generic(lines: list[str], i: int) -> tuple[list[Diagnostic], int]:
    s = MSBUILD_PREFIX.sub('', lines[i]).strip()
    s = PROJ_SUFFIX.sub('', s)
    m = GENERIC_CODED.search(s) or GENERIC_PLAIN.match(s)
    if not m:
        return [], 0
    if re.match(r'^\s*error:\s+(could not compile|aborting due)', s, re.I):
        return [], 0
    code = m.groupdict().get('code')
    msg = m.group('msg')
    # Shown as 'error CODE: message' (the build-system path is in the raw tail, not the error list).
    return [_diag(file=None, line=None, col=None, sev='error', code=code,
                  msg=msg, raw=(f'error {code}: {msg}' if code else f'error: {msg}'))], 1


def extract(text: str, *, include_warnings: bool = False) -> list[Diagnostic]:
    """Return unique diagnostics, errors first, de-duplicated by stable key."""
    text = strip_ansi(text or '')
    lines = text.splitlines()
    found: list[Diagnostic] = []
    i = 0
    while i < len(lines):
        if _is_skip(lines[i]):
            i += 1
            continue
        for fn in (_try_python_tb, _try_rust, _try_node, _try_pytest, _try_msbuild, _try_unix, _try_generic):
            diags, consumed = fn(lines, i)
            if consumed:
                found.extend(diags)
                i += consumed
                break
        else:
            i += 1
    # Drop FAILED-summary rows that duplicate a more specific loc-based diagnostic
    # for the same file (pytest short/long both print a summary).
    specific = [d for d in found if d.line]
    weak = [d for d in found if not d.line]
    kept_weak = []
    for w in weak:
        wb = _basename(w.file).lower()
        overlap = any(_basename(s.file).lower() == wb for s in specific if wb)
        if not overlap:
            kept_weak.append(w)
    found = specific + kept_weak
    # De-duplicate, preserve first-seen order.
    seen: set[str] = set()
    uniq: list[Diagnostic] = []
    for d in found:
        if not include_warnings and d.severity == 'warning':
            continue
        if d.severity not in ('error', 'warning') and not include_warnings:
            continue
        if d.key in seen:
            continue
        seen.add(d.key)
        uniq.append(d)
    uniq.sort(key=lambda d: (0 if d.severity != 'warning' else 1,))
    return uniq


_WALK_SKIP = frozenset({
    '.git', 'node_modules', '__pycache__', '.venv', 'venv', '.agent',
    'llama.cpp', 'models', 'dist', 'target', 'bin', 'obj', '.vs',
})


def _build_basename_index(workspace: str) -> dict[str, Optional[str]]:
    """Map lowercased basename -> unique absolute path, or None if ambiguous."""
    index: dict[str, Optional[str]] = {}
    stack = [workspace]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if e.name not in _WALK_SKIP:
                                stack.append(e.path)
                        else:
                            k = e.name.lower()
                            if k in index:
                                index[k] = None
                            else:
                                index[k] = os.path.abspath(e.path)
                    except OSError:
                        continue
        except OSError:
            continue
    return index


def resolve_source_path(
    file: Optional[str],
    workspace: Optional[str],
    cwd: Optional[str],
    _basename_index: Optional[dict[str, Optional[str]]] = None,
) -> Optional[str]:
    if not file:
        return None
    f = file.strip().strip('"').replace('\\', '/')
    f = re.sub(r'^file://', '', f)
    if os.path.isabs(f) and os.path.isfile(f):
        return os.path.abspath(f)
    bases = [p for p in (cwd, workspace, os.getcwd()) if p]
    parts = [p for p in f.split('/') if p and not re.match(r'^[A-Za-z]:$', p)]
    seen = set()
    for base in bases:
        cands = [os.path.join(base, f), os.path.join(base, os.path.basename(f))]
        for n in range(1, min(5, len(parts) + 1)):
            cands.append(os.path.join(base, *parts[-n:]))
        for c in cands:
            c = os.path.normpath(c)
            if c in seen:
                continue
            seen.add(c)
            if os.path.isfile(c):
                return os.path.abspath(c)
    if workspace and os.path.isdir(workspace):
        want = os.path.basename(f).lower()
        if _basename_index is not None:
            return _basename_index.get(want)
        hits = []
        stack = [workspace]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for e in it:
                        try:
                            if e.is_dir(follow_symlinks=False):
                                if e.name not in _WALK_SKIP:
                                    stack.append(e.path)
                            elif e.name.lower() == want:
                                hits.append(e.path)
                                if len(hits) > 1:
                                    return None
                        except OSError:
                            continue
            except OSError:
                continue
        if len(hits) == 1:
            return os.path.abspath(hits[0])
    return None


def _read_line_from_path(path: str, line: int) -> Optional[str]:
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            for i, text in enumerate(fh, 1):
                if i == line:
                    return text.rstrip('\n')
    except OSError:
        return None
    return None


def read_source_line(file: Optional[str], line: Optional[int], workspace=None, cwd=None) -> Optional[str]:
    if not file or not line or line < 1:
        return None
    path = resolve_source_path(file, workspace, cwd)
    if not path:
        return None
    return _read_line_from_path(path, line)


def failing_source_lines(
    diags: Iterable[Diagnostic], workspace=None, cwd=None, limit: int = MAX_SOURCE_LINES
) -> list[tuple[Diagnostic, str]]:
    out: list[tuple[Diagnostic, str]] = []
    seen: set[tuple[str, int]] = set()
    resolved_cache: dict[str, Optional[str]] = {}
    bidx: Optional[dict[str, Optional[str]]] = None
    file_lines_cache: dict[str, list[str]] = {}

    for d in diags:
        if not d.line or d.line < 1 or not d.file:
            continue
        if d.file not in resolved_cache:
            # Try direct path resolution first; build pruned workspace index at most once if needed
            p = resolve_source_path(d.file, None, cwd or workspace)
            if p is None and workspace and os.path.isdir(workspace):
                if bidx is None:
                    bidx = _build_basename_index(workspace)
                p = resolve_source_path(d.file, workspace, cwd, _basename_index=bidx)
            resolved_cache[d.file] = p
        path = resolved_cache[d.file]
        if not path:
            continue
        key = (os.path.abspath(path), d.line)
        if key in seen:
            continue
        if path not in file_lines_cache:
            try:
                with open(path, encoding='utf-8', errors='replace') as fh:
                    file_lines_cache[path] = fh.read().splitlines()
            except OSError:
                file_lines_cache[path] = []
        lines = file_lines_cache[path]
        if d.line > len(lines):
            continue
        seen.add(key)
        out.append((d, lines[d.line - 1]))
        if len(out) >= limit:
            break
    return out


@dataclass
class RepeatReport:
    recurred: list[Diagnostic]
    message: str


class RepeatDetector:
    """After an edit, if the same error key recurs, say the fix missed the failing line."""

    def __init__(self) -> None:
        self.prev_keys: Optional[set[str]] = None
        self.edited_since: bool = False

    def note_edit(self) -> None:
        self.edited_since = True

    def observe(self, diags: list[Diagnostic]) -> Optional[RepeatReport]:
        keys = {d.key for d in diags}
        report = None
        if self.edited_since and self.prev_keys is not None:
            recurred = [d for d in diags if d.key in self.prev_keys]
            if recurred:
                n = len(recurred)
                loc = ', '.join(d.location() or d.code or d.message[:40] for d in recurred[:6])
                extra = f' (+{n - 6} more)' if n > 6 else ''
                report = RepeatReport(
                    recurred=recurred,
                    message=(
                        'REPEATED ERROR: the same error key recurred after your edit. '
                        'The previous fix did not touch the failing line'
                        + ('s' if n != 1 else '')
                        + f' ({loc}{extra}). '
                        'The current text of that line is shown above. '
                        'The compiler flagged this location; the cause may be earlier in the same file.'
                    ),
                )
        self.prev_keys = keys
        self.edited_since = False
        return report


def _clip(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    return text[: budget].rstrip() + f'\n…[{len(text) - budget} chars omitted]'


def format_tool_result(
    cmd: str,
    output: str,
    exit_code: int,
    *,
    workspace: Optional[str] = None,
    cwd: Optional[str] = None,
    detector: Optional[RepeatDetector] = None,
    include_warnings: bool = False,
    max_errors: int = MAX_ERRORS,
    max_extract_chars: int = MAX_EXTRACT_CHARS,
    raw_tail_chars: int = RAW_TAIL_CHARS,
) -> str:
    """Build the tool result: errors first, then source lines, then a short raw tail."""
    head = f'$ {cmd}\nexit_code: {exit_code}\n'
    if exit_code == 0:
        if detector is not None:
            detector.prev_keys = set()
            detector.edited_since = False
        body = output if len(output) <= max_extract_chars else output[-max_extract_chars:]
        return head + body
    diags = extract(output, include_warnings=include_warnings)
    raw_count = _raw_match_count(output)
    shown = diags[:max_errors]
    omitted = len(diags) - len(shown)
    lines = [
        f'ERRORS ({len(diags)} unique'
        + (f', {raw_count} raw matches' if raw_count > len(diags) else '')
        + '):'
    ]
    used = 0
    kept = []
    for d in shown:
        text = d.display()
        if used + len(text) + 1 > max_extract_chars and kept:
            omitted += 1
            continue
        kept.append(text)
        used += len(text) + 1
    if not kept and shown:
        kept.append(_clip(shown[0].display(), max_extract_chars))
    lines.extend(kept)
    if omitted > 0:
        lines.append(f'…[{omitted} more unique error(s) omitted]')
    src = failing_source_lines(shown, workspace=workspace, cwd=cwd)
    if src:
        lines.append('FAILING SOURCE LINES (current file text):')
        for d, text in src:
            label = f'{_basename(d.file)}:{d.line}:'
            lines.append(f'{label} {text.strip()}')
    report = detector.observe(diags) if detector is not None else None
    if report:
        lines.append(report.message)
    result = head + '\n'.join(lines) + '\n'
    # Only keep a raw tail when the original log is substantially longer than the
    # extracted view (verbose MSBuild command lines, omitted errors). Do not pad a
    # compact compiler transcript by echoing it twice.
    extracted = '\n'.join(lines)
    # pc3ac: an error with no file location keeps the raw tail too (its context is only there).
    if raw_tail_chars and output and (not diags or omitted > 0 or any(not d.file for d in shown)
                                      or len(output) > max(2 * len(extracted), 1500)):
        tail = output[-raw_tail_chars:]
        result += '--- tail of raw output ---\n' + tail
        if not tail.endswith('\n'):
            result += '\n'
    return result


def _raw_match_count(text: str) -> int:
    """Count raw diagnostic-looking lines before de-duplication (for the header)."""
    n = 0
    for line in strip_ansi(text).splitlines():
        s = MSBUILD_PREFIX.sub('', line).strip()
        s = PROJ_SUFFIX.sub('', s)
        if MSBUILD.match(s) or (UNIX.match(s) and (re.search(r'\berror\b', s, re.I) or UNIX.match(s).group('col'))):
            n += 1
        elif RUST_HEAD.match(s) and 'could not compile' not in s.lower() and 'aborting due' not in s.lower():
            n += 1
        elif GENERIC_CODED.search(s) or GENERIC_PLAIN.match(s):
            n += 1
    return n


def count_tokens(text: str, encoding: str = 'cl100k_base') -> int:
    """Token count [M] with tiktoken cl100k (an approximation of the TwIL vocab [I])."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding(encoding)
        return len(enc.encode(text or ''))
    except Exception:
        # Fallback: ~4 chars/token. Label as [G] at the call site if this path is taken.
        return max(1, (len(text or '') + 3) // 4)


def match_gold(pred: Diagnostic, gold: dict) -> bool:
    """True if a predicted diagnostic satisfies one gold record."""
    if gold.get('file'):
        if _basename(pred.file).lower() != _basename(gold['file']).lower():
            return False
    if gold.get('line') is not None and pred.line != int(gold['line']):
        return False
    if gold.get('col') is not None and pred.col not in (None, int(gold['col'])):
        # Column mismatch is allowed only when the predictor omitted a column.
        if pred.col is not None and pred.col != int(gold['col']):
            return False
    if gold.get('code'):
        want = str(gold['code']).strip('[]').upper()
        got = (pred.code or '').upper()
        if got != want:
            return False
    needle = gold.get('message_contains')
    if needle:
        blob = f'{pred.message} {pred.raw}'
        if needle.lower() not in blob.lower():
            return False
    return True


def score(pred: list[Diagnostic], gold: list[dict]) -> dict:
    """Greedy one-to-one precision / recall against a labelled gold list."""
    used_p: set[int] = set()
    used_g: set[int] = set()
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if pi in used_p:
                continue
            if match_gold(p, g):
                used_p.add(pi)
                used_g.add(gi)
                break
    tp = len(used_g)
    fp = len(pred) - len(used_p)
    fn = len(gold) - len(used_g)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': prec, 'recall': rec, 'f1': f1,
            'n_pred': len(pred), 'n_gold': len(gold)}
