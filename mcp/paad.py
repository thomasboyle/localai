"""PAAD — Non-Speculative Prefill-Accelerated Agent Decoding primitives.

Provides strictly deterministic (out-degree = 1, zero speculation, zero rollback)
acceleration building blocks for the LocalAI single-stream coding agent:
  1. SuffixAutomaton (PAAD-SAM): O(|S|) per-file suffix automaton forcing unique
     intra-line continuations inside edit_file.old_string (~85-92% forced tokens).
  2. WorkspacePathTrie (PAAD-FSM): radix trie forcing unique workspace / read-file
     path suffixes once an unambiguous prefix is emitted.
  3. expand_copy_markers (PAAD-Copy): deterministic expansion of <<COPY:path:L1-L2>>
     or «COPY:path:L1-L2» spans guarded by _READ_STATE freshness.
  4. apply_line_anchor_edit (PAAD-Anchor): exact 1-based inclusive line-range edit
     guarded by _READ_STATE freshness (zero Hashline prompt-token overhead).
  5. IncrementalToolCallFSM: O(1)/char streaming JSON brace-depth detector enabling
     mid-stream read-only tool dispatch (MSTD-KV) while the GPU keeps decoding.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable


COPY_MARKER_RE = re.compile(
    r"(?:«|<<)COPY:([^\n:»>]+):(\d+)-(\d+)(?:»|>>)"
)


class SuffixAutomaton:
    """Linear-time Suffix Automaton over a file's text for deterministic old_string forcing."""

    __slots__ = ("_next", "_link", "_len", "_endpos", "_count", "_text", "_last")

    def __init__(self, text: str) -> None:
        self._text = text
        self._next: list[dict[str, int]] = [{}]
        self._link: list[int] = [-1]
        self._len: list[int] = [0]
        self._endpos: list[int] = [0]
        self._count: list[int] = [0]
        self._last = 0
        for idx, ch in enumerate(text):
            self._extend(ch, idx)
        self._propagate_counts()

    def _extend(self, ch: str, pos: int) -> None:
        cur = len(self._next)
        self._next.append({})
        self._link.append(0)
        self._len.append(self._len[self._last] + 1)
        self._endpos.append(pos)
        self._count.append(1)

        p = self._last
        while p != -1 and ch not in self._next[p]:
            self._next[p][ch] = cur
            p = self._link[p]
        if p == -1:
            self._link[cur] = 0
        else:
            q = self._next[p][ch]
            if self._len[p] + 1 == self._len[q]:
                self._link[cur] = q
            else:
                clone = len(self._next)
                self._next.append(dict(self._next[q]))
                self._link.append(self._link[q])
                self._len.append(self._len[p] + 1)
                self._endpos.append(self._endpos[q])
                self._count.append(0)
                while p != -1 and self._next[p].get(ch) == q:
                    self._next[p][ch] = clone
                    p = self._link[p]
                self._link[q] = self._link[cur] = clone
        self._last = cur

    def _propagate_counts(self) -> None:
        order = sorted(range(1, len(self._next)), key=lambda s: self._len[s], reverse=True)
        for s in order:
            parent = self._link[s]
            if parent >= 0:
                self._count[parent] += self._count[s]

    def match_state(self, prefix: str) -> int:
        state = 0
        for ch in prefix:
            nxt = self._next[state].get(ch)
            if nxt is None:
                return -1
            state = nxt
        return state

    def occurrence_count(self, prefix: str) -> int:
        st = self.match_state(prefix)
        return 0 if st < 0 else self._count[st]

    def forced_line_continuation(self, prefix: str, *, stop_at_newline: bool = True) -> str:
        """Return the longest strictly deterministic (out-degree = 1) continuation in the file.

        Stops at the first branching character, end of file, or (when stop_at_newline=True)
        immediately after a newline so the model decides at each line boundary whether to end
        old_string or continue to the next line.
        """
        st = self.match_state(prefix)
        if st < 0:
            return ""

        # Fast path: unique occurrence in file -> direct O(line_len) slice!
        if self._count[st] == 1:
            start = self._endpos[st] + 1
            if start >= len(self._text):
                return ""
            if stop_at_newline:
                nl = self._text.find("\n", start)
                return self._text[start:] if nl < 0 else self._text[start:nl + 1]
            return self._text[start:]

        # Pre-uniqueness LCE walk: even with >1 occurrence, follow any single-edge path where
        # every occurrence continues with `ch` (count[nxt] == count[st] excludes EOF splits!).
        out: list[str] = []
        while True:
            edges = self._next[st]
            if len(edges) != 1:
                break
            ch, nxt = next(iter(edges.items()))
            if self._count[nxt] != self._count[st]:
                break
            out.append(ch)
            st = nxt
            if stop_at_newline and ch == "\n":
                break
        return "".join(out)


class WorkspacePathTrie:
    """Radix trie over known workspace / read-file paths for deterministic path fast-forward."""

    __slots__ = ("_root",)

    def __init__(self, paths: list[str] | tuple[str, ...] | set[str] = ()) -> None:
        self._root: dict[str, Any] = {}
        for p in paths:
            self.add(p)

    def add(self, path_str: str) -> None:
        norm = str(path_str).replace("\\", "/").strip()
        if not norm:
            return
        node = self._root
        for ch in norm:
            node = node.setdefault(ch, {})
        node["\0"] = True

    def forced_suffix(self, prefix: str) -> str:
        """Return the longest uniquely forced path continuation for `prefix` (empty if ambiguous/unknown)."""
        norm = str(prefix).replace("\\", "/")
        node = self._root
        for ch in norm:
            nxt = node.get(ch)
            if not isinstance(nxt, dict):
                return ""
            node = nxt

        out: list[str] = []
        while True:
            # If this node is already a complete valid path AND has children, the model must choose.
            if "\0" in node:
                break
            if len(node) != 1:
                break
            ch, nxt = next(iter(node.items()))
            if ch == "\0" or not isinstance(nxt, dict):
                break
            out.append(ch)
            node = nxt
        return "".join(out)


def expand_copy_markers(
    text: str,
    resolve_path: Callable[[str], Path],
    check_fresh: Callable[[Path], None],
    *,
    max_expanded_chars: int = 200_000,
) -> tuple[str, int]:
    """Deterministically expand «COPY:path:L1-L2» / <<COPY:path:L1-L2>> markers from read files.

    Every referenced source file is resolved via `resolve_path` (workspace containment) and
    verified via `check_fresh` (_READ_STATE mtime_ns check). Returns (expanded_text, total_lines_copied).
    """
    if "COPY:" not in text:
        return text, 0

    lines_copied = 0
    file_cache: dict[Path, list[str]] = {}

    def _replace(match: re.Match[str]) -> str:
        nonlocal lines_copied
        raw_path = match.group(1).strip()
        start_line = int(match.group(2))
        end_line = int(match.group(3))
        if start_line < 1 or end_line < start_line:
            raise ValueError(f"Invalid COPY line range {start_line}-{end_line} for {raw_path!r}.")
        p = resolve_path(raw_path)
        check_fresh(p)
        if p not in file_cache:
            file_cache[p] = p.read_text(encoding="utf-8").splitlines()
        src_lines = file_cache[p]
        if end_line > len(src_lines):
            raise ValueError(f"COPY range {start_line}-{end_line} exceeds {raw_path} ({len(src_lines)} lines).")
        span = src_lines[start_line - 1:end_line]
        lines_copied += len(span)
        return "\n".join(span)

    expanded = COPY_MARKER_RE.sub(_replace, text)
    if len(expanded) > max_expanded_chars:
        raise ValueError(f"Expanded COPY content ({len(expanded)} chars) exceeds safety cap ({max_expanded_chars}).")
    return expanded, lines_copied


def apply_line_anchor_edit(text: str, start_line: int, end_line: int, new_string: str) -> tuple[str, int]:
    """Replace 1-based inclusive lines [start_line..end_line] with `new_string`, preserving CRLF/LF."""
    if start_line < 1 or end_line < start_line:
        raise ValueError(f"Invalid line range start_line={start_line}, end_line={end_line}.")
    crlf = "\r\n" in text
    newline = "\r\n" if crlf else "\n"
    ends_with_nl = text.endswith("\n")
    lines = text.splitlines()
    if end_line > len(lines):
        raise ValueError(f"Line range {start_line}-{end_line} exceeds file length ({len(lines)} lines).")

    if new_string == "":
        replacement: list[str] = []
    else:
        replacement = new_string.splitlines()

    updated = lines[:start_line - 1] + replacement + lines[end_line:]
    if not updated:
        return "", end_line - start_line + 1
    out = newline.join(updated)
    if ends_with_nl:
        out += newline
    return out, end_line - start_line + 1


class IncrementalToolCallFSM:
    """O(1)-per-char streaming JSON object detector for mid-stream tool dispatch (MSTD-KV)."""

    __slots__ = ("_states",)

    def __init__(self) -> None:
        # idx -> [depth, in_str, escape, started, completed]
        self._states: dict[int, list[Any]] = {}

    def feed(self, idx: int, chunk: str, full_args: str) -> dict[str, Any] | None:
        """Advance state for tool-call `idx` with `chunk`. Returns parsed dict once when closed."""
        st = self._states.get(idx)
        if st is None:
            st = [0, False, False, False, False]
            self._states[idx] = st
        if st[4]:
            return None

        depth, in_str, escape, started, _ = st
        for ch in chunk:
            if not started:
                if ch.isspace():
                    continue
                if ch == "{":
                    started = True
                    depth = 1
                else:
                    return None
                continue
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        st[0], st[1], st[2], st[3], st[4] = 0, False, False, True, True
                        try:
                            parsed = json.loads(full_args)
                            return parsed if isinstance(parsed, dict) else None
                        except (json.JSONDecodeError, TypeError):
                            st[4] = False
                            return None
        st[0], st[1], st[2], st[3] = depth, in_str, escape, started
        return None
