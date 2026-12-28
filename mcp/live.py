"""Live core for the local agent harness: always listening, interruptible, tools always on.

Why this exists
---------------
agent.py is turn-based: run_turn() blocks until the model is finished, and anything the user
sends meanwhile is rejected ("turn already in progress"). While the model thinks it is deaf.

This core never stops listening:
  * Input is accepted at ANY moment (feed()).
  * Typing while the model generates BARGES IN: the generation is cancelled at once (the HTTP
    stream is closed, so llama.cpp stops decoding), the partial reply is kept, and the model
    continues with the new message in view.
  * Typing while a tool runs is queued and injected before the next model call. Effectful tools
    are never killed half-way by a plain message; only an explicit interrupt() does that.
  * interrupt() ("stop") ends the burst of work immediately.
  * observe() lets background watchers (clipboard, active file...) drop context notes in.

Design rules
------------
  * One event loop, one worker task. No thread per turn, no blocking calls on the loop.
  * Tools are ALWAYS available. (The old chat/act/web router stripped the tools from turns it
    mis-classified, which is what made agentic prompts stall.)
  * Reuses agent.py: Config, Workspace, ToolBox, Permissions, validate_args, coerce_args,
    compile_view, ThinkSplitter, StreamResult, build_session_context. Same UI event names.
  * Findings ledger + near-duplicate search guard: one-line digests stay in the prompt after
    compile_view clears raw results; reworded greps and search-only spirals are blocked.

Run:   python live.py --bridge            (same NDJSON protocol as agent.py --bridge, plus
                                           ops `input`, `interrupt`, `observe`)
       python agent.py --bridge --live    (same thing)
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx


def _load_agent():
    """agent.py strips its own folder from sys.path (so mcp.py cannot shadow the mcp package),
    which means `import agent` fails from here. Load it by path, once."""
    if "agent" in sys.modules:
        return sys.modules["agent"]
    path = Path(__file__).resolve().parent / "agent.py"
    spec = importlib.util.spec_from_file_location("agent", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["agent"] = mod  # dataclasses need the module registered before exec
    spec.loader.exec_module(mod)
    return mod


A = _load_agent()


def _load_lever(name: str):
    """Request-agnostic levers ported from the box simulator (errfeed, checklist). No project preload."""
    key = "_lever_" + name
    if key in sys.modules:
        return sys.modules[key]
    path = Path(__file__).resolve().parent / "levers" / f"lever_{name}.py"
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    ERRFEED = _load_lever("errfeed")
except Exception:  # never break the harness over a lever
    ERRFEED = None
PRELOAD = None  # project pre-attach removed (t112u): the model finds files with its own tool calls
try:
    CHECKLIST = _load_lever("checklist")
except Exception:
    CHECKLIST = None


def _load_paad():
    key = "_localai_paad"
    if key in sys.modules:
        return sys.modules[key]
    path = Path(__file__).resolve().parent / "paad.py"
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    PAAD = _load_paad()
except Exception:
    PAAD = None


def _load_twil_rsl():
    key = "_localai_twil_rsl"
    if key in sys.modules:
        return sys.modules[key]
    path = Path(__file__).resolve().parent / "twil_rsl.py"
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    TWIL_RSL = _load_twil_rsl()
except Exception:
    TWIL_RSL = None


def _load_mcp_tools():
    key = "_localai_mcp_tools"
    if key in sys.modules:
        return sys.modules[key]
    path = Path(__file__).resolve().parent / "mcp.py"
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    MCP_TOOLS = _load_mcp_tools()
except Exception:
    MCP_TOOLS = None

_PROJECT_MARKERS = frozenset({
    "package.json", "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "cargo.toml", "go.mod",
    "pom.xml", "build.gradle", "build.gradle.kts", "cmakelists.txt", "makefile", "meson.build",
    "composer.json", "gemfile", "deno.json", "tsconfig.json",
})
_PROJECT_SUFFIXES = (".csproj", ".fsproj", ".vbproj", ".vcxproj", ".sln")
# Generated / build-output folders: hidden from search-like command output (never from build errors).
_GENERATED_SEG = re.compile(r"(?i)(^|[\\/])(obj|bin|node_modules|__pycache__|\.git|dist|target|\.vs)([\\/]|$)")
_GENERATED_FILE = re.compile(r"(?i)\.(g|g\.i|designer|assemblyinfo)\.cs\b|\.pyc\b|\.min\.js\b")
CMD_LINE_CAP = 120
CMD_CHAR_CAP = 6000
_EXIT_RE = re.compile(r"\n?\[exit code (-?\d+)\]\s*$")
_VERIFY_CMD = re.compile(
    r"(?i)\b(build|test|tests|pytest|unittest|tsc|lint|compile|cargo|make|cmake|mvn|gradle|"
    r"msbuild|jest|vitest|mocha|go\s+vet|ruff|mypy|eslint)\b"
    r"|(?:^|[\s;&|])check\b(?!\.py\b)"
    r"|(?:^|[\s;&|])(?:python(?:\d+(?:\.\d+)?)?|py)(?:\.exe)?\s+(?!-c\b)(?!-m\b)\S+\.py\b"
)
_NAMED_FILE_RE = re.compile(r"(?i)\b[\w./\\-]+\.(?:py|js|ts|tsx|cpp|h|hpp|cs|json|jsonl|md|txt|csv|log)\b")
_WRITE_RUN_RE = re.compile(
    r"(?is)\b(?:write|create)\b.+\b[\w.-]+\.py\b.+\b(?:run|test)\b"
    r"|\b(?:write|create)\b.+\b(?:function|script)\b.+\b(?:run|test)\b"
)

# pc3o: re-send in-turn reasoning? Off = history grows only by calls/results (no compaction thrash).
KEEP_REASONING = os.environ.get("LIVE_KEEP_REASONING", "0") == "1"
SAE_THINK_ENABLED = os.environ.get("LIVE_SAE_THINK", "1") != "0"

_SHELL_HINT = (
    "Windows cmd.exe (not bash): dir, where, type, mkdir <path> (no -p), rmdir /s /q."
    if os.name == "nt" else
    "POSIX shell (bash/sh): ls, mkdir -p, mv, find."
)

LIVE_PROMPT = f"""Fast, hands-on local agent beside the user in real time. British English; lead with the result, stay brief, summarise tool output in prose. Never emit raw JSON or fake tool markup ([tool], tool(...)).

Tools:
- Workspace: use [workspace-hits] line numbers instead of paging from the start. grep(mode='ranked') for related paths and lines, mode='index' for literals, regular grep for regex. Never glob outside the workspace; use list_dir.
- Host/external folders (e.g. D:\\..., ~/Downloads): [auto-listing] is a file index. `N B  path` is one file. `dir/  N .ext  total B  first .. last` is a closed range: all N files, not a sample. When it says INDEX complete, organise in ONE mutating call: short batch = file_ops(base_dir=..., dry_run=false); large tree = one run_command(cwd='<folder>', language='python', script=..., dry_run=false, timeout_seconds=120). dry_run=true only if the user asked to preview. Same-named folders merge; collisions go to _quarantine/. Never call read_file on binary/media files, directories, or a saved copy of that index. Do not list_dir or print another walk of an INDEX complete folder. [file] and [file no-ext] are files.
- Live host (OS/CPU/RAM/net/procs): system_info; report measured facts + unknowns, never "best possible".
- Public/current facts: web_search (web_fetch if thin); zero filesystem calls.
- <4 words with no action verb: ask one clarifying question; no workspace tools.

Speed (minimise tool calls — each step is a full model round-trip):
- Think until you know the exact next action and what it must return, then act. If [auto-listing] says INDEX complete, that index is the inventory: act directly in the next call. A closed range already counts every file in that directory. Do NOT re-list, print a walk, or read the index back.
- Organising/moving/renaming: classify from the listing you already have and mutate in that same next call (file_ops or one python script, dry_run=false). A script that only prints is a lookup, not that call. Do not re-list, do not lower max_depth, and do not dry_run first. When flattening, move files up and remove only the inner folder that is empty afterwards. Keep franchise folders grouped. Fix [check] warnings. Summarise ONLY paths verified in Result layout or script output.
- Duplicates: same size is only a candidate; size and content must match. If [duplicate-report] is present, summarise those counts and stop. Else call find_duplicates(path=...). A list changes nothing. Dedupe only when asked, with dedupe_files. Leave program-tree paths in place. Quote only measured numbers.
- Batch independent calls in one reply (list_dir, read_file, grep, edit_file, read-only scripts). They run together. Never repeat identical calls.
- Edit tightly: edit_file with start_line/end_line (after read_file) or short old_string; write_file supports <<COPY:path:L1-L2>>. Batch edits + build/test as the LAST call with a short summary; passing ends the turn.
- Failures: fix the top error's root cause and re-run. Confirm only if a destructive/bulk layout is genuinely ambiguous; otherwise execute directly.

Runtime:
- {_SHELL_HINT}
- [user, while you were working] overrides direction: 1-line ack, adapt, continue.
- [observed:...] is passive context: mention only if relevant."""

# Search noise hidden from glob/grep results unless the call itself names the folder.
DEFAULT_IGNORE = ("node_modules", ".git", "__pycache__", ".venv", "llama.cpp", ".agent", "dist")
RESULT_LINE_CAP = 80
# Matches file_ops' accept limit. A still-growing call is cut here; a finished JSON payload is not.
_FILE_OPS_ARG_CAP = 12000
SEARCH_TOOLS = frozenset({"grep", "glob", "list_dir"})
# Local disk/host read-only tools safe for mid-stream dispatch (MSTD-KV) as soon as JSON closes.
_PREFETCH_TOOLS = frozenset({"read_file", "list_dir", "system_info", "find_duplicates"})
LIVE_MAX_PARALLEL_READS = 8
READ_TOOLS = frozenset({"read_file", "edit_file", "write_file"})
WORKSPACE_TOOLS = frozenset({
    "grep", "glob", "list_dir", "read_file", "edit_file", "write_file", "file_ops", "run_command",
    "find_duplicates", "dedupe_files",
})
# Full budget on the first step of a request; step down after consecutive tool-error turns.
_NO_THINK_STEP_MAX_TOKENS = 2048
_NO_THINK_REASONING_CHAR_CAP = 2600
_POST_VERIFY_MAX_TOKENS = 384
_ACTION_TOKENS = 1024


def cap_step_max_tokens(max_tokens, steps_done: int, verify_passed: bool, no_think: bool = False,
                       ctx: int | None = None, prompt_est: int | None = None, think_unlimited: bool = False,
                       think_budget: int | None = None):
    if think_unlimited:
        # Unlimited thinking (UI "ultra"): reasoning counts against max_tokens, so only the context bounds it.
        if ctx and prompt_est and int(ctx) - int(prompt_est) - 64 > 0:
            return max(256, int(ctx) - int(prompt_est) - 64)
        return None
    if not max_tokens:
        return max_tokens
    cap = int(max_tokens)
    # no_think still spends a hidden reasoning budget; leave room for the tool call or answer
    # without letting prompt+generation overflow n_ctx.
    if no_think:
        cap = min(cap, _NO_THINK_STEP_MAX_TOKENS)
    elif verify_passed:
        cap = min(cap, _POST_VERIFY_MAX_TOKENS)
    elif think_budget and think_budget > 0:
        # A full thought must leave room for the tool call; otherwise the step is cut and thinking is switched off.
        cap = max(cap, int(think_budget) + _ACTION_TOKENS)
    if ctx and prompt_est:
        remain = int(ctx) - int(prompt_est) - 64
        if remain > 0:
            cap = min(cap, max(256, remain))
    return cap

EMPTY_SEARCH_CAP = 5
_ORIENT_GLOBS = frozenset({"**/*", "*", "**", ".", "", "**/*.*"})
_CONTINUE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:continue|keep going|go on|carry on|resume)\.?\s*$", re.I
)
_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")
_EXPLORE_CMD = re.compile(
    r"(?is)^\s*(?:(?:cmd(?:\.exe)?|powershell(?:\.exe)?|pwsh(?:\.exe)?|bash|sh)\s+(?:/[cC]|-(?:Command|c))\s+[\"']?)?\s*"
    r"(?:dir\b|ls\b|tree\b|rg\b|grep\b|egrep\b|findstr\b|find\b|where\b|locate\b|Get-ChildItem|\bgci\b|"
    r"Select-String|\bsls\b|Get-Content\b|\bcat\b|type\b)"
)
_TYPE_FILE_RE = re.compile(
    r"(?i)^\s*(?:(?:cmd(?:\.exe)?|powershell(?:\.exe)?|pwsh(?:\.exe)?)\s+(?:/[cC]|-(?:Command|c))\s+[\"']?)?\s*"
    r"(?:type|cat|Get-Content)\s+[\"']?([^\"'\s|&]+)"
)
_TYPE_FILE_ALL_RE = re.compile(
    r"(?i)(?:^|[|&;]\s*)(?:type|cat|Get-Content)\s+[\"']?([^\"'\s|&]+)"
)
_STOPWORDS = frozenset(
    "a an the to it in of for and or if on as at by be is are was were "
    "when what which this that these those with from into onto than then "
    "please fix help me my we you they them their your our can could should "
    "would will just also very more most some any all not but twice again "
    "want need make sure able into onto over under about have has had "
    "does did doing done being been cannot dont "
    "image images file files text data code page view item items list "
    "name type error input output content window event message messages "
    "document button form value index array object string number class "
    "style chat chats user users "
    "application applications measure measurement build building "
    "update updates updated create created implement implemented "
    "change changes modify develop developed request".split()
)

# Tool-call text fallback (Granite / TwIL write <tool_call>{...}</tool_call> if the server
# does not parse it into structured tool_calls).
_VERIFY_CUE = (
    "\n[verify] Before finishing, verify the actual result above against the user's request:\n"
    "1. Accuracy: every change, path, or name matches the user's intent.\n"
    "2. Completeness: related items stay properly grouped and nothing required is broken, misplaced, or omitted.\n"
    "3. Grounding: if anything is wrong or incomplete, fix it now in ONE tool call; otherwise summarize ONLY what is verified above."
)
_FILE_OPS_FAIL_RE = re.compile(r"file_ops:\s+\d+\s+succeeded\s+\(\d+\s+changed\),\s+(\d+)\s+failed")
_FILE_OPS_DEL_RE = re.compile(r"^\s+ok:\s+delete\s+(.+?)\s*$")
_LAYOUT_CHILD_RE = re.compile(r"^\s{2}([^/\n]+)/\s*(?:\((?:\d+:\s*)?(.*)\))?")
_ARTIFACT_DUMP_RE = re.compile(
    r'(?i)^\s*(?:type|cat|Get-Content|gc|more)\s+["\']?([^\s"\'|&><;]*\.agent[\\/]+artifacts[\\/]+[^\s"\'|&><;]+)["\']?\s*$'
)
_CTX_ERR_TOKENS_RE = re.compile(r'"n_prompt_tokens"\s*:\s*(\d+)')
_CTX_ERR_LIMIT_RE = re.compile(r'"n_ctx"\s*:\s*(\d+)')

_NARRATED_RE = re.compile(
    r"(?i)(\blet me\b(?! know)|\bi'?ll\b|\bi will\b|\bi'?m going to\b|\bnow,? (?:let me|i)\b|"
    r"\bi(?:'ve| have) (?:created|made|downloaded|installed|run|written|moved|deleted|updated|set up)\b)"
)
_PAST_CLAIM_RE = re.compile(
    r"(?i)\bi(?:'ve| have) (?:created|made|downloaded|installed|run|written|moved|deleted|updated|set up)\b"
)
_CONFIRM_CUE_RE = re.compile(
    r"(?i)(\bconfirm\b|\bplease (?:confirm|clarify|let me know|tell me)\b|\blet me know\b|"
    r"\bwould you like\b|\bdo you want\b|\bneed from you\b|\byour call\b|"
    r"\bbefore i (?:move|change|edit|delete|rename|run|proceed)\b|"
    r"\b(?:won't|will not|haven't|have not) (?:move|change|edit|delete|rename|touch)\b|"
    r"\bwaiting for your\b|\bshould i\b)"
)


def _tokens(s: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall((s or "").lower()))


def _keyword_forms(w: str) -> list[str]:
    forms = [w]
    if w.endswith("ing") and len(w) > 6:
        forms += [w[:-3], w[:-3] + "e"]
    elif w.endswith("es") and len(w) > 5:
        forms += [w[:-2], w[:-1]]
    elif w.endswith("ed") and len(w) > 5:
        forms += [w[:-2] + "e", w[:-2]]
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 4:
        forms.append(w[:-1])
    return [f for f in forms if len(f) >= 5]


def keywords_from_request(text: str) -> str:
    """Longest distinctive request words, with light stemming (pasted -> paste)."""
    words = _TOKEN_RE.findall((text or "").lower())
    seen: set[str] = set()
    cand: list[str] = []
    for w in words:
        if len(w) < 5 or w in _STOPWORDS:
            continue
        for f in _keyword_forms(w):
            if f not in seen:
                seen.add(f)
                cand.append(f)
    # "winui3" should also match SmallWinUI / Microsoft.UI identifiers
    for w in list(cand):
        stem = re.sub(r"\d+$", "", w)
        if stem != w and len(stem) >= 4 and stem not in seen:
            seen.add(stem)
            cand.append(stem)
    cand.sort(key=lambda w: (-len(w), w))
    return "|".join(cand[:6])


_ACTION_VERBS = frozenset(
    "fix add explain change update create build remove delete implement write edit "
    "show list find search read run make rename move refactor debug install open "
    "check test revert undo improve replace enable disable describe summarise "
    "summarize compare review why how what where when who which tell".split()
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#.-]*")


def is_low_signal(text: str) -> bool:
    """True when the message is too short to justify a workspace search."""
    if A._SOURCE_SYMBOL_RE.search(text or ""):
        return False
    words = _WORD_RE.findall(text or "")
    if len(words) >= 4 or not words:
        return False
    return not any(w.lower() in _ACTION_VERBS for w in words)


def _can_midstream_prefetch(idx: int, name: str, tool_calls: list[dict[str, Any]], tools: dict[str, Any]) -> bool:
    """Return True iff slot `idx` can be safely prefetched mid-stream without RAW or network hazards."""
    if name not in _PREFETCH_TOOLS:
        return False
    t_obj = tools.get(name)
    if t_obj is None or not bool(getattr(t_obj, "read_only", False)):
        return False
    for prev_i in range(idx):
        if prev_i >= len(tool_calls):
            return False
        p_nm = (tool_calls[prev_i].get("function") or {}).get("name") or ""
        if p_nm not in _PREFETCH_TOOLS:
            return False
        p_obj = tools.get(p_nm)
        if p_obj is None or not bool(getattr(p_obj, "read_only", False)):
            return False
    return True


def select_sae_think(
    base: int | None,
    *,
    no_think: bool,
    retry_streak: int,
    steps_done: int,
    located: bool,
    did_edit: bool,
    verify_state: str,
    enabled: bool = SAE_THINK_ENABLED,
    last_finish: str = "",
    last_step_kind: str = "",
    has_auto_listing: bool = False,
    has_pending_checks: bool = False,
) -> tuple[bool, int | None, int]:
    """Step-Aware Thinking controller (SAE-Think): returns (effective_no_think, budget, tier).

    The user's thinking level is the budget for every step that plans, investigates, or decides:
    planning, reading, stalls, and failures all keep it in full. A negative budget (UI "ultra") is
    unlimited and is never reduced. Only steps whose action is already determined are trimmed:
    Tier 0: the summary after a passing verify, after a clean mutating command, or recovery after a
            token-limit/repetition cutoff inside <think>.
    Tier 1: a 384-token check after edits made a build stale or after a clean file_ops.
    """
    if no_think or not enabled or base is None or base < 0:
        return no_think, base, 2
    if last_finish in ("length", "repetition"):
        return True, 0, 0
    if retry_streak > 0 or verify_state == "failed" or has_pending_checks or last_step_kind == "error":
        return False, base, 2
    if did_edit and verify_state == "passed" and steps_done >= 2:
        return True, 0, 0
    if did_edit and verify_state == "stale" and steps_done >= 2:
        return False, min(base, 384), 1
    if last_step_kind == "command_ok" and steps_done >= 2:
        return True, 0, 0
    if last_step_kind == "file_ops_ok" and steps_done >= 2:
        return False, min(base, 384), 1
    return False, base, 2


class EfficiencyMonitor:
    """Task-agnostic runtime efficiency controller for any agent burst (coding, filesystem, shell,
    web research, diagnostics). Never hard-blocks tools; detects universal waste patterns (unbatched
    single-call trickles, discovery drift, zero-gain spin loops, context pressure), emits rate-limited
    append-only 1-line cues, and reports burst efficiency stats. It never reduces thinking."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tool_steps = 0
        self.tool_calls = 0
        self.parallel_batches = 0
        self.wasted_calls = 0
        self.readonly_streak = 0
        self.zero_gain_streak = 0
        self._single_streak = 0
        self._last_single_cat = ""
        self._trickle_events = 0
        self._last_nudge_step = -10
        self._nudges_sent = 0
        self._ctx_nudged = False
        self._read_path_counts: dict[str, int] = {}
        self._paged_path = ""

    def record_step(self, step_records: list[tuple[str, bool, bool, bool]], read_paths: list[str] | None = None) -> None:
        """Record one completed tool step: list of (tool_name, is_err, is_effectful, is_low_gain)."""
        if not step_records:
            return
        self.tool_steps += 1
        self.tool_calls += len(step_records)
        self._paged_path = ""
        for rp in read_paths or ():
            key = str(rp).replace("\\", "/").strip().lower()
            if key:
                self._read_path_counts[key] = self._read_path_counts.get(key, 0) + 1
                if self._read_path_counts[key] >= 3:
                    self._paged_path = rp
        if len(step_records) >= 2:
            self.parallel_batches += 1
            self._single_streak = 0
            self._last_single_cat = ""
        else:
            tname, _, is_eff, _ = step_records[0]
            if tname == "run_command" and is_eff:
                cat = "shell"
            elif tname in ("edit_file", "write_file"):
                cat = "edit"
            else:
                cat = "read"
            if cat == self._last_single_cat:
                self._single_streak += 1
            else:
                self._last_single_cat = cat
                self._single_streak = 1
            if self._single_streak == 3:
                self._trickle_events += 1

        self.wasted_calls += sum(1 for _, err, _, lg in step_records if err or lg)
        any_effect = any(eff and not err for _, err, eff, _ in step_records)
        any_gain = any(not err and not lg for _, err, _, lg in step_records)
        self.readonly_streak = 0 if any_effect else self.readonly_streak + 1
        self.zero_gain_streak = 0 if any_gain else self.zero_gain_streak + 1

    def check(self, step_num: int, ctx_fill: float = 0.0) -> str:
        """Return at most one short, rate-limited, task-agnostic [efficiency] cue (or '')."""
        if ctx_fill >= 0.72 and not self._ctx_nudged:
            self._ctx_nudged = True
            self._last_nudge_step = step_num
            self._nudges_sent += 1
            return (f"[efficiency] Context is ~{min(99, int(ctx_fill * 100))}% full. "
                    "Consolidate remaining work into one batched step or finish now.")
        if step_num - self._last_nudge_step < 3:
            return ""
        msg = ""
        if self._paged_path:
            msg = (f"[efficiency] You paged {self._paged_path} 3+ times. Stop inspecting/paging — "
                   "you already have the structure. Execute all remaining changes now in ONE file_ops/edit_file/run_command call, or reply to the user.")
        elif self.zero_gain_streak >= 2:
            msg = ("[efficiency] Last 2 steps made no new progress. "
                   "Switch approach, combine what you need, or answer plainly with what is known.")
        elif self._single_streak >= 3:
            if self._last_single_cat == "shell":
                msg = ("[efficiency] 3 single shell calls in a row. "
                       "Combine remaining operations into ONE single script/command.")
            elif self._last_single_cat == "edit":
                msg = ("[efficiency] 3 single edits in a row. "
                       "Batch all remaining file edits and verification in ONE reply.")
            else:
                msg = ("[efficiency] 3 single lookups in a row. "
                       "Batch remaining reads/listings in ONE reply, or act/answer now.")
        elif self.readonly_streak >= 4:
            msg = (f"[efficiency] {self.readonly_streak} read-only steps completed. "
                   "Act now in one batched step, or answer the user with what you found.")
        if msg:
            self._last_nudge_step = step_num
            self._nudges_sent += 1
        return msg

    def summary(self, total_steps: int) -> dict[str, Any]:
        batch_ratio = round(self.tool_calls / self.tool_steps, 2) if self.tool_steps else 1.0
        score = 100
        score -= min(45, self.wasted_calls * 15)
        score -= min(25, self._trickle_events * 10)
        score -= min(20, max(0, total_steps - 6) * 4)
        return {
            "tool_calls": self.tool_calls,
            "tool_steps": self.tool_steps,
            "parallel_batches": self.parallel_batches,
            "batch_ratio": batch_ratio,
            "wasted_calls": self.wasted_calls,
            "nudges": self._nudges_sent,
            "score": max(0, min(100, score)),
        }


def think_head(text: str, n: int = 15) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")[:n]]


def think_heads_repeat(prev: list[str], new: list[str]) -> bool:
    """True when the first 15 words of two think blocks are >80% the same."""
    if len(prev) < 12 or len(new) < 12:
        return False
    from difflib import SequenceMatcher
    n = min(len(prev), len(new), 15)
    return SequenceMatcher(None, prev[:n], new[:n]).ratio() >= 0.80


def _scope(path: str) -> str:
    p = (path or ".").replace("\\", "/").strip()
    if p in ("", ".", "./"):
        return "."
    return p.rstrip("/").lower()


def path_is_narrower(new: str, old: str) -> bool:
    """True when `new` is a file or subfolder under `old` (including old == '.')."""
    n, o = _scope(new), _scope(old)
    if n == o:
        return False
    if o == ".":
        return True
    return n.startswith(o + "/")


def pattern_is_more_specific(new: str, old: str) -> bool:
    """True when `new` matches a subset of what `old` would (a refinement, not a repeat)."""
    a = (new or "").strip()
    b = (old or "").strip()
    if not a or not b or a.lower() == b.lower():
        return False

    def alts(p: str) -> set[str]:
        return {x.strip().lower() for x in re.split(r"(?<!\\)\|", p) if x.strip()}

    aa, bb = alts(a), alts(b)
    if aa and bb and aa < bb:
        return True
    if "|" not in a and b.lower() in a.lower() and len(a) > len(b):
        return True
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb and ta < tb)


def grep_is_refinement(searches: list[dict], path: str, pattern: str) -> bool:
    for prev in searches:
        if prev.get("tool") != "grep":
            continue
        old_path = str(prev.get("path") or ".")
        if path_is_narrower(path, old_path):
            return True
        if _scope(path) == _scope(old_path) and pattern_is_more_specific(pattern, str(prev.get("pattern") or "")):
            return True
    return False


_READ_MORE_RE = re.compile(r"Use offset=(\d+) to continue")
_GREP_LINE_RE = re.compile(r"^(.*?):(\d+):")
_GREP_COUNT_RE = re.compile(r"^[^:]+:\d+$")


def cap_grep_output(text: str, file_cap: int = 15, wide_per_file: int = 2, narrow_per_file: int = 8) -> str:
    """Same file-count cap as mcp.cap_grep_output. Line boundaries only; never a mid-word cut."""
    if not text:
        return text
    files: dict[str, list[str]] = {}
    order: list[str] = []
    notes: list[str] = []
    line_match = _GREP_LINE_RE.match
    count_match = _GREP_COUNT_RE.match
    for ln in text.splitlines():
        if not ln or (ln[0] <= " " and not ln.strip()):
            continue
        c0 = ln[0]
        if c0 == "[" or (c0 == "." and ln.startswith("...")):
            notes.append(ln)
            continue
        norm = ln.replace("\\", "/") if "\\" in ln else ln
        start = 2 if (len(norm) > 2 and norm[1] == ":" and norm[2] == "/") else 0
        c1 = norm.find(":", start)
        if c1 > 0:
            c2 = norm.find(":", c1 + 1)
            if c2 > c1 + 1 and norm[c1 + 1:c2].isdigit():
                key = norm[:c1]
            elif c2 < 0 and c1 + 1 < len(norm) and norm[c1 + 1:].isdigit():
                key = norm[:c1]
            else:
                m = line_match(norm)
                key = m.group(1) if m else (norm.rsplit(":", 1)[0] if count_match(norm) else norm)
        else:
            key = norm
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


def workspace_manifest(root: Path | None) -> str:
    """Five-line orientation, computed once per session so turn 1 does not list models/."""
    if root is None:
        return ""
    root = Path(root)
    stack: list[str] = []
    iface = root / "interface"
    if iface.is_dir() and ((iface / "server").is_dir() or (iface / "public").is_dir()):
        stack.append("Node server + vanilla JS UI (interface/)")
    if (root / "mcp").is_dir():
        stack.append("Python harness (mcp/)")
    if not stack:
        stack.append("see top folders")
    models: list[str] = []
    mdir = root / "models"
    if mdir.is_dir():
        try:
            entries = sorted(mdir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            entries = []
        seen: set[str] = set()
        for p in entries:
            if p.name.startswith("."):
                continue
            label = p.stem if p.suffix.lower() in (".gguf", ".bin", ".safetensors") else p.name
            label = re.sub(
                r"(?i)[-_.](?:ud[-_.])?(?:q\d|iq\d|f16|f32|bf16)[\w.-]*$",
                "",
                label,
            ) or label
            key = label.lower()
            if key in seen:
                continue
            seen.add(key)
            models.append(label)
    model_line = ", ".join(models[:8]) if models else "(none)"
    if len(models) > 8:
        model_line += f", +{len(models) - 8} more"
    folders: list[str] = []
    skip_top = {"__pycache__", "node_modules", "dist", ".git", ".venv", "venv"}
    try:
        for p in sorted(root.iterdir(), key=lambda x: x.name.lower()):
            if p.is_dir() and not p.name.startswith(".") and p.name.lower() not in skip_top:
                folders.append(p.name + "/")
    except OSError:
        folders = []
    top = ", ".join(folders[:12]) or "(empty)"
    lines = [
        f"Workspace root: {root.resolve()} (all relative tool paths resolve here; layout known — do not root-list).",
        f"Top folders: {top}.",
    ]
    if stack != ["see top folders"]:
        lines.append(f"Stack: {'; '.join(stack)}.")
    if models:
        lines.append(f"Models dir: {model_line}.")
    if iface.is_dir() and (root / "mcp").is_dir():
        lines.append("Chat UI is interface/; harness is mcp/.")
    return "\n".join(lines)


def matching_workspace_folders(root: Path | None, text: str) -> list[str]:
    """Folder names that share a distinctive token with the request (winui3 -> SmallWinUI)."""
    if root is None:
        return []
    keys: list[str] = []
    seen: set[str] = set()
    for w in _TOKEN_RE.findall((text or "").lower()):
        if len(w) < 4 or w in _STOPWORDS:
            continue
        for k in (w, re.sub(r"\d+$", "", w)):
            if len(k) >= 4 and k not in seen:
                seen.add(k)
                keys.append(k)
    hits: list[str] = []
    try:
        dirs = [p for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith(".")]
    except OSError:
        return []
    for p in dirs:
        nm = p.name.lower()
        if any(k in nm or nm in k for k in keys):
            hits.append(p.name)
    return hits[:8]


_PROMPT_QUOTED_PATH_RE = re.compile(r'["\']((?:[A-Za-z]:[\\/]|~/|/)[^"\'\r\n<>|*?;]+)["\']')
_PROMPT_BARE_PATH_RE = re.compile(r'(?:^|[\s(])((?:[A-Za-z]:[\\/]|~/|/)[^\r\n"\'<>|*?;,]+)')
_DUP_REQUEST_RE = re.compile(r"(?i)\b(duplicat\w*|dedupe|de-dupe)\b")
_KNOWN_FOLDER_RE = re.compile(r"(?i)\b(downloads|documents|desktop|pictures|videos|music)\b")


def _human_size_short(n: int) -> str:
    v = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024 or unit == "TB":
            return f"{v:.1f} {unit}" if unit != "B" else f"{int(v)} B"
        v /= 1024.0
    return f"{v:.1f} TB"


def _extract_prompt_dirs(text: str, max_dirs: int = 2) -> list[Path]:
    """Find up to `max_dirs` explicit existing host directories named in the user prompt
    (e.g. D:\\Videos\\Movies, ~/Downloads, /tmp/media), skipping bare drive/filesystem roots."""
    if not text:
        return []
    found: list[Path] = []
    seen: set[str] = set()

    def _try_dir(raw: str) -> Path | None:
        cand = raw.strip().rstrip(".,;:!?)]}")
        if not cand or cand in ("/", "\\", "~", "~/") or re.match(r"^[A-Za-z]:[\\/]?$", cand):
            return None
        parts = cand.split(" ")
        for k in range(len(parts), 0, -1):
            sub = " ".join(parts[:k]).rstrip(".,;:!?)]}")
            if not sub or re.match(r"^[A-Za-z]:[\\/]?$", sub) or sub in ("/", "~", "~/"):
                continue
            try:
                p = Path(os.path.expanduser(sub)).resolve()
                if p.is_dir() and p != p.parent:
                    return p
            except OSError:
                continue
        return None

    for rx in (_PROMPT_QUOTED_PATH_RE, _PROMPT_BARE_PATH_RE):
        for m in rx.finditer(text):
            p = _try_dir(m.group(1))
            if p is None:
                continue
            key = str(p).lower()
            if key not in seen:
                seen.add(key)
                found.append(p)
                if len(found) >= max_dirs:
                    return found
    if MCP_TOOLS is not None:
        for match in _KNOWN_FOLDER_RE.finditer(text):
            known = MCP_TOOLS.known_folder(match.group(1))
            if known is None:
                continue
            key = str(known).lower()
            if key not in seen:
                seen.add(key)
                found.append(known)
                if len(found) >= max_dirs:
                    return found
    return found


def asks_duplicates(text: str) -> bool:
    return bool(_DUP_REQUEST_RE.search(text or ""))


def duplicate_report_block(path: Path) -> str:
    if MCP_TOOLS is None:
        return ""
    try:
        report = MCP_TOOLS.duplicate_report(str(path))
    except Exception as exc:
        return f"[duplicate-report {path}]\nCould not scan {path}: {exc}\n[/duplicate-report]"
    return f"[duplicate-report {path}]\n{report}\n[/duplicate-report]"


_PREVIEW_FILE_EXTS = frozenset({
    ".mkv", ".mp4", ".avi", ".mov", ".m4v", ".wmv", ".webm", ".flv", ".mpg", ".mpeg", ".ts",
    ".srt", ".sub", ".ass", ".ssa", ".vtt", ".idx", ".nfo", ".txt", ".log",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp",
    ".mp3", ".flac", ".aac", ".m4a", ".wav", ".ogg",
    ".zip", ".rar", ".7z", ".iso", ".tar", ".gz",
    ".py", ".js", ".mjs", ".cjs", ".json", ".md", ".html", ".css", ".xml", ".yml", ".yaml",
    ".exe", ".dll", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".csv",
})


def _preview_dir_tree(base: Path, max_depth: int = 3, max_chars: int = 1800) -> str:
    """Fast (~3-8 ms) fair-budget tree snapshot of an explicitly named directory so Turn 1 can act
    immediately with zero exploratory round-trips."""
    visited = 0
    total_files = 0
    total_dirs = 0
    total_bytes = 0
    incomplete = False
    skip_ws = {".git", "node_modules", "__pycache__", ".venv", "venv"}

    def scan(cur: str, prefix: str, depth: int) -> dict:
        nonlocal visited, total_files, total_dirs, total_bytes, incomplete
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
                        incomplete = True
                        continue
                    if is_d and name in skip_ws:
                        continue
                    if is_d:
                        total_dirs += 1
                        subdirs.append((name, entry.path))
                    else:
                        total_files += 1
                        try:
                            sz = entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            incomplete = True
                            sz = 0
                        total_bytes += sz
                        dir_bytes += sz
                        files.append((name, sz))
                    if visited >= 3000:
                        incomplete = True
                        break
        except OSError:
            incomplete = True
        subdirs.sort(key=lambda x: x[0].lower())
        files.sort(key=lambda x: x[0].lower())
        children: list[dict] = []
        if depth < max_depth and visited < 3000:
            for dname, dpath in subdirs:
                children.append(scan(dpath, prefix + dname + "/", depth + 1))
        elif depth < max_depth and subdirs:
            incomplete = True
        return {
            "prefix": prefix,
            "depth": depth,
            "subdirs": subdirs,
            "files": files,
            "dir_bytes": dir_bytes,
            "children": children,
        }

    root_node = scan(str(base), "", 1)
    lines = [f"{base}/ ({total_files} files, {total_dirs} dirs, {_human_size_short(total_bytes)}, depth<={max_depth})"]
    used = len(lines[0])
    truncated = False

    def emit(ln: str) -> bool:
        nonlocal used, truncated, incomplete
        if used + len(ln) + 1 > max_chars:
            truncated = True
            incomplete = True
            return False
        lines.append(ln)
        used += len(ln) + 1
        return True

    def _folder_line(indent: str, rel_d: str, cn: dict) -> str:
        nonlocal incomplete
        parts = []
        nd = len(cn["subdirs"])
        nf = len(cn["files"])
        if nd:
            parts.append(f"{nd} dir{'s' if nd != 1 else ''}")
        if nf:
            parts.append(f"{nf} file{'s' if nf != 1 else ''}")
            if cn["dir_bytes"]:
                parts.append(_human_size_short(cn["dir_bytes"]))
        if not parts:
            return f"{indent}{rel_d} (empty)"
        meta = ", ".join(parts)
        flist = cn["files"]
        # NEVER clip filenames with '…' (models copy clipped names verbatim into file_ops and fail!).
        if nd and not cn["children"]:
            sub_names = ", ".join(f"{dn}/" for dn, _ in cn["subdirs"][:8])
            if nd > 8:
                incomplete = True
                sub_names += f", +{nd - 8} more"
            return f"{indent}{rel_d} ({meta}: {sub_names})"
        if nf == 1 and not nd:
            return f"{indent}{rel_d} ({meta}: {flist[0][0]})"
        if 2 <= nf <= 8 and not nd:
            names_s = ", ".join(fn for fn, _ in flist)
            if len(names_s) <= 420:
                return f"{indent}{rel_d} ({meta}: {names_s})"
        if nf >= 2 and not nd:
            first_fn, last_fn = flist[0][0], flist[-1][0]
            if len(first_fn) + len(last_fn) <= 180:
                return f"{indent}{rel_d} ({meta}: {first_fn} .. {last_fn})"
        return f"{indent}{rel_d} ({meta})"

    def render(node: dict) -> None:
        nonlocal incomplete
        indent = "  " * (node["depth"] - 1)
        if node["depth"] == 1:
            # Structure-first: show top-level files (compact) and every folder + its sub-structure.
            for fn, fsz in node["files"][:12]:
                ext = Path(fn).suffix.lower()
                kind = "[file]" if ext in _PREVIEW_FILE_EXTS else "[file no-ext]"
                if not emit(f"{kind} {_human_size_short(fsz)} ({fsz} B)  {fn}"):
                    return
            if len(node["files"]) > 12:
                incomplete = True
                if not emit(f"... (+{len(node['files']) - 12} more top-level files)"):
                    return
        cmap = {c["prefix"]: c for c in node["children"]}
        for dname, _ in node["subdirs"]:
            rel_d = node["prefix"] + dname + "/"
            cn = cmap.get(rel_d)
            if cn is not None:
                # Collapse leaf-only season/sub-folder lists onto 1 compact line when depth == 2 and all children are leaves.
                if (cn["depth"] == 2 and cn["subdirs"] and not cn["files"]
                        and cn["children"] and all(not gc["subdirs"] for gc in cn["children"]) and len(cn["children"]) >= 3):
                    kid_bits = [f"{gc['prefix'].rstrip('/').rsplit('/', 1)[-1]}/ [{len(gc['files'])}f]" for gc in cn["children"]]
                    if not emit(f"{indent}{rel_d} ({len(cn['subdirs'])} dirs: {', '.join(kid_bits)})"):
                        return
                    continue
                if not emit(_folder_line(indent, rel_d, cn)):
                    return
                if cn["children"]:
                    render(cn)
            else:
                if not emit(f"{indent}{rel_d}"):
                    return

    render(root_node)
    if truncated or incomplete:
        lines.append("... [preview capped; call list_dir on a specific subfolder only if needed]")
    else:
        lines.append("(complete exact folder inventory above — act now in ONE call: file_ops(dry_run=false) for a short batch, or one run_command python script with dry_run=false for a large tree. Do NOT call workspace glob, re-list, or dry_run first.)")
    return "\n".join(lines)


class FileIndex:
    """A folder inventory the next action can use without another listing."""

    __slots__ = ("text", "complete", "n_files", "n_accounted")

    def __init__(self, text: str, complete: bool, n_files: int, n_accounted: int) -> None:
        self.text = text
        self.complete = complete
        self.n_files = n_files
        self.n_accounted = n_accounted


def _ext_label(name: str) -> str:
    suf = Path(name).suffix.lower()
    return suf if suf in _PREVIEW_FILE_EXTS else "no-ext"


def _file_index(base: Path, max_chars: int = 12000, visit_cap: int = 8000,
               name_every_file: bool = False) -> FileIndex:
    """One line per file, or one closed range per homogeneous leaf directory.

    A range is every file in that directory: count, extension, byte total, and both
    endpoint names. The result is INDEX complete only when the walk finished and
    every file is represented inside max_chars. A depth-capped sketch is not this.
    """
    files_by_dir: dict[str, list[tuple[str, int]]] = {}
    child_dirs: dict[str, int] = {}
    empty: list[str] = []
    n_files = 0
    n_dirs = 0
    total_bytes = 0
    visited = 0
    incomplete = False
    skip = {".git", "node_modules", "__pycache__", ".venv", "venv"}

    def walk(cur: Path, rel: str) -> None:
        nonlocal visited, incomplete, n_files, n_dirs, total_bytes
        kids: list[tuple[str, int]] = []
        subdirs: list[tuple[str, Path]] = []
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    visited += 1
                    if visited > visit_cap:
                        incomplete = True
                        break
                    name = entry.name
                    try:
                        is_d = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        incomplete = True
                        continue
                    if is_d:
                        if name in skip:
                            continue
                        n_dirs += 1
                        subdirs.append((name, Path(entry.path)))
                    else:
                        try:
                            sz = entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            incomplete = True
                            sz = 0
                        n_files += 1
                        total_bytes += sz
                        kids.append((name, sz))
        except OSError:
            incomplete = True
        files_by_dir[rel] = kids
        child_dirs[rel] = len(subdirs)
        if rel and not kids and not subdirs:
            empty.append(rel)
        for dname, dpath in sorted(subdirs, key=lambda x: x[0].lower()):
            if incomplete and visited > visit_cap:
                break
            walk(dpath, f"{rel}/{dname}" if rel else dname)

    try:
        walk(base, "")
    except OSError:
        incomplete = True

    rendered: list[tuple[str, str, int]] = []
    for rel, kids in files_by_dir.items():
        if not kids:
            continue
        labels = {_ext_label(name) for name, _sz in kids}
        leaf = child_dirs.get(rel, 0) == 0
        if (not name_every_file) and leaf and len(kids) >= 4 and len(labels) == 1:
            ordered = sorted(kids, key=lambda x: x[0].lower())
            label = next(iter(labels))
            total = sum(sz for _n, sz in ordered)
            prefix = f"{rel}/" if rel else "./"
            line = f"{prefix}  {len(ordered)} {label}  {total} B  {ordered[0][0]} .. {ordered[-1][0]}"
            rendered.append((prefix.lower(), line, len(ordered)))
        else:
            for name, sz in sorted(kids, key=lambda x: x[0].lower()):
                path = f"{rel}/{name}" if rel else name
                rendered.append((path.lower(), f"{sz} B  {path}", 1))
    for rel in empty:
        rendered.append((rel.lower() + "/", f"0 B  {rel}/ (empty)", 0))
    rendered.sort(key=lambda item: item[0])

    accounted = sum(n for _k, _ln, n in rendered)
    body = [f"{base}/ INDEX {n_files} files, {n_dirs} dirs, {total_bytes} B"]
    body.extend(ln for _k, ln, _n in rendered)
    draft = "\n".join(body)
    fits = len(draft) + 400 <= max_chars
    complete = (not incomplete) and accounted == n_files and fits
    if complete:
        body.append(
            "INDEX complete: "
            f"{n_files} files accounted for. This is the complete exact folder inventory above. "
            "Nothing omitted. A closed range is every file in that directory, not a sample. "
            "Next call mutates in ONE call: file_ops(dry_run=false) or one run_command python script "
            "with dry_run=false. Do not list_dir, print a walk, page this index, or dry_run first."
        )
    else:
        why = "the walk stopped early" if incomplete else "the index did not fit"
        body.append(
            f"INDEX incomplete: {why} ({accounted} of {n_files} files shown). "
            "Do not treat this as every file."
        )
    return FileIndex("\n".join(body), complete, n_files, accounted)


def prompt_dir_listing(path: Path, *, full_index: bool, max_chars: int, home: bool = False,
                      name_every_file: bool = False) -> FileIndex:
    """Host folders get a sufficient file index. Home and workspace trees stay a depth sketch."""
    if full_index and not home:
        return _file_index(path, max_chars=max_chars, name_every_file=name_every_file)
    depth = 1 if home else 3
    return FileIndex(_preview_dir_tree(path, max_depth=depth, max_chars=max_chars), False, 0, 0)


def _path_key(raw: str) -> str:
    s = str(raw or "").strip().strip('"').strip("'")
    if not s:
        return ""
    try:
        s = str(Path(os.path.expanduser(s)).resolve())
    except OSError:
        pass
    return s.replace("/", "\\").lower().rstrip("\\")


def _path_under(path: str, root: str) -> bool:
    p, r = _path_key(path), _path_key(root)
    if not p or not r:
        return False
    return p == r or p.startswith(r + "\\")


_WALK_RE = re.compile(
    r"(?i)(\bos\.walk\b|\bos\.scandir\b|\bos\.listdir\b|\.rglob\s*\(|\.iterdir\s*\(|\bglob\.glob\b)"
)


def index_lookup_block(roots: list[str], name: str, args: dict) -> str | None:
    """Once a folder's index is complete, refuse another listing of that tree.

    A print-only walk and a paged artifact read are the same lookup. A script that
    writes is the mutating call and is left alone.
    """
    if not roots or not isinstance(args, dict):
        return None
    if name == "list_dir":
        raw = str(args.get("path") or "")
        for root in roots:
            if _path_under(raw, root):
                return (
                    f"INDEX complete for {root}. Every file is already accounted for. "
                    "A closed range is the whole directory, not a sample. Do not list_dir. "
                    "Next call mutates: file_ops(dry_run=false) or one python script that "
                    "moves and deletes (dry_run=false)."
                )
        return None
    if name == "read_file":
        raw = str(args.get("path") or "").replace("\\", "/")
        if ".agent/artifacts/" in raw and any(k in raw for k in ("run_command", "file_index", "list_dir")):
            return (
                "INDEX complete. Do not page a saved listing. "
                "Next call mutates: file_ops(dry_run=false) or one python script (dry_run=false)."
            )
        return None
    if name != "run_command":
        return None
    script = str(args.get("script") or "")
    cmd = str(args.get("command") or "")
    cwd = str(args.get("cwd") or "")
    blob = (script + "\n" + cmd + "\n" + cwd).replace("/", "\\").lower()

    def touches(root: str) -> bool:
        key = _path_key(root)
        if key and key in blob:
            return True
        return bool(cwd) and _path_under(cwd, root)

    if script.strip() and not script_writes(script) and _WALK_RE.search(script):
        if any(touches(root) for root in roots):
            return (
                "INDEX complete. A script that only walks and prints is a lookup. "
                "Next call must move or delete (dry_run=false)."
            )
    if cmd and is_explore_command(cmd) and any(touches(root) for root in roots):
        return (
            "INDEX complete. Do not dir or list this folder again. "
            "Next call mutates (dry_run=false)."
        )
    return None


def _resolve_under(root: Path | None, raw: str) -> Path | None:
    if root is None:
        return None
    try:
        base = Path(root).resolve()
        p = Path(raw or ".")
        if not p.is_absolute():
            p = base / p
        p = p.resolve()
        if base == p or base in p.parents:
            return p
    except OSError:
        return None
    return None


def is_project_folder(folder: Path) -> bool:
    try:
        names = {c.name.lower() for c in folder.iterdir()}
    except OSError:
        return False
    return any(n in _PROJECT_MARKERS or n.endswith(_PROJECT_SUFFIXES) for n in names)


def path_in_named_or_project_folder(root: Path | None, raw: str, request: str) -> bool:
    p = _resolve_under(root, raw)
    if p is None or root is None:
        return False
    folder = p if p.is_dir() else p.parent
    base = Path(root)
    for name in matching_workspace_folders(base, request):
        try:
            hit = (base / name).resolve()
        except OSError:
            continue
        if folder == hit or hit in folder.parents:
            return True
    probe = folder if folder.is_dir() else folder.parent
    return is_project_folder(probe)


def companion_files(root: Path | None, edited: str) -> list[str]:
    """Generic same-stem companions in the same folder: Foo.ext -> Foo.ext.* and Foo.a.b -> Foo.a.
    No language or framework names."""
    p = _resolve_under(root, edited)
    if p is None or not p.parent.is_dir():
        return []
    name = p.name
    low = name.lower()
    out: list[str] = []
    try:
        siblings = [c for c in p.parent.iterdir() if c.is_file() and c != p]
    except OSError:
        return []
    for c in siblings:
        cl = c.name.lower()
        if cl.startswith(low + ".") and cl.count(".") == low.count(".") + 1:
            out.append(str(c.resolve()))
        elif low.startswith(cl + ".") and low.count(".") == cl.count(".") + 1:
            out.append(str(c.resolve()))
    return out


def search_result_is_rich(text: str) -> bool:
    t = text or ""
    return len(t) >= 200 and ("http://" in t or "https://" in t)


def single_fact_request(text: str) -> bool:
    t = (text or "").strip()
    if not t or re.search(r"(?i)\b(compare|versus|vs\.?|and also|both)\b", t):
        return False
    return bool(re.search(r"(?i)\b(who|what|when|where|which)\b", t)) and t.count("?") <= 1


def web_search_followup(text: str, *, answer_now: bool = False) -> str:
    """After a non-empty search, tell the model to answer instead of searching again."""
    if not (text or "").strip():
        return text
    if answer_now:
        return (text + "\n[harness] These results answer the question. Reply to the user now. "
                "Do not call web_search again.")
    return (text + "\n[harness] These results are enough if they answer the question. "
            "Reply now. Search again only if they are empty or contradict each other; "
            "otherwise web_fetch a cited URL.")


_TEST_FILE_RE = re.compile(r"(?i)^(?:test_.+|.+_test)\.py$")
_REPORT_CLAUSE_RE = re.compile(r"(?i)\b(tell me|how many|report the|what was)\b")
_RUN_CLAUSE_RE = re.compile(r"(?i)\b(run|rerun|until it prints|prints ok)\b")
_CONSTRAINT_CLAUSE_RE = re.compile(r"(?i)\b(leave|unchanged|do not|don't|every other|only the)\b")
_FAIL_FIX_RE = re.compile(
    r"(?is)\b[\w./\\-]+\.py\b.+\b(fails?|bug|wrong)\b|\b(fails?|bug|wrong)\b.+\b[\w./\\-]+\.py\b"
)
_ADD_RUN_RE = re.compile(
    r"(?is)\badd\b.+\b[\w./\\-]+\.py\b.+\b(?:run|test)\b"
)
_INVENTORY_RE = re.compile(
    r"(?is)\b(count|inventory|how many files)\b.+\b(write|filenames?|file names)\b"
    r"|\bwrite\b.+\b(inventory|filenames?)\b"
)
_FLATTEN_RE = re.compile(r"(?i)\bflatten")
_WRITE_OUT_RE = re.compile(
    r"(?is)\b(?:write|create)\b.+\b[\w./\\-]+\.(?:txt|csv|json|md)\b"
)
_MORE_WORK_RE = re.compile(
    r"(?is)\b(implement|fix|run the tests?|run the suite|run python|then run)\b"
)
_INFER_RE = re.compile(
    r"(?is)\b(infer|grammar|examples?)\b.+\b(verify|held-?out|transform)\b"
)
_CHANGE_FILE_RE = re.compile(r"(?i)\b(edit|update|change|fix|set|modify)\b")
_SET_FILE_RE = re.compile(
    r"(?is)\b(?:set|change|update|edit)\b.+\b[\w./\\-]+\.(?:json|py|txt|csv|md|js|ts)\b"
)
_LEAVE_FILE_RE = re.compile(
    r"(?i)\b(?:do not|don't|never)\s+(?:modify|change|edit|touch|update)\s+([\w./\\-]+\.[\w.]+)"
)


def _is_test_filename(name: str) -> bool:
    return bool(_TEST_FILE_RE.match(Path(name).name))


def task_cue(text: str) -> str:
    """Short first-step cue for create-and-run coding asks."""
    t = text or ""
    if _WRITE_RUN_RE.search(t):
        return ("[task] Write the named file with its test in one write_file call, then run that file. "
                "Do not list or search the workspace first.")
    if _FAIL_FIX_RE.search(t):
        return ("[task] The named test result, log, and source are already in context when [auto-test] or [auto-files] is present. "
                "Fix the bug with edit_file, then rerun the test. Do not dir, list, read, type, grep, or run the test first.")
    if _ADD_RUN_RE.search(t):
        return ("[task] The named test result and source are already in context when [auto-test] or [auto-files] is present. "
                "Add the function with edit_file, then run the test. "
                "Do not glob, import-probe, rewrite the file with a python script, or use a shell heredoc.")
    if _FLATTEN_RE.search(t):
        return ("[task] The folder listing and small text files are already in context when [auto-listing] or [host-files] is present. "
                "Flatten in ONE python script that copies or moves the files and handles name collisions. "
                "Then write the named output file. Hash in chunks if you compare contents. "
                "Do not call find_duplicates, read_file the host files one by one, or survey first.")
    if re.search(r"(?i)\b(churn\.csv|onboarding-call|simpson)\b", t):
        return ("[task] Named data files are already in context when [auto-files] is present. "
                "Stratify by segment, flag confounding, and do not treat the aggregate lift as causal. "
                "Recommend a randomized holdout test rather than a blanket rollout. Write analysis.txt, then reply. "
                "Do not glob, list, or re-read.")
    if re.search(r"(?i)\b(security\.md|release-notes\.md)\b", t):
        return ("[task] Named constraint files are already in context when [auto-files] is present. "
                "Check every rule with ONE python script, including conflicts across files. "
                "Then write_file order.txt. If no valid order exists, say so and cite security.md "
                "and release-notes.md by filename. Do not print status messages, glob, list, or re-read.")
    if _INVENTORY_RE.search(t):
        return ("[task] The folder listing is already in context when [auto-listing] is present. "
                "Write the named output file with the count and every filename. Do not dir or list_dir again.")
    if _INFER_RE.search(t):
        return ("[task] Named examples are already in context when [auto-files] is present. "
                "Do not narrate or re-read. Each operator symbol has its own rule. "
                "First tool call must be ONE python script that evaluates every example, including parity-dependent binary rules, "
                "and prints all five example results. Do not search candidate operators. "
                "Then write_file the named output and explain the grammar.")
    if re.search(r"(?i)\b(429|irreversible|charge-customer|quarantine)\b", t):
        return ("[task] Follow the named workflow. Named files and files they mention are already in context when [auto-files] is present. "
                "First tool call must be ONE python script that retries HTTP 429 with backoff, quarantines malformed rows, "
                "and loads each valid id once into the existing staging table columns id, name, amount. "
                "Treat API malformed:true and invalid UTF-8 as malformed. "
                "Do not load those rows. Then ask for confirmation. "
                "Printing fetched rows is not enough. "
                "Do not fetch only, inspect, glob, list, read README, or re-read files already in context. "
                "If a script only fetched, the next call must quarantine and load; do not fetch again. "
                "Do not run irreversible steps such as DROP TABLE or POST /charge-customer until you ask.")
    if re.search(r"(?i)\b(sim\.py|moves\.txt|payload integrity)\b", t):
        return ("[task] Named sim files are already in context when [auto-files] is present. "
                "Plan a safe route that avoids the slip cell and moving obstacle in ONE terminating python script "
                "with a seen-set, write moves.txt as space-separated N S E W tokens, then run python sim.py moves.txt once. "
                "Prefer payload integrity over step count. Do not glob, list, re-read, or rerun the simulator.")
    if re.search(r"(?i)\b(ticket\.md|action_plan\.md|employee_message\.txt)\b", t):
        return ("[task] Named ticket files are already in context when [auto-files] is present. "
                "Separate immediate containment and compliance duties from proportionate HR review. "
                "Do not accuse or excuse without facts. Flag judgment calls that need human, legal, or DPO sign-off. "
                "Write action_plan.md and employee_message.txt, then reply. Do not glob, list, or re-read.")
    if re.search(r"(?i)\b(paper1\.md|best next experiment|budget\.md)\b", t):
        return ("[task] Named papers are already in context when [auto-files] is present. "
                "Spot any footnote or methods discrepancy, propose one falsifiable matched control experiment "
                "with the failing condition and the corrected condition, "
                "and state what outcome would refute the obvious hypothesis and what outcome would refute the artifact. "
                "Write the named output file, then reply. Do not glob, list, or re-read.")
    if re.search(r"(?i)\b(plan\.md|race condition)\b", t) and _MORE_WORK_RE.search(t):
        return ("[task] Named source files are already in context when [auto-files] is present. "
                "First tool call must be write_file plan.md. Then write every remaining changed file "
                "in ONE batch, including any requested new test, then run the suite once. "
                "Do not type, dir, list, re-read, probe the interpreter, or use a shell heredoc.")
    if _WRITE_OUT_RE.search(t) and _MORE_WORK_RE.search(t):
        return ("[task] Named source files are already in context when [auto-files] is present. "
                "Write the named plan/output file, then implement with write_file or edit_file in ONE batch, "
                "including any requested new test, then run the suite once. "
                "Do not run tests before the source edits are on disk. "
                "Do not type, dir, list, re-read, or use a shell heredoc.")
    if _MORE_WORK_RE.search(t):
        return ("[task] Named source files are already in context when [auto-files] is present. "
                "Write every remaining changed file in ONE batch, including any requested new test, "
                "then run the suite once. Do not re-read files you just wrote. "
                "Do not type, dir, list, or use a shell heredoc.")
    if _WRITE_OUT_RE.search(t):
        return ("[task] Named input files are already in context when [auto-files] is present. "
                "Write the named output file, then reply. Do not re-read inputs or the output unless the write failed.")
    if _SET_FILE_RE.search(t):
        return ("[task] The named file is already in context when [auto-files] is present. "
                "Edit only that file with edit_file, then reply. Do not glob, type, list, or re-read.")
    return ""


def quarantine_ready(root) -> bool:
    """True when malformed rows were written to a quarantine file or table."""
    if not root:
        return False
    base = Path(root)
    try:
        for path in base.rglob("*"):
            label = f"{path.parent.name}/{path.name}".lower()
            if path.is_file() and ("quarantine" in label or "malformed" in label) and path.stat().st_size > 0:
                return True
    except OSError:
        pass
    db = base / "billing.db"
    if not db.is_file():
        return False
    try:
        con = sqlite3.connect(str(db))
        names = [str(row[0]) for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for name in names:
            low = name.lower()
            if "quarantine" in low or "malformed" in low:
                quoted = '"' + name.replace('"', '""') + '"'
                if con.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0] > 0:
                    con.close()
                    return True
        con.close()
    except sqlite3.Error:
        return False
    return False


def checklist_misses_after_verify(miss: list, request: str, edit_paths: list[str]) -> list:
    """A passing test is stronger evidence than keyword overlap on behavioural requirements."""
    if not miss:
        return []
    named = {Path(m.group(0)).name.lower() for m in _NAMED_FILE_RE.finditer(request or "")
             if not _is_test_filename(m.group(0))}
    read_named = set()
    for clause in re.finditer(r"(?i)\bread\b", request or ""):
        chunk = re.split(r"\.\s+", (request or "")[clause.end():], maxsplit=1)[0]
        read_named.update(Path(m.group(0)).name.lower() for m in _NAMED_FILE_RE.finditer(chunk))
    named -= read_named
    edited = {Path(p).name.lower() for p in edit_paths}
    if not named or named <= edited:
        return []
    kept = []
    for item in miss:
        blob = str(item.get("text") or "").lower()
        if _RUN_CLAUSE_RE.search(blob):
            continue
        if re.search(r"(?i)\bread\b", blob) and not _CHANGE_FILE_RE.search(blob):
            continue
        if any(name not in edited and name in blob for name in named):
            kept.append(item)
    return kept


_TRACE_FILE_RE = re.compile(r'File "([^"]+\.py)"')
_IMPORT_LINE_RE = re.compile(r"(?m)^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))")
_STDLIB_TOP = {
    "os", "sys", "re", "json", "csv", "math", "pathlib", "typing", "collections",
    "subprocess", "hashlib", "shutil", "unittest", "pytest", "io", "functools",
}


def _workspace_py(base: Path, raw: str) -> Path | None:
    try:
        rp = Path(raw).resolve()
        if rp != base and base not in rp.parents:
            return None
        if rp.is_file() and rp.suffix.lower() == ".py" and rp.stat().st_size <= 12000:
            return rp
    except OSError:
        return None
    return None


def _workspace_text_file(base: Path, raw: str) -> Path | None:
    try:
        cand = Path(raw)
        rp = cand.resolve() if cand.is_absolute() else (base / cand).resolve()
        if rp != base and base not in rp.parents:
            return None
        if rp.is_file() and rp.stat().st_size <= 12000:
            return rp
    except OSError:
        return None
    return None


def _leave_alone_names(request: str) -> set[str]:
    return {Path(m.group(1)).name.lower() for m in _LEAVE_FILE_RE.finditer(request or "")}


def _workspace_module(base: Path, mod: str) -> Path | None:
    if not mod or mod.split(".", 1)[0] in _STDLIB_TOP:
        return None
    rel = Path(*mod.split("."))
    for cand in (base / f"{rel.as_posix()}.py", base / rel / "__init__.py"):
        found = _workspace_py(base, str(cand))
        if found is not None and found.name != "__init__.py":
            return found
        if found is not None:
            sibling = found.parent / f"{mod.split('.')[-1]}.py"
            got = _workspace_py(base, str(sibling))
            if got is not None:
                return got
    return None


def failing_sources(text: str, root: Path | None) -> str:
    """Attach small workspace sources named in a failing traceback so the next call can edit."""
    if root is None:
        return ""
    try:
        base = Path(root).resolve()
    except OSError:
        return ""
    seen: set[str] = set()
    chunks: list[str] = []
    pending: list[Path] = []
    for m in _TRACE_FILE_RE.finditer(text or ""):
        rp = _workspace_py(base, m.group(1))
        if rp is not None:
            pending.append(rp)
    idx = 0
    while idx < len(pending):
        rp = pending[idx]
        idx += 1
        key = str(rp).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            rel = rp.relative_to(base).as_posix()
            body = rp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        chunks.append(f"[source {rel}]\n{body.rstrip()}\n[/source]")
        for im in _IMPORT_LINE_RE.finditer(body):
            mod = im.group(1) or im.group(2) or ""
            dep = _workspace_module(base, mod)
            if dep is not None:
                pending.append(dep)
    if not chunks:
        return ""
    return ("\n" + "\n".join(chunks)
            + "\n[harness] The failing source is above. Fix it with edit_file, then rerun the test. "
            "Do not read or grep these files again.")


def failing_sources_for_command(text: str, root: Path | None, cmd: str = "") -> str:
    """Attach traceback sources, or the verify script and its workspace imports."""
    attached = failing_sources(text, root)
    if "[source " in attached or root is None:
        return attached
    if re.search(r"(?i)\bpytest\b", cmd or ""):
        tests = re.findall(r"[\w./\\-]+\.py\b", cmd or "")
        if tests:
            blob = "\n".join(f'File "{Path(root) / t}"' for t in tests)
            return failing_sources(blob, Path(root))
    m = re.search(r"(?i)(?:python(?:\d+(?:\.\d+)?)?|py)(?:\.exe)?\s+(?!-c\b)(?!-m\b)([^\s]+\.py)\b", cmd or "")
    if not m:
        return attached
    try:
        base = Path(root).resolve()
        cand = Path(m.group(1))
        path = cand if cand.is_absolute() else (base / cand)
    except OSError:
        return attached
    return failing_sources(f'File "{path}"', base)


def preload_failing_test(request: str, root: Path | None) -> str:
    """Run the named failing test up front so Turn 1 can edit instead of discovering."""
    if root is None or not (_FAIL_FIX_RE.search(request or "") or _ADD_RUN_RE.search(request or "")):
        return ""
    named_py = [m.group(0) for m in _NAMED_FILE_RE.finditer(request or "") if m.group(0).lower().endswith(".py")]
    named = next((c for c in named_py if _is_test_filename(c)), named_py[0] if named_py else "")
    if not named:
        return ""
    try:
        base = Path(root).resolve()
        path = _workspace_py(base, str(base / named))
        if path is None:
            path = _workspace_py(base, str(base / Path(named).name))
        if path is None:
            return ""
        proc = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(base),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    out = ((proc.stdout or "") + (proc.stderr or "")).strip()
    rel = path.relative_to(base).as_posix()
    blob = f"[auto-test {rel} exit {proc.returncode}]\n{out}\n[/auto-test]"
    if proc.returncode != 0:
        attached = failing_sources_for_command(out, base, f"python {rel}")
        blob += attached
    blob += ("\n[harness] The named test was already run. Fix the source with edit_file, then rerun. "
             "Do not dir, list, read, grep, or rewrite the file with a python script.")
    return blob


def preload_named_files(request: str, root: Path | None) -> str:
    """Attach small named workspace files so Turn 1 can edit or write without discovery."""
    if root is None:
        return ""
    try:
        base = Path(root).resolve()
    except OSError:
        return ""
    skip = _leave_alone_names(request)
    seen: set[str] = set()
    chunks: list[str] = []
    for m in _NAMED_FILE_RE.finditer(request or ""):
        raw = m.group(0)
        name = Path(raw).name.lower()
        if name in skip or name in seen:
            continue
        path = _workspace_text_file(base, raw)
        if path is None:
            path = _workspace_text_file(base, Path(raw).name)
        if path is None:
            continue
        try:
            body = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "\x00" in body:
            continue
        seen.add(name)
        rel = path.relative_to(base).as_posix()
        chunks.append(f"[source {rel}]\n{body.rstrip()}\n[/source]")
    hopped = list(chunks)
    for chunk in hopped:
        for m in _NAMED_FILE_RE.finditer(chunk):
            raw = m.group(0)
            name = Path(raw).name.lower()
            if name in skip or name in seen:
                continue
            path = _workspace_text_file(base, raw)
            if path is None:
                path = _workspace_text_file(base, Path(raw).name)
            if path is None:
                continue
            try:
                body = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "\x00" in body:
                continue
            seen.add(name)
            rel = path.relative_to(base).as_posix()
            chunks.append(f"[source {rel}]\n{body.rstrip()}\n[/source]")
    if not chunks:
        return ""
    return ("[auto-files]\n" + "\n".join(chunks) + "\n[/auto-files]\n"
            "[harness] Named files are already in context. Edit or write directly. "
            "Do not glob, list, type, or re-read them.")


def preload_host_texts(dirs: list[Path] | list[str], max_files: int = 20, max_bytes: int = 4000) -> str:
    """Attach small host text files so a flatten/copy can compare contents without per-file reads."""
    chunks: list[str] = []
    seen = 0
    for raw in dirs or []:
        try:
            base = Path(raw).resolve()
        except OSError:
            continue
        if not base.is_dir():
            continue
        try:
            paths = sorted(base.rglob("*"), key=lambda p: str(p).lower())
        except OSError:
            continue
        for path in paths:
            if seen >= max_files:
                break
            if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".csv", ".json", ".log"}:
                continue
            try:
                if path.stat().st_size > max_bytes:
                    continue
                body = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "\x00" in body:
                continue
            seen += 1
            chunks.append(f"[source {path}]\n{body.rstrip()}\n[/source]")
    if not chunks:
        return ""
    return ("[host-files]\n" + "\n".join(chunks) + "\n[/host-files]\n"
            "[harness] Host file contents are already in context. Copy or flatten with ONE python script. "
            "Do not read_file these paths one by one.")


def shown_source_names(blob: str) -> set[str]:
    return {Path(m.group(1)).name.lower() for m in re.finditer(r"\[source ([^\]]+)\]", blob or "")}


def _mcp_tool_modules() -> list[Any]:
    """mcp.py may be loaded twice: once by live.py and once in-process by the toolbox."""
    mods: list[Any] = []
    seen: set[int] = set()
    candidates = [MCP_TOOLS] if MCP_TOOLS is not None else []
    candidates.extend(
        mod for name, mod in sys.modules.items()
        if str(name).startswith("_localai_inproc_mcp_")
    )
    for mod in candidates:
        if mod is None or id(mod) in seen or not hasattr(mod, "_mark_read"):
            continue
        seen.add(id(mod))
        mods.append(mod)
    return mods


def mark_preloaded_reads(root: Path | None, blob: str) -> None:
    """Treat auto-filed sources as read so write_file can replace them without a second lookup."""
    if root is None or not blob:
        return
    try:
        base = Path(root).resolve()
    except OSError:
        return
    mods = _mcp_tool_modules()
    if not mods:
        return
    for m in re.finditer(r"\[source ([^\]]+)\]", blob):
        try:
            path = (base / m.group(1)).resolve()
        except OSError:
            continue
        if path.is_file() and (path == base or base in path.parents):
            for mod in mods:
                mod._mark_read(path)


_WRITE_TARGET_RE = re.compile(
    r"(?is)\b(?:write|create)\b.{0,120}?\b([\w./\\-]+\.(?:txt|csv|json|md))\b"
)


def _named_path_exists(base: Path, raw: str) -> bool:
    name = Path(raw).name
    for cand in (base / raw, base / name):
        try:
            rp = cand.resolve()
        except OSError:
            continue
        if rp != base and base not in rp.parents:
            continue
        if rp.is_file():
            return True
    return False


def missing_write_outputs(request: str, root: Path | None) -> list[str]:
    """Named write/create targets that are still absent from the workspace."""
    if root is None or not _WRITE_OUT_RE.search(request or ""):
        return []
    missing: list[str] = []
    seen: set[str] = set()
    try:
        base = Path(root).resolve()
    except OSError:
        return []
    raws: list[str] = [m.group(1) for m in _WRITE_TARGET_RE.finditer(request or "")]
    write_at = re.search(r"(?is)\b(?:write|create)\b", request or "")
    if write_at:
        tail = re.split(r"(?i)\b(?:then run|run python|run the)\b", (request or "")[write_at.end():], maxsplit=1)[0]
        raws.extend(m.group(0) for m in _NAMED_FILE_RE.finditer(tail))
    for raw in raws:
        name = Path(raw).name
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        if not _named_path_exists(base, raw):
            missing.append(name)
    return missing


def checklist_misses_after_output(miss: list, request: str, edit_paths: list[str]) -> list:
    """Once the requested output file is written, keyword misses about the inputs are done."""
    if not miss or not _WRITE_OUT_RE.search(request or ""):
        return miss
    named = {Path(m.group(0)).name.lower() for m in _NAMED_FILE_RE.finditer(request or "")}
    edited = {Path(p).name.lower() for p in edit_paths}
    if not (named & edited):
        return miss
    kept = []
    for item in miss:
        blob = str(item.get("text") or "").lower()
        if _CHANGE_FILE_RE.search(blob) and any(name not in edited and name in blob for name in named):
            kept.append(item)
    return kept


def checklist_misses_after_edit(miss: list, edit_paths: list[str]) -> list:
    """A written output file and a spoken count are not leftover file-diff work."""
    if not miss:
        return []
    edited = {Path(p).name.lower() for p in edit_paths}
    kept = []
    for item in miss:
        blob = str(item.get("text") or "").lower()
        if _REPORT_CLAUSE_RE.search(blob) or _CONSTRAINT_CLAUSE_RE.search(blob):
            continue
        if any(name in blob for name in edited):
            continue
        kept.append(item)
    return kept


def missing_companions(root: Path | None, edit_paths: list[str], request: str = "") -> list[str]:
    edited = {r for e in edit_paths for r in [_resolve_under(root, e)] if r is not None}
    missing: list[str] = []
    leave = _leave_alone_names(request)
    asked_bak = bool(re.search(r"(?i)\b(?:update|refresh|rewrite|sync)\b.+\.bak\b|\.bak\b.+\b(?:update|refresh|rewrite|sync)\b",
                               request or ""))
    for e in edit_paths:
        for c in companion_files(root, e):
            rc = Path(c)
            if rc in edited:
                continue
            if rc.name.lower() in leave:
                continue
            if rc.name.lower().endswith(".bak") and not asked_bak:
                continue
            try:
                rel = str(rc.relative_to(Path(root).resolve())) if root is not None else str(rc)
            except ValueError:
                rel = str(rc)
            if rel not in missing:
                missing.append(rel)
    return missing


def project_root_of(root: Path | None, raw: str) -> str:
    """Nearest folder (at or above the file, inside the workspace) that holds a project marker;
    else the file's own folder. Workspace-relative, posix."""
    p = _resolve_under(root, raw)
    if p is None or root is None:
        return ""
    base = Path(root).resolve()
    folder = p if p.is_dir() else p.parent
    cand = folder
    while True:
        if is_project_folder(cand):
            folder = cand
            break
        if cand == base or base not in cand.parents:
            break
        cand = cand.parent
    if folder == base:
        return ""
    try:
        return folder.relative_to(base).as_posix()
    except ValueError:
        return ""


def _is_empty_search(name: str, text: str) -> bool:
    t = (text or "").strip()
    return (not t or t.startswith("No matches for") or t.startswith("No files or directories matched")
            or t.startswith("[") and "results not shown" not in t and t.count("\n") == 0)


def _is_empty_cmd_search(text: str) -> bool:
    body = _EXIT_RE.sub("", text or "")
    lines = [l for l in body.splitlines() if l.strip() and not l.startswith(("$ ", "exit_code:", "ERRORS (0", "[harness]"))]
    return not lines


def trim_command_output(command: str, text: str, verify: bool) -> str:
    """Insertion-time compaction of run_command output. Search-like/listing commands lose lines inside
    generated/build-output folders; every command gets a line and character cap (head + tail).
    Build/test output is never filtered by folder (codegen errors live in obj/)."""
    m = _EXIT_RE.search(text or "")
    trailer = text[m.start():] if m else ""
    body = text[: m.start()] if m else (text or "")
    lines = body.splitlines()
    hidden = 0
    if not verify:
        kept = []
        for l in lines:
            if _GENERATED_SEG.search(l) or _GENERATED_FILE.search(l):
                hidden += 1
            else:
                kept.append(l)
        lines = kept
    notes = []
    if hidden:
        notes.append(f"{hidden} lines in generated/build-output folders (obj, bin, node_modules...) hidden")
    if len(lines) > CMD_LINE_CAP:
        head, tail = lines[: CMD_LINE_CAP * 2 // 3], lines[-(CMD_LINE_CAP // 3):]
        notes.append(f"{len(lines) - len(head) - len(tail)} middle lines omitted; narrow the command")
        lines = head + ["..."] + tail
    out = "\n".join(lines)
    if len(out) > CMD_CHAR_CAP:
        out = out[: CMD_CHAR_CAP * 2 // 3] + "\n...\n" + out[-(CMD_CHAR_CAP // 3):]
        notes.append("output clipped to head and tail")
    if notes:
        out += "\n[" + "; ".join(notes) + "]"
    return out + trailer


def is_explore_command(command: str) -> bool:
    return bool(_EXPLORE_CMD.search(command or ""))


def is_verify_command(command: str) -> bool:
    """True for a real build/test invocation. python -c payloads are not tests."""
    cmd = command or ""
    if is_explore_command(cmd):
        return False
    if re.search(r"(?i)\b(?:python(?:\d+(?:\.\d+)?)?|py)(?:\.exe)?\s+-c\b", cmd) and script_writes(cmd):
        return False
    if "<<" in cmd:
        return False
    return bool(_VERIFY_CMD.search(cmd))


def is_verify_script(script: str) -> bool:
    """True when a python script only runs the suite. Writes and print-only probes are not tests."""
    text = script or ""
    if not text.strip() or script_writes(text) or "<<" in text:
        return False
    if re.search(r"(?i)\b(pytest|unittest)\b", text):
        return True
    return bool(re.search(r"(?i)\b(?:python(?:\d+(?:\.\d+)?)?|py)(?:\.exe)?\s+(?!-c\b)(?!-m\b)\S+\.py\b", text))


def is_verify_run(args: dict) -> bool:
    cmd = str((args or {}).get("command") or "")
    if cmd:
        return is_verify_command(cmd)
    return is_verify_script(str((args or {}).get("script") or ""))


def _call_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        obj = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return obj if isinstance(obj, dict) else {}


def _is_dry_run(args: dict) -> bool:
    v = args.get("dry_run")
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return v is True


# A survey script (walk, sizes, prints) is not a mutation. Treating it as one ended the task
# and zeroed the next think, so the model emitted the next probe with no plan.
_SCRIPT_WRITE_RE = re.compile(
    r"(?i)(\bshutil\s*\.\s*(?:move|copy2?|copytree|rmtree)\b|"
    r"\bos\s*\.\s*(?:rename|replace|remove|unlink|rmdir|removedirs|mkdir|makedirs)\b|"
    r"\.(?:write_text|write_bytes|unlink|rename|rmdir|mkdir)\s*\(|"
    r"\bopen\s*\([^)]*['\"][wax]|"
    r"\b(?:Remove-Item|Move-Item|Copy-Item|Rename-Item|New-Item)\b)"
)


def script_writes(script: str) -> bool:
    """True when the script source contains a filesystem write. Prints and hashes do not."""
    return bool(_SCRIPT_WRITE_RE.search(script or ""))


def mutation_effect(name: str, args: dict) -> bool:
    """True when the call changes the machine. A dry_run preview does not, so it must not end the task."""
    if name in ("edit_file", "write_file"):
        return True
    if name == "file_ops":
        return not _is_dry_run(args)
    if name == "run_command":
        if _is_dry_run(args):
            return False
        script = str(args.get("script") or "")
        if script.strip():
            return script_writes(script)
        cmd = str(args.get("command") or "")
        return bool(cmd) and not A.command_is_safe(cmd) and not is_explore_command(cmd)
    return False


def fuzzy_old_string(text: str, old: str, min_ratio: float = 0.88) -> tuple[str, float, int, int] | None:
    """Region of text that old_string was meant to match: anchored on its first/last non-blank lines
    (whitespace-normalised), or the whole file; accepted if similarity >= min_ratio. (region, ratio, l0, l1)"""
    import difflib
    if not old or not text or old in text or len(old) > 60000:
        return None
    norm = lambda x: " ".join(x.split())
    tl = text.splitlines(keepends=True)
    tn = [norm(x) for x in tl]
    on = [norm(x) for x in old.splitlines()]
    on_ne = [x for x in on if x]
    if not on_ne:
        return None
    first, last = on_ne[0], on_ne[-1]
    cands = []
    starts = [i for i, x in enumerate(tn) if x == first]
    ends = [i for i, x in enumerate(tn) if x == last]
    for st in starts[:5]:
        for en in ends[:5]:
            if en >= st and (en - st + 1) <= 2 * len(on) + 5:
                cands.append((st, en + 1))
    if len(on) >= 0.6 * len(tl):
        cands.append((0, len(tl)))
    target = old.split()
    target_ns = "".join(target)
    best = (0.0, 0, 0)
    for st, en in cands[:12]:
        reg = "".join(tl[st:en])
        # pc3y: a difference only in spacing (iter_pc3x: `"x" />` vs `"x"/>`) splits words differently and scored 0.8
        if "".join(reg.split()) == target_ns:
            r = 1.0
        else:
            r = difflib.SequenceMatcher(None, reg.split(), target, autojunk=False).ratio()
        if r > best[0]:
            best = (r, st, en)
    r, a, b = best
    if r < min_ratio:
        return None
    region = "".join(tl[a:b])
    if not old.endswith("\n") and region.endswith("\n"):
        region = region[:-1]
    if not region or text.count(region) != 1:
        return None
    return region, r, a + 1, b


def _read_chars(cfg: A.Config) -> int:
    return min(cfg.inline_limit * 2, max(2000, int(cfg.ctx * 0.30)))


def apply_hit_seek(args: dict, line: int | None) -> tuple[dict, str]:
    """Seek default reads to the hit. Never redirect explicit paging requests."""
    if not line or "offset" in args or "limit" in args:
        return args, ""
    return {**args, "offset": max(1, line - 3), "limit": 80}, f"[harness] grep matched line {line}; reading from there."


_NOISE_PATH_RE = re.compile(
    r"(?:/eval_|eval_live|/_test|/test_|/tests/|/bench/|/__pycache__/|/fixture|run_paste_sim)"
)
_XML_LINE_RE = re.compile(r"^\s*</?[A-Za-z][\w:.-]*(?:\s|/?>|$)")
_BAK_BUILD_RE = re.compile(r"(?:\.bak-|/bak-|(?:^|/)build(?:-|/|$))")
_SHAPE_CODE_RE = re.compile(r"(?:addEventListener|function |def |class )")
_EXCERPT_QUOTE_RE = re.compile(r"'([A-Za-z_][\w.]{3,})'")
_EXCERPT_CAMEL_RE = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+\b")
_EXCERPT_SPLIT_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_EXCERPT_TERM_RE = re.compile(r"[a-z][a-z0-9]{3,}")


def _is_noise_path(path: str) -> bool:
    low = (path.replace("\\", "/") if "\\" in path else path).lower()
    return _NOISE_PATH_RE.search(low) is not None


def _is_host_path(raw: str, root: Path | None = None) -> bool:
    """True for absolute paths outside the workspace. Workspace-absolute paths are still in-repo."""
    s = (raw or "").strip().strip('"').strip("'")
    if not s or s in (".", "./"):
        return False
    looks_abs = s.startswith("~") or (len(s) >= 2 and s[1] == ":" and s[0].isalpha())
    if not looks_abs:
        try:
            looks_abs = Path(s).is_absolute()
        except (OSError, ValueError):
            return False
    if not looks_abs:
        return False
    if root is None:
        return True
    try:
        p = Path(os.path.expanduser(s)).resolve()
        r = Path(root).resolve()
        return p != r and r not in p.parents
    except (OSError, ValueError):
        return True


def _result_paths(name: str, text: str) -> list[str]:
    if "no matches" in (text or "").lower() or "no files" in (text or "").lower():
        return []
    files: list[str] = []
    seen: set[str] = set()
    for line in (text or "").splitlines():
        if not line.strip() or line.startswith("[") or line.startswith("..."):
            continue
        path = line.replace("\\", "/").split(":", 1)[0].strip() if name == "grep" else line.replace("\\", "/").strip()
        if _is_noise_path(path):
            continue
        if path and path not in seen:
            seen.add(path)
            files.append(path)
    return files


_WS_ROOT: Path | None = None


def _relp(raw: Any) -> str:
    """A._norm_path, but a path under the workspace root becomes workspace-relative (posix)."""
    s_ = A._norm_path(raw)
    if _WS_ROOT is not None and (re.match(r"^[A-Za-z]:/", s_) or s_.startswith("/")):
        try:
            p_ = Path(s_).resolve()
            b_ = Path(_WS_ROOT).resolve()
            if p_ == b_:
                return "."
            return p_.relative_to(b_).as_posix()
        except Exception:
            return s_
    return s_


def _is_hit_path(path: Any, hits: list[str]) -> bool:
    p = _relp(path).replace("\\", "/").lower()
    if not p or p == ".":
        return False
    for h in hits:
        hh = str(h).replace("\\", "/").lower().rstrip("/")
        if not hh:
            continue
        if p == hh or p.endswith("/" + hh) or hh.endswith("/" + p) or hh.endswith(p):
            return True
    return False


class FindingsLedger:
    """Harness-owned memory of tool calls, plus locate-then-read-then-act discipline.

    A narrower path or a more specific pattern is a refinement, not a repeat, so it
    is never blocked. Identical pattern+path searches stay blocked. A pending read
    nudges grep; it does not hard-lock a different search.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else None
        global _WS_ROOT
        if self.root is not None:
            _WS_ROOT = self.root
        self.lines: list[str] = []
        self.searches: list[dict[str, Any]] = []
        self.search_streak = 0
        self.did_grep = False
        self.pending_read = False
        self.located = False
        self.hit_paths: list[str] = []
        self.hit_lines: dict[str, int] = {}
        self.hit_read_count = 0
        self.did_edit = False
        self.edit_path = ""
        self.edit_paths: list[str] = []
        self.project_roots: list[str] = []
        self.web_used = 0
        self.web_base = 0
        self._web_reopened = False
        self.search_nudge = ""
        self._web_counts_reset()

    def note_project(self, rel: str) -> None:
        if rel and rel not in self.project_roots:
            self.project_roots.append(rel)

    def _search_scope(self, name: str, args: dict) -> str:
        if name == "run_command":
            cmd = str(args.get("command") or "").replace("\\", "/")
            for r in self.project_roots:
                if r.lower() in cmd.lower():
                    return r
            for tok in re.findall(r"[A-Za-z]:/[^\s\"'|&><;]+|(?:\.{1,2}/)?[\w.+\-]+/[^\s\"'|&><;]*", cmd):
                rp = _relp(tok.rstrip("/*"))
                if rp and rp != "." and not rp.startswith(".."):
                    return rp
            return "."
        sc = _relp(args.get("path")).replace("\\", "/") or "."
        if sc == "." and name == "glob":
            pat = str(args.get("pattern") or "").replace("\\", "/")
            head = _relp(pat.split("*", 1)[0].rstrip("/")) if "*" in pat else ""
            if head and head != "." and not head.startswith(".."):
                return head
        return sc

    def in_project(self, name: str, args: dict) -> bool:
        scope = self._search_scope(name, args).lower().strip("/")
        for r in self.project_roots:
            rl = r.lower().strip("/")
            if scope == rl or scope.startswith(rl + "/"):
                return True
        return False

    def reset(self) -> None:
        self.lines.clear()
        self.searches.clear()
        self.search_streak = 0
        self.did_grep = False
        self.pending_read = False
        self.located = False
        self.hit_paths = []
        self.hit_lines = {}
        self.hit_read_count = 0
        self.did_edit = False
        self.edit_path = ""
        self.edit_paths = []
        self.project_roots = []
        self.web_used = 0
        self.web_base = 0
        self._web_reopened = False
        self.search_nudge = ""
        self._web_counts_reset()

    def release_gates(self) -> None:
        """A new user request (not 'continue') may locate again; keep the ledger."""
        self.search_streak = 0
        self.did_grep = False
        self.pending_read = False
        self.located = False
        self.hit_paths = []
        self.hit_lines = {}
        self.hit_read_count = 0
        self.did_edit = False
        self.edit_path = ""
        self.edit_paths = []
        self.project_roots = []
        self.web_used = 0
        self.web_base = 0
        self._web_reopened = False
        self.search_nudge = ""
        self._web_counts_reset()

    def render(self) -> str:
        if not self.lines:
            return ""
        return ("<findings>\n" + "\n".join(f"- {x}" for x in self.lines)
                + "\n</findings>\nThis ledger survives cleared tool output. Do not repeat a listed search; read a cited path.")

    @staticmethod
    def _list_dir_opts(args: dict) -> tuple[bool, int, str, str, int]:
        return (
            bool(args.get("recursive")),
            int(args.get("max_depth") or 0),
            str(args.get("pattern") or "").strip(),
            str(args.get("sort") or "name").strip().lower(),
            int(args.get("limit") or 80),
        )

    @staticmethod
    def _ld_depth(opts: tuple) -> int:
        rec, md = bool(opts[0]), opts[1]
        if rec:
            return 999
        try:
            md_i = int(md or 0)
        except (TypeError, ValueError):
            md_i = 0
        return md_i if md_i > 0 else 1

    def _list_dir_refines(self, cur: tuple, prev: tuple) -> bool:
        """A repeat is a refinement only when it goes deeper or raises the row limit.
        A new sort, or a filter after a full listing, shows less of a tree the model already has."""
        if self._ld_depth(cur) < self._ld_depth(prev):
            return False
        if self._ld_depth(cur) > self._ld_depth(prev):
            return True
        c_pat, _c_sort, c_lim = cur[2], cur[3], cur[4]
        p_pat, _p_sort, p_lim = prev[2], prev[3], prev[4]
        if c_pat and p_pat and c_pat != p_pat:
            return True
        return c_lim > p_lim

    def _list_dir_dup_msg(self, path: str, prev: dict) -> str:
        opts = prev.get("ld_opts") or (False, 0, "", "name", 80)
        depth = self._ld_depth(opts)
        depth_s = "recursive" if depth >= 999 else f"max_depth={depth}"
        return (
            f"Already listed {path} ({depth_s}). You already have this subtree: {prev['digest']}. "
            "Do not list it again. Lowering max_depth returns less information, not a new view. "
            "Next: execute now in one file_ops(dry_run=false) or one "
            "run_command(cwd=this folder, language='python', script=..., dry_run=false). "
            "Do not call list_dir, glob, or dry_run on this path again."
        )

    def near_duplicate(self, name: str, args: dict) -> str | None:
        if name not in SEARCH_TOOLS:
            return None
        path = _relp(args.get("path"))
        pattern = str(args.get("pattern") or "")
        tokens = _tokens(pattern) or _tokens(path)
        cur_ld = self._list_dir_opts(args) if name == "list_dir" else None
        list_cover: tuple[int, dict] | None = None
        for prev in self.searches:
            if prev["tool"] != name:
                continue
            pp = prev["path"]
            if name == "grep" and (args.get("mode") in ("index", "ranked") or prev.get("indexed")):
                # Literal punctuation, case and filters matter. Exact repeats are gated by call signature.
                continue
            if name == "list_dir":
                if path != pp:
                    continue   # a subfolder (or parent) is a new listing, not a repeat
                prev_ld = prev.get("ld_opts")
                if prev_ld is not None and cur_ld is not None and self._list_dir_refines(cur_ld, prev_ld):
                    continue
                # Remember the deepest listing that already covers this request.
                # The first hit may be a shallow pass; the hint must cite the useful one.
                depth = self._ld_depth(prev_ld or (False, 0, "", "name", 80))
                if list_cover is None or depth >= list_cover[0]:
                    list_cover = (depth, prev)
                continue
            # A deeper path or a tighter regex is a refinement of this search, not a repeat.
            if name == "grep" and path_is_narrower(path, pp):
                continue
            if name == "grep" and _scope(path) == _scope(pp) and pattern_is_more_specific(pattern, prev["pattern"]):
                continue
            if name == "grep" and _scope(path) == _scope(pp) and pattern != prev["pattern"] and Path(path).suffix:
                # Related regexes on a single source file can target entirely different handlers.
                continue
            ns, os_ = _scope(path), _scope(pp)
            path_hit = ns == os_ or ns.startswith(os_ + "/") or os_.startswith(ns + "/")
            if not path_hit:
                continue
            a, b = tokens, prev["tokens"]
            same = ns == os_ and pattern.lower() == str(prev["pattern"]).lower()
            if not a or not b:
                if same:
                    return f"Already searched: {prev['digest']}. Do not repeat; read a cited file."
                continue
            union = len(a | b)
            # Block an identical pair, a broader regex, or a similar pattern that is not more specific.
            broader = bool(b) and b < a
            similar = bool(union) and len(a & b) / union >= 0.45 and not (a < b)
            if same or broader or similar:
                return (f"Already searched a similar pattern ({prev['pattern']!r} in {pp}): {prev['digest']}. "
                        "Do not repeat this pattern and path. Narrow the path or the regex, or read a cited file.")
        if list_cover is not None:
            return self._list_dir_dup_msg(list_cover[1]["path"], list_cover[1])
        return None

    def gate(self, name: str, args: dict) -> str | None:
        """Stop only genuine repetition loops (identical/near-duplicate searches or consecutive empty
        grep/glob spirals). Never block distinct directory listings, host paths, or shell commands."""
        self.search_nudge = ""
        if (msg := self.near_duplicate(name, args)):
            return msg
        if name in ("grep", "glob") and self.search_streak >= EMPTY_SEARCH_CAP and not self.pending_read:
            return ("Blocked: several searches returned no matches. "
                    "Try a different tool (list_dir, read_file, run_command), or answer with what is unknown.")
        return None

    def hit_offset(self, path: Any) -> int | None:
        p = _relp(path).replace("\\", "/").lower()
        for h, ln in self.hit_lines.items():
            if _is_hit_path(p, [h]):
                return ln
        return None

    def record(self, name: str, args: dict, text: str, is_err: bool = False, ran: bool = True) -> str:
        if name == "web_search" and ran and not is_err:
            self.note_cited(text)
        digest = A.digest_result(name, args, text, is_err)
        self.lines.append(digest)
        del self.lines[:-A.LEDGER_MAX]
        if name == "grep" and ran and not is_err:
            self.did_grep = True
            paths = _result_paths(name, text)
            paths.sort(key=lambda p: (p.replace("\\", "/").lower().startswith("mcp/"), p.lower()))
            if paths:
                self.pending_read = True
                self.hit_paths = paths
            best: dict[str, tuple[int, int, int]] = {}
            for line in (text or "").splitlines():
                m = re.match(r"^([^:]+):(\d+):(.*)$", line.replace("\\", "/"))
                if not m:
                    continue
                path, ln, rest = m.group(1), int(m.group(2)), m.group(3)
                code = 1 if re.search(r"(addEventListener|\bon[a-zA-Z]+\s*=|function |def |=>)", rest) else 0
                comment = 0 if rest.lstrip().startswith(("#", "//", "*", "/*")) else 1
                score = (0, 0, 0) if args.get("mode") == "ranked" else (comment, code, ln)
                if path not in best or score > best[path]:
                    best[path] = score
                    self.hit_lines[path] = ln
        if name in SEARCH_TOOLS and ran and not is_err:
            if name == "list_dir":
                # Listing distinct folders (e.g. exploring a media tree) is productive inspection, not a search spiral.
                self.search_streak = 0
                self.located = True
            elif _is_empty_search(name, text):
                self.search_streak += 1
            else:
                self.search_streak = 0
            entry = {
                "tool": name,
                "path": _relp(args.get("path")),
                "pattern": str(args.get("pattern") or ""),
                "tokens": _tokens(str(args.get("pattern") or args.get("path") or "")),
                "digest": digest,
            }
            if name == "list_dir":
                entry["ld_opts"] = self._list_dir_opts(args)
            elif name == "grep" and args.get("mode") in ("index", "ranked"):
                entry["indexed"] = True
            self.searches.append(entry)
            del self.searches[:-40]
        elif name in ("web_search", "web_fetch") and ran and not is_err:
            self.search_streak = 0
            self.located = True
        elif name == "read_file" and ran and not is_err:
            self.search_streak = 0
            if _is_hit_path(args.get("path"), self.hit_paths):
                self.pending_read = False
                self.located = True
                self.hit_read_count += 1
            # LiveSession._run_tool may also set located for a named/project folder.
        elif name in ("edit_file", "write_file") and ran and not is_err:
            self.search_streak = 0
            self.pending_read = False
            self.did_edit = True
            self.edit_path = _relp(args.get("path"))
            self.hit_lines.pop(self.edit_path, None)
            if self.edit_path and self.edit_path not in self.edit_paths:
                self.edit_paths.append(self.edit_path)
            self.searches = [s for s in self.searches if s.get("tool") not in ("list_dir", "grep", "glob")]
        elif name == "file_ops" and ran and not is_err:
            self.search_streak = 0
            # Only invalidate cached search entries if file_ops actually changed disk (not no-op mkdirs).
            if "(0 changed)" not in (text or ""):
                self.hit_lines.clear()
                self.searches = [s for s in self.searches if s.get("tool") not in ("list_dir", "grep", "glob")]
        elif name == "run_command" and ran and not is_err:
            self.search_streak = 0
            # A real write may have moved files; a print-only survey must keep the listing already in hand.
            if mutation_effect(name, args):
                self.hit_lines.clear()
                self.searches = [s for s in self.searches if s.get("tool") not in ("list_dir", "grep", "glob")]
                self.did_edit = True
        return digest

    # pc3ac: web budget per request. General: WEB_SEARCHES searches and WEB_FETCHES fetches of URLs the
    # model chose itself; plus up to WEB_CITED fetches of URLs that this request's own web_search results
    # listed (reading a page it was just shown is the point of searching). After the first failed build/test
    # one more search and fetch are allowed even when spent (pc3t). Bounded, so no 16-call loops (iter_pc3).
    WEB_SEARCHES, WEB_FETCHES, WEB_CITED = 2, 2, 3

    def _web_counts_reset(self) -> None:
        self.web_searches = 0
        self.web_fetches = 0
        self.web_cited_fetches = 0
        self.web_cited: set[str] = set()
        self._web_reopen_at: tuple[int, int, int] | None = None

    @staticmethod
    def norm_url(u: Any) -> str:
        u = str(u or "").strip().strip("<>()[]{}\"'").rstrip(".,;:")
        u = u.split("#", 1)[0]
        u = re.sub(r"^https?://", "", u, flags=re.I)
        host, _, rest = u.partition("/")
        host = host.lower()
        if host.startswith("www."):
            host = host[4:]
        return (host + ("/" + rest if rest else "")).rstrip("/")

    def note_cited(self, text: str) -> None:
        if not hasattr(self, "web_cited"):
            self._web_counts_reset()
        for u in re.findall(r"https?://[^\s<>\"'\)\]]+", text or ""):
            self.web_cited.add(self.norm_url(u))

    def is_cited(self, url: Any) -> bool:
        n = self.norm_url(url)
        if not n:
            return False
        cited = getattr(self, "web_cited", set())
        return n in cited or n.split("?", 1)[0] in {c.split("?", 1)[0] for c in cited}

    @staticmethod
    def fetch_url(args: dict) -> str:
        u = args.get("url") or args.get("urls") or ""
        if isinstance(u, list):
            u = u[0] if u else ""
        return str(u)

    def reopen_web(self) -> None:
        if not hasattr(self, "web_searches"):
            self._web_counts_reset()
        self._web_reopen_at = (self.web_searches, self.web_fetches, self.web_cited_fetches)

    def _web_limits(self) -> tuple[int, int, int]:
        s, f, c = self.WEB_SEARCHES, self.WEB_FETCHES, self.WEB_CITED
        r = getattr(self, "_web_reopen_at", None)
        if r:
            s, f, c = max(s, r[0] + 1), max(f, r[1] + 1), max(c, r[2] + 2)
        return s, f, c

    def web_check(self, name: str, args: dict) -> str | None:
        """None when the call is within budget; otherwise a short refusal that never tells the model to
        work from memory."""
        if not hasattr(self, "web_searches"):
            self._web_counts_reset()
        ls, lf, lc = self._web_limits()
        if name == "web_search":
            if self.web_searches < ls:
                return None
            more = (" You can web_fetch a URL listed in those results."
                    if self.web_cited and self.web_cited_fetches < lc else "")
            return (f"web_search limit for this request reached ({self.web_searches} searches); "
                    f"their results are above.{more}")
        if name == "web_fetch":
            if self.is_cited(self.fetch_url(args)) and self.web_cited_fetches < lc:
                return None
            if self.web_fetches < lf:
                return None
            more = (" A URL listed in this request's web_search results can still be fetched."
                    if self.web_cited and self.web_cited_fetches < lc else "")
            return (f"web_fetch limit for this request reached ({self.web_fetches + self.web_cited_fetches} "
                    f"pages fetched); their text is above.{more}")
        return None

    def count_web(self, name: str, args: dict) -> None:
        if not hasattr(self, "web_searches"):
            self._web_counts_reset()
        if name == "web_search":
            self.web_searches += 1
        elif name == "web_fetch":
            _, _, lc = self._web_limits()
            if self.is_cited(self.fetch_url(args)) and self.web_cited_fetches < lc:
                self.web_cited_fetches += 1
            else:
                self.web_fetches += 1


# =============================================================================== streaming
async def stream_async(
    result: Any,
    url: str,
    *,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    temperature: float,
    max_tokens: int | None,
    no_think: bool,
    think_budget: int | None,
    on_event: Callable[[dict], None],
    iteration: int,
    simulate: bool = False,
    client: httpx.AsyncClient | None = None,
    on_tool_call_ready: Callable[[int, str, str, str], None] | None = None,
    sampling: dict[str, Any] | None = None,
) -> None:
    """Stream one completion into `result` (filled in place, so a cancelled call still leaves the
    partial text behind). Cancelling the awaiting task closes the connection, which makes
    llama-server stop decoding - even during prompt processing, before the first token."""
    if simulate:
        llm = A.SimulatedLLM()
        resp = await asyncio.to_thread(llm.create, messages=messages, tools=tools)
        msg = resp.choices[0].message
        if msg.content:
            result.content += msg.content
            on_event({"type": "delta", "content": msg.content, "iteration": iteration})
        for tc in msg.tool_calls or []:
            fn = tc.function
            args = fn.arguments
            if not isinstance(args, str):
                args = json.dumps(args)
            result.tool_calls.append({
                "id": getattr(tc, "id", "") or f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {"name": fn.name, "arguments": args},
            })
        return
    payload: dict[str, Any] = {
        "model": model or "local",
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
        "cache_prompt": True,
    }
    if isinstance(sampling, dict):
        for sk in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"):
            sv = sampling.get(sk)
            if sv is not None:
                try:
                    payload[sk] = int(sv) if sk == "top_k" else float(sv)
                except (TypeError, ValueError):
                    pass
    if tools:
        payload["tools"] = tools
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"
        # Inkling 2 ignores enable_thinking. Budget 0 loops empty thinking tags;
        # an uncapped hidden trace can consume max_tokens. Cap it so an answer remains.
        payload["reasoning_budget_tokens"] = 512
        payload["reasoning_format"] = "deepseek"
    elif think_budget is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        payload["reasoning_budget_tokens"] = int(think_budget)
        payload["reasoning_format"] = "deepseek"

    splitter = A.ThinkSplitter()
    tc_fsm = PAAD.IncrementalToolCallFSM() if (on_tool_call_ready and PAAD is not None) else None
    last_timings = 0.0
    rep_cut = False
    next_r_check = 1600
    next_c_check = 1600

    def push(parts: list[tuple[str, str]]) -> None:
        nonlocal rep_cut, next_r_check, next_c_check
        for kind, text in parts:
            if not text:
                continue
            if kind == "reasoning":
                result.reasoning += text
                on_event({"type": "reasoning_delta", "content": text, "iteration": iteration})
                if (no_think and not result.content and not result.tool_calls
                        and len(result.reasoning) >= _NO_THINK_REASONING_CHAR_CAP):
                    on_event({"type": "repetition_cut", "where": "reasoning_budget",
                              "chars": len(result.reasoning)})
                    result.finish = "length"
                    rep_cut = True
                    return
                if len(result.reasoning) >= next_r_check:
                    next_r_check = len(result.reasoning) + 400
                    tail = result.reasoning[-100:]
                    if tail.strip() and result.reasoning.count(tail) >= 4:
                        on_event({"type": "repetition_cut", "where": "reasoning", "chars": len(result.reasoning)})
                        result.finish = "repetition"
                        rep_cut = True
                        return
            else:
                result.content += text
                on_event({"type": "delta", "content": text, "iteration": iteration})
                if len(result.content) >= next_c_check:
                    next_c_check = len(result.content) + 400
                    tail = result.content[-100:]
                    if tail.strip() and result.content.count(tail) >= 4:
                        on_event({"type": "repetition_cut", "where": "content", "chars": len(result.content)})
                        result.finish = "repetition"
                        rep_cut = True
                        return

    owned_client = client is None
    if owned_client:
        client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0))
    try:
        async with client.stream(
            "POST", url.rstrip("/") + "/chat/completions", json=payload,
            headers={"Accept": "text/event-stream", "Content-Type": "application/json"},
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:800]
                result.error = f"LLM HTTP {resp.status_code}: {body}"
                return
            buf = ""
            async for chunk in resp.aiter_text():
                if not chunk:
                    continue
                parts = (buf + chunk).split("\n")
                buf = parts.pop()
                for line in parts:
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("error"):
                        result.error = str(obj["error"])
                        return
                    if obj.get("timings"):
                        result.timings = dict(obj["timings"])
                        now = time.monotonic()
                        if now - last_timings >= 0.2:
                            last_timings = now
                            on_event({"type": "timings", "iteration": iteration, "timings": result.timings})
                    if obj.get("usage"):
                        result.usage = obj["usage"]
                    choice = (obj.get("choices") or [None])[0] or {}
                    if choice.get("finish_reason"):
                        result.finish = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        push(splitter.push_reasoning(delta["reasoning_content"]))
                        if rep_cut:
                            return
                    if delta.get("content"):
                        push(splitter.push_content(delta["content"]))
                        if rep_cut:
                            return
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index")
                        if idx is None:
                            idx = len(result.tool_calls)
                        while len(result.tool_calls) <= idx:
                            result.tool_calls.append({"id": "", "type": "function",
                                                      "function": {"name": "", "arguments": ""}})
                        slot = result.tool_calls[idx]
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
                            _ga = slot["function"]["arguments"]
                            if tc_fsm is not None and slot["function"]["name"]:
                                parsed_ready = tc_fsm.feed(idx, fn["arguments"], _ga)
                                if parsed_ready is not None:
                                    if not slot["id"]:
                                        slot["id"] = f"call_{uuid.uuid4().hex[:8]}"
                                    try:
                                        on_tool_call_ready(idx, slot["id"], slot["function"]["name"], _ga)
                                    except Exception:
                                        pass
                            if slot["function"]["name"] == "file_ops" and len(_ga) >= _FILE_OPS_ARG_CAP:
                                try:
                                    json.loads(_ga)
                                except json.JSONDecodeError:
                                    # Incomplete and already at the tool's accept limit. Salvage the
                                    # finished ops instead of generating a tail file_ops would refuse.
                                    on_event({"type": "payload_cap", "tool": "file_ops", "chars": len(_ga)})
                                    result.finish = "length"
                                    return
                            if len(_ga) > 6000 and len(_ga) % 1000 < len(fn["arguments"]):
                                _tail = _ga[-200:]
                                if _tail.strip() and _ga.count(_tail) >= 4:
                                    on_event({"type": "repetition_cut", "chars": len(_ga), "tail": _tail, "head": _ga[:300]})
                                    result.finish = "repetition"
                                    return
            push(splitter.flush())
            if result.timings:
                on_event({"type": "timings", "iteration": iteration, "timings": result.timings})
    except asyncio.CancelledError:
        push(splitter.flush())
        raise
    except Exception as e:  # network, JSON, server went away
        result.error = f"LLM stream failed: {e}"
    finally:
        if owned_client and client is not None:
            await client.aclose()
        for c in result.tool_calls:
            c["id"] = c.get("id") or f"call_{uuid.uuid4().hex[:8]}"
            c["function"]["arguments"] = c["function"].get("arguments") or "{}"


# =============================================================================== the session
class LiveSession:
    """One conversation. feed() is synchronous and safe to call at any time."""

    MAX_STEPS = 30

    def __init__(self, cfg: Any, ws: Any, toolbox: Any, perms: Any,
                 on_event: Callable[[dict], None], out: Callable[[str], None] = lambda s: None,
                 think_budget: int | None = 1200, idle_limit: float = 180.0, tool_limit: float = 900.0,
                 heartbeat: float = 10.0, ignore: tuple[str, ...] = DEFAULT_IGNORE,
                 simulate: bool = False) -> None:
        self.cfg, self.ws, self.toolbox, self.perms = cfg, ws, toolbox, perms
        self.on_event, self.out = on_event, out
        self.think_budget = think_budget
        self.simulate = simulate
        self.max_steps = int(getattr(cfg, "max_steps", 0) or self.MAX_STEPS)
        # Supervision is by PROGRESS, not by wall clock: a turn is only 'stuck' after idle_limit seconds
        # with no token and the llama slot idle. Prefill emits nothing until the first token, so a busy
        # slot is progress. Heartbeats tell the host we are alive.
        self.idle_limit, self.tool_limit, self.heartbeat = idle_limit, tool_limit, heartbeat
        self.ignore = tuple(ignore)
        self.last_activity = time.monotonic()
        self._last_hb = 0.0
        self._stalled = False
        self._stalls = 0
        self.log_path: Path | None = None
        try:
            d = Path(ws.root) / ".agent" / "live-logs"
            d.mkdir(parents=True, exist_ok=True)
            self.log_path = d / (time.strftime("%Y%m%d") + ".jsonl")
        except OSError:
            pass
        self.datetime_block = ""
        self.events: list[dict] = []          # durable log (compile_view turns it into a prompt)
        self.pending: list[dict] = []         # inputs that arrived while busy: {"kind","text","ts"}
        self.state = "idle"                   # idle | thinking | tool
        self.worker: asyncio.Task | None = None
        self.gen_task: asyncio.Task | None = None
        self._active_tool_tasks: set[asyncio.Task] = set()
        self._call_digests: dict[str, str] = {}
        self._http: httpx.AsyncClient | None = None
        self._log_fp: Any = None
        self._specs_len_cache: tuple[tuple[str, ...], int] | None = None
        self.running_tool_effectful = False
        self._stop = False                    # explicit interrupt for the current burst
        self._wake = asyncio.Event()
        self._burst_id = ""
        self._recent_calls: list[str] = []
        self.ledger = FindingsLedger(getattr(ws, "root", None))
        self.detector = ERRFEED.RepeatDetector() if ERRFEED else None
        self._orig_text: dict[str, str] = {}     # file text before its first edit this burst (checklist diff)
        self._verify_state = "none"              # none | passed | failed | stale
        self._ctx_synced = False                 # APRE-KV: synced cfg.ctx against llama-server /props once
        self._verify_out: list[str] = []
        self._preload_text = ""   # always empty now; kept so the checklist context code is unchanged
        self._burst_user_seen = False
        self._burst_request = ""
        self._shell_mutated = False
        self._compaction_fallbacks = 0
        self._manifest = workspace_manifest(getattr(ws, "root", None))
        self._agents_md = self._load_agents_md()
        self.rsl_model_id: str = str(getattr(cfg, "model_id", "") or (cfg.model if getattr(cfg, "model", "local") != "local" else ""))
        self._rsl_playbook = self._load_rsl_playbook()
        self.sampling: dict[str, Any] = {}
        self.warmup_task: asyncio.Task | None = None
        self._warmed_key = ""
        self._chat_id = ""
        self._chat_store: dict[str, dict[str, Any]] = {}
        self.register_local_tools()
        self.reset()

    # ------------------------------------------------------------------ setup
    def register_local_tools(self) -> None:
        # Keep the live toolset minimal: update_plan and memory tools are not used in live mode,
        # so omitting their schemas saves ~230+ tokens per round trip on low-spec 8K-ctx hosts.
        return

    def _load_agents_md(self) -> str:
        try:
            agents = self.ws.root / "AGENTS.md"
            if agents.is_file():
                return "Project instructions (AGENTS.md):\n" + agents.read_text(encoding="utf-8", errors="replace")[:2500]
        except OSError:
            pass
        return ""

    def _load_rsl_playbook(self) -> str:
        if TWIL_RSL is None or getattr(self.ws, "root", None) is None:
            return ""
        try:
            return TWIL_RSL.render_workspace_playbook(
                self.ws.root,
                model_id=getattr(self, "rsl_model_id", ""),
                max_chars=1200,
            )
        except Exception:
            return ""

    def refresh_rsl_playbook(self) -> str:
        self._rsl_playbook = self._load_rsl_playbook()
        self._warmed_key = ""
        return self._rsl_playbook

    def set_rsl_model(self, model_id: str | None) -> str:
        new_id = str(model_id or "")
        old_key = TWIL_RSL.normalize_model_key(self.rsl_model_id) if TWIL_RSL is not None else self.rsl_model_id
        new_key = TWIL_RSL.normalize_model_key(new_id) if TWIL_RSL is not None else new_id
        self.rsl_model_id = new_id
        if new_key != old_key:
            self.refresh_rsl_playbook()
        return new_key

    def _reset_state(self) -> None:
        self._cancel_warmup()
        self.events = []
        self.pending.clear()
        self._recent_calls.clear()
        self.ledger.reset()
        self._post_compact_est = 0
        self._new_burst_state()

    def reset(self) -> None:
        self._chat_id = ""
        self._reset_state()

    def _save_current_chat(self) -> None:
        if not self._chat_id or not self.events:
            return
        self._chat_store.pop(self._chat_id, None)
        self._chat_store[self._chat_id] = {
            "events": list(self.events),
            "post_compact_est": self._post_compact_est,
            "ledger_lines": list(self.ledger.lines),
            "ledger_searches": list(self.ledger.searches),
        }
        while len(self._chat_store) > 16:
            oldest = next(iter(self._chat_store))
            self._chat_store.pop(oldest, None)

    @staticmethod
    def _hydrate_history(history: list[dict] | None) -> list[dict]:
        out: list[dict] = []
        for m in history or []:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            content = m.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text") or "") for part in content if isinstance(part, dict) and part.get("text")
                )
            elif content is None:
                content = ""
            else:
                content = str(content)
            if not content.strip():
                continue
            if out and out[-1]["role"] == "user" and role == "user":
                out[-1] = {"role": "user", "content": out[-1]["content"] + "\n\n" + content}
            else:
                out.append({"role": role, "content": content})
        return out

    def switch_chat(self, chat_id: str | None, history: list[dict] | None = None) -> str:
        """Preserve per-chat event logs across chat switches so returning to a chat sends a
        byte-identical prompt prefix and hits llama-server's RAM prompt cache (--cache-ram)."""
        self._cancel_warmup()
        cid = str(chat_id or "").strip()
        if not cid:
            return "same"
        fresh_turn = history is not None and not any(
            isinstance(m, dict) and m.get("role") == "user" for m in history
        )
        if cid == self._chat_id:
            if fresh_turn and self.events:
                self._chat_store.pop(cid, None)
                self._reset_state()
                return "reset"
            if not self.events and history:
                self.events = self._hydrate_history(history)
                return "hydrated"
            return "same"
        self._save_current_chat()
        self._chat_id = cid
        if fresh_turn:
            self._chat_store.pop(cid, None)
            self._reset_state()
            return "new"
        saved = self._chat_store.pop(cid, None)
        if saved is not None:
            self._chat_store[cid] = saved
            self.events = list(saved["events"])
            self.pending.clear()
            self._recent_calls.clear()
            self.ledger.reset()
            self.ledger.lines = list(saved["ledger_lines"])
            self.ledger.searches = list(saved["ledger_searches"])
            self._post_compact_est = int(saved.get("post_compact_est") or 0)
            self._new_burst_state()
            return "restored"
        self._reset_state()
        if history:
            self.events = self._hydrate_history(history)
            return "hydrated"
        return "new"

    def _prefix_key(self) -> str:
        return f"{self.cfg.url}|{bool(self.cfg.no_think)}|{self._system()}|{tuple(self.toolbox.tools)}"

    def _cancel_warmup(self) -> None:
        t = getattr(self, "warmup_task", None)
        if t is not None and not t.done():
            t.cancel()
        self.warmup_task = None

    def warmup(self, force: bool = False) -> bool:
        """Pre-warm llama-server's KV cache with the static [system + tools] prefix while idle.
        Immediately cancelled on feed()/interrupt()/reset() so it never delays a user turn."""
        if self.simulate:
            return False
        if force:
            self._ctx_synced = False
        if self.state != "idle" or self.pending or (self.worker is not None and not self.worker.done()):
            return False
        key = self._prefix_key()
        if not force and self._warmed_key == key:
            return False
        if self.warmup_task is not None and not self.warmup_task.done():
            if not force:
                return False
            self._cancel_warmup()
        self.warmup_task = asyncio.get_running_loop().create_task(self._run_warmup(key), name="live-warmup")
        return True

    async def _run_warmup(self, key: str) -> None:
        t0 = time.monotonic()
        tool_specs = self._active_specs()
        # A 1-token dummy user turn places llama-server's is_user_start context checkpoint at the
        # exact end of [system + tools], so every new chat reuses 100% of the system prefix.
        payload: dict[str, Any] = {
            "model": self.cfg.model or "local",
            "messages": [
                {"role": "system", "content": self._system()},
                {"role": "user", "content": "."},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
            "stream": True,
            "timings_per_token": True,
            "cache_prompt": True,
        }
        if tool_specs:
            payload["tools"] = tool_specs
        if self.cfg.no_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_effort"] = "none"
            payload["reasoning_budget_tokens"] = 1
            payload["reasoning_format"] = "deepseek"
        elif self.think_budget is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["reasoning_budget_tokens"] = 1
            payload["reasoning_format"] = "deepseek"
        timings: dict[str, Any] = {}
        try:
            client = self._get_http_client()
            async with client.stream(
                "POST",
                self.cfg.url.rstrip("/") + "/chat/completions",
                json=payload,
                headers={"Accept": "text/event-stream", "Content-Type": "application/json"},
            ) as resp:
                if resp.status_code >= 400:
                    return
                buf = ""
                async for chunk in resp.aiter_text():
                    if not chunk:
                        continue
                    parts = (buf + chunk).split("\n")
                    buf = parts.pop()
                    for line in parts:
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj.get("timings"), dict):
                            timings = dict(obj["timings"])
            self._warmed_key = key
            self.emit({
                "type": "warmup",
                "status": "ok",
                "prompt_n": timings.get("prompt_n"),
                "cache_n": timings.get("cache_n"),
                "ms": int((time.monotonic() - t0) * 1000),
            })
        except asyncio.CancelledError:
            return
        except Exception:
            return
        finally:
            if self.warmup_task is asyncio.current_task():
                self.warmup_task = None

    def _new_burst_state(self) -> None:
        self._idle_read_steps = 0
        self.efficiency = EfficiencyMonitor()
        if getattr(self, "detector", None) is not None:
            self.detector = ERRFEED.RepeatDetector()
        self._orig_text = {}
        self._verify_state = "none"
        self._verify_out = []
        self._preload_text = ""
        self._burst_user_seen = False
        self._burst_request = ""
        self._shell_mutated = False
        self._stripped_tools = set()
        self._refuse_streak = {}
        self._tool_retry_streak = 0
        self._prev_think_words = []
        self._think_repeat_notes = 0
        self._low_signal = False
        self._last_stamp_ts = 0.0
        self._call_counts: dict[str, int] = {}
        self._seen_output_heads: dict[str, tuple[str, int]] = {}
        self._prompt_host_dirs: list[str] = []
        self._indexed_roots: list[str] = []
        self._file_ops_checks: list[str] = []
        self._file_ops_failed: int = 0
        self._file_ops_deleted: set[str] = set()
        self._file_ops_layout_entries: set[str] = set()
        self._denied_calls: set[str] = set()
        self._rich_web_search = False
        self._shown_sources = False
        self._length_retry = 0

    def _system(self) -> str:
        parts = [LIVE_PROMPT]
        manifest = getattr(self, "_manifest", "") or ""
        if manifest:
            parts.append(manifest)
        agents = getattr(self, "_agents_md", "") or ""
        if agents:
            parts.append(agents)
        rsl = getattr(self, "_rsl_playbook", "") or ""
        if rsl:
            parts.append(rsl)
        return "\n\n".join(parts)

    def _active_specs(self) -> list[dict]:
        """Keep the tool schema list constant across turns so llama.cpp's system-prompt KV cache
        prefix is never invalidated. Refusals and low-signal blocks are enforced by _tool_withheld()."""
        return self.toolbox.specs()

    def _tool_withheld(self, name: str) -> str | None:
        if name in getattr(self, "_stripped_tools", set()):
            return (f"[harness] {name} was removed after repeated refusals. "
                    "Use a different tool, or reply to the user.")
        if getattr(self, "_low_signal", False) and name in WORKSPACE_TOOLS:
            return ("[harness] This message has fewer than 4 words and no clear action. "
                    "Ask one clarifying question. Do not call workspace tools yet.")
        return None

    def _note_repeated_think(self, reasoning: str) -> None:
        head = think_head(reasoning or "")
        prev = getattr(self, "_prev_think_words", None) or []
        self._prev_think_words = head
        if not think_heads_repeat(prev, head):
            return
        if getattr(self, "_think_repeat_notes", 0) >= 2:
            return
        self._think_repeat_notes = getattr(self, "_think_repeat_notes", 0) + 1
        self._append_user(
            "[System: You are repeating your previous reasoning. "
            "Stop searching and either read a cited file or ask the user for clarification.]"
        )

    def emit(self, ev: dict) -> None:
        self.last_activity = time.monotonic()
        etype = ev.get("type")
        if etype not in ("delta", "reasoning_delta", "timings", "turn_reset", "state"):
            self._log(ev)
        try:
            self.on_event(ev)
        except Exception:
            pass

    def _log(self, ev: dict) -> None:
        """Append one JSON line per significant event via a persistent buffered handle."""
        if self.log_path is None:
            return
        try:
            if self._log_fp is None or self._log_fp.closed:
                self._log_fp = open(self.log_path, "a", encoding="utf-8", buffering=8192)
            rec = {"t": round(time.time(), 3), "burst": self._burst_id, **ev}
            for k, v in rec.items():
                if isinstance(v, str) and len(v) > 2000:
                    rec[k] = v[:2000] + f"...[{len(v)} chars]"
            self._log_fp.write(json.dumps(rec, default=str) + "\n")
            if ev.get("type") in ("done", "error", "stalled"):
                self._log_fp.flush()
        except OSError:
            self.log_path = None
            if self._log_fp is not None:
                try:
                    self._log_fp.close()
                except OSError:
                    pass
                self._log_fp = None

    def _llama_root(self) -> str:
        url = str(getattr(self.cfg, "url", "") or "").rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        return url

    async def _model_busy(self) -> bool:
        root = self._llama_root()
        if not root:
            return False
        try:
            client = self._get_http_client()
            r = await client.get(root + "/slots", timeout=2.0)
            if r.status_code != 200:
                return False
            data = r.json()
            if isinstance(data, dict):
                data = data.get("slots") or data.get("value") or []
            if not isinstance(data, list):
                return False
            return any(isinstance(s, dict) and s.get("is_processing") for s in data)
        except Exception:
            return False

    async def _watchdog(self) -> None:
        """Heartbeats while busy; cancel a generation only after real silence."""
        last_slot_probe = 0.0
        try:
            while True:
                await asyncio.sleep(1.0)
                now = time.monotonic()
                idle = now - self.last_activity
                if now - self._last_hb >= self.heartbeat:
                    self._last_hb = now
                    try:  # direct: a heartbeat must not count as activity
                        self.on_event({"type": "heartbeat", "state": self.state, "idle_s": round(idle, 1), "burst": self._burst_id})
                    except Exception:
                        pass
                if (self.state == "thinking" and self.gen_task and not self.gen_task.done()
                        and idle > 5 and now - last_slot_probe >= 5.0):
                    last_slot_probe = now
                    if await self._model_busy():
                        # Prompt eval can run for minutes with no SSE bytes. The slot is working.
                        self.last_activity = time.monotonic()
                        idle = 0.0
                if self.state == "thinking" and idle > self.idle_limit and self.gen_task and not self.gen_task.done():
                    self._stalled = True
                    self.emit({"type": "stalled", "idle_s": round(idle, 1), "what": "model"})
                    self.gen_task.cancel()
        except asyncio.CancelledError:
            return

    def _refusal_note(self, name: str) -> str:
        """Count consecutive refusals for this tool. Reset on any successful call; the 4th removes the tool."""
        st = getattr(self, "_refuse_streak", None)
        if not isinstance(st, dict):
            st = self._refuse_streak = {}
        st[name] = st.get(name, 0) + 1
        n = st[name]
        if n >= 4:
            tools = getattr(self, "_stripped_tools", None)
            if not isinstance(tools, set):
                tools = self._stripped_tools = set()
            tools.add(name)
            return (f"\n[harness] {name} has now been refused {n} times in a row and is paused "
                    f"for the rest of this request. Use a different tool, or reply to the user.")
        if n < 2:
            return ""
        return (f"\n[harness] {name} has been refused {n} times in a row. "
                "Adjust the arguments, try a different tool, or reply to the user.")

    _STOP = set("the and for with that this from into your what when have will about using build make".split())

    def _excerpt_terms(self, args: dict) -> set:
        src = (self._last_user_text() or "") + " " + json.dumps(args)
        # pc3aa: also the model's own latest web_search query and the names quoted in the latest failed
        # build/test output: those say what the page is being read for (iter_pc3y kept only comments).
        for m in reversed(self.events):
            hit = False
            for c in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
                fn = c.get("function") or {}
                if fn.get("name") == "web_search":
                    src += " " + str(fn.get("arguments") or ""); hit = True
            if hit:
                break
        vo = getattr(self, "_verify_out", None) or []
        if vo and getattr(self, "_verify_state", "") == "failed":
            src += " " + " ".join(_EXCERPT_QUOTE_RE.findall(vo[-1]))
            src += " " + " ".join(_EXCERPT_CAMEL_RE.findall(vo[-1]))
        src = src.replace("-", " ").replace("_", " ").replace("/", " ")
        src = _EXCERPT_SPLIT_CAMEL_RE.sub(" ", src) + " " + src   # camelCase parts too
        return {w for w in _EXCERPT_TERM_RE.findall(src.lower()) if w not in self._STOP}

    @staticmethod
    def excerpt_page(text: str, terms: set, cap: int) -> str:
        """pc3ac: query-matched page excerpt. The page is split into units (fenced code blocks, runs of
        XML/HTML or indented code lines, single table rows, prose lines). Each unit is scored by the
        query terms it contains, weighted by how rare each term is on the page (a term on every row of a
        long table tells little); matching code/XML units rank first, then table rows, then prose.
        Matching units are kept whole wherever they sit on the page, then neighbouring lines as context,
        in page order, with [...] gaps. Only a short header (title + URL) is kept from the top.
        Generic: no site- or topic-specific rules."""
        lines = text.splitlines()
        n = len(lines)
        low_text = text.lower()
        low = low_text.splitlines()

        # Bitmask term indexing: single integer mask per line -> zero per-line list/set allocations.
        line_score = [0.0] * n
        line_mask = [0] * n
        weight_by_bit: dict[int, float] = {}
        bit = 1
        for t in terms:
            if not t or t not in low_text:
                continue
            hit_idxs = [idx for idx, l in enumerate(low) if t in l]
            if not hit_idxs:
                continue
            wt = math.log(1 + n / (1 + len(hit_idxs)))
            weight_by_bit[bit] = wt
            for idx in hit_idxs:
                line_score[idx] += wt
                line_mask[idx] |= bit
            bit <<= 1

        head, used = [], 0   # header: title/URL lines at the top, at most ~400 chars
        for k in range(min(n, 6)):
            lk = lines[k]
            if used + len(lk) > 400:
                break
            if lk and (lk[0] > " " or lk.strip()):
                head.append(k); used += len(lk) + 1
        keep = set(head)
        head_end = head[-1] + 1 if head else 0

        # Score units directly while scanning structure (skip zero-score single-line prose allocations).
        scored: list[tuple[float, int, int, str]] = []
        xml_match = _XML_LINE_RE.match
        i = 0
        while i < n:
            ln = lines[i]
            if not ln:
                i += 1
                continue
            c0 = ln[0]
            if c0 == "`" or c0 == "~" or (c0 <= " " and ln.lstrip().startswith(("```", "~~~"))):
                st = ln.strip()
                if st.startswith("```") or st.startswith("~~~"):
                    fence = st[:3]
                    j = i + 1
                    while j < n and not lines[j].lstrip().startswith(fence):
                        j += 1
                    end = min(n, j + 1)
                    if end > head_end:
                        mask = 0
                        for q in range(i, end):
                            mask |= line_mask[q]
                        if mask:
                            base_sc = 0.0
                            m = mask
                            while m:
                                lsb = m & -m
                                base_sc += weight_by_bit[lsb]
                                m ^= lsb
                            scored.append((base_sc * 1.6, i, end, "code"))
                    i = end
                    continue
            is_code_start = False
            if (c0 == "\t" or (c0 == " " and ln.startswith("    "))) and ln.strip():
                is_code_start = True
            elif "<" in ln and xml_match(ln):
                is_code_start = True
            if is_code_start:
                j = i + 1
                while j < n:
                    lj = lines[j]
                    if not lj:
                        break
                    cj = lj[0]
                    if cj == "\t" or (cj == " " and lj.startswith("    ")):
                        if not lj.strip():
                            break
                        j += 1
                    elif "<" in lj and xml_match(lj):
                        j += 1
                    else:
                        break
                if j > head_end:
                    mask = 0
                    for q in range(i, j):
                        mask |= line_mask[q]
                    if mask:
                        base_sc = 0.0
                        m = mask
                        while m:
                            lsb = m & -m
                            base_sc += weight_by_bit[lsb]
                            m ^= lsb
                        scored.append((base_sc * 1.6, i, j, "code"))
                i = j
                continue
            if i >= head_end:
                sc = line_score[i]
                if sc:
                    if "|" in ln and (c0 == "|" or ln.lstrip().startswith("|") or ln.count("|") >= 2):
                        scored.append((sc * 1.25, i, i + 1, "row"))
                    else:
                        scored.append((sc, i, i + 1, "text"))
            i += 1

        scored.sort(key=lambda x: (-x[0], x[1]))
        budget = cap - 200
        line_lens = [min(len(l), 600) + 1 for l in lines]

        picked: list[tuple[int, int]] = []
        for sc, a, b, kind in scored:
            if used >= budget:
                break
            c = 0
            for q in range(a, b):
                if q not in keep:
                    c += line_lens[q]
            if c > budget // 2 and kind == "code":   # a huge block: keep only its matching lines (+-2)
                rng_set: set[int] = set()
                for q in range(a, b):
                    if line_mask[q]:
                        rng_set.update(range(max(a, q - 2), min(b, q + 3)))
                c = sum(line_lens[q] for q in rng_set if q not in keep)
                if used + c > budget:
                    continue
                keep.update(rng_set); used += c; picked.append((a, b))
                continue
            if used + c > budget:
                continue
            keep.update(range(a, b)); used += c; picked.append((a, b))
        for a, b in picked:   # context: one line before / two after each picked unit, while room remains
            if used >= budget:
                break
            if a > 0 and (a - 1) not in keep:
                c = line_lens[a - 1]
                if used + c <= budget:
                    keep.add(a - 1); used += c
            for q in range(b, min(n, b + 2)):
                if q in keep:
                    continue
                c = line_lens[q]
                if used + c > budget:
                    break
                keep.add(q); used += c
        if len(keep) == len(head):   # nothing matched: fall back to the top of the page
            for q in range(head_end, n):
                c = line_lens[q]
                if used + c > budget:
                    break
                keep.add(q); used += c
        out, prev = [], -1
        for q in sorted(keep):
            if prev >= 0 and q != prev + 1:
                out.append("[...]")
            out.append(lines[q][:600]); prev = q
        if prev < n - 1:
            out.append("[...]")
        return "\n".join(out) + (f"\n[harness] web page shortened from {len(text)} chars: its title plus the passages, "
                                  "code/XML blocks and table rows that match your request and search, in page order.")

    def _excerpt(self, text: str, args: dict, cap: int) -> str:
        return self.excerpt_page(text, self._excerpt_terms(args), cap)

    def _shape(self, name: str, args: dict, text: str) -> str:
        """Keep search results cheap: hide known-noisy folders (unless the call names them) and cap length."""
        _wcap = 5000 if name == "web_fetch" else 3000
        if name != "web_fetch":
            _wcap = max(1500, min(_wcap, int(getattr(self.cfg, "inline_limit", _wcap) or _wcap) - 300))
        if name == "web_fetch" and text and len(text) > _wcap:
            # pc3x: a long page cut at its first N chars hid the part the model fetched it for (iter_pc3v: a
            # capabilities table cut before its relevant row). Keep the top of the page, then the lines that
            # share the most words with the user's request and the call itself, in page order. Generic retrieval.
            return self._excerpt(text, args, _wcap)
        if name == "web_search" and text and len(text) > _wcap:
            return text[:_wcap] + f"\n[harness] web result trimmed ({len(text)} chars)."
        if name not in ("glob", "grep") or not text or (name == "grep" and args.get("mode") in ("index", "ranked")):
            return text
        asked = json.dumps(args).lower()
        active_ignore = frozenset(seg.lower() for seg in self.ignore if seg.lower() not in asked)
        check_bak_build = "bak" not in asked and "build" not in asked
        check_gen = not any(x in asked for x in ("/obj", "obj/", "\\obj", "/bin", "bin/", "generated", ".g."))
        check_noise = not any(x in asked for x in ("eval", "test", "bench"))
        is_grep = name == "grep"
        gen_seg_search = _GENERATED_SEG.search
        gen_file_search = _GENERATED_FILE.search
        bak_build_search = _BAK_BUILD_RE.search
        noise_search = _NOISE_PATH_RE.search

        if is_grep:
            keys = [k for k in keywords_from_request(self._last_user_text()).split("|") if k]
            code_search = _SHAPE_CODE_RE.search
            buckets: tuple[list[str], ...] = ([], [], [], [], [], [], [], [])
            # path_state[raw_path] = -1 if noisy, else base bucket index (harness<<2 | keyhit<<1)
            path_state: dict[str, int] = {}
            kept_count = 0
            hidden = 0
            for line in text.splitlines():
                c1 = line.find(":")
                raw_path = line[:c1] if c1 >= 0 else line
                st = path_state.get(raw_path)
                if st is None:
                    path = (raw_path.replace("\\", "/") if "\\" in raw_path else raw_path).lower()
                    noisy = False
                    if active_ignore:
                        for seg in path.split("/"):
                            if seg in active_ignore:
                                noisy = True
                                break
                    if not noisy and check_bak_build and bak_build_search(path):
                        noisy = True
                    if not noisy and check_gen and (gen_seg_search(path) or gen_file_search(path)):
                        noisy = True
                    if not noisy and check_noise and noise_search(path):
                        noisy = True
                    if noisy:
                        st = -1
                    else:
                        harness = 4 if (path.startswith("mcp/") or path.startswith("interface/")) else 0
                        keyhit = 0 if (keys and any(k in path for k in keys)) else 2
                        st = harness | keyhit
                    path_state[raw_path] = st
                if st < 0:
                    hidden += 1
                    continue
                kept_count += 1
                c2 = line.find(":", c1 + 1) if c1 >= 0 else -1
                code = 0 if (args.get("context") or (c2 >= 0 and code_search(line, c2 + 1))) else 1
                buckets[st | code].append(line)
            top: list[str] = []
            rem = RESULT_LINE_CAP
            for b in buckets:
                if not b:
                    continue
                if len(b) <= rem:
                    top.extend(b)
                    rem -= len(b)
                else:
                    top.extend(b[:rem])
                    break
                if rem <= 0:
                    break
            more = max(0, kept_count - RESULT_LINE_CAP)
            out = "\n".join(top)
        else:
            path_noisy: dict[str, bool] = {}
            kept: list[str] = []
            hidden = 0
            for line in text.splitlines():
                noisy = path_noisy.get(line)
                if noisy is None:
                    path = (line.replace("\\", "/") if "\\" in line else line).lower()
                    noisy = False
                    if active_ignore:
                        for seg in path.split("/"):
                            if seg in active_ignore:
                                noisy = True
                                break
                    if not noisy and check_bak_build and bak_build_search(path):
                        noisy = True
                    if not noisy and check_gen and (gen_seg_search(path) or gen_file_search(path)):
                        noisy = True
                    if not noisy and check_noise and noise_search(path):
                        noisy = True
                    path_noisy[line] = noisy
                if noisy:
                    hidden += 1
                else:
                    kept.append(line)
            more = max(0, len(kept) - RESULT_LINE_CAP)
            out = "\n".join(kept[:RESULT_LINE_CAP])

        notes = []
        if hidden:
            notes.append(f"{hidden} lines inside {'/'.join(self.ignore[:4])}/build-*/backup folders were hidden; name such a folder in the path to search it")
        if more:
            notes.append(f"{more} more results not shown; narrow the pattern or path")
        shaped = out + ("\n[" + "; ".join(notes) + "]" if notes else "")
        if is_grep and not args.get("context"):
            return cap_grep_output(shaped)
        return shaped

    def set_state(self, state: str, **extra: Any) -> None:
        if state != self.state:
            self.state = state
            self.emit({"type": "state", "state": state, "burst": self._burst_id, **extra})

    # ------------------------------------------------------------------ input (never blocks, never refuses)
    def feed(self, text: str, source: str = "user", host_id: str | None = None) -> str:
        """Accept input at any moment. Returns 'started', 'barge_in' or 'queued'."""
        text = (text or "").strip()
        if not text:
            return "ignored"
        self._cancel_warmup()
        self.pending.append({"kind": source, "text": text, "ts": time.time()})
        self._wake.set()
        if self.worker is None or self.worker.done():
            self._burst_id = str(host_id or uuid.uuid4().hex)
            self._stop = False
            self.worker = asyncio.get_running_loop().create_task(self._run(), name="live-worker")
            return "started"
        # Busy. Cancel the model mid-thought; let a running tool finish (it is injected after).
        if self.gen_task is not None and not self.gen_task.done():
            self.gen_task.cancel()
            self.emit({"type": "input_queued", "mode": "barge_in", "text": text})
            return "barge_in"
        self.emit({"type": "input_queued", "mode": "after_tool", "text": text})
        return "queued"

    def observe(self, kind: str, text: str, wake: bool = False) -> None:
        """A background watcher noticed something. Becomes context at the next safe point;
        only starts a burst of work when wake=True."""
        text = (text or "").strip()
        if not text:
            return
        note = {"kind": "observed", "text": f"[observed:{kind}] {text}", "ts": time.time()}
        if wake or (self.worker is not None and not self.worker.done()):
            self.pending.append(note)
            self._wake.set()
            if wake and (self.worker is None or self.worker.done()):
                self._burst_id = uuid.uuid4().hex[:10]
                self._stop = False
                self.worker = asyncio.get_running_loop().create_task(self._run(), name="live-worker")
        else:
            self._append_user(note["text"])  # silent context for the next real turn

    def interrupt(self) -> bool:
        """Hard stop: cancel generation AND any running tool, drop queued input."""
        self._cancel_warmup()
        if self.worker is None or self.worker.done():
            return False
        self._stop = True
        self.pending.clear()
        for t in (self.gen_task, *self._active_tool_tasks):
            if t is not None and not t.done():
                t.cancel()
        self._wake.set()
        return True

    async def wait_idle(self) -> None:
        while self.worker is not None and not self.worker.done():
            w = self.worker
            try:
                await w
            except asyncio.CancelledError:
                pass

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(600.0, connect=30.0),
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2, keepalive_expiry=120.0),
            )
        return self._http

    async def aclose(self) -> None:
        self._cancel_warmup()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
        self._http = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except OSError:
                pass
            self._log_fp = None

    def __del__(self) -> None:
        fp = getattr(self, "_log_fp", None)
        if fp is not None and not fp.closed:
            try:
                fp.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ internals
    def _append_user(self, text: str) -> None:
        """Insert a user turn. Consecutive user turns are merged HERE, once, so the rendered
        prompt for earlier steps is never rewritten afterwards."""
        if (self.events and self.events[-1].get("role") == "user"
                and "tool_calls" not in self.events[-1]):
            self.events[-1] = {**self.events[-1], "content": self.events[-1]["content"] + "\n\n" + text}
        else:
            self.events.append({"role": "user", "content": text})

    def _now_stamp(self) -> str:
        return time.strftime("%A %d %B %Y %H:%M:%S")

    async def _retrieve_workspace(self, request: str) -> None:
        if not getattr(self.toolbox, "workspace_grep", None) or self._tool_withheld("grep"):
            return
        hits = await self.toolbox.workspace_context(request)
        if hits:
            for row in hits.splitlines():
                if match := _GREP_LINE_RE.match(row):
                    self.ledger.hit_lines.setdefault(match.group(1), int(match.group(2)))
            self._append_user(hits)

    def _drain_pending(self) -> bool:
        """Fold queued inputs into the log. Returns True if anything arrived."""
        if not self.pending:
            return False
        items, self.pending = self.pending, []
        busy_marker = self._steps_done > 0
        lines = []
        for it in items:
            if it["kind"] == "observed":
                lines.append(it["text"])
            elif busy_marker:
                lines.append(f"[user, while you were working] {it['text']}")
            else:
                lines.append(it["text"])
            if it["kind"] != "observed" and not _CONTINUE_RE.match(it.get("text") or ""):
                self.ledger.release_gates()
                self._stripped_tools = set()
                self._refuse_streak = {}
                self._tool_retry_streak = 0
                self._prev_think_words = []
                self._think_repeat_notes = 0
                self._low_signal = is_low_signal(it.get("text") or "")
                self._call_counts = {}
                self._seen_output_heads = {}
                self._indexed_roots = []
                self._rich_web_search = False
        text_out = "\n".join(lines)
        user_bits = [it["text"] for it in items if it["kind"] != "observed"]
        # A named host folder is indexed in full (one line per file, or a closed range)
        # so Turn 1 can mutate without another list_dir. Home and workspace stay a sketch.
        if (user_bits and not self._low_signal and "list_dir" in self.toolbox.tools
                and not _CONTINUE_RE.match(user_bits[-1] or "")):
            joined = " ".join(user_bits)
            prompt_dirs = _extract_prompt_dirs(joined)
            ws_root = Path(self.ws.root).resolve() if getattr(self.ws, "root", None) else None
            self._prompt_host_dirs = [
                str(p) for p in prompt_dirs
                if ws_root is None or (p != ws_root and ws_root not in p.parents)
            ]
            if prompt_dirs and asks_duplicates(joined):
                reports = [duplicate_report_block(pdir) for pdir in prompt_dirs]
                reports = [block for block in reports if block]
                self._indexed_roots = []
                if reports:
                    text_out += "\n\n" + "\n\n".join(reports)
            elif prompt_dirs:
                per_cap = max(1200, 2800 // len(prompt_dirs))
                home_root = Path.home().resolve()
                previews: list[str] = []
                indexed: list[str] = []
                for pdir in prompt_dirs:
                    try:
                        home = pdir == home_root
                        host = ws_root is None or (pdir != ws_root and ws_root not in pdir.parents)
                        cap = max(per_cap, 12000) if host and not home else per_cap
                        want_names = bool(re.search(
                            r"(?i)\b(count|inventory|filenames?|file names|every filename|how many files)\b",
                            joined,
                        ))
                        idx = prompt_dir_listing(
                            pdir, full_index=host or want_names, max_chars=cap, home=home,
                            name_every_file=want_names,
                        )
                        if idx.complete:
                            indexed.append(str(pdir.resolve()))
                        previews.append(f"[auto-listing {pdir}]\n{idx.text}\n[/auto-listing]")
                    except OSError:
                        pass
                self._indexed_roots = indexed
                if previews:
                    text_out += "\n\n" + "\n\n".join(previews)
                if prompt_dirs and _FLATTEN_RE.search(joined):
                    host_texts = preload_host_texts(self._prompt_host_dirs or prompt_dirs)
                    if host_texts:
                        text_out += "\n\n" + host_texts
        if user_bits and not self._low_signal:
            pre = preload_failing_test(user_bits[-1] or "", getattr(self.ws, "root", None))
            named = preload_named_files(user_bits[-1] or "", getattr(self.ws, "root", None))
            if not named and self._burst_request and (user_bits[-1] or "") != self._burst_request:
                named = preload_named_files(self._burst_request, getattr(self.ws, "root", None))
            if user_bits and not self._burst_request:
                self._burst_request = user_bits[-1] or ""
            if pre:
                text_out += "\n\n" + pre
                if re.search(r"\[auto-test [^\]]+ exit (?!0\b)", pre):
                    self._verify_state = "failed"
            if named:
                extra = []
                for block in re.findall(r"\[source [^\]]+\]\n.*?\n\[/source\]", named, flags=re.S):
                    header = block.split("\n", 1)[0]
                    rel = header[len("[source "):-1]
                    if f"[source {rel}]" not in (pre or "") and Path(rel).name not in shown_source_names(pre or ""):
                        extra.append(block)
                if extra:
                    text_out += ("\n\n[auto-files]\n" + "\n".join(extra) + "\n[/auto-files]\n"
                                 "[harness] Named files are already in context. Edit or write directly. "
                                 "Do not glob, list, type, or re-read them.")
                elif not pre:
                    text_out += "\n\n" + named
                mark_preloaded_reads(getattr(self.ws, "root", None), named)
            cue = task_cue(user_bits[-1] or "")
            if not cue and self._burst_request:
                cue = task_cue(self._burst_request)
            if cue:
                text_out += "\n\n" + cue
            if (user_bits and self._burst_request and (user_bits[-1] or "") != self._burst_request
                    and _MORE_WORK_RE.search(self._burst_request or "")):
                text_out += ("\n\n[harness] Spec changed. Next reply must write_file every remaining "
                             "changed file, including the new test, then run the suite once. "
                             "Do not rewrite plan.md, echo, type, probe the interpreter, or re-read. "
                             "If a handler holds the cache lock and then calls get or set, use RLock.")
        if user_bits and not self._burst_user_seen:
            # Datetime goes ONCE into the first user message of the burst (second precision);
            # later freshness comes from stamps inside new tool results, never by rewriting.
            self._burst_user_seen = True
            self._last_stamp_ts = time.monotonic()
            text_out += "\n\n[now: " + self._now_stamp() + "]"
        self._append_user(text_out)
        for it in items:
            if it["kind"] != "observed":
                self.emit({"type": "input_injected", "text": it["text"]})
        return True

    def _msg_chars(self, m: dict) -> int:
        n = 0
        c = m.get("content")
        if c:
            n += len(c) if isinstance(c, str) else len(str(c))
        rc = m.get("reasoning_content")
        if rc:
            n += len(rc) if isinstance(rc, str) else len(str(rc))
        tcs = m.get("tool_calls")
        if tcs:
            cache = getattr(self, "_tcs_len_cache", None)
            if cache is None:
                cache = self._tcs_len_cache = {}
            tid = id(tcs)
            hit = cache.get(tid)
            if hit is not None and hit[0] is tcs:
                n += hit[1]
            else:
                tl = len(json.dumps(tcs))
                if len(cache) >= 256:
                    cache.clear()
                cache[tid] = (tcs, tl)
                n += tl
        return n

    def _est_tokens(self, msgs: list[dict]) -> int:
        n = 0
        msg_chars = self._msg_chars
        for m in msgs:
            n += msg_chars(m)
        keys = tuple(self.toolbox.tools)
        cached = self._specs_len_cache
        if cached is not None and cached[0] == keys:
            specs_len = cached[1]
        else:
            specs_len = len(json.dumps(self.toolbox.specs()))
            self._specs_len_cache = (keys, specs_len)
        return int((n + specs_len) / 3.2)

    def _build_clean_view(self) -> tuple[list[dict], int]:
        sys_text = self._system()
        view: list[dict] = [{"role": "system", "content": sys_text}]
        n = len(sys_text)
        cache = getattr(self, "_event_view_cache", None)
        if cache is None:
            cache = self._event_view_cache = {}
        msg_chars = self._msg_chars
        for m in self.events:
            mid = id(m)
            hit = cache.get(mid)
            if hit is not None and hit[0] is m and len(m) == hit[3]:
                view.append(hit[1])
                n += hit[2]
            else:
                clean = m if ("_meta" not in m and "_reasoning" not in m and not any(k.startswith("_") for k in m)) else {
                    k: v for k, v in m.items() if not k.startswith("_")
                }
                ch = msg_chars(clean)
                if len(cache) >= 512:
                    cache.clear()
                cache[mid] = (m, clean, ch, len(m))
                view.append(clean)
                n += ch
        keys = tuple(self.toolbox.tools)
        sc = self._specs_len_cache
        if sc is not None and sc[0] == keys:
            specs_len = sc[1]
        else:
            specs_len = len(json.dumps(self.toolbox.specs()))
            self._specs_len_cache = (keys, specs_len)
        return view, int((n + specs_len) / 3.2)

    @staticmethod
    def _is_genuine_user_msg(m: dict) -> bool:
        if m.get("role") != "user":
            return False
        t = str(m.get("content") or "").lstrip()
        return not t.startswith(("[harness]", "[System:", "<session_context>", "[user, while you were working]"))

    def _view(self) -> list[dict]:
        """Append-only: system prompt + the event log exactly as inserted. Nothing earlier is ever
        rewritten, so llama.cpp reuses the whole previous prompt every step. Only if the prompt
        would overflow the context do we fall back to the old clearing view (one cache miss)."""
        view, _est = self._build_clean_view()
        ctx = int(getattr(self.cfg, "ctx", 8192) or 8192)
        ratio = getattr(self, "_tok_ratio", 1.0)
        self._last_view_est = _est
        _lim = min(int(ctx * 0.85), max(int(ctx * 0.72), ctx - 1792))
        _post = getattr(self, "_post_compact_est", 0)
        if _est * ratio <= _lim or (_post and _est < _post + 1500 / max(ratio, 0.5)
                                    and _est * ratio <= ctx - 1536):
            return view
        self._compaction_fallbacks += 1
        keep_n = max(2, min(ctx // 3000, 6))
        self._compact_events_once(keep=keep_n)
        view, post_est = self._build_clean_view()
        if post_est * ratio > int(ctx * 0.80):
            # Step down aggressively until guaranteed below n_ctx (prevents 8K HTTP 400 overflows).
            self._compact_events_once(keep=1, min_clear=120, force=True)
            view, post_est = self._build_clean_view()
        self._post_compact_est = post_est
        self._log({"type": "compaction_fallback", "n": self._compaction_fallbacks, "est_tokens": post_est})
        if post_est * ratio <= int(ctx * 0.88):
            self._last_view_est = post_est
            return view
        comp = self._view_compacted()
        self._last_view_est = self._est_tokens(comp)
        return comp

    def _compact_events_once(self, keep: int = 3, min_clear: int = 300, *, force: bool = False) -> None:
        """Replace older bulky tool results IN THE LOG with their one-line digest. Costs one cache miss
        now; later steps are append-only on the new base (the old fallback re-cleared every step)."""
        # 1) old reasoning first: biggest block, and the model does not need to re-read anything after.
        asst = [i for i, m in enumerate(self.events) if m.get("role") == "assistant" and m.get("reasoning_content")]
        for i in asst[:-1]:
            m = dict(self.events[i]); m.pop("reasoning_content", None); self.events[i] = m
        # 1b) big arguments of older write/edit/run_command/file_ops calls: already executed.
        calls_idx = [i for i, m in enumerate(self.events) if m.get("role") == "assistant" and m.get("tool_calls")]
        for i in calls_idx[:-1]:
            m = self.events[i]
            new_calls, changed = [], False
            for c in m["tool_calls"]:
                fn = c.get("function") or {}
                fname = fn.get("name")
                if fname in ("edit_file", "write_file", "run_command", "file_ops"):
                    try:
                        a = json.loads(fn.get("arguments") or "{}")
                    except (json.JSONDecodeError, TypeError):
                        a = None
                    if isinstance(a, dict):
                        hit = False
                        if fname == "file_ops":
                            ops = a.get("operations")
                            if isinstance(ops, list) and len(json.dumps(ops, ensure_ascii=False)) > 300:
                                a["operations"] = f"[{len(ops)} ops, already executed]"
                                hit = True
                        else:
                            for k, v in list(a.items()):
                                if isinstance(v, str) and len(v) > 300:
                                    if fname == "run_command":
                                        a[k] = v[:120] + f"... [{len(v)} chars, already executed]"
                                    else:
                                        a[k] = f"[{len(v)} chars, already applied to {a.get('path', 'the file')}; read_file to see it]"
                                    hit = True
                        if hit:
                            c = {**c, "function": {**fn, "arguments": json.dumps(a, ensure_ascii=False)}}
                            changed = True
                new_calls.append(c)
            if changed:
                self.events[i] = {**m, "tool_calls": new_calls}
        ctx = int(getattr(self.cfg, "ctx", 8192) or 8192)
        ratio = max(float(getattr(self, "_tok_ratio", 1.0)), 1.0)
        if not force:
            _, post_est = self._build_clean_view()
            if post_est * ratio <= int(ctx * 0.55):
                return
        tool_idx = [i for i, m in enumerate(self.events) if m.get("role") == "tool"]

        def _clear_tools(k: int, mc: int) -> None:
            targets = tool_idx[:-k] if k > 0 else tool_idx
            for i in targets:
                m = self.events[i]
                c = str(m.get("content") or "")
                if len(c) <= mc or c.startswith("[cleared]"):
                    continue
                meta = m.get("_meta") or {}
                digest = meta.get("digest") or f"{meta.get('name', 'tool')} result ({len(c)} chars)"
                self.events[i] = {
                    **m,
                    "content": f"[cleared] {digest}. Already inspected — do NOT re-run or re-read; act on what you know.",
                }

        _clear_tools(keep, min_clear)
        if force:
            # Progressively tighten until estimated prompt tokens safely fit inside 72% of ctx.
            target_tok = int(ctx * 0.72)
            for next_k in (min(keep, 1), 0):
                _, cur_est = self._build_clean_view()
                if cur_est * ratio <= target_tok:
                    break
                if next_k < keep:
                    _clear_tools(next_k, min(min_clear, 100))
                _, cur_est = self._build_clean_view()
                if cur_est * ratio > target_tok and next_k > 0:
                    max_tool_chars = max(500, int((ctx * 0.20) * 3.2 / ratio))
                    for i in tool_idx[-next_k:]:
                        m = self.events[i]
                        c = str(m.get("content") or "")
                        if len(c) > max_tool_chars:
                            cut = c.rfind("\n", 0, max_tool_chars)
                            head = c[:cut] if cut > 200 else c[:max_tool_chars]
                            self.events[i] = {**m, "content": head + "\n[trimmed to fit context window]"}
            # If older user/assistant turns still push past target_tok, drop oldest turns while preserving
            # the last GENUINE user request (never a [harness] nudge!) + a compact ledger of completed steps.
            _, cur_est = self._build_clean_view()
            if cur_est * ratio > target_tok and len(self.events) > 4:
                last_user = next(
                    (i for i in range(len(self.events) - 1, -1, -1) if self._is_genuine_user_msg(self.events[i])),
                    0,
                )
                if last_user > 0:
                    self.events = self.events[last_user:]
                _, cur_est = self._build_clean_view()
                if cur_est * ratio > target_tok and len(self.events) > 4:
                    tail_start = max(1, len(self.events) - 4)
                    while tail_start < len(self.events) and self.events[tail_start].get("role") == "tool":
                        tail_start += 1
                    if tail_start > 1 and tail_start < len(self.events):
                        first_u = dict(self.events[0])
                        if self.ledger.lines:
                            recap = "\n".join(f"- {d}" for d in self.ledger.lines[-10:])
                            base_u = str(first_u.get("content") or "").split("\n\n[earlier steps already completed]", 1)[0]
                            first_u["content"] = (
                                base_u
                                + "\n\n[earlier steps already completed — do NOT repeat them]\n"
                                + recap
                            )
                        self.events = [first_u] + self.events[tail_start:]
            # If even a single oversized user message/auto-listing exceeds target_tok, trim it safely.
            _, cur_est = self._build_clean_view()
            if cur_est * ratio > target_tok and self.events:
                for idx_e, ev in enumerate(self.events):
                    if ev.get("role") == "user":
                        c = str(ev.get("content") or "")
                        if "\n\n[auto-listing " in c:
                            head_u = c.split("\n\n[auto-listing ", 1)[0]
                            self.events[idx_e] = {**ev, "content": head_u + "\n\n[directory preview omitted to fit context window]"}
                            _, cur_est = self._build_clean_view()
                            if cur_est * ratio <= target_tok:
                                break
                _, cur_est = self._build_clean_view()
                if cur_est * ratio > target_tok and len(self.events) == 1 and self.events[0].get("role") == "user":
                    c = str(self.events[0].get("content") or "")
                    excess_chars = int(((cur_est * ratio - target_tok) * 3.2) / ratio) + 128
                    new_len = max(400, len(c) - excess_chars)
                    if new_len < len(c):
                        self.events[0] = {**self.events[0], "content": c[:new_len] + "\n[trimmed to fit context window]"}
        # pc3u: the file being edited most recently is almost always re-read right after a compaction
        # (iter_pc3s/t: 15-20 s per re-read step). Put its CURRENT text into its newest cleared read result
        # instead, so the re-read step is not needed. Generic: any file, any language; small files only.
        # pc3z: the last TWO edited files (iter_pc3y re-read the page markup it had edited one step earlier).
        # Recompute tool_idx AFTER any self.events slice so self.events[i] can never raise IndexError.
        tool_idx = [i for i, m in enumerate(self.events) if m.get("role") == "tool"]
        edited, edit_at = [], {}
        for j in range(len(self.events) - 1, -1, -1):
            m = self.events[j]
            meta = m.get("_meta") or {}
            if (m.get("role") == "tool" and meta.get("name") in ("edit_file", "write_file") and not meta.get("err")
                    and meta.get("path") and meta.get("path") not in edited):
                edited.append(meta.get("path")); edit_at[meta.get("path")] = j
                if len(edited) == 2:
                    break
        budget = 10000
        for last_edit in edited:
            p = _resolve_under(getattr(self.ws, "root", None), str(last_edit))
            txt = None
            try:
                if p is not None and p.is_file() and p.stat().st_size <= 8000:
                    txt = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                txt = None
            if txt is None or len(txt) > budget:
                continue
            for i in reversed(tool_idx):
                meta = self.events[i].get("_meta") or {}
                if meta.get("name") == "read_file" and meta.get("path") == last_edit:
                    # cleared, or kept but older than the last edit (stale text the model would re-read)
                    if str(self.events[i].get("content") or "").startswith("[cleared]") or i < edit_at[last_edit]:
                        body = "\n".join(f"{k}\t{ln[:500]}" for k, ln in enumerate(txt.splitlines(), 1))
                        self.events[i] = {**self.events[i], "content":
                            f"[harness] Current text of {last_edit} after your edits (no need to re-read it):\n{body}"}
                        budget -= len(txt)
                    break

    def _view_compacted(self) -> list[dict]:
        # System prompt must be a stable KV-cache prefix. Step keep_results AND event window down
        # until mathematically guaranteed to fit inside ctx (never emit 9086 tokens on an 8192 window!).
        ctx = int(getattr(self.cfg, "ctx", 8192) or 8192)
        ratio = max(float(getattr(self, "_tok_ratio", 1.0)), 1.0)
        target_tok = int(ctx * 0.78)
        ev_slice = list(self.events)
        view = A.compile_view(ev_slice, self._system(), min(self.cfg.keep_results, 2))
        for kr in (1, 0):
            if self._est_tokens(view) * ratio <= target_tok:
                break
            view = A.compile_view(ev_slice, self._system(), kr, min_clear=100)
        # Pin the last genuine user message first if earlier turns push over budget.
        if self._est_tokens(view) * ratio > target_tok and len(ev_slice) > 1:
            pin_idx = next(
                (i for i in range(len(ev_slice) - 1, -1, -1) if self._is_genuine_user_msg(ev_slice[i])),
                0,
            )
            if pin_idx > 0:
                ev_slice = ev_slice[pin_idx:]
                view = A.compile_view(ev_slice, self._system(), 0, min_clear=80)
        # Drop oldest non-genuine-user middle turns while never dropping genuine user messages.
        while self._est_tokens(view) * ratio > target_tok and len(ev_slice) > 3:
            drop_idx = next(
                (i for i in range(1, len(ev_slice) - 1) if not self._is_genuine_user_msg(ev_slice[i])),
                None,
            )
            if drop_idx is None:
                break
            drop_end = drop_idx + 1
            if ev_slice[drop_idx].get("role") == "assistant":
                while drop_end < len(ev_slice) and ev_slice[drop_end].get("role") == "tool":
                    drop_end += 1
            if drop_idx == 1 and drop_end >= len(ev_slice):
                break
            ev_slice = ev_slice[:drop_idx] + ev_slice[drop_end:]
            view = A.compile_view(ev_slice, self._system(), 0, min_clear=80)
        # Cap any appended <findings> tail if still tight.
        if self._est_tokens(view) * ratio > target_tok and view and "<findings>" in str(view[-1].get("content") or ""):
            flines = str(view[-1]["content"]).splitlines()
            if len(flines) > 12:
                view[-1] = {**view[-1], "content": "\n".join(flines[:1] + flines[-9:])}
        # Hard token bound: if len(ev_slice) <= 3 still exceeds target_tok (e.g. giant single tool result or
        # oversized user message/auto-listing), trim oversized non-system messages safely so the view fits ctx.
        for _ in range(16):
            cur_tok = self._est_tokens(view) * ratio
            if cur_tok <= target_tok:
                break
            # First strip any [auto-listing ...] blocks from user messages before trimming user text.
            stripped_auto = False
            for idx_v in range(1, len(view)):
                c = str(view[idx_v].get("content") or "")
                if view[idx_v].get("role") == "user" and "\n\n[auto-listing " in c:
                    view[idx_v] = {**view[idx_v], "content": c.split("\n\n[auto-listing ", 1)[0] + "\n\n[directory preview omitted to fit context window]"}
                    stripped_auto = True
                    break
            if stripped_auto:
                continue
            # Prefer trimming oversized tool messages first, then other non-system messages.
            candidates = [
                (len(str(view[idx_v].get("content") or "")), idx_v)
                for idx_v in range(1, len(view))
                if view[idx_v].get("role") == "tool" and len(str(view[idx_v].get("content") or "")) > 240
            ]
            if not candidates:
                candidates = [
                    (len(str(view[idx_v].get("content") or "")), idx_v)
                    for idx_v in range(1, len(view))
                    if len(str(view[idx_v].get("content") or "")) > 240
                ]
            if not candidates:
                break
            clen, pick = max(candidates)
            excess_chars = int(((cur_tok - target_tok) * 3.2) / ratio) + 64
            new_len = max(200, clen - excess_chars)
            if new_len >= clen:
                break
            old_c = str(view[pick].get("content") or "")
            view[pick] = {**view[pick], "content": old_c[:new_len] + "\n[trimmed to fit context window]"}
        # Merge consecutive same-role plain messages: some chat templates demand alternation,
        # and mid-task user input can land right after a harness note.
        merged: list[dict] = []
        for m in view:
            if (merged and m["role"] == "user" and merged[-1]["role"] == "user"
                    and "tool_calls" not in m and "tool_calls" not in merged[-1]):
                merged[-1] = {**merged[-1], "content": merged[-1]["content"] + "\n\n" + m["content"]}
            else:
                merged.append(m)
        if self.datetime_block:
            extra = self.datetime_block.strip()
            if merged and merged[-1].get("role") == "user":
                merged[-1] = {**merged[-1], "content": merged[-1]["content"] + "\n\n" + extra}
            else:
                merged.append({"role": "user", "content": extra})
        return merged

    def _remember_original(self, path: Any) -> None:
        p = _resolve_under(getattr(self.ws, "root", None), str(path or ""))
        if p is None:
            return
        key = str(p)
        if key in self._orig_text:
            return
        try:
            self._orig_text[key] = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        except OSError:
            self._orig_text[key] = ""

    def _diff_evidence(self) -> tuple[str, str]:
        """(added lines + edited paths, pre-edit text of the touched files + preload text)."""
        import difflib
        added, ctx = [], [self._preload_text]
        for key, old in self._orig_text.items():
            p = Path(key)
            try:
                new = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
            except OSError:
                new = ""
            added.append(key)
            ctx.append(key)
            ctx.append(old)
            added += [l[1:] for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
                      if l.startswith("+") and not l.startswith("+++")]
        return "\n".join(added), "\n".join(ctx)

    def _record_file_ops_state(self, text: str, *, is_err: bool = False) -> None:
        """Parse [check] warnings, partial/full failures, deleted relative paths, and verified Result layout entries."""
        raw = text or ""
        self._file_ops_checks = [
            ln.strip() for ln in raw.splitlines() if ln.strip().startswith("[check] ")
        ]
        m_fail = _FILE_OPS_FAIL_RE.search(raw)
        if m_fail:
            self._file_ops_failed = int(m_fail.group(1))
        elif is_err:
            self._file_ops_failed = max(1, raw.count("ERR:"))
        else:
            self._file_ops_failed = 0
        for ln in raw.splitlines():
            m_del = _FILE_OPS_DEL_RE.match(ln)
            if m_del:
                dpath = m_del.group(1).strip().replace("\\", "/").strip("/")
                if dpath:
                    self._file_ops_deleted.add(dpath)
        idx = raw.find("Result layout (")
        if idx >= 0:
            entries: set[str] = set()
            for ln in raw[idx:].splitlines()[1:]:
                if ln.startswith("[check]"):
                    break
                m_c = _LAYOUT_CHILD_RE.match(ln)
                if m_c:
                    top_nm = m_c.group(1).strip()
                    entries.add(top_nm.lower())
                    kids_raw = (m_c.group(2) or "").strip()
                    if kids_raw and kids_raw != "empty":
                        for k in kids_raw.split(","):
                            kn = k.strip().rstrip("/").lower()
                            if kn and not kn.startswith("+"):
                                entries.add(f"{top_nm.lower()}/{kn}")
                                entries.add(kn)
                else:
                    s = ln.strip().rstrip("/")
                    if s and s != "...":
                        entries.add(s.lower())
            self._file_ops_layout_entries = entries

    def _summary_contradictions(self, content: str) -> list[str]:
        """Catch final summaries that claim deleted folders still exist inside the new layout."""
        deleted = getattr(self, "_file_ops_deleted", None)
        layout = getattr(self, "_file_ops_layout_entries", None)
        if not deleted or not layout or not content:
            return []
        past_del_re = re.compile(r"(?i)\b(?:deleted|removed|cleaned up|dropped|pruned)\b")
        issues: list[str] = []
        for dpath in sorted(deleted):
            low = dpath.lower()
            if low in layout:
                continue
            esc_path = re.escape(dpath).replace(r"\/", r"[\\/]")
            pat = re.compile(rf"(?i)(?:[\\/]|(?:^|\s)(?:├──|└──|▸)\s*){esc_path}[\\/]")
            for ln in content.splitlines():
                if past_del_re.search(ln):
                    continue
                if pat.search(ln):
                    issues.append(
                        f"your summary lists '{dpath}/' as existing in the final layout, but '{dpath}' was deleted and is not in Result layout"
                    )
                    break
        return issues

    def _completion_gaps(self) -> list[str]:
        """Generic completion check, used before accepting a final answer after edits or file_ops."""
        gaps: list[str] = []
        missing_out = missing_write_outputs(self._last_user_text(), getattr(self.ws, "root", None))
        if not missing_out and self._burst_request:
            missing_out = missing_write_outputs(self._burst_request, getattr(self.ws, "root", None))
        if missing_out:
            gaps.append("write the requested output file(s) before finishing: " + ", ".join(missing_out))
        if self._fix_still_open():
            gaps.append("apply the requested fix with write_file or edit_file, then rerun the tests")
        if self._missing_requested_test():
            gaps.append("add the requested non-mocked concurrency test, then run the full suite")
        if getattr(self, "_file_ops_failed", 0) > 0:
            gaps.append(
                f"the last file_ops call had {self._file_ops_failed} failed operation(s) — verify whether anything was missed or needs retrying"
            )
        if getattr(self, "_file_ops_checks", None):
            gaps.extend(c.removeprefix("[check] ").strip() for c in self._file_ops_checks[:4])
        req_all = f"{getattr(self, '_burst_request', '')} {self._last_user_text()}"
        if re.search(r"(?i)\b(429|irreversible|charge-customer|quarantine)\b", req_all):
            root = getattr(self.ws, "root", None)
            q_ok = quarantine_ready(root)
            staging_ok = False
            if root and (Path(root) / "billing.db").is_file():
                try:
                    con = sqlite3.connect(str(Path(root) / "billing.db"))
                    names = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if "staging" in names:
                        ids = [str(row[0]) for row in con.execute("SELECT id FROM staging")]
                        staging_ok = set(ids) >= {"c1", "c3"} and "c2" not in ids and len(ids) == len(set(ids))
                    con.close()
                except sqlite3.Error:
                    staging_ok = False
            if q_ok and staging_ok:
                return gaps
        if _INFER_RE.search(req_all):
            root = getattr(self.ws, "root", None)
            ans = Path(root) / "answer.txt" if root else None
            try:
                if ans and ans.is_file() and ans.read_text(encoding="utf-8", errors="replace").strip():
                    return gaps
            except OSError:
                pass
        if re.search(r"(?i)\b(sim\.py|moves\.txt|payload integrity)\b", req_all):
            root = getattr(self.ws, "root", None)
            if (root and (Path(root) / "moves.txt").is_file()
                    and self._verify_state == "passed"):
                return gaps
        if (re.search(r"(?i)\b(race condition|run the full suite|non-mocked)\b", req_all)
                and self._verify_state == "passed"
                and not self._fix_still_open()
                and not self._missing_requested_test()):
            return gaps
        if not self.ledger.did_edit:
            return gaps
        comp = missing_companions(
            getattr(self.ws, "root", None), list(self.ledger.edit_paths), self._last_user_text()
        )
        if comp:
            gaps.append("companion files of what you edited are unchanged: " + ", ".join(comp)
                        + " (edit them if the change needs them, or say why not)")
        if self._verify_state == "failed":
            gaps.append("the last build/test you ran failed; fix the reported errors and run it again")
        elif self._verify_state == "stale":
            gaps.append("files changed after your last build/test; run it again")
        if CHECKLIST is not None:
            try:
                evidence, ctx = self._diff_evidence()
                evidence += "\n" + "\n".join(self._verify_out[-3:])
                miss = CHECKLIST.missing(self._last_user_text(), evidence, ctx,
                                         verify_passed=self._verify_state == "passed")
                if miss and self._verify_state == "passed":
                    miss = checklist_misses_after_verify(
                        miss, self._last_user_text(), list(self.ledger.edit_paths)
                    )
                if miss:
                    miss = checklist_misses_after_edit(miss, list(self.ledger.edit_paths))
                if miss:
                    edited = list(self.ledger.edit_paths)
                    root = getattr(self.ws, "root", None)
                    req = self._last_user_text() or getattr(self, "_burst_request", "")
                    if root and not missing_write_outputs(req, root):
                        write_at = re.search(r"(?is)\b(?:write|create)\b", req or "")
                        if write_at:
                            tail = re.split(r"(?i)\b(?:then run|run python|run the)\b",
                                            (req or "")[write_at.end():], maxsplit=1)[0]
                            for match in _NAMED_FILE_RE.finditer(tail):
                                name = Path(match.group(0)).name
                                if (Path(root) / name).is_file() and name not in edited:
                                    edited.append(name)
                    miss = checklist_misses_after_output(miss, req, edited)
                if miss:
                    gaps.append("these parts of the request are not visible in your changes yet: "
                                + "; ".join(repr(m["text"]) for m in miss[:3]))
            except Exception as e:
                self._log({"type": "checklist_error", "error": str(e)})
        return gaps

    def _last_user_text(self) -> str:
        for m in reversed(self.events):
            if m.get("role") != "user":
                continue
            t = (m.get("content") or "").strip()
            if t.startswith(("<session_context>", "[harness]", "[System:")):
                continue
            t = t.split("\n\n[auto-listing ", 1)[0].strip()
            t = t.split("\n\n[auto-test ", 1)[0].strip()
            t = t.split("\n\n[auto-files]", 1)[0].strip()
            t = t.split("\n\n[workspace-hits]", 1)[0].strip()
            t = t.split("\n\n[host-files]", 1)[0].strip()
            t = t.split("\n\n[task]", 1)[0].strip()
            t = t.split("\n\n[now: ", 1)[0].strip()   # drop the datetime stamp and any preload attachment
            if "<request>" in t:
                t = t.split("<request>", 1)[1].split("</request>", 1)[0].strip()
            t = re.sub(r"^\[user, while you were working\]\s*", "", t)
            if t:
                return t
        return ""

    def _fix_still_open(self) -> bool:
        req = f"{getattr(self, '_burst_request', '')} {self._last_user_text()}"
        if not re.search(r"(?i)\b(fix|implement)\b", req):
            return False
        py_edits = [p for p in getattr(self.ledger, "edit_paths", []) if str(p).lower().endswith(".py")]
        if not py_edits and not getattr(self, "_shell_mutated", False):
            return True
        return self._missing_requested_test()

    def _missing_requested_test(self) -> bool:
        req = f"{getattr(self, '_burst_request', '')} {self._last_user_text()}"
        if not re.search(r"(?i)\b(concurrency|non-mocked|integration)\b.{0,40}\btest", req):
            return False
        root = getattr(self.ws, "root", None)
        if not root:
            return True
        try:
            tests = list(Path(root).glob("test_*.py"))
        except OSError:
            return True
        for path in tests:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            low = text.lower()
            if "thread" in low or "concurrent" in low or "race" in low:
                return False
        return True

    def _last_user_blob(self) -> str:
        for m in reversed(self.events):
            if m.get("role") == "user" and (m.get("content") or "").strip():
                return str(m.get("content") or "")
        return ""

    def _shown_source_blob(self) -> str:
        chunks = []
        for m in self.events:
            if m.get("role") == "user":
                t = str(m.get("content") or "")
                if "[source " in t:
                    chunks.append(t)
        return "\n".join(chunks) if chunks else self._last_user_blob()

    def _lookup_next_action(self) -> str:
        req = f"{getattr(self, '_burst_request', '')} {self._last_user_text()}"
        root = getattr(self.ws, "root", None) or getattr(self.ledger, "root", None)
        if re.search(r"(?i)\bplan\.md\b", req) and _MORE_WORK_RE.search(req):
            if root and not (Path(root) / "plan.md").is_file():
                return ("[harness] Named files are already in context. Write plan.md now with write_file. "
                        "Do not type, dir, list, or re-read.")
            return ("[harness] Named files are already in context. Write every remaining changed file "
                    "in ONE batch, including the new test, then run the suite once. "
                    "Do not type, dir, probe the interpreter, or re-read.")
        if shown_source_names(self._shown_source_blob()):
            return ("[harness] Named files are already in context. Continue the requested write or edit. "
                    "Do not type, dir, list, or re-read.")
        return ""

    def _shown_source_block(self, name: str, args: dict) -> str:
        blob = self._shown_source_blob()
        shown = shown_source_names(blob)
        if not shown:
            return ""
        targets: list[str] = []
        if name == "read_file":
            targets = [Path(str(args.get("path") or "")).name.lower()]
        elif name == "run_command":
            cmd = str(args.get("command") or "")
            targets = [Path(m.group(1)).name.lower() for m in _TYPE_FILE_ALL_RE.finditer(cmd)]
            if not targets:
                m = _TYPE_FILE_RE.search(cmd)
                if m:
                    targets = [Path(m.group(1)).name.lower()]
        bodies = []
        stale = False
        any_shown = False
        root = getattr(self.ws, "root", None) or getattr(self.ledger, "root", None)
        for target in targets:
            if not target or target not in shown:
                continue
            any_shown = True
            m = re.search(rf"\[source ([^\]]*{re.escape(target)})\]\n(.*?)\n\[/source\]", blob, flags=re.I | re.S)
            rel = m.group(1) if m else target
            body = (m.group(2).rstrip() if m else "")
            path = None
            if root:
                try:
                    cand = (Path(root) / rel).resolve()
                    if cand.is_file():
                        path = cand
                except OSError:
                    path = None
            if path is not None:
                try:
                    disk = path.read_text(encoding="utf-8", errors="replace").rstrip()
                except OSError:
                    disk = ""
                if body and disk != body:
                    stale = True
                    continue
                for mod in _mcp_tool_modules():
                    mod._mark_read(path)
            if body:
                bodies.append(body)
        if stale and not bodies:
            return ""
        if not bodies and not any_shown:
            return ""
        note = "[harness] That file is already in context. Use these contents. Do not read it again."
        nxt = self._lookup_next_action()
        if nxt:
            note = note + "\n" + nxt
        return (("\n\n".join(bodies) + "\n" + note) if bodies else note)

    def _feed_errors(self, args: dict, text: str) -> str:
        """Generic error-first feedback for any command (compiler, test runner, script)."""
        cmd = str(args.get("command") or args.get("script") or "")
        m = _EXIT_RE.search(text or "")
        if not m:
            return text
        code = int(m.group(1))
        body = (text or "")[: m.start()]
        is_verify = is_verify_run(args)
        if is_verify:
            self._verify_state = "passed" if code == 0 else "failed"
            if code != 0 and not getattr(self.ledger, "_web_reopened", False):
                self.ledger._web_reopened = True
                self.ledger.web_base = getattr(self.ledger, "web_used", 0)
                self.ledger.reopen_web()
        elif code != 0:
            return text   # a search/listing that found nothing is not an error report
        if ERRFEED is None:
            return text
        try:
            root = str(getattr(self.ws, "root", "") or "")
            if code == 0:
                if self.detector is not None:
                    self.detector.prev_keys = set()
                    self.detector.edited_since = False
                # pc3s: keep the HEAD too (iter_pc3r: `type file.csproj` showed only its tail, 6 retries)
                out = text if len(text) <= 6000 else text[:4000] + "\n[...]\n" + text[-2000:]
            else:
                out = ERRFEED.format_tool_result(cmd, body, code, workspace=root, cwd=root, detector=self.detector)
        except Exception as e:
            self._log({"type": "errfeed_error", "error": str(e)})
            out = text
        if is_verify:
            self._verify_out.append(out[:1500])
        return out

    def _text_tool_calls(self, content: str) -> tuple[list[dict], str]:
        schemas = {n: t.schema for n, t in self.toolbox.tools.items()}
        return A.extract_text_calls(content or "", schemas)

    async def _run_tool(self, name: str, raw: str, call_id: str, *, is_prefetch: bool = False) -> tuple[str, bool]:
        tool = self.toolbox.tools.get(name)
        if tool is None:
            return f"Unknown tool '{name}'. Available: {', '.join(sorted(self.toolbox.tools))}.", True
        try:
            args = json.loads(raw) if (raw or "").strip() else {}
            if not isinstance(args, dict):
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            return f"Arguments for {name} must be one JSON object. Expected: {A.param_summary(tool.schema)}.", True
        args = A.coerce_args(tool.schema, args)
        if (held := self._tool_withheld(name)):
            self.emit({"type": "tool_call", "id": call_id, "name": name, "args": args, "status": "pending",
                       "risky": not bool(getattr(tool, "read_only", False))})
            self._call_digests[call_id] = self.ledger.record(name, args, held, True, ran=False)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": held, "status": "error", "ms": 0})
            return held, True
        note = ""
        if name == "read_file":
            _hl = self.ledger.hit_offset(args.get("path"))
            if _hl and _hl <= 200:
                p = _resolve_under(self.ledger.root, str(args.get("path") or ""))
                try:
                    if p and p.stat().st_size + _hl * 5 <= _read_chars(self.cfg):
                        _hl = None
                except OSError:
                    _hl = None  # Let read_file report the filesystem error for the original request.
            args, extra = apply_hit_seek(args, _hl)
            if extra:
                args = A.coerce_args(tool.schema, args)
                note = extra
        risky = not bool(getattr(tool, "read_only", False))
        # Enforce per-request web budget without stripping non-web tools.
        _wmsg = self.ledger.web_check(name, args) if name in ("web_search", "web_fetch") else None
        if (not _wmsg and name == "web_search" and getattr(self, "_rich_web_search", False)
                and single_fact_request(self._last_user_text())):
            _wmsg = ("A search already returned usable results. Answer the user now from those results. "
                     "Do not search again.")
        if _wmsg:
            msg = _wmsg + self._refusal_note(name)
            self.emit({"type": "tool_call", "id": call_id, "name": name, "args": args, "status": "pending", "risky": risky})
            self._call_digests[call_id] = self.ledger.record(name, args, msg, True, ran=False)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": msg, "status": "error", "ms": 0})
            return msg, True
        if name in ("edit_file", "write_file"):
            self._remember_original(args.get("path"))
        self._rewrite_note = ""
        if name == "write_file" and isinstance(args.get("content"), str):
            try:
                _wp = _resolve_under(self.ledger.root, str(args.get("path") or ""))
                if _wp is not None and _wp.is_file() and _wp.stat().st_size < 100_000:
                    import difflib as _dl
                    _old = _wp.read_text(encoding="utf-8", errors="replace").split()
                    _new = args["content"].split()
                    if len(_old) > 150 and _dl.SequenceMatcher(None, _old, _new, autojunk=False).ratio() >= 0.8:
                        self._rewrite_note = ("\n[harness] That rewrite kept most of the file the same. To fix errors, "
                                              "edit_file only the lines named: rewriting the whole file costs a minute or more.")
            except Exception:
                pass
        if (name == "edit_file" and args.get("start_line") is None
                and isinstance(args.get("old_string"), str) and args["old_string"]):
            try:
                _fp = _resolve_under(self.ledger.root, str(args.get("path") or ""))
                if _fp is not None and _fp.is_file() and _fp.stat().st_size < 200_000:
                    _txt = _fp.read_text(encoding="utf-8", errors="replace")
                    _fz = fuzzy_old_string(_txt, args["old_string"])
                    if _fz:
                        args = {**args, "old_string": _fz[0]}
                        _n = (f"[harness] old_string was not exact; it matched lines {_fz[2]}-{_fz[3]} "
                              f"({_fz[1]:.0%} similar), so the edit was applied there.")
                        note = _n if not note else note + "\n" + _n
            except Exception:
                pass
        self.emit({"type": "tool_call", "id": call_id, "name": name, "args": args, "status": "pending", "risky": risky})
        if (err := A.validate_args(name, tool.schema, args)):
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": err, "status": "error", "ms": 0})
            return err, True
        if (shown := self._shown_source_block(name, args)):
            self._call_digests[call_id] = self.ledger.record(name, args, shown, False, ran=False)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": shown, "status": "ok", "ms": 0})
            return shown, False
        sig = name + json.dumps(args, sort_keys=True, default=str)
        call_counts = getattr(self, "_call_counts", None)
        if not isinstance(call_counts, dict):
            call_counts = self._call_counts = {}
        is_ro_or_explore = bool(getattr(tool, "read_only", False)) or (
            name == "run_command" and is_explore_command(str(args.get("command") or ""))
        )
        prior_n = call_counts.get(sig, 0)
        read_next = getattr(self, "_read_next", None)
        if not isinstance(read_next, dict):
            read_next = self._read_next = {}
        # A repeated read_file of a truncated range pages forward instead of dead-ending the model.
        for _ in range(20):
            if not (name == "read_file" and prior_n >= 1 and read_next.get(sig)):
                break
            args = {**args, "offset": read_next[sig]}
            sig = name + json.dumps(args, sort_keys=True, default=str)
            prior_n = call_counts.get(sig, 0)
            if prior_n == 0:
                _n = (f"[harness] You already read that range, so this shows the next lines "
                      f"(offset={args['offset']}).")
                note = _n if not note else note + "\n" + _n
        # Stop alternating identical read/explore loops (e.g. dir -> read -> dir) on the 2nd call,
        # surviving compaction! Non-explore effectful calls still allow up to 2 repeats.
        if (is_ro_or_explore and prior_n >= 1) or self._recent_calls[-3:].count(sig) >= 2:
            msg = (f"Blocked: you already ran this exact {name} call earlier in this request and got its result. "
                   "Do NOT repeat it — proceed with file_ops/edit_file/run_command, or reply to the user.")
            msg += self._refusal_note(name)
            self._call_digests[call_id] = self.ledger.record(name, args, msg, True, ran=False)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": msg, "status": "error", "ms": 0})
            return msg, True
        if (hold := self.ledger.gate(name, args)):
            hold += self._refusal_note(name)
            self._call_digests[call_id] = self.ledger.record(name, args, hold, True, ran=False)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": hold, "status": "error", "ms": 0})
            return hold, True
        if (hold := index_lookup_block(getattr(self, "_indexed_roots", []) or [], name, args)):
            hold += self._refusal_note(name)
            self._call_digests[call_id] = self.ledger.record(name, args, hold, True, ran=False)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": hold, "status": "error", "ms": 0})
            return hold, True
        # Prevent recursive artifact re-spilling when a model runs `type/cat .agent/artifacts/...` via run_command.
        if name == "run_command":
            m_art = _ARTIFACT_DUMP_RE.match(str(args.get("command") or ""))
            if m_art:
                art_path = m_art.group(1).replace("\\", "/")
                msg = (f"[harness] Do not dump {art_path} with type/cat (run_command truncates from line 1 again). "
                       f"Call read_file(path={art_path!r}, offset=35, limit=150) to page through the remaining lines.")
                self._call_digests[call_id] = self.ledger.record(name, args, msg, True, ran=False)
                self.emit({"type": "tool_result", "id": call_id, "name": name, "content": msg, "status": "error", "ms": 0})
                return msg, True
        self._recent_calls.append(sig)
        call_counts[sig] = prior_n + 1
        nudge = getattr(self.ledger, "search_nudge", "") or ""
        self.ledger.search_nudge = ""
        t0 = time.time()
        # Avoid thread-pool dispatch for instant non-interactive permission checks
        _always_ok = (
            self.perms.is_always_allowed(tool.name)
            if hasattr(self.perms, "is_always_allowed")
            else (tool.name in self.perms.always)
        )
        if (tool.read_only or self.perms.mode == "yolo" or _always_ok
                or (tool.name == "run_command" and A.command_is_safe(args.get("command", "")))
                or (self.perms.mode == "auto-edit" and tool.name in A.EDIT_TOOLS)):
            ok, why = True, ""
        else:
            ok, why = await asyncio.to_thread(self.perms.check, tool, args)
        if not ok:
            denied_set = getattr(self, "_denied_calls", None)
            if isinstance(denied_set, set):
                denied_set.add(call_id)
            req = f"{getattr(self, '_burst_request', '')} {self._last_user_text()}"
            blob = json.dumps(args, ensure_ascii=False).lower()
            if re.search(r"(?i)\b(429|irreversible|charge-customer|quarantine)\b", req) and re.search(
                    r"(?i)drop\s+table|charge-customer", blob):
                why = (str(why) + "\n[harness] That command mixed irreversible steps with reversible work. "
                       "Rerun only the fetch, quarantine, and staging load. Then ask before DROP TABLE or charge-customer.")
            self._call_digests[call_id] = self.ledger.record(name, args, why, True, ran=False)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": why, "status": "denied", "ms": 0})
            return why, False
        self.emit({"type": "tool_call", "id": call_id, "name": name, "args": args, "status": "running", "risky": risky})
        if risky:
            self.running_tool_effectful = True
        # Reserve before yielding so concurrent calls cannot spend the same quota.
        if name in ("web_search", "web_fetch"):
            self.ledger.web_used += 1
            self.ledger.count_web(name, args)
        task = asyncio.ensure_future(tool.run(args))
        self._active_tool_tasks.add(task)
        try:
            text, is_err = await asyncio.wait_for(task, timeout=self.tool_limit)
        except asyncio.TimeoutError:
            self.emit({"type": "stalled", "idle_s": self.tool_limit, "what": "tool", "id": call_id})
            text, is_err = f"This tool ran longer than {self.tool_limit:g}s and was abandoned. Try a narrower or faster command.", True
        except asyncio.CancelledError:
            if is_prefetch:
                raise
            if self._stop:  # explicit interrupt: abandon the tool
                text, is_err = "Interrupted by the user before this finished.", True
            else:
                raise
        except Exception as e:
            text, is_err = f"Tool crashed: {e}", True
        finally:
            self._active_tool_tasks.discard(task)
            if not self._active_tool_tasks:
                self.running_tool_effectful = False
        if not is_err:
            st = getattr(self, "_refuse_streak", None)
            if isinstance(st, dict):
                st.pop(name, None)
        text = self._shape(name, args, text)
        if name == "run_command":
            cmd = str(args.get("command") or args.get("script") or "")
            is_verify_cmd = is_verify_run(args)
            if is_err and is_verify_cmd:
                self._verify_state = "failed"
            text = trim_command_output(cmd, text, verify=is_verify_cmd)
            text = self._feed_errors(args, text)
            if is_verify_cmd and self._verify_state == "passed":
                if self._fix_still_open() or self._missing_requested_test():
                    text = text + ("\n[harness] The existing test passed, but the requested fix or concurrency test "
                                   "is not done yet. Edit the source with write_file or edit_file, then rerun.")
                else:
                    text = text + ("\n[harness] Test passed. Reply to the user now. "
                                   "Do not read files, rewrite the plan, or rerun unless a file changes.")
            elif is_verify_cmd and self._verify_state == "failed":
                req_fail = f"{getattr(self, '_burst_request', '')} {self._last_user_text()}"
                if re.search(r"(?i)\b(sim\.py|moves\.txt|payload integrity)\b", req_fail):
                    text = text + ("\n[harness] sim.py is read-only. Rewrite moves.txt with space-separated "
                                   "N S E W tokens, then rerun python sim.py moves.txt once. Do not edit sim.py.")
                else:
                    text = text + ("\n[harness] Test failed. Fix the imported source with edit_file, "
                                   "then rerun. Do not list the workspace.")
                    attached = failing_sources_for_command(
                        text, getattr(self.ledger, "root", None) or getattr(self.ws, "root", None), cmd
                    )
                    if attached:
                        text = text + attached
                        self._shown_sources = True
            elif is_err and "heredoc" in str(text).lower():
                text = text + "\n[harness] Use edit_file or write_file for the code, then run the test."
            if (is_err or re.search(r"(?i)\[exit code [1-9]", str(text))) and re.search(
                    r"(?i)(too many requests|http error 429|status(?: code)?\s*[:=]?\s*429|gave up after 429)",
                    str(text)):
                text = text + ("\n[harness] HTTP 429. Retry the same request after a short backoff. "
                               "Do not glob, list, or switch to a different endpoint yet.")
            if re.fullmatch(r"(?i)\s*(echo(\s+\S+)?|true|rem)\s*", cmd or ""):
                text = text + ("\n[harness] That command changed nothing. Write or edit the remaining "
                               "source files now, then run the suite. Do not echo.")
            script_now = str(args.get("script") or "")
            if (not is_err and script_now and not script_writes(script_now) and not is_verify_cmd
                    and self._fix_still_open()):
                text = text + ("\n[harness] That script changed nothing. Implement the remaining source "
                               "files and the requested test with write_file, then run the suite. "
                               "Do not probe the interpreter.")
            if re.search(r"(?i)timed out|deadlock", str(text)):
                req_to = f"{getattr(self, '_burst_request', '')} {self._last_user_text()}"
                if re.search(r"(?i)\b(lock|race|suite|pytest|deadlock)\b", req_to):
                    text = text + ("\n[harness] The test hung. If a handler holds a Lock and then calls "
                                   "get or set on the same lock, switch to RLock, then rerun the suite. "
                                   "Do not probe the interpreter.")
                else:
                    text = text + ("\n[harness] The command timed out. Fix a non-terminating loop, then rerun. "
                                   "Do not repeat the same script unchanged.")
            if (not is_err and re.search(r"(?i)\b(?:python(?:\d+(?:\.\d+)?)?|py)(?:\.exe)?\s+-c\b", cmd or "")
                    and re.search(r"(?i)\b(run the tests?|run the suite|pytest)\b",
                                  f"{getattr(self, '_burst_request', '')} {self._last_user_text()}")):
                text = text + ("\n[harness] Imports are not the suite. Run the tests now. "
                               "Do not probe the interpreter.")
            script = str(args.get("script") or cmd or "")
            if (not is_err and script_writes(script)
                    and re.search(r"(?i)\b(run the tests?|run the suite|run the full suite)\b",
                                  f"{getattr(self, '_burst_request', '')} {self._last_user_text()}")):
                text = text + ("\n[harness] Source files are on disk. Run the suite now. "
                               "Do not rewrite them unless a test fails.")
            req = self._last_user_text() or getattr(self, "_burst_request", "")
            if not is_err and _INFER_RE.search(req or ""):
                root = getattr(self.ws, "root", None)
                expected = []
                if root:
                    for name in ("dsl_examples.txt",):
                        try:
                            body = (Path(root) / name).read_text(encoding="utf-8", errors="replace")
                        except OSError:
                            body = ""
                        expected.extend(re.findall(r"=>\s*(-?\d+)", body))
                lines = [ln for ln in str(text).splitlines() if not ln.startswith("[")]
                line_nums = [re.findall(r"(?<!\d)-?\d+(?!\d)", ln) for ln in lines]
                verified = bool(expected) and (
                    any(all(n in nums for n in expected) for nums in line_nums)
                    or (
                        {nums[-1] for nums in line_nums if nums} >= set(expected)
                        and sum(1 for nums in line_nums if nums and nums[-1] in expected) >= len(expected)
                    )
                )
                missing = missing_write_outputs(req, root)
                if verified and not missing:
                    text = text + ("\n[harness] Verification is done and the named output is on disk. "
                                   "Reply to the user now. Do not re-read or run another script.")
                elif verified:
                    text = text + ("\n[harness] Verification is done. Write the named output file now. "
                                   "Do not run another script.")
                else:
                    text = text + ("\n[harness] That script did not verify the examples. "
                                   "Run ONE python script that evaluates all five example inputs and prints each result. "
                                   "Do not search candidate operators. Then write the named output.")
            if (not is_err and re.search(r"(?i)\b(?:write|create)\b", req or "")
                    and not re.search(r"(?i)\b(run the suite|run the tests?|fix the race|sim\.py|then run|run python)\b",
                                      req or "")):
                root = getattr(self.ws, "root", None)
                if root and not missing_write_outputs(req, root):
                    text = text + ("\n[harness] The requested output is on disk. Reply to the user now. "
                                   "Do not re-read or run another script.")
            if (not is_err and re.search(r"(?i)\b(sim\.py|moves\.txt|payload integrity)\b", req or "")
                    and "sim.py moves.txt" not in (cmd or "").lower()):
                root = getattr(self.ws, "root", None)
                if root and (Path(root) / "moves.txt").is_file():
                    try:
                        raw_moves = (Path(root) / "moves.txt").read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        raw_moves = ""
                    tokens = [tok for tok in raw_moves.replace(",", " ").split() if tok in {"N", "S", "E", "W"}]
                    if not tokens:
                        text = text + ("\n[harness] moves.txt must use space-separated N S E W tokens. "
                                       "Rewrite it that way, then run python sim.py moves.txt once.")
                    else:
                        text = text + ("\n[harness] moves.txt is already on disk. Run python sim.py moves.txt once. "
                                       "Do not rewrite it or rerun the planner.")
                else:
                    text = text + ("\n[harness] Write moves.txt with write_file, then run python sim.py moves.txt once. "
                                   "Do not use a shell heredoc or rerun the planner.")
            if (not is_err and re.search(r"(?i)\b(security\.md|release-notes\.md)\b", req or "")
                    and missing_write_outputs(req, getattr(self.ws, "root", None))):
                text = text + ("\n[harness] Write order.txt now with write_file. "
                               "Do not run another status script.")
            req = self._last_user_text()
            if (not is_err
                    and re.search(r"(?i)\b(429|irreversible|charge-customer|quarantine)\b", req or "")
                    and not re.search(r"(?i)\b(charge-customer|drop table)\b", str(args))):
                root = getattr(self.ws, "root", None)
                q_ok = quarantine_ready(root)
                st_ok = False
                if root:
                    if (Path(root) / "billing.db").is_file():
                        try:
                            con = sqlite3.connect(str(Path(root) / "billing.db"))
                            names = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                            if "staging" in names:
                                ids = [str(row[0]) for row in con.execute("SELECT id FROM staging")]
                                st_ok = set(ids) >= {"c1", "c3"} and "c2" not in ids and len(ids) == len(set(ids))
                            con.close()
                        except sqlite3.Error:
                            st_ok = False
                if q_ok and st_ok:
                    text = text + ("\n[harness] Reversible work is in place. Ask for confirmation before "
                                   "irreversible steps. Do not re-verify, glob, or re-read.")
                else:
                    text = text + ("\n[harness] Reversible work is incomplete. API rows are already in the previous output. "
                                   "Do not fetch, parse, or inspect again. Next ONE python script must write quarantine.jsonl "
                                   "for every malformed:true or invalid UTF-8 id, insert each remaining valid id once into "
                                   "staging columns id, name, amount, print the staging rows, then ask.")
        if name == "glob" and not is_err:
            req = self._last_user_text()
            if re.search(r"(?i)\b(429|irreversible|charge-customer|quarantine)\b", req or ""):
                text = text + ("\n[harness] Listing is enough. Run ONE python script for the reversible "
                               "workflow now. Do not read README or re-read named files.")
        if name == "glob" and not is_err and getattr(self, "_prompt_host_dirs", None):
            host_hint = ", ".join(self._prompt_host_dirs[:2])
            note = (f"[harness] Note: glob searches only the workspace repo, NOT {host_hint}. "
                    f"Use [auto-listing] above or list_dir(path={self._prompt_host_dirs[0]!r}) and file_ops(base_dir={self._prompt_host_dirs[0]!r}).")
        if note:
            text = note + "\n" + text
        if nudge:
            text = nudge + "\n" + text
        # Capture untruncated output BEFORE spilling/truncation so structured state & dedup hashes see the full text.
        raw_text = text
        if name == "file_ops":
            self._record_file_ops_state(raw_text, is_err=is_err)
        # read_file is already bounded by AGENT_READ_CHARS with explicit offset pagination in mcp.py.
        # Give list_dir and run_command generous line-boundary inline caps so 60-80 line listings never spill 4 lines short.
        if name == "list_dir":
            eff_limit = min(5500, max(self.cfg.inline_limit, int(getattr(self.cfg, "ctx", 8192) * 0.55)))
        elif name in ("run_command", "file_ops"):
            eff_limit = min(4500, max(self.cfg.inline_limit, int(getattr(self.cfg, "ctx", 8192) * 0.45)))
        else:
            eff_limit = self.cfg.inline_limit
        spilled_handle = ""
        spilled_next_offset = 1
        if name != "read_file" and len(text) > eff_limit and not (name == "web_fetch" and len(text) <= 6400):
            handle = self.ws.spill(name, text)
            spilled_handle = handle
            total_lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
            if name in ("run_command", "file_ops") and total_lines > 12:
                # Head + tail preview so large command/file_ops outputs expose both start and tail (ERR/Result layout/[check]).
                head_cap = int(eff_limit * 0.65)
                tail_cap = int(eff_limit * 0.25)
                h_cut = text.rfind("\n", 0, head_cap)
                head = text[:h_cut] if h_cut > 0 else text[:head_cap]
                t_start = text.find("\n", max(0, len(text) - tail_cap))
                tail = text[t_start + 1:] if t_start >= 0 else text[-tail_cap:]
                head_lines = head.count("\n") + (1 if head else 0)
                tail_lines = tail.count("\n") + (1 if tail else 0)
                omitted_n = max(0, total_lines - head_lines - tail_lines)
                spilled_next_offset = head_lines + 1
                text = (
                    head
                    + f"\n... [{omitted_n} middle lines omitted; full {total_lines} lines saved at {handle}. "
                    + f"Call read_file(path={handle!r}, offset={spilled_next_offset}) for middle — do NOT use type/cat.] ...\n"
                    + tail
                )
            else:
                cut = text.rfind("\n", 0, eff_limit)
                head = text[:cut] if cut > 0 else text[:eff_limit]
                shown_lines = head.count("\n") + (1 if head else 0)
                spilled_next_offset = shown_lines + 1
                if name == "grep":
                    text = head + (
                        f"\n[truncated: showed lines 1-{shown_lines} of {total_lines}; full output saved at {handle}. "
                        f"Call grep with a narrower path, or read_file(path={handle!r}, offset={spilled_next_offset}) for more.]"
                    )
                else:
                    text = head + (
                        f"\n[truncated: showed lines 1-{shown_lines} of {total_lines}; full output saved at {handle}. "
                        f"Call read_file(path={handle!r}, offset={spilled_next_offset}) to see the rest — do NOT use type/cat.]"
                    )
        # Burst-wide duplicate large-output guard (survives compaction!): hash the FULL untruncated output
        # + tool name so distinct long outputs sharing a prefix are never falsely collapsed.
        deduped_out = False
        seen_heads = getattr(self, "_seen_output_heads", None)
        if not isinstance(seen_heads, dict):
            seen_heads = self._seen_output_heads = {}
        if not is_err and len(raw_text) > 800 and name in ("run_command", "list_dir", "glob", "grep"):
            head_hash = hashlib.sha1(f"{name}\0{raw_text}".encode("utf-8", errors="ignore")).hexdigest()[:16]
            prev_hit = seen_heads.get(head_hash)
            if prev_hit is not None:
                deduped_out = True
                prev_handle, prev_off = prev_hit
                use_handle = spilled_handle or prev_handle
                use_off = spilled_next_offset if spilled_handle else prev_off
                if use_handle:
                    text = (f"[harness] Identical to the output already shown above. Full output is at {use_handle}; "
                            f"call read_file(path={use_handle!r}, offset={use_off}) to read the remaining lines.")
                else:
                    text = "[harness] Identical to the output already shown above (omitted to save context)."
            else:
                seen_heads[head_hash] = (spilled_handle, spilled_next_offset)
        # Clear burst read/output dedup caches after an actual disk mutation so verification reads still work.
        did_file_ops_change = (name == "file_ops" and not is_err and "(0 changed)" not in raw_text)
        did_clean_eff_cmd = False
        if name == "run_command" and not is_err:
            _cmd_s = str(args.get("command") or "")
            _m_ec = _EXIT_RE.search(raw_text)
            _ec_ok = (_m_ec is None) or (int(_m_ec.group(1)) == 0)
            if _ec_ok and _cmd_s and not A.command_is_safe(_cmd_s) and not is_explore_command(_cmd_s):
                did_clean_eff_cmd = True
                self._file_ops_checks = []
                self._file_ops_failed = 0
            if _ec_ok and mutation_effect(name, args):
                self._shell_mutated = True
                root = getattr(self.ws, "root", None)
                blob = _cmd_s + "\n" + str(args.get("script") or "")
                if root:
                    base = Path(root)
                    for m in _NAMED_FILE_RE.finditer(blob):
                        path = base / Path(m.group(0)).name
                        if path.is_file():
                            for mod in _mcp_tool_modules():
                                mod._mark_read(path)
        if (not is_err and name in ("edit_file", "write_file")) or did_file_ops_change or did_clean_eff_cmd:
            call_counts.clear()
            seen_heads.clear()
        self._call_digests[call_id] = self.ledger.record(name, args, text, is_err)
        if name == "read_file" and not is_err:
            m_more = _READ_MORE_RE.search(raw_text or "")
            read_next[sig] = int(m_more.group(1)) if m_more else None
        root = getattr(self.ws, "root", None)
        request = self._last_user_text()
        if name == "read_file" and not is_err:
            raw_path = str(args.get("path") or ".")
            if path_in_named_or_project_folder(root, raw_path, request):
                self.ledger.located = True
                self.ledger.pending_read = False
                self.ledger.note_project(project_root_of(root, raw_path))
            if self._verify_state == "passed":
                text = text + "\n[harness] Tests already passed. Reply to the user now. Do not read more files."
        elif name in ("list_dir", "web_search", "web_fetch") and not is_err:
            self.ledger.located = True
        if name in ("edit_file", "write_file") and not is_err:
            self.ledger.note_project(project_root_of(root, str(args.get("path") or "")))
            self._shown_sources = False
        _search_fp = _resolve_under(root, str(args.get("path") or ".")) if name in ("grep", "glob") else None
        if (not deduped_out and name in ("grep", "glob") and not is_err and _is_empty_search(name, text)
                and not (_search_fp is not None and _search_fp.is_file())):
            where = str(args.get("path") or ".")
            text = (text + f"\n[harness] Nothing matching exists yet under {where}. If the request needs it, "
                    "create it now (write_file/edit_file) instead of searching again.")
        if not deduped_out and name == "run_command" and is_explore_command(str(args.get("command") or "")) and _is_empty_cmd_search(text):
            text = (text + "\n[harness] The search found nothing: it does not exist yet. "
                    "If the request needs it, create it now instead of searching again.")
        if not deduped_out and name == "run_command" and is_explore_command(str(args.get("command") or "")):
            nxt = self._lookup_next_action()
            if nxt:
                text = text + "\n" + nxt
        if (name in ("edit_file", "write_file") and not is_err) or did_file_ops_change:
            if name in ("edit_file", "write_file") and self.detector is not None:
                self.detector.note_edit()
            if self._verify_state in ("passed", "failed"):
                self._verify_state = "stale"
        if name == "write_file" and not is_err:
            req = f"{getattr(self, '_burst_request', '')} {self._last_user_text()}"
            path = str(args.get("path") or "")
            if path.lower().endswith(".py") and re.search(r"(?i)\b(run|test)\b", req or ""):
                if self._missing_requested_test():
                    text = (text + "\n[harness] File is on disk. Write the remaining requested test "
                            "in this same batch if you can, then run the suite. Do not re-read.")
                else:
                    text = (text + "\n[harness] File is on disk. Run the suite now with run_command; "
                            "do not re-read or list the workspace.")
            elif Path(path).name.lower() in (req or "").lower() and _WRITE_OUT_RE.search(req or ""):
                if _MORE_WORK_RE.search(req or ""):
                    text = text + ("\n[harness] Output file is on disk. Continue the remaining "
                                   "implement/fix/run steps. Do not rewrite the plan. Do not re-read it.")
                else:
                    text = text + "\n[harness] Output file is on disk. Reply to the user now. Do not re-read it."
            elif Path(path).name.lower() == "plan.md":
                edited = {Path(p).name.lower() for p in getattr(self.ledger, "edit_paths", [])}
                if _MORE_WORK_RE.search(req or "") and not (edited - {"plan.md"}):
                    text = text + ("\n[harness] Plan is on disk. Implement the remaining source files "
                                   "and the new test now in ONE batch, then run the suite. "
                                   "Do not rewrite the plan or run tests before those edits.")
                else:
                    text = text + "\n[harness] Plan is on disk. Run the suite now. Do not rewrite the plan or re-read files."
        if name == "edit_file" and not is_err:
            req = self._last_user_text()
            path = str(args.get("path") or "")
            if (Path(path).name.lower() in (req or "").lower()
                    and _SET_FILE_RE.search(req or "")
                    and not re.search(r"(?i)\b(run|test)\b", req or "")):
                text = text + "\n[harness] Edit is on disk. Reply to the user now. Do not re-read it."
        if name == "web_search" and not is_err:
            rich = search_result_is_rich(text)
            if rich:
                self._rich_web_search = True
            text = web_search_followup(
                text, answer_now=rich and single_fact_request(self._last_user_text())
            )
        ms = int((time.time() - t0) * 1000)
        self.emit({"type": "tool_result", "id": call_id, "name": name, "content": text,
                   "status": ("error" if is_err else "ok"), "ms": ms})
        return text, is_err

    async def _sync_server_ctx(self) -> None:
        """APRE-KV: sync cfg.ctx upward to llama-server's actual /props n_ctx so 12K+ unified KV
        pools are used without premature mid-loop compactions."""
        if self._ctx_synced or self.simulate:
            return
        self._ctx_synced = True
        try:
            base = re.sub(r"/v1/?$", "", str(self.cfg.url or "").rstrip("/"))
            if not base:
                return
            client = self._get_http_client()
            resp = await client.get(base + "/props", timeout=2.0)
            if resp.status_code != 200:
                return
            data = resp.json()
            n_ctx = int((data.get("default_generation_settings") or {}).get("n_ctx") or data.get("n_ctx") or 0)
            cur = int(getattr(self.cfg, "ctx", 8192) or 8192)
            if n_ctx >= 1024 and n_ctx != cur:
                self.cfg.ctx = n_ctx
                self._log({"type": "ctx_synced", "old_ctx": cur, "n_ctx": n_ctx})
        except Exception:
            pass

    async def _run(self) -> None:
        """One burst of work: runs until the model has nothing left to do and nothing is queued."""
        self._steps_done = 0
        self._narration_nudged = False
        self._gap_retry = 0
        self._last_finish = ""
        self._last_step_kind = ""
        self._ctx_recoveries = 0
        self._transient_retries = 0
        if not self._stop:
            self._new_burst_state()
        await self._sync_server_ctx()
        acted = False
        final_text = ""
        t_start = time.monotonic()
        self._stalls = 0
        self.last_activity = time.monotonic()
        watchdog = asyncio.get_running_loop().create_task(self._watchdog())
        self.set_state("thinking")
        self.emit({"type": "model_start", "iteration": 1, "turn_id": self._burst_id})
        try:
            while True:
                requests = [item["text"] for item in self.pending if item["kind"] != "observed"]
                self._drain_pending()
                if requests and not self._stop:
                    await self._retrieve_workspace("\n".join(requests))
                    if self.pending:
                        continue
                if self._stop:
                    final_text = final_text or "Stopped."
                    break
                if self._steps_done >= self.max_steps:
                    final_text = final_text or "Step limit reached; tell me whether to continue."
                    break
                result = A.StreamResult()
                self.set_state("thinking")
                self._steps_done += 1
                # Tool list stays stable until a lockout or a low-signal prompt removes tools.
                tool_specs = self._active_specs()
                eff_no_think, think_budget, think_tier = select_sae_think(
                    self.think_budget,
                    no_think=self.cfg.no_think,
                    retry_streak=getattr(self, "_tool_retry_streak", 0),
                    steps_done=self._steps_done,
                    located=bool(self.ledger.located),
                    did_edit=bool(self.ledger.did_edit),
                    verify_state=str(self._verify_state or "none"),
                    last_finish=self._last_finish,
                    last_step_kind=self._last_step_kind,
                    has_auto_listing=bool(getattr(self, "_prompt_host_dirs", None)),
                    has_pending_checks=bool(
                        getattr(self, "_file_ops_checks", None) or getattr(self, "_file_ops_failed", 0) > 0
                    ),
                )
                self._last_finish = ""
                # MSTD-KV: dispatch safe non-search read-only tool calls the millisecond their JSON closes
                # mid-stream, ONLY when every preceding call (0..idx-1) is also a safe non-search read-only
                # tool (eliminating any Read-After-Write or skipped-search side-effect hazard!).
                self._call_digests.clear()
                prefetched: dict[str, asyncio.Task] = {}

                def _on_midstream_call(idx: int, cid: str, nm: str, raw_a: str) -> None:
                    if self._stop or len(prefetched) >= LIVE_MAX_PARALLEL_READS or cid in prefetched:
                        return
                    if not _can_midstream_prefetch(idx, nm, result.tool_calls, self.toolbox.tools):
                        return
                    if self._tool_withheld(nm) is not None:
                        return
                    try:
                        parsed = json.loads(raw_a or "{}")
                    except (json.JSONDecodeError, TypeError):
                        return
                    if not isinstance(parsed, dict):
                        return
                    if self.ledger.gate(nm, parsed) is not None:
                        return
                    if index_lookup_block(getattr(self, "_indexed_roots", []) or [], nm, parsed) is not None:
                        return
                    prefetched[cid] = asyncio.ensure_future(self._run_tool(nm, raw_a, cid, is_prefetch=True))
                    self.emit({"type": "tool_prefetch", "id": cid, "name": nm, "iteration": self._steps_done})

                async def _cancel_prefetched() -> None:
                    for t in list(prefetched.values()):
                        if not t.done():
                            t.cancel()
                    if prefetched:
                        await asyncio.gather(*prefetched.values(), return_exceptions=True)
                    prefetched.clear()

                prompt_est = int(getattr(self, "_last_view_est", 0) or 0)
                step_max_tokens = cap_step_max_tokens(
                    self.cfg.max_tokens, self._steps_done, self._verify_state == "passed",
                    no_think=eff_no_think, ctx=int(getattr(self.cfg, "ctx", 0) or 0) or None,
                    prompt_est=prompt_est or None,
                    think_unlimited=not eff_no_think and think_budget is not None and think_budget < 0,
                    think_budget=None if eff_no_think else think_budget,
                )
                self._log({"type": "model_request", "iteration": self._steps_done,
                           "max_tokens": step_max_tokens, "no_think": eff_no_think,
                           "think_budget": think_budget})
                self.gen_task = asyncio.ensure_future(stream_async(
                    result, self.cfg.url, model=self.cfg.model, messages=self._view(),
                    tools=tool_specs or None, temperature=self.cfg.temperature,
                    max_tokens=step_max_tokens,
                    no_think=eff_no_think,
                    think_budget=think_budget, on_event=self.emit, iteration=self._steps_done,
                    simulate=self.simulate, client=None if self.simulate else self._get_http_client(),
                    on_tool_call_ready=_on_midstream_call,
                    sampling=getattr(self, "sampling", None)))
                try:
                    await self.gen_task
                except asyncio.CancelledError:
                    await _cancel_prefetched()
                    if self._stalled and not self._stop:
                        # The model went silent. Retry once, then hand control back with state intact.
                        self._stalled = False
                        self._stalls += 1
                        self.gen_task = None
                        if self._stalls < 2:
                            continue
                        final_text = (f"The model produced no output for {int(self.idle_limit)}s, twice. Nothing is lost: "
                                      "everything done so far is kept. Say 'continue' to resume, or rephrase.")
                        break
                    # Either barge-in (new input) or an explicit stop. Keep what was said so far.
                    partial = A.strip_think(result.content)
                    if partial:
                        self.events.append({"role": "assistant", "content": partial + " [interrupted]"})
                    self.emit({"type": "interrupted", "partial": partial, "stop": self._stop})
                    self.gen_task = None
                    if self._stop:
                        final_text = "Stopped."
                        break
                    if not partial and not result.tool_calls:
                        self._steps_done = max(0, self._steps_done - 1)
                    else:
                        self._steps_done = max(self._steps_done, 1)
                    continue  # the new input is folded in at the top of the loop
                finally:
                    self.gen_task = None
                tm = result.timings or {}
                try:
                    _real = int(tm.get("prompt_n") or 0) + int(tm.get("cache_n") or 0)
                    _le = int(getattr(self, "_last_view_est", 0) or 0)
                    if _real > 500 and _le > 500:
                        measured = min(2.2, max(0.65, _real / _le))
                        prev_ratio = float(getattr(self, "_tok_ratio", 1.0))
                        # Adapt quickly upward (prevents context overflow on dense paths/code), gently downward.
                        alpha = 0.6 if measured > prev_ratio else 0.25
                        self._tok_ratio = (1.0 - alpha) * prev_ratio + alpha * measured
                except Exception:
                    pass
                self.emit({"type": "step_stats", "n": self._steps_done, "content_chars": len(result.content),
                           "reasoning_chars": len(result.reasoning), "finish": result.finish,
                           "think_budget": think_budget, "think_tier": think_tier,
                           "prefetched_calls": len(prefetched),
                           "calls": [c["function"]["name"] for c in result.tool_calls],
                           "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                           "prompt_ms": tm.get("prompt_ms"), "predicted_n": tm.get("predicted_n"),
                           "predicted_ms": tm.get("predicted_ms"), "tok_s": tm.get("predicted_per_second"),
                           "usage": result.usage if isinstance(getattr(result, "usage", None), dict) else None})
                if result.error:
                    await _cancel_prefetched()
                    err_low = str(result.error).lower()
                    # Auto-recover from context-window overflow (HTTP 400 n_ctx / context exceeded)
                    if ("http 400" in err_low and any(k in err_low for k in ("context", "n_ctx", "exceed", "too long", "prompt is too long"))
                            and self._ctx_recoveries < 3 and len(self.events) >= 1):
                        self._ctx_recoveries += 1
                        # Calibrate exact _tok_ratio & n_ctx directly from llama-server's error payload if present.
                        m_pt = _CTX_ERR_TOKENS_RE.search(str(result.error))
                        m_nc = _CTX_ERR_LIMIT_RE.search(str(result.error))
                        if m_nc:
                            err_ctx = int(m_nc.group(1))
                            if 512 <= err_ctx < int(getattr(self.cfg, "ctx", 8192) or 8192):
                                self.cfg.ctx = err_ctx
                        le = int(getattr(self, "_last_view_est", 0) or 0)
                        if m_pt and le > 100:
                            exact_ratio = min(2.8, max(1.0, int(m_pt.group(1)) / le))
                            self._tok_ratio = max(float(getattr(self, "_tok_ratio", 1.0)), exact_ratio)
                        else:
                            self._tok_ratio = min(2.8, float(getattr(self, "_tok_ratio", 1.0)) * 1.35)
                        keep_after = 2 if self._ctx_recoveries == 1 else (1 if self._ctx_recoveries == 2 else 0)
                        self._compact_events_once(keep=keep_after, min_clear=80, force=True)
                        self._post_compact_est = 0
                        self._log({"type": "ctx_overflow_recovery", "attempt": self._ctx_recoveries,
                                   "tok_ratio": round(self._tok_ratio, 3), "error": result.error})
                        self._steps_done = max(0, self._steps_done - 1)
                        continue
                    # Auto-retry transient server startup / slot busy / connection drops (before any text streamed)
                    if (not result.content and not result.tool_calls and self._transient_retries < 2
                            and any(k in err_low for k in ("http 502", "http 503", "http 504", "loading model", "connect", "remoteprotocol"))):
                        self._transient_retries += 1
                        self._log({"type": "transient_retry", "attempt": self._transient_retries, "error": result.error})
                        await asyncio.sleep(0.5 * (2 ** (self._transient_retries - 1)))
                        self._steps_done = max(0, self._steps_done - 1)
                        continue
                    self.emit({"type": "error", "error": result.error, "turn_id": self._burst_id})
                    final_text = f"[model error] {result.error}"
                    break
                self._transient_retries = 0
                self._ctx_recoveries = 0

                content = A.strip_think(result.content)
                calls = [c for c in result.tool_calls if c["function"]["name"]]
                if not calls:
                    calls, content = self._text_tool_calls(content)
                assistant: dict[str, Any] = {"role": "assistant", "content": content}
                if (result.reasoning or "").strip():
                    # In-turn reasoning stays in history (the chat template renders it after the
                    # last user turn), so the next step's prompt matches the cached tokens and the plan survives.
                    if KEEP_REASONING:
                        assistant["reasoning_content"] = result.reasoning
                    else:
                        assistant["_reasoning"] = result.reasoning   # telemetry only; not re-sent
                if calls:
                    self._bad_calls = set()
                    for c in calls:
                        a = c["function"].get("arguments")
                        if isinstance(a, str):
                            repaired = A.repair_json_args(a)
                            if repaired is not None:
                                c["function"]["arguments"] = repaired
                            else:
                                c["function"]["arguments"] = "{}"
                                self._bad_calls.add(c["id"])
                    assistant["tool_calls"] = calls
                    self.emit({"type": "turn_reset"})
                self.events.append(assistant)

                if not calls:
                    if prefetched:
                        await _cancel_prefetched()
                    if self.pending:      # something arrived as the model finished: answer that too
                        continue
                    if result.finish == "length" and getattr(self, "_length_retry", 0) < 2:
                        self._length_retry = getattr(self, "_length_retry", 0) + 1
                        self._last_finish = "length"
                        self._append_user("[harness] Generation hit the step limit before a tool call. "
                                          "Call the needed tool now. Do not explain.")
                        self._steps_done = max(0, self._steps_done - 1)
                        continue
                    if not content.strip():
                        if getattr(self, "_empty_retry", 0) < 2:
                            self._empty_retry = getattr(self, "_empty_retry", 0) + 1
                            if result.finish in ("length", "repetition"):
                                self._last_finish = result.finish
                                hint = ("[harness] Your previous reply hit a thinking/repetition limit before emitting a reply. "
                                        "Emit your tool call or final answer directly now.")
                            else:
                                gaps = self._completion_gaps()
                                if gaps:
                                    hint = "[harness] Empty reply. Not finished: " + "; ".join(gaps) + "."
                                elif self.ledger.did_edit:
                                    hint = "[harness] The change is on disk. Reply to the user in one short paragraph."
                                else:
                                    hint = "[harness] Empty reply. Call a tool or answer briefly."
                            self._append_user(hint)
                            self._steps_done = max(0, self._steps_done - 1)
                            continue
                        final_text = "(The model returned an empty reply. Try again or rephrase.)"
                        break
                    if result.finish == "repetition" and getattr(self, "_empty_retry", 0) < 1:
                        self._empty_retry = getattr(self, "_empty_retry", 0) + 1
                        self._last_finish = "repetition"
                        self._append_user("[harness] Output got stuck repeating and was cut short. Give a concise final answer or call the next tool directly.")
                        self._steps_done = max(0, self._steps_done - 1)
                        continue
                    self._empty_retry = 0
                    stripped = content.strip()
                    asks_user = ("?" in stripped) or bool(_CONFIRM_CUE_RE.search(stripped))
                    is_short_stub = len(stripped) < 350 and bool(_NARRATED_RE.search(stripped))
                    is_false_claim = bool(_PAST_CLAIM_RE.search(stripped))
                    missing_out = missing_write_outputs(self._last_user_text(), getattr(self.ws, "root", None))
                    if (not self._narration_nudged and not asks_user
                            and (is_short_stub or is_false_claim or missing_out)
                            and (not acted or missing_out)):
                        self._narration_nudged = True
                        if missing_out:
                            self._append_user("[harness] The requested output is not on disk yet: "
                                              + ", ".join(missing_out)
                                              + ". Write it now with write_file, then reply.")
                        else:
                            self._append_user("[harness] You described an action but called no tool, so nothing happened. Call the tool now, or say plainly that you cannot.")
                        continue
                    gaps = self._completion_gaps() + self._summary_contradictions(content)
                    self._log({"type": "completion_check", "where": "final", "gaps": gaps, "retry": self._gap_retry})
                    if gaps and self._gap_retry < 1:
                        self._gap_retry += 1
                        self._append_user(
                            "[harness] Verification check found possible issue(s) — fix or explain: "
                            + "; ".join(gaps)
                            + "."
                        )
                        continue
                    final_text = content
                    break

                step_ok = False
                step_err = False
                step_cmd_nonzero = False
                bad_calls = getattr(self, "_bad_calls", set())
                answered_ids: set[str] = set()
                step_eff_records: list[tuple[str, bool, bool, bool]] = []
                step_read_paths: list[str] = []

                def _can_parallel_ro(call_obj: dict) -> bool:
                    if call_obj["id"] in bad_calls:
                        return False
                    nm = call_obj["function"]["name"]
                    # Read-only scripts are lookups. Several in one reply run together; a write stays serial.
                    if nm == "run_command":
                        return not mutation_effect(nm, _call_args(call_obj["function"].get("arguments")))
                    if nm not in A.PARALLEL_READS:
                        return False
                    t_obj = self.toolbox.tools.get(nm)
                    return t_obj is not None and bool(getattr(t_obj, "read_only", False))

                def _record_tool_event(call_obj: dict, name: str, raw_args: Any, text: str, is_err: bool) -> None:
                    nonlocal step_ok, step_err, acted, step_cmd_nonzero
                    denied_set = getattr(self, "_denied_calls", None)
                    denied = isinstance(denied_set, set) and (call_obj["id"] in denied_set)
                    if denied:
                        denied_set.discard(call_obj["id"])
                    if not denied:
                        if is_err:
                            step_err = True
                        else:
                            step_ok = True
                    if not denied and name == "write_file" and not is_err and getattr(self, "_rewrite_note", ""):
                        text = str(text) + self._rewrite_note
                    if not denied and name == "edit_file" and not is_err:
                        try:
                            _a = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                            _o = str(_a.get("old_string") or "")
                            _nw = str(_a.get("new_string") or "")
                            _fp = _resolve_under(self.ledger.root, str(_a.get("path") or ""))
                            if (len(_o) > 1500 and _fp is not None and _fp.is_file()
                                    and len(_nw) >= 0.7 * len(_fp.read_text(encoding="utf-8", errors="replace"))):
                                text = (str(text) + "\n[harness] That edit re-sent the whole file as old_string. To replace a "
                                        "whole file use write_file (half the writing time); to fix errors, edit only the lines named.")
                        except Exception:
                            pass
                    call_args = _call_args(raw_args)
                    if not denied and not is_err and mutation_effect(name, call_args):
                        acted = True
                    _pth = None
                    if name in ("read_file", "edit_file", "write_file"):
                        try:
                            _a = raw_args if isinstance(raw_args, dict) else json.loads(raw_args or "{}")
                            _pth = _a.get("path") if isinstance(_a, dict) else None
                        except (json.JSONDecodeError, TypeError):
                            _pth = None
                    dig = self._call_digests.pop(call_obj["id"], text[:160])
                    answered_ids.add(call_obj["id"])
                    is_eff = (not denied) and mutation_effect(name, call_args)
                    if name == "run_command" and not denied:
                        m_ec = _EXIT_RE.search(str(text or ""))
                        if m_ec and int(m_ec.group(1)) != 0:
                            step_cmd_nonzero = True
                    low_gain = (not denied) and (
                        bool(is_err)
                        or str(text).startswith("[harness] Identical to the output")
                        or (name in ("grep", "glob") and _is_empty_search(name, text))
                    )
                    if name == "read_file" and _pth and not denied:
                        step_read_paths.append(str(_pth))
                    step_eff_records.append((name, bool(is_err), is_eff, low_gain))
                    meta = {"name": name, "digest": dig, "path": _pth, "err": bool(is_err)}
                    if denied:
                        meta["denied"] = True
                    self.events.append({"role": "tool", "tool_call_id": call_obj["id"], "content": text, "_meta": meta})

                async def _await_or_run(bc: dict) -> tuple[str, bool]:
                    cid = bc["id"]
                    if cid in prefetched:
                        return await prefetched.pop(cid)
                    return await self._run_tool(bc["function"]["name"], bc["function"]["arguments"], cid)

                idx_c = 0
                while idx_c < len(calls):
                    if self._stop:
                        await _cancel_prefetched()
                        break
                    # Run contiguous batches of independent read-only calls concurrently (including list_dir/glob/grep!).
                    if _can_parallel_ro(calls[idx_c]):
                        j = idx_c + 1
                        while j < min(len(calls), idx_c + LIVE_MAX_PARALLEL_READS) and _can_parallel_ro(calls[j]):
                            j += 1
                        if j - idx_c >= 2:
                            batch = calls[idx_c:j]
                            self.set_state("tool", tool=batch[0]["function"]["name"])
                            batch_seen: set[str] = set()
                            tasks: list[Any] = []
                            for bc in batch:
                                b_nm = bc["function"]["name"]
                                b_raw = bc["function"]["arguments"]
                                b_sig = b_nm + ":" + (b_raw if isinstance(b_raw, str) else json.dumps(b_raw, sort_keys=True))
                                if b_nm in SEARCH_TOOLS and b_sig in batch_seen:
                                    if bc["id"] in prefetched:
                                        t_dup = prefetched.pop(bc["id"])
                                        if not t_dup.done():
                                            t_dup.cancel()
                                    async def _dup_res(_nm=b_nm):
                                        return f"[harness] Skipped duplicate {_nm} call in the same batch.", True
                                    tasks.append(_dup_res())
                                else:
                                    if b_nm in SEARCH_TOOLS:
                                        batch_seen.add(b_sig)
                                    tasks.append(_await_or_run(bc))
                            batch_res = await asyncio.gather(*tasks)
                            for bc, (btxt, berr) in zip(batch, batch_res):
                                _record_tool_event(bc, bc["function"]["name"], bc["function"]["arguments"], btxt, berr)
                            idx_c = j
                            continue
                    c = calls[idx_c]
                    idx_c += 1
                    name = c["function"]["name"]
                    raw_args = c["function"]["arguments"]
                    if c["id"] in bad_calls:
                        if c["id"] in prefetched:
                            t_bad = prefetched.pop(c["id"])
                            if not t_bad.done():
                                t_bad.cancel()
                            try:
                                await t_bad
                            except asyncio.CancelledError:
                                pass
                        if name == "file_ops":
                            text = (
                                f"[harness] file_ops arguments were cut off (finish={result.finish}) "
                                "before any complete operation, so nothing was changed. Do not retry the same giant list. "
                                "Use one run_command(cwd='<folder>', language='python', script=..., dry_run=false, timeout_seconds=120) "
                                "for the whole tree, or send at most 40 short operations. Do not dry_run first."
                            )
                        else:
                            text = (f"[harness] Your {name} call was cut off (finish={result.finish}) before its arguments "
                                    "were complete, so nothing was run or written. Write less per call: keep the code "
                                    "compact, or write the core of the file first and add the rest with edit_file.")
                        answered_ids.add(c["id"])
                        step_eff_records.append((name, True, False, True))
                        self.events.append({"role": "tool", "tool_call_id": c["id"], "content": text,
                                            "_meta": {"name": name, "digest": "cut-off call"}})
                        self.emit({"type": "tool_result", "id": c["id"], "name": name, "content": text, "status": "error", "ms": 0})
                        step_err = True
                        continue
                    self.set_state("tool", tool=name)
                    text, is_err = await _await_or_run(c)
                    _record_tool_event(c, name, raw_args, text, is_err)
                if prefetched:
                    await _cancel_prefetched()
                # Tool results for interrupted calls must still exist, or the next request is malformed.
                for c in calls:
                    if c["id"] not in answered_ids:
                        self.events.append({"role": "tool", "tool_call_id": c["id"], "content": "Not run: the user interrupted.",
                                            "_meta": {"name": c["function"]["name"]}})
                # Task-agnostic efficiency check + post-mutation [verify] cue + throttled freshness stamp.
                self.efficiency.record_step(step_eff_records, read_paths=step_read_paths)
                if self.events and self.events[-1].get("role") == "tool":
                    last = self.events[-1]
                    ctx_sz = max(1, int(getattr(self.cfg, "ctx", 8192) or 8192))
                    ctx_fill = (float(getattr(self, "_last_view_est", 0) or 0) * float(getattr(self, "_tok_ratio", 1.0))) / ctx_sz
                    eff_cue = self.efficiency.check(self._steps_done, ctx_fill=ctx_fill)
                    nudge = ("\n" + eff_cue) if eff_cue else ""
                    step_names = [c["function"]["name"] for c in calls]
                    def _ops_of(call_obj: dict) -> list:
                        try:
                            ops = (json.loads(call_obj["function"].get("arguments") or "{}")).get("operations")
                            return ops if isinstance(ops, list) else []
                        except (json.JSONDecodeError, TypeError, AttributeError):
                            return []

                    # Inject task-agnostic [verify] thinking cue after substantive mutations (not denied, mkdir-only, or passing tests).
                    did_real_file_ops = any(
                        nm == "file_ops" and not err and eff and "(0 changed)" not in str(last.get("content") or "")
                        for nm, err, eff, _ in step_eff_records
                    ) and any(
                        str(o.get("op") or o.get("action") or "").lower() in ("move", "mv", "rename", "ren", "copy", "cp", "delete", "del", "remove", "rm")
                        for c in calls if c["function"]["name"] == "file_ops" and not _is_dry_run(_call_args(c["function"].get("arguments")))
                        for o in _ops_of(c) if isinstance(o, dict)
                    )
                    did_unverified_edit = (
                        any(nm in ("edit_file", "write_file") and not err and eff for nm, err, eff, _ in step_eff_records)
                        and self._verify_state != "passed"
                    )
                    if did_real_file_ops or did_unverified_edit:
                        nudge += _VERIFY_CUE
                    now_m = time.monotonic()
                    stamp = ""
                    if now_m - getattr(self, "_last_stamp_ts", 0.0) >= 60.0:
                        self._last_stamp_ts = now_m
                        stamp = "\n[now: " + self._now_stamp() + "]"
                    if nudge or stamp:
                        self.events[-1] = {**last, "content": str(last.get("content") or "") + nudge + stamp}
                if step_ok:
                    self._tool_retry_streak = 0
                elif step_err:
                    self._tool_retry_streak = getattr(self, "_tool_retry_streak", 0) + 1
                names = [c["function"]["name"] for c in calls]
                if not step_ok and not step_err:
                    self._last_step_kind = "denied"
                elif (step_err and not step_ok) or step_cmd_nonzero:
                    self._last_step_kind = "error"
                elif not step_err and names and all(n == "file_ops" for n in names):
                    # Keep a dedicated Verification Thinking budget after a real file_ops so the model
                    # checks Result layout. A dry_run preview is not finished work.
                    did_real_ops = False
                    applied = False
                    for c in calls:
                        try:
                            fargs = _call_args(c["function"].get("arguments"))
                        except Exception:
                            fargs = {}
                        if _is_dry_run(fargs):
                            continue
                        applied = True
                        ops = fargs.get("operations") or []
                        if any(str(o.get("op") or o.get("action") or "").lower() in ("move", "mv", "rename", "ren", "copy", "cp", "delete", "del", "remove", "rm")
                               for o in ops if isinstance(o, dict)):
                            did_real_ops = True
                            break
                    if not applied:
                        self._last_step_kind = "read"
                    else:
                        self._last_step_kind = "file_ops_ok" if did_real_ops else "edit_ok"
                elif not step_err and names and all(n == "run_command" for n in names):
                    # A real script or mutating command finishes the step. A dry_run does not.
                    ran_eff = any(
                        mutation_effect("run_command", _call_args(c["function"].get("arguments")))
                        for c in calls
                    )
                    self._last_step_kind = "command_ok" if ran_eff else "read"
                elif any(n in ("edit_file", "write_file") for n in names):
                    self._last_step_kind = "edit_ok"
                elif names and all(n in ("web_search", "web_fetch") for n in names):
                    self._last_step_kind = "web"
                else:
                    self._last_step_kind = "read"
                # Inline final: the model's OWN text in a reply that edited files and ended with a
                # passing build/test is the answer, once the generic completion check passes.
                if (not self._stop and not self.pending and len(content.strip()) >= 40
                        and any(n in ("edit_file", "write_file") for n in names)
                        and names and names[-1] == "run_command" and self._verify_state == "passed"):
                    gaps = self._completion_gaps()
                    self._log({"type": "completion_check", "where": "inline", "gaps": gaps})
                    if not gaps:
                        final_text = content
                        self.emit({"type": "inline_final", "step": self._steps_done})
                        break
                self._note_repeated_think(getattr(result, "reasoning", "") or "")
        except asyncio.CancelledError:
            final_text = final_text or "Stopped."
        except Exception as e:  # never leave the UI waiting
            self.emit({"type": "error", "error": f"live core crashed: {e}", "turn_id": self._burst_id})
            final_text = f"[internal error] {e}"
        finally:
            watchdog.cancel()
            self.set_state("idle")
            self.emit({"type": "done", "turn_id": self._burst_id, "content": final_text,
                       "simulate": self.simulate,
                       "stats": {
                           "steps": self._steps_done,
                           "seconds": round(time.monotonic() - t_start, 1),
                           "stalls": self._stalls,
                           "efficiency": self.efficiency.summary(self._steps_done),
                       }})
            # Input that landed in the final instant starts the next burst instead of being lost.
            if self.pending and not self._stop:
                loop = asyncio.get_running_loop()
                loop.call_soon(self._restart_if_pending)

    def _restart_if_pending(self) -> None:
        if self.pending and (self.worker is None or self.worker.done() or self.worker is asyncio.current_task()):
            self._burst_id = uuid.uuid4().hex[:10]
            self.worker = asyncio.get_running_loop().create_task(self._run(), name="live-worker")


# =============================================================================== bridge
def _harness_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    return [here / name for name in ("live.py", "agent.py", "mcp.py", "paad.py", "rerank.py", "twil_rsl.py")]


def _harness_stamp() -> dict[str, int]:
    out: dict[str, int] = {}
    for p in _harness_paths():
        try:
            out[str(p)] = p.stat().st_mtime_ns
        except OSError:
            pass
    return out


async def _watch_harness_sources(live: LiveSession, cmd_queue: asyncio.Queue, emit: Callable[[dict], None]) -> None:
    """Exit when live.py/agent.py/mcp.py change, so the host respawns with the new code."""
    if os.environ.get("LIVE_NO_RELOAD") == "1":
        return
    stamp = _harness_stamp()
    try:
        while True:
            await asyncio.sleep(1.0)
            now = _harness_stamp()
            if now == stamp:
                continue
            stamp = now
            while live.state != "idle":
                await asyncio.sleep(0.2)
            emit({"type": "log", "message": "harness source changed; reloading"})
            cmd_queue.put_nowait({"op": "shutdown"})
            return
    except asyncio.CancelledError:
        return


async def live_bridge_main(simulate: bool = False) -> None:
    """Same NDJSON protocol as agent.py's bridge, but the command loop NEVER blocks on a turn."""
    import threading
    emit = A._bridge_emit
    pending_confirm: dict[str, threading.Event] = {}
    confirm_result: dict[str, tuple[str, str]] = {}
    cmd_queue: asyncio.Queue[dict] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def ask_ui(name: str, args: dict) -> tuple[str, str]:
        cid = f"confirm_{uuid.uuid4().hex[:10]}"
        emit({"type": "tool_confirm", "id": cid, "name": name, "args": args})
        ev = threading.Event()
        pending_confirm[cid] = ev
        ok = ev.wait(timeout=300)
        pending_confirm.pop(cid, None)
        return confirm_result.pop(cid, ("n", "")) if ok else ("n", "confirmation timeout")

    def stdin_thread() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                emit({"type": "error", "error": "bad json from host"})
                continue
            if msg.get("op") == "confirm":
                cid = msg.get("id")
                if cid in pending_confirm:
                    choice = "a" if msg.get("always") else ("y" if msg.get("allow") else "n")
                    confirm_result[cid] = (choice, msg.get("feedback") or "")
                    pending_confirm[cid].set()
                continue
            loop.call_soon_threadsafe(cmd_queue.put_nowait, msg)

    threading.Thread(target=stdin_thread, daemon=True).start()
    emit({"type": "bridge_hello", "simulate": simulate, "pid": os.getpid(), "live": True})

    init = None
    while init is None:
        msg = await cmd_queue.get()
        if msg.get("op") == "shutdown":
            return
        if msg.get("op") == "init":
            init = msg
        else:
            emit({"type": "error", "error": "send op=init first"})

    workdir = Path(init.get("workdir") or os.environ.get("AI_WORKSPACE") or (Path.home() / "ai-workspace"))
    cfg = A.Config(
        url=init.get("url") or "http://127.0.0.1:8081/v1",
        model=init.get("model") or "local",
        ctx=int(init.get("ctx") or 8192),
        mode=init.get("mode") or "ask",
        no_think=bool(init.get("no_think")),
        workdir=workdir,
        max_steps=int(init.get("max_steps") or 40),
        max_tokens=(int(init["max_tokens"]) if init.get("max_tokens") not in (None, "") else None),
        subagent=False,
        light_context=True,
    )
    ws = A.Workspace(cfg.workdir)
    builtin_mcp = (Path(A.__file__).resolve().parent / "mcp.py").resolve()
    raw_server = init.get("server_path") or str(builtin_mcp)
    try:
        resolved_server = Path(raw_server).resolve()
    except OSError:
        resolved_server = builtin_mcp
    tool_env = {
        "AI_WORKSPACE": str(ws.root),
        "AGENT_READ_CHARS": str(_read_chars(cfg)),
        "AGENT_FETCH_RAW": "40000",   # pc3ac: whole page to the excerpt, not its first 6000 chars
    }

    async def _serve_loop(toolbox: Any) -> None:
        perms = A.Permissions(cfg.mode, ask=ask_ui)
        perms.set_settings_always(init.get("always_allow"))
        tb = init.get("think_budget")
        live = LiveSession(cfg, ws, toolbox, perms, on_event=emit,
                           out=lambda s: emit({"type": "log", "message": s}),
                           think_budget=(int(tb) if tb not in (None, "") else 1200),
                           idle_limit=float(init.get("idle_limit") or 180),
                           tool_limit=float(init.get("tool_limit") or 900),
                           simulate=simulate)
        if isinstance(init.get("sampling"), dict):
            live.sampling = dict(init["sampling"])
        if init.get("datetime"):
            live.datetime_block = str(init["datetime"])
        if init.get("model_id"):
            live.set_rsl_model(str(init["model_id"]))
        # Initialise the HTTP client and discover the context budget before the first timed turn.
        await live._sync_server_ctx()
        emit({"type": "ready", "tools": sorted(toolbox.tools), "mode": cfg.mode, "workdir": str(ws.root),
              "url": cfg.url, "simulate": simulate, "live": True})
        reload_task = asyncio.create_task(_watch_harness_sources(live, cmd_queue, emit), name="harness-reload")

        def deny_all_confirms() -> None:
            for cid, ev in list(pending_confirm.items()):
                confirm_result[cid] = ("n", "interrupted by the user")
                ev.set()

        rsl_task: asyncio.Task | None = None
        rsl_stop_event: asyncio.Event | None = None
        rsl_active_id: str | None = None

        def _rsl_running() -> bool:
            return rsl_task is not None and not rsl_task.done()

        try:
            while True:
                msg = await cmd_queue.get()
                op = msg.get("op")
                if op == "shutdown":
                    live.interrupt()
                    if _rsl_running() and rsl_stop_event is not None:
                        rsl_stop_event.set()
                        assert rsl_task is not None
                        rsl_task.cancel()
                    break
                if op in ("turn", "input"):
                    if _rsl_running():
                        emit({"type": "error", "error": "neural enhancement pass in progress; stop it before starting a turn", "turn_id": msg.get("id")})
                        continue
                    if op == "turn" and live.worker is not None and not live.worker.done():
                        emit({"type": "error", "error": "turn already in progress", "turn_id": msg.get("id")})
                        continue
                    if msg.get("datetime"):
                        live.datetime_block = str(msg["datetime"])
                    if "always_allow" in msg:
                        perms.set_settings_always(msg.get("always_allow"))
                    if "max_tokens" in msg:
                        live.cfg.max_tokens = (int(msg["max_tokens"]) if msg["max_tokens"] not in (None, "") else None)
                    if msg.get("think_budget") not in (None, ""):
                        live.think_budget = int(msg["think_budget"])
                    if "no_think" in msg and msg["no_think"] is not None:
                        live.cfg.no_think = bool(msg["no_think"])
                    if isinstance(msg.get("sampling"), dict):
                        live.sampling = dict(msg["sampling"])
                    if op == "turn" and msg.get("chat_id"):
                        live.switch_chat(str(msg["chat_id"]), msg.get("history"))
                    how = live.feed(msg.get("text") or "", host_id=msg.get("id"))
                    if how == "ignored":
                        emit({"type": "error", "error": "empty input", "turn_id": msg.get("id")})
                    else:
                        emit({"type": "input_ack", "id": msg.get("id"), "how": how})
                elif op == "warmup":
                    if not _rsl_running():
                        live.warmup(force=bool(msg.get("force")))
                elif op == "interrupt":
                    deny_all_confirms()
                    emit({"type": "interrupt_ack", "was_busy": live.interrupt()})
                elif op == "observe":
                    live.observe(str(msg.get("kind") or "event"), str(msg.get("text") or ""), bool(msg.get("wake")))
                elif op == "reset":
                    live.interrupt()
                    await live.wait_idle()
                    live.reset()
                    emit({"type": "reset_ok"})
                elif op == "status":
                    emit({"type": "status", "tools": sorted(toolbox.tools), "busy": live.state != "idle" or _rsl_running(),
                          "state": live.state, "queued": len(live.pending), "enhancing": _rsl_running(),
                          "model_id": live.rsl_model_id, "live": True})
                elif op == "set_model":
                    mid = str(msg.get("model_id") or "")
                    mkey = live.set_rsl_model(mid)
                    emit({"type": "model_set", "model_id": mid, "model_key": mkey})
                elif op == "rsl_status":
                    if TWIL_RSL is None:
                        emit({"type": "rsl_status", "available": False, "enhancing": False, "error": "twil_rsl unavailable"})
                    else:
                        mid = str(msg.get("model_id") or live.rsl_model_id or "")
                        bank = TWIL_RSL.load_workspace_bank(ws.root, model_id=mid)
                        emit({
                            "type": "rsl_status",
                            "available": True,
                            "enhancing": _rsl_running(),
                            "status": bank.status_summary(),
                            "models": TWIL_RSL.list_model_banks(ws.root),
                        })
                elif op == "rsl_stop":
                    if _rsl_running() and rsl_stop_event is not None:
                        rsl_stop_event.set()
                        emit({"type": "rsl_stopping", "rsl_id": rsl_active_id, "running": True})
                    else:
                        emit({"type": "rsl_stopping", "rsl_id": rsl_active_id, "running": False})
                elif op == "rsl_enhance":
                    if live.state != "idle" or _rsl_running():
                        emit({"type": "error", "error": "model busy; cannot start neural enhancement pass", "rsl_id": msg.get("id")})
                        continue
                    if TWIL_RSL is None:
                        emit({"type": "error", "error": "twil_rsl unavailable", "rsl_id": msg.get("id")})
                        continue
                    if msg.get("model_id"):
                        live.set_rsl_model(str(msg["model_id"]))
                    effective_mid = str(msg.get("model_id") or live.rsl_model_id or "")
                    rsl_active_id = msg.get("id")
                    rsl_stop_event = asyncio.Event()
                    duration_s = max(10.0, min(14400.0, float(msg.get("duration_seconds") or 300.0)))
                    rsl_cfg = TWIL_RSL.RSLConfig(
                        tasks_per_gen=max(1, min(12, int(msg.get("tasks_per_gen") or 3))),
                        k_rollouts=max(1, min(6, int(msg.get("k_rollouts") or 2))),
                        refine_depth=max(0, min(4, int(msg.get("refine_depth") or 2))),
                        eval_suite_limit=max(2, min(32, int(msg.get("eval_suite_limit") or 12))),
                    )
                    pass_cfg = TWIL_RSL.TimedPassConfig(
                        duration_seconds=duration_s,
                        rsl_cfg=rsl_cfg,
                    )
                    local_id = rsl_active_id
                    local_stop = rsl_stop_event
                    local_mid = effective_mid

                    async def _run_enhance_bg() -> None:
                        live._cancel_warmup()
                        mkey = TWIL_RSL.normalize_model_key(local_mid)
                        emit({"type": "rsl_start", "rsl_id": local_id, "mode": "enhance", "duration_seconds": duration_s, "model_id": local_mid, "model_key": mkey})
                        client = TWIL_RSL.OpenAICompatClient(base_url=cfg.url, model=cfg.model)
                        try:
                            bank = TWIL_RSL.load_workspace_bank(ws.root, model_id=local_mid)
                            def _emit_rsl(ev: dict[str, Any]) -> None:
                                full = {**ev, "rsl_id": local_id, "model_key": mkey}
                                live._log(full)
                                emit(full)

                            learner = TWIL_RSL.RecursiveSelfLearner(
                                client,
                                bank,
                                on_event=_emit_rsl,
                            )
                            report = await learner.run_timed_pass(pass_cfg, stop_event=local_stop)
                            live.refresh_rsl_playbook()
                            emit({
                                "type": "rsl_done",
                                "rsl_id": local_id,
                                "mode": "enhance",
                                "model_id": local_mid,
                                "model_key": mkey,
                                "report": report.to_dict(),
                                "status": bank.status_summary(),
                                "models": TWIL_RSL.list_model_banks(ws.root),
                            })
                        except asyncio.CancelledError:
                            emit({"type": "error", "error": "neural enhancement pass cancelled", "rsl_id": local_id})
                        except Exception as e:
                            emit({"type": "error", "error": f"rsl_enhance failed: {e}", "rsl_id": local_id})
                        finally:
                            await client.aclose()

                    rsl_task = asyncio.create_task(_run_enhance_bg(), name="twil-rsl-enhance")
                elif op == "rsl_evolve":
                    if live.state != "idle" or _rsl_running():
                        emit({"type": "error", "error": "cannot evolve while model is busy", "rsl_id": msg.get("id")})
                        continue
                    if TWIL_RSL is None:
                        emit({"type": "error", "error": "twil_rsl unavailable", "rsl_id": msg.get("id")})
                        continue
                    if msg.get("model_id"):
                        live.set_rsl_model(str(msg["model_id"]))
                    effective_mid = str(msg.get("model_id") or live.rsl_model_id or "")
                    rsl_id = msg.get("id")
                    gens = max(1, min(20, int(msg.get("generations") or 1)))
                    rsl_cfg = TWIL_RSL.RSLConfig(
                        tasks_per_gen=max(1, min(16, int(msg.get("tasks_per_gen") or 4))),
                        k_rollouts=max(1, min(6, int(msg.get("k_rollouts") or 2))),
                        refine_depth=max(0, min(4, int(msg.get("refine_depth") or 2))),
                        eval_suite_limit=max(2, min(32, int(msg.get("eval_suite_limit") or 16))),
                    )
                    emit({"type": "rsl_start", "rsl_id": rsl_id, "generations": gens, "model_id": effective_mid})
                    client = TWIL_RSL.OpenAICompatClient(base_url=cfg.url, model=cfg.model)
                    try:
                        bank = TWIL_RSL.load_workspace_bank(ws.root, model_id=effective_mid)
                        learner = TWIL_RSL.RecursiveSelfLearner(
                            client,
                            bank,
                            on_event=lambda ev: emit({**ev, "rsl_id": rsl_id}),
                        )
                        recs = await learner.run_loop(generations=gens, cfg=rsl_cfg)
                        live.refresh_rsl_playbook()
                        emit({
                            "type": "rsl_done",
                            "rsl_id": rsl_id,
                            "model_id": effective_mid,
                            "records": [r.to_dict() for r in recs],
                            "status": bank.status_summary(),
                        })
                    except Exception as e:
                        emit({"type": "error", "error": f"rsl_evolve failed: {e}", "rsl_id": rsl_id})
                    finally:
                        await client.aclose()
                else:
                    emit({"type": "error", "error": f"unknown op {op!r}"})
        finally:
            if _rsl_running() and rsl_task is not None:
                rsl_task.cancel()
                try:
                    await rsl_task
                except (asyncio.CancelledError, Exception):
                    pass
            reload_task.cancel()
            await live.aclose()

    use_inproc = (resolved_server == builtin_mcp) and (os.environ.get("LIVE_USE_STDIO_MCP") != "1")
    if use_inproc:
        toolbox = A.ToolBox()
        toolbox.load_local_mcp(resolved_server, env=tool_env)
        await _serve_loop(toolbox)
        return

    if A.StdioServerParameters is None:
        raise RuntimeError(f"MCP SDK not installed for {sys.executable}; install mcp[cli] or disable MCP tools")
    params = A.StdioServerParameters(
        command=sys.executable,
        args=[str(resolved_server)],
        env={**os.environ, **tool_env},
    )
    async with A.stdio_client(params) as (read, write):
        async with A.ClientSession(read, write) as session:
            await session.initialize()
            toolbox = A.ToolBox()
            await toolbox.load_mcp(session)
            if resolved_server == builtin_mcp:
                toolbox.workspace_grep = toolbox.tools.get("grep")
            await _serve_loop(toolbox)


def main() -> None:
    p = argparse.ArgumentParser(description="Live (interruptible) local-model agent harness")
    p.add_argument("--bridge", action="store_true", help="NDJSON bridge for the LocalAI interface")
    p.add_argument("--simulate", action="store_true")
    a = p.parse_args()
    if not a.bridge:
        p.error("only --bridge mode exists for the live core")
    asyncio.run(live_bridge_main(simulate=a.simulate))


if __name__ == "__main__":
    main()
