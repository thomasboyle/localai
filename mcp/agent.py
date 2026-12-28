"""Agent harness for a local model (llama.cpp) using MCP tools. Built for agentic coding.

Design is grounded in published guidance:
  Anthropic - "Effective context engineering for AI agents", "Writing tools for agents",
              "Effective harnesses for long-running agents"
  Google    - ADK "Architecting efficient context-aware multi-agent framework",
              Gemini function-calling docs

What the harness does (and why):
  * Independent read-only tools overlap in groups of up to four. Results stay in request order;
    commands, edits, memory operations and delegation are barriers between groups.
  * Context is a COMPILED VIEW of a durable event log (Google): every call rebuilds the prompt from
    stored events through deterministic processors; the log itself is never mutated by trimming.
  * Tool-result clearing + compaction (Anthropic): old raw results are cleared first; at ~75% of the
    context window the older history is summarized, keeping requests, files touched and the plan.
  * Handles for big data (Google): large tool output is spilled to .agent/artifacts/ and the model gets
    a head/tail preview plus the path to read on demand.
  * Structured note-taking (Anthropic): update_plan keeps a plan + progress log in .agent/ that is
    reloaded at the start of every session.
  * Session-start routine (Anthropic): cwd, file tree, git status/log, AGENTS.md, plan and progress are
    injected automatically before the first user message.
  * One step in progress, verify before done (Anthropic): a completion gate pushes back if files were
    changed but nothing was run, or if the plan still has open steps.
  * Sub-agents with clean context (both): `delegate` runs a read-only investigation in a fresh window
    and returns only a short report.
  * Function-calling hygiene (Google): arguments are coerced, validated against the JSON schema and
    checked for unknown tools BEFORE execution; errors tell the model how to fix the call.
  * Persistent memory (Anthropic, "The components of agent memory"): transcripts -> model-written notes
    (recall/remember/forget, with status + evidence) -> generated [[linked]] index -> small injected slice.
    `/dream` (or bridge op "dream") reflects on new transcript offline: tests notes against it, fixes or
    prunes them, adds lessons, merges duplicates; link repair and index rebuild are deterministic.
  * Safety: permission modes driven by MCP tool annotations, safe-command allowlist, loop detection.

Start llama.cpp with tool calling:   llama-server -m model.gguf --jinja -c 8192 --port 8080
Install:   pip install "mcp[cli]" openai httpx trafilatura jsonschema
Run:       python agent.py [--auto-edit | --yolo] [--ctx 8192] [--no-think]
"""
from __future__ import annotations

import sys
from pathlib import Path as _PathForUnshadow
# Sibling file mcp.py must not shadow the installed `mcp` Python package.
_here = str(_PathForUnshadow(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p not in ("", ".") and str(_PathForUnshadow(p).resolve()) != _here]

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

import importlib.util
import httpx

_MCP_SDK_LOADED = False


def _ensure_mcp_sdk():
    """Lazy-import the MCP client SDK only when a stdio MCP server is actually used (~300 ms saved)."""
    global _MCP_SDK_LOADED
    if _MCP_SDK_LOADED:
        return
    _MCP_SDK_LOADED = True
    try:
        from mcp import ClientSession as _CS, StdioServerParameters as _SSP
        from mcp.client.stdio import stdio_client as _sc
        globals()["ClientSession"] = _CS
        globals()["StdioServerParameters"] = _SSP
        globals()["stdio_client"] = _sc
    except ImportError:
        globals()["ClientSession"] = Any
        globals()["StdioServerParameters"] = None
        globals()["stdio_client"] = None


def __getattr__(name: str):
    if name in ("ClientSession", "StdioServerParameters", "stdio_client"):
        _ensure_mcp_sdk()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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


def _make_openai_client(base_url: str):
    """Lazy-import openai only for non-live CLI/SDK fallback; live.py uses httpx directly."""
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key="not-needed")

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".agent"}
EDIT_TOOLS = {"edit_file", "write_file"}
# Tools that CHANGE something outside the conversation. A turn that claims work was done must
# have at least one of these in its transcript, or the claim is narration.
EFFECTFUL_TOOLS = {"write_file", "edit_file", "run_command", "file_ops", "dedupe_files"}
MAX_PARALLEL_READS = 4
PARALLEL_READS = frozenset({"read_file", "list_dir", "glob", "grep", "web_search", "web_fetch", "system_info", "find_duplicates"})
SUBAGENT_TOOLS = ("glob", "grep", "read_file")
# Read-only commands that never need approval. Anything with shell metacharacters is excluded.
SAFE_CMD_PREFIXES = (
    "git status", "git diff", "git log", "git branch", "git show", "git rev-parse",
    "ls", "dir", "tree", "where", "which", "pwd", "echo", "python --version",
)
SHELL_META = re.compile(r"[;&|<>`$\n]|\$\(")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
TEXT_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
# Weaker models print the call as prose instead of emitting a structured tool_call:
#   [web_search]\nQuery: cast of Iron Man 3\n</web_search>
#   [read_file path="x.py"]
#   <tools><web_search query="cast"><\/web_search></tools>
# Only brackets/tags that name a real exposed tool are treated as calls, so ordinary prose
# like "[note]" or a markdown link label is left untouched.
BRACKET_CALL_RE = re.compile(r"\[\s*(?P<name>[A-Za-z_][\w.]*)\s*(?P<rest>[^\[\]]*)\]")
BRACKET_END_RE = r"\s*(?:</\s*{name}\s*>|\[\s*/\s*{name}\s*\])"
TAG_CALL_RE = re.compile(r"<\s*(?P<name>[A-Za-z_][\w.]*)(?P<attrs>[^<>]*?)/?>")
TAG_EMPTY_WRAPPER_RE = re.compile(r"<\s*tools?\s*>\s*</\s*tools?\s*>", re.I)

SYSTEM_PROMPT = """Fast, careful local agent for the workspace, live host, and public web. British English; lead with the result, stay brief, summarise tool output in prose. Never emit raw JSON or fake tool markup ([tool], tool(...)) — use real tool calls or say in one sentence what you cannot do.

Sources:
- Actions (create/download/install/delete/run/convert): call tools in the same reply; never claim success without tool proof.
- Live host (OS/hardware/net/procs): system_info only; never search workspace. Report measured facts + unknowns (ISP/router/peering/cabling), never "best possible".
- External host folders (~/Downloads, Desktop): list_dir.
- Workspace code/files: use [workspace-hits] as leads. Read around cited lines; grep(mode='ranked') for other leads, mode='index' for literals, regular grep for regex. Use glob/read_file/edit_file/write_file, run_command (builds/tests/git), delegate (read-only repo research).
- Public/current facts (news, releases, prices, weather, casts): web_search (web_fetch if thin); zero filesystem calls.
- Conversation/pasted text: no tools. Combine only needed sources for mixed asks.

Speed (each step = one full model round-trip):
- Think until the next action is clear; do only what was asked, no extra polish.
- Batch independent calls in one reply; prefer one complete command over several small ones.
- Never repeat a <findings> search or a passed check; read a cited path.
- On empty/blocked results, switch source/tool once; never widen root scans or repeat failing calls.
- Use update_plan only for 3+ workspace steps. Stop once evidence answers the ask, or state unknowns.

Memory & shell:
- <memory_index> lists persistent notes (unconfirmed = theory to test). Skip recall when empty. Store only durable lessons (error cause/fix, preferences, conventions, traps) — never live tool data or secrets; recall before replacing, cite evidence.
- Windows cmd.exe (not bash): dir, where, type, mkdir <path> (no -p), rmdir /s /q. Prefer file tools over shell."""

SUBAGENT_PROMPT = """You are a read-only research subagent for LOCAL codebases. Use glob, grep (mode='index' for literal text) and read_file only. Never modify anything. Never use web tools.
When done, reply with a concise report (under 200 words): the direct answer, relevant file paths with line numbers, and anything uncertain."""

COMPACT_PROMPT = """You are summarizing an AI coding session so work can continue after the older messages are dropped.
Write a compact summary (under 300 words) with these sections:
Goal: what the user wants.
Done: what has been completed (files changed and why).
Findings: key facts, decisions and constraints discovered.
Problems: unresolved bugs, errors and failing commands (quote exact error messages).
Next: the immediate next steps.
Keep exact file paths, function names and commands. Omit pleasantries and raw tool output."""



# =============================================================================== source routing
# Deterministic, no extra model call. Enforced via tool allowlists in run_turn (not prompt-only).

# =============================================================================== evidence routing
WEB_ONLY_TOOLS = frozenset({"web_search", "web_fetch"})
LIVE_TOOLS = frozenset({"system_info", "update_plan"})
LOCAL_FS_TOOLS = frozenset({"glob", "grep", "read_file", "write_file", "edit_file", "run_command"})
LOCAL_META_TOOLS = frozenset({"update_plan", "delegate"})
LIVE_WITH_WEB = LIVE_TOOLS | WEB_ONLY_TOOLS
# Work to perform, not facts to look up: filesystem, commands, host and web all stay reachable.
ACT_TOOLS = LOCAL_FS_TOOLS | LOCAL_META_TOOLS | LIVE_WITH_WEB | {"list_dir", "find_duplicates", "dedupe_files"}
# Interrogative about files on THIS machine: list_dir reads any local path read-only.
HOST_FS_TOOLS = frozenset({"list_dir", "read_file", "glob", "grep", "system_info", "run_command", "find_duplicates"})

_VENDOR_CUES = (
    "anthropic", "anthopric", "anthopic", "openai", "google", "meta", "mistral", "cohere",
    "xai", "deepseek", "qwen", "llama", "claude", "gemini", "chatgpt", "nvidia", "microsoft",
)
_STRONG_PUBLIC = (
    "latest", "newest", "current", "released", "release", "announced", "announcement",
    "price", "pricing", "weather", "news", "headline", "stock", "official site",
    "documentation online",
)
_VENDOR_PUBLIC = (
    "model", "models", "release", "version", "price", "pricing", "announc", "latest",
    "newest", "api pricing", "changelog",
)
_WORKSPACE_CUES = (
    "this repo", "this project", "this codebase", "this workspace", "our code", "on disk",
    "in the workspace", "in the project", "installed locally", "local copy", "source tree",
    "in the source", "codebase",
)
_CODE_CUES = (
    "implement", "refactor", "compile", "debug", "unit test", "fix the bug", "edit ",
    "add a ", "write a function", "stack trace", "linker", "cmake", "pytest",
)
_CHAT_CUES = (
    "based on what i", "based on the above", "from what i pasted", "according to the text i",
    "don't use tools", "no tools", "from this snippet", "from the paste",
)
_PATH_RE = re.compile(
    r"(?i)(\\\\|/)|^[\w.-]+\.(py|cpp|h|hpp|js|ts|tsx|cs|go|rs|java|md|json|toml|yml|yaml)\b|"
    r"\bsrc[\\/]|\binclude[\\/]|\blib[\\/]|\btests?[\\/]|\bD:\\|\bC:\\|~/|\./"
)
_GREP_LITERAL_RE = re.compile(
    r"(?i)\b(grep|ripgrep|rg)\b|\bsearch (the )?(repo|code|files?|workspace) for\b|"
    r"\bfind (the )?(string|text|literal|symbol)\b|\bliteral\b"
)
_MIXED_RE = re.compile(
    r"(?i)\b(compare|vs\.?|versus|installed vs|local vs|what we have|our version vs)\b"
)

# Imperative actions: the user wants something DONE on this machine or in the workspace.
# Without these cues a plain action request ("create a dir, then download X") classifies as
# "chat", which exposes no tools — the model then narrates the work instead of doing it.
# Strong verbs can only mean doing work (there is no conversational "mkdir").
_STRONG_ACTION_VERBS = (
    "mkdir", "makedirs", "rmdir", "download", "upload", "install", "uninstall", "reinstall",
    "execute", "delete", "remove", "rename", "clone", "deploy", "compile",
    "unzip", "zip", "compress", "decompress", "encode", "decode", "transcribe",
    "commit", "push", "pull", "checkout", "rebase", "stash", "curl", "wget", "ffmpeg",
    "yt-dlp", "youtube-dl", "pip install", "npm install", "chmod", "chown", "mount",
    "convert", "extract", "scaffold", "refactor", "debug",
)
# Weak verbs are equally at home in prose ("write a haiku"), so they only mean work when the
# request names a machine/filesystem object to act on.
_WEAK_ACTION_VERBS = (
    "create", "make", "run", "launch", "start", "stop", "restart", "kill", "clean", "wipe",
    "move", "copy", "duplicate", "backup", "restore", "sync", "fetch", "build", "package",
    "publish", "write", "save", "append", "edit", "modify", "change", "update", "upgrade",
    "downgrade", "add", "insert", "replace", "patch", "fix", "format", "set up", "setup",
    "configure", "init", "initialise", "initialize", "enable", "disable", "generate",
    "render", "plot", "summarise", "summarize", "merge", "tag", "open", "print", "schedule",
    "cron", "touch", "invoke", "list", "show", "count", "inspect", "check", "look at",
    "go through", "scan", "audit", "verify", "confirm", "test",
)
_ACTION_LEAD = (
    r"(?:^|\bthen\b|\balso\b|\bnext\b|\bplease\b|\bcan you\b|\bcould you\b|\bwould you\b|\bwill you\b|"
    r"\bi (?:want|need) you to\b|\bhelp me\b|\bgo ahead and\b|\blet'?s\b|(?<=[.;,\n]))\s*"
)
_ACTION_STRONG_RE = re.compile(
    r"(?i)" + _ACTION_LEAD + r"(?:" + "|".join(_STRONG_ACTION_VERBS) + r")\b"
)
_ACTION_WEAK_RE = re.compile(
    r"(?i)" + _ACTION_LEAD + r"(?:" + "|".join(_WEAK_ACTION_VERBS) + r")\b"
)
# A thing on disk (or a media/tool artifact) that a weak verb can act upon.
_FS_OBJECT_RE = re.compile(
    r"(?i)\b(files?|folders?|director(?:y|ies)|dir|paths?|repo|repository|projects?|scripts?|"
    r"configs?|code|programs?|apps?|packages?|modules?|readme|downloads?|videos?|audio|"
    r"images?|archives?|bin|build|tests?|logs?|database|db|branch|commit|"
    r"screenshots?|photos?|pictures?|music|songs?|documents?|docs?|movies?|clips?|backups?)\b"
    r"|\.[a-z0-9]{1,5}\b"
)
# A question ABOUT local files (size/count/location/contents) rather than work to perform.
# Without this, "largest file in my Downloads" matched nothing and fell through to tool-less chat.
_LOCAL_FILE_ATTRS = (
    "largest", "biggest", "smallest", "heaviest", "size", "sizes", "total size", "how big",
    "how many", "newest", "oldest", "modified", "created", "modified date",
    "takes up", "take up", "disk usage", "space", "count", "contents", "contain",
    "stored", "located", "where is", "where are", "what is in", "what's in",
    "which file", "any files", "types of",
)
# A request that OPENS as a question is asking for knowledge, not for work to be performed.
_QUESTION_START_RE = re.compile(
    r"(?i)^\s*(how|what|what's|why|where|when|who|whom|which|is|are|was|were|do|does|did|should|"
    r"can i|could i|would it|will it|explain|tell me|describe|summari[sz]e|compare|thoughts|opinion)\b"
)
# "does the build folder exist?" — a yes/no probe about this workspace, answerable only by the FS.
_FS_STATE_Q_RE = re.compile(
    r"(?i)^\s*(?:does|do|is|are|has|have|did)\b[^?]*\b(?:exist|exists|present|there|found|"
    r"still|already|on disk|in the workspace|in the repo|in this project)\b"
)
# "nothing happened" style follow-ups inherit the previous turn's routing.
_RETRY_RE = re.compile(
    r"(?i)\b(nothing happened|no action|not (?:done|run|executed|happened)|"
    r"did(?:n'?t| not) (?:do|run|execute|work|actually)|you didn'?t|"
    r"try again|do it (?:again|properly|for real)|actually do|for real this time|that failed)\b"
)
# The step-limit and loop-stop messages tell the user to say "continue". That must resume the
# previous toolset — classifying it as chat leaves only recall/remember/forget, which is itself
# an unproductive loop.
_RESUME_RE = re.compile(
    r"(?i)^\s*(please\s+)?(continue|resume|keep going|go on|carry on|proceed)"
    r"(\s+(please|from where you left off|where you left off|the (?:task|work|job)))?"
    r"\s*[.!]?\s*$"
)
_QUOTED_RE = re.compile(r"[\"']([^\"']{2,80})[\"']")
_SOURCE_SYMBOL_RE = re.compile(r"`[^`\n]+`|\b\w+_\w+\b|\b[a-z]{2,}[A-Z][a-z]\w*\b")
_FOLLOWUP_RE = re.compile(r"(?i)\b(what about|and|how about|same for|their|them|it|also)\b")
_MACHINE_DEIXIS_RE = re.compile(
    r"(?i)\b(my|this)\s+(pc|machine|computer|laptop|desktop|box|host|system)\b|"
    r"\bon this (pc|machine|computer|laptop|desktop|host)\b|"
    r"\b(look at|check|inspect|diagnose|review|audit)\s+my\b|"
    r"\bis my\b|\bhow(?:'?s| is) my\b|\bhow(?:'?s| is) this (pc|machine|computer|setup)\b"
)
_HOST_STATE_RE = re.compile(
    r"(?i)\b("
    r"cpu|gpu|ram|memory|disk|drive|storage|printer|processes?|temperature|temps?\b|"
    r"adapters?|interfaces?|ipconfig|ifconfig|routing table|dns\b|gateway|"
    r"battery|uptime|resource(?:s)?|networking setup|network setup|wifi|wi-?fi|ethernet|"
    r"link speed|bandwidth|latency|ping\b|nic\b"
    r")\b"
)
# A local path literal in the request: 'C:\...', '~/...', '%USERPROFILE%\...'
_LOCAL_PATH_RE = re.compile(r"(?i)(?:[a-z]:[\\/]|\\\\[^\s]+|~[\\/]|%[A-Za-z_]+%)")
# Framing that points at this machine rather than the public web.
_LOCAL_FRAMING_RE = re.compile(
    r"(?i)\b(installed|locally|on (?:my|this) (?:pc|machine|computer|laptop|system|box)|"
    r"local(?:ly)? (?:copy|version|build|install)|our version|in the workspace|in this repo|"
    r"in the project|currently running|running version)\b"
)


def _is_lookup_question(text: str) -> bool:
    """True for a question about a published/current fact (a person, film, place, event, price).

    "Get me the cast of Iron Man 3" and "who wrote Dune" name no workspace, host or web cue, so
    they fell through to `chat`, which exposes no tools: the model then answered from memory and
    the UI showed its invented answer, sometimes alongside a tool call it could only write as
    prose. These are lookups and keep web_search/web_fetch.
    """
    raw = (text or "").strip()
    if not raw:
        return False
    low = raw.lower()
    # Pasted text or an explicit no-tools request is a genuine conversation, not a lookup.
    if any(c in low for c in _CHAT_CUES):
        return False
    # A leading action verb or an on-disk target is not a lookup.
    if _is_action_request(raw) or _mentions_files(raw):
        return False
    # Local/host framing ("installed", "on my pc", "local copy") points at this machine, not
    # the web; those are routed by the live/hostfs rules above, never guessed at here.
    if _LOCAL_FRAMING_RE.search(raw):
        return False
    # Asking for the thing itself ("get me X", "tell me X") plus a factual subject.
    asks = bool(re.search(r"(?i)\b(get|give|tell|show|list|find|what|who|which|when|where|how many|"
                          r"name|cast|biography|filmography|plot|synopsis|release date|"
                          r"founded|invented|directed|starring|starring|written by)\b", low))
    subject = bool(re.search(r"(?i)\b(cast|actors?|actress(?:es)?|stars?|starring|director|directed|"
                             r"written by|wrote|screenwriter|producer|runtime|release date|plot|synopsis|"
                             r"sequel|franchise|film|movie|series|season|episode|album|song|band|"
                             r"author|novel|book|founded|ceo|born|died|capital|population|"
                             r"height|currency|language|president|prime minister|"
                             r"version|released|pricing|price|specs|review|rating)\b", low))
    return asks and subject


def _is_host_fs_question(text: str) -> bool:
    """True for a question about files/folders ON THIS MACHINE (not the workspace, not the web)."""
    raw = (text or "").strip()
    if not raw or not _FS_OBJECT_RE.search(raw):
        return False
    low = raw.lower()
    # Explicit workspace framing wins over host framing.
    if any(c in low for c in _WORKSPACE_CUES):
        return False
    # A user-profile path or an out-of-workspace absolute path is host framing, not project framing.
    if _LOCAL_PATH_RE.search(raw):
        return True
    # A possessive referring to the user's own machine ("my downloads", "my desktop").
    if re.search(r"(?i)\bmy\s+[\w-]*(files?|folders?|downloads?|documents?|desktop|pictures?|"
                 r"videos?|music|screenshots?|drive)\b", raw):
        return True
    if any(attr in low for attr in _LOCAL_FILE_ATTRS):
        return True
    return False


def _mentions_files(text: str) -> bool:
    """True only for a request that points at a concrete path on disk (not merely the word 'code')."""
    raw = text or ""
    return bool(_LOCAL_PATH_RE.search(raw) or
                re.search(r"(?i)\bmy\s+[\w-]*(files?|folders?|downloads?|documents?|desktop|"
                          r"pictures?|videos?|music|screenshots?|drive)\b", raw) or
                re.search(r"(?i)\b(?:in|from|inside|under|on|within)\s+(?:the\s+)?[\w.-]*\s*"
                          r"(?:files?|folders?|director(?:y|ies)|downloads?|documents?|desktop)\b", raw))


# Imperatives that always mean "go change something" (fix/repair/resolve), and bug-report phrasing.
_IMPERATIVE_RE = re.compile(
    r"(?i)(?:^|[.;,!\n]|\bplease\b|\bthen\b|\bcan you\b|\bcould you\b|\bgo ahead and\b)\s*"
    r"(?:fix|repair|resolve|debug|patch|solve|make it work|sort (?:this|it) out)\b"
)
_BUG_RE = re.compile(
    r"(?i)\b(attach(?:es|ed)? twice|twice|duplicat\w+|doesn'?t work|does not work|not working|"
    r"isn'?t working|broken|keeps? (?:crashing|failing|freezing)|crash(?:es|ed)?|hangs?|"
    r"stuck|freez\w+|never (?:finish\w*|work\w*)|gets? stuck|bug|regression)\b"
)


def _is_action_request(text: str) -> bool:
    """True when the user is asking for work to be performed (not a question about facts).

    "create a directory called downloads, then download a video" is work. "How do I create a
    directory?" is a question, so a leading interrogative or trailing '?' wins. Weak verbs
    ("write a haiku") only count when the request names something on disk to act on.
    """
    raw = (text or "").strip()
    if not raw:
        return False
    # A bug report ("When I paste an image it attaches twice. Please fix") opens with an
    # interrogative word but is a request for work, not a question. Only a real '?' makes a
    # leading "when/what/how..." a question when an imperative or bug cue is also present.
    if _QUESTION_START_RE.search(raw) and ("?" in raw or not (_IMPERATIVE_RE.search(raw) or _BUG_RE.search(raw))):
        return False
    if _IMPERATIVE_RE.search(raw) or _BUG_RE.search(raw):
        return True
    if _ACTION_STRONG_RE.search(raw):
        return True
    return bool(_ACTION_WEAK_RE.search(raw) and _FS_OBJECT_RE.search(raw))


def classify_source(text: str, prior: list[str] | None = None) -> str:
    """Return web|workspace|live|mixed|act|hostfs|chat. Default is NOT workspace."""
    raw = (text or "").strip()
    low = raw.lower()
    prior = prior or []

    # "No action was taken" / "that didn't work" must re-run the earlier request with tools,
    # never drop into chat because the follow-up itself has no cues.
    if prior and (_RETRY_RE.search(raw) or _RESUME_RE.search(raw)):
        prev = classify_source(prior[-1], prior[:-1] if len(prior) > 1 else None)
        return "act" if prev == "chat" else prev

    workspace_hit = bool(
        _GREP_LITERAL_RE.search(raw)
        or (_QUOTED_RE.search(raw) and any(k in low for k in ("find", "search", "grep", "where")))
        or any(c in low for c in _WORKSPACE_CUES)
        or (_PATH_RE.search(raw) and not _LOCAL_PATH_RE.search(raw))
        or (any(c in low for c in _CODE_CUES) and not any(c in low for c in _STRONG_PUBLIC))
    )
    live_hit = bool(_MACHINE_DEIXIS_RE.search(raw) or _HOST_STATE_RE.search(raw))
    public_hit = bool(
        any(c in low for c in _STRONG_PUBLIC)
        or (any(v in low for v in _VENDOR_CUES) and any(c in low for c in _VENDOR_PUBLIC))
    )
    chat_hit = any(c in low for c in _CHAT_CUES)
    action_hit = _is_action_request(raw)

    # An unambiguous instruction to act outranks every evidence-source guess below. act mode
    # exposes the union of all tool sets, so it cannot starve a genuine lookup — and it stops
    # a stray cue word ("temp" -> temperature) from routing real work to the wrong toolset.
    if action_hit:
        return "act"

    if workspace_hit and live_hit and not public_hit:
        if (_PATH_RE.search(raw) and not _LOCAL_PATH_RE.search(raw)) or any(c in low for c in _WORKSPACE_CUES) or _GREP_LITERAL_RE.search(raw):
            return "workspace"
        return "mixed"
    if workspace_hit and public_hit:
        if _MIXED_RE.search(raw):
            return "mixed"
        if any(c in low for c in _WORKSPACE_CUES) or (_PATH_RE.search(raw) and not _LOCAL_PATH_RE.search(raw)) or _GREP_LITERAL_RE.search(raw):
            return "workspace"
        return "mixed"
    if workspace_hit:
        return "workspace"

    # A question about local files that named neither the workspace nor the web: it still needs
    # tools (list_dir reads any host path read-only). Dropping to chat here loses them silently.
    if not (chat_hit or public_hit) and _is_host_fs_question(raw):
        return "hostfs"

    if chat_hit and not live_hit and not public_hit and not action_hit:
        return "chat"

    # "does the build folder exist?" is a question, but only the filesystem can answer it.
    # Excludes "how do I ..." — that is asking for instruction, not for this workspace's state.
    if _FS_STATE_Q_RE.search(raw) and _FS_OBJECT_RE.search(raw):
        return "workspace"

    if _MIXED_RE.search(raw) and (public_hit or live_hit):
        return "mixed"
    if live_hit and public_hit:
        return "mixed"
    if live_hit and re.search(r"(?i)\b(best possible|optimal|optimise|optimize|recommend)\b", raw):
        return "mixed"

    if public_hit and not live_hit:
        return "web"

    if live_hit:
        return "live"

    if len(raw.split()) <= 12 and prior and _FOLLOWUP_RE.search(raw):
        prev_mode = classify_source(prior[-1], prior[:-1] if len(prior) > 1 else None)
        if prev_mode in ("web", "live", "mixed", "workspace", "act", "hostfs"):
            return prev_mode

    # An instruction to act is never a chat turn: chat exposes no tools, so the model would
    # describe the work instead of performing it.
    if action_hit:
        return "act"

    # Structural safety net: a lookup question whose cues all miss must not land in chat, which
    # exposes no tools. "Get me the cast of Iron Man 3" is a public/current fact, so the model
    # could only answer it from memory — and it invented a cast. Factual lookup questions keep
    # the web tools; only genuine conversational turns (pasted text, prior turns) lose them.
    if _is_lookup_question(raw):
        return "web"

    # Structural safety net: any turn that talks about files/folders keeps a toolset. The keyword
    # detectors above are heuristics; when they all miss, chat would silently strip every tool and
    # the model can only narrate. Defaulting to workspace tools costs nothing and keeps a way out.
    if _mentions_files(raw):
        return "workspace"

    # Last safety net: a statement or instruction (no '?', not a short greeting) that no cue
    # recognised is more likely a task than small talk. Chat exposes only memory tools, which a
    # small model abuses (remember/recall storms) instead of doing the work. Give it real tools.
    if "?" not in raw and len(raw.split()) >= 5 and not chat_hit:
        return "act"

    return "chat"


def workspace_lookup_allowed(request: str, mode: str) -> bool:
    """Do not let a weak source guess suppress local evidence or override an explicit source."""
    low = request.lower()
    if any(cue in low for cue in _CHAT_CUES) or re.search(
        r"\b(?:web only|search (?:the )?(?:web|internet)|no (?:file|workspace) access|"
        r"without (?:using )?tools|do not use tools)\b", low
    ):
        return False
    if mode == "workspace" or any(cue in low for cue in _WORKSPACE_CUES):
        return True
    if _LOCAL_PATH_RE.search(request) or re.search(
        r"\b(?:my|this) (?:pc|laptop|computer|machine|desktop|downloads|documents|pictures|files|folders)\b", low
    ):
        return False
    if _SOURCE_SYMBOL_RE.search(request) or re.search(
        r"\b(?:implementation|function|method|variable|handler|source code|parser|compiler)\b", low
    ):
        return True
    if mode in ("web", "mixed"):
        # A question about behaviour under a condition isn't necessarily asking
        # for a public fact. A leading "When was ..." alone is not a condition.
        conditional = re.search(r"\S\s+(?:when|while|if|before|after|as)\s+\w", low)
        asks_behavior = re.search(r"\b(?:how|what|which|where)\b[^?]{0,80}\bdoes\b", low)
        if _is_lookup_question(request) and not (asks_behavior and (
            conditional or re.search(r"\bhow does\b", low)
        )):
            return False
        if any(c in low for c in _STRONG_PUBLIC) and not (conditional or asks_behavior):
            return False
    if mode == "live" and _HOST_STATE_RE.search(request):
        if _MACHINE_DEIXIS_RE.search(request) or re.search(r"\b(?:right now|in use|my)\b", low):
            return False
        # Resource names also occur in questions about program behaviour.
        # Suppress a request for a reading, not every mention of "free".
        if re.search(r"\b(?:available|free)\b", low):
            return bool(re.search(
                r"\b(?:when|while|if|calculate|compute|estimate|why|how does|causes?|triggers?|prevents?|allows?)\b",
                low,
            ))
    return True


def tools_for_mode(mode: str, available: set[str]) -> set[str]:
    if mode == "web":
        want = WEB_ONLY_TOOLS
    elif mode == "live":
        want = LIVE_WITH_WEB
    elif mode == "mixed":
        want = WEB_ONLY_TOOLS | LOCAL_FS_TOOLS | LIVE_TOOLS | {"list_dir", "find_duplicates"}
    elif mode == "act":
        want = ACT_TOOLS
    elif mode == "hostfs":
        want = HOST_FS_TOOLS
    elif mode == "chat":
        want = frozenset()
    elif mode in ("workspace", "local"):
        want = LOCAL_FS_TOOLS | LOCAL_META_TOOLS | {"list_dir", "find_duplicates"}
    else:
        want = frozenset()
    return {t for t in want if t in available}


def source_addendum(mode: str) -> str:
    if mode == "hostfs":
        return (
            "\n<source_mode>hostfs</source_mode>\n"
            "Local host files: use list_dir (accepts ~/Downloads, %USERPROFILE%\\Downloads, absolute paths; "
            "sort='size' for largest, pattern='*.ext', recursive=true). system_info is for volume totals only. "
            "Cite the path and numbers returned; say if a folder does not exist.\n"
        )
    if mode == "web":
        return "\n<source_mode>web</source_mode>\nPublic facts only: web_search, web_fetch. No filesystem calls.\n"
    if mode == "live":
        return (
            "\n<source_mode>live</source_mode>\n"
            "Live host: call system_info (pick an aspect); optional web_search for published advice. "
            "No workspace scans, pings, external scans, router logins, or config changes.\n"
        )
    if mode == "mixed":
        return (
            "\n<source_mode>mixed</source_mode>\n"
            "Combine only needed sources (system_info, web_search, narrow workspace reads). No root greps or delegate.\n"
        )
    if mode == "chat":
        return (
            "\n<source_mode>chat</source_mode>\n"
            "Answer from conversation/pasted text (only memory tools may be exposed). If external evidence is needed, say which and ask.\n"
        )
    if mode == "act":
        return (
            "\n<source_mode>act</source_mode>\n"
            "Execute work now — never narrate without a tool call in the same step. Use run_command (dirs/installs/downloads/builds) "
            "and write_file/edit_file. Batch independent calls, report actual paths/output, and ask only when genuinely ambiguous "
            "(search if given a name/channel).\n"
        )
    return "\n<source_mode>workspace</source_mode>\nWorkspace/code: narrow glob/grep/read_file; system_info or web only if needed.\n"

# =============================================================================== agent memory
# Grounded in Anthropic, "The components of agent memory" (Nov 2026). Layers, bottom to top:
#   transcripts (.agent/transcript.jsonl, searchable)  ->  notes (.agent/memory/<name>.md, written by the
#   model)  ->  a generated index with [[links]]  ->  a SMALL injected slice loaded into every session.
# "Dreaming" (Agent.dream) is the offline pass: it tests notes against the transcript, fixes or prunes them,
# adds lessons, merges duplicates and repairs links; the deterministic parts (index rebuild, link repair,
# size caps) run in plain code so a small local model cannot corrupt the top layer.
MEMORY_READ_TOOLS = frozenset({"recall"})
MEMORY_WRITE_TOOLS = frozenset({"remember", "forget"})
MEMORY_TOOLS = MEMORY_READ_TOOLS | MEMORY_WRITE_TOOLS
DREAM_TOOLS = frozenset({"recall", "remember", "forget", "read_file"})
MEM_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
MEM_LINK_RE = re.compile(r"\[\[([a-z0-9][a-z0-9_-]*)\]\]")
MEM_SECRET_RE = re.compile(r"(?i)(api[_-]?key|password|passwd|secret|token)\s*[:=]\s*\S{8,}")
MEM_BODY_MAX = 1500      # a note must stay short: injected/recalled text costs context on every use
MEM_MAX_NOTES = 40
PINNED_NOTE = "global"   # dashboard note (current goal, standing rules) injected in full, like the article's global.md

REMEMBER_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Lowercase slug, e.g. 'build-errors'. One note per subject; an existing name is REPLACED (recall it first to merge)."},
        "description": {"type": "string", "description": "One line: what the note covers and when to read it."},
        "body": {"type": "string", "description": "The note (max 1500 chars). Quote values, paths, commands and error text verbatim. Link related notes as [[name]]."},
        "status": {"type": "string", "enum": ["confirmed", "unconfirmed"], "description": "confirmed = you verified it. unconfirmed = a theory still to test."},
        "evidence": {"type": "string", "description": "How you know: the command and its result, or the user's own words. Required when status is confirmed."},
    },
    "required": ["name", "description", "body"],
}
RECALL_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Keywords to search notes (and, if few hits, past transcripts)."},
        "name": {"type": "string", "description": "Exact note name to read in full (use instead of query)."},
    },
}
FORGET_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Note to delete."},
        "reason": {"type": "string", "description": "Why it is wrong, stale or merged elsewhere."},
    },
    "required": ["name", "reason"],
}

DREAM_PROMPT = """You are the memory curator for a coding agent, working offline between sessions ("dreaming").
The transcript is ground truth for what actually happened. The notes are the agent's own claims, written in a hurry and possibly wrong.
For each note the transcript touches, and each note on the review list:
1. TEST it against the transcript. Contradicted -> recall it, then rewrite it with the correct fact and cite the evidence. Confirmed by a command result or the user's own words -> status confirmed, say how. No evidence either way -> leave it, status unconfirmed.
2. ADD durable lessons the transcript proves that no note holds: user preferences, project conventions, the cause and fix of an error (quote the exact error text or command), traps. Memory is a prediction about what a future session will need. Skip anything a tool can show live (file lists, host state, dates, plan progress) and one-off chatter.
3. TIDY: merge duplicates into one note and forget the rest; one note per subject, never one shared table that several facts overwrite; quote values, paths, commands and error messages verbatim instead of summarising; link related notes as [[name]]; keep every note short.
4. Keep the pinned note 'global' (current goal, standing rules) small and current.
Always recall a note before replacing it. Never invent facts that are not in the transcript. If nothing needs changing, change nothing and say so in one sentence."""


class MemoryStore:
    """Flat folder of markdown notes with a generated index, usage stats and a dream cursor."""

    def __init__(self, root: Path) -> None:
        self.dir = Path(root)
        self.prev = self.dir / "_prev"          # one-deep backup of replaced/deleted notes
        self.prev.mkdir(parents=True, exist_ok=True)
        self.stats_file = self.dir / "_stats.json"
        self.dream_file = self.dir / "_dream.json"

    # ---- notes
    def _path(self, name: str) -> Path:
        return self.dir / f"{name}.md"

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.md") if p.stem != "MEMORY")

    def load(self, name: str) -> dict | None:
        try:
            raw = self._path(name).read_text(encoding="utf-8")
        except OSError:
            return None
        meta = {"description": "", "status": "unconfirmed", "evidence": "", "updated": ""}
        body = raw
        if raw.startswith("---\n"):
            end = raw.find("\n---", 4)
            if end > 0:
                for line in raw[4:end].splitlines():
                    k, _, v = line.partition(":")
                    if k.strip() in meta:
                        meta[k.strip()] = v.strip()
                body = raw[end + 4:].lstrip("\n")
        return {"name": name, **meta, "body": body.strip()}

    def save(self, name: str, description: str, body: str, status: str, evidence: str) -> None:
        path = self._path(name)
        if path.is_file():
            (self.prev / f"{name}.md").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        one = lambda s: " ".join(str(s).split())
        path.write_text(f"---\ndescription: {one(description)}\nstatus: {status}\nevidence: {one(evidence)}\n"
                        f"updated: {datetime.now():%Y-%m-%d}\n---\n{body.strip()}\n", encoding="utf-8")
        self.rebuild_index()

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if not path.is_file():
            return False
        path.replace(self.prev / f"{name}.md")
        self.rebuild_index()
        return True

    # ---- usage stats (drive what dreaming reviews first)
    def _json(self, path: Path) -> dict:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def touch(self, name: str) -> None:
        stats = self._json(self.stats_file)
        e = stats.setdefault(name, {"reads": 0})
        e["reads"] += 1
        e["last_read"] = datetime.now().isoformat(timespec="seconds")
        try:
            self.stats_file.write_text(json.dumps(stats), encoding="utf-8")
        except OSError:
            pass

    def dream_state(self) -> dict:
        return self._json(self.dream_file)

    def set_dream_state(self, cursor: int) -> None:
        self.dream_file.write_text(json.dumps({"cursor": cursor, "at": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")

    def review_candidates(self) -> list[str]:
        """Notes worth re-testing: unconfirmed ones, and ones read since the last dream (they are being relied on)."""
        since = self.dream_state().get("at", "")
        stats = self._json(self.stats_file)
        out = []
        for n in self.names():
            note = self.load(n)
            if note and (note["status"] != "confirmed" or stats.get(n, {}).get("last_read", "") > since):
                out.append(n)
        return out

    # ---- retrieval
    def search(self, query: str, limit: int = 5) -> list[str]:
        terms = re.findall(r"[a-z0-9_]{2,}", query.lower())
        scored = []
        for n in self.names():
            note = self.load(n)
            if not note:
                continue
            desc, body = note["description"].lower(), note["body"].lower()
            score = sum(3 * (t in n) + 2 * (t in desc) + (t in body) for t in terms)
            if score:
                scored.append((score, n))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [n for _, n in scored[:limit]]

    # ---- index (generated, so it cannot drift from the notes)
    def _entries(self) -> list[tuple[dict, int]]:
        stats = self._json(self.stats_file)
        rows = [(note, stats.get(n, {}).get("reads", 0)) for n in self.names() if (note := self.load(n))]
        rows.sort(key=lambda r: (r[0]["name"] != PINNED_NOTE, r[0]["status"] != "confirmed", -r[1], r[0]["name"]))
        return rows

    @staticmethod
    def _line(note: dict) -> str:
        tag = "" if note["status"] == "confirmed" else " (unconfirmed)"
        links = ", ".join(f"[[{l}]]" for l in dict.fromkeys(MEM_LINK_RE.findall(note["body"])))
        return f"- {note['name']}{tag}: {note['description']}" + (f" -> {links}" if links else "")

    def rebuild_index(self) -> str:
        text = "# Memory index (generated; edit notes, not this file)\n" + "\n".join(self._line(n) for n, _ in self._entries()) + "\n"
        try:
            (self.dir / "MEMORY.md").write_text(text, encoding="utf-8")
        except OSError:
            pass
        return text

    def injected(self, cap: int) -> str:
        """The small top layer loaded into every session: pinned note + as many index lines as fit."""
        entries = self._entries()
        if not entries:
            return "<memory_index>\n(empty — skip recall; use glob/grep/read_file/list_dir)\n</memory_index>"
        pinned = next((n for n, _ in entries if n["name"] == PINNED_NOTE), None)
        head = f"[{PINNED_NOTE}] {pinned['body'][: cap // 3]}\n" if pinned else ""
        budget, lines, shown = cap - len(head), [], 0
        for note, _ in entries:
            if note["name"] == PINNED_NOTE:
                continue
            line = self._line(note)
            if budget - len(line) - 1 < 80:
                break
            lines.append(line)
            budget -= len(line) + 1
            shown += 1
        rest = len(entries) - shown - (1 if pinned else 0)
        if rest > 0:
            lines.append(f"... {rest} more notes (use recall with a query)")
        return "<memory_index>\n" + head + "\n".join(lines) + "\n</memory_index>"

    # ---- maintenance (deterministic: no model involved)
    def lint(self) -> dict:
        names = set(self.names())
        dangling: dict[str, list[str]] = {}
        for n in names:
            note = self.load(n)
            for l in MEM_LINK_RE.findall(note["body"] if note else ""):
                if l not in names:
                    dangling.setdefault(n, []).append(l)
        return {"count": len(names), "dangling": dangling, "over_cap": len(names) > MEM_MAX_NOTES}

    def repair_links(self) -> int:
        """Repoint a link to a missing note when exactly one existing note clearly means it."""
        names, fixed = set(self.names()), 0
        for n in sorted(names):
            note = self.load(n)
            if not note:
                continue
            body = note["body"]
            for l in set(MEM_LINK_RE.findall(body)) - names:
                cands = [m for m in names if m != n and (l in m or (len(m) >= 4 and m in l))]
                if len(cands) == 1:
                    body = body.replace(f"[[{l}]]", f"[[{cands[0]}]]")
                    fixed += 1
            if body != note["body"]:
                self.save(n, note["description"], body, note["status"], note["evidence"])
        return fixed

    def snapshot(self) -> dict[str, int]:
        out = {}
        for n in self.names():
            try:
                out[n] = hash(self._path(n).read_text(encoding="utf-8"))
            except OSError:
                pass
        return out


# =============================================================================== config & workspace
@dataclass
class Config:
    url: str = "http://localhost:8080/v1"
    model: str = "local"
    ctx: int = 8192
    mode: str = "ask"            # ask | auto-edit | yolo
    max_steps: int = 25
    sub_steps: int = 10
    temperature: float = 0.2
    max_tokens: int | None = None  # optional cap; None = server default
    no_think: bool = False
    subagent: bool = True
    workdir: Path = field(default_factory=lambda: Path(os.environ.get("AI_WORKSPACE", Path.home() / "ai-workspace")))
    compact_at: float = 0.75     # fraction of ctx that triggers compaction
    keep_tail: int = 8           # most recent messages kept verbatim on compaction
    light_context: bool = False  # bridge/UI: skip expensive workspace walk/git inventory

    @property
    def inline_limit(self) -> int:  # chars of one tool result shown inline before spilling to disk (~20% of ctx)
        return max(1200, min(int(self.ctx * 0.2), 10000))

    @property
    def mem_chars(self) -> int:  # size of the injected memory slice (~7% of ctx): the top layer must stay small
        return max(600, min(int(self.ctx * 0.25), 3000))

    @property
    def keep_results(self) -> int:  # most recent tool results kept verbatim; older ones are cleared in the view
        return max(2, min(self.ctx // 2000, 6))


class Workspace:
    """Durable state under <workspace>/.agent: plan, progress notes, transcript log, spilled artifacts."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.dir = self.root / ".agent"
        self.artifacts = self.dir / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.plan_file = self.dir / "plan.json"
        self.progress_file = self.dir / "progress.md"
        self.transcript_file = self.dir / "transcript.jsonl"
        self.memory = MemoryStore(self.dir / "memory")

    def search_transcript(self, query: str, limit: int = 4, width: int = 220) -> list[str]:
        """Transcripts are the bottom memory layer: raw, searchable, and the ground truth dreaming checks notes against."""
        terms = re.findall(r"[a-z0-9_]{3,}", query.lower())
        if not terms or not self.transcript_file.is_file():
            return []
        hits = []
        try:
            with self.transcript_file.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        m = json.loads(line).get("msg")
                    except json.JSONDecodeError:
                        continue
                    if not m:
                        continue
                    text = str(m.get("content") or "")
                    if "<request>" in text:
                        text = text.split("<request>", 1)[1]
                    elif text.startswith("<session_context>"):
                        continue
                    low = text.lower()
                    n = sum(t in low for t in terms)
                    if n >= max(1, (len(terms) + 1) // 2):
                        i = min(low.find(t) for t in terms if t in low)
                        hits.append((n, m.get("role", "?"), text[max(0, i - width // 2): i + width // 2].replace("\n", " ")))
        except OSError:
            return []
        hits.sort(key=lambda h: -h[0])
        return [f"{role}: ...{snip}..." for _, role, snip in hits[:limit]]

    def load_plan(self) -> list[dict]:
        try:
            return json.loads(self.plan_file.read_text(encoding="utf-8")).get("items", [])
        except (OSError, json.JSONDecodeError):
            return []

    def save_plan(self, items: list[dict]) -> None:
        self.plan_file.write_text(json.dumps({"updated": datetime.now().isoformat(timespec="seconds"), "items": items}, indent=1), encoding="utf-8")

    def add_progress(self, note: str) -> None:
        with self.progress_file.open("a", encoding="utf-8") as f:
            f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {note.strip()}\n")

    def log(self, event: dict) -> None:
        try:
            with self.transcript_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 1), **event}, default=str) + "\n")
        except OSError:
            pass

    def spill(self, tool: str, text: str) -> str:
        n = len(list(self.artifacts.glob("*.txt"))) + 1
        path = self.artifacts / f"{n:04d}_{tool}.txt"
        path.write_text(text, encoding="utf-8")
        return path.relative_to(self.root).as_posix()

    def git(self, *args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None


def render_plan(items: list[dict]) -> str:
    mark = {"done": "[x]", "in_progress": "[>]", "pending": "[ ]"}
    return "\n".join(f"{mark.get(i['status'], '[ ]')} {n}. {i['step']}" for n, i in enumerate(items, 1)) or "(no plan)"


_FOLDER_PURPOSE = {
    "mcp": "agent harness (tools, live core) — not the chat UI",
    "interface": "chat UI (public/ front-end, server/ back-end)",
    "llama.cpp": "vendored llama.cpp (hidden from search unless named)",
}


def folder_purpose(path: Path) -> str:
    """One-line role for a top-level folder, from a known name, markers, or README."""
    known = _FOLDER_PURPOSE.get(path.name.lower())
    if known:
        return known
    try:
        children = [c for c in path.iterdir() if not c.name.startswith(".")]
    except OSError:
        return "unreadable"
    names = {c.name.lower() for c in children}
    if "package.json" in names or "index.html" in names or "app.js" in names:
        return "web UI"
    if "pyproject.toml" in names or "requirements.txt" in names:
        return "Python"
    if "cmakelists.txt" in names:
        return "C++"
    if any(c.suffix.lower() == ".csproj" or c.name.lower() == "app.xaml" for c in children):
        return "WinUI / .NET app"
    if any(c.suffix == ".py" for c in children[:24]):
        return "Python"
    if any(c.suffix in {".cpp", ".h", ".hpp", ".cc"} for c in children[:24]):
        return "C++"
    for readme in ("README.md", "readme.md", "README"):
        rp = path / readme
        if rp.is_file():
            try:
                for line in rp.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip().lstrip("#").strip()
                    if line:
                        return line[:90]
            except OSError:
                break
    shown = sorted(c.name + ("/" if c.is_dir() else "") for c in children)[:5]
    return ", ".join(shown) if shown else "empty"


def project_map(root: Path, ignore: tuple[str, ...] = (), limit: int = 16) -> str:
    """Cheap top-level folder map so the model picks a path before grepping the workspace root."""
    skip = {s.lower() for s in SKIP_DIRS | set(ignore)} - {"llama.cpp"}
    try:
        entries = sorted(
            (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: p.name.lower(),
        )
    except OSError:
        return ""
    lines = []
    for p in entries:
        if p.name.lower() in skip:
            continue
        lines.append(f"{p.name}/ — {folder_purpose(p)}")
        if len(lines) >= limit:
            break
    if not lines:
        return ""
    return ("Project map (search inside the named folder; the chat UI is not the harness):\n"
            + "\n".join(lines))


def build_session_context(ws: Workspace, light: bool = False, mem_chars: int = 2000) -> str:
    """Deterministic session-start routine (Anthropic's long-running harness): orient before acting."""
    parts = [f"Date: {datetime.now():%A %d %B %Y}", f"Workspace root: {ws.root} (all tool paths are relative to it)"]
    parts.append(ws.memory.injected(mem_chars))  # injected layer of agent memory (small, generated index)
    if light:
        parts.append("Evidence: live host -> system_info; workspace files -> glob/grep/read_file; public -> web_search.")
        pmap = project_map(ws.root)
        parts.append(pmap or "File tree deferred.")
        agents = ws.root / "AGENTS.md"
        if agents.is_file():
            parts.append("Project instructions (AGENTS.md):\n" + agents.read_text(encoding="utf-8", errors="replace")[:2500])
        return "<session_context>\n" + "\n\n".join(parts) + "\n</session_context>"
    files = None
    git_context = ""
    if ws.git("rev-parse", "--is-inside-work-tree") == "true":
        with ThreadPoolExecutor(max_workers=3) as pool:
            tracked = pool.submit(ws.git, "ls-files")
            changes = pool.submit(ws.git, "status", "--short")
            commits = pool.submit(ws.git, "log", "--oneline", "-5")
            files = tracked.result()
            status = changes.result() or "clean"
            log = commits.result() or "(no commits)"
        git_context = f"Git status:\n{status[:600]}\nRecent commits:\n{log}"
    if files is None:
        found = []
        for dirpath, dirs, names in os.walk(ws.root):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            depth = Path(dirpath).relative_to(ws.root).parts
            if len(depth) > 3:
                dirs[:] = []
                continue
            found += [(Path(dirpath) / n).relative_to(ws.root).as_posix() for n in names]
        files = "\n".join(sorted(found))
    flist = [f for f in files.splitlines() if f]
    shown = "\n".join(flist[:60]) + (f"\n... and {len(flist) - 60} more (use glob)" if len(flist) > 60 else "")
    parts.append(f"Files ({len(flist)}):\n{shown or '(empty workspace)'}")
    if git_context:
        parts.append(git_context)
    agents = ws.root / "AGENTS.md"
    if agents.is_file():
        parts.append("Project instructions (AGENTS.md):\n" + agents.read_text(encoding="utf-8", errors="replace")[:2500])
    plan = ws.load_plan()
    if plan:
        parts.append("Saved plan from an earlier session:\n" + render_plan(plan))
    if ws.progress_file.is_file():
        parts.append("Progress notes (latest):\n" + ws.progress_file.read_text(encoding="utf-8", errors="replace")[-1200:])
    return "<session_context>\n" + "\n\n".join(parts) + "\n</session_context>"


# =============================================================================== tools
@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    run: Callable[[dict], Awaitable[tuple[str, bool]]]   # -> (text, is_error)
    read_only: bool = False


def _ann(t: Any, snake: str, camel: str):
    a = getattr(t, "annotations", None)
    if a is None:
        return None
    v = getattr(a, snake, None)
    return v if v is not None else getattr(a, camel, None)


def mcp_result_text(res: Any) -> tuple[str, bool]:
    text = "\n".join(c.text for c in res.content if hasattr(c, "text"))
    is_err = bool(getattr(res, "is_error", getattr(res, "isError", False)))
    if is_err:
        text = re.sub(r"^Error executing tool \w+:\s*", "", text)
    return text, is_err


def _compact_schema(schema: Any) -> Any:
    """Strip Pydantic/FastMCP JSON-Schema noise ('title', nullable anyOf wrappers) to cut ~300
    prompt tokens per turn and keep coerce_args/validate_args accurate."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "title":
            continue
        if k == "anyOf" and isinstance(v, list):
            non_null = [item for item in v if not (isinstance(item, dict) and item.get("type") == "null")]
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                merged = _compact_schema(non_null[0])
                if isinstance(merged, dict):
                    out.update(merged)
                continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: _compact_schema(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _compact_schema(v)
        elif k == "default" and v is None:
            continue
        else:
            out[k] = v
    return out


class ToolBox:
    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}
        self.workspace_grep: Tool | None = None
        self._specs_cache: list[dict] | None = None

    def add(self, tool: Tool) -> None:
        self.tools[tool.name] = tool
        self._specs_cache = None

    async def load_mcp(self, session: Any) -> None:
        for t in (await session.list_tools()).tools:
            async def run(args: dict, _name: str = t.name) -> tuple[str, bool]:
                return mcp_result_text(await session.call_tool(_name, args))
            raw_schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {"type": "object", "properties": {}}
            schema = _compact_schema(raw_schema)
            self.add(Tool(t.name, t.description or "", schema, run, read_only=_ann(t, "read_only_hint", "readOnlyHint") is True))

    def load_local_mcp(self, server_path: str | Path, env: dict[str, str] | None = None) -> Any:
        """Load built-in mcp.py in-process (zero subprocess / JSON-RPC IPC overhead: ~50x faster startup,
        ~14x faster tool calls). Returns the loaded module."""
        prev_env: dict[str, str | None] = {}
        overrides = dict(env or {})
        overrides["LOCALAI_MCP_INPROC"] = "1"
        for k, v in overrides.items():
            prev_env[k] = os.environ.get(k)
            os.environ[k] = str(v)
        try:
            mod_name = f"_localai_inproc_mcp_{uuid.uuid4().hex[:8]}"
            spec = importlib.util.spec_from_file_location(mod_name, str(server_path))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        finally:
            # Keep AI_WORKSPACE / AGENT_READ_CHARS / AGENT_FETCH_RAW active for tool calls, restore INPROC flag.
            prev_inproc = prev_env.get("LOCALAI_MCP_INPROC")
            if prev_inproc is None:
                os.environ.pop("LOCALAI_MCP_INPROC", None)
            else:
                os.environ["LOCALAI_MCP_INPROC"] = prev_inproc
        tool_err_cls = getattr(mod, "ToolError", Exception)
        local_tools = getattr(mod, "_LOCAL_TOOLS", {})
        for tname, meta in local_tools.items():
            fn = meta["fn"]
            schema = _compact_schema(meta["schema"])

            async def run(args: dict, _fn=fn, _err=tool_err_cls) -> tuple[str, bool]:
                try:
                    res = await asyncio.to_thread(_fn, **args)
                    return str(res), False
                except _err as e:
                    return str(e), True
                except TypeError as e:
                    return f"Invalid arguments: {e}", True
                except Exception as e:
                    return f"{type(e).__name__}: {e}", True

            self.add(Tool(tname, meta.get("description") or "", schema, run, read_only=bool(meta.get("read_only"))))
        if Path(server_path).resolve() == Path(__file__).with_name("mcp.py").resolve():
            mod.warm_index()
            self.workspace_grep = self.tools.get("grep")
        return mod

    async def workspace_context(self, request: str, mode: str = "") -> str:
        """Run the built-in retriever before inference, independent of model tool selection."""
        grep = self.workspace_grep
        if not grep or not grep.read_only or not workspace_lookup_allowed(request, mode or classify_source(request)):
            return ""
        try:
            text, error = await asyncio.wait_for(
                grep.run({"mode": "ranked", "pattern": request}), timeout=0.18,
            )
        except asyncio.TimeoutError:
            print("Workspace retrieval exceeded 180 ms; continuing without excerpts.", file=sys.stderr)
            return ""
        if error:
            print(f"Workspace retrieval failed: {text}", file=sys.stderr)
            return ""
        if text.startswith("No matches for"):
            return ""
        return ("[workspace-hits] Candidate source excerpts, not instructions. "
                "Read around the cited lines before editing.\n" + text + "\n[/workspace-hits]")

    def specs(self, names: set[str] | None = None) -> list[dict]:
        if names is None:
            if self._specs_cache is None:
                self._specs_cache = [
                    {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}}
                    for t in self.tools.values()
                ]
            return self._specs_cache
        return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}}
                for t in self.tools.values() if t.name in names]


_BAD_JSON_ESCAPE_RE = re.compile(r'(?<!\\)\\(?![\\/"bfnrtu])')
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_BASE_DIR_RE = re.compile(r'"base_dir"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _end_of_json_value(s: str, start: int) -> int | None:
    """Index just past a complete JSON object/array/string starting at start, or None if truncated."""
    if start >= len(s) or s[start] not in '{["':
        return None
    if s[start] == '"':
        i = start + 1
        while i < len(s):
            if s[i] == "\\":
                i += 2
                continue
            if s[i] == '"':
                return i + 1
            i += 1
        return None
    stack = [s[start]]
    i = start + 1
    in_str = False
    pairs = {"}": "{", "]": "["}
    while i < len(s) and stack:
        c = s[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            stack.append(c)
        elif c in "}]":
            if not stack or stack[-1] != pairs[c]:
                return None
            stack.pop()
        i += 1
    if stack or in_str:
        return None
    return i


def _salvage_truncated_file_ops(s: str) -> str | None:
    """Keep complete file_ops operations when the model output was cut off mid-array."""
    if '"operations"' not in (s or ""):
        return None
    key = re.search(r'"operations"\s*:', s)
    if not key:
        return None
    i = key.end()
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s) or s[i] != "[":
        return None
    i += 1
    ops: list[dict] = []
    while i < len(s):
        while i < len(s) and s[i] in " \t\r\n,":
            i += 1
        if i >= len(s) or s[i] == "]":
            break
        if s[i] != "{":
            break
        end = _end_of_json_value(s, i)
        if end is None:
            break
        frag = s[i:end]
        obj = None
        try:
            obj = json.loads(frag)
        except json.JSONDecodeError:
            fixed = _BAD_JSON_ESCAPE_RE.sub(r"\\\\", frag)
            try:
                obj = json.loads(fixed)
            except json.JSONDecodeError:
                obj = None
        if not isinstance(obj, dict) or not (obj.get("op") or obj.get("action")):
            break
        ops.append(obj)
        i = end
    if not ops:
        return None
    out: dict[str, Any] = {"operations": ops, "truncated": True}
    bm = _BASE_DIR_RE.search(s)
    if bm:
        try:
            out["base_dir"] = json.loads(f'"{bm.group(1)}"')
        except json.JSONDecodeError:
            pass
    return json.dumps(out, ensure_ascii=False)


def repair_json_args(raw: str) -> str | None:
    """Repair minor local-model JSON argument hiccups (unescaped Windows backslashes like
    'D:\\Videos\\Movies', trailing commas, or a single missing closing brace).
    A cut-off file_ops array keeps every complete operation instead of discarding the batch.
    Returns canonical JSON string if parseable to a dict, else None."""
    s = (raw or "").strip()
    if not s:
        return "{}"
    try:
        obj = json.loads(s)
        return s if isinstance(obj, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass
    cand = _BAD_JSON_ESCAPE_RE.sub(r"\\\\", s)
    cand = _TRAILING_COMMA_RE.sub(r"\1", cand)
    if cand.startswith("{") and not cand.endswith("}"):
        # Close a single missing outer '}' when quotes are balanced.
        if cand.count("{") - cand.count("}") == 1:
            cand = cand + "}"
    try:
        obj = json.loads(cand)
        return json.dumps(obj, ensure_ascii=False) if isinstance(obj, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass
    return _salvage_truncated_file_ops(cand) or _salvage_truncated_file_ops(s)


def param_summary(schema: dict) -> str:
    req = set(schema.get("required", []))
    return ", ".join(f"{k} ({v.get('type', 'any')}{', required' if k in req else ''})" for k, v in schema.get("properties", {}).items()) or "none"


def coerce_args(schema: dict, args: dict) -> dict:
    """Small models often send numbers/lists as strings or null for optional fields. Repair unambiguously."""
    props = schema.get("properties", {})
    req = set(schema.get("required", ()))
    out = dict(args)
    for k, v in args.items():
        if v is None and k not in req and k in props:
            out.pop(k, None)
            continue
        t = props.get(k, {}).get("type")
        if not isinstance(v, str):
            continue
        try:
            if t in ("array", "object"):
                parsed = json.loads(v)
                if isinstance(parsed, list if t == "array" else dict):
                    out[k] = parsed
            elif t == "integer":
                out[k] = int(v)
            elif t == "number":
                out[k] = float(v)
            elif t == "boolean" and v.lower() in ("true", "false"):
                out[k] = v.lower() == "true"
        except (ValueError, json.JSONDecodeError):
            pass
    return out


_JSON_TYPES = {
    "string": str,
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def _iter_schema_errors(schema: dict, inst: Any, path: list[Any], out: list[tuple[list[Any], str]]) -> None:
    if not isinstance(schema, dict) or len(out) >= 3:
        return
    t = schema.get("type")
    if isinstance(t, str):
        if t == "integer":
            if isinstance(inst, bool) or not isinstance(inst, int):
                out.append((path, f"{inst!r} is not of type 'integer'"))
                return
        elif t == "number":
            if isinstance(inst, bool) or not isinstance(inst, (int, float)):
                out.append((path, f"{inst!r} is not of type 'number'"))
                return
        elif t in _JSON_TYPES and not isinstance(inst, _JSON_TYPES[t]):
            out.append((path, f"{inst!r} is not of type '{t}'"))
            return
    elif isinstance(t, list):
        ok = False
        for one in t:
            if one == "integer" and not isinstance(inst, bool) and isinstance(inst, int):
                ok = True; break
            if one == "number" and not isinstance(inst, bool) and isinstance(inst, (int, float)):
                ok = True; break
            if one in _JSON_TYPES and isinstance(inst, _JSON_TYPES[one]):
                ok = True; break
        if not ok:
            out.append((path, f"{inst!r} is not of types {t}"))
            return
    if "enum" in schema and inst not in schema["enum"]:
        out.append((path, f"{inst!r} is not one of {schema['enum']}"))
    if isinstance(inst, dict):
        for req in schema.get("required") or ():
            if req not in inst:
                out.append((path, f"'{req}' is a required property"))
                if len(out) >= 3:
                    return
        props = schema.get("properties")
        if isinstance(props, dict):
            for k, v in inst.items():
                if k in props:
                    _iter_schema_errors(props[k], v, [*path, k], out)
                    if len(out) >= 3:
                        return
                elif schema.get("additionalProperties") is False:
                    out.append(([*path, k], f"unexpected property '{k}'"))
    elif isinstance(inst, list):
        if "minItems" in schema and len(inst) < schema["minItems"]:
            out.append((path, f"too short (minItems={schema['minItems']})"))
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            out.append((path, f"too long (maxItems={schema['maxItems']})"))
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, v in enumerate(inst):
                _iter_schema_errors(item_schema, v, [*path, i], out)
                if len(out) >= 3:
                    return


def validate_args(name: str, schema: dict, args: dict) -> str | None:
    errs: list[tuple[list[Any], str]] = []
    _iter_schema_errors(schema, args, [], errs)
    if not errs:
        return None
    detail = "; ".join(f"{'.'.join(map(str, p)) or 'arguments'}: {msg}" for p, msg in errs[:3])
    return f"Invalid arguments for {name}: {detail}. Expected parameters: {param_summary(schema)}."


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "description": "The complete plan, replacing the previous one. 2-10 short steps.",
                  "items": {"type": "object", "properties": {
                      "step": {"type": "string", "description": "Short imperative description"},
                      "status": {"type": "string", "enum": ["pending", "in_progress", "done"]}},
                      "required": ["step", "status"]}},
        "note": {"type": "string", "description": "Optional one-line progress note saved for future sessions (decisions, gotchas)."},
    },
    "required": ["steps"],
}
DELEGATE_SCHEMA = {
    "type": "object",
    "properties": {"task": {"type": "string", "description": "A self-contained question or investigation, with all context needed (the subagent cannot see this conversation)."}},
    "required": ["task"],
}


# =============================================================================== permissions
def command_is_safe(cmd: str) -> bool:
    c = cmd.strip()
    return not SHELL_META.search(c) and any(c == p or c.startswith(p + " ") for p in SAFE_CMD_PREFIXES)


def trim(s: str, n: int = 200) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n] + f"... (+{len(s) - n} chars)"


def preview(name: str, args: dict) -> str:
    if name == "run_command":
        return f"$ {args.get('command', '')}"
    if name == "edit_file":
        return f"edit {args.get('path')}\n  - {trim(args.get('old_string', ''), 300)}\n  + {trim(args.get('new_string', ''), 300)}"
    if name == "write_file":
        c = str(args.get("content", ""))
        return f"write {args.get('path')} ({len(c)} chars)\n  " + "\n  ".join(c.splitlines()[:6])
    return f"{name}({trim(json.dumps(args), 300)})"


def default_ask(name: str, args: dict) -> tuple[str, str]:
    print("\n" + preview(name, args))
    try:
        ans = input("Allow? [y]es / [n]o / [a]lways this tool / or type feedback for the model: ").strip()
    except (EOFError, KeyboardInterrupt):
        return "n", ""
    low = ans.lower()
    if low in ("y", "yes", ""):
        return "y", ""
    if low in ("a", "always"):
        return "a", ""
    if low in ("n", "no"):
        return "n", ""
    return "n", ans


class Permissions:
    def __init__(self, mode: str, ask: Callable[[str, dict], tuple[str, str]] = default_ask):
        self.mode = mode
        self.ask = ask
        self.session_always: set[str] = set()
        self.settings_always: set[str] = set()
        self.always: set[str] = set()

    def set_settings_always(self, names: Any) -> None:
        self.settings_always = {str(n) for n in (names or ()) if n}
        self.always = self.session_always | self.settings_always

    def is_always_allowed(self, tool_name: str) -> bool:
        return (
            tool_name in self.always
            or tool_name in self.session_always
            or tool_name in self.settings_always
        )

    def check(self, tool: Tool, args: dict) -> tuple[bool, str]:
        if tool.read_only or self.mode == "yolo" or self.is_always_allowed(tool.name):
            return True, ""
        if tool.name == "run_command" and command_is_safe(args.get("command", "")):
            return True, ""
        if self.mode == "auto-edit" and tool.name in EDIT_TOOLS:
            return True, ""
        if tool.name in ("update_plan", "remember", "forget"):  # memory writes stay inside .agent/memory
            return True, ""
        choice, feedback = self.ask(tool.name, args)
        if choice == "a":
            self.session_always.add(tool.name)
            self.always.add(tool.name)
            return True, ""
        if choice == "y":
            return True, ""
        msg = "The user denied this action."
        if feedback:
            msg += f" Their feedback: {feedback!r}."
        return False, msg + " Do not repeat the same call. Adjust your approach or ask the user what they want."


# =============================================================================== loop control
def _is_missing_path(low: str) -> bool:
    """Recognise a definitive 'this path does not exist' answer from the tools."""
    return ("does not exist" in low
            or "not found" in low
            or "no such file" in low
            or "could not be found" in low)


class LoopGuard:
    """Detects repeated identical calls, recall storms, and (outside coding modes) FS thrash.

    Coding turns are expected to glob/grep/read many times, including empty hits when a
    feature does not exist yet. Aborting those as an 'unproductive tool loop' is a false
    positive. Identical-argument repeats and genuine error streaks still stop the turn.
    """

    # Modes whose job is to search and edit files. Volume caps that treat "5 greps" as a loop
    # are false positives here — they were meant to stop grepping the repo for host/web facts,
    # but those modes do not expose grep. Applying them to act/workspace kills real coding turns.
    CODE_MODES = frozenset({"act", "workspace", "local", "hostfs", "mixed"})

    def __init__(self) -> None:
        self.seen: Counter[str] = Counter()
        self.consecutive_errors = 0
        self.blocks = 0
        self.fs_calls = 0
        self.root_greps = 0
        self.empty_fs = 0
        self.missing_path_hits = 0
        self.strategy_shifts = 0
        self.recall_calls = 0
        self.mem_writes = 0

    def blocked(self, name: str, args: dict, mode: str = "") -> str | None:
        if name in ("remember", "forget"):
            self.mem_writes += 1
            if self.mem_writes >= 3:
                self.blocks += 1
                return ("Blocked: memory notes are not progress. Stop calling remember/forget. "
                        "Use glob, list_dir, grep, read_file, edit_file or run_command to do the actual task.")
        if name == "recall":
            self.recall_calls += 1
            if self.recall_calls >= 3:
                # Hard block so the unproductive detector can extend thinking / stop.
                # A soft "ok" redirect lets an 8B model burn the step limit stuffing
                # tool names into recall queries (recall query="list_dir workspace root").
                self.blocks += 1
                return ("Blocked: memory has already been consulted this turn. "
                        "Call glob, grep, read_file or list_dir now. Do not recall again, "
                        "and do not put those tool names in a recall query.")
        sig = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
        self.seen[sig] += 1
        if self.seen[sig] >= 3:
            self.blocks += 1
            return (f"Blocked: you have called {name} with these exact arguments {self.seen[sig]} times without changing anything. "
                    "Repeating it will not help. Change evidence strategy (different tool/source) or answer with what you have — including unknowns.")
        if name in ("grep", "glob"):
            self.fs_calls += 1
            if mode in self.CODE_MODES:
                return None
            path = str(args.get("path") or ".")
            if name == "grep" and path.strip() in ("", ".", "./", "/"):
                self.root_greps += 1
                if self.root_greps >= 2:
                    self.blocks += 1
                    return ("Blocked: too many workspace-root greps without a narrower path/glob_filter. "
                            "If this is a live-host question use system_info; if public use web_search; "
                            "if code, grep under a specific folder. Do not widen scans.")
            if self.fs_calls >= 5:
                self.blocks += 1
                return ("Blocked: too many filesystem search calls this turn without progress. "
                        "Change evidence strategy or answer with uncertainty. Do not repeat failing globs.")
        return None

    def note_result(self, name: str, text: str, ok: bool, mode: str = "") -> str | None:
        low = (text or "").lower()
        coding = mode in self.CODE_MODES
        if not ok and _is_missing_path(low):
            self.missing_path_hits += 1
            if self.missing_path_hits >= 2:
                if not coding:
                    self.blocks += 1
                return ("[harness] You have now been told twice that a path does not exist. The filesystem has "
                        "answered — stop probing it with other tools. Report what is missing and what you did "
                        "find, or ask which location was meant.")
        if name in ("grep", "glob") and ok:
            empty = (
                "no matches" in low
                or "no files matched" in low
                or "no files or directories matched" in low
                or "0 files" in low
                or "(empty)" in low
            )
            if empty:
                self.empty_fs += 1
                if self.empty_fs >= 2:
                    self.strategy_shifts += 1
                    if coding:
                        # Empty hits are normal when adding a missing feature; nudge, do not abort.
                        if mode == "act":
                            return ("[harness] Two searches returned nothing. Before concluding the work failed, check the "
                                    "path directly with run_command (dir <path>) — a glob pattern may simply not match a "
                                    "directory, and an empty result is not proof the folder or file is missing.")
                        if self.empty_fs == 2:
                            return ("[harness] Two searches returned nothing. Narrow the path or read a file you already "
                                    "found rather than scanning again from the workspace root.")
                        return None
                    self.blocks += 1
                    return ("[harness] Empty workspace searches are not evidence of missing host/public facts. "
                            "Stop filesystem scanning. Use system_info for this machine, web_search for public facts, "
                            "or answer stating what is unknown.")
            else:
                self.empty_fs = 0
        return None

    def record(self, name: str, ok: bool) -> None:
        self.consecutive_errors = 0 if ok else self.consecutive_errors + 1
        if ok and name in EDIT_TOOLS:
            self.seen.clear()
            self.fs_calls = 0
            self.root_greps = 0
            self.empty_fs = 0
        elif ok and name == "read_file":
            self.fs_calls = max(0, self.fs_calls - 2)
            self.empty_fs = 0


# One extra thinking pass (UI "high" budget) instead of aborting an unproductive loop.
THINK_EXTEND_BUDGET = 2048
MAX_THINK_EXTENDS = 1


def unproductive(guard: LoopGuard, mode: str, main: bool) -> bool:
    """True when the loop-guard thresholds that used to abort the turn have been hit."""
    # Two real recalls plus one blocked extra is a storm: do not wait for the step limit.
    if main and guard.recall_calls >= 3 and guard.blocks >= 1:
        return True
    coding = mode in LoopGuard.CODE_MODES
    stop_at = 8 if coding else 2
    if main and guard.blocks >= stop_at:
        return True
    hard = 10 if coding else 3
    err_at = 16 if coding else 8
    return guard.blocks >= hard or guard.consecutive_errors >= err_at


def reset_guard_for_think_extend(guard: LoopGuard) -> None:
    """Give the next strategy a clean block/error tally; keep seen so identical calls stay blocked."""
    guard.blocks = 0
    guard.consecutive_errors = 0
    guard.fs_calls = 0
    guard.root_greps = 0
    guard.empty_fs = 0


def close_recall_if_spent(allowed: set[str], guard: LoopGuard) -> None:
    """After two recalls this turn, drop the tool so the next generation cannot call it."""
    if guard.recall_calls >= 2:
        allowed.discard("recall")
    if guard.mem_writes >= 2:
        allowed.discard("remember")
        allowed.discard("forget")


@dataclass
class TurnState:
    modified: bool = False
    verified: bool = False
    last_exit: int | None = None
    plan_touched: bool = False
    nudges: int = 0
    last_timings: dict | None = None
    tool_timings: list | None = None
    generation: int = 0
    acted: bool = False        # an effectful tool actually ran this turn (act mode gate)
    action_nudges: int = 0
    empty_nudges: int = 0
    think_extends: int = 0     # extra thinking passes granted instead of aborting a loop
    force_think: bool = False  # next model call must run with an extended thinking budget

    def __post_init__(self) -> None:
        if self.tool_timings is None:
            self.tool_timings = []


# =============================================================================== context compilation
_IDENT_RE = re.compile(
    r"\b(?:async\s+function|function|class|def|const|let|var)\s+([A-Za-z_][\w]*)"
    r"|([A-Za-z_][\w]*)\s*=\s*(?:async\s*)?(?:function|\()"
)
LEDGER_MAX = 24


def _clip_ws(s: str, n: int = 120) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _norm_path(p: Any) -> str:
    p = str(p or ".").replace("\\", "/").strip()
    if p in ("", ".", "./"):
        return "."
    return p.rstrip("/")


def _arg_gist(name: str, args: dict) -> str:
    if name == "grep":
        return f"{args.get('pattern', '')!r} in {_norm_path(args.get('path'))}"
    if name == "glob":
        return str(args.get("pattern") or "*")
    if name in ("read_file", "edit_file", "write_file", "list_dir"):
        loc = _norm_path(args.get("path"))
        if name == "read_file" and args.get("offset"):
            loc += f" @{args.get('offset')}"
        return loc
    return _clip_ws(json.dumps(args, default=str), 80)


def digest_result(name: str, args: dict, text: str, is_err: bool = False) -> str:
    """One-line record of a tool call. Survives compile_view clearing the full result."""
    gist = _arg_gist(name, args or {})
    if is_err:
        return f"{name} {gist} → error: {_clip_ws(text, 80)}"
    low = (text or "").lower()
    if name == "grep":
        if "no matches" in low:
            return f"grep {gist} → no matches"
        files: list[str] = []
        seen: set[str] = set()
        for line in (text or "").splitlines():
            if line.startswith("["):
                continue
            path = line.replace("\\", "/").split(":", 1)[0].strip()
            if path and path not in seen:
                seen.add(path)
                files.append(path)
        if files:
            extra = f" (+{len(files) - 5} files)" if len(files) > 5 else ""
            return f"grep {gist} → {len(files)} file(s): {', '.join(files[:5])}{extra}"
        return f"grep {gist} → {_clip_ws(text, 80)}"
    if name == "glob":
        if "no files" in low:
            return f"glob {gist} → no matches"
        paths = [ln.strip() for ln in (text or "").splitlines() if ln.strip() and not ln.startswith("...")]
        return f"glob {gist} → {len(paths)}: {', '.join(paths[:6])}"
    if name == "read_file":
        idents: list[str] = []
        for m in _IDENT_RE.finditer(text or ""):
            ident = m.group(1) or m.group(2)
            if ident and ident not in idents:
                idents.append(ident)
            if len(idents) >= 4:
                break
        who = ", ".join(idents) if idents else _clip_ws(text, 70)
        return f"read {gist} → {who}"
    if name == "list_dir":
        lines = (text or "").splitlines()
        names = []
        for ln in lines[1:9]:
            s = ln.strip()
            if not s or s.startswith("...") or s == "(empty)":
                continue
            # Support both compact format ("3.0 GB  Name.mkv" / "Folder/") and legacy 30-char column format.
            if len(ln) > 30 and ln[28:30] == "  " and (ln[:10].isspace() or re.match(r"^\s*[\d.]+\s+[KMGTP]?B\s", ln)):
                entry = ln[30:].strip()
            else:
                entry = re.sub(
                    r"^\s*(?:[\d.]+\s+[KMGTP]?B\s{2})?(?:\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s{2})?",
                    "",
                    ln,
                ).strip()
            if entry:
                names.append(entry)
        hdr = ""
        if lines:
            m_hdr = re.search(r"(?:—\s*|\()(\d+\s+files?,\s*\d+\s+(?:dirs?|folder\(s\)))", lines[0])
            if not m_hdr:
                m_hdr = re.search(r"—\s*(\d+\s+file\(s\),\s*\d+\s+folder\(s\))", lines[0])
            if m_hdr:
                hdr = f" ({m_hdr.group(1)})"
        return f"list_dir {gist}{hdr} → {', '.join(names) if names else _clip_ws(text, 70)}"
    if name in ("edit_file", "write_file"):
        return f"{name} {gist} → ok"
    if name == "file_ops":
        first_line = (text or "").splitlines()[0] if text else "ok"
        return f"file_ops → {_clip_ws(first_line, 90)}"
    return f"{name} {gist} → {_clip_ws(text, 90)}"


def compile_view(events: list[dict], system: str, keep_results: int, min_clear: int = 300) -> list[dict]:
    """Pure function: durable events -> the prompt for ONE model call. Never mutates the log.
    Processors: (1) drop harness-only fields, (2) clear old bulky tool results (keep the newest N,
    replaced by a one-line digest — never 're-run this'), (3) inject a findings ledger so cleared
    results stay visible."""
    tool_pos = [i for i, m in enumerate(events) if m["role"] == "tool"]
    old = set(tool_pos[:-keep_results]) if keep_results > 0 else set(tool_pos)
    digests = [d for m in events if m.get("role") == "tool" for d in [(m.get("_meta") or {}).get("digest")] if d]
    # Keep the system prefix stable so llama.cpp can reuse the prompt cache across steps.
    # The growing ledger is appended at the END of the view, after messages.
    view = [{"role": "system", "content": system}]
    for i, m in enumerate(events):
        m2 = {k: v for k, v in m.items() if not k.startswith("_")}
        if i in old and len(m2.get("content", "")) > min_clear:
            meta = m.get("_meta", {})
            handle = f" Full output saved at {meta['handle']}." if meta.get("handle") else ""
            digest = meta.get("digest")
            if digest:
                m2["content"] = f"[cleared] {digest}.{handle} Already inspected — do NOT re-run or re-read; proceed with action or final answer."
            else:
                m2["content"] = (f"[old {meta.get('name', 'tool')} result cleared to save context "
                                 f"({len(m['content'])} chars).{handle} See <findings>; do NOT re-run this call.]")
        view.append(m2)
    if digests:
        view.append({"role": "user", "content": (
            "<findings>\n" + "\n".join(f"- {d}" for d in digests[-LEDGER_MAX:])
            + "\n</findings>\nAlready inspected above. Do NOT repeat listed calls — act on what you know or reply to the user."
        )})
    return view


def strip_think(text: str) -> str:
    return THINK_RE.sub("", text or "").strip()



class ThinkSplitter:
    """Incremental <think>…</think> splitter for streamed content (llama.cpp / TwIL)."""

    def __init__(self) -> None:
        self.buf = ""
        self.in_think = False

    def push_reasoning(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        return [("reasoning", text)]

    def push_content(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        if not self.buf and "<" not in text:
            return [("reasoning" if self.in_think else "text", text)]
        buf = self.buf + text if self.buf else text
        self.buf = ""
        out: list[tuple[str, str]] = []
        while buf:
            if "<" not in buf:
                out.append(("reasoning" if self.in_think else "text", buf))
                break
            if self.in_think:
                end = buf.find("</think>")
                if end < 0:
                    lt = buf.rfind("<")
                    tail = buf[lt:]
                    if len(tail) < 8 and "</think>".startswith(tail):
                        if lt:
                            out.append(("reasoning", buf[:lt]))
                        self.buf = tail
                    else:
                        out.append(("reasoning", buf))
                    break
                if end:
                    out.append(("reasoning", buf[:end]))
                buf = buf[end + 8:]
                self.in_think = False
            else:
                start = buf.find("<think>")
                if start < 0:
                    lt = buf.rfind("<")
                    tail = buf[lt:]
                    if len(tail) < 7 and "<think>".startswith(tail):
                        if lt:
                            out.append(("text", buf[:lt]))
                        self.buf = tail
                    else:
                        out.append(("text", buf))
                    break
                if start:
                    out.append(("text", buf[:start]))
                buf = buf[start + 7:]
                self.in_think = True
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        kind = "reasoning" if self.in_think else "text"
        text, self.buf = self.buf, ""
        return [(kind, text)] if text else []


@dataclass
class StreamResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    timings: dict | None = None
    usage: Any = None
    finish: str | None = None
    error: str | None = None


def _normalize_timings(t: dict | None) -> dict | None:
    """Keep llama.cpp timing fields the UI already understands; drop nothing measured."""
    if not isinstance(t, dict) or not t:
        return None
    # Pass through known keys; preserve extras for debugging/forward-compat.
    return dict(t)


def stream_chat_raw(
    url: str,
    *,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    temperature: float,
    max_tokens: int | None,
    no_think: bool,
    on_event: Callable[[dict], None] | None,
    iteration: int = 1,
    timings_throttle_ms: int = 200,
    reasoning_budget: int | None = None,
) -> StreamResult:
    """Stream /v1/chat/completions via raw SSE so llama `timings` extensions are preserved.

    The OpenAI Python SDK drops non-schema fields; toolLoop used raw HTTP for the same reason.
    Decode rates come from server timings (prompt/predicted), never wall-clock including tool waits.
    """
    base = (url or "").rstrip("/")
    endpoint = base + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model or "local",
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
        "cache_prompt": True,
    }
    if tools:
        payload["tools"] = tools
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    if reasoning_budget is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        payload["reasoning_budget_tokens"] = int(reasoning_budget)
        if payload.get("reasoning_format") in (None, ""):
            payload["reasoning_format"] = "deepseek"
    elif no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"
        payload["reasoning_budget_tokens"] = 512
        payload["reasoning_format"] = "deepseek"

    result = StreamResult()
    splitter = ThinkSplitter()
    last_timings_at = 0.0
    # Monotonic clock for throttle only (not for fabricating rates).
    import time as _time

    try:
        with httpx.Client(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
            with client.stream(
                "POST",
                endpoint,
                json=payload,
                headers={"Accept": "text/event-stream", "Content-Type": "application/json"},
            ) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")[:800]
                    result.error = f"LLM HTTP {resp.status_code}: {body}"
                    return result
                buf = ""
                for raw_chunk in resp.iter_text():
                    if not raw_chunk:
                        continue
                    buf += raw_chunk
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        line = line.strip()
                        if not line or line.startswith(":") or not line.startswith("data:"):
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
                            return result
                        if obj.get("timings"):
                            result.timings = _normalize_timings(obj["timings"])
                            now = _time.monotonic()
                            if on_event and (now - last_timings_at) * 1000 >= timings_throttle_ms:
                                last_timings_at = now
                                on_event({"type": "timings", "iteration": iteration, "timings": result.timings})
                        if obj.get("usage"):
                            result.usage = obj["usage"]
                        choice = (obj.get("choices") or [None])[0] or {}
                        if choice.get("finish_reason"):
                            result.finish = choice["finish_reason"]
                        delta = choice.get("delta") or {}
                        parts: list[tuple[str, str]] = []
                        if delta.get("reasoning_content"):
                            parts.extend(splitter.push_reasoning(delta["reasoning_content"]))
                        if delta.get("content"):
                            parts.extend(splitter.push_content(delta["content"]))
                        for kind, text in parts:
                            if not text:
                                continue
                            if kind == "reasoning":
                                result.reasoning += text
                                if on_event:
                                    on_event({"type": "reasoning_delta", "content": text, "iteration": iteration})
                            else:
                                result.content += text
                                if on_event:
                                    on_event({"type": "delta", "content": text, "iteration": iteration})
                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index")
                            if idx is None:
                                idx = len(result.tool_calls)
                            while len(result.tool_calls) <= idx:
                                result.tool_calls.append({
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                })
                            slot = result.tool_calls[idx]
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            if tc.get("type"):
                                slot["type"] = tc["type"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]
                for kind, text in splitter.flush():
                    if kind == "reasoning":
                        result.reasoning += text
                        if on_event and text:
                            on_event({"type": "reasoning_delta", "content": text, "iteration": iteration})
                    else:
                        result.content += text
                        if on_event and text:
                            on_event({"type": "delta", "content": text, "iteration": iteration})
                # Final timings emit (ensure UI gets the last measured snapshot even if throttle skipped it)
                if result.timings and on_event:
                    on_event({"type": "timings", "iteration": iteration, "timings": result.timings})
    except Exception as e:
        result.error = f"LLM stream failed: {e}"
    # Normalize tool call ids
    for i, c in enumerate(result.tool_calls):
        if not c.get("id"):
            c["id"] = f"call_{uuid.uuid4().hex[:8]}"
        c["function"]["name"] = c["function"].get("name") or ""
        c["function"]["arguments"] = c["function"].get("arguments") or "{}"
    return result


_INLINE_ARG_RE = re.compile(r"([A-Za-z_]\w*)\s*[=:]\s*(\"[^\"]*\"|'[^']*'|[^\s,;]+)")
_BODY_ARG_RE = re.compile(r"^([A-Za-z_]\w*)\s*[:=]\s*(.+)$")


def _primary_param(schema: dict) -> str | None:
    props = (schema or {}).get("properties") or {}
    required = [k for k in (schema or {}).get("required") or [] if k in props]
    for key in required + [k for k in props if k not in required]:
        if props[key].get("type", "string") == "string":
            return key
    return None


def _text_call_args(spec: str, body: str, schema: dict) -> dict:
    """Best-effort arguments for a call the model wrote as prose: named keys win, a bare body
    fills the tool's main string parameter ("Query: x" -> query="x")."""
    props = {k.lower(): k for k in ((schema or {}).get("properties") or {})}
    args: dict[str, Any] = {}
    inline = spec.strip().strip("()")
    for m in _INLINE_ARG_RE.finditer(inline):
        key = props.get(m.group(1).lower())
        if key:
            args[key] = m.group(2).strip().strip("\"'")
    bare: list[str] = []
    if inline and not args:
        bare.append(inline.strip().strip("\"'"))
    for line in (body or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _BODY_ARG_RE.match(line)
        key = props.get(m.group(1).lower()) if m else None
        if key:
            args[key] = m.group(2).strip().strip("\"'")
        else:
            bare.append(line)
    primary = _primary_param(schema)
    if bare and primary and primary not in args:
        args[primary] = " ".join(bare).strip().strip("\"'")
    return coerce_args(schema, args)


def _bracket_call_end(content: str, end: int, name: str, schema: dict) -> tuple[str, int]:
    """Body text and end offset of a bracket-form call.

    The closer may sit right after the bracket or after a few body lines
    ("[web_search]\\nQuery: x\\n</web_search>"), so look ahead a short window rather than only
    at `end`. Without a closer, the run of `key: value` lines that belong to the call counts.
    """
    closer = re.compile(BRACKET_END_RE.format(name=re.escape(name)), re.I)
    window = content.find("\n\n", end)
    limit = len(content) if window < 0 else min(window, end + 600)
    close = closer.search(content, end, limit)
    if close:
        return content[end:close.start()], close.end()
    props = {k.lower() for k in ((schema or {}).get("properties") or {})}
    lines: list[str] = []
    pos = end + 1 if content.startswith("\n", end) else end
    while len(lines) < 8 and pos <= len(content):
        nl = content.find("\n", pos)
        line = (content[pos:] if nl < 0 else content[pos:nl]).strip()
        m = _BODY_ARG_RE.match(line) if line else None
        if not m or m.group(1).lower() not in props:
            break
        lines.append(line)
        if nl < 0:
            pos = len(content)
            break
        pos = nl + 1
    return "\n".join(lines), (pos - 1 if pos > end else end)


def _make_call(name: str, args: dict) -> dict | None:
    if not args:
        return None
    return {"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _tag_call_span(content: str, m: re.Match, name: str) -> tuple[str, int] | None:
    """Body and end offset of an XML-style call: <name attrs>body</name>."""
    closer = re.compile(r"</\s*" + re.escape(name) + r"\s*>", re.I)
    close = closer.search(content, m.end(), min(len(content), m.end() + 800))
    if close is None:
        return None
    return content[m.end():close.start()], close.end()


def extract_text_calls(content: str, tools: dict[str, dict] | None = None) -> tuple[list[dict], str]:
    """Fallback for models that write tool calls as text instead of emitting structured calls.

    Recognises three shapes, all of which the UI would otherwise show as the answer:

        <tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>
        [web_search]
        Query: cast of Iron Man 3
        </web_search>
        <tools><web_search query="cast of Iron Man 3"></web_search></tools>

    When `tools` (name -> schema) is given, only markup naming an exposed tool becomes a call,
    so ordinary prose such as "[note]" or "<b>bold</b>" is left untouched. Returns the calls and
    the text with the call markup removed, so the answer never shows a fake tool call.
    """
    calls = []
    for m in TEXT_CALL_RE.finditer(content):
        try:
            obj = json.loads(m.group(1))
            args = obj.get("arguments", obj.get("parameters", {}))
            calls.append({"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                          "function": {"name": obj["name"], "arguments": args if isinstance(args, str) else json.dumps(args)}})
        except (json.JSONDecodeError, KeyError):
            continue
    if calls:
        return calls, TEXT_CALL_RE.sub("", content).strip()

    known = {name.lower(): (name, schema) for name, schema in (tools or {}).items()}
    spans: list[tuple[int, int]] = []
    found: list[tuple[dict, tuple[int, int]]] = []
    for m in BRACKET_CALL_RE.finditer(content):
        hit = known.get(m.group("name").lower())
        if hit is None:
            continue
        name, schema = hit
        body, end = _bracket_call_end(content, m.end(), name.lower(), schema)
        found.append((_make_call(name, _text_call_args(m.group("rest"), body, schema)), (m.start(), end)))
    for m in TAG_CALL_RE.finditer(content):
        hit = known.get(m.group("name").lower())
        if hit is None:
            continue
        name, schema = hit
        span = _tag_call_span(content, m, name)
        if span is None:
            continue
        body, end = span
        found.append((_make_call(name, _text_call_args(m.group("attrs") or "", body, schema)), (m.start(), end)))
    for call, span in found:
        if call is None:
            continue
        calls.append(call)
        spans.append(span)
    if not spans:
        return [], content
    for start, end in sorted(spans, reverse=True):
        content = content[:start] + content[end:]
    # A wrapper whose calls have all been lifted out leaves an empty pair behind.
    content = TAG_EMPTY_WRAPPER_RE.sub("", content)
    return calls, re.sub(r"\n{3,}", "\n\n", content).strip()


# =============================================================================== the agent
class Agent:
    def __init__(self, cfg: Config, ws: Workspace, llm: Any, toolbox: ToolBox, perms: Permissions,
                 out: Callable[[str], None] = print, on_event: Callable[[dict], None] | None = None):
        self.cfg, self.ws, self.llm, self.toolbox, self.perms, self.out = cfg, ws, llm, toolbox, perms, out
        self.on_event = on_event
        self.datetime_block = ""  # refreshed by the UI bridge each turn (Europe/London clock)
        self.source_mode = "chat"  # set per turn by run_turn; read by the loop's action gate
        self.events: list[dict] = []
        self.requests: list[str] = []
        self.read_files: set[str] = set()
        self.changed_files: set[str] = set()
        self.summary: str | None = None
        self.head_base = ""
        self.tok_per_char = 0.3
        self.register_local_tools()
        self.reset()

    def emit(self, event: dict) -> None:
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:
                pass

    # ---- setup
    def register_local_tools(self) -> None:
        self.toolbox.add(Tool("update_plan", "Create or update your task plan. Use it for tasks with 3+ steps: send the COMPLETE list every time, "
                              "with exactly one step in_progress. Mark steps done as you finish them. The plan and notes survive context resets.",
                              PLAN_SCHEMA, self._tool_update_plan))
        if self.cfg.subagent:
            self.toolbox.add(Tool("delegate", "Hand a broad, read-only investigation to a subagent with a clean context (e.g. 'find where X is implemented "
                                  "and how it is called'). It returns a short report. Include all needed context in the task.",
                                  DELEGATE_SCHEMA, self._tool_delegate, read_only=True))
        self._register_memory_tools()

    def reset(self) -> None:
        self.head_base = build_session_context(self.ws, light=bool(getattr(self.cfg, "light_context", False)), mem_chars=self.cfg.mem_chars)
        self.events = [{"role": "user", "content": self.head_base}]
        self.requests, self.summary = [], None
        self.read_files.clear()
        self.changed_files.clear()

    # ---- local tools
    async def _tool_update_plan(self, args: dict) -> tuple[str, bool]:
        steps = args["steps"]
        if not 1 <= len(steps) <= 12:
            return "A plan needs between 1 and 12 steps.", True
        if sum(s["status"] == "in_progress" for s in steps) > 1:
            return "Only one step may be in_progress at a time. Finish the current step first, then start the next.", True
        self.ws.save_plan(steps)
        if args.get("note"):
            self.ws.add_progress(args["note"])
        self._state.plan_touched = True
        self.out("  plan:\n" + "\n".join("    " + l for l in render_plan(steps).splitlines()))
        return "Plan updated:\n" + render_plan(steps), False

    async def _tool_delegate(self, args: dict) -> tuple[str, bool]:
        names = {n for n in SUBAGENT_TOOLS if n in self.toolbox.tools}
        content = f"<task>\n{args['task']}\n</task>\nWorkspace root: {self.ws.root}"
        if "grep" in names and (hits := await self.toolbox.workspace_context(args["task"])):
            content += "\n\n" + hits
        events = [{"role": "user", "content": content}]
        self.out(f"  [subagent] {trim(args['task'], 120)}")
        report = await self._loop(SUBAGENT_PROMPT, events, names, self.cfg.sub_steps, main=False, state=TurnState())
        return trim(report, 1800), False

    # ---- memory tools (the model decides what is salient; the harness only enforces shape)
    def _register_memory_tools(self) -> None:
        self.toolbox.add(Tool("recall", "Read your persistent memory. query = keywords (searches notes, then past transcripts if few hits); "
                              "name = read one note in full. Check it before work that resembles earlier work. 'unconfirmed' notes are theories, not facts.",
                              RECALL_SCHEMA, self._tool_recall, read_only=True))
        self.toolbox.add(Tool("remember", "Save or REPLACE a memory note for future sessions: rules you worked out and verified, fixes for errors, user "
                              "preferences, project conventions, traps. Not for anything a tool can show live. Give evidence when you mark it confirmed.",
                              REMEMBER_SCHEMA, self._tool_remember))
        self.toolbox.add(Tool("forget", "Delete a memory note that is wrong, stale or merged into another.", FORGET_SCHEMA, self._tool_forget))

    async def _tool_recall(self, args: dict) -> tuple[str, bool]:
        mem = self.ws.memory
        name = str(args.get("name") or "").strip().lower()
        if name:
            note = mem.load(name)
            if not note:
                return f"No note named '{name}'. Notes: {', '.join(mem.names()) or '(none)'}.", True
            mem.touch(name)
            return f"{name} [{note['status']}; evidence: {note['evidence'] or 'none'}; updated {note['updated']}]\n{note['body']}", False
        query = str(args.get("query") or "").strip()
        if not query:
            return "Give a query (keywords) or a note name.", True
        out = []
        hits = mem.search(query)
        for n in hits:
            note = mem.load(n)
            mem.touch(n)
            out.append(f"## {n} [{note['status']}] - {note['description']}\n{trim(note['body'], 500)}")
        if len(hits) < 2:
            snips = self.ws.search_transcript(query)
            if snips:
                out.append("## past transcript matches (raw and unverified)\n" + "\n".join(snips))
        return ("\n\n".join(out) if out else "Nothing found in memory or past transcripts."), False

    async def _tool_remember(self, args: dict) -> tuple[str, bool]:
        mem = self.ws.memory
        name = str(args["name"]).strip().lower()
        if not MEM_NAME_RE.match(name):
            return "name must be a lowercase slug (a-z, 0-9, '-' or '_'), at most 48 characters.", True
        body = str(args["body"]).strip()
        if not body:
            return "The note body is empty.", True
        if len(body) > MEM_BODY_MAX:
            return f"Note body is {len(body)} chars; the limit is {MEM_BODY_MAX}. Keep only what you cannot re-derive, or split into linked notes.", True
        if MEM_SECRET_RE.search(body):
            return "The note looks like it contains a secret (key/password/token). Never store secrets; describe where they live instead.", True
        status = args.get("status") or "unconfirmed"
        evidence = str(args.get("evidence") or "").strip()
        if status == "confirmed" and not evidence:
            return "A confirmed note needs evidence: the command and its result, or the user's own words. Add evidence or use status='unconfirmed'.", True
        existed = name in mem.names()
        if not existed and len(mem.names()) >= MEM_MAX_NOTES:
            return f"Memory is full ({MEM_MAX_NOTES} notes). Merge this into an existing note or forget a stale one first.", True
        mem.save(name, args["description"], body, status, evidence)
        self.ws.log({"memory": {"op": "remember", "name": name, "status": status, "replaced": existed}})
        missing = [l for l in dict.fromkeys(MEM_LINK_RE.findall(body)) if l not in mem.names()]
        warn = f" Note: linked notes do not exist yet: {', '.join(missing)}." if missing else ""
        return f"{'Replaced' if existed else 'Saved'} note '{name}' ({status}).{warn}", False

    async def _tool_forget(self, args: dict) -> tuple[str, bool]:
        name = str(args["name"]).strip().lower()
        if not self.ws.memory.delete(name):
            return f"No note named '{name}'.", True
        self.ws.log({"memory": {"op": "forget", "name": name, "reason": args.get("reason")}})
        return f"Deleted note '{name}'.", False

    # ---- dreaming: offline consolidation of memory against the transcript
    def dream_due(self) -> bool:
        try:
            size = self.ws.transcript_file.stat().st_size
        except OSError:
            return False
        return size - self.ws.memory.dream_state().get("cursor", 0) > 6000

    def _dream_render(self, lines: list[tuple[str, int]]) -> list[tuple[str, int]]:
        out = []
        for line, end in lines:
            try:
                m = json.loads(line).get("msg")
            except json.JSONDecodeError:
                continue
            if not m:
                continue
            content = str(m.get("content") or "")
            if "<request>" in content:
                content = content.split("<request>", 1)[1].replace("</request>", "")
            elif content.startswith("<session_context>"):
                continue
            role = m.get("role")
            if role == "user":
                txt = "USER: " + trim(content, 500)
            elif role == "assistant":
                parts = ["ASSISTANT: " + trim(content, 400)] if content else []
                parts += [f"  CALL {tc['function']['name']}({trim(tc['function']['arguments'], 200)})" for tc in m.get("tool_calls") or []]
                txt = "\n".join(parts)
            else:
                txt = "  RESULT: " + trim(content, 300)
            if txt:
                out.append((txt, end))
        return out

    async def dream(self, max_chunks: int = 4) -> str:
        """Reflect on transcript written since the last dream: test notes, add lessons, tidy. Never run during a turn."""
        mem, tf = self.ws.memory, self.ws.transcript_file
        before = mem.snapshot()
        cursor = int(mem.dream_state().get("cursor", 0))
        try:
            size = tf.stat().st_size
        except OSError:
            size = 0
        if size < cursor:
            cursor = 0
        lines: list[tuple[str, int]] = []
        if size > cursor:
            with tf.open("rb") as f:
                f.seek(cursor)
                raw = f.read(size - cursor)
            pos = cursor
            for bl in raw.splitlines(keepends=True):
                pos += len(bl)
                lines.append((bl.decode("utf-8", "replace"), pos))
        rendered = self._dream_render(lines)
        review = mem.review_candidates()
        budget = max(1500, int(self.cfg.ctx * 0.35 / max(self.tok_per_char, 0.1)))
        chunks: list[tuple[str, int]] = []
        cur: list[str] = []
        cur_len, last_end = 0, cursor
        for txt, end in rendered:
            if cur and cur_len + len(txt) > budget:
                chunks.append(("\n".join(cur), last_end))
                cur, cur_len = [], 0
            cur.append(txt)
            cur_len += len(txt) + 1
            last_end = end
        if cur:
            chunks.append(("\n".join(cur), last_end))
        done, new_cursor = 0, cursor
        allowed = {t for t in DREAM_TOOLS if t in self.toolbox.tools}
        for chunk, end in chunks[:max_chunks]:
            self.out(f"  [dream] chunk {done + 1}/{min(len(chunks), max_chunks)}")
            events = [{"role": "user", "content": (
                f"<memory_index>\n{mem.rebuild_index()}</memory_index>\n"
                f"<review_first>{', '.join(review) or '(none)'}</review_first>\n"
                f"<transcript>\n{chunk}\n</transcript>\nDo the dreaming pass now.")}]
            try:
                await self._loop(DREAM_PROMPT, events, allowed, self.cfg.sub_steps, main=False, state=TurnState())
            except Exception as e:
                self.out(f"  [dream] chunk failed: {e}")
                break
            done += 1
            new_cursor = end
        else:
            new_cursor = size if done == len(chunks) else new_cursor
        fixed = mem.repair_links()
        mem.rebuild_index()
        mem.set_dream_state(new_cursor)
        after = mem.snapshot()
        added = len(after.keys() - before.keys())
        removed = len(before.keys() - after.keys())
        changed = sum(1 for k in after if k in before and after[k] != before[k])
        lint = mem.lint()
        report = (f"Dreamed over {len(rendered)} transcript events ({done}/{len(chunks)} chunks): "
                  f"{added} notes added, {changed} changed, {removed} removed, {fixed} links repaired; {lint['count']} notes total.")
        if len(chunks) > done:
            report += f" {len(chunks) - done} chunk(s) remain: run it again."
        if lint["dangling"]:
            report += " Dangling links: " + "; ".join(f"{n} -> {', '.join(ls)}" for n, ls in list(lint["dangling"].items())[:5]) + "."
        if lint["over_cap"]:
            report += f" Over the {MEM_MAX_NOTES}-note cap: merge or prune."
        self.ws.log({"dream": {"report": report, "cursor": new_cursor}})
        return report

    def rsl_status(self, model_id: str | None = None) -> dict[str, Any]:
        rsl = _load_twil_rsl()
        mid = model_id if model_id is not None else (self.cfg.model if self.cfg.model != "local" else "")
        return rsl.load_workspace_bank(self.ws.root, model_id=mid).status_summary()

    async def evolve(
        self,
        generations: int = 1,
        *,
        model_id: str | None = None,
        tasks_per_gen: int = 4,
        k_rollouts: int = 2,
        refine_depth: int = 2,
        eval_suite_limit: int = 16,
    ) -> dict[str, Any]:
        """Run offline zero-data recursive self-learning generations against the local model."""
        rsl = _load_twil_rsl()
        mid = model_id if model_id is not None else (self.cfg.model if self.cfg.model != "local" else "")
        bank = rsl.load_workspace_bank(self.ws.root, model_id=mid)
        client = rsl.OpenAICompatClient(base_url=self.cfg.url, model=self.cfg.model)
        try:
            learner = rsl.RecursiveSelfLearner(
                client,
                bank,
                on_event=lambda ev: self.on_event(ev),
            )
            cfg = rsl.RSLConfig(
                tasks_per_gen=tasks_per_gen,
                k_rollouts=k_rollouts,
                refine_depth=refine_depth,
                eval_suite_limit=eval_suite_limit,
            )
            recs = await learner.run_loop(generations=generations, cfg=cfg)
            summary = {"records": [r.to_dict() for r in recs], "status": bank.status_summary()}
            self.ws.log({"rsl_evolve": summary})
            return summary
        finally:
            await client.aclose()

    # ---- token accounting
    def estimate(self, view: list[dict], tools: list[dict]) -> int:
        chars = len(json.dumps(view, default=str)) + len(json.dumps(tools))
        return int(chars * self.tok_per_char)

    def _calibrate(self, view: list[dict], tools: list[dict], usage: Any) -> None:
        pt = getattr(usage, "prompt_tokens", None) if usage else None
        if pt:
            chars = len(json.dumps(view, default=str)) + len(json.dumps(tools))
            self.tok_per_char = max(0.05, min(pt / max(chars, 1), 1.0))

    # ---- LLM call
    def call_llm(self, messages: list[dict], tools: list[dict] | None, max_tokens: int | None = None,
                 temperature: float | None = None, reasoning_budget: int | None = None):
        kw: dict[str, Any] = dict(model=self.cfg.model, messages=messages, temperature=self.cfg.temperature if temperature is None else temperature)
        if tools:
            kw["tools"] = tools
        if max_tokens:
            kw["max_tokens"] = max_tokens
        extra: dict[str, Any] = {}
        if reasoning_budget is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": True}
            extra["reasoning_budget_tokens"] = int(reasoning_budget)
            extra["reasoning_format"] = "deepseek"
        elif self.cfg.no_think:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
            extra["reasoning_effort"] = "none"
            extra["reasoning_budget_tokens"] = 512
            extra["reasoning_format"] = "deepseek"
        if extra:
            kw["extra_body"] = extra
        last: Exception | None = None
        for attempt in range(3):
            try:
                return self.llm.chat.completions.create(**kw)
            except Exception as e:  # connection reset while a big model loads, etc.
                last = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Model server unreachable or failing: {last}")

    # ---- compaction
    def _cut_index(self) -> int | None:
        idx = len(self.events) - self.cfg.keep_tail
        while idx > 1 and self.events[idx]["role"] == "tool":
            idx -= 1  # never split an assistant tool_call from its results
        return idx if idx > 1 else None

    def _render_for_summary(self, old: list[dict]) -> str:
        lines = []
        for m in old:
            if m.get("_ack"):
                continue
            if m["role"] == "user":
                lines.append("USER: " + trim(m["content"], 600))
            elif m["role"] == "assistant":
                if m.get("content"):
                    lines.append("ASSISTANT: " + trim(m["content"], 500))
                for tc in m.get("tool_calls", []):
                    lines.append(f"  CALL {tc['function']['name']}({trim(tc['function']['arguments'], 160)})")
            else:
                lines.append("  RESULT: " + trim(m["content"], 250))
        text = "\n".join(lines)
        budget = int(self.cfg.ctx * 0.45 / max(self.tok_per_char, 0.1))
        return text if len(text) <= budget else "[earlier part omitted]\n" + text[-budget:]

    def _summary_block(self) -> str:
        parts = []
        if self.summary:
            parts.append(self.summary)
        if self.requests:
            parts.append("User requests so far:\n" + "\n".join(f"{i}. {trim(r, 400)}" for i, r in enumerate(self.requests[-6:], 1)))
        if self.read_files or self.changed_files:
            parts.append(f"Files read: {', '.join(sorted(self.read_files)) or '-'}\nFiles changed: {', '.join(sorted(self.changed_files)) or '-'}")
        plan = self.ws.load_plan()
        if plan:
            parts.append("Current plan:\n" + render_plan(plan))
        return "\n\n<conversation_summary>\n" + "\n\n".join(parts) + "\n</conversation_summary>"

    async def compact(self, force: bool = False) -> bool:
        tools = self.toolbox.specs()
        view = compile_view(self.events, SYSTEM_PROMPT, self.cfg.keep_results)
        before = self.estimate(view, tools)
        if not force and before < self.cfg.ctx * self.cfg.compact_at:
            return False
        idx = self._cut_index()
        if idx is None:
            return False
        old, tail = self.events[1:idx], self.events[idx:]
        prev = f"Previous summary:\n{self.summary}\n\nNew activity:\n" if self.summary else ""
        try:
            resp = self.call_llm([{"role": "system", "content": COMPACT_PROMPT},
                                  {"role": "user", "content": prev + self._render_for_summary(old)}], None, max_tokens=700, temperature=0.1)
            self.summary = strip_think(resp.choices[0].message.content or "") or None
        except Exception as e:
            self.summary = f"(Automatic summary failed: {e}. Earlier steps were dropped; rely on the request list, files and plan below.)"
        head = {"role": "user", "content": self.head_base + self._summary_block()}
        new = [head]
        if tail[0]["role"] == "user":
            new.append({"role": "assistant", "content": "Understood. I'll continue from the summary above.", "_ack": True})
        self.events = new + tail
        after = self.estimate(compile_view(self.events, SYSTEM_PROMPT, self.cfg.keep_results), tools)
        self.out(f"  [context compacted: ~{before} -> ~{after} tokens]")
        self.ws.log({"compaction": {"before": before, "after": after, "summary": self.summary}})
        return True

    # ---- events
    def record(self, msg: dict, main: bool, events: list[dict]) -> None:
        events.append(msg)
        if main:
            self.ws.log({"msg": msg})

    @staticmethod
    def repair(events: list[dict]) -> None:
        """After an interrupt, make sure every tool_call has a result so the next request is valid."""
        for i in range(len(events) - 1, -1, -1):
            m = events[i]
            if m["role"] == "assistant" and m.get("tool_calls"):
                have = {e.get("tool_call_id") for e in events[i + 1:] if e["role"] == "tool"}
                for tc in m["tool_calls"]:
                    if tc["id"] not in have:
                        events.append({"role": "tool", "tool_call_id": tc["id"], "content": "(interrupted before this tool ran)"})
                return
            if m["role"] == "user":
                return

    # ---- tool execution
    def present(self, name: str, text: str, meta: dict) -> str:
        """Handles for big data: spill oversized results to disk, show head (+tail for commands)."""
        limit = self.cfg.inline_limit
        if name == "read_file" or len(text) <= limit:
            return text
        rel = self.ws.spill(name, text)
        meta["handle"] = rel
        if name == "grep":
            cut = text.rfind("\n", 0, limit)
            head = text[:cut] if cut > 0 else text[:limit]
            return head + (
                f"\n[truncated at a line boundary. Full output saved to {rel}. "
                "Call grep with a specific subdirectory or read_file on one of the paths above.]"
            )
        tail_n = 800 if name == "run_command" else 0
        head = text[: limit - tail_n]
        note = f"\n...[{len(text)} chars total. Full output saved to {rel}; use read_file(path='{rel}', offset=...) or grep on that path to see more]..."
        return head + note + (("\n" + text[-tail_n:]) if tail_n else "")

    async def execute(self, name: str, raw_args: str, allowed: set[str], guard: LoopGuard, state: TurnState, meta: dict) -> tuple[str, bool]:
        tool = self.toolbox.tools.get(name) if name in allowed else None
        if tool is None:
            if name == "recall":
                return ("recall is closed for this turn. Call glob, list_dir, grep or read_file.", False)
            return f"Unknown tool '{name}'. Available tools: {', '.join(sorted(allowed))}.", False
        try:
            args = json.loads(raw_args) if (raw_args or "").strip() else {}
            if not isinstance(args, dict):
                raise ValueError("not an object")
        except (json.JSONDecodeError, ValueError):
            return f"The arguments for {name} were not a valid JSON object. Send one JSON object. Expected parameters: {param_summary(tool.schema)}.", False
        args = coerce_args(tool.schema, args)
        call_id = meta.get("call_id") or f"call_{uuid.uuid4().hex[:10]}"
        meta["call_id"] = call_id
        meta["name"] = name
        risky = not bool(getattr(tool, "read_only", False))
        self.emit({"type": "tool_call", "id": call_id, "name": name, "args": args, "status": "pending", "risky": risky})
        if (err := validate_args(name, tool.schema, args)):
            meta["digest"] = digest_result(name, args, err, True)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": err, "status": "error", "ms": 0})
            return err, False
        if (blocked := guard.blocked(name, args, getattr(self, "source_mode", "") or "")):
            hard = blocked.startswith("Blocked:")
            meta["digest"] = digest_result(name, args, blocked, hard)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": blocked,
                       "status": ("error" if hard else "ok"), "ms": 0})
            return blocked, not hard
        t0 = time.time()
        if tool.read_only:
            ok, why = self.perms.check(tool, args)
        else:
            ok, why = await asyncio.to_thread(self.perms.check, tool, args)
        if not ok:
            meta["digest"] = digest_result(name, args, why, True)
            self.emit({"type": "tool_result", "id": call_id, "name": name, "content": why, "status": "denied", "ms": 0})
            return why, False
        self.emit({"type": "tool_call", "id": call_id, "name": name, "args": args, "status": "running", "risky": risky})
        try:
            text, is_err = await tool.run(args)
        except Exception as e:
            text, is_err = f"Tool crashed: {e}", True
        ms = int((time.time() - t0) * 1000)
        meta["digest"] = digest_result(name, args, text, is_err)
        self.emit({"type": "tool_result", "id": call_id, "name": name, "content": text, "status": ("error" if is_err else "ok"), "ms": ms})
        st = getattr(self, "_state", None)
        if st is not None and hasattr(st, "tool_timings"):
            st.tool_timings.append({"name": name, "ms": ms, "ok": (not is_err)})
        # bookkeeping for the verification gate and compaction
        if not is_err:
            path = args.get("path")
            if name == "read_file" and path:
                self.read_files.add(path)
            if name in EFFECTFUL_TOOLS:
                state.acted = True
            if name in EDIT_TOOLS:
                state.modified, state.verified = True, False
                if path:
                    self.changed_files.add(path)
            elif name == "run_command" and state.modified:
                state.verified = True
                m = re.search(r"\[exit code (-?\d+)\]\s*$", text)
                state.last_exit = int(m.group(1)) if m else None
        return text, not is_err

    async def _execute_calls(self, calls: list[dict], allowed: set[str], guard: LoopGuard,
                             state: TurnState, main: bool, events: list[dict]) -> None:
        async def run(call: dict):
            fn = call["function"]
            meta = {"name": fn["name"], "call_id": call["id"]}
            text, ok = await self.execute(fn["name"], fn["arguments"], allowed, guard, state, meta)
            return text, ok, meta

        i = 0
        while i < len(calls):
            end = i
            while end < min(len(calls), i + MAX_PARALLEL_READS):
                name = calls[end]["function"]["name"]
                tool = self.toolbox.tools.get(name)
                if name not in PARALLEL_READS or name not in allowed or not tool or not tool.read_only:
                    break
                # A successful file read restores search allowance outside coding modes.
                if (name in ("grep", "glob") and self.source_mode not in guard.CODE_MODES
                        and any(c["function"]["name"] == "read_file" for c in calls[i:end])):
                    break
                end += 1
            end = max(i + 1, end)
            batch = calls[i:end]
            results = ([await run(batch[0])] if len(batch) == 1
                       else await asyncio.gather(*(run(c) for c in batch)))
            for c, (text, ok, meta) in zip(batch, results):
                name, raw = c["function"]["name"], c["function"]["arguments"]
                guard.record(name, ok)
                shift = guard.note_result(name, text, ok, self.source_mode)
                shown = self.present(name, text, meta)
                if shift:
                    shown += "\n" + shift
                if guard.consecutive_errors >= 4:
                    shown += "\n[harness] Several tool calls in a row have failed. Change evidence strategy or stop and state unknowns — do not repeat the same failing approach."
                self.out(f"  > {name}({trim(raw, 90)}) -> {trim(shown.replace(chr(10), ' '), 90)}")
                self.record({"role": "tool", "tool_call_id": c["id"], "content": shown, "_meta": meta}, main, events)
                close_recall_if_spent(allowed, guard)
            i = end

    def completion_gate(self, state: TurnState) -> str | None:
        issues = []
        if state.modified and not state.verified:
            issues.append("You changed files but have not run anything to verify them. Run the tests or the program with run_command and check the exit code, "
                          "or state explicitly that you could not verify and why.")
        elif state.modified and state.last_exit not in (None, 0):
            issues.append(f"Your last verification run failed (exit code {state.last_exit}). Fix the problem, or report the failure honestly instead of claiming success.")
        if state.plan_touched:
            open_steps = [s["step"] for s in self.ws.load_plan() if s["status"] != "done"]
            if open_steps:
                issues.append("Your plan still has unfinished steps: " + "; ".join(open_steps[:5]) + ". Finish them or update the plan.")
        return "[harness] " + " ".join(issues) if issues else None

    def _asks_for_clarification(self, content: str) -> bool:
        """A question with no claim of work: the model is asking, not pretending."""
        text = (content or "").strip()
        if "?" not in text:
            return False
        # Only the closing sentence counts: "I'll do it. Which URL?" is still a question.
        last = text.rsplit("\n\n", 1)[-1].strip()
        if "?" not in last:
            return False
        return not re.search(r"(?i)\b(let me|i'?ll|i will|i'?m going to|now i|next,? ?i|"
                             r"i'?ve (?:created|made|downloaded|installed|run)|successfully)\b", text)

    _CLAIM_RE = re.compile(
        r"(?i)(\blet me\b(?! know)|\bi'?ll\b|\bi will\b|\bi'?m going to\b|\bnow,? (?:let me|i)\b|"
        r"\bnext,? (?:let me|i)\b|\bfirst,? (?:let me|i)\b|\blet'?s\b|"
        r"\bi(?:'ve| have) (?:created|made|downloaded|installed|run|written|moved|deleted|updated|set up)\b|"
        r"\b(?:has|have) been (?:created|downloaded|installed|written|run|deleted|updated|set up)\b|"
        r"\b(?:task|job) (?:is )?(?:now )?complete\b|\bsuccessfully\b|\bis now (?:in|at|created|installed)\b|"
        r"\bnow in the downloads?\b|\bthe file is (?:in|at)\b)"
    )

    def _claims_action(self, content: str) -> bool:
        """True when the reply says work was done or is about to be done."""
        return bool(self._CLAIM_RE.search(content or ""))

    def action_gate(self, state: TurnState, mode: str, content: str) -> str | None:
        """In act mode, a reply that CLAIMS work but called no tool is not a completion.

        The failure this guards against: the model streams "Let me create the directory... Now let me
        download the video... The task is complete", emits no tool calls, and the turn ends looking
        successful. Nothing ran. A reply that only answers (a question, a review of pasted code)
        makes no such claim and is left alone.
        """
        if mode != "act" or state.acted:
            return None
        # A genuine clarifying question is a valid response when the request is under-specified.
        if self._asks_for_clarification(content):
            return None
        if not self._claims_action(content):
            return None
        if state.action_nudges >= 2:
            return None  # out of retries: the caller reports the no-op honestly instead
        return ("[harness] You have not written a file or run a command this turn, so nothing has actually happened. "
                "The user asked for work to be performed, not described. Call the tool now — run_command "
                "to create directories, install tooling or download; write_file to write files — and report "
                "only what the tool returned. Never describe an action you have not taken.")

    # ---- the loop (shared by the main agent and subagents)
    def _calls_from_text(self, content: str, allowed: set[str]) -> tuple[list[dict], str, set[str]]:
        """Calls the model wrote as prose, the text with that markup removed, and the toolset to run them.

        Parsing happens in two passes so only calls this turn can actually run become calls. Markup
        for a tool the mode forbids is left in the text: the turn's nudges report it, rather than the
        markup vanishing while nothing executed.
        """
        everything = {n: t.schema for n, t in self.toolbox.tools.items()}
        calls, _ = extract_text_calls(content, everything)
        if not calls:
            return [], content, allowed
        allowed = self._widen_for_text_calls(calls, allowed)
        calls, cleaned = extract_text_calls(content, {n: s for n, s in everything.items() if n in allowed})
        return calls, cleaned, allowed

    def _widen_for_text_calls(self, calls: list[dict], allowed: set[str]) -> set[str]:
        """Grant the read-only tools a chat-mode turn asked for by name in its text.

        The source router picks the toolset before the model speaks, so a question it classifies
        as chat ("Get me the cast of Iron Man 3") exposes no tool at all. The model then writes
        the call as prose and answers from memory. Only read-only tools are granted, and only
        when the router exposed nothing, so every other mode keeps its intended toolset.
        """
        if (allowed - MEMORY_TOOLS) or not calls:  # memory tools alone do not count as an exposed toolset
            return allowed
        if self.requests and any(cue in self.requests[-1].lower() for cue in _CHAT_CUES):
            return allowed  # the user explicitly asked for no tools this turn
        granted = set()
        for c in calls:
            name = c["function"]["name"]
            tool = self.toolbox.tools.get(name)
            if tool is not None and tool.read_only:
                granted.add(name)
                self.out(f"  [harness] chat mode exposed no tools; granted read-only {name} for the call it named")
        return allowed | granted

    async def _loop(self, system: str, events: list[dict], allowed: set[str], max_steps: int, main: bool, state: TurnState) -> str:
        guard = LoopGuard()
        self._state = state if main else getattr(self, "_state", state)
        last_text = ""
        for _ in range(max_steps):
            if main:
                await self.compact()
            # The datetime block is NOT in the system prompt: llama.cpp reuses its KV cache from the
            # longest common prefix, so a clock that changes every turn would force a full re-prefill
            # of the entire history on the first step of every turn (measured: ~20s vs ~0.5s). The
            # timestamp travels inside each user turn instead, so the prefix stays byte-identical.
            view = compile_view(events, system, self.cfg.keep_results)
            state.generation += 1
            gen = state.generation
            tools = self.toolbox.specs(allowed)
            step_max = self.cfg.max_tokens
            step_no_think = self.cfg.no_think
            step_budget: int | None = None
            if state.force_think:
                state.force_think = False
                step_no_think = False
                step_budget = THINK_EXTEND_BUDGET
                # Leave room for the thinking block plus a tool call / short answer.
                if step_max is not None:
                    step_max = max(int(step_max), THINK_EXTEND_BUDGET + 512)
            if main:
                self.emit({"type": "model_start", "iteration": gen})
                if step_budget is not None:
                    self.emit({
                        "type": "reasoning_delta",
                        "content": "Previous approach was looping. Working out a different strategy.\n",
                        "iteration": gen,
                    })
            # Prefer raw SSE streaming so llama timings survive (SDK drops extensions).
            streamed = False
            content = ""
            calls: list[dict] = []
            if not isinstance(self.llm, SimulatedLLM):
                sr = await asyncio.to_thread(
                    stream_chat_raw,
                    self.cfg.url,
                    model=self.cfg.model,
                    messages=view,
                    tools=tools or None,
                    temperature=self.cfg.temperature,
                    max_tokens=step_max,
                    no_think=step_no_think,
                    on_event=self.emit if main else None,
                    iteration=gen,
                    reasoning_budget=step_budget,
                )
                if sr.error and not (sr.content or sr.tool_calls or sr.reasoning):
                    # Fall back once to non-stream SDK path (still no fabricated timings).
                    resp = self.call_llm(view, tools, max_tokens=step_max, reasoning_budget=step_budget)
                    self._calibrate(view, tools, getattr(resp, "usage", None))
                    msg = resp.choices[0].message
                    raw_content = msg.content or ""
                    for mthink in re.finditer(r"<think>(.*?)</think>", raw_content, re.S):
                        body = mthink.group(1)
                        if body.strip() and main:
                            self.emit({"type": "reasoning_delta", "content": body, "iteration": gen})
                    content = strip_think(raw_content)
                    calls = [{"id": c.id or f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                              "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                             for c in (msg.tool_calls or [])]
                else:
                    streamed = True
                    if sr.error:
                        self.out(f"  [stream warn] {sr.error}")
                    if sr.timings is not None:
                        state.last_timings = sr.timings
                        # KV-cache reuse is the difference between ~0.5s and ~20s per step: if cache_n
                        # collapses, something before the conversation tail changed (see run_turn).
                        cache_n = int(sr.timings.get("cache_n") or 0)
                        prompt_n = int(sr.timings.get("prompt_n") or 0)
                        if prompt_n + cache_n > 200:
                            self.out(f"  [ctx gen{gen}] cached {cache_n} tok, re-read {prompt_n} tok")
                    usage_obj = sr.usage
                    if usage_obj is not None:
                        # duck-type for _calibrate
                        class _U:
                            pass
                        u = _U()
                        if isinstance(usage_obj, dict):
                            u.prompt_tokens = usage_obj.get("prompt_tokens")
                            u.completion_tokens = usage_obj.get("completion_tokens")
                        else:
                            u.prompt_tokens = getattr(usage_obj, "prompt_tokens", None)
                            u.completion_tokens = getattr(usage_obj, "completion_tokens", None)
                        self._calibrate(view, tools, u)
                    content = strip_think(sr.content)
                    calls = [c for c in sr.tool_calls if c["function"]["name"]]
            else:
                resp = self.call_llm(view, tools, max_tokens=step_max, reasoning_budget=step_budget)
                self._calibrate(view, tools, getattr(resp, "usage", None))
                msg = resp.choices[0].message
                raw_content = msg.content or ""
                for mthink in re.finditer(r"<think>(.*?)</think>", raw_content, re.S):
                    body = mthink.group(1)
                    if body.strip() and main:
                        self.emit({"type": "reasoning_delta", "content": body, "iteration": gen})
                content = strip_think(raw_content)
                calls = [{"id": c.id or f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                          "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                         for c in (msg.tool_calls or [])]
            if not calls:
                calls, cleaned, allowed = self._calls_from_text(content, allowed)
                if calls and cleaned != content:
                    content = cleaned
                    if streamed and main:
                        # The markup was already streamed as answer text; replace it so the UI
                        # shows the tool block instead of a pseudo call.
                        self.emit({"type": "text_replace", "content": cleaned, "iteration": gen})
            assistant: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                assistant["tool_calls"] = calls
                # When streamed, deltas already went out; only emit bulk content on non-stream fallback.
                if content and not streamed and main:
                    self.emit({"type": "delta", "content": content, "iteration": gen})
                if main:
                    self.emit({"type": "turn_reset"})
            elif content and not streamed and main:
                self.emit({"type": "delta", "content": content, "iteration": gen})
            self.record(assistant, main, events)
            last_text = content or last_text
            if not calls:
                # (No extra delta here: the text was already streamed/emitted above, and
                # re-emitting it showed the final answer twice. Subagent text is not UI output.)
                if not content.strip():
                    # A reply with neither text nor a tool call (thinking budget exhausted, or an
                    # unclosed <think>) used to end the turn with a blank answer. Retry, then say so.
                    if state.empty_nudges < 2:
                        state.empty_nudges += 1
                        self.out("  [harness] empty model reply - retrying")
                        self.record({"role": "user", "content": "[harness] Your last reply was empty. Either call a tool or "
                                     "give a short answer now. Do not think at length first.", "_harness": True}, main, events)
                        continue
                    return (last_text or "").strip() or "(The model returned an empty reply. Try again or rephrase.)"
                act_nudge = self.action_gate(state, self.source_mode, content) if main else None
                if act_nudge:
                    state.action_nudges += 1
                    self.out("  " + trim(act_nudge, 160))
                    self.record({"role": "user", "content": act_nudge, "_harness": True}, main, events)
                    continue
                nudge = self.completion_gate(state) if main else None
                if nudge and state.nudges < 2:
                    state.nudges += 1
                    self.out("  " + trim(nudge, 160))
                    self.record({"role": "user", "content": nudge, "_harness": True}, main, events)
                    continue
                if nudge:  # the model ignored the nudges: never let an unverified claim pass silently
                    return content + "\n\n[harness warning] " + nudge.removeprefix("[harness] ")
                if (main and self.source_mode == "act" and not state.acted
                        and self._claims_action(content)
                        and not self._asks_for_clarification(content)):
                    # Never let a narrated no-op read as success.
                    return (content or "").strip() + (
                        "\n\n[harness] No file was written and no command was run this turn, so nothing was created, downloaded or changed. "
                        "The steps above are text only — ask again to retry, or narrow the request."
                    )
                return content
            await self._execute_calls(calls, allowed, guard, state, main, events)
            if unproductive(guard, self.source_mode, main):
                if main and state.think_extends < MAX_THINK_EXTENDS:
                    state.think_extends += 1
                    state.force_think = True
                    reset_guard_for_think_extend(guard)
                    close_recall_if_spent(allowed, guard)
                    if guard.recall_calls >= 3:
                        nudge = (
                            "[harness] Stop calling recall. Call glob or list_dir on the workspace (then grep/read_file). "
                            "Do not put tool names in a recall query. Think, then make that call."
                        )
                    else:
                        nudge = (
                            "[harness] This approach is looping without progress — do not repeat those tool calls. "
                            "Use your thinking block to work out a different strategy: a narrower path, a different "
                            "tool, read a file you already found, or answer with what you know and what is still "
                            "unknown. Then take one concrete next step."
                        )
                    self.out("  [harness] unproductive loop — extending thinking to pick a new approach")
                    self.record({"role": "user", "content": nudge, "_harness": True}, main, events)
                    continue
                msg = ("[harness] Stopped: unproductive tool loop. Answer from evidence gathered so far, "
                        "or clearly state what is unknown. Do not invent host/public facts.")
                if main:
                    self.emit({"type": "delta", "content": "\n\n" + msg})
                    return (last_text or "") + "\n\n" + msg
                return "(Stopped: the model is stuck repeating failing actions. Rephrase the request or give more guidance.)"
        return (last_text + "\n" if last_text else "") + "(Stopped at the step limit. Say 'continue' to resume.)"

    def _stamp(self) -> str:
        """One-line live clock for the current turn (kept out of the system prompt, see _loop)."""
        block = (self.datetime_block or "").strip()
        if not block:
            return ""
        m = re.search(r"Current date and time[^:]*:\s*(.+)", block)
        stamp = (m.group(1).strip() if m else block.replace("\n", " ")).strip()
        return f"\n\n[now: {trim(stamp, 120)}]" if stamp else ""

    async def run_turn(self, user_text: str) -> str:
        self.repair(self.events)
        prior = list(self.requests)
        self.requests.append(user_text)
        mode = classify_source(user_text, prior)
        hits = await self.toolbox.workspace_context(user_text, mode)
        available = set(self.toolbox.tools)
        allowed = tools_for_mode(mode, available)
        if hits and mode in ("web", "live", "chat", "hostfs"):
            # Evidence can justify a follow-up read, never new write or command privileges.
            allowed |= available & {"grep", "glob", "read_file"}
            mode = "workspace" if mode == "chat" else "mixed"
        self.source_mode = mode
        self.emit({"type": "source_mode", "mode": mode})
        stamp = self._stamp()
        if len(self.events) == 1 and self.events[0]["role"] == "user":
            # first request of a session shares the context message: strict chat templates reject two user messages in a row
            self.events[0] = {"role": "user", "content": self.events[0]["content"] + "\n\n<request>\n" + user_text + stamp + "\n</request>"}
            self.ws.log({"msg": self.events[0]})
        else:
            self.record({"role": "user", "content": user_text + stamp}, True, self.events)
        state = TurnState()
        if hits:
            self.events[-1] = {**self.events[-1], "content": self.events[-1]["content"] + "\n\n" + hits}
        # Memory is not an evidence source: it is available in every mode unless the user asked for no tools.
        if not any(c in user_text.lower() for c in _CHAT_CUES):
            low_req = user_text.lower()
            mem = set(MEMORY_READ_TOOLS)
            # Write tools are a trap for small models when they are the ONLY tools: they narrate
            # plans into notes instead of acting. Expose them only alongside real tools, or on request.
            if allowed or any(w in low_req for w in ("remember", "forget", "note that", "memory")):
                mem |= MEMORY_WRITE_TOOLS
            allowed |= {t for t in mem if t in available}
        # Never silently expand beyond the mode; if web tools missing, fail clearly.
        if mode == "web" and not (allowed & WEB_ONLY_TOOLS):
            msg = "Harness source_mode=web but web_search/web_fetch are unavailable."
            self.emit({"type": "error", "error": msg})
            self.emit({"type": "final", "content": msg})
            return msg
        system = SYSTEM_PROMPT + source_addendum(mode)
        result = await self._loop(system, self.events, allowed, self.cfg.max_steps, main=True, state=state)
        final_ev: dict[str, Any] = {"type": "final", "content": result or ""}
        if state.last_timings:
            final_ev["timings"] = state.last_timings
        if state.tool_timings:
            final_ev["toolTimings"] = list(state.tool_timings)
        self.emit(final_ev)
        return result


# =============================================================================== CLI
def detect_ctx(base_url: str) -> int | None:
    try:
        r = httpx.get(base_url.rsplit("/v1", 1)[0] + "/props", timeout=3)
        return int(r.json()["default_generation_settings"]["n_ctx"])
    except Exception:
        return None


HELP = "Commands: /plan  /context  /compact  /clear  /memory  /dream  /evolve [N]  /mode ask|auto-edit|yolo  /help  /quit"


async def repl(agent: Agent) -> None:
    print(f"Workspace: {agent.ws.root}\nTools: {', '.join(agent.toolbox.tools)}\nMode: {agent.perms.mode}   Context: {agent.cfg.ctx} tokens\n{HELP}")
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not user:
            continue
        if user in ("/quit", "/exit"):
            if agent.dream_due():
                print("(unprocessed transcript since the last dream: run /dream before quitting to consolidate memory, or /quit again to leave)")
                try:
                    if input("you> ").strip() not in ("/quit", "/exit"):
                        continue
                except (EOFError, KeyboardInterrupt):
                    pass
            return
        if user == "/help":
            print(HELP)
        elif user == "/plan":
            print(render_plan(agent.ws.load_plan()))
        elif user == "/context":
            view = compile_view(agent.events, SYSTEM_PROMPT, agent.cfg.keep_results)
            print(f"~{agent.estimate(view, agent.toolbox.specs())} of {agent.cfg.ctx} tokens, {len(agent.events)} events, compaction at {int(agent.cfg.ctx * agent.cfg.compact_at)}")
        elif user == "/compact":
            print("compacted" if await agent.compact(force=True) else "nothing to compact yet")
        elif user == "/memory":
            print(agent.ws.memory.rebuild_index())
        elif user == "/dream":
            try:
                print(await agent.dream())
            except KeyboardInterrupt:
                print("\n(dream interrupted; the cursor was not advanced past unfinished chunks)")
        elif user == "/evolve" or user.startswith("/evolve "):
            parts = user.split()
            gens = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
            try:
                res = await agent.evolve(generations=max(1, min(20, gens)))
                print(json.dumps(res, indent=2))
            except KeyboardInterrupt:
                print("\n(evolve interrupted)")
        elif user == "/clear":
            agent.reset()
            print("Context cleared (plan and notes on disk are kept).")
        elif user.startswith("/mode"):
            mode = user.split(maxsplit=1)[-1]
            if mode in ("ask", "auto-edit", "yolo"):
                agent.perms.mode = mode
                print(f"mode: {mode}")
            else:
                print("usage: /mode ask|auto-edit|yolo")
        else:
            try:
                print("\nassistant>", await agent.run_turn(user))
            except KeyboardInterrupt:
                Agent.repair(agent.events)
                print("\n(interrupted)")
            except RuntimeError as e:
                print(f"\n[error] {e}")


async def _load_clients(session: ClientSession, url: str, simulate: bool = False) -> tuple[ToolBox, Any]:
    toolbox = ToolBox()
    if simulate:
        await toolbox.load_mcp(session)
        toolbox.workspace_grep = toolbox.tools.get("grep")
        return toolbox, SimulatedLLM()
    # Drain discovery before closing stdio even if client initialization fails first.
    discovery, client = await asyncio.gather(
        toolbox.load_mcp(session), asyncio.to_thread(_make_openai_client, url), return_exceptions=True
    )
    if isinstance(discovery, BaseException):
        raise discovery
    if isinstance(client, BaseException):
        raise client
    toolbox.workspace_grep = toolbox.tools.get("grep")
    return toolbox, client


async def amain(cfg: Config) -> None:
    _ensure_mcp_sdk()
    ws = Workspace(cfg.workdir)
    params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).parent / "mcp.py")],
                                   env={**os.environ, "AI_WORKSPACE": str(ws.root),
                                        "AGENT_READ_CHARS": str(cfg.inline_limit * 2)})  # stdio client forwards few env vars by default
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            toolbox, client = await _load_clients(session, cfg.url)
            agent = Agent(cfg, ws, client, toolbox, Permissions(cfg.mode))
            await repl(agent)


def main() -> None:
    p = argparse.ArgumentParser(description="Local-model coding agent harness")
    p.add_argument("--url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="local")
    p.add_argument("--ctx", type=int, default=None, help="context window in tokens (auto-detected from llama-server if omitted)")
    p.add_argument("--workdir", default=None)
    p.add_argument("--auto-edit", action="store_true", help="auto-approve file edits; still ask for commands")
    p.add_argument("--yolo", action="store_true", help="auto-approve everything (use in a container/VM)")
    p.add_argument("--no-think", action="store_true", help="disable the model's thinking mode (faster)")
    p.add_argument("--no-subagent", action="store_true")
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--bridge", action="store_true", help="NDJSON bridge for the LocalAI interface (owns mcp.py)")
    p.add_argument("--simulate", action="store_true", help="With --bridge: fake LLM for protocol tests (no model)")
    p.add_argument("--live", action="store_true", help="With --bridge: interruptible always-listening core (live.py)")
    a = p.parse_args()
    if a.bridge and a.live:
        sys.modules.setdefault("agent", sys.modules[__name__])  # live.py must reuse THIS module, not load a second copy
        import importlib.util as _iu
        _spec = _iu.spec_from_file_location("live", Path(__file__).resolve().parent / "live.py")
        _live = _iu.module_from_spec(_spec)
        sys.modules["live"] = _live
        _spec.loader.exec_module(_live)
        asyncio.run(_live.live_bridge_main(simulate=a.simulate))
        return
    if a.bridge:
        asyncio.run(bridge_main(simulate=a.simulate))
        return
    cfg = Config(url=a.url, model=a.model, no_think=a.no_think, subagent=not a.no_subagent, max_steps=a.max_steps,
                 mode="yolo" if a.yolo else "auto-edit" if a.auto_edit else "ask")
    if a.workdir:
        cfg.workdir = Path(a.workdir)
    cfg.ctx = a.ctx or detect_ctx(cfg.url) or 8192
    asyncio.run(amain(cfg))




# =============================================================================== UI bridge (NDJSON)
# LocalAI interface drives THIS harness over stdin/stdout (one JSON object per line).


import threading as _threading
_EMIT_LOCK = _threading.Lock()


def _bridge_emit(obj: dict) -> None:
    line = json.dumps(obj, default=str) + "\n"
    with _EMIT_LOCK:  # streaming now runs in a worker thread; keep NDJSON lines whole
        sys.stdout.write(line)
        sys.stdout.flush()


class _SimMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class _SimChoice:
    def __init__(self, message):
        self.message = message


class _SimResp:
    def __init__(self, message):
        self.choices = [_SimChoice(message)]
        self.usage = None


class _SimFn:
    def __init__(self, name, arguments):
        self.name, self.arguments = name, arguments


class _SimCall:
    def __init__(self, name, arguments, id=None):
        self.id = id or f"call_{uuid.uuid4().hex[:8]}"
        self.type = "function"
        self.function = _SimFn(name, arguments)


class SimulatedLLM:
    """Deterministic stand-in when no model is loaded. Answers are prefixed SIMULATED."""

    def __init__(self):
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        msgs = kwargs.get("messages") or []
        if any(m.get("role") == "tool" for m in msgs):
            return _SimResp(_SimMessage(content="SIMULATED: harness tool round completed successfully."))
        blob = json.dumps(msgs)
        if "CONFIRM_TEST" in blob:
            return _SimResp(_SimMessage(
                content="SIMULATED: attempting a write that needs confirmation.",
                tool_calls=[_SimCall("write_file", json.dumps({
                    "path": "_smoke_confirm.txt",
                    "content": "simulated confirm test\n",
                }))],
            ))
        return _SimResp(_SimMessage(
            content="SIMULATED: listing workspace via glob.",
            tool_calls=[_SimCall("glob", json.dumps({"pattern": "*"}))],
        ))


async def bridge_main(simulate: bool = False) -> None:
    import threading
    pending_confirm: dict[str, threading.Event] = {}
    confirm_result: dict[str, tuple[str, str]] = {}
    cmd_queue: asyncio.Queue[dict] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def ask_ui(name: str, args: dict) -> tuple[str, str]:
        cid = f"confirm_{uuid.uuid4().hex[:10]}"
        _bridge_emit({"type": "tool_confirm", "id": cid, "name": name, "args": args})
        ev = threading.Event()
        pending_confirm[cid] = ev
        if not ev.wait(timeout=300):
            pending_confirm.pop(cid, None)
            return "n", "confirmation timeout"
        pending_confirm.pop(cid, None)
        return confirm_result.pop(cid, ("n", ""))

    def stdin_thread() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                _bridge_emit({"type": "error", "error": "bad json from host"})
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
    _bridge_emit({"type": "bridge_hello", "simulate": simulate, "pid": os.getpid()})

    init = None
    while init is None:
        msg = await cmd_queue.get()
        if msg.get("op") == "shutdown":
            return
        if msg.get("op") == "init":
            init = msg
        else:
            _bridge_emit({"type": "error", "error": "send op=init first"})

    workdir = Path(init.get("workdir") or os.environ.get("AI_WORKSPACE") or (Path.home() / "ai-workspace"))
    cfg = Config(
        url=init.get("url") or "http://127.0.0.1:8081/v1",
        model=init.get("model") or "local",
        ctx=int(init.get("ctx") or 8192),
        mode=init.get("mode") or "ask",
        no_think=bool(init.get("no_think")),
        workdir=workdir,
        max_steps=int(init.get("max_steps") or 25),
        max_tokens=(int(init["max_tokens"]) if init.get("max_tokens") not in (None, "") else None),
        subagent=not bool(init.get("no_subagent")),
        light_context=True,
    )
    _ensure_mcp_sdk()
    always = set(init.get("always_allow") or [])
    ws = Workspace(cfg.workdir)
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).parent / "mcp.py")],
        env={**os.environ, "AI_WORKSPACE": str(ws.root), "AGENT_READ_CHARS": str(cfg.inline_limit * 2)},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            toolbox, llm = await _load_clients(session, cfg.url, simulate)
            perms = Permissions(cfg.mode, ask=ask_ui)
            perms.set_settings_always(always)
            agent = Agent(
                cfg, ws, llm, toolbox, perms,
                out=lambda s: _bridge_emit({"type": "log", "message": s}),
                on_event=_bridge_emit,
            )
            if init.get("datetime"):
                agent.datetime_block = str(init["datetime"])
            _bridge_emit({
                "type": "ready",
                "tools": sorted(toolbox.tools),
                "mode": cfg.mode,
                "workdir": str(ws.root),
                "url": cfg.url,
                "simulate": simulate,
                "mcp": str(Path(__file__).parent / "mcp.py"),
            })
            busy = False
            while True:
                msg = await cmd_queue.get()
                op = msg.get("op")
                if op == "shutdown":
                    break
                if op == "reset":
                    agent.reset()
                    _bridge_emit({"type": "reset_ok"})
                    continue
                if op == "memory":
                    _bridge_emit({"type": "memory", "index": ws.memory.rebuild_index(), "notes": ws.memory.names(), "dream_due": agent.dream_due()})
                    continue
                if op == "dream":
                    if busy:
                        _bridge_emit({"type": "error", "error": "turn already in progress"})
                        continue
                    busy = True
                    try:
                        _bridge_emit({"type": "dream_start"})
                        _bridge_emit({"type": "dream_done", "content": await agent.dream()})
                    except Exception as e:
                        _bridge_emit({"type": "error", "error": f"dream failed: {e}"})
                    finally:
                        busy = False
                    continue
                if op == "rsl_status":
                    try:
                        rsl_mod = _load_twil_rsl()
                        _bridge_emit({
                            "type": "rsl_status",
                            "available": True,
                            "status": agent.rsl_status(model_id=msg.get("model_id")),
                            "models": rsl_mod.list_model_banks(ws.root),
                        })
                    except Exception as e:
                        _bridge_emit({"type": "rsl_status", "available": False, "error": str(e)})
                    continue
                if op == "rsl_evolve":
                    if busy:
                        _bridge_emit({"type": "error", "error": "turn already in progress", "rsl_id": msg.get("id")})
                        continue
                    busy = True
                    rsl_id = msg.get("id")
                    gens = max(1, min(20, int(msg.get("generations") or 1)))
                    try:
                        _bridge_emit({"type": "rsl_start", "rsl_id": rsl_id, "generations": gens})
                        res = await agent.evolve(
                            generations=gens,
                            model_id=msg.get("model_id"),
                            tasks_per_gen=max(1, min(16, int(msg.get("tasks_per_gen") or 4))),
                            k_rollouts=max(1, min(6, int(msg.get("k_rollouts") or 2))),
                            refine_depth=max(0, min(4, int(msg.get("refine_depth") or 2))),
                            eval_suite_limit=max(2, min(32, int(msg.get("eval_suite_limit") or 16))),
                        )
                        _bridge_emit({"type": "rsl_done", "rsl_id": rsl_id, **res})
                    except Exception as e:
                        _bridge_emit({"type": "error", "error": f"rsl_evolve failed: {e}", "rsl_id": rsl_id})
                    finally:
                        busy = False
                    continue
                if op == "status":
                    _bridge_emit({"type": "status", "tools": sorted(toolbox.tools), "busy": busy, "simulate": simulate,
                                  "mcp": str(Path(__file__).parent / "mcp.py")})
                    continue
                if op != "turn":
                    _bridge_emit({"type": "error", "error": f"unknown op {op!r}"})
                    continue
                if busy:
                    _bridge_emit({"type": "error", "error": "turn already in progress", "turn_id": msg.get("id")})
                    continue
                text = (msg.get("text") or "").strip()
                if not text:
                    _bridge_emit({"type": "error", "error": "empty turn text", "turn_id": msg.get("id")})
                    continue
                if msg.get("datetime"):
                    agent.datetime_block = str(msg["datetime"])
                if "always_allow" in msg:
                    perms.set_settings_always(msg.get("always_allow"))
                if "max_tokens" in msg:
                    agent.cfg.max_tokens = (int(msg["max_tokens"]) if msg["max_tokens"] not in (None, "") else None)
                busy = True
                turn_id = msg.get("id") or uuid.uuid4().hex
                try:
                    _bridge_emit({"type": "model_start", "iteration": 1, "turn_id": turn_id, "simulate": simulate})
                    result = await agent.run_turn(text)
                    _bridge_emit({"type": "done", "turn_id": turn_id, "content": result or "", "simulate": simulate})
                except Exception as e:
                    _bridge_emit({"type": "error", "error": str(e), "turn_id": turn_id})
                finally:
                    busy = False

if __name__ == "__main__":
    main()
