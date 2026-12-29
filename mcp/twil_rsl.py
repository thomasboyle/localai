"""TwIL Recursive Self-Learning (RSL) — weight-free, zero-external-data self-improvement.

Improves a frozen-weight TwIL model recursively without gradient updates or external datasets
by combining four closed-loop mechanisms:
  1. Verifiable Self-Play Curriculum (Absolute Zero / AZR-style task modalities):
     TwIL proposes self-contained deduction, abduction, induction, and property-verified
     math/logic/algorithmic problems validated deterministically in an AST-gated Python sandbox.
  2. Zone-of-Proximal-Development (ZPD) Frontier & Execution-Guided Recursive Solving:
     Focuses compute on tasks at TwIL's capability boundary (0 < pass@k < 1, or solved via
     deterministic execution-feedback critique & repair), parking currently-unsolvable tasks
     for automatic revisit after future generations promote.
  3. Contrastive Distillation into a Persistent Cognitive Bank:
     Extracts compact, actionable reasoning principles, failure-mode guards, and sandbox-verified
     reusable code primitives from (failure_trace, verified_success_trace) pairs, plus
     compression/merge mutations to keep context tight and KV-cache friendly.
  4. Strict Monotonic Validation Gate (Anti-Collapse Guarantee):
     Candidate bank updates are tested head-to-head against the incumbent bank on an accumulated
     verified validation suite and promoted ONLY on strict accuracy gain, lossless token-efficiency
     improvement, or lossless cognitive compression.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
from collections import Counter
import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Protocol


# ---------------------------------------------------------------------------
# Constants & TwIL-optimal defaults
# ---------------------------------------------------------------------------

DOMAINS = ("math", "algorithms", "logic", "code_synthesis")
TASK_TYPES = ("deduction", "abduction", "induction", "proof_check")

DEFAULT_CELLS: tuple[tuple[str, str], ...] = (
    ("math", "proof_check"),
    ("math", "deduction"),
    ("math", "abduction"),
    ("algorithms", "induction"),
    ("algorithms", "deduction"),
    ("algorithms", "abduction"),
    ("logic", "proof_check"),
    ("logic", "deduction"),
    ("code_synthesis", "induction"),
    ("code_synthesis", "abduction"),
)

# TwIL-8B shipped generation_config.json uses temperature=1.0, top_p=0.95 and needs
# presence_penalty=0.0 (penalizing repeated variables/symbols degrades long <think> traces).
TWIL_DEFAULT_TEMPERATURE = 1.0
TWIL_DEFAULT_TOP_P = 0.95
TWIL_DEFAULT_PRESENCE_PENALTY = 0.0

SAFE_STDLIB_MODULES = frozenset({
    "array",
    "bisect",
    "cmath",
    "collections",
    "copy",
    "dataclasses",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "json",
    "math",
    "numbers",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "typing",
})

FORBIDDEN_NAMES = frozenset({
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "getattr",
    "globals",
    "input",
    "locals",
    "memoryview",
    "open",
    "setattr",
    "vars",
})

FORBIDDEN_ATTRS = frozenset({
    "__bases__",
    "__builtins__",
    "__class__",
    "__closure__",
    "__code__",
    "__dict__",
    "__func__",
    "__globals__",
    "__import__",
    "__loader__",
    "__mro__",
    "__self__",
    "__spec__",
    "__subclasses__",
})

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")

_STANDARD_DECOYS: tuple[str, ...] = ("None", "0", "1", "-1", "''", "[]", "{}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _stem(word: str) -> str:
    w = word.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)]
    return w


_RETRIEVAL_STOPWORDS = frozenset(
    "the and for with from that this into onto than then when what which where while "
    "are was were been being have has had not but all any can could should would will "
    "only exact value literal python json answer task type domain difficulty input output "
    "return def function code following given find write clean general pure block object "
    "key containing end final mentally trace without running calling below such valid "
    "use tuple takes multiple arguments public examples unseen edge cases handle inside "
    "derive satisfying constraints always avoid check before".split()
)


def _structural_tokens(text: str) -> set[str]:
    """Extract mathematical & algorithmic symbol cues that regex word tokenizers drop."""
    s = text or ""
    out: set[str] = set()
    if "%" in s:
        out.update({"modular", "remainder", "mod"})
    if "<<" in s or ">>" in s or "^" in s or "bit_length" in s or "0b" in s:
        out.update({"bitwise", "bits"})
    if ".pop(" in s or "stack" in s.lower():
        out.add("stack")
    if "heapq" in s or "heappush" in s:
        out.add("heap")
    if "//" in s:
        out.add("divis")
    if "* 2" in s or "*2" in s:
        out.add("double")
    if "+ 1" in s or "+1" in s:
        out.add("addit")
    return out


def _retrieval_tokens(text: str) -> set[str]:
    return {t for t in _tokenize(text) if t not in _RETRIEVAL_STOPWORDS and len(t) >= 3} | _structural_tokens(text)


def _tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD_RE.findall((text or "").lower())]


def split_think(text: str) -> tuple[str, str]:
    """Separate <think>...</think> reasoning from the final answer."""
    if not text:
        return "", ""
    thinks = _THINK_RE.findall(text)
    cleaned = _THINK_RE.sub("", text).strip()
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        thinks.append(cleaned[idx + 7:].strip())
        cleaned = cleaned[:idx].strip()
    return "\n".join(t.strip() for t in thinks if t.strip()), cleaned


def _escape_control_chars_in_strings(raw: str) -> str:
    """Escape raw newlines/tabs inside JSON string literals produced by local LLMs."""
    out: list[str] = []
    in_str = False
    esc = False
    for ch in raw:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def _try_parse_json_dict(raw: str) -> dict[str, Any] | None:
    for s in (raw, _escape_control_chars_in_strings(raw)):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from model output (tolerating <think>, fences, and raw newlines)."""
    _, cleaned = split_think(text)
    candidates: list[str] = []
    for m in _JSON_BLOCK_RE.finditer(cleaned):
        candidates.append(m.group(1).strip())
    candidates.append(cleaned)
    for cand in candidates:
        if not cand:
            continue
        parsed = _try_parse_json_dict(cand)
        if parsed is not None:
            return parsed
        # Balanced brace scan for embedded JSON object
        start = cand.find("{")
        while start >= 0:
            depth = 0
            in_str = False
            esc = False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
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
                            parsed = _try_parse_json_dict(cand[start:i + 1])
                            if parsed is not None:
                                return parsed
                            break
            start = cand.find("{", start + 1)
    return None


def extract_python_code(text: str) -> str:
    """Extract Python code from fenced blocks or raw response."""
    _, cleaned = split_think(text)
    blocks = _CODE_BLOCK_RE.findall(cleaned)
    if blocks:
        return blocks[-1].strip()
    return cleaned.strip()


def extract_answer_expr(text: str) -> str:
    """Extract a Python literal/expression answer from JSON, fenced block, or FINAL: tag."""
    obj = extract_json_object(text)
    if obj and "answer" in obj:
        ans = obj["answer"]
        if isinstance(ans, str):
            s = ans.strip()
            if not s:
                return repr(s)
            try:
                node = ast.parse(s, mode="eval").body
                if isinstance(node, ast.Name):
                    return repr(s)
                return s
            except SyntaxError:
                return repr(s)
        return repr(ans)
    _, cleaned = split_think(text)
    m = re.search(r"(?:^|\n)\s*(?:FINAL|ANSWER)\s*:\s*(.+?)\s*$", cleaned, re.IGNORECASE)
    if m:
        return m.group(1).strip().strip("`")
    blocks = _CODE_BLOCK_RE.findall(cleaned)
    if blocks:
        return blocks[-1].strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return lines[-1].strip("`") if lines else ""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class Principle:
    id: str
    domain: str
    title: str
    rule: str
    failure_mode: str = ""
    tags: list[str] = field(default_factory=list)
    generation: int = 0
    uses: int = 0
    wins: int = 0
    active: bool = True

    @property
    def utility(self) -> float:
        return (self.wins + 1.0) / (self.uses + 2.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Principle:
        return cls(
            id=str(d["id"]),
            domain=str(d.get("domain") or "general"),
            title=str(d.get("title") or "")[:64],
            rule=str(d.get("rule") or "")[:260],
            failure_mode=str(d.get("failure_mode") or "")[:140],
            tags=[str(t).lower()[:32] for t in (d.get("tags") or [])][:8],
            generation=int(d.get("generation") or 0),
            uses=int(d.get("uses") or 0),
            wins=int(d.get("wins") or 0),
            active=bool(d.get("active", True)),
        )


@dataclass
class VerifiedPrimitive:
    id: str
    domain: str
    name: str
    signature: str
    code: str
    self_test: str
    tags: list[str] = field(default_factory=list)
    generation: int = 0
    uses: int = 0
    wins: int = 0
    active: bool = True

    @property
    def utility(self) -> float:
        return (self.wins + 1.0) / (self.uses + 2.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VerifiedPrimitive:
        return cls(
            id=str(d["id"]),
            domain=str(d.get("domain") or "algorithms"),
            name=str(d.get("name") or "")[:64],
            signature=str(d.get("signature") or "")[:140],
            code=str(d.get("code") or ""),
            self_test=str(d.get("self_test") or ""),
            tags=[str(t).lower()[:32] for t in (d.get("tags") or [])][:8],
            generation=int(d.get("generation") or 0),
            uses=int(d.get("uses") or 0),
            wins=int(d.get("wins") or 0),
            active=bool(d.get("active", True)),
        )


@dataclass
class Task:
    id: str
    task_type: str       # deduction | abduction | induction | proof_check
    domain: str          # math | algorithms | logic | code_synthesis
    difficulty: int      # 1..10
    prompt: str
    verifier_code: str   # defines verify(candidate_str) -> (bool, str) OR check(ans) -> bool
    answer_mode: str = "expr"  # expr | code
    reference_code: str = ""
    origin_generation: int = 0
    baseline_pass_rate: float = 0.0
    status: str = "frontier"   # frontier | anchor | parked
    content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Task:
        return cls(
            id=str(d["id"]),
            task_type=str(d["task_type"]),
            domain=str(d.get("domain") or "math"),
            difficulty=max(1, min(10, int(d.get("difficulty") or 1))),
            prompt=str(d["prompt"]),
            verifier_code=str(d["verifier_code"]),
            answer_mode=str(d.get("answer_mode") or "expr"),
            reference_code=str(d.get("reference_code") or ""),
            origin_generation=int(d.get("origin_generation") or 0),
            baseline_pass_rate=float(d.get("baseline_pass_rate") or 0.0),
            status=str(d.get("status") or "frontier"),
            content_hash=str(d.get("content_hash") or ""),
        )


@dataclass
class PolicyParams:
    temperature: float = TWIL_DEFAULT_TEMPERATURE
    top_p: float = TWIL_DEFAULT_TOP_P
    presence_penalty: float = TWIL_DEFAULT_PRESENCE_PENALTY
    think_budget: int = 2048
    max_tokens: int = 3072
    refine_depth: int = 2
    candidates: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PolicyParams:
        return cls(
            temperature=max(0.0, min(1.5, float(d.get("temperature", TWIL_DEFAULT_TEMPERATURE)))),
            top_p=max(0.1, min(1.0, float(d.get("top_p", TWIL_DEFAULT_TOP_P)))),
            presence_penalty=max(0.0, min(1.0, float(d.get("presence_penalty", TWIL_DEFAULT_PRESENCE_PENALTY)))),
            think_budget=max(256, min(32768, int(d.get("think_budget", 2048)))),
            max_tokens=max(512, min(40960, int(d.get("max_tokens", 3072)))),
            refine_depth=max(0, min(5, int(d.get("refine_depth", 2)))),
            candidates=max(1, min(6, int(d.get("candidates", 2)))),
        )


def scaled_solve_budgets(pol: PolicyParams, difficulty: int) -> tuple[int, int]:
    """Scale think_budget and max_tokens by task difficulty so early generations stay fast on local GPUs."""
    d = max(1, min(10, int(difficulty or 2)))
    if d <= 2:
        cap = 640
    elif d <= 4:
        cap = 1024
    elif d <= 6:
        cap = 1536
    else:
        cap = 2048
    think = min(pol.think_budget, cap)
    max_tok = min(pol.max_tokens, think + 768)
    return think, max(max_tok, think + 256)


def sanitize_proposed_expr(raw: str) -> tuple[str, str | None]:
    """Clean a proposed input/witness expression: strip inline # comments and `x = ` assignments,
    and reject self-referential calls like `f(7)` or boolean comparisons like `f(30) == (10, 42)`."""
    s = str(raw or "").strip()
    if not s:
        return "", "empty expression"
    # Strip trailing # comment outside quoted strings
    out: list[str] = []
    quote: str | None = None
    esc = False
    for ch in s:
        if quote is not None:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
                out.append(ch)
            elif ch == "#":
                break
            else:
                out.append(ch)
    cleaned = "".join(out).strip()
    # Strip leading `x = ...` or `input = ...` assignment prefix
    m = re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*(.+)$", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(1).strip()
    if not cleaned:
        return "", "empty expression after comment strip"
    try:
        node = ast.parse(cleaned, mode="eval").body
    except SyntaxError as exc:
        return cleaned, f"syntax error: {exc}"
    if isinstance(node, ast.Compare):
        return cleaned, "expression must be a value, not a comparison (e.g. avoid `f(x) == y`)"
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in ("f", "solve", "verify"):
            return cleaned, f"expression must be a raw input value, not a call to `{sub.func.id}(...)`"
    return cleaned, None


@dataclass
class Rollout:
    task_id: str
    passed: bool
    raw_output: str
    reasoning: str
    extracted_answer: str
    verifier_feedback: str
    tokens: int
    depth: int = 0
    used_principle_ids: list[str] = field(default_factory=list)


@dataclass
class EvalSummary:
    pass_rate: float
    passed: int
    total: int
    mean_tokens: float
    per_task: dict[str, bool]
    per_task_tokens: dict[str, int]
    per_task_principles: dict[str, list[str]]


@dataclass
class GenerationRecord:
    generation: int
    timestamp: str
    promoted: bool
    reason: str
    tasks_proposed: int
    tasks_verified: int
    frontier_tasks: int
    parked_solved: int
    before_pass_rate: float
    after_pass_rate: float
    before_mean_tokens: float
    after_mean_tokens: float
    regressions: int
    improvements: int
    mutations_proposed: int
    mutations_applied: int
    principle_count: int
    primitive_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GenerationRecord:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class EnhancementPassReport:
    start_value: float
    end_value: float
    delta: float
    start_passed: int
    end_passed: int
    eval_total: int
    start_mean_tokens: float
    end_mean_tokens: float
    token_delta_pct: float
    start_generation: int
    end_generation: int
    generations_attempted: int
    generations_promoted: int
    principles_before: int
    principles_after: int
    primitives_before: int
    primitives_after: int
    duration_seconds: float
    elapsed_seconds: float
    stop_reason: str
    stopped_safely: bool
    started_at: str
    finished_at: str
    tasks_proposed: int = 0
    tasks_verified: int = 0
    tasks_rejected: int = 0
    last_rejection_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EnhancementPassReport:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class ExecResult:
    ok: bool
    stdout: str
    stderr: str
    error: str = ""
    elapsed_ms: int = 0
    payload: Any = None


@dataclass
class LLMResponse:
    content: str
    reasoning: str = ""
    completion_tokens: int = 0


# ---------------------------------------------------------------------------
# Deterministic AST-Gated Python Execution Sandbox
# ---------------------------------------------------------------------------

def check_safe_ast(code: str) -> str | None:
    """Return an error message if `code` fails static safety checks, or None if safe."""
    if not code or not code.strip():
        return "empty code"
    if len(code) > 40_000:
        return "code exceeds 40KB limit"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax error: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_STDLIB_MODULES:
                    return f"disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                return "relative import disallowed"
            root = node.module.split(".")[0]
            if root not in SAFE_STDLIB_MODULES:
                return f"disallowed import: {node.module}"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                return f"disallowed identifier: {node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in {
                "__init__", "__repr__", "__str__", "__eq__", "__lt__", "__le__", "__gt__", "__ge__",
                "__hash__", "__len__", "__iter__", "__next__", "__getitem__", "__setitem__", "__contains__",
                "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__", "__neg__",
                "__bool__", "__call__", "__name__",
            }):
                return f"disallowed attribute: {node.attr}"
    return None


def _posix_limit_preexec(cpu_s: int) -> Callable[[], None] | None:
    if os.name != "posix":
        return None
    try:
        import resource
    except ImportError:
        return None

    def _apply() -> None:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        except (OSError, ValueError):
            pass

    return _apply


def _sandbox_env() -> dict[str, str]:
    """Build a reliable cross-platform environment for the Python sandbox (matching mcp.py)."""
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    path_key = next((k for k in env if k.lower() == "path"), "PATH")
    py_dir = os.path.dirname(sys.executable)
    if py_dir:
        cur_parts = [p for p in env.get(path_key, "").split(os.pathsep) if p]
        if not cur_parts or cur_parts[0].lower() != py_dir.lower():
            env[path_key] = os.pathsep.join([py_dir] + [p for p in cur_parts if p.lower() != py_dir.lower()])
    return env


class SandboxedVerifier:
    """Runs pure-Python code and deterministic task verifiers in an isolated subprocess."""

    def __init__(self, timeout_s: float = 8.0, max_output_bytes: int = 32_768) -> None:
        self.timeout_s = float(timeout_s)
        self.max_output_bytes = int(max_output_bytes)

    def self_check(self) -> tuple[bool, int, str]:
        """Fast health check verifying the Python subprocess sandbox works on this host."""
        res = self.run_python("print('__RSL_SANDBOX_OK__')", timeout_s=max(5.0, self.timeout_s), skip_ast=True)
        if res.ok and "__RSL_SANDBOX_OK__" in res.stdout:
            return True, res.elapsed_ms, "ok"
        return False, res.elapsed_ms, res.error or "sandbox produced no output"

    def run_python(self, code: str, *, timeout_s: float | None = None, skip_ast: bool = False) -> ExecResult:
        if not skip_ast:
            err = check_safe_ast(code)
            if err:
                return ExecResult(ok=False, stdout="", stderr="", error=f"safety: {err}")

        t0 = time.monotonic()
        lim = float(timeout_s if timeout_s is not None else self.timeout_s)
        tmp_path: str | None = None
        proc: subprocess.Popen[str] | None = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as tf:
                tf.write(code)
                tmp_path = tf.name
            # stdin=DEVNULL prevents Windows child processes from inheriting live.py's bridge pipe and hanging!
            popen_kw: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "env": _sandbox_env(),
            }
            if os.name == "nt":
                popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            else:
                popen_kw["start_new_session"] = True
                popen_kw["preexec_fn"] = _posix_limit_preexec(max(2, int(math.ceil(lim)) + 1))

            proc = subprocess.Popen([sys.executable, tmp_path], **popen_kw)
            try:
                raw_out, raw_err = proc.communicate(timeout=lim)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    try:
                        subprocess.run(
                            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            timeout=3,
                        )
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                else:
                    try:
                        import signal as _sig
                        os.killpg(proc.pid, _sig.SIGKILL)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                try:
                    proc.communicate(timeout=1)
                except Exception:
                    for h in (proc.stdout, proc.stderr):
                        if h is not None:
                            try:
                                h.close()
                            except Exception:
                                pass
                elapsed = int((time.monotonic() - t0) * 1000)
                return ExecResult(ok=False, stdout="", stderr="", error=f"timeout after {lim:.1f}s", elapsed_ms=elapsed)

            elapsed = int((time.monotonic() - t0) * 1000)
            stdout = (raw_out or "")[:self.max_output_bytes]
            stderr = (raw_err or "")[:self.max_output_bytes]
            if proc.returncode != 0:
                msg = stderr.strip().splitlines()[-1] if stderr.strip() else f"exit code {proc.returncode}"
                return ExecResult(ok=False, stdout=stdout, stderr=stderr, error=msg, elapsed_ms=elapsed)
            return ExecResult(ok=True, stdout=stdout, stderr=stderr, elapsed_ms=elapsed)
        except OSError as exc:
            elapsed = int((time.monotonic() - t0) * 1000)
            return ExecResult(ok=False, stdout="", stderr="", error=str(exc), elapsed_ms=elapsed)
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _eval_program_batch(
        self,
        program_code: str,
        input_exprs: list[str],
        *,
        check_determinism: bool = False,
    ) -> tuple[list[str] | None, str]:
        """Evaluate `program_code` across all `input_exprs` in ONE single sandboxed subprocess."""
        err = check_safe_ast(program_code)
        if err:
            return None, f"program {err}"
        for expr in input_exprs:
            err = check_safe_ast(f"__x = ({expr})")
            if err:
                return None, f"input {expr!r} {err}"

        cases_code = ",\n    ".join(f"({idx}, {expr!r}, ({expr}))" for idx, expr in enumerate(input_exprs))
        det_flag = "True" if check_determinism else "False"
        driver = (
            "import copy, json\n"
            f"{program_code}\n\n"
            "__fn = globals().get('f') or globals().get('solve')\n"
            "if not callable(__fn):\n"
            "    raise ValueError('program must define callable f(...) or solve(...)')\n"
            "def __call_one(val):\n"
            "    if isinstance(val, tuple) and getattr(__fn, '__code__', None) and __fn.__code__.co_argcount > 1:\n"
            "        return __fn(*val)\n"
            "    return __fn(val)\n"
            f"__INPUTS = [\n    {cases_code}\n]\n"
            "__OUTS = []\n"
            "for __idx, __label, __val in __INPUTS:\n"
            "    try:\n"
            "        __r1 = repr(__call_one(copy.deepcopy(__val)))\n"
            f"        if {det_flag}:\n"
            "            __r2 = repr(__call_one(copy.deepcopy(__val)))\n"
            "            if __r1 != __r2:\n"
            "                print('__RSL_BATCH__' + json.dumps({'ok': False, 'err': 'non-deterministic program'}))\n"
            "                raise SystemExit(0)\n"
            "        __OUTS.append(__r1)\n"
            "    except Exception as __exc:\n"
            "        print('__RSL_BATCH__' + json.dumps({'ok': False, 'err': f'failed on {__label}: {__exc}'}))\n"
            "        raise SystemExit(0)\n"
            "print('__RSL_BATCH__' + json.dumps({'ok': True, 'outputs': __OUTS}))\n"
        )
        res = self.run_python(driver, skip_ast=True)
        if not res.ok:
            return None, res.error
        for line in reversed(res.stdout.splitlines()):
            if line.startswith("__RSL_BATCH__"):
                try:
                    obj = json.loads(line[len("__RSL_BATCH__"):])
                    if obj.get("ok"):
                        return [str(x) for x in (obj.get("outputs") or [])], "ok"
                    return None, str(obj.get("err") or "evaluation failed")
                except json.JSONDecodeError:
                    break
        return None, "missing structured output"

    # ---- Deterministic Zero-Data Task Constructors ----

    def build_deduction_task(
        self,
        *,
        program_code: str,
        input_expr: str,
        domain: str,
        difficulty: int,
        generation: int,
    ) -> tuple[Task | None, str]:
        """Deduction: execute f(x) twice in one sandbox run to get exact deterministic y."""
        input_expr, clean_err = sanitize_proposed_expr(input_expr)
        if clean_err:
            return None, f"deduction input invalid: {clean_err}"
        outs, msg = self._eval_program_batch(program_code, [input_expr], check_determinism=True)
        if outs is None or len(outs) != 1:
            return None, f"deduction oracle failed: {msg}"
        expected_repr = outs[0]
        if len(expected_repr) > 2000:
            return None, "expected output too large"
        if check_safe_ast(f"__expected = ({expected_repr})") is not None:
            return None, "output repr is not a safe Python literal/expression"

        verifier_code = (
            f"__EXPECTED = ({expected_repr})\n"
            "def verify(candidate_expr):\n"
            "    if candidate_expr == __EXPECTED:\n"
            "        return True, 'exact match'\n"
            "    return False, f'expected {__EXPECTED!r}, got {candidate_expr!r}'\n"
        )
        prompt = (
            f"Task type: DEDUCTION ({domain}, difficulty {difficulty}/10).\n"
            "Without running Python, mentally trace the exact output of the following function on the given input.\n\n"
            f"```python\n{program_code.strip()}\n```\n\n"
            f"Input: `{input_expr.strip()}`\n\n"
            "Return ONLY a JSON object with key `answer` containing the exact Python literal value "
            "(or end with `FINAL: <python_literal>`)."
        )
        chash = _sha16(f"deduction|{program_code.strip()}|{input_expr.strip()}")
        task = Task(
            id=f"ded_{chash[:10]}",
            task_type="deduction",
            domain=domain,
            difficulty=difficulty,
            prompt=prompt,
            verifier_code=verifier_code,
            answer_mode="expr",
            reference_code=expected_repr,
            origin_generation=generation,
            content_hash=chash,
        )
        return task, "ok"

    def build_abduction_task(
        self,
        *,
        program_code: str,
        witness_input_expr: str,
        domain: str,
        difficulty: int,
        generation: int,
    ) -> tuple[Task | None, str]:
        """Abduction: execute f(x0) -> y in one sandbox run, reject trivial decoy preimages, hide x0."""
        witness_input_expr, clean_err = sanitize_proposed_expr(witness_input_expr)
        if clean_err:
            return None, f"abduction witness invalid: {clean_err}"
        outs, msg = self._eval_program_batch(program_code, [witness_input_expr], check_determinism=True)
        if outs is None or len(outs) != 1:
            return None, f"abduction oracle failed: {msg}"
        target_repr = outs[0]
        if len(target_repr) > 2000:
            return None, "target output too large"
        if check_safe_ast(f"__target = ({target_repr})") is not None:
            return None, "target repr is not a safe Python expression"

        # Anti-triviality check: reject abduction targets trivially hit by >=2 standard decoys
        decoy_script = (
            f"{program_code.strip()}\n\n"
            "__fn = globals().get('f') or globals().get('solve')\n"
            f"__w = ({witness_input_expr})\n"
            f"__t = ({target_repr})\n"
            "__hits = 0\n"
            "for __d in [0, 1, -1, [], [0], '', None]:\n"
            "    if __d == __w:\n"
            "        continue\n"
            "    try:\n"
            "        __o = (__fn(*__d) if isinstance(__d, tuple) and getattr(__fn, '__code__', None) and __fn.__code__.co_argcount > 1 else __fn(__d))\n"
            "        if __o == __t:\n"
            "            __hits += 1\n"
            "    except Exception:\n"
            "        pass\n"
            "print(f'__RSL_DECOY_HITS__{__hits}')\n"
        )
        dres = self.run_python(decoy_script, skip_ast=True)
        if dres.ok:
            for ln in reversed(dres.stdout.splitlines()):
                if ln.startswith("__RSL_DECOY_HITS__"):
                    try:
                        if int(ln[len("__RSL_DECOY_HITS__"):]) >= 2:
                            return None, f"trivial abduction target {target_repr} (satisfied by multiple decoys)"
                    except ValueError:
                        pass
                    break

        verifier_code = (
            f"{program_code.strip()}\n\n"
            f"__TARGET = ({target_repr})\n"
            "def verify(candidate_expr):\n"
            "    __fn = globals().get('f') or globals().get('solve')\n"
            "    __out = (__fn(*candidate_expr) if isinstance(candidate_expr, tuple) "
            "and getattr(__fn, '__code__', None) and __fn.__code__.co_argcount > 1 "
            "else __fn(candidate_expr))\n"
            "    if __out == __TARGET:\n"
            "        return True, 'valid preimage'\n"
            "    return False, f'f({candidate_expr!r}) = {__out!r}, expected {__TARGET!r}'\n"
        )
        prompt = (
            f"Task type: ABDUCTION ({domain}, difficulty {difficulty}/10).\n"
            "Find ANY valid input `x` (use a tuple if the function takes multiple arguments) "
            "such that calling the function below returns the exact target output.\n\n"
            f"```python\n{program_code.strip()}\n```\n\n"
            f"Target output: `{target_repr}`\n\n"
            "Return ONLY a JSON object with key `answer` containing the Python literal input "
            "(or end with `FINAL: <python_literal>`)."
        )
        chash = _sha16(f"abduction|{program_code.strip()}|{target_repr}")
        task = Task(
            id=f"abd_{chash[:10]}",
            task_type="abduction",
            domain=domain,
            difficulty=difficulty,
            prompt=prompt,
            verifier_code=verifier_code,
            answer_mode="expr",
            reference_code=witness_input_expr,
            origin_generation=generation,
            content_hash=chash,
        )
        return task, "ok"

    def build_induction_task(
        self,
        *,
        description: str,
        spec_code: str,
        public_inputs: list[str],
        hidden_inputs: list[str],
        domain: str,
        difficulty: int,
        generation: int,
    ) -> tuple[Task | None, str]:
        """Induction: hide reference `solve(...)`, expose description + public I/O, verify on public + hidden."""
        err = check_safe_ast(spec_code)
        if err:
            return None, f"spec {err}"
        if len(public_inputs) < 2 or len(hidden_inputs) < 2:
            return None, "induction requires >=2 public and >=2 hidden test inputs"
        clean_pub: list[str] = []
        clean_hid: list[str] = []
        for expr in public_inputs:
            ce, cerr = sanitize_proposed_expr(expr)
            if cerr:
                return None, f"public input {expr!r} invalid: {cerr}"
            clean_pub.append(ce)
        for expr in hidden_inputs:
            ce, cerr = sanitize_proposed_expr(expr)
            if cerr:
                return None, f"hidden input {expr!r} invalid: {cerr}"
            clean_hid.append(ce)
        public_inputs = clean_pub
        hidden_inputs = clean_hid
        all_inputs = list(public_inputs) + list(hidden_inputs)
        outputs, msg = self._eval_program_batch(spec_code, all_inputs, check_determinism=False)
        if outputs is None or len(outputs) != len(all_inputs):
            return None, f"spec {msg}"
        for expr, out_repr in zip(all_inputs, outputs):
            if check_safe_ast(f"__v = ({out_repr})") is not None:
                return None, f"unsafe output repr on {expr}"
        if len(set(outputs)) < 2:
            return None, "trivial constant spec (fewer than 2 distinct outputs)"

        pub_pairs = list(zip(public_inputs, outputs[:len(public_inputs)]))
        all_pairs_code = ",\n    ".join(f"(({inp}), ({out}))" for inp, out in zip(all_inputs, outputs))
        verifier_code = (
            f"__CASES = [\n    {all_pairs_code}\n]\n"
            "def verify_module(ns):\n"
            "    fn = ns.get('solve') or ns.get('f')\n"
            "    if not callable(fn):\n"
            "        return False, 'candidate code must define callable solve(...)'\n"
            "    for idx, (inp, expected) in enumerate(__CASES):\n"
            "        got = (fn(*inp) if isinstance(inp, tuple) and getattr(fn, '__code__', None) "
            "and fn.__code__.co_argcount > 1 else fn(inp))\n"
            "        if got != expected:\n"
            "            return False, f'case {idx} failed on input {inp!r}: expected {expected!r}, got {got!r}'\n"
            "    return True, f'passed all {len(__CASES)} tests'\n"
        )
        examples_md = "\n".join(f"- `{inp}` -> `{out}`" for inp, out in pub_pairs)
        prompt = (
            f"Task type: INDUCTION ({domain}, difficulty {difficulty}/10).\n"
            f"{description.strip()}\n\n"
            f"Public input -> output examples:\n{examples_md}\n\n"
            "Write a clean, general pure-Python function `solve(...)` that handles both the examples "
            "and unseen edge cases. Return your implementation inside a ```python``` code block."
        )
        chash = _sha16(f"induction|{description.strip()}|{all_pairs_code}")
        task = Task(
            id=f"ind_{chash[:10]}",
            task_type="induction",
            domain=domain,
            difficulty=difficulty,
            prompt=prompt,
            verifier_code=verifier_code,
            answer_mode="code",
            reference_code=spec_code.strip(),
            origin_generation=generation,
            content_hash=chash,
        )
        return task, "ok"

    def build_proof_check_task(
        self,
        *,
        description: str,
        verifier_code: str,
        witness_answer_expr: str,
        domain: str,
        difficulty: int,
        generation: int,
    ) -> tuple[Task | None, str]:
        """Proof/Property check: verify witness passes AND standard decoys fail (anti-gaming)."""
        err = check_safe_ast(verifier_code)
        if err:
            return None, f"verifier {err}"
        witness_answer_expr, clean_err = sanitize_proposed_expr(witness_answer_expr)
        if clean_err:
            return None, f"witness invalid: {clean_err}"
        err = check_safe_ast(f"__w = ({witness_answer_expr})")
        if err:
            return None, f"witness {err}"

        decoy_list = ", ".join(_STANDARD_DECOYS)
        check_script = (
            "import json\n"
            f"{verifier_code.strip()}\n\n"
            "__vfn = globals().get('verify')\n"
            "if not callable(__vfn):\n"
            "    raise ValueError('verifier_code must define callable verify(ans)')\n"
            f"__w = ({witness_answer_expr})\n"
            "if not bool(__vfn(__w)):\n"
            "    raise ValueError('witness failed verify()')\n"
            "__rejected = 0\n"
            f"for __d in [{decoy_list}]:\n"
            "    if __d == __w:\n"
            "        continue\n"
            "    try:\n"
            "        if bool(__vfn(__d)):\n"
            "            raise ValueError(f'trivial verifier accepted decoy {__d!r}')\n"
            "        __rejected += 1\n"
            "    except ValueError:\n"
            "        raise\n"
            "    except Exception:\n"
            "        __rejected += 1\n"
            "if __rejected < 3:\n"
            "    raise ValueError('verifier did not reject enough decoys')\n"
            "print('__RSL_OK__')\n"
        )
        res = self.run_python(check_script, skip_ast=True)
        if not res.ok or "__RSL_OK__" not in res.stdout:
            return None, f"proof_check validation failed: {res.error}"

        wrapped_verifier = (
            f"{verifier_code.strip()}\n\n"
            "__USER_VERIFY = verify\n"
            "def verify(candidate_expr):\n"
            "    ok = bool(__USER_VERIFY(candidate_expr))\n"
            "    return (True, 'property verified') if ok else (False, f'verify({candidate_expr!r}) returned False')\n"
        )
        prompt = (
            f"Task type: PROOF / PROPERTY SYNTHESIS ({domain}, difficulty {difficulty}/10).\n"
            f"{description.strip()}\n\n"
            "Derive an exact answer satisfying all constraints. Return ONLY a JSON object with key "
            "`answer` containing the Python literal value (or end with `FINAL: <python_literal>`)."
        )
        chash = _sha16(f"proof_check|{description.strip()}|{verifier_code.strip()}")
        task = Task(
            id=f"prf_{chash[:10]}",
            task_type="proof_check",
            domain=domain,
            difficulty=difficulty,
            prompt=prompt,
            verifier_code=wrapped_verifier,
            answer_mode="expr",
            reference_code=witness_answer_expr,
            origin_generation=generation,
            content_hash=chash,
        )
        return task, "ok"

    def verify_solution(self, task: Task, raw_output: str) -> tuple[bool, str, str]:
        """Deterministically grade a solver response against `task.verifier_code`."""
        if task.answer_mode == "code":
            code = extract_python_code(raw_output)
            err = check_safe_ast(code)
            if err:
                return False, f"candidate code rejected ({err})", code
            driver = (
                "import json\n"
                f"{task.verifier_code}\n\n"
                "__ns = {}\n"
                f"__CAND = {code!r}\n"
                "exec(compile(__CAND, '<candidate>', 'exec'), __ns, __ns)\n"
                "__ok, __msg = verify_module(__ns)\n"
                "print('__RSL_GRADE__' + json.dumps({'ok': bool(__ok), 'msg': str(__msg)}))\n"
            )
            res = self.run_python(driver, skip_ast=True)
            if not res.ok:
                return False, f"execution error: {res.error}", code
            for line in reversed(res.stdout.splitlines()):
                if line.startswith("__RSL_GRADE__"):
                    obj = json.loads(line[len("__RSL_GRADE__"):])
                    return bool(obj["ok"]), str(obj["msg"]), code
            return False, "verifier produced no grade", code

        # Expression / literal answer mode
        expr = extract_answer_expr(raw_output)
        err = check_safe_ast(f"__cand = ({expr})")
        if err:
            return False, f"answer parse/safety error ({err}) for {expr!r}", expr
        driver = (
            "import json\n"
            f"{task.verifier_code}\n\n"
            f"__cand = ({expr})\n"
            "__ok, __msg = verify(__cand)\n"
            "print('__RSL_GRADE__' + json.dumps({'ok': bool(__ok), 'msg': str(__msg)}))\n"
        )
        res = self.run_python(driver, skip_ast=True)
        if not res.ok:
            return False, f"verification error: {res.error}", expr
        for line in reversed(res.stdout.splitlines()):
            if line.startswith("__RSL_GRADE__"):
                obj = json.loads(line[len("__RSL_GRADE__"):])
                return bool(obj["ok"]), str(obj["msg"]), expr
        return False, "verifier produced no grade", expr

    def verify_primitive(self, code: str, self_test: str) -> tuple[bool, str]:
        """Verify a reusable Python primitive against its self-test assertions in the sandbox."""
        err = check_safe_ast(code)
        if err:
            return False, f"primitive code {err}"
        err = check_safe_ast(self_test)
        if err:
            return False, f"primitive test {err}"
        if "assert" not in self_test:
            return False, "primitive self_test must contain at least one assert"
        script = f"{code.strip()}\n\n{self_test.strip()}\nprint('__RSL_PRIM_OK__')\n"
        res = self.run_python(script, skip_ast=True)
        if res.ok and "__RSL_PRIM_OK__" in res.stdout:
            return True, "verified"
        return False, res.error or "self-test failed"


# ---------------------------------------------------------------------------
# Curriculum Controller (Zone of Proximal Development)
# ---------------------------------------------------------------------------

@dataclass
class CellState:
    domain: str
    task_type: str
    difficulty: int = 5
    recent_pass_rates: list[float] = field(default_factory=list)
    total_tasks: int = 0
    proposal_attempts: int = 0

    def record(self, pass_rate: float) -> None:
        pr = float(pass_rate)
        self.total_tasks += 1
        self.recent_pass_rates.append(pr)
        if len(self.recent_pass_rates) > 6:
            self.recent_pass_rates = self.recent_pass_rates[-6:]
        # Fast ZPD adaptation: jump immediately when clearly too easy or too hard
        if pr >= 0.99:
            self.difficulty = min(10, self.difficulty + 2)
            self.recent_pass_rates = self.recent_pass_rates[-1:]
            return
        if pr <= 0.0:
            self.difficulty = max(1, self.difficulty - 1)
            self.recent_pass_rates = self.recent_pass_rates[-1:]
            return
        if len(self.recent_pass_rates) >= 2:
            avg = sum(self.recent_pass_rates[-3:]) / min(3, len(self.recent_pass_rates))
            if avg >= 0.80:
                self.difficulty = min(10, self.difficulty + 1)
                self.recent_pass_rates = self.recent_pass_rates[-1:]
            elif avg <= 0.15:
                self.difficulty = max(1, self.difficulty - 1)
                self.recent_pass_rates = self.recent_pass_rates[-1:]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CellState:
        total = int(d.get("total_tasks") or 0)
        raw_diff = int(d.get("difficulty") or 5)
        # Upgrade untouched legacy cells saved at old default difficulty=2 up to difficulty=5
        if total == 0 and raw_diff <= 2:
            raw_diff = 5
        return cls(
            domain=str(d["domain"]),
            task_type=str(d["task_type"]),
            difficulty=max(1, min(10, raw_diff)),
            recent_pass_rates=[float(x) for x in (d.get("recent_pass_rates") or [])][-6:],
            total_tasks=total,
            proposal_attempts=int(d.get("proposal_attempts") or 0),
        )


class CurriculumController:
    """Adaptive ZPD scheduler across (domain, task_type) cells."""

    def __init__(self, cells: dict[str, CellState] | None = None) -> None:
        self.cells: dict[str, CellState] = {}
        for dom, tt in DEFAULT_CELLS:
            key = f"{dom}:{tt}"
            self.cells[key] = CellState(domain=dom, task_type=tt)
        if cells:
            self.cells.update(cells)

    def select_slots(self, count: int) -> list[CellState]:
        """Select `count` cells balancing under-explored cells, rotation on rejections, and ZPD sweet-spot cells."""
        def _priority(cell: CellState) -> tuple[float, int, str]:
            if cell.total_tasks == 0:
                return (0.15 * cell.proposal_attempts, cell.proposal_attempts, f"{cell.domain}:{cell.task_type}")
            avg = sum(cell.recent_pass_rates) / max(1, len(cell.recent_pass_rates))
            # Distance from ideal ZPD pass rate (~0.45); smaller is higher priority
            zpd_dist = abs(avg - 0.45)
            return (zpd_dist + 0.08 * cell.total_tasks + 0.04 * cell.proposal_attempts, cell.total_tasks, f"{cell.domain}:{cell.task_type}")

        ordered = sorted(self.cells.values(), key=_priority)
        out: list[CellState] = []
        for i in range(max(0, count)):
            out.append(ordered[i % len(ordered)])
        return out

    def record(self, domain: str, task_type: str, pass_rate: float) -> CellState:
        key = f"{domain}:{task_type}"
        cell = self.cells.get(key)
        if cell is None:
            cell = CellState(domain=domain, task_type=task_type)
            self.cells[key] = cell
        cell.record(pass_rate)
        return cell

    def to_dict(self) -> dict[str, Any]:
        return {k: v.to_dict() for k, v in sorted(self.cells.items())}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CurriculumController:
        cells = {k: CellState.from_dict(v) for k, v in (d or {}).items() if isinstance(v, dict)}
        return cls(cells)


# ---------------------------------------------------------------------------
# Cognitive Bank (Persistent, Versioned, Rollback-Safe, KV-Cache Friendly)
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


class CognitiveBank:
    """Persistent evolving skill, principle, primitive, and policy store for TwIL."""

    MAX_PRINCIPLES = 48
    MAX_PRIMITIVES = 24
    MAX_VALIDATION_TASKS = 64
    MAX_FRONTIER_QUEUE = 48

    def __init__(self, root: Path, *, model_id: str = "", model_key: str = "") -> None:
        self.root = Path(root)
        self.bank_file = self.root / "bank.json"
        self.snapshots_dir = self.root / "snapshots"
        self.model_id: str = str(model_id or "")
        self.model_key: str = str(model_key or (normalize_model_key(model_id) if model_id else "default"))
        self.generation: int = 0
        self.principles: dict[str, Principle] = {}
        self.primitives: dict[str, VerifiedPrimitive] = {}
        self.policy: dict[str, PolicyParams] = {d: PolicyParams() for d in DOMAINS}
        self.curriculum = CurriculumController()
        self.validation_suite: dict[str, Task] = {}
        self.frontier_queue: dict[str, Task] = {}
        self.history: list[GenerationRecord] = []
        self.last_pass: EnhancementPassReport | None = None
        self.pass_history: list[EnhancementPassReport] = []
        self._next_pid: int = 1
        self._next_fnid: int = 1
        self._reranker: Any = False  # lazy sentinel: False = not attempted
        if self.bank_file.is_file():
            self.load()
            if model_id and not self.model_id:
                self.model_id = str(model_id)
            if model_key:
                self.model_key = str(model_key)

    def _get_reranker(self) -> Any:
        if self._reranker is False:
            self._reranker = None
            try:
                here = Path(__file__).resolve().parent
                if str(here) not in sys.path:
                    sys.path.insert(0, str(here))
                import rerank  # type: ignore
                self._reranker = rerank.load()
            except Exception:
                self._reranker = None
        return self._reranker

    def clone(self) -> CognitiveBank:
        """Return an in-memory deep copy for candidate mutation & validation without touching disk."""
        c = CognitiveBank.__new__(CognitiveBank)
        c.root = self.root
        c.bank_file = self.bank_file
        c.snapshots_dir = self.snapshots_dir
        c.model_id = self.model_id
        c.model_key = self.model_key
        c.generation = self.generation
        c.principles = copy.deepcopy(self.principles)
        c.primitives = copy.deepcopy(self.primitives)
        c.policy = copy.deepcopy(self.policy)
        c.curriculum = copy.deepcopy(self.curriculum)
        c.validation_suite = copy.deepcopy(self.validation_suite)
        c.frontier_queue = copy.deepcopy(self.frontier_queue)
        c.history = copy.deepcopy(self.history)
        c.last_pass = copy.deepcopy(self.last_pass)
        c.pass_history = copy.deepcopy(self.pass_history)
        c._next_pid = self._next_pid
        c._next_fnid = self._next_fnid
        c._reranker = self._reranker
        return c

    def active_principles(self) -> list[Principle]:
        return [p for p in self.principles.values() if p.active]

    def active_primitives(self) -> list[VerifiedPrimitive]:
        return [p for p in self.primitives.values() if p.active]

    def policy_for(self, domain: str) -> PolicyParams:
        return self.policy.get(domain) or PolicyParams()

    def has_task_hash(self, content_hash: str) -> bool:
        if not content_hash:
            return False
        for t in self.validation_suite.values():
            if t.content_hash == content_hash:
                return True
        for t in self.frontier_queue.values():
            if t.content_hash == content_hash:
                return True
        return False

    def add_validation_task(self, task: Task) -> None:
        self.validation_suite[task.id] = task
        self.frontier_queue.pop(task.id, None)
        if len(self.validation_suite) > self.MAX_VALIDATION_TASKS:
            # Keep frontier & highest-difficulty tasks; evict oldest trivial anchors first
            ordered = sorted(
                self.validation_suite.values(),
                key=lambda t: (t.status == "anchor", -t.difficulty, t.origin_generation, t.id),
            )
            evict = ordered[-1]
            self.validation_suite.pop(evict.id, None)

    def park_frontier_task(self, task: Task) -> None:
        task.status = "parked"
        self.frontier_queue[task.id] = task
        if len(self.frontier_queue) > self.MAX_FRONTIER_QUEUE:
            oldest = sorted(self.frontier_queue.values(), key=lambda t: (t.origin_generation, t.id))[0]
            self.frontier_queue.pop(oldest.id, None)

    # ---- Mutations ----

    def apply_mutations(
        self,
        mutations: list[dict[str, Any]],
        *,
        generation: int,
        verifier: SandboxedVerifier | None = None,
    ) -> tuple[int, list[str]]:
        """Apply structured mutations to this bank in-place. Returns (applied_count, notes)."""
        applied = 0
        notes: list[str] = []
        for mut in mutations:
            if not isinstance(mut, dict):
                continue
            op = str(mut.get("op") or "").strip().lower()
            if op == "add_principle":
                rule = " ".join(str(mut.get("rule") or "").split())[:260]
                title = " ".join(str(mut.get("title") or rule[:48]).split())[:64]
                if len(rule) < 12:
                    continue
                # Deduplicate near-identical rules
                rule_toks = set(_tokenize(rule))
                dup = False
                for existing in self.active_principles():
                    ex_toks = set(_tokenize(existing.rule))
                    if rule_toks and ex_toks:
                        jaccard = len(rule_toks & ex_toks) / max(1, len(rule_toks | ex_toks))
                        if jaccard >= 0.78:
                            dup = True
                            break
                if dup:
                    notes.append(f"skipped duplicate principle: {title}")
                    continue
                pid = f"p_{self._next_pid:03d}"
                self._next_pid += 1
                dom = str(mut.get("domain") or "general").lower()
                if dom not in DOMAINS and dom != "general":
                    dom = "general"
                self.principles[pid] = Principle(
                    id=pid,
                    domain=dom,
                    title=title,
                    rule=rule,
                    failure_mode=" ".join(str(mut.get("failure_mode") or "").split())[:140],
                    tags=[str(t).lower()[:32] for t in (mut.get("tags") or [])][:8],
                    generation=generation,
                )
                applied += 1
                notes.append(f"added {pid}: {title}")

            elif op == "refine_principle":
                pid = str(mut.get("id") or "")
                p = self.principles.get(pid)
                new_rule = " ".join(str(mut.get("rule") or "").split())[:260]
                if p and p.active and len(new_rule) >= 12 and new_rule != p.rule:
                    p.rule = new_rule
                    if mut.get("title"):
                        p.title = " ".join(str(mut["title"]).split())[:64]
                    if mut.get("failure_mode"):
                        p.failure_mode = " ".join(str(mut["failure_mode"]).split())[:140]
                    if isinstance(mut.get("tags"), list):
                        p.tags = [str(t).lower()[:32] for t in mut["tags"]][:8]
                    p.generation = generation
                    applied += 1
                    notes.append(f"refined {pid}")

            elif op == "merge_principles":
                ids = [str(x) for x in (mut.get("ids") or []) if str(x) in self.principles and self.principles[str(x)].active]
                new_rule = " ".join(str(mut.get("rule") or "").split())[:260]
                if len(ids) >= 2 and len(new_rule) >= 12:
                    wins = sum(self.principles[i].wins for i in ids)
                    uses = sum(self.principles[i].uses for i in ids)
                    tags: list[str] = []
                    for i in ids:
                        self.principles[i].active = False
                        tags.extend(self.principles[i].tags)
                    pid = f"p_{self._next_pid:03d}"
                    self._next_pid += 1
                    dom = str(mut.get("domain") or self.principles[ids[0]].domain).lower()
                    self.principles[pid] = Principle(
                        id=pid,
                        domain=dom if dom in DOMAINS or dom == "general" else "general",
                        title=" ".join(str(mut.get("title") or new_rule[:48]).split())[:64],
                        rule=new_rule,
                        failure_mode=" ".join(str(mut.get("failure_mode") or "").split())[:140],
                        tags=list(dict.fromkeys([str(t).lower()[:32] for t in (mut.get("tags") or tags)]))[:8],
                        generation=generation,
                        uses=uses,
                        wins=wins,
                    )
                    applied += 1
                    notes.append(f"merged {','.join(ids)} -> {pid}")

            elif op == "prune_principle":
                pid = str(mut.get("id") or "")
                p = self.principles.get(pid)
                if p and p.active:
                    p.active = False
                    applied += 1
                    notes.append(f"pruned {pid}")

            elif op == "add_primitive":
                name = re.sub(r"[^a-zA-Z0-9_]", "", str(mut.get("name") or ""))[:64]
                code = str(mut.get("code") or "").strip()
                self_test = str(mut.get("self_test") or "").strip()
                if not name or not code or not self_test:
                    continue
                if verifier is not None:
                    ok, msg = verifier.verify_primitive(code, self_test)
                    if not ok:
                        notes.append(f"rejected unverified primitive {name}: {msg}")
                        continue
                fnid = f"fn_{self._next_fnid:03d}"
                self._next_fnid += 1
                dom = str(mut.get("domain") or "algorithms").lower()
                self.primitives[fnid] = VerifiedPrimitive(
                    id=fnid,
                    domain=dom if dom in DOMAINS else "algorithms",
                    name=name,
                    signature=str(mut.get("signature") or f"def {name}(...)")[:140],
                    code=code,
                    self_test=self_test,
                    tags=[str(t).lower()[:32] for t in (mut.get("tags") or [])][:8],
                    generation=generation,
                )
                applied += 1
                notes.append(f"added verified primitive {fnid}: {name}")

            elif op == "tune_policy":
                dom = str(mut.get("domain") or "").lower()
                if dom in DOMAINS:
                    cur = self.policy_for(dom).to_dict()
                    for k in ("temperature", "top_p", "presence_penalty", "think_budget", "max_tokens", "refine_depth", "candidates"):
                        if k in mut and mut[k] is not None:
                            cur[k] = mut[k]
                    self.policy[dom] = PolicyParams.from_dict(cur)
                    applied += 1
                    notes.append(f"tuned policy[{dom}]")

        # Enforce capacity caps by deactivating lowest-utility oldest items
        act_p = self.active_principles()
        if len(act_p) > self.MAX_PRINCIPLES:
            act_p.sort(key=lambda p: (p.utility, p.generation, p.id))
            for p in act_p[:len(act_p) - self.MAX_PRINCIPLES]:
                p.active = False

        act_fn = self.active_primitives()
        if len(act_fn) > self.MAX_PRIMITIVES:
            act_fn.sort(key=lambda fn: (fn.utility, fn.generation, fn.id))
            for fn in act_fn[:len(act_fn) - self.MAX_PRIMITIVES]:
                fn.active = False

        return applied, notes

    # ---- Hybrid Retrieval & Rendering ----

    def retrieve(
        self,
        query: str,
        *,
        domain: str | None = None,
        top_k_principles: int = 5,
        top_k_primitives: int = 2,
        min_relevance: float = 0.65,
        min_primitive_relevance: float = 0.90,
    ) -> tuple[list[Principle], list[VerifiedPrimitive]]:
        """Relevance-gated hybrid retrieval: injects only principles/helpers clearing `min_relevance`."""
        q_toks = _retrieval_tokens(query)
        act_p = self.active_principles()
        act_fn = self.active_primitives()

        # Document frequency for IDF weighting across active items
        df: Counter[str] = Counter()
        item_toks: dict[str, set[str]] = {}
        for p in act_p:
            toks = _retrieval_tokens(f"{p.title} {p.rule} {p.failure_mode} {' '.join(p.tags)}")
            item_toks[p.id] = toks
            for t in toks:
                df[t] += 1
        for fn in act_fn:
            toks = _retrieval_tokens(f"{fn.name} {fn.signature} {' '.join(fn.tags)}")
            item_toks[fn.id] = toks
            for t in toks:
                df[t] += 1
        total_docs = max(1, len(act_p) + len(act_fn))

        sem_scores: dict[str, float] = {}
        reranker = self._get_reranker()
        if reranker is not None and (act_p or act_fn):
            try:
                import numpy as np
                texts = [query[:512]] + [f"{p.title}. {p.rule}" for p in act_p] + [f"{fn.name}: {fn.signature}" for fn in act_fn]
                embs = reranker.embed(texts)
                q_emb = embs[0]
                offset = 1
                for i, p in enumerate(act_p):
                    sem_scores[p.id] = float(np.dot(q_emb, embs[offset + i]))
                offset += len(act_p)
                for i, fn in enumerate(act_fn):
                    sem_scores[fn.id] = float(np.dot(q_emb, embs[offset + i]))
            except Exception:
                sem_scores = {}

        def _content_rel(item_id: str) -> float:
            toks = item_toks.get(item_id, set())
            overlap = sum(math.log(1.0 + (total_docs + 1.0) / (df[t] + 0.5)) for t in (q_toks & toks))
            # Only reward semantic cosine above a noise floor (~0.25) so unrelated embeddings stay near 0
            raw_sem = sem_scores.get(item_id, 0.0)
            sem_bonus = 2.2 * max(0.0, raw_sem - 0.25)
            return overlap + sem_bonus

        def _rank_score(content_rel: float, item_domain: str, utility: float) -> float:
            dom_bonus = 0.8 if (domain and item_domain == domain) else (0.2 if item_domain == "general" else 0.0)
            return (content_rel + dom_bonus) * (0.5 + 0.5 * utility)

        kept_p: list[tuple[float, Principle]] = []
        for p in act_p:
            rel = _content_rel(p.id)
            req = min_relevance if (not domain or p.domain == domain or p.domain == "general") else (min_relevance * 1.5)
            if rel >= req:
                kept_p.append((_rank_score(rel, p.domain, p.utility), p))
        kept_p.sort(key=lambda pair: (-pair[0], -pair[1].utility, pair[1].id))

        kept_fn: list[tuple[float, VerifiedPrimitive]] = []
        for fn in act_fn:
            rel = _content_rel(fn.id)
            req = min_primitive_relevance if (not domain or fn.domain == domain) else (min_primitive_relevance * 1.5)
            if rel >= req:
                kept_fn.append((_rank_score(rel, fn.domain, fn.utility), fn))
        kept_fn.sort(key=lambda pair: (-pair[0], -pair[1].utility, pair[1].id))

        return [p for _, p in kept_p[:top_k_principles]], [fn for _, fn in kept_fn[:top_k_primitives]]

    def render_core_playbook(self, *, max_chars: int = 1200) -> str:
        """Render a deterministic, byte-stable Core Playbook for system prompts (KV-cache friendly).

        Returns empty string when no principles/primitives have been promoted yet.
        """
        act_p = self.active_principles()
        act_fn = self.active_primitives()
        if not act_p and not act_fn:
            return ""
        act_p.sort(key=lambda p: (-round(p.utility, 3), p.id))
        lines = [f"Self-learned TwIL reasoning playbook (gen {self.generation}, execution-verified):"]
        used = len(lines[0])
        for p in act_p:
            line = f"- [{p.domain}] {p.title}: {p.rule}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        if act_fn and used + 40 < max_chars:
            act_fn.sort(key=lambda fn: (-round(fn.utility, 3), fn.id))
            for fn in act_fn[:3]:
                line = f"- [helper/{fn.domain}] {fn.signature}"
                if used + len(line) + 1 > max_chars:
                    break
                lines.append(line)
                used += len(line) + 1
        return "\n".join(lines) if len(lines) > 1 else ""

    def render_query_context(
        self,
        query: str,
        *,
        domain: str | None = None,
        max_chars: int = 1800,
    ) -> tuple[str, list[str]]:
        """Render retrieved principles + verified primitives for a specific problem."""
        principles, primitives = self.retrieve(query, domain=domain)
        if not principles and not primitives:
            return "", []
        lines = [f"Verified reasoning principles (TwIL RSL gen {self.generation}):"]
        used_ids: list[str] = []
        chars = len(lines[0])
        for p in principles:
            guard = f" (avoids: {p.failure_mode})" if p.failure_mode else ""
            line = f"- ({p.id}) [{p.domain}] {p.title}: {p.rule}{guard}"
            if chars + len(line) + 1 > max_chars:
                break
            lines.append(line)
            chars += len(line) + 1
            used_ids.append(p.id)
        for fn in primitives:
            snippet = f"\nVerified helper `{fn.name}` ({fn.domain}):\n```python\n{fn.code.strip()}\n```"
            if chars + len(snippet) + 1 > max_chars:
                break
            lines.append(snippet)
            chars += len(snippet) + 1
        return "\n".join(lines), used_ids

    # ---- Persistence & Snapshots ----

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "model_key": self.model_key,
            "model_id": self.model_id,
            "generation": self.generation,
            "updated_at": _utc_now(),
            "next_pid": self._next_pid,
            "next_fnid": self._next_fnid,
            "principles": [p.to_dict() for p in sorted(self.principles.values(), key=lambda x: x.id)],
            "primitives": [fn.to_dict() for fn in sorted(self.primitives.values(), key=lambda x: x.id)],
            "policy": {k: v.to_dict() for k, v in sorted(self.policy.items())},
            "curriculum": self.curriculum.to_dict(),
            "validation_suite": [t.to_dict() for t in sorted(self.validation_suite.values(), key=lambda x: x.id)],
            "frontier_queue": [t.to_dict() for t in sorted(self.frontier_queue.values(), key=lambda x: x.id)],
            "history": [h.to_dict() for h in self.history[-50:]],
            "last_pass": self.last_pass.to_dict() if self.last_pass is not None else None,
            "pass_history": [p.to_dict() for p in self.pass_history[-50:]],
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        if data.get("model_key"):
            self.model_key = str(data["model_key"])
        if data.get("model_id"):
            self.model_id = str(data["model_id"])
        self.generation = int(data.get("generation") or 0)
        self._next_pid = int(data.get("next_pid") or 1)
        self._next_fnid = int(data.get("next_fnid") or 1)
        self.principles = {
            p.id: p for p in (Principle.from_dict(x) for x in (data.get("principles") or []))
        }
        self.primitives = {
            fn.id: fn for fn in (VerifiedPrimitive.from_dict(x) for x in (data.get("primitives") or []))
        }
        raw_pol = data.get("policy") or {}
        self.policy = {d: PolicyParams.from_dict(raw_pol.get(d, {})) for d in DOMAINS}
        self.curriculum = CurriculumController.from_dict(data.get("curriculum") or {})
        self.validation_suite = {
            t.id: t for t in (Task.from_dict(x) for x in (data.get("validation_suite") or []))
        }
        self.frontier_queue = {
            t.id: t for t in (Task.from_dict(x) for x in (data.get("frontier_queue") or []))
        }
        self.history = [GenerationRecord.from_dict(x) for x in (data.get("history") or [])]
        raw_lp = data.get("last_pass")
        self.last_pass = EnhancementPassReport.from_dict(raw_lp) if isinstance(raw_lp, dict) else None
        raw_ph = data.get("pass_history")
        if isinstance(raw_ph, list):
            self.pass_history = [EnhancementPassReport.from_dict(x) for x in raw_ph if isinstance(x, dict)]
        elif self.last_pass is not None:
            self.pass_history = [self.last_pass]
        else:
            self.pass_history = []

    def load(self) -> None:
        if not self.bank_file.is_file():
            return
        data = json.loads(self.bank_file.read_text(encoding="utf-8"))
        self.load_dict(data)

    def save(self, *, snapshot: bool = False) -> None:
        data = self.to_dict()
        _atomic_write_json(self.bank_file, data)
        if snapshot:
            snap_path = self.snapshots_dir / f"gen_{self.generation:04d}.json"
            _atomic_write_json(snap_path, data)

    def rollback(self, target_generation: int) -> bool:
        snap_path = self.snapshots_dir / f"gen_{int(target_generation):04d}.json"
        if not snap_path.is_file():
            return False
        data = json.loads(snap_path.read_text(encoding="utf-8"))
        self.load_dict(data)
        self.save(snapshot=False)
        return True

    def status_summary(self) -> dict[str, Any]:
        last = self.history[-1].to_dict() if self.history else None
        return {
            "model_key": self.model_key,
            "model_id": self.model_id or None,
            "generation": self.generation,
            "active_principles": len(self.active_principles()),
            "active_primitives": len(self.active_primitives()),
            "validation_tasks": len(self.validation_suite),
            "parked_frontier_tasks": len(self.frontier_queue),
            "curriculum": {
                k: {"difficulty": c.difficulty, "tasks": c.total_tasks}
                for k, c in sorted(self.curriculum.cells.items())
            },
            "last_generation": last,
            "last_pass": self.last_pass.to_dict() if self.last_pass is not None else None,
            "pass_count": len(self.pass_history),
            "best_end_value": max((p.end_value for p in self.pass_history), default=None),
            "pass_history": [p.to_dict() for p in self.pass_history[-25:]],
            "pass_rate_trajectory": [
                {"gen": h.generation, "promoted": h.promoted, "before": h.before_pass_rate, "after": h.after_pass_rate}
                for h in self.history[-20:]
            ],
        }


# ---------------------------------------------------------------------------
# LLM Client Protocol + OpenAI-Compatible llama-server Client
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = TWIL_DEFAULT_TEMPERATURE,
        top_p: float = TWIL_DEFAULT_TOP_P,
        presence_penalty: float = TWIL_DEFAULT_PRESENCE_PENALTY,
        max_tokens: int = 3072,
        think_budget: int | None = 2048,
        enable_thinking: bool = True,
    ) -> LLMResponse:
        ...


class OpenAICompatClient:
    """Async OpenAI-compatible client tuned for local TwIL / llama-server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081/v1",
        model: str = "local",
        timeout_s: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)
        self._client: Any = None

    def _http(self) -> Any:
        if self._client is None:
            import httpx
            self._client = httpx.AsyncClient(timeout=self.timeout_s)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def build_payload(
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = TWIL_DEFAULT_TEMPERATURE,
        top_p: float = TWIL_DEFAULT_TOP_P,
        presence_penalty: float = TWIL_DEFAULT_PRESENCE_PENALTY,
        max_tokens: int = 3072,
        think_budget: int | None = 2048,
        enable_thinking: bool = True,
        stream: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "presence_penalty": float(presence_penalty),
            "max_tokens": int(max_tokens),
            "stream": bool(stream),
        }
        if not enable_thinking:
            # TwIL honours enable_thinking=False; cap reasoning_budget to 256 (not 0) for models
            # like Inkling 2 that ignore enable_thinking and loop on budget 0.
            cap = int(think_budget) if think_budget is not None else 256
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "low"}
            payload["reasoning_effort"] = "none"
            payload["reasoning_budget"] = cap
            payload["reasoning_budget_tokens"] = cap
            payload["reasoning_format"] = "deepseek"
        elif think_budget is not None:
            budget = int(think_budget)
            ctk: dict[str, Any] = {"enable_thinking": True}
            if budget <= 1024:
                ctk["reasoning_effort"] = "low"
            payload["chat_template_kwargs"] = ctk
            # Send both upstream llama.cpp (`reasoning_budget`) and patched (`reasoning_budget_tokens`)
            payload["reasoning_budget"] = budget
            payload["reasoning_budget_tokens"] = budget
            payload["reasoning_format"] = "deepseek"
        return payload

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = TWIL_DEFAULT_TEMPERATURE,
        top_p: float = TWIL_DEFAULT_TOP_P,
        presence_penalty: float = TWIL_DEFAULT_PRESENCE_PENALTY,
        max_tokens: int = 3072,
        think_budget: int | None = 2048,
        enable_thinking: bool = True,
    ) -> LLMResponse:
        payload = self.build_payload(
            self.model,
            messages,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            max_tokens=max_tokens,
            think_budget=think_budget,
            enable_thinking=enable_thinking,
            stream=True,
        )

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        content_len = 0
        reasoning_len = 0
        next_r_check = 1600
        next_c_check = 1600
        tokens = 0

        async with self._http().stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Accept": "text/event-stream", "Content-Type": "application/json"},
        ) as resp:
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" not in ctype:
                raw_bytes = await resp.aread()
                data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                raw_content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or "")
                if not reasoning and "<think>" in raw_content.lower():
                    reasoning, raw_content = split_think(raw_content)
                usage = data.get("usage") or {}
                tokens = int(usage.get("completion_tokens") or 0)
                if tokens <= 0:
                    tokens = max(1, (len(raw_content) + len(reasoning)) // 4)
                return LLMResponse(content=raw_content, reasoning=reasoning, completion_tokens=tokens)

            buf = ""
            stop_stream = False
            async for chunk in resp.aiter_text():
                if not chunk:
                    continue
                lines = (buf + chunk).split("\n")
                buf = lines.pop()
                for line in lines:
                    s = line.strip()
                    if not s.startswith("data:"):
                        continue
                    data_str = s[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    usage = obj.get("usage") or {}
                    if usage.get("completion_tokens"):
                        tokens = int(usage["completion_tokens"])
                    timings = obj.get("timings") or {}
                    if not tokens and timings.get("predicted_n"):
                        tokens = int(timings["predicted_n"])
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or ""
                    if rc:
                        reasoning_parts.append(rc)
                        reasoning_len += len(rc)
                        if reasoning_len >= next_r_check:
                            next_r_check = reasoning_len + 400
                            joined = "".join(reasoning_parts)
                            tail = joined[-100:]
                            if tail.strip() and joined.count(tail) >= 4:
                                stop_stream = True
                                break
                    cc = delta.get("content") or ""
                    if cc:
                        content_parts.append(cc)
                        content_len += len(cc)
                        if content_len >= next_c_check:
                            next_c_check = content_len + 400
                            joined = "".join(content_parts)
                            tail = joined[-100:]
                            if tail.strip() and joined.count(tail) >= 4:
                                stop_stream = True
                                break
                if stop_stream:
                    break

        raw_content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        if not reasoning and "<think>" in raw_content.lower():
            reasoning, raw_content = split_think(raw_content)
        if tokens <= 0:
            tokens = max(1, (len(raw_content) + len(reasoning)) // 4)
        return LLMResponse(content=raw_content, reasoning=reasoning, completion_tokens=tokens)


# ---------------------------------------------------------------------------
# Prompts (Proposer, Solver, Execution-Guided Refiner, Contrastive Reflector)
# ---------------------------------------------------------------------------

PROPOSER_SYSTEM = (
    "You are the Curriculum Proposer inside a self-learning reasoning loop for TwIL. "
    "Design ONE original, non-trivial, strictly deterministic pure-Python problem at the requested "
    "domain, modality, and difficulty level (1=easy, 10=olympiad). "
    "Never use file I/O, network, randomness without fixed seed, or non-stdlib imports. "
    "Output ONLY valid JSON matching the exact schema requested."
)

SOLVER_SYSTEM = (
    "You are TwIL solving a verifiable reasoning problem. "
    "Apply any provided verified reasoning principles carefully, check edge cases before finalizing, "
    "and follow the exact output format requested."
)

REFLECTOR_SYSTEM = (
    "You are the Contrastive Self-Distillation Engine for TwIL. "
    "You are given pairs of FAILED vs VERIFIED-PASSING solutions on the exact same problem. "
    "Diagnose the exact cognitive misconception that separated failure from verified success and "
    "propose a small set of crisp, generalizable mutations to TwIL's Cognitive Bank.\n"
    "Rules:\n"
    "- Principles MUST be compact (<= 220 chars), concrete, and general (never memorize specific problem numbers!).\n"
    "- Prefer refining or merging overlapping principles over adding duplicates.\n"
    "- Only propose `add_primitive` when a clean reusable pure-Python helper with self-test assertions would help across many problems.\n"
    "Output ONLY valid JSON: {\"mutations\": [ ... ]}\n"
    "Allowed mutation objects:\n"
    "  {\"op\": \"add_principle\", \"domain\": \"...\", \"title\": \"...\", \"rule\": \"...\", \"failure_mode\": \"...\", \"tags\": [...]}\n"
    "  {\"op\": \"refine_principle\", \"id\": \"p_001\", \"title\": \"...\", \"rule\": \"...\", \"failure_mode\": \"...\", \"tags\": [...]}\n"
    "  {\"op\": \"merge_principles\", \"ids\": [\"p_001\", \"p_002\"], \"domain\": \"...\", \"title\": \"...\", \"rule\": \"...\", \"tags\": [...]}\n"
    "  {\"op\": \"prune_principle\", \"id\": \"p_001\"}\n"
    "  {\"op\": \"add_primitive\", \"domain\": \"...\", \"name\": \"...\", \"signature\": \"...\", \"code\": \"...\", \"self_test\": \"...\", \"tags\": [...]}"
)


def _proposer_prompt(cell: CellState, bank: CognitiveBank) -> str:
    existing = [f"- [{p.domain}] {p.title}" for p in bank.active_principles()[:10]]
    existing_block = ("\nAlready-learned principles (probe edge cases beyond these):\n" + "\n".join(existing)) if existing else ""

    if cell.task_type == "deduction":
        schema = '{"program_code": "def f(x): ...", "input_expr": "..."}'
        guidance = (
            "Write a subtle pure-Python function `f(...)` (using invariants, recursion, bit ops, modular arithmetic, "
            "or state machines) and a concrete `input_expr` whose output requires careful step-by-step deduction."
        )
    elif cell.task_type == "abduction":
        schema = '{"program_code": "def f(x): ...", "witness_input_expr": "..."}'
        guidance = (
            "Write a pure-Python forward function `f(...)` and a valid `witness_input_expr` so that inverting `f(x) == target` "
            "requires mathematical or algorithmic reasoning (not brute guesswork)."
        )
    elif cell.task_type == "induction":
        schema = (
            '{"description": "...", "spec_code": "def solve(...): ...", '
            '"public_inputs": ["...", "..."], "hidden_inputs": ["...", "...", "..."]}'
        )
        guidance = (
            "Write a clear problem `description`, a clean reference `solve(...)` implementation, at least 2 `public_inputs`, "
            "and at least 3 edge-case `hidden_inputs` producing at least 2 distinct outputs."
        )
    else:
        schema = '{"description": "...", "verifier_code": "def verify(ans): ...", "witness_answer_expr": "..."}'
        guidance = (
            "Write a precise math/logic/combinatorics problem `description`, a strict deterministic `verify(ans) -> bool` "
            "that rejects wrong answers and trivial constants, and one verified `witness_answer_expr`."
        )

    return (
        f"Domain: {cell.domain}\n"
        f"Modality: {cell.task_type}\n"
        f"Target difficulty: {cell.difficulty}/10\n"
        f"{guidance}{existing_block}\n\n"
        f"Return ONLY JSON matching: {schema}"
    )


# ---------------------------------------------------------------------------
# Online Recursive Test-Time Solver
# ---------------------------------------------------------------------------

async def solve_task_once(
    llm: LLMClient,
    verifier: SandboxedVerifier,
    bank: CognitiveBank,
    task: Task,
    *,
    temperature: float | None = None,
    policy_override: PolicyParams | None = None,
) -> Rollout:
    """Single conditioned rollout on `task`, graded deterministically in the sandbox."""
    pol = policy_override or bank.policy_for(task.domain)
    eff_think, eff_max = scaled_solve_budgets(pol, task.difficulty)
    ctx_block, used_ids = bank.render_query_context(task.prompt, domain=task.domain)
    sys_msg = SOLVER_SYSTEM + (f"\n\n{ctx_block}" if ctx_block else "")
    resp = await llm.generate(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": task.prompt}],
        temperature=pol.temperature if temperature is None else temperature,
        top_p=pol.top_p,
        presence_penalty=pol.presence_penalty,
        max_tokens=eff_max,
        think_budget=eff_think,
    )
    ok, feedback, extracted = verifier.verify_solution(task, resp.content)
    return Rollout(
        task_id=task.id,
        passed=ok,
        raw_output=resp.content,
        reasoning=resp.reasoning,
        extracted_answer=extracted,
        verifier_feedback=feedback,
        tokens=resp.completion_tokens,
        depth=0,
        used_principle_ids=used_ids,
    )


async def solve_task_recursive(
    llm: LLMClient,
    verifier: SandboxedVerifier,
    bank: CognitiveBank,
    task: Task,
    *,
    refine_depth: int | None = None,
    policy_override: PolicyParams | None = None,
) -> tuple[Rollout, list[Rollout]]:
    """Generate -> deterministically verify -> execution-guided critique & repair recursion."""
    pol = policy_override or bank.policy_for(task.domain)
    eff_think, eff_max = scaled_solve_budgets(pol, task.difficulty)
    max_depth = pol.refine_depth if refine_depth is None else int(refine_depth)
    ctx_block, used_ids = bank.render_query_context(task.prompt, domain=task.domain)
    sys_msg = SOLVER_SYSTEM + (f"\n\n{ctx_block}" if ctx_block else "")

    history_msgs: list[dict[str, str]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task.prompt},
    ]
    rollouts: list[Rollout] = []
    best: Rollout | None = None

    for depth in range(max_depth + 1):
        resp = await llm.generate(
            history_msgs,
            temperature=pol.temperature,
            top_p=pol.top_p,
            presence_penalty=pol.presence_penalty,
            max_tokens=eff_max,
            think_budget=eff_think,
        )
        ok, feedback, extracted = verifier.verify_solution(task, resp.content)
        ro = Rollout(
            task_id=task.id,
            passed=ok,
            raw_output=resp.content,
            reasoning=resp.reasoning,
            extracted_answer=extracted,
            verifier_feedback=feedback,
            tokens=resp.completion_tokens,
            depth=depth,
            used_principle_ids=used_ids,
        )
        rollouts.append(ro)
        if best is None or (ro.passed and not best.passed):
            best = ro
        if ok:
            break
        if depth < max_depth:
            history_msgs.append({"role": "assistant", "content": resp.content[:3000]})
            history_msgs.append({
                "role": "user",
                "content": (
                    f"Deterministic verification FAILED on your previous attempt:\n"
                    f"  {feedback}\n\n"
                    "Diagnose the exact flaw in your reasoning, fix it from first principles, "
                    "and output a corrected solution in the required format."
                ),
            })

    assert best is not None
    return best, rollouts


# ---------------------------------------------------------------------------
# Recursive Self-Learning Engine
# ---------------------------------------------------------------------------

@dataclass
class RSLConfig:
    tasks_per_gen: int = 4
    k_rollouts: int = 2
    refine_depth: int = 2
    revisit_limit: int = 2
    eval_suite_limit: int = 16
    min_token_saving: float = 0.08
    max_allowed_regressions: int = 0
    eval_temperature: float = 0.0


@dataclass
class TimedPassConfig:
    duration_seconds: float = 300.0
    rsl_cfg: RSLConfig = field(default_factory=RSLConfig)
    max_generations: int | None = None
    stop_eval_limit: int = 8


class _StopRequested(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _InterruptibleLLM:
    """Wraps an LLMClient so any in-flight generation aborts cleanly on stop_event or deadline."""

    def __init__(self, inner: LLMClient, stop_event: asyncio.Event, deadline: float) -> None:
        self._inner = inner
        self._stop = stop_event
        self._deadline = deadline

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
        if self._stop.is_set():
            raise _StopRequested("stopped")
        remaining = self._deadline - time.monotonic()
        if remaining <= 0.0:
            raise _StopRequested("completed")

        gen_task = asyncio.create_task(self._inner.generate(messages, **kwargs))
        stop_task = asyncio.create_task(self._stop.wait())
        try:
            done, _ = await asyncio.wait(
                {gen_task, stop_task},
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if gen_task in done:
                stop_task.cancel()
                try:
                    await stop_task
                except asyncio.CancelledError:
                    pass
                return gen_task.result()

            gen_task.cancel()
            stop_task.cancel()
            for t in (gen_task, stop_task):
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
            reason = "stopped" if self._stop.is_set() else "completed"
            raise _StopRequested(reason)
        except asyncio.CancelledError:
            gen_task.cancel()
            stop_task.cancel()
            raise


class RecursiveSelfLearner:
    """Closed-loop zero-data recursive self-improvement controller for TwIL."""

    def __init__(
        self,
        llm: LLMClient,
        bank: CognitiveBank,
        verifier: SandboxedVerifier | None = None,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.llm = llm
        self.bank = bank
        self.verifier = verifier or SandboxedVerifier()
        self.on_event = on_event or (lambda _ev: None)
        self._last_gen_eval: tuple[EvalSummary, EvalSummary] | None = None
        self._gen_verified_tasks: list[Task] = []
        self._gen_baseline_results: dict[str, tuple[bool, int]] = {}
        self._gen_stats: dict[str, Any] = {}
        self._incumbent_eval_cache: dict[tuple[int, str], tuple[bool, int, list[str]]] = {}

    def _emit(self, kind: str, **fields: Any) -> None:
        try:
            self.on_event({"type": "rsl_event", "stage": kind, "generation": self.bank.generation, **fields})
        except Exception:
            pass

    def _build_task_from_json(self, cell: CellState, obj: dict[str, Any], gen: int) -> tuple[Task | None, str]:
        if cell.task_type == "deduction":
            prog = str(obj.get("program_code") or obj.get("code") or obj.get("program") or "")
            inp = obj.get("input_expr")
            if inp is None:
                inp = obj.get("input")
            inp_str = inp if isinstance(inp, str) else (repr(inp) if inp is not None else "")
            return self.verifier.build_deduction_task(
                program_code=prog,
                input_expr=inp_str,
                domain=cell.domain,
                difficulty=cell.difficulty,
                generation=gen,
            )
        if cell.task_type == "abduction":
            prog = str(obj.get("program_code") or obj.get("code") or obj.get("program") or "")
            wit = obj.get("witness_input_expr")
            if wit is None:
                wit = obj.get("witness_input", obj.get("witness", obj.get("input_expr")))
            wit_str = wit if isinstance(wit, str) else (repr(wit) if wit is not None else "")
            return self.verifier.build_abduction_task(
                program_code=prog,
                witness_input_expr=wit_str,
                domain=cell.domain,
                difficulty=cell.difficulty,
                generation=gen,
            )
        if cell.task_type == "induction":
            pub_raw = obj.get("public_inputs") or obj.get("examples") or []
            hid_raw = obj.get("hidden_inputs") or obj.get("hidden_tests") or []
            pub = [x if isinstance(x, str) else repr(x) for x in pub_raw]
            hid = [x if isinstance(x, str) else repr(x) for x in hid_raw]
            spec = str(obj.get("spec_code") or obj.get("code") or obj.get("reference_code") or "")
            return self.verifier.build_induction_task(
                description=str(obj.get("description") or obj.get("problem") or ""),
                spec_code=spec,
                public_inputs=pub,
                hidden_inputs=hid,
                domain=cell.domain,
                difficulty=cell.difficulty,
                generation=gen,
            )
        wit = obj.get("witness_answer_expr")
        if wit is None:
            wit = obj.get("witness_answer", obj.get("witness", obj.get("answer")))
        wit_str = wit if isinstance(wit, str) else (repr(wit) if wit is not None else "")
        return self.verifier.build_proof_check_task(
            description=str(obj.get("description") or obj.get("problem") or ""),
            verifier_code=str(obj.get("verifier_code") or obj.get("verifier") or obj.get("code") or ""),
            witness_answer_expr=wit_str,
            domain=cell.domain,
            difficulty=cell.difficulty,
            generation=gen,
        )

    async def propose_task(self, cell: CellState) -> tuple[Task | None, str]:
        """Ask TwIL to propose one self-contained task and validate it deterministically (with 1 repair retry)."""
        prompt = _proposer_prompt(cell, self.bank)
        pol = self.bank.policy_for(cell.domain)
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": PROPOSER_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        last_msg = "proposer did not emit valid JSON"
        gen = self.bank.generation + 1

        use_think = (cell.task_type == "proof_check") or (cell.difficulty >= 7)
        prop_think = 384 if use_think else 256
        prop_max = 1280 if use_think else 1024

        for attempt in range(2):
            resp = await self.llm.generate(
                msgs,
                temperature=min(0.85, max(0.6, pol.temperature)),
                top_p=pol.top_p,
                presence_penalty=0.0,
                max_tokens=min(pol.max_tokens, prop_max),
                think_budget=prop_think,
                enable_thinking=use_think,
            )
            obj = extract_json_object(resp.content) or (extract_json_object(resp.reasoning) if resp.reasoning else None)
            if not obj:
                if not resp.content.strip() and resp.reasoning.strip():
                    last_msg = f"empty content ({len(resp.reasoning)} reasoning chars; hit token cap inside <think>)"
                else:
                    last_msg = "proposer did not emit valid JSON"
                if attempt == 0:
                    msgs.append({"role": "assistant", "content": resp.content[:800] or "(empty)"})
                    msgs.append({"role": "user", "content": "Output ONLY a single valid JSON object matching the schema. No prose, no thinking essay."})
                continue

            task, msg = self._build_task_from_json(cell, obj, gen)
            if task is not None and not self.bank.has_task_hash(task.content_hash):
                return task, "ok"
            last_msg = "duplicate task" if task is not None else msg
            if attempt == 0:
                msgs.append({"role": "assistant", "content": resp.content[:1000]})
                msgs.append({
                    "role": "user",
                    "content": (
                        f"Your proposal failed deterministic sandbox validation: {last_msg}. "
                        "Fix the issue and return ONLY one valid JSON object matching the exact schema."
                    ),
                })

        return None, last_msg

    async def distill_mutations(
        self,
        contrastive_pairs: list[tuple[Task, Rollout, Rollout]],
    ) -> list[dict[str, Any]]:
        """Contrast failed vs verified-passing rollouts to propose CognitiveBank mutations."""
        if not contrastive_pairs:
            return []
        existing = "\n".join(
            f"- {p.id} [{p.domain}] (util={p.utility:.2f}) {p.title}: {p.rule}"
            for p in self.bank.active_principles()[:20]
        ) or "(none yet)"

        cases_md: list[str] = []
        for idx, (task, fail_ro, pass_ro) in enumerate(contrastive_pairs[:6], 1):
            cases_md.append(
                f"### Case {idx}: {task.id} ({task.domain}/{task.task_type}, diff {task.difficulty})\n"
                f"Problem:\n{task.prompt[:900]}\n\n"
                f"FAILED attempt (feedback: {fail_ro.verifier_feedback}):\n{fail_ro.extracted_answer[:600]}\n\n"
                f"VERIFIED PASSING solution (depth={pass_ro.depth}):\n{pass_ro.extracted_answer[:800]}"
            )

        user_prompt = (
            f"Current active principles:\n{existing}\n\n"
            f"Contrastive failure -> verified success cases:\n\n" + "\n\n".join(cases_md) + "\n\n"
            "Propose at most 4 high-leverage, general mutations to improve TwIL's pass@1 reasoning "
            "and eliminate these failure modes without overfitting to specific numbers. "
            "Return ONLY valid JSON: {\"mutations\": [...]}"
        )
        resp = await self.llm.generate(
            [{"role": "system", "content": REFLECTOR_SYSTEM}, {"role": "user", "content": user_prompt}],
            temperature=0.4,
            top_p=0.95,
            presence_penalty=0.0,
            max_tokens=1024,
            think_budget=512,
        )
        obj = extract_json_object(resp.content)
        if not obj or not isinstance(obj.get("mutations"), list):
            return []
        return [m for m in obj["mutations"] if isinstance(m, dict)][:6]

    def _select_eval_suite(self, priority_tasks: list[Task], limit: int) -> list[Task]:
        """Select a deterministic stratified slice of validation tasks (always including new frontier tasks)."""
        selected: dict[str, Task] = {}
        for t in priority_tasks:
            selected[t.id] = t
        remaining = [
            t for tid, t in sorted(self.bank.validation_suite.items())
            if tid not in selected
        ]
        # Prefer diverse domains and anchors + recent frontier tasks
        remaining.sort(key=lambda t: (t.status != "anchor", -t.origin_generation, -t.difficulty, t.id))
        for t in remaining:
            if len(selected) >= limit:
                break
            selected[t.id] = t
        return list(selected.values())[:limit]

    async def evaluate_bank(
        self,
        bank: CognitiveBank,
        tasks: list[Task],
        *,
        eval_temperature: float = 0.0,
        use_incumbent_cache: bool = False,
    ) -> EvalSummary:
        if not tasks:
            return EvalSummary(0.0, 0, 0, 0.0, {}, {}, {})
        per_task: dict[str, bool] = {}
        per_tok: dict[str, int] = {}
        per_pids: dict[str, list[str]] = {}
        passed = 0
        total_tok = 0
        allow_cache = use_incumbent_cache and eval_temperature == 0.0
        for task in tasks:
            ckey = (bank.generation, task.id)
            hit = self._incumbent_eval_cache.get(ckey) if allow_cache else None
            if hit is not None:
                ok, tok, pids = hit
            else:
                ro = await solve_task_once(
                    self.llm, self.verifier, bank, task, temperature=eval_temperature
                )
                ok, tok, pids = ro.passed, ro.tokens, list(ro.used_principle_ids)
                if allow_cache:
                    self._incumbent_eval_cache[ckey] = (ok, tok, pids)
            per_task[task.id] = ok
            per_tok[task.id] = tok
            per_pids[task.id] = list(pids)
            if ok:
                passed += 1
            total_tok += tok
        n = len(tasks)
        return EvalSummary(
            pass_rate=passed / n,
            passed=passed,
            total=n,
            mean_tokens=total_tok / n,
            per_task=per_task,
            per_task_tokens=per_tok,
            per_task_principles=per_pids,
        )

    @staticmethod
    def decide_promotion(
        before: EvalSummary,
        after: EvalSummary,
        *,
        before_principle_count: int,
        after_principle_count: int,
        cfg: RSLConfig,
    ) -> tuple[bool, str, int, int]:
        """Strict Monotonic Validation Gate: guarantees non-regression and prevents model collapse."""
        regressions = 0
        improvements = 0
        for tid, was_ok in before.per_task.items():
            now_ok = after.per_task.get(tid, False)
            if was_ok and not now_ok:
                regressions += 1
            elif not was_ok and now_ok:
                improvements += 1

        if after.pass_rate < before.pass_rate:
            return False, f"rejected: accuracy regressed ({before.pass_rate:.3f} -> {after.pass_rate:.3f})", regressions, improvements

        if regressions > cfg.max_allowed_regressions:
            return False, f"rejected: anchor regressions ({regressions} > {cfg.max_allowed_regressions})", regressions, improvements

        if after.pass_rate > before.pass_rate:
            return (
                True,
                f"promoted: accuracy +{after.pass_rate - before.pass_rate:.3f} ({before.passed}/{before.total} -> {after.passed}/{after.total})",
                regressions,
                improvements,
            )

        # Equal accuracy: require zero regressions AND either strict token savings or lossless compression
        if regressions > 0:
            return False, f"rejected: equal accuracy with {regressions} anchor regression(s)", regressions, improvements

        if before.mean_tokens > 0 and after.mean_tokens <= before.mean_tokens * (1.0 - cfg.min_token_saving):
            pct = (1.0 - after.mean_tokens / before.mean_tokens) * 100.0
            return True, f"promoted: lossless efficiency gain (-{pct:.1f}% tokens)", regressions, improvements

        if after_principle_count < before_principle_count:
            return (
                True,
                f"promoted: lossless compression ({before_principle_count} -> {after_principle_count} principles)",
                regressions,
                improvements,
            )

        return False, "rejected: no measurable accuracy, efficiency, or compression gain", regressions, improvements

    async def run_generation(self, cfg: RSLConfig | None = None) -> GenerationRecord:
        """Execute one full recursive self-learning generation."""
        cfg = cfg or RSLConfig()
        self._emit("generation_start", target_generation=self.bank.generation + 1)

        contrastive_pairs: list[tuple[Task, Rollout, Rollout]] = []
        new_priority_tasks: list[Task] = []
        parked_solved = 0

        # Phase 1: Revisit previously-parked frontier tasks after capability jumps
        if self.bank.generation > 0 and self.bank.frontier_queue and cfg.revisit_limit > 0:
            parked_list = sorted(
                self.bank.frontier_queue.values(),
                key=lambda t: (t.origin_generation, t.difficulty, t.id),
            )[:cfg.revisit_limit]
            for task in parked_list:
                best, rollouts = await solve_task_recursive(
                    self.llm, self.verifier, self.bank, task, refine_depth=cfg.refine_depth
                )
                if best.passed:
                    parked_solved += 1
                    task.status = "frontier"
                    self.bank.add_validation_task(task)
                    new_priority_tasks.append(task)
                    failed_ro = next((r for r in rollouts if not r.passed), None)
                    if failed_ro is not None:
                        contrastive_pairs.append((task, failed_ro, best))
                    self.bank.curriculum.record(task.domain, task.task_type, 1.0)
                    self._emit("parked_solved", task_id=task.id, domain=task.domain, difficulty=task.difficulty)

        # Phase 2: Propose & deterministically validate ZPD frontier tasks (zero external data)
        slots = self.bank.curriculum.select_slots(cfg.tasks_per_gen)
        tasks_proposed = 0
        tasks_rejected = 0
        last_reject_reason = ""
        verified_tasks: list[Task] = []
        self._gen_verified_tasks = []
        self._gen_baseline_results = {}
        self._gen_stats = {"proposed": 0, "verified": 0, "rejected": 0, "last_rejection_reason": ""}
        for idx, cell in enumerate(slots, 1):
            tasks_proposed += 1
            cell.proposal_attempts += 1
            self._gen_stats["proposed"] = tasks_proposed
            self._emit(
                "proposing_task",
                index=idx,
                total=len(slots),
                domain=cell.domain,
                task_type=cell.task_type,
                difficulty=cell.difficulty,
            )
            task, msg = await self.propose_task(cell)
            if task is not None:
                verified_tasks.append(task)
                self._gen_verified_tasks.append(task)
                self._gen_stats["verified"] = len(verified_tasks)
                self._emit("task_verified", task_id=task.id, domain=task.domain, task_type=task.task_type, difficulty=task.difficulty)
            else:
                tasks_rejected += 1
                last_reject_reason = msg
                self._gen_stats["rejected"] = tasks_rejected
                self._gen_stats["last_rejection_reason"] = msg
                self._emit("task_rejected", domain=cell.domain, task_type=cell.task_type, reason=msg)

        # Phase 3: Self-play rollouts + execution-guided recursive repair
        frontier_count = 0
        for idx, task in enumerate(verified_tasks, 1):
            self._emit("solving_task", index=idx, total=len(verified_tasks), task_id=task.id, domain=task.domain, difficulty=task.difficulty)
            base_rollouts: list[Rollout] = []
            for _ in range(max(1, cfg.k_rollouts)):
                ro = await solve_task_once(self.llm, self.verifier, self.bank, task)
                base_rollouts.append(ro)
            pass_count = sum(1 for r in base_rollouts if r.passed)
            pass_rate = pass_count / len(base_rollouts)
            task.baseline_pass_rate = pass_rate
            if base_rollouts:
                mean_tok = int(sum(r.tokens for r in base_rollouts) / len(base_rollouts))
                self._gen_baseline_results[task.id] = (pass_rate >= 0.5, mean_tok)

            if pass_rate == 1.0:
                task.status = "anchor"
                # Keep occasional anchors for regression safety without crowding out frontier tasks
                if len(self.bank.validation_suite) < cfg.eval_suite_limit:
                    self.bank.add_validation_task(task)
                self.bank.curriculum.record(task.domain, task.task_type, 1.0)
                continue

            # Partial pass (0 < pass_rate < 1) -> immediate contrastive pair!
            first_fail = next(r for r in base_rollouts if not r.passed)
            first_pass = next((r for r in base_rollouts if r.passed), None)

            if first_pass is None:
                # 0/k baseline -> attempt execution-guided recursive refinement to unlock a verified trace!
                self._emit("repairing_task", index=idx, total=len(verified_tasks), task_id=task.id)
                best, ref_rollouts = await solve_task_recursive(
                    self.llm, self.verifier, self.bank, task, refine_depth=cfg.refine_depth
                )
                if best.passed:
                    first_pass = best
                    first_fail = next((r for r in ref_rollouts if not r.passed), first_fail)

            if first_pass is not None:
                frontier_count += 1
                task.status = "frontier"
                self.bank.add_validation_task(task)
                new_priority_tasks.append(task)
                contrastive_pairs.append((task, first_fail, first_pass))
                self.bank.curriculum.record(task.domain, task.task_type, max(pass_rate, 0.4))
                self._emit("frontier_discovered", task_id=task.id, baseline_pass_rate=pass_rate)
            else:
                # Currently beyond reach -> park for future generations after intelligence grows
                self.bank.park_frontier_task(task)
                self.bank.curriculum.record(task.domain, task.task_type, 0.0)
                self._emit("frontier_parked", task_id=task.id, domain=task.domain, difficulty=task.difficulty)

        # Phase 4: Contrastive Distillation into candidate CognitiveBank B'
        mutations = await self.distill_mutations(contrastive_pairs)
        candidate = self.bank.clone()
        applied, mut_notes = candidate.apply_mutations(
            mutations,
            generation=self.bank.generation + 1,
            verifier=self.verifier,
        )
        self._emit("distilled", mutations_proposed=len(mutations), mutations_applied=applied, notes=mut_notes)

        # Phase 5: Strict Monotonic Validation Gate (B vs B' on verified suite)
        eval_tasks = self._select_eval_suite(new_priority_tasks, cfg.eval_suite_limit)
        if applied == 0 or not eval_tasks:
            reason = "no valid mutations to evaluate" if applied == 0 else "validation suite empty"
            rec = GenerationRecord(
                generation=self.bank.generation,
                timestamp=_utc_now(),
                promoted=False,
                reason=reason,
                tasks_proposed=tasks_proposed,
                tasks_verified=len(verified_tasks),
                frontier_tasks=frontier_count,
                parked_solved=parked_solved,
                before_pass_rate=0.0,
                after_pass_rate=0.0,
                before_mean_tokens=0.0,
                after_mean_tokens=0.0,
                regressions=0,
                improvements=0,
                mutations_proposed=len(mutations),
                mutations_applied=applied,
                principle_count=len(self.bank.active_principles()),
                primitive_count=len(self.bank.active_primitives()),
            )
            self.bank.history.append(rec)
            self.bank.save(snapshot=False)
            self._emit("generation_done", record=rec.to_dict())
            return rec

        self._emit("evaluating_gate", eval_tasks=len(eval_tasks))
        before = await self.evaluate_bank(
            self.bank, eval_tasks, eval_temperature=cfg.eval_temperature, use_incumbent_cache=True
        )
        after = await self.evaluate_bank(candidate, eval_tasks, eval_temperature=cfg.eval_temperature)
        self._last_gen_eval = (before, after)

        promoted, reason, regressions, improvements = self.decide_promotion(
            before,
            after,
            before_principle_count=len(self.bank.active_principles()),
            after_principle_count=len(candidate.active_principles()),
            cfg=cfg,
        )

        # Atomic mutation fallback: if a multi-mutation bundle had mixed signal (improvements + regressions),
        # isolate individual mutations so one noisy rule does not block a genuine improvement.
        if not promoted and applied >= 2 and improvements > 0 and regressions > 0:
            for single_mut in mutations:
                solo = self.bank.clone()
                solo_applied, _ = solo.apply_mutations(
                    [single_mut],
                    generation=self.bank.generation + 1,
                    verifier=self.verifier,
                )
                if solo_applied == 0:
                    continue
                solo_after = await self.evaluate_bank(solo, eval_tasks, eval_temperature=cfg.eval_temperature)
                s_ok, s_reason, s_reg, s_imp = self.decide_promotion(
                    before,
                    solo_after,
                    before_principle_count=len(self.bank.active_principles()),
                    after_principle_count=len(solo.active_principles()),
                    cfg=cfg,
                )
                if s_ok:
                    candidate = solo
                    after = solo_after
                    applied = solo_applied
                    promoted, reason, regressions, improvements = True, f"{s_reason} (isolated)", s_reg, s_imp
                    self._last_gen_eval = (before, after)
                    break

        # Update empirical Bayesian utility on principles that participated in evaluation
        target_bank = candidate if promoted else self.bank
        eval_summary = after if promoted else before
        for tid, pids in eval_summary.per_task_principles.items():
            ok = eval_summary.per_task.get(tid, False)
            for pid in pids:
                p = target_bank.principles.get(pid)
                if p:
                    p.uses += 1
                    if ok:
                        p.wins += 1

        if promoted:
            candidate.generation = self.bank.generation + 1
            rec = GenerationRecord(
                generation=candidate.generation,
                timestamp=_utc_now(),
                promoted=True,
                reason=reason,
                tasks_proposed=tasks_proposed,
                tasks_verified=len(verified_tasks),
                frontier_tasks=frontier_count,
                parked_solved=parked_solved,
                before_pass_rate=round(before.pass_rate, 4),
                after_pass_rate=round(after.pass_rate, 4),
                before_mean_tokens=round(before.mean_tokens, 1),
                after_mean_tokens=round(after.mean_tokens, 1),
                regressions=regressions,
                improvements=improvements,
                mutations_proposed=len(mutations),
                mutations_applied=applied,
                principle_count=len(candidate.active_principles()),
                primitive_count=len(candidate.active_primitives()),
            )
            candidate.history.append(rec)
            # Commit candidate state into self.bank and write immutable snapshot
            self.bank.load_dict(candidate.to_dict())
            self.bank.save(snapshot=True)
        else:
            rec = GenerationRecord(
                generation=self.bank.generation,
                timestamp=_utc_now(),
                promoted=False,
                reason=reason,
                tasks_proposed=tasks_proposed,
                tasks_verified=len(verified_tasks),
                frontier_tasks=frontier_count,
                parked_solved=parked_solved,
                before_pass_rate=round(before.pass_rate, 4),
                after_pass_rate=round(after.pass_rate, 4),
                before_mean_tokens=round(before.mean_tokens, 1),
                after_mean_tokens=round(after.mean_tokens, 1),
                regressions=regressions,
                improvements=improvements,
                mutations_proposed=len(mutations),
                mutations_applied=applied,
                principle_count=len(self.bank.active_principles()),
                primitive_count=len(self.bank.active_primitives()),
            )
            self.bank.history.append(rec)
            self.bank.save(snapshot=False)

        self._emit("generation_done", record=rec.to_dict())
        return rec

    async def run_loop(
        self,
        *,
        generations: int = 3,
        cfg: RSLConfig | None = None,
    ) -> list[GenerationRecord]:
        records: list[GenerationRecord] = []
        for _ in range(max(1, int(generations))):
            rec = await self.run_generation(cfg)
            records.append(rec)
        return records

    async def _eval_cached(
        self,
        bank: CognitiveBank,
        tasks: list[Task],
        cache: dict[str, tuple[bool, int]],
        *,
        llm: LLMClient,
        eval_temperature: float = 0.0,
    ) -> tuple[int, int, float]:
        """Evaluate `bank` on `tasks`, reusing cached (passed, tokens) results by task_id."""
        if not tasks:
            return 0, 0, 0.0
        passed = 0
        total_tokens = 0
        for task in tasks:
            hit = cache.get(task.id)
            if hit is None:
                ro = await solve_task_once(llm, self.verifier, bank, task, temperature=eval_temperature)
                hit = (ro.passed, ro.tokens)
                cache[task.id] = hit
            if hit[0]:
                passed += 1
            total_tokens += hit[1]
        return passed, len(tasks), total_tokens / len(tasks)

    async def run_timed_pass(
        self,
        pass_cfg: TimedPassConfig | None = None,
        *,
        stop_event: asyncio.Event | None = None,
    ) -> EnhancementPassReport:
        """Run a fixed-duration, safely-stoppable GPU Neural Enhancement Pass.

        Executes recursive self-learning generations until either `duration_seconds` elapses
        or `stop_event` is set. Every promoted generation is committed atomically; an interrupted
        in-flight generation is rolled back cleanly to the last committed state. On exit, computes
        an apples-to-apples Start Value -> End Value score on the verified evaluation suite.
        """
        pass_cfg = pass_cfg or TimedPassConfig()
        duration_s = max(1.0, float(pass_cfg.duration_seconds))
        rsl_cfg = copy.copy(pass_cfg.rsl_cfg)
        # Auto-size generation breadth for short timed passes so even a 2-minute pass finishes full cycles
        if duration_s <= 180.0:
            rsl_cfg.tasks_per_gen = min(rsl_cfg.tasks_per_gen, 2)
            rsl_cfg.k_rollouts = min(rsl_cfg.k_rollouts, 2)
            rsl_cfg.refine_depth = min(rsl_cfg.refine_depth, 1)
        stop = stop_event or asyncio.Event()
        started_at = _utc_now()
        t0 = time.monotonic()
        deadline = t0 + duration_s

        start_bank = self.bank.clone()
        start_gen = start_bank.generation
        principles_before = len(start_bank.active_principles())
        primitives_before = len(start_bank.active_primitives())

        # Per-task deterministic caches for apples-to-apples Start vs End quantification
        start_cache: dict[str, tuple[bool, int]] = {}
        end_cache: dict[str, tuple[bool, int]] = {}
        provisional_start_value: float | None = None

        self._emit(
            "pass_start",
            duration_seconds=duration_s,
            start_generation=start_gen,
            principles_before=principles_before,
        )

        # Fail fast if the local Python sandbox itself cannot execute on this host
        sb_ok, sb_ms, sb_msg = self.verifier.self_check()
        if not sb_ok:
            raise RuntimeError(f"RSL Python sandbox self-check failed ({sb_ms}ms): {sb_msg}")

        raw_llm = self.llm
        interrupted_llm = _InterruptibleLLM(raw_llm, stop, deadline)

        stop_reason = "completed"
        gens_attempted = 0
        gens_promoted = 0
        pass_proposed = 0
        pass_verified = 0
        pass_rejected = 0
        last_reject_reason = ""

        # If the bank already has verified benchmark tasks, measure Start Value immediately
        initial_suite = self._select_eval_suite([], rsl_cfg.eval_suite_limit)
        if initial_suite and not stop.is_set() and time.monotonic() < deadline:
            try:
                self._emit("measuring_baseline", eval_tasks=len(initial_suite))
                sp, st, smt = await self._eval_cached(
                    start_bank, initial_suite, start_cache,
                    llm=interrupted_llm, eval_temperature=rsl_cfg.eval_temperature,
                )
                provisional_start_value = round((sp / st) * 100.0, 2) if st else 0.0
                self._emit(
                    "baseline_measured",
                    start_value=provisional_start_value,
                    start_passed=sp,
                    eval_total=st,
                    start_mean_tokens=round(smt, 1),
                )
            except _StopRequested as sr:
                stop_reason = sr.reason

        # Run RSI generations transactionally until deadline or stop_event
        self.llm = interrupted_llm
        try:
            while not stop.is_set() and time.monotonic() < deadline:
                if pass_cfg.max_generations is not None and gens_attempted >= pass_cfg.max_generations:
                    stop_reason = "max_generations"
                    break
                last_clean = self.bank.to_dict()
                self._last_gen_eval = None
                self._gen_baseline_results = {}
                self._gen_stats = {"proposed": 0, "verified": 0, "rejected": 0, "last_rejection_reason": ""}
                gen_before = self.bank.generation
                gens_attempted += 1
                try:
                    rec = await self.run_generation(rsl_cfg)
                except _StopRequested as sr:
                    pass_proposed += int(self._gen_stats.get("proposed") or 0)
                    pass_verified += int(self._gen_stats.get("verified") or 0)
                    pass_rejected += int(self._gen_stats.get("rejected") or 0)
                    if self._gen_stats.get("last_rejection_reason"):
                        last_reject_reason = str(self._gen_stats["last_rejection_reason"])
                    if gen_before == start_gen:
                        for tid, tup in self._gen_baseline_results.items():
                            start_cache.setdefault(tid, tup)
                    # Roll back unpromoted principles/generation cleanly, but preserve any newly verified sandbox tasks
                    preserved = list(self._gen_verified_tasks)
                    self.bank.load_dict(last_clean)
                    for vt in preserved:
                        if not self.bank.has_task_hash(vt.content_hash):
                            self.bank.add_validation_task(vt)
                    stop_reason = sr.reason
                    break

                pass_proposed += int(self._gen_stats.get("proposed") or 0)
                pass_verified += int(self._gen_stats.get("verified") or 0)
                pass_rejected += int(self._gen_stats.get("rejected") or 0)
                if self._gen_stats.get("last_rejection_reason"):
                    last_reject_reason = str(self._gen_stats["last_rejection_reason"])

                if gen_before == start_gen:
                    for tid, tup in self._gen_baseline_results.items():
                        start_cache.setdefault(tid, tup)

                # Harvest deterministic eval caches from the completed generation
                if self._last_gen_eval is not None:
                    before_ev, after_ev = self._last_gen_eval
                    if gen_before == start_gen:
                        for tid, ok in before_ev.per_task.items():
                            start_cache.setdefault(tid, (ok, before_ev.per_task_tokens.get(tid, 0)))
                        if provisional_start_value is None and before_ev.total > 0:
                            provisional_start_value = round(before_ev.pass_rate * 100.0, 2)
                            self._emit(
                                "baseline_measured",
                                start_value=provisional_start_value,
                                start_passed=before_ev.passed,
                                eval_total=before_ev.total,
                                start_mean_tokens=round(before_ev.mean_tokens, 1),
                            )
                    if rec.promoted:
                        end_cache = {
                            tid: (ok, after_ev.per_task_tokens.get(tid, 0))
                            for tid, ok in after_ev.per_task.items()
                        }

                if rec.promoted:
                    gens_promoted += 1
                self._emit(
                    "pass_progress",
                    elapsed_seconds=round(time.monotonic() - t0, 1),
                    remaining_seconds=round(max(0.0, deadline - time.monotonic()), 1),
                    generations_attempted=gens_attempted,
                    generations_promoted=gens_promoted,
                    current_generation=self.bank.generation,
                    start_value=provisional_start_value,
                )
        finally:
            self.llm = raw_llm

        if stop.is_set():
            stop_reason = "stopped"

        # Quantify exact apples-to-apples Start Value -> End Value on the shared verified suite
        self._emit("finalizing_score", stop_reason=stop_reason)
        suite_cap = min(rsl_cfg.eval_suite_limit, pass_cfg.stop_eval_limit) if stop_reason == "stopped" else rsl_cfg.eval_suite_limit
        final_suite = self._select_eval_suite([], max(1, suite_cap))

        if not final_suite:
            start_passed = end_passed = eval_total = 0
            start_mean_tok = end_mean_tok = 0.0
            start_val = end_val = 0.0
        elif self.bank.generation == start_gen:
            # No promotion occurred -> B_end is identical to B_start (exact 0.0 delta).
            # Use already-measured baseline cache, falling back to recorded task baseline_pass_rate.
            cached_tasks = [t for t in final_suite if t.id in start_cache]
            if cached_tasks:
                start_passed = sum(1 for t in cached_tasks if start_cache[t.id][0])
                eval_total = len(cached_tasks)
                start_mean_tok = sum(start_cache[t.id][1] for t in cached_tasks) / eval_total
            else:
                eval_total = len(final_suite)
                start_passed = sum(1 for t in final_suite if t.baseline_pass_rate >= 0.5)
                start_mean_tok = 0.0
            end_passed = start_passed
            end_mean_tok = start_mean_tok
            start_val = round((start_passed / eval_total) * 100.0, 2) if eval_total else 0.0
            end_val = start_val
        else:
            start_passed, eval_total, start_mean_tok = await self._eval_cached(
                start_bank, final_suite, start_cache,
                llm=raw_llm, eval_temperature=rsl_cfg.eval_temperature,
            )
            end_passed, _, end_mean_tok = await self._eval_cached(
                self.bank, final_suite, end_cache,
                llm=raw_llm, eval_temperature=rsl_cfg.eval_temperature,
            )
            start_val = round((start_passed / eval_total) * 100.0, 2) if eval_total else 0.0
            end_val = round((end_passed / eval_total) * 100.0, 2) if eval_total else 0.0

        delta = round(end_val - start_val, 2)
        token_delta_pct = (
            round(((end_mean_tok - start_mean_tok) / start_mean_tok) * 100.0, 1)
            if start_mean_tok > 0
            else 0.0
        )
        elapsed_s = round(time.monotonic() - t0, 2)
        report = EnhancementPassReport(
            start_value=start_val,
            end_value=end_val,
            delta=delta,
            start_passed=start_passed,
            end_passed=end_passed,
            eval_total=eval_total,
            start_mean_tokens=round(start_mean_tok, 1),
            end_mean_tokens=round(end_mean_tok, 1),
            token_delta_pct=token_delta_pct,
            start_generation=start_gen,
            end_generation=self.bank.generation,
            generations_attempted=gens_attempted,
            generations_promoted=gens_promoted,
            principles_before=principles_before,
            principles_after=len(self.bank.active_principles()),
            primitives_before=primitives_before,
            primitives_after=len(self.bank.active_primitives()),
            duration_seconds=duration_s,
            elapsed_seconds=elapsed_s,
            stop_reason=stop_reason,
            stopped_safely=True,
            started_at=started_at,
            finished_at=_utc_now(),
            tasks_proposed=pass_proposed,
            tasks_verified=pass_verified,
            tasks_rejected=pass_rejected,
            last_rejection_reason=last_reject_reason[:200],
        )
        self.bank.last_pass = report
        self.bank.pass_history.append(report)
        if len(self.bank.pass_history) > 50:
            self.bank.pass_history = self.bank.pass_history[-50:]
        self.bank.save(snapshot=False)
        self._emit("pass_done", report=report.to_dict())
        return report


# ---------------------------------------------------------------------------
# Workspace Helpers & CLI (Per-Model Scoped)
# ---------------------------------------------------------------------------

_MODEL_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


def normalize_model_key(model_id: str | Path | None) -> str:
    """Normalize a GGUF path or model name into a stable filesystem-safe per-model key."""
    raw = str(model_id or "").strip()
    if not raw or raw.lower() == "local":
        return "default"
    # Extract basename across both POSIX and Windows separators
    base = re.split(r"[\\/]+", raw)[-1].strip()
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    slug = _MODEL_SLUG_RE.sub("-", base.lower()).strip(".-_")
    if not slug or slug == "local":
        return "default"
    return slug[:80]


def rsl_dir_for_workspace(workspace: Path | str, model_id: str | Path | None = None) -> Path:
    """Return the per-model RSL directory: `<workspace>/.agent/rsl/models/<model_key>/`.

    For the unnamed `"default"` key only, falls back to legacy `<workspace>/.agent/rsl/`
    when a pre-existing legacy `bank.json` exists and `models/default/bank.json` does not.
    """
    base = Path(workspace) / ".agent" / "rsl"
    key = normalize_model_key(model_id)
    scoped = base / "models" / key
    if key == "default" and not (scoped / "bank.json").is_file() and (base / "bank.json").is_file():
        return base
    return scoped


def load_workspace_bank(workspace: Path | str, model_id: str | Path | None = None) -> CognitiveBank:
    key = normalize_model_key(model_id)
    return CognitiveBank(
        rsl_dir_for_workspace(workspace, model_id=model_id),
        model_id=str(model_id or ""),
        model_key=key,
    )


def list_model_banks(workspace: Path | str) -> list[dict[str, Any]]:
    """List all persisted per-model RSL banks in `workspace`."""
    models_root = Path(workspace) / ".agent" / "rsl" / "models"
    out: list[dict[str, Any]] = []
    if models_root.is_dir():
        for d in sorted(models_root.iterdir()):
            if d.is_dir() and (d / "bank.json").is_file():
                try:
                    bank = CognitiveBank(d, model_key=d.name)
                    out.append(bank.status_summary())
                except Exception:
                    pass
    return out


def render_workspace_playbook(
    workspace: Path | str,
    *,
    model_id: str | Path | None = None,
    max_chars: int = 1200,
) -> str:
    """Fast read-only helper for LiveSession/Agent system prompts (empty when no RSL bank exists)."""
    rsl_dir = rsl_dir_for_workspace(workspace, model_id=model_id)
    if not (rsl_dir / "bank.json").is_file():
        return ""
    try:
        return CognitiveBank(rsl_dir, model_id=str(model_id or ""), model_key=normalize_model_key(model_id)).render_core_playbook(max_chars=max_chars)
    except Exception:
        return ""


async def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TwIL Recursive Self-Learning (RSL) engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ev = sub.add_parser("evolve", help="Run zero-data recursive self-learning generations against llama-server")
    p_ev.add_argument("--url", default="http://127.0.0.1:8081/v1")
    p_ev.add_argument("--model", default="local")
    p_ev.add_argument("--model-id", default="", help="Model name/path key for per-model bank isolation")
    p_ev.add_argument("--workspace", default=os.environ.get("AI_WORKSPACE") or ".")
    p_ev.add_argument("--generations", type=int, default=3)
    p_ev.add_argument("--tasks-per-gen", type=int, default=4)
    p_ev.add_argument("--k-rollouts", type=int, default=2)
    p_ev.add_argument("--refine-depth", type=int, default=2)
    p_ev.add_argument("--eval-suite-limit", type=int, default=16)

    p_en = sub.add_parser("enhance", help="Run a fixed-duration, safely-stoppable GPU Neural Enhancement Pass")
    p_en.add_argument("--url", default="http://127.0.0.1:8081/v1")
    p_en.add_argument("--model", default="local")
    p_en.add_argument("--model-id", default="", help="Model name/path key for per-model bank isolation")
    p_en.add_argument("--workspace", default=os.environ.get("AI_WORKSPACE") or ".")
    p_en.add_argument("--duration-seconds", type=float, default=300.0)
    p_en.add_argument("--tasks-per-gen", type=int, default=3)
    p_en.add_argument("--k-rollouts", type=int, default=2)
    p_en.add_argument("--refine-depth", type=int, default=2)
    p_en.add_argument("--eval-suite-limit", type=int, default=12)

    p_st = sub.add_parser("status", help="Show CognitiveBank generation, principles, and accuracy trajectory")
    p_st.add_argument("--workspace", default=os.environ.get("AI_WORKSPACE") or ".")
    p_st.add_argument("--model-id", default="", help="Model name/path key for per-model bank isolation")

    p_rb = sub.add_parser("rollback", help="Roll back CognitiveBank to a prior promoted generation snapshot")
    p_rb.add_argument("--workspace", default=os.environ.get("AI_WORKSPACE") or ".")
    p_rb.add_argument("--model-id", default="", help="Model name/path key for per-model bank isolation")
    p_rb.add_argument("--generation", type=int, required=True)

    args = parser.parse_args(argv)
    effective_model_id = getattr(args, "model_id", "") or (getattr(args, "model", "") if getattr(args, "model", "local") != "local" else "")
    bank = load_workspace_bank(args.workspace, model_id=effective_model_id)

    if args.cmd == "status":
        print(json.dumps(bank.status_summary(), indent=2))
        return 0

    if args.cmd == "rollback":
        ok = bank.rollback(args.generation)
        if not ok:
            print(f"Snapshot for generation {args.generation} not found.", file=sys.stderr)
            return 1
        print(f"Rolled back to generation {bank.generation} ({len(bank.active_principles())} active principles).")
        return 0

    client = OpenAICompatClient(base_url=args.url, model=args.model)
    try:
        learner = RecursiveSelfLearner(
            client,
            bank,
            on_event=lambda ev: print(json.dumps(ev), flush=True),
        )
        cfg = RSLConfig(
            tasks_per_gen=args.tasks_per_gen,
            k_rollouts=args.k_rollouts,
            refine_depth=args.refine_depth,
            eval_suite_limit=args.eval_suite_limit,
        )
        if args.cmd == "enhance":
            stop_ev = asyncio.Event()
            loop = asyncio.get_running_loop()
            try:
                import signal
                for sig in (signal.SIGINT, signal.SIGTERM):
                    try:
                        loop.add_signal_handler(sig, stop_ev.set)
                    except (NotImplementedError, OSError):
                        pass
            except Exception:
                pass
            report = await learner.run_timed_pass(
                TimedPassConfig(duration_seconds=args.duration_seconds, rsl_cfg=cfg),
                stop_event=stop_ev,
            )
            print(json.dumps(report.to_dict(), indent=2))
            return 0
        recs = await learner.run_loop(generations=args.generations, cfg=cfg)
        print(json.dumps([r.to_dict() for r in recs], indent=2))
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_cli_main()))
