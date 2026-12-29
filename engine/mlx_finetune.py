"""Apple M4 Pro MLX Tiny-Core Specialization Pipeline (Phase 2).

Exports verified, structured Phase 2 specialization datasets directly from `CompiledStore`
into standard chat-format JSONL (`train.jsonl` + `valid.jsonl`) teaching a tiny 0.5B-1.5B
backbone the four NEXUS Tiny-Core skills:
  1. Calibrated Abstention ("I don't know -> emit research request" when compiled context is empty)
  2. Multi-Path Knowledge Compilation (raw source -> canonical Fact Atoms + Action Edges)
  3. Grammar-Strict Tool Calling (clean JSON tool invocation with zero prose filler)
  4. Crisp Compiled-Fact Synthesis (minimal-token answer grounded strictly in compiled atoms)

Includes a ready-to-run `mlx_lm.lora` launcher for your 48 GB Apple M4 Pro.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from .store import CompiledStore


_SYSTEM_TINY_CORE = (
    "You are the NEXUS Tiny Cognitive Core. "
    "Answer strictly from verified compiled facts when present. "
    "When verified compiled facts are missing or insufficient, NEVER guess — emit "
    '{"action": "research", "missing": "..."} immediately.'
)


@dataclass
class DatasetExportSummary:
    output_dir: str
    train_path: str
    valid_path: str
    train_examples: int
    valid_examples: int
    breakdown: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_specialization_examples(store: CompiledStore) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build verified chat-format training examples from CompiledStore for Tiny-Core LoRA specialization."""
    examples: list[dict[str, Any]] = []
    counts = {"synthesis": 0, "abstention": 0, "tool_call": 0, "compilation": 0}

    # 1. Compiled-Fact Synthesis examples (grounded strictly in verified facts & direct_answer edges)
    facts_by_topic: dict[str, list[Any]] = {}
    for f in store._facts:
        facts_by_topic.setdefault(f.topic, []).append(f)

    for ed in store._edges:
        if ed.target_kind == "direct_answer" and ed.payload.get("answer"):
            t_facts = facts_by_topic.get(ed.topic, [])[:4]
            f_block = "\n".join(f"- {fa.render()}" for fa in t_facts) or f"- topic: {ed.topic}"
            examples.append({
                "messages": [
                    {"role": "system", "content": _SYSTEM_TINY_CORE},
                    {"role": "user", "content": f"Query: {ed.trigger_pattern}\n\nVerified compiled facts:\n{f_block}"},
                    {"role": "assistant", "content": str(ed.payload["answer"])},
                ]
            })
            counts["synthesis"] += 1

        # 2. Grammar-strict Tool Call examples
        elif ed.target_kind == "tool_template":
            tool_name = str(ed.payload.get("tool") or "run_command")
            args = {k: v for k, v in ed.payload.items() if k != "tool"}
            examples.append({
                "messages": [
                    {"role": "system", "content": _SYSTEM_TINY_CORE},
                    {"role": "user", "content": f"Intent: {ed.intent_type}\nRequest: {ed.trigger_pattern}"},
                    {"role": "assistant", "content": json.dumps({"name": tool_name, "arguments": args})},
                ]
            })
            counts["tool_call"] += 1

    # 3. Calibrated Abstention ("I don't know -> trigger research") negative examples
    for topic, t_facts in sorted(facts_by_topic.items()):
        sample_subj = t_facts[0].subject if t_facts else topic
        examples.append({
            "messages": [
                {"role": "system", "content": _SYSTEM_TINY_CORE},
                {"role": "user", "content": f"Query: What are the exact internals and error codes of {sample_subj}?\n\nVerified compiled facts:\n(none)"},
                {"role": "assistant", "content": json.dumps({"action": "research", "missing": f"verified facts and error codes for {sample_subj}"})},
            ]
        })
        counts["abstention"] += 1

        # 4. Multi-Path Compilation examples (facts -> structured JSON graph)
        raw_summary = "\n".join(f.render() for f in t_facts[:6])
        compiled_target = {
            "topic": topic,
            "facts": [
                {"subject": f.subject, "relation": f.relation, "object": f.object, "preconditions": f.preconditions}
                for f in t_facts[:6]
            ],
        }
        examples.append({
            "messages": [
                {"role": "system", "content": "Compile verified source notes into compact canonical Fact Atoms JSON."},
                {"role": "user", "content": f"Topic: {topic}\nNotes:\n{raw_summary}"},
                {"role": "assistant", "content": json.dumps(compiled_target)},
            ]
        })
        counts["compilation"] += 1

    return examples, counts


def export_mlx_dataset(store: CompiledStore, output_dir: Path | str, *, valid_ratio: float = 0.2) -> DatasetExportSummary:
    """Export `train.jsonl` and `valid.jsonl` ready for `mlx_lm.lora` on Apple Silicon."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    examples, counts = build_specialization_examples(store)

    if len(examples) <= 1:
        train_ex = examples
        valid_ex = examples
    else:
        n_val = max(1, int(round(len(examples) * valid_ratio)))
        valid_ex = examples[-n_val:]
        train_ex = examples[:-n_val] or examples[:1]

    train_path = out / "train.jsonl"
    valid_path = out / "valid.jsonl"
    train_path.write_text("\n".join(json.dumps(e) for e in train_ex) + ("\n" if train_ex else ""), encoding="utf-8")
    valid_path.write_text("\n".join(json.dumps(e) for e in valid_ex) + ("\n" if valid_ex else ""), encoding="utf-8")

    return DatasetExportSummary(
        output_dir=str(out),
        train_path=str(train_path),
        valid_path=str(valid_path),
        train_examples=len(train_ex),
        valid_examples=len(valid_ex),
        breakdown=counts,
    )


def mlx_lora_command(
    *,
    model_repo: str = "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    data_dir: Path | str,
    adapter_dir: Path | str,
    iters: int = 200,
    batch_size: int = 4,
    lora_rank: int = 8,
    learning_rate: float = 1e-4,
) -> list[str]:
    """Return the exact `mlx_lm.lora` CLI invocation for Apple M4 Pro Metal training."""
    return [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", model_repo,
        "--train",
        "--data", str(data_dir),
        "--adapter-path", str(adapter_dir),
        "--iters", str(int(iters)),
        "--batch-size", str(int(batch_size)),
        "--num-layers", "8",
        "--lora-parameters", json.dumps({"rank": int(lora_rank), "alpha": int(lora_rank * 2), "dropout": 0.05}),
        "--learning-rate", str(learning_rate),
    ]


def run_mlx_lora(
    *,
    model_repo: str,
    data_dir: Path | str,
    adapter_dir: Path | str,
    iters: int = 200,
    batch_size: int = 4,
    lora_rank: int = 8,
) -> dict[str, Any]:
    """Run Apple Silicon MLX LoRA fine-tuning if `mlx_lm` is installed, else return setup instructions."""
    cmd = mlx_lora_command(
        model_repo=model_repo,
        data_dir=data_dir,
        adapter_dir=adapter_dir,
        iters=iters,
        batch_size=batch_size,
        lora_rank=lora_rank,
    )
    try:
        import mlx_lm  # type: ignore  # noqa: F401
    except ImportError:
        return {
            "ok": False,
            "installed": False,
            "install_cmd": f"{sys.executable} -m pip install mlx mlx-lm",
            "run_cmd": " ".join(cmd),
            "message": "mlx-lm is not installed in this venv yet. Install it to run native M4 Pro Metal LoRA fine-tuning.",
        }

    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "ok": proc.returncode == 0,
        "installed": True,
        "returncode": proc.returncode,
        "adapter_dir": str(adapter_dir),
        "stdout_tail": (proc.stdout or "")[-1200:],
        "stderr_tail": (proc.stderr or "")[-1200:],
    }
