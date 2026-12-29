"""NEXUS Phase 1 — Tiny-Core + Active Research + Multi-Path Compiled Memory Neural Engine."""
from .compiler import CompileReport, MultiPathCompiler, ResearchBundle
from .embeddings import LocalEncoder, dequantize_int8, int8_cosine_scores, quantize_int8
from .fast_memory import DeltaRuleFastMemory, FastWriteResult, VerbatimStore
from .gp104 import GP104VRAMPlan, dp4a_int8_reference_scores, export_gp104_pack, load_gp104_pack, plan_gp104_vram
from .mlx_finetune import DatasetExportSummary, build_specialization_examples, export_mlx_dataset, mlx_lora_command, run_mlx_lora
from .neural_core import (
    EpistemicValueNet,
    MicroLoRAAdapter,
    MicroLoRABank,
    ParallelDecodeResult,
    ParallelToolDecoder,
    ROUTES,
    compute_auroc,
    expected_calibration_error,
    extract_epistemic_features,
)
from .path_solver import PathDecision, PathSolver, classify_intent
from .runtime import CoreEngine, EngineResponse, OpenAITinyCore, WorkspaceResearcher
from .server import NexusHTTPServer, serve_nexus
from .store import ActionEdge, CompiledMacro, CompiledStore, FactAtom, RecallResult

__all__ = [
    "ActionEdge",
    "CompileReport",
    "CompiledMacro",
    "CompiledStore",
    "CoreEngine",
    "DatasetExportSummary",
    "DeltaRuleFastMemory",
    "EngineResponse",
    "EpistemicValueNet",
    "FactAtom",
    "FastWriteResult",
    "GP104VRAMPlan",
    "LocalEncoder",
    "MicroLoRAAdapter",
    "MicroLoRABank",
    "MultiPathCompiler",
    "NexusHTTPServer",
    "OpenAITinyCore",
    "ParallelDecodeResult",
    "ParallelToolDecoder",
    "PathDecision",
    "PathSolver",
    "ROUTES",
    "RecallResult",
    "ResearchBundle",
    "VerbatimStore",
    "WorkspaceResearcher",
    "build_specialization_examples",
    "classify_intent",
    "compute_auroc",
    "dequantize_int8",
    "dp4a_int8_reference_scores",
    "expected_calibration_error",
    "export_gp104_pack",
    "export_mlx_dataset",
    "extract_epistemic_features",
    "int8_cosine_scores",
    "load_gp104_pack",
    "mlx_lora_command",
    "plan_gp104_vram",
    "quantize_int8",
    "run_mlx_lora",
    "serve_nexus",
]
