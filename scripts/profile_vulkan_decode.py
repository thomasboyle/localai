#!/usr/bin/env python3
"""
LocalAI CUDA/Vulkan Decode Roofline & A/B Profiler (zero external dependencies).

Collects everything needed to diagnose decode bottlenecks and measure distance
to physical hardware limits (VRAM bandwidth, DDR RAM bandwidth, PCIe/WDDM spill,
Vulkan driver/capabilities, GGUF active bytes/token, per-token ITL jitter,
live GPU clocks/utilization, controlled A/B launch flags, and context-depth scaling).

Usage:
    python scripts/profile_vulkan_decode.py                 # full A/B matrix + depth sweep
    python scripts/profile_vulkan_decode.py --quick         # fast core A/B (5 variants)
    python scripts/profile_vulkan_decode.py --live-only     # profile running server without restarting
    python scripts/profile_vulkan_decode.py --full          # include -fa off, --load-mode none, MTP
    python scripts/profile_vulkan_decode.py --model path.gguf --ctx 8192 --tokens 128

Outputs:
    interface/data/vulkan_decode_profile.json
    interface/data/vulkan_decode_profile.md
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
INTERFACE_DIR = REPO_ROOT / "interface"
DATA_DIR = Path(os.environ.get("DATA_DIR") or (INTERFACE_DIR / "data")).resolve()
SETTINGS_PATH = DATA_DIR / "settings.json"
DEFAULT_BENCH_PORT = 8091

# GGML tensor types: id -> (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 16, 9),
}

# Known discrete GPU theoretical peak VRAM bandwidth (GB/s) for roofline estimation.
KNOWN_GPU_BW_GBS: list[tuple[str, float]] = [
    ("RTX 5090", 1792.0),
    ("RTX 5080", 960.0),
    ("RTX 5070 Ti", 896.0),
    ("RTX 5070", 672.0),
    ("RTX 4090", 1008.0),
    ("RTX 4080 Super", 736.3),
    ("RTX 4080", 716.8),
    ("RTX 4070 Ti Super", 672.3),
    ("RTX 4070 Ti", 504.2),
    ("RTX 4070 Super", 504.2),
    ("RTX 4070", 504.2),
    ("RTX 4060 Ti", 288.0),
    ("RTX 4060", 272.0),
    ("RTX 3090 Ti", 1008.0),
    ("RTX 3090", 936.2),
    ("RTX 3080 Ti", 912.4),
    ("RTX 3080", 760.3),
    ("RTX 3070 Ti", 608.3),
    ("RTX 3070", 448.0),
    ("RTX 3060 Ti", 448.0),
    ("RTX 3060", 360.0),
    ("RTX 2080 Ti", 616.0),
    ("RTX 2080 Super", 495.9),
    ("RTX 2080", 448.0),
    ("RTX 2070 Super", 448.0),
    ("RTX 2070", 448.0),
    ("RTX 2060 Super", 448.0),
    ("RTX 2060", 336.0),
    ("GTX 1080 Ti", 484.4),
    ("GTX 1080", 320.3),
    ("GTX 1070 Ti", 256.3),
    ("GTX 1070", 256.3),
    ("GTX 1060", 192.2),
    ("RX 9070 XT", 640.0),
    ("RX 9070", 640.0),
    ("RX 7900 XTX", 960.0),
    ("RX 7900 XT", 800.0),
    ("RX 7900 GRE", 576.0),
    ("RX 7800 XT", 624.0),
    ("RX 7700 XT", 432.0),
    ("RX 6950 XT", 576.0),
    ("RX 6900 XT", 512.0),
    ("RX 6800 XT", 512.0),
    ("RX 6800", 512.0),
    ("RX 6700 XT", 384.0),
    ("Arc Pro B70", 512.0),
    ("Arc Pro B60", 456.0),
    ("Arc B580", 456.0),
    ("Arc B570", 380.0),
    ("Arc A770", 560.0),
    ("Arc A750", 512.0),
]

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

PROSE_PROMPT = (
    "Explain in technical detail how memory-bandwidth-bound autoregressive token decoding "
    "differs from compute-bound prompt prefill on discrete GPUs, covering matvec vs gemm, "
    "KV-cache growth, quantization dequantization overhead, and CPU-GPU hybrid layer handoffs. "
    "Write a single structured technical explanation without asking follow-up questions."
)

CODE_EDIT_PROMPT = (
    "Refactor the following JavaScript module to add an LRU eviction cap of 256 entries, "
    "preserve all exported function names and error handling, and output the complete updated "
    "module verbatim with your changes:\n\n"
    "```js\n"
    "'use strict';\n"
    "const fs = require('fs');\n"
    "const path = require('path');\n"
    "\n"
    "const cache = new Map();\n"
    "\n"
    "function readJsonCached(filePath) {\n"
    "  const key = path.resolve(filePath);\n"
    "  const st = fs.statSync(key);\n"
    "  const hit = cache.get(key);\n"
    "  if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size) {\n"
    "    return hit.data;\n"
    "  }\n"
    "  const data = JSON.parse(fs.readFileSync(key, 'utf8'));\n"
    "  cache.set(key, { mtimeMs: st.mtimeMs, size: st.size, data });\n"
    "  return data;\n"
    "}\n"
    "\n"
    "function writeJsonCached(filePath, data) {\n"
    "  const key = path.resolve(filePath);\n"
    "  const body = JSON.stringify(data, null, 2);\n"
    "  fs.writeFileSync(key, body, 'utf8');\n"
    "  const st = fs.statSync(key);\n"
    "  cache.set(key, { mtimeMs: st.mtimeMs, size: st.size, data });\n"
    "  return data;\n"
    "}\n"
    "\n"
    "function clearCache() {\n"
    "  cache.clear();\n"
    "}\n"
    "\n"
    "module.exports = { readJsonCached, writeJsonCached, clearCache };\n"
    "```\n"
)


# ---------------------------------------------------------------------------
# Subprocess & OS helpers
# ---------------------------------------------------------------------------

def _run_cmd(cmd: list[str], timeout: float = 10.0, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": timeout,
            "env": env,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        p = subprocess.run(cmd, **kwargs)
        return p.returncode, p.stdout or "", p.stderr or ""
    except Exception as exc:
        return -1, "", str(exc)


def _kill_process_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    pid = proc.pid
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    if os.name == "nt":
        _run_cmd(["taskkill", "/PID", str(pid), "/T", "/F"], timeout=10.0)
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass
        return
    try:
        proc.terminate()
        proc.wait(timeout=4.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


def _is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def _find_free_port(preferred: int) -> int:
    if not _is_port_open(preferred):
        return preferred
    for p in range(preferred + 1, preferred + 50):
        if not _is_port_open(p):
            return p
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def lookup_gpu_peak_bw_gbs(gpu_name: str | None) -> float | None:
    if not gpu_name:
        return None
    low = gpu_name.lower()
    for pattern, bw in KNOWN_GPU_BW_GBS:
        if pattern.lower() in low:
            return bw
    return None


# ---------------------------------------------------------------------------
# GGUF header + exact tensor-table reader
# ---------------------------------------------------------------------------

_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _find_gguf_shards(file_path: Path) -> list[Path]:
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", file_path.name, re.IGNORECASE)
    if not m:
        return [file_path]
    prefix, _idx, total_s, ext = m.groups()
    total = int(total_s)
    if total <= 1:
        return [file_path]
    shards: list[Path] = []
    for i in range(1, total + 1):
        cand = file_path.parent / f"{prefix}-{i:05d}-of-{total:05d}{ext}"
        if cand.exists():
            shards.append(cand)
    return shards if shards else [file_path]


def _classify_tensor_role(name: str) -> str:
    n = name.lower()
    if ".nextn." in n or n.startswith("nextn."):
        return "mtp"
    if "token_embd" in n or n == "embd.weight":
        return "embedding"
    if n in ("output.weight", "lm_head.weight") or n.startswith("output."):
        return "output_head"
    if "_exps" in n or ".experts." in n:
        return "moe_routed_experts"
    if "_shexp" in n or "shared_expert" in n:
        return "moe_shared_experts"
    if "ffn_gate_inp" in n or "router" in n:
        return "moe_router"
    if "ssm_" in n or "shortconv" in n or "conv1d" in n or "deltanet" in n:
        return "recurrent_ssm"
    if "attn_" in n or "attention" in n:
        return "attention"
    if "ffn_" in n or "mlp" in n:
        return "dense_ffn"
    if "norm" in n:
        return "norm"
    return "other"


def _read_single_gguf_header(file_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read GGUF KV metadata (skipping tokenizer arrays) and full tensor info table."""
    with file_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {file_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            return f.read(slen).decode("utf-8", errors="replace")

        def skip_str() -> None:
            (slen,) = struct.unpack("<Q", f.read(8))
            f.seek(slen, os.SEEK_CUR)

        def skip_val(vtype: int) -> None:
            if vtype in _GGUF_SCALAR_FMTS:
                f.seek(_GGUF_SCALAR_FMTS[vtype][1], os.SEEK_CUR)
                return
            if vtype == 8:
                skip_str()
                return
            if vtype == 9:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if atype in _GGUF_SCALAR_FMTS:
                    f.seek(alen * _GGUF_SCALAR_FMTS[atype][1], os.SEEK_CUR)
                elif atype == 8:
                    for _ in range(alen):
                        skip_str()
                else:
                    for _ in range(alen):
                        skip_val(atype)
                return
            raise ValueError(f"Unsupported GGUF KV type {vtype}")

        def read_val(vtype: int) -> Any:
            if vtype in _GGUF_SCALAR_FMTS:
                fmt, sz = _GGUF_SCALAR_FMTS[vtype]
                return struct.unpack(fmt, f.read(sz))[0]
            if vtype == 8:
                return read_str()
            if vtype == 9:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if alen > 256:
                    if atype in _GGUF_SCALAR_FMTS:
                        f.seek(alen * _GGUF_SCALAR_FMTS[atype][1], os.SEEK_CUR)
                    elif atype == 8:
                        for _ in range(alen):
                            skip_str()
                    else:
                        for _ in range(alen):
                            skip_val(atype)
                    return None
                return [read_val(atype) for _ in range(alen)]
            raise ValueError(f"Unsupported GGUF KV type {vtype}")

        kv: dict[str, Any] = {"_version": version, "_n_tensors": n_tensors}
        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            if key.startswith("tokenizer."):
                skip_val(vtype)
            else:
                kv[key] = read_val(vtype)

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            tname = read_str()
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))) if n_dims else []
            ttype, toffset = struct.unpack("<IQ", f.read(12))
            n_elems = 1
            for d in dims:
                n_elems *= d
            type_info = GGML_TYPES.get(ttype)
            if type_info is not None:
                qname, bsz, tsz = type_info
                n_bytes = ((n_elems + bsz - 1) // bsz) * tsz
            else:
                qname = f"TYPE_{ttype}"
                n_bytes = None
            tensors.append({
                "name": tname,
                "dims": dims,
                "n_elems": n_elems,
                "type_id": ttype,
                "quant": qname,
                "offset": toffset,
                "bytes": n_bytes,
                "role": _classify_tensor_role(tname),
            })

        # Fill unknown-type tensor byte sizes from sorted offset deltas if any.
        data_pos = f.tell()
        align = int(kv.get("general.alignment") or 32)
        data_start = ((data_pos + align - 1) // align) * align
        file_size = file_path.stat().st_size
        data_len = max(0, file_size - data_start)
        if any(t["bytes"] is None for t in tensors):
            order = sorted(range(len(tensors)), key=lambda idx: tensors[idx]["offset"])
            for pos, idx in enumerate(order):
                if tensors[idx]["bytes"] is None:
                    next_off = tensors[order[pos + 1]]["offset"] if pos + 1 < len(order) else data_len
                    tensors[idx]["bytes"] = max(0, next_off - tensors[idx]["offset"])

    return kv, tensors


def _avg_num(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list) and v:
        nums = [float(x) for x in v if isinstance(x, (int, float))]
        return sum(nums) / len(nums) if nums else None
    try:
        return float(v)
    except Exception:
        return None


def inspect_gguf_model(model_path: str | Path) -> dict[str, Any]:
    """Inspect a GGUF model (including multi-shard sets) for exact decode physics."""
    p = Path(model_path)
    shards = _find_gguf_shards(p)
    total_file_bytes = sum(s.stat().st_size for s in shards)

    kv, tensors = _read_single_gguf_header(shards[0])
    for extra in shards[1:]:
        try:
            _, extra_t = _read_single_gguf_header(extra)
            tensors.extend(extra_t)
        except Exception:
            pass

    arch = str(kv.get("general.architecture") or "")
    pref = f"{arch}." if arch else ""

    def get_arch(*keys: str) -> Any:
        for k in keys:
            if (pref + k) in kv:
                return kv[pref + k]
            if k in kv:
                return kv[k]
        return None

    layers = int(round(_avg_num(get_arch("block_count")) or 0))
    expert_count = int(round(_avg_num(get_arch("expert_count")) or 0))
    expert_used = int(round(_avg_num(get_arch("expert_used_count")) or 0))
    emb = int(round(_avg_num(get_arch("embedding_length")) or 0))
    head_count = int(round(_avg_num(get_arch("attention.head_count")) or 0))
    raw_kv_heads = get_arch("attention.head_count_kv")
    if isinstance(raw_kv_heads, list) and raw_kv_heads:
        # Hybrid/recurrent models may put 0 KV heads on SSM layers; sum across layers directly.
        kv_heads_per_layer = [float(x or 0) for x in raw_kv_heads]
        total_kv_head_layers = sum(kv_heads_per_layer)
        attention_layers = sum(1 for x in kv_heads_per_layer if x > 0)
        head_count_kv_avg = total_kv_head_layers / len(kv_heads_per_layer)
    else:
        head_count_kv_avg = _avg_num(raw_kv_heads) or float(head_count)
        attention_layers = layers
        total_kv_head_layers = head_count_kv_avg * layers

    key_len = _avg_num(get_arch("attention.key_length"))
    val_len = _avg_num(get_arch("attention.value_length"))
    default_head_dim = (emb / head_count) if (emb and head_count) else 0.0
    key_dim = int(round(key_len or default_head_dim))
    val_dim = int(round(val_len or default_head_dim))

    sliding_window = _avg_num(get_arch("attention.sliding_window"))
    ssm_state_size = _avg_num(get_arch("ssm.state_size"))
    loop_start = _avg_num(get_arch("loop.start", "loop_start"))
    loop_end = _avg_num(get_arch("loop.end", "loop_end"))
    loop_count = _avg_num(get_arch("loop.count", "loop_count", "num_loops"))

    role_bytes: dict[str, int] = {}
    quant_bytes: dict[str, int] = {}
    has_embedded_mtp = False
    for t in tensors:
        b = int(t["bytes"] or 0)
        role = t["role"]
        role_bytes[role] = role_bytes.get(role, 0) + b
        quant_bytes[t["quant"]] = quant_bytes.get(t["quant"], 0) + b
        if role == "mtp":
            has_embedded_mtp = True

    total_tensor_bytes = sum(role_bytes.values())
    emb_bytes = role_bytes.get("embedding", 0)
    mtp_bytes = role_bytes.get("mtp", 0)
    routed_exps_bytes = role_bytes.get("moe_routed_experts", 0)
    is_moe = expert_count > 0

    # Active weights read per decoded token (B=1):
    # - Token embedding is a single-row lookup, not a full matrix scan.
    # - Output head (LM head) runs once per token (NOT loop_count times).
    # - MTP head only runs when draft-mtp is active.
    # - Routed MoE experts read expert_used / expert_count per pass; looped core layers
    #   (or all layers when num_loops > 1 with no loop_start/loop_end, e.g. Nanbeige) run loop_count times.
    out_head_bytes = role_bytes.get("output_head", 0)
    non_emb_dense_bytes = max(0, total_tensor_bytes - emb_bytes - mtp_bytes - routed_exps_bytes)
    per_layer_dense_bytes = max(0, non_emb_dense_bytes - out_head_bytes)
    if is_moe and expert_count > 0:
        eff_used = expert_used if expert_used > 0 else 1
        active_exps_bytes = routed_exps_bytes * (eff_used / expert_count)
    else:
        active_exps_bytes = float(routed_exps_bytes)

    loop_multiplier_extra = 0.0
    if loop_count and loop_count > 1 and layers > 0:
        if loop_start is not None and loop_end is not None:
            looped_frac = max(0.0, min(1.0, (loop_end - loop_start) / layers))
            loop_multiplier_extra = (loop_count - 1.0) * looped_frac
        else:
            # Whole-model looped transformer (e.g. Nanbeige4.3-3B: all 22 layers run 2x = 44 logical layers & 44 KV layers).
            loop_multiplier_extra = loop_count - 1.0
            total_kv_head_layers *= loop_count

    active_weight_bytes_per_token = int(round(
        out_head_bytes + (per_layer_dense_bytes + active_exps_bytes) * (1.0 + loop_multiplier_extra)
    ))

    is_hybrid_recurrent = bool(
        ssm_state_size
        or role_bytes.get("recurrent_ssm", 0) > 0
        or (layers > 0 and attention_layers < layers)
    )

    return {
        "path": str(p),
        "name": str(kv.get("general.name") or p.name),
        "shards": len(shards),
        "file_bytes": total_file_bytes,
        "file_gib": round(total_file_bytes / (1024 ** 3), 3),
        "tensor_bytes": total_tensor_bytes,
        "tensor_count": len(tensors),
        "architecture": arch,
        "size_label": kv.get("general.size_label"),
        "layers": layers,
        "attention_layers": attention_layers,
        "embedding_length": emb,
        "head_count": head_count,
        "head_count_kv_avg": round(head_count_kv_avg, 2),
        "total_kv_head_layers": total_kv_head_layers,
        "key_dim": key_dim,
        "val_dim": val_dim,
        "sliding_window": int(sliding_window) if sliding_window else None,
        "is_hybrid_recurrent": is_hybrid_recurrent,
        "is_moe": is_moe,
        "expert_count": expert_count,
        "expert_used": expert_used,
        "has_embedded_mtp": has_embedded_mtp,
        "loop_start": int(loop_start) if loop_start is not None else None,
        "loop_end": int(loop_end) if loop_end is not None else None,
        "loop_count": int(loop_count) if loop_count else None,
        "role_mib": {k: round(v / (1024 ** 2), 2) for k, v in sorted(role_bytes.items())},
        "quant_mib": {k: round(v / (1024 ** 2), 2) for k, v in sorted(quant_bytes.items(), key=lambda item: -item[1])},
        "routed_experts_mib": round(routed_exps_bytes / (1024 ** 2), 2),
        "non_emb_dense_mib": round(non_emb_dense_bytes / (1024 ** 2), 2),
        "active_weight_bytes_per_token": active_weight_bytes_per_token,
        "active_weight_mib_per_token": round(active_weight_bytes_per_token / (1024 ** 2), 2),
        "active_weight_gib_per_token": round(active_weight_bytes_per_token / (1024 ** 3), 3),
    }


def estimate_kv_read_bytes_per_token(model_info: dict[str, Any], ctx_pos: int, ctk: str = "f16", ctv: str = "f16") -> int:
    """Exact KV bytes read by attention during a single decode step at context position `ctx_pos`."""
    total_kv_hl = float(model_info.get("total_kv_head_layers") or 0.0)
    k_dim = int(model_info.get("key_dim") or 0)
    v_dim = int(model_info.get("val_dim") or 0)
    if total_kv_hl <= 0 or k_dim <= 0 or v_dim <= 0 or ctx_pos <= 0:
        return 0
    sw = model_info.get("sliding_window")
    eff_ctx = min(ctx_pos, int(sw)) if (sw and int(sw) > 0) else ctx_pos
    bk = KV_BYTES_PER_ELEM.get(str(ctk).lower(), 2.0)
    bv = KV_BYTES_PER_ELEM.get(str(ctv).lower(), 2.0)
    return int(round(total_kv_hl * eff_ctx * (k_dim * bk + v_dim * bv)))


# ---------------------------------------------------------------------------
# Hardware & Vulkan Environment Discovery
# ---------------------------------------------------------------------------

def _query_nvidia_smi_static() -> dict[str, Any] | None:
    exe = "nvidia-smi.exe" if os.name == "nt" else "nvidia-smi"
    fields = [
        "name",
        "driver_version",
        "memory.total",
        "memory.free",
        "memory.used",
        "pcie.link.gen.current",
        "pcie.link.gen.max",
        "pcie.link.width.current",
        "pcie.link.width.max",
        "clocks.max.gr",
        "clocks.max.mem",
        "power.limit",
        "pstate",
    ]
    rc, out, _ = _run_cmd([exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"], timeout=5.0)
    if rc != 0 or not out.strip():
        return None
    line = out.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < len(fields):
        return None

    def num_or_none(s: str) -> float | None:
        try:
            return float(s)
        except Exception:
            return None

    return {
        "name": parts[0],
        "driver_version": parts[1],
        "vram_total_mib": num_or_none(parts[2]),
        "vram_free_mib": num_or_none(parts[3]),
        "vram_used_mib": num_or_none(parts[4]),
        "pcie_gen_cur": parts[5],
        "pcie_gen_max": parts[6],
        "pcie_width_cur": parts[7],
        "pcie_width_max": parts[8],
        "max_gr_clock_mhz": num_or_none(parts[9]),
        "max_mem_clock_mhz": num_or_none(parts[10]),
        "power_limit_w": num_or_none(parts[11]),
        "pstate": parts[12],
    }


def _query_windows_hardware() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    ps = r"""
$ProgressPreference = 'SilentlyContinue'
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L2CacheSize,L3CacheSize
$dimms = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,ConfiguredClockSpeed,Speed,Manufacturer,DeviceLocator)
$os = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,FreePhysicalMemory,TotalVisibleMemorySize
$gpus = @(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM)
$pwr = (powercfg /getactivescheme) 2>$null
[pscustomobject]@{ cpu=$cpu; dimms=$dimms; os=$os; gpus=$gpus; power_scheme="$pwr" } | ConvertTo-Json -Depth 4 -Compress
"""
    rc, out, _ = _run_cmd(["powershell.exe", "-NoProfile", "-Command", ps], timeout=12.0)
    if rc != 0 or not out.strip():
        return {}
    try:
        raw = json.loads(out)
    except Exception:
        return {}

    dimms = raw.get("dimms") or []
    if isinstance(dimms, dict):
        dimms = [dimms]
    speeds = [
        int(d.get("ConfiguredClockSpeed") or d.get("Speed") or 0)
        for d in dimms
        if (d.get("ConfiguredClockSpeed") or d.get("Speed"))
    ]
    ram_mts = max(speeds) if speeds else None
    n_dimms = len(dimms)
    est_channels = 2 if n_dimms >= 2 else (1 if n_dimms == 1 else 2)
    ram_bw_gbs = round(est_channels * 8.0 * ram_mts / 1000.0, 1) if ram_mts else None

    os_info = raw.get("os") or {}
    cpu_info = raw.get("cpu") or {}
    return {
        "cpu_name": cpu_info.get("Name"),
        "physical_cores": cpu_info.get("NumberOfCores"),
        "logical_threads": cpu_info.get("NumberOfLogicalProcessors"),
        "cpu_max_mhz": cpu_info.get("MaxClockSpeed"),
        "l3_cache_kb": cpu_info.get("L3CacheSize"),
        "dimm_count": n_dimms,
        "ram_speed_mts": ram_mts,
        "ram_est_channels": est_channels,
        "ram_peak_bw_gbs": ram_bw_gbs,
        "ram_total_gib": round(float(os_info.get("TotalVisibleMemorySize") or 0) / (1024 ** 2), 2) or None,
        "ram_free_gib": round(float(os_info.get("FreePhysicalMemory") or 0) / (1024 ** 2), 2) or None,
        "os_caption": os_info.get("Caption"),
        "os_version": os_info.get("Version"),
        "power_scheme": (raw.get("power_scheme") or "").strip(),
        "wmi_gpus": raw.get("gpus") or [],
    }


def _query_posix_hardware() -> dict[str, Any]:
    if os.name == "nt":
        return {}
    info: dict[str, Any] = {
        "cpu_name": platform.processor() or platform.machine(),
        "logical_threads": os.cpu_count(),
    }
    if sys.platform == "darwin":
        _, brand, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=3.0)
        _, pcores, _ = _run_cmd(["sysctl", "-n", "hw.physicalcpu"], timeout=3.0)
        _, mem, _ = _run_cmd(["sysctl", "-n", "hw.memsize"], timeout=3.0)
        if brand.strip():
            info["cpu_name"] = brand.strip()
        if pcores.strip().isdigit():
            info["physical_cores"] = int(pcores.strip())
        if mem.strip().isdigit():
            info["ram_total_gib"] = round(int(mem.strip()) / (1024 ** 3), 2)
    elif sys.platform.startswith("linux"):
        try:
            txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            m = re.search(r"model name\s*:\s*(.+)", txt)
            if m:
                info["cpu_name"] = m.group(1).strip()
        except OSError:
            pass
        try:
            txt = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            mt = re.search(r"MemTotal:\s*(\d+)\s*kB", txt)
            ma = re.search(r"MemAvailable:\s*(\d+)\s*kB", txt)
            if mt:
                info["ram_total_gib"] = round(int(mt.group(1)) / (1024 ** 2), 2)
            if ma:
                info["ram_free_gib"] = round(int(ma.group(1)) / (1024 ** 2), 2)
        except OSError:
            pass
    return info


def _query_vulkaninfo() -> dict[str, Any]:
    exe = shutil.which("vulkaninfo")
    if not exe and os.name == "nt":
        vk_sdk = os.environ.get("VULKAN_SDK")
        if vk_sdk:
            for name in ("vulkaninfoSDK.exe", "vulkaninfo.exe"):
                cand = Path(vk_sdk) / "Bin" / name
                if cand.exists():
                    exe = str(cand)
                    break
    if not exe:
        return {}
    rc, out, _ = _run_cmd([exe, "--summary"], timeout=8.0)
    if rc != 0 or not out.strip():
        return {}
    api_m = re.search(r"apiVersion\s*=\s*([^\r\n]+)", out)
    drv_m = re.search(r"driverInfo\s*=\s*([^\r\n]+)", out)
    dev_m = re.search(r"deviceName\s*=\s*([^\r\n]+)", out)
    return {
        "api_version": api_m.group(1).strip() if api_m else None,
        "driver_info": drv_m.group(1).strip() if drv_m else None,
        "device_name": dev_m.group(1).strip() if dev_m else None,
    }


def _query_server_binary_info(server_path: str | None, env: dict[str, str] | None = None) -> dict[str, Any]:
    if not server_path or not Path(server_path).exists():
        return {}
    out: dict[str, Any] = {"path": server_path}
    rc_v, out_v, err_v = _run_cmd([server_path, "--version"], timeout=8.0, env=env)
    ver_text = (out_v + "\n" + err_v).strip()
    if rc_v == 0 or ver_text:
        lines = [ln.strip() for ln in ver_text.splitlines() if ln.strip()]
        out["version_lines"] = lines[:6]
        joined = " ".join(lines)
        if re.search(r"msvc|cl\.exe|visual studio", joined, re.I):
            out["compiler"] = "MSVC"
        elif re.search(r"clang", joined, re.I):
            out["compiler"] = "Clang"
        elif re.search(r"gcc|g\+\+|mingw", joined, re.I):
            out["compiler"] = "GCC"
    rc_d, out_d, err_d = _run_cmd([server_path, "--list-devices"], timeout=8.0, env=env)
    dev_text = (out_d + "\n" + err_d).strip()
    if rc_d == 0 or dev_text:
        out["devices"] = [ln.strip() for ln in dev_text.splitlines() if ln.strip()][:12]
    return out


def collect_hardware_inventory(server_path: str | None = None, env: dict[str, str] | None = None) -> dict[str, Any]:
    nv = _query_nvidia_smi_static()
    host = _query_windows_hardware() if os.name == "nt" else _query_posix_hardware()
    vk = {} if _infer_backend(server_path) == "cuda" else _query_vulkaninfo()
    srv = _query_server_binary_info(server_path, env=env)

    gpu_name = (nv or {}).get("name") or vk.get("device_name")
    if not gpu_name and host.get("wmi_gpus"):
        wmi_gpus = host["wmi_gpus"]
        if isinstance(wmi_gpus, dict):
            wmi_gpus = [wmi_gpus]
        for g in wmi_gpus:
            if isinstance(g, dict) and g.get("Name"):
                gpu_name = g["Name"]
                break

    gpu_bw_gbs = lookup_gpu_peak_bw_gbs(gpu_name)
    ram_bw_gbs = host.get("ram_peak_bw_gbs")

    return {
        "platform": platform.platform(),
        "os": os.name,
        "python": platform.python_version(),
        "gpu_name": gpu_name,
        "gpu_peak_bw_gbs": gpu_bw_gbs,
        "nvidia_smi": nv,
        "vulkaninfo": vk,
        "host": host,
        "ram_peak_bw_gbs": ram_bw_gbs,
        "llama_server": srv,
    }


# ---------------------------------------------------------------------------
# Live GPU Telemetry Sampler (during decode)
# ---------------------------------------------------------------------------

class GpuTelemetrySampler:
    """Polls nvidia-smi every ~120 ms in a background thread during decode."""

    def __init__(self, interval_s: float = 0.12) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._exe = "nvidia-smi.exe" if os.name == "nt" else "nvidia-smi"
        self._available = shutil.which(self._exe) is not None

    def start(self) -> None:
        if not self._available:
            return
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.summarize()

    def _loop(self) -> None:
        fields = (
            "utilization.gpu,utilization.memory,memory.used,memory.free,memory.total,"
            "clocks.gr,clocks.mem,power.draw,temperature.gpu,pstate,clocks_throttle_reasons.active"
        )
        cmd = [self._exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            t0 = time.monotonic()
            rc, out, _ = _run_cmd(cmd, timeout=1.5)
            if rc == 0 and out.strip():
                parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
                if len(parts) >= 11:
                    def _f(s: str) -> float | None:
                        try:
                            return float(s)
                        except Exception:
                            return None
                    self.samples.append({
                        "gpu_util": _f(parts[0]),
                        "mem_util": _f(parts[1]),
                        "vram_used_mib": _f(parts[2]),
                        "vram_free_mib": _f(parts[3]),
                        "vram_total_mib": _f(parts[4]),
                        "gr_mhz": _f(parts[5]),
                        "mem_mhz": _f(parts[6]),
                        "power_w": _f(parts[7]),
                        "temp_c": _f(parts[8]),
                        "pstate": parts[9],
                        "throttle": parts[10],
                    })
            dt = time.monotonic() - t0
            wait = max(0.02, self.interval_s - dt)
            self._stop.wait(wait)

    def summarize(self) -> dict[str, Any]:
        if not self.samples:
            return {"sample_count": 0}

        def agg(key: str) -> dict[str, float] | None:
            vals = [s[key] for s in self.samples if s.get(key) is not None]
            if not vals:
                return None
            return {
                "mean": round(sum(vals) / len(vals), 1),
                "median": round(statistics.median(vals), 1),
                "max": round(max(vals), 1),
                "min": round(min(vals), 1),
            }

        pstates = sorted({s["pstate"] for s in self.samples if s.get("pstate")})
        throttles = sorted({
            s["throttle"]
            for s in self.samples
            if s.get("throttle") and s["throttle"] not in ("0x0000000000000000", "Not Active", "[N/A]")
        })
        return {
            "sample_count": len(self.samples),
            "gpu_util_pct": agg("gpu_util"),
            "mem_util_pct": agg("mem_util"),
            "vram_used_mib": agg("vram_used_mib"),
            "vram_free_mib": agg("vram_free_mib"),
            "vram_total_mib": self.samples[0].get("vram_total_mib"),
            "gr_clock_mhz": agg("gr_mhz"),
            "mem_clock_mhz": agg("mem_mhz"),
            "power_w": agg("power_w"),
            "temp_c": agg("temp_c"),
            "pstates": pstates,
            "throttle_reasons": throttles,
        }


# ---------------------------------------------------------------------------
# llama-server Log Parser
# ---------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def parse_llama_server_log(log_text: str) -> dict[str, Any]:
    """Extract Vulkan device caps, offload splits, VRAM buffers, fit decisions, and perf stats."""
    rt: dict[str, Any] = {
        "gpu_devices": None,
        "vulkan_device_line": None,
        "gpu_device_name": None,
        "uma": None,
        "fp16": None,
        "bf16": None,
        "warp_size": None,
        "shared_memory": None,
        "int_dot": None,
        "matrix_cores": None,
        "vram_total_mib": None,
        "vram_free_mib": None,
        "offloaded_layers": None,
        "total_layers": None,
        "gpu_model_mib": 0.0,
        "cpu_model_mib": 0.0,
        "gpu_kv_mib": 0.0,
        "cpu_kv_mib": 0.0,
        "gpu_compute_mib": 0.0,
        "gpu_expert_cache_mib": 0.0,
        "expert_cache_groups": [],
        "expert_cache_graph_layers": 0,
        "expert_cache_borrowed_slots": 0,
        "expert_cache_stats": {},
        "gpu_other_mib": 0.0,
        "total_gpu_mib": 0.0,
        "fit_lines": [],
        "spec_stats": [],
        "perf_lines": [],
        "warnings": [],
    }

    for raw in (log_text or "").splitlines():
        s = _ANSI_RE.sub("", raw).strip()
        if not s:
            continue

        m = re.search(r"ggml_(?:vulkan|cuda_init):\s+found\s+(\d+)\s+(?:Vulkan|CUDA)\s+devices?", s, re.I)
        if m:
            rt["gpu_devices"] = int(m.group(1))
            continue

        m = re.search(r"Device\s+0:\s+([^,]+),\s+compute\s+capability\s+[\d.]+", s, re.I)
        if m:
            rt["gpu_device_name"] = m.group(1).strip()
            continue

        m = re.search(r"ggml_vulkan:\s+\d+\s*=\s*([^|]+)\|\s*(.+)$", s, re.I)
        if m:
            rt["vulkan_device_line"] = s
            rt["gpu_device_name"] = m.group(1).strip()
            caps = m.group(2)
            for key, pat in [
                ("uma", r"uma:\s*(\d+)"),
                ("fp16", r"fp16:\s*(\d+)"),
                ("bf16", r"bf16:\s*(\d+)"),
                ("warp_size", r"warp size:\s*(\d+)"),
                ("shared_memory", r"shared memory:\s*(\d+)"),
                ("int_dot", r"int dot:\s*(\d+)"),
            ]:
                cm = re.search(pat, caps, re.I)
                if cm:
                    rt[key] = int(cm.group(1))
            mm = re.search(r"matrix cores:\s*([^|]+)", caps, re.I)
            if mm:
                rt["matrix_cores"] = mm.group(1).strip()
            continue

        m = re.search(r"using\s+device\s+(?:Vulkan|CUDA)\d+\s*\(([^)]+)\).*?(\d+)\s*MiB\s+free", s, re.I)
        if m:
            rt["gpu_device_name"] = m.group(1).strip()
            rt["vram_free_mib"] = float(m.group(2))
            continue

        m = re.search(r"\b(?:Vulkan|CUDA)\d+\b.*?(\d+)\s*MiB\s+total.*?(\d+)\s*MiB\s+free", s, re.I)
        if m:
            rt["vram_total_mib"] = float(m.group(1))
            rt["vram_free_mib"] = float(m.group(2))
            continue

        m = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", s, re.I)
        if m:
            rt["offloaded_layers"] = int(m.group(1))
            rt["total_layers"] = int(m.group(2))
            continue

        m = re.search(r"\b(Vulkan|CUDA)\d+\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", s, re.I)
        if m:
            rt["backend"] = m.group(1).lower()
            rt["gpu_model_mib"] += float(m.group(2))
            continue

        m = re.search(r"\b(?:CPU(?:_Mapped)?|Vulkan_Host|CUDA_Host)\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", s, re.I)
        if m:
            rt["cpu_model_mib"] += float(m.group(1))
            continue

        m = re.search(r"\b(?:Vulkan|CUDA)\d+\s+(?:KV|RS|SWA|recurrent|memory)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", s, re.I)
        if m:
            rt["gpu_kv_mib"] += float(m.group(1))
            continue

        m = re.search(r"\b(?:CPU(?:_Mapped)?|Vulkan_Host|CUDA_Host)\s+(?:KV|RS|SWA|recurrent|memory)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", s, re.I)
        if m:
            rt["cpu_kv_mib"] += float(m.group(1))
            continue

        m = re.search(r"\b(?:Vulkan|CUDA)\d+\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", s, re.I)
        if m:
            rt["gpu_compute_mib"] = max(rt["gpu_compute_mib"], float(m.group(1)))
            continue

        m = re.search(r"\bCUDA\d+\s+MoE cache size\s*=\s*([\d.]+)\s*MiB", s, re.I)
        if m:
            rt["gpu_expert_cache_mib"] += float(m.group(1))
            detail = re.search(r"for ([\d.]+) MiB of host experts, (\d+)% of the misses on the CPU", s)
            if detail:
                rt["expert_cache_host_mib"] = float(detail.group(1))
                rt["expert_cache_cpu_pct"] = int(detail.group(2))
            continue

        m = re.search(r"(\d+) layers, (\S+):\s+(\d+) slots \(", s)
        if m:
            rt["expert_cache_groups"].append({"layers": int(m[1]), "type": m[2], "slots": int(m[3])})
            continue
        m = re.search(r"(\d+) layers: ubatches of up to \d+ tokens look up and fill the cache within the graph", s)
        if m:
            rt["expert_cache_graph_layers"] += int(m[1])
            continue
        m = re.search(r"moved \d+ layers \(\S+\) to the compute buffer, (\d+) slots", s)
        if m:
            # Already counted in the compute allocation.
            rt["expert_cache_borrowed_slots"] += int(m[1])
            continue
        m = re.search(r"llama_moe_cache: (ubatch\s+[<>]=? \d+): hits = (\d+), misses = (\d+) "
                      r"\((\d+) on the CPU\), hit rate = ([\d.]+)%, uploaded = ([\d.]+) MiB", s)
        if m:
            rt["expert_cache_stats"][m[1]] = {
                "hits": int(m[2]), "misses": int(m[3]), "cpu_misses": int(m[4]),
                "hit_pct": float(m[5]), "uploaded_mib": float(m[6]),
            }
            continue

        m = re.search(r"\b(?:Vulkan|CUDA)\d+\s+(?:output|layer input|h_nextn)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", s, re.I)
        if m:
            rt["gpu_other_mib"] += float(m.group(1))
            continue

        if "common_params_fit" in s or "fit_params" in s or "tensor_buft_overrides" in s:
            if len(rt["fit_lines"]) < 20:
                rt["fit_lines"].append(s[:240])
        elif "statistics ngram" in s.lower() or ("speculative" in s.lower() and ("acc" in s.lower() or "draft" in s.lower())):
            if len(rt["spec_stats"]) < 20:
                rt["spec_stats"].append(s[:240])
        elif "llama_perf_context_print" in s or "eval time =" in s or "sample time =" in s:
            if len(rt["perf_lines"]) < 20:
                rt["perf_lines"].append(s[:240])
        elif re.search(r"\b(?:warning|error|failed|out of memory)\b", s, re.I) and "http" not in s.lower():
            if len(rt["warnings"]) < 15:
                rt["warnings"].append(s[:240])

    rt["gpu_model_mib"] = round(rt["gpu_model_mib"], 2)
    rt["cpu_model_mib"] = round(rt["cpu_model_mib"], 2)
    rt["gpu_kv_mib"] = round(rt["gpu_kv_mib"], 2)
    rt["cpu_kv_mib"] = round(rt["cpu_kv_mib"], 2)
    rt["gpu_compute_mib"] = round(rt["gpu_compute_mib"], 2)
    rt["gpu_other_mib"] = round(rt["gpu_other_mib"], 2)
    rt["total_gpu_mib"] = round(
        rt["gpu_model_mib"] + rt["gpu_kv_mib"] + rt["gpu_compute_mib"] + rt["gpu_other_mib"]
        + rt["gpu_expert_cache_mib"], 2
    )
    return rt


# ---------------------------------------------------------------------------
# Physical Roofline Math
# ---------------------------------------------------------------------------

def compute_roofline(
    model_info: dict[str, Any],
    log_rt: dict[str, Any],
    hw: dict[str, Any],
    *,
    ctx_pos: int,
    ctk: str,
    ctv: str,
    measured_tok_s: float | None = None,
    gpu_telemetry: dict[str, Any] | None = None,
    is_live_only: bool = False,
) -> dict[str, Any]:
    """Compute exact all-GPU and actual-split hardware decode ceilings (tok/s)."""
    gpu_bw_gbs = hw.get("gpu_peak_bw_gbs")
    # Adjust theoretical GPU VRAM bandwidth upward if live memory clock is overclocked above stock.
    if gpu_bw_gbs and gpu_telemetry:
        live_mem = (gpu_telemetry.get("mem_clock_mhz") or {}).get("median")
        stock_mem = (hw.get("nvidia_smi") or {}).get("max_mem_clock_mhz")
        if live_mem and stock_mem and live_mem > stock_mem * 1.02:
            gpu_bw_gbs = round(gpu_bw_gbs * (live_mem / stock_mem), 1)
    ram_bw_gbs = hw.get("ram_peak_bw_gbs") or 51.2
    ram_bw_estimated = hw.get("ram_peak_bw_gbs") is None

    active_w_bytes = float(model_info.get("active_weight_bytes_per_token") or 0.0)
    kv_bytes = float(estimate_kv_read_bytes_per_token(model_info, ctx_pos, ctk, ctv))

    gpu_m = float(log_rt.get("gpu_model_mib") or 0.0)
    cpu_m = float(log_rt.get("cpu_model_mib") or 0.0)
    total_m = gpu_m + cpu_m

    # Fallback when llama-server hid load_tensors lines: infer GPU/CPU weight split from nvidia-smi VRAM delta.
    # In --live-only mode, `hw.nvidia_smi.vram_used_mib` already includes the running llama-server, so
    # subtracting it would yield ~0 delta and falsely classify a full-GPU server as 100% CPU.
    inferred_split = False
    if total_m <= 0 and not is_live_only and model_info.get("tensor_bytes"):
        model_total_mib = float(model_info["tensor_bytes"]) / (1024 ** 2)
        vram_used = (gpu_telemetry or {}).get("vram_used_mib", {}).get("median") if isinstance(gpu_telemetry, dict) else None
        idle_vram = (hw.get("nvidia_smi") or {}).get("vram_used_mib") or 0.0
        if vram_used is not None and model_total_mib > max(0.0, vram_used - idle_vram):
            est_gpu_weights = max(0.0, (vram_used - idle_vram) - 900.0)
            gpu_m = min(model_total_mib, est_gpu_weights)
            cpu_m = max(0.0, model_total_mib - gpu_m)
            total_m = gpu_m + cpu_m
            inferred_split = True

    if total_m <= 0:
        gpu_active_w = active_w_bytes
        cpu_active_w = 0.0
    elif cpu_m <= 1.0:
        gpu_active_w = active_w_bytes
        cpu_active_w = 0.0
    elif gpu_m <= 1.0:
        gpu_active_w = 0.0
        cpu_active_w = active_w_bytes
    elif model_info.get("is_moe") and model_info.get("routed_experts_mib", 0) > 0:
        dense_mib = float(model_info.get("non_emb_dense_mib") or 0.0)
        exps_mib = float(model_info.get("routed_experts_mib") or 0.0)
        eff_used = max(1, int(model_info.get("expert_used") or 1))
        exp_cnt = max(1, int(model_info.get("expert_count") or 1))
        active_exp_frac = eff_used / exp_cnt
        loop_c = int(model_info.get("loop_count") or 1)
        layers = int(model_info.get("layers") or 1)
        l_start = model_info.get("loop_start")
        l_end = model_info.get("loop_end")
        loop_mult = 1.0 + ((loop_c - 1.0) * max(0.0, min(1.0, (l_end - l_start) / layers)) if (loop_c > 1 and l_start is not None and l_end is not None and layers > 0) else 0.0)
        # Under -fit on, dense tensors pack onto GPU first and leftover VRAM holds whole MoE experts.
        gpu_dense_mib = min(dense_mib, gpu_m)
        cpu_dense_mib = max(0.0, dense_mib - gpu_dense_mib)
        gpu_exps_mib = min(exps_mib, max(0.0, gpu_m - gpu_dense_mib))
        cpu_exps_mib = max(0.0, exps_mib - gpu_exps_mib)
        gpu_active_w = (gpu_dense_mib + gpu_exps_mib * active_exp_frac) * loop_mult * (1024 ** 2)
        cpu_active_w = (cpu_dense_mib + cpu_exps_mib * active_exp_frac) * loop_mult * (1024 ** 2)
    else:
        gpu_frac = gpu_m / total_m
        gpu_active_w = active_w_bytes * gpu_frac
        cpu_active_w = active_w_bytes * (1.0 - gpu_frac)

    cpu_kv = float(log_rt.get("cpu_kv_mib") or 0.0)
    gpu_kv = float(log_rt.get("gpu_kv_mib") or 0.0)
    kv_on_cpu_frac = (cpu_kv / (cpu_kv + gpu_kv)) if (cpu_kv + gpu_kv) > 0 else 0.0
    gpu_bytes = gpu_active_w + kv_bytes * (1.0 - kv_on_cpu_frac)
    cpu_bytes = cpu_active_w + kv_bytes * kv_on_cpu_frac

    result: dict[str, Any] = {
        "ctx_pos": ctx_pos,
        "inferred_split": inferred_split,
        "active_weight_mib": round(active_w_bytes / (1024 ** 2), 2),
        "kv_read_mib": round(kv_bytes / (1024 ** 2), 2),
        "gpu_read_mib_per_tok": round(gpu_bytes / (1024 ** 2), 2),
        "cpu_read_mib_per_tok": round(cpu_bytes / (1024 ** 2), 2),
        "gpu_peak_bw_gbs": gpu_bw_gbs,
        "ram_peak_bw_gbs": ram_bw_gbs,
        "ram_bw_estimated": ram_bw_estimated,
    }

    if gpu_bw_gbs and gpu_bw_gbs > 0:
        all_gpu_ms = ((active_w_bytes + kv_bytes) / (gpu_bw_gbs * 1e9)) * 1000.0
        t_gpu_ms = (gpu_bytes / (gpu_bw_gbs * 1e9)) * 1000.0
        t_cpu_ms = (cpu_bytes / (ram_bw_gbs * 1e9)) * 1000.0 if cpu_bytes > 0 else 0.0
        split_ms = t_gpu_ms + t_cpu_ms
        all_gpu_ceiling = (1000.0 / all_gpu_ms) if all_gpu_ms > 0 else None
        split_ceiling = (1000.0 / split_ms) if split_ms > 0 else None
        result.update({
            "t_gpu_floor_ms": round(t_gpu_ms, 2),
            "t_cpu_floor_ms": round(t_cpu_ms, 2),
            "split_floor_ms": round(split_ms, 2),
            "all_gpu_roofline_tok_s": round(all_gpu_ceiling, 2) if all_gpu_ceiling else None,
            "split_roofline_tok_s": round(split_ceiling, 2) if split_ceiling else None,
        })
        if measured_tok_s and measured_tok_s > 0:
            meas_ms = 1000.0 / measured_tok_s
            eff_bw_gbs = ((gpu_bytes + cpu_bytes) * measured_tok_s) / 1e9
            result["measured_ms_per_tok"] = round(meas_ms, 2)
            result["unexplained_overhead_ms"] = round(max(0.0, meas_ms - split_ms), 2)
            result["effective_bw_gbs"] = round(eff_bw_gbs, 2)
            if split_ceiling:
                result["pct_of_split_roofline"] = round((measured_tok_s / split_ceiling) * 100.0, 1)
            if all_gpu_ceiling:
                result["pct_of_all_gpu_roofline"] = round((measured_tok_s / all_gpu_ceiling) * 100.0, 1)
    return result


# ---------------------------------------------------------------------------
# HTTP / SSE Client for llama-server
# ---------------------------------------------------------------------------

def http_get_json(port: int, path: str, timeout: float = 5.0) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(body) if body else {}
        except Exception:
            return resp.status, body
    except Exception as exc:
        return 0, str(exc)
    finally:
        conn.close()


def http_get_metrics(port: int, timeout: float = 3.0) -> dict[str, float]:
    status, body = http_get_json(port, "/metrics", timeout=timeout)
    if status != 200 or not isinstance(body, str):
        return {}
    out: dict[str, float] = {}
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except Exception:
                pass
    return out


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    lo = int(math.floor(k))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = k - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def run_decode_probe(
    port: int,
    prompt: str,
    *,
    max_tokens: int = 128,
    cache_prompt: bool = False,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Stream one deterministic greedy completion and capture exact timings & per-token ITL."""
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
        "cache_prompt": bool(cache_prompt),
    }
    body = json.dumps(payload).encode("utf-8")

    sampler = GpuTelemetrySampler(interval_s=0.12)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    token_times: list[float] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    content: list[str] = []
    reasoning: list[str] = []
    error: str | None = None

    t_start = time.perf_counter()
    sampler.start()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err_body = resp.read().decode("utf-8", errors="replace")[:500]
            error = f"HTTP {resp.status}: {err_body}"
        else:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError as exc:
                    error = f"Invalid completion stream: {exc}"
                    break
                if obj.get("error"):
                    error = str(obj["error"])
                    break
                if obj.get("timings"):
                    timings = obj["timings"]
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0] or {}
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or ""
                    if c or r:
                        token_times.append(time.perf_counter())
                        content.append(c)
                        reasoning.append(r)
    except Exception as exc:
        error = str(exc)
    finally:
        t_end = time.perf_counter()
        gpu_telem = sampler.stop()
        conn.close()

    itls_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    itls_sorted = sorted(itls_ms)
    ttft_ms = (token_times[0] - t_start) * 1000.0 if token_times else None

    pred_n = timings.get("predicted_n") or len(token_times)
    pred_ms = timings.get("predicted_ms")
    pred_tps = timings.get("predicted_per_second")
    if pred_tps is None and pred_n and len(token_times) >= 2:
        span_s = token_times[-1] - token_times[0]
        if span_s > 0:
            pred_tps = (len(token_times) - 1) / span_s
            pred_ms = span_s * 1000.0

    p50 = _percentile(itls_sorted, 0.50) if itls_sorted else 0.0
    burst_frac = (sum(1 for x in itls_ms if x < 2.0) / len(itls_ms)) if itls_ms else 0.0
    stall_count = sum(1 for x in itls_ms if p50 > 0 and x > max(40.0, p50 * 3.0))

    # Compare both channels independently of SSE chunk boundaries, without storing prompt responses.
    text = "".join(content)
    thought = "".join(reasoning)
    return {
        "error": error,
        "finish_reason": finish_reason,
        "output_sha256": hashlib.sha256(json.dumps([text, thought]).encode()).hexdigest(),
        "wall_ms": round((t_end - t_start) * 1000.0, 1),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "prompt_n": timings.get("prompt_n"),
        "cache_n": timings.get("cache_n"),
        "prompt_ms": round(float(timings["prompt_ms"]), 1) if timings.get("prompt_ms") is not None else None,
        "prompt_tok_s": round(float(timings["prompt_per_second"]), 2) if timings.get("prompt_per_second") is not None else None,
        "predicted_n": pred_n,
        "predicted_ms": round(float(pred_ms), 1) if pred_ms is not None else None,
        "decode_tok_s": round(float(pred_tps), 2) if pred_tps is not None else None,
        "server_decode_tok_s": timings.get("predicted_per_second"),
        "stream_chunks": len(token_times),
        "content_chars": len(text),
        "reasoning_chars": len(thought),
        "itl_ms": {
            "min": round(itls_sorted[0], 2),
            "p10": round(_percentile(itls_sorted, 0.10), 2),
            "p50": round(p50, 2),
            "p90": round(_percentile(itls_sorted, 0.90), 2),
            "p99": round(_percentile(itls_sorted, 0.99), 2),
            "max": round(itls_sorted[-1], 2),
            "jitter_p99_p50": round(_percentile(itls_sorted, 0.99) / p50, 2) if p50 > 0 else None,
            "burst_under_2ms_pct": round(burst_frac * 100.0, 1),
            "stalls_gt_3x_p50": stall_count,
        } if itls_sorted else None,
        "gpu_telemetry": gpu_telem,
        "usage": usage or None,
    }


def build_depth_prompt(target_tokens: int) -> str:
    """Build a deterministic prompt close to `target_tokens` tokens without overshooting n_ctx."""
    if target_tokens <= 128:
        return PROSE_PROMPT
    lines = [
        "Below is a sequence of numbered system notes. Read them carefully and answer the final question."
    ]
    # Plain English sentences tokenize consistently at ~18 tokens/line across BPE vocabularies.
    n_lines = max(1, (target_tokens - 80) // 18)
    topics = ("memory", "cache", "shader", "queue", "buffer", "dispatch", "kernel", "thread")
    for i in range(n_lines):
        t = topics[i % len(topics)]
        lines.append(
            f"Note {i + 1}: the {t} pipeline reported steady latency across worker {((i * 7) % 16) + 1} with normal throughput."
        )
    lines.append(
        "Summarize the architectural reasons why decode throughput drops as KV cache length increases "
        "on discrete Vulkan GPUs, referencing attention memory traffic and bandwidth ceilings."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LocalAI Settings & Variant Arg Builder
# ---------------------------------------------------------------------------

def load_localai_settings(settings_path: Path = SETTINGS_PATH) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "context_size": 8192,
        "ubatch_size": 512,
        "kv_cache_type": "f16",
        "spec_decode": "none",
        "gpu_layers": "auto",
        "vulkan_device": "Vulkan0",
        "threads": 8,
        "llama_server_path": str(
            REPO_ROOT / "llama.cpp" / "build-vulkan" / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
        ),
        "llama_port": 8081,
        "models_folder": str(REPO_ROOT / "models"),
        "flash_attn": True,
        "parallel_slots": 1,
        "reasoning": "on",
        "extra_args": ["-fa", "on", "-np", "1", "--no-ui", "--jinja"],
        "selected_model": None,
        "default_model": None,
    }
    if settings_path.exists():
        try:
            raw = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                defaults.update(raw)
        except Exception:
            pass
    return defaults


def _set_or_replace_flag(args: list[str], names: tuple[str, ...], value: str | None) -> list[str]:
    """Remove all occurrences of `names` (and their value if any) and optionally append `(names[0], value)`."""
    name_set = set(names)
    out: list[str] = []
    i = 0
    while i < len(args):
        a = str(args[i])
        eq = a.find("=")
        head = a[:eq] if eq > 0 else a
        if head in name_set:
            if eq < 0 and i + 1 < len(args) and (
                not str(args[i + 1]).startswith("-") or re.match(r"^-\d+(?:\.\d+)?$", str(args[i + 1]))
            ):
                i += 2
            else:
                i += 1
            continue
        out.append(a)
        i += 1
    if value is not None:
        out.extend([names[0], str(value)])
    return out


def _set_bool_flag(args: list[str], names: tuple[str, ...], present: bool) -> list[str]:
    name_set = set(names)
    out = [a for a in args if str(a) not in name_set]
    if present:
        out.append(names[0])
    return out


def build_base_args(
    settings: dict[str, Any],
    model_path: str,
    port: int,
    mmproj_path: str | None = None,
    *,
    free_vram_mib: float | None = None,
) -> list[str]:
    """Build exact LocalAI launch args via interface/server/llama.js when Node is available, else Python equivalent."""
    s_copy = dict(settings)
    s_copy["llama_port"] = int(port)
    node_exe = shutil.which("node")
    llama_js = INTERFACE_DIR / "server" / "llama.js"
    if node_exe and llama_js.exists():
        opts = {"freeVramMib": free_vram_mib} if free_vram_mib is not None else {}
        script = (
            "const llama = require(process.argv[1]);"
            "const s = JSON.parse(process.argv[2]);"
            "const m = process.argv[3];"
            "const mm = process.argv[4] || null;"
            "const opts = JSON.parse(process.argv[5] || '{}');"
            "process.stdout.write(JSON.stringify(llama.buildArgs(s, m, mm, opts)));"
        )
        rc, out, err = _run_cmd(
            [node_exe, "-e", script, str(llama_js), json.dumps(s_copy), model_path, mmproj_path or "", json.dumps(opts)],
            timeout=8.0,
        )
        if rc != 0 and s_copy.get("inkling_expert_cache_mib"):
            raise ValueError(f"CUDA expert cache planning failed: {err.strip()}")
        if rc == 0 and out.strip():
            try:
                parsed = json.loads(out)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
            except Exception:
                pass

    ctx = int(s_copy.get("context_size") or 8192)
    ngl = s_copy.get("gpu_layers")
    auto_ngl = ngl is None or str(ngl).strip().lower() in ("", "auto", "default", "-1")
    args = [
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx),
        "-ngl", "auto" if auto_ngl else str(ngl),
        "-t", str(s_copy.get("threads") or 8),
        "--metrics",
        "--no-ui",
    ]
    if s_copy.get("flash_attn", True):
        args.extend(["-fa", "on"])
    vk_dev = str(s_copy.get("vulkan_device") or "Vulkan0").strip()
    if _infer_backend(s_copy.get("llama_server_path")) != "cuda" and vk_dev and vk_dev.lower() != "auto":
        args.extend(["--device", vk_dev])
    if s_copy.get("parallel_slots"):
        args.extend(["-np", str(s_copy["parallel_slots"])])
    if s_copy.get("reasoning"):
        args.extend(["--reasoning", str(s_copy["reasoning"])])
    args.extend(["--reasoning-format", "deepseek"])
    if mmproj_path:
        args.extend(["--mmproj", mmproj_path])
    args.extend(["--jinja", "--checkpoint-min-step", "512"])
    if not mmproj_path:
        args.extend(["--cache-reuse", "256"])
    spec = str(s_copy.get("spec_decode") if s_copy.get("spec_decode") is not None else "none").strip().lower()
    if spec and spec not in ("none", "off", "false"):
        args.extend(["--spec-type", spec])
    ub = int(s_copy.get("ubatch_size") or 512)
    args.extend(["-ub", str(ub)])
    kv_k, kv_v = _split_kv_type(s_copy.get("kv_cache_type"))
    args.extend(["-ctk", kv_k, "-ctv", kv_v])
    if auto_ngl:
        args.extend(["-fit", "on", "-fitc", str(ctx), "-fitt", "256"])
    else:
        args.extend(["-fit", "off"])
    return args


def _split_kv_type(raw: Any) -> tuple[str, str]:
    s = str(raw or "f16").strip().lower()
    parts = [p.strip() for p in re.split(r"[/:,]", s) if p.strip()]
    if not parts:
        return "f16", "f16"
    return parts[0], (parts[1] if len(parts) > 1 else parts[0])


def _infer_backend(server_path: str | None) -> str:
    p = str(server_path or "").lower().replace("\\", "/")
    if "cuda" in p or "cublas" in p:
        return "cuda"
    if server_path and "vulkan" not in p:
        folder = Path(server_path).parent
        if (folder / "ggml-cuda.dll").is_file() and not (folder / "ggml-vulkan.dll").exists():
            return "cuda"
    return "vulkan"


def build_variant_matrix(
    base_args: list[str],
    model_info: dict[str, Any],
    *,
    mode: str = "standard",
    only_names: list[str] | None = None,
    q8_base_args: list[str] | None = None,
    backend: str = "vulkan",
    draft_model: str | None = None,
) -> list[dict[str, Any]]:
    """Construct controlled A/B variants that isolate each decode lever cleanly."""
    variants: list[dict[str, Any]] = []

    def add(name: str, desc: str, args: list[str], env: dict[str, str] | None = None, ctk: str = "f16", ctv: str = "f16") -> None:
        variants.append({
            "name": name,
            "description": desc,
            "args": args,
            "env": env or {},
            "ctk": ctk,
            "ctv": ctv,
        })

    cur_ctk = "f16"
    cur_ctv = "f16"
    for i, a in enumerate(base_args):
        if a in ("-ctk", "--cache-type-k") and i + 1 < len(base_args):
            cur_ctk = base_args[i + 1]
        elif a in ("-ctv", "--cache-type-v") and i + 1 < len(base_args):
            cur_ctv = base_args[i + 1]

    has_core_ot = "-ot" in base_args or "--override-tensor" in base_args

    # 1. Exact current LocalAI defaults (includes generic looped-MoE core-first -ot when applicable)
    add(
        "current_defaults",
        "Exact current LocalAI buildArgs" + (" (looped-core -ot)" if has_core_ot else ""),
        list(base_args),
        ctk=cur_ctk,
        ctv=cur_ctv,
    )

    # 2. Stock -fit on baseline (strips any -ot and restores -ngl auto -fit on -fitt 256)
    a_stock = _set_or_replace_flag(list(base_args), ("-ot", "--override-tensor"), None)
    a_stock = _set_or_replace_flag(a_stock, ("-ngl", "--gpu-layers", "--n-gpu-layers"), "auto")
    a_stock = _set_or_replace_flag(a_stock, ("-fit", "--fit"), "on")
    a_stock = _set_or_replace_flag(a_stock, ("-fitt", "--fit-target"), "256")
    a_stock = _set_or_replace_flag(a_stock, ("--spec-type",), None)
    a_stock = _set_bool_flag(a_stock, ("--spec-default",), False)
    add(
        "stock_fit_baseline",
        "Stock -ngl auto -fit on -fitt 256 (isolates core-first -ot speedup)",
        a_stock,
        ctk=cur_ctk,
        ctv=cur_ctv,
    )

    # 3. Matched Q8_0 KV cache (re-planned with core-first -ot when available so extra core layer can fit)
    if q8_base_args is not None:
        a_q8 = list(q8_base_args)
    else:
        a_q8 = _set_or_replace_flag(list(base_args), ("-ctk", "--cache-type-k"), "q8_0")
        a_q8 = _set_or_replace_flag(a_q8, ("-ctv", "--cache-type-v"), "q8_0")
    add(
        "kv_q8",
        "-ctk q8_0 -ctv q8_0" + (" + re-planned core-first -ot" if q8_base_args else ""),
        a_q8,
        ctk="q8_0",
        ctv="q8_0",
    )

    # 4. FlashAttention OFF (checks if FA shader/kernel is slower than standard attn on this GPU/driver)
    a_nofa = _set_or_replace_flag(list(base_args), ("-fa", "--flash-attn"), "off")
    a_nofa = _set_or_replace_flag(a_nofa, ("-ctk", "--cache-type-k"), "f16")
    a_nofa = _set_or_replace_flag(a_nofa, ("-ctv", "--cache-type-v"), "f16")
    add(
        "fa_off",
        f"Current defaults with -fa off + f16 KV (checks {backend.upper()} FlashAttention decode overhead)",
        a_nofa,
        ctk="f16",
        ctv="f16",
    )

    # 5. Thread count check (-t 6 vs default -t 8 on hybrid CPU+GPU)
    a_t6 = _set_or_replace_flag(list(base_args), ("-t", "--threads"), "6")
    add(
        "threads_6",
        "Current defaults with -t 6 (checks CPU memory-controller / OS contention)",
        a_t6,
        ctk=cur_ctk,
        ctv=cur_ctv,
    )

    if backend == "cuda":
        # CUDA GP104-specific levers: Pascal CUDA graphs + WDDM spin-poll, fusion guard, and F16/Q5_1 KV A/B.
        add(
            "cuda_pascal_graphs",
            "GGML_CUDA_ALLOW_PASCAL_GRAPHS=1 + GGML_CUDA_WDDM_SPIN_US=2000 (eliminates WDDM kernel launch overhead on sm_61)",
            list(base_args),
            env={"GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1", "GGML_CUDA_WDDM_SPIN_US": "2000"},
            ctk=cur_ctk,
            ctv=cur_ctv,
        )
        add(
            "cuda_no_fusion",
            "GGML_CUDA_DISABLE_FUSION=1 (checks sm_61 mmvq fusion regression ggml-org/llama.cpp#32229)",
            list(base_args),
            env={"GGML_CUDA_DISABLE_FUSION": "1"},
            ctk=cur_ctk,
            ctv=cur_ctv,
        )
        if cur_ctk != "f16" or cur_ctv != "f16":
            a_f16 = _set_or_replace_flag(list(base_args), ("-ctk", "--cache-type-k"), "f16")
            a_f16 = _set_or_replace_flag(a_f16, ("-ctv", "--cache-type-v"), "f16")
            add(
                "kv_f16",
                "-ctk f16 -ctv f16 (avoids sm_61 quantized-KV FP16 dequant stall in FA)",
                a_f16,
                ctk="f16",
                ctv="f16",
            )
        a_q8_q51 = _set_or_replace_flag(list(base_args), ("-ctk", "--cache-type-k"), "q8_0")
        a_q8_q51 = _set_or_replace_flag(a_q8_q51, ("-ctv", "--cache-type-v"), "q5_1")
        add(
            "kv_q8_q5_1",
            "-ctk q8_0 -ctv q5_1 (Nanbeige Q6_K QAD+RL-QAT trained KV quant)",
            a_q8_q51,
            ctk="q8_0",
            ctv="q5_1",
        )
        a_q51 = _set_or_replace_flag(list(base_args), ("-ctk", "--cache-type-k"), "q5_1")
        a_q51 = _set_or_replace_flag(a_q51, ("-ctv", "--cache-type-v"), "q5_1")
        add(
            "kv_q5_1",
            "-ctk q5_1 -ctv q5_1 (Nanbeige Q4_K_M QAD+RL-QAT trained KV quant)",
            a_q51,
            ctk="q5_1",
            ctv="q5_1",
        )

    if draft_model:
        dn = Path(draft_model).name.lower()
        spec_type = "draft-dflash2" if "dflash2" in dn else ("draft-dflash" if "dflash" in dn else "draft")
        a_df = _set_or_replace_flag(list(base_args), ("-md", "--model-draft"), draft_model)
        a_df = _set_or_replace_flag(a_df, ("--spec-type",), spec_type)
        a_df = _set_or_replace_flag(a_df, ("-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft"), "99")
        a_df = _set_or_replace_flag(a_df, ("--spec-draft-n-max", "--draft-max"), "7")
        a_df = _set_or_replace_flag(a_df, ("-ctkd", "--spec-draft-type-k", "--cache-type-k-draft"), "q8_0")
        a_df = _set_or_replace_flag(a_df, ("-ctvd", "--spec-draft-type-v", "--cache-type-v-draft"), "q8_0")
        cuda_env = {"GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1", "GGML_CUDA_WDDM_SPIN_US": "2000"} if backend == "cuda" else {}
        add(
            "draft_dflash2",
            f"Speculative decoding with {Path(draft_model).name} (--spec-type {spec_type} n_max=7 -ctkd/-ctvd q8_0)",
            a_df,
            env=cuda_env,
            ctk=cur_ctk,
            ctv=cur_ctv,
        )
        if spec_type in ("draft-dflash2", "draft-dflash"):
            a_hyb = _set_or_replace_flag(list(a_df), ("--spec-type",), f"ngram-mod,{spec_type}")
            a_hyb = _set_or_replace_flag(a_hyb, ("--spec-ngram-mod-n-match",), "12")
            a_hyb = _set_or_replace_flag(a_hyb, ("--spec-ngram-mod-n-min",), "8")
            a_hyb = _set_or_replace_flag(a_hyb, ("--spec-ngram-mod-n-max",), "16")
            add(
                "draft_dflash2_ngram",
                f"Hybrid ngram-mod,{spec_type} (skip draft on >=8-tok repeats + tail extend to 16 tok)",
                a_hyb,
                env={**cuda_env, "LLAMA_SPEC_DFLASH_NGRAM_EXTEND": "1"},
                ctk=cur_ctk,
                ctv=cur_ctv,
            )

    if mode != "quick":
        # 6. --poll 100
        a_poll = _set_or_replace_flag(list(base_args), ("--poll",), "100")
        add(
            "poll100",
            "Current defaults + --poll 100 (eliminates CPU worker sleep between hybrid layers)",
            a_poll,
            ctk=cur_ctk,
            ctv=cur_ctv,
        )

        # 7. --op-offload ON vs default --no-op-offload
        a_op = _set_bool_flag(list(base_args), ("--op-offload", "--no-op-offload"), True)
        add(
            "op_offload_on",
            "Current defaults with --op-offload (verifies --no-op-offload benefit)",
            a_op,
            ctk=cur_ctk,
            ctv=cur_ctv,
        )

        # 8. -ub 256 vs default -ub 512
        a_ub256 = _set_or_replace_flag(list(base_args), ("-ub", "--ubatch-size"), "256")
        add(
            "ub256",
            "Current defaults with -ub 256 (checks prefill vs VRAM scratch trade-off)",
            a_ub256,
            ctk=cur_ctk,
            ctv=cur_ctv,
        )

        if backend != "cuda":
            # 9. Windows ReBAR guard: GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
            add(
                "vk_no_host_vis_vidmem",
                "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 (prevents WDDM ReBAR system-RAM spill)",
                list(base_args),
                env={"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"},
                ctk=cur_ctk,
                ctv=cur_ctv,
            )

    if mode == "full":
        # 10. Small-draft ngram-mod (8..16 tokens)
        a_ng_sm = _set_or_replace_flag(list(base_args), ("--spec-type",), "ngram-mod")
        a_ng_sm = _set_or_replace_flag(a_ng_sm, ("--spec-ngram-mod-n-match",), "12")
        a_ng_sm = _set_or_replace_flag(a_ng_sm, ("--spec-ngram-mod-n-min",), "8")
        a_ng_sm = _set_or_replace_flag(a_ng_sm, ("--spec-ngram-mod-n-max",), "16")
        add(
            "ngram_small_8_16",
            "Current defaults + ngram-mod (n_match=12, n_min=8, n_max=16)",
            a_ng_sm,
            ctk=cur_ctk,
            ctv=cur_ctv,
        )

        # 11. --load-mode none (explicitly check mmap off for dense partial offload)
        a_lm = _set_or_replace_flag(list(base_args), ("-lm", "--load-mode"), "none")
        add(
            "load_mode_none",
            "Current defaults + --load-mode none",
            a_lm,
            ctk=cur_ctk,
            ctv=cur_ctv,
        )

        # 12. Embedded MTP if model supports it
        if model_info.get("has_embedded_mtp"):
            a_mtp = _set_or_replace_flag(list(base_args), ("--spec-type",), "draft-mtp")
            a_mtp = _set_or_replace_flag(a_mtp, ("--spec-draft-n-max",), "1")
            add(
                "draft_mtp",
                "Current defaults + --spec-type draft-mtp --spec-draft-n-max 1",
                a_mtp,
                ctk=cur_ctk,
                ctv=cur_ctv,
            )

    if only_names:
        wanted = {n.strip() for n in only_names if n.strip()}
        variants = [v for v in variants if v["name"] in wanted]
    return variants


# ---------------------------------------------------------------------------
# Managed llama-server Runner
# ---------------------------------------------------------------------------

def _build_child_env(server_path: str, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    bin_dir = str(Path(server_path).resolve().parent)
    sep = ";" if os.name == "nt" else ":"
    path_key = "Path" if (os.name == "nt" and "Path" in env) else "PATH"
    prepend = [bin_dir]
    backend = _infer_backend(server_path)
    if os.name == "nt":
        if backend == "cuda" and env.get("CUDA_PATH"):
            cuda_bin = str(Path(env["CUDA_PATH"]) / "bin")
            if Path(cuda_bin).is_dir():
                prepend.append(cuda_bin)
        elif backend == "vulkan" and env.get("VULKAN_SDK"):
            vk_bin = str(Path(env["VULKAN_SDK"]) / "Bin")
            if Path(vk_bin).is_dir():
                prepend.append(vk_bin)
    existing = env.get(path_key, "")
    env[path_key] = sep.join(prepend + ([existing] if existing else []))
    if extra_env:
        env.update(extra_env)
    return env


def run_managed_variant(
    server_path: str,
    variant: dict[str, Any],
    port: int,
    *,
    max_tokens: int,
    startup_timeout_s: float = 180.0,
    run_code_probe: bool = True,
) -> dict[str, Any]:
    """Spawn llama-server for one variant, wait for /health, run probes, capture full logs, clean up."""
    args = _set_or_replace_flag(list(variant["args"]), ("--port", "-p"), str(port))
    # Enable verbose startup logging so llama-server 1.1.1+ emits ggml_vulkan/load_tensors buffer splits.
    if "-v" not in args and "--verbose" not in args:
        args.append("--verbose")
    env = _build_child_env(server_path, variant.get("env"))
    bin_dir = str(Path(server_path).resolve().parent)

    log_lines: list[str] = []
    log_lock = threading.Lock()
    proc: subprocess.Popen[str] | None = None
    t_launch = time.perf_counter()

    def _drain(stream: Any) -> None:
        try:
            for line in iter(stream.readline, ""):
                with log_lock:
                    log_lines.append(line)
        except Exception:
            pass

    try:
        kwargs: dict[str, Any] = {
            "cwd": bin_dir,
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen([server_path, *args], **kwargs)
        t_out = threading.Thread(target=_drain, args=(proc.stdout,), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr,), daemon=True)
        t_out.start()
        t_err.start()

        deadline = time.monotonic() + startup_timeout_s
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            status, _ = http_get_json(port, "/health", timeout=2.0)
            if status == 200:
                ready = True
                break
            time.sleep(0.35)

        load_s = round(time.perf_counter() - t_launch, 2)
        if not ready:
            _kill_process_tree(proc)
            t_out.join(timeout=1.5)
            t_err.join(timeout=1.5)
            with log_lock:
                raw_log = "".join(log_lines)
            return {
                "name": variant["name"],
                "description": variant["description"],
                "args": args,
                "env_overrides": variant.get("env") or {},
                "ctk": variant["ctk"],
                "ctv": variant["ctv"],
                "load_s": load_s,
                "error": f"llama-server failed to become healthy (exit={proc.poll()})",
                "log_runtime": parse_llama_server_log(raw_log),
                "log_tail": raw_log.splitlines()[-30:],
            }

        _, props = http_get_json(port, "/props", timeout=3.0)
        time.sleep(0.4)

        # Warmup 8 tokens so Vulkan pipelines / shader caches are hot before measurement.
        _ = run_decode_probe(port, "Say ok.", max_tokens=8, cache_prompt=False, timeout=120.0)

        prose = run_decode_probe(port, PROSE_PROMPT, max_tokens=max_tokens, cache_prompt=False)
        code = run_decode_probe(port, CODE_EDIT_PROMPT, max_tokens=max_tokens, cache_prompt=False) if run_code_probe else None
        metrics = http_get_metrics(port)

        _kill_process_tree(proc)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        with log_lock:
            raw_log = "".join(log_lines)

        return {
            "name": variant["name"],
            "description": variant["description"],
            "args": args,
            "env_overrides": variant.get("env") or {},
            "ctk": variant["ctk"],
            "ctv": variant["ctv"],
            "load_s": load_s,
            "build_info": props.get("build_info") if isinstance(props, dict) else None,
            "n_ctx_actual": (props.get("default_generation_settings") or {}).get("n_ctx") if isinstance(props, dict) else None,
            "metrics": metrics or None,
            "log_runtime": parse_llama_server_log(raw_log),
            "prose_probe": prose,
            "code_probe": code,
        }
    finally:
        _kill_process_tree(proc)
        for _ in range(25):
            if not _is_port_open(port):
                break
            time.sleep(0.2)


def run_depth_sweep(
    server_path: str,
    variant: dict[str, Any],
    port: int,
    ctx_limit: int,
    *,
    max_tokens: int = 96,
) -> list[dict[str, Any]]:
    """Measure decode speed across increasing prompt depths on the winning variant."""
    candidates = [128, 1024, 2048, 4096, 6144, 12288]
    depths = [d for d in candidates if d + max_tokens + 256 <= ctx_limit]
    if not depths:
        depths = [max(64, ctx_limit // 4)]
    if len(depths) > 4:
        depths = [depths[0], depths[len(depths) // 3], depths[(2 * len(depths)) // 3], depths[-1]]

    args = _set_or_replace_flag(list(variant["args"]), ("--port", "-p"), str(port))
    env = _build_child_env(server_path, variant.get("env"))
    bin_dir = str(Path(server_path).resolve().parent)
    proc: subprocess.Popen[str] | None = None
    results: list[dict[str, Any]] = []
    try:
        kwargs: dict[str, Any] = {
            "cwd": bin_dir,
            "env": env,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen([server_path, *args], **kwargs)
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return results
            st, _ = http_get_json(port, "/health", timeout=2.0)
            if st == 200:
                break
            time.sleep(0.35)
        else:
            return results

        _ = run_decode_probe(port, "Say ok.", max_tokens=8, cache_prompt=False, timeout=120.0)
        for d in depths:
            pr = run_decode_probe(port, build_depth_prompt(d), max_tokens=max_tokens, cache_prompt=False)
            results.append({
                "target_prompt_tokens": d,
                "actual_prompt_tokens": pr.get("prompt_n"),
                "prefill_tok_s": pr.get("prompt_tok_s"),
                "decode_tok_s": pr.get("decode_tok_s"),
                "predicted_n": pr.get("predicted_n"),
                "itl_p50_ms": (pr.get("itl_ms") or {}).get("p50"),
                "itl_p99_ms": (pr.get("itl_ms") or {}).get("p99"),
                "error": pr.get("error"),
            })
        return results
    finally:
        _kill_process_tree(proc)
        for _ in range(25):
            if not _is_port_open(port):
                break
            time.sleep(0.2)


# ---------------------------------------------------------------------------
# Bottleneck Analyzer & Markdown Report Renderer
# ---------------------------------------------------------------------------

def inkling_peak_mib(run: dict[str, Any], idle_mib: float | None) -> float | None:
    """Peak sampled board delta, including CUDA overhead, with the allocation log as a lower bound."""
    if idle_mib is None or not math.isfinite(idle_mib) or idle_mib < 0:
        return None
    peaks = []
    for key in ("prose_probe", "code_probe"):
        telemetry = (run.get(key) or {}).get("gpu_telemetry") or {}
        peak = (telemetry.get("vram_used_mib") or {}).get("max")
        if peak is None or not math.isfinite(peak) or peak <= idle_mib:
            return None
        peaks.append(peak)
    return max(max(peaks) - idle_mib, (run.get("log_runtime") or {}).get("total_gpu_mib") or 0)


def check_inkling_residency(
    baseline: dict[str, Any], candidate: dict[str, Any], resident: dict[str, Any] | None = None,
    *, expert_cache: bool = False,
) -> list[str]:
    failures = []
    runs = [baseline, candidate] if resident is None else [baseline, candidate, resident]
    if any(run.get("error") for run in runs):
        return ["Server launch failed; no valid A/B comparison."]
    if not baseline.get("n_ctx_actual") or len({run.get("n_ctx_actual") for run in runs}) != 1:
        failures.append("Missing or different effective context sizes.")
    if expert_cache:
        rt = candidate.get("log_runtime") or {}
        groups = rt.get("expert_cache_groups") or []
        if (not rt.get("gpu_expert_cache_mib") or rt.get("expert_cache_cpu_pct") != 75
                or sum(g["layers"] for g in groups if g["slots"] >= 8) != 24):
            failures.append("CUDA cache with 75% CPU miss share not confirmed for all 24 physical banks.")
        if any((r.get("log_runtime") or {}).get("backend") != "cuda" for r in runs):
            failures.append("Not all runs confirmed CUDA model buffers.")
        if resident is None or (resident.get("log_runtime") or {}).get("gpu_expert_cache_mib"):
            failures.append("Missing uncached static residency baseline.")
        if any(not r.get("peak_vram_mib") or not math.isfinite(r["peak_vram_mib"]) or r["peak_vram_mib"] <= 0
               for r in runs):
            failures.append("Missing VRAM telemetry.")
    if resident is None:
        before = (baseline.get("log_runtime") or {}).get("gpu_model_mib")
        after = (candidate.get("log_runtime") or {}).get("gpu_model_mib")
        if not before or not after or after <= before:
            failures.append("No measured increase in GPU model weights.")
    elif (not expert_cache or "-md" in candidate.get("args", [])) and not (candidate.get("metrics") or {}).get("llamacpp:spec_decode_num_accepted_tokens_total"):
        failures.append("No verified draft acceptances reported.")
    for key in ("prose_probe", "code_probe"):
        probes = [run.get(key) or {} for run in runs]
        if any(p.get("error") or not p.get("content_chars") or not p.get("output_sha256")
               or p.get("finish_reason") not in ("stop", "length") for p in probes):
            failures.append(f"{key}: incomplete or missing visible output; try increasing --tokens.")
        elif len({(p["output_sha256"], p["finish_reason"]) for p in probes}) != 1:
            failures.append(f"{key}: greedy content, reasoning or finish reason changed.")
        # One speculative SSE event can contain several tokens. Never time chunks as tokens.
        rates = [p.get("server_decode_tok_s") for p in probes]
        if not all(isinstance(r, (int, float)) and math.isfinite(r) and r > 0 for r in rates):
            failures.append(f"{key}: missing server decode timing.")
        elif expert_cache and resident is not None:
            if rates[1] < max(12.9, rates[0], rates[2]):
                failures.append(f"{key}: below 12.9 tok/s or a measured baseline speed.")
        elif resident is not None and rates[1] < 2 * max(rates[0], rates[2]):
            failures.append(f"{key}: {rates[1] / rates[2]:.4f}x vs residency; need 2x vs both baselines.")
        elif rates[1] <= rates[0]:
            failures.append(f"{key}: no measured decode gain.")
    return failures


def rank_inkling_caches(results: list[dict[str, Any]]) -> tuple[list[str], bool]:
    baseline, static, *candidates = results
    findings = []
    best_gain = 0.0
    best_name = None
    for run in candidates:
        errors = check_inkling_residency(baseline, run, static, expert_cache=True)
        if errors:
            findings.append(f"REJECT {run['name']}: " + " ".join(errors))
            continue
        gains = {
            key: (run[key]["server_decode_tok_s"] * static["peak_vram_mib"])
            / (static[key]["server_decode_tok_s"] * run["peak_vram_mib"])
            for key in ("prose_probe", "code_probe")
        }
        run["efficiency_vs_static"] = gains
        gain = min(gains.values())
        findings.append(f"{run['name']}: prose {gains['prose_probe']:.4f}x, code {gains['code_probe']:.4f}x tok/s per GiB vs static.")
        if gain > best_gain:
            best_gain, best_name = gain, run["name"]
    if best_name:
        findings.append(f"Best qualifying cache: {best_name} ({best_gain:.4f}x on the weaker probe).")
    passed = best_gain >= 10
    findings.append("10x target met on both probes." if passed else "10x target NOT met.")
    return findings, passed


def analyze_bottlenecks(report: dict[str, Any]) -> list[str]:
    """Produce concise, data-backed root-cause findings from the profile."""
    findings: list[str] = []
    variants = report.get("variants") or []
    by_name = {v["name"]: v for v in variants if not v.get("error")}
    hw = report.get("hardware") or {}
    model = report.get("model") or {}

    def prose_tps(v: dict[str, Any] | None) -> float | None:
        return (v.get("prose_probe") or {}).get("decode_tok_s") if v else None

    def code_tps(v: dict[str, Any] | None) -> float | None:
        return (v.get("code_probe") or {}).get("decode_tok_s") if v else None

    cur = by_name.get("current_defaults")
    stock = by_name.get("stock_fit_baseline")
    ns = by_name.get("no_spec")
    f256 = by_name.get("fitt256_ub256")
    q8 = by_name.get("kv_q8") or by_name.get("kv_q8_fitt256")
    poll = by_name.get("poll100")
    nohv = by_name.get("vk_no_host_vis_vidmem")
    noop = by_name.get("no_op_offload")
    op_on = by_name.get("op_offload_on")
    ng_sm = by_name.get("ngram_small_8_16")
    fa_off = by_name.get("fa_off")
    t6 = by_name.get("threads_6")
    ub256 = by_name.get("ub256")

    if cur and stock and prose_tps(cur) and prose_tps(stock):
        delta_pct = ((prose_tps(cur) - prose_tps(stock)) / prose_tps(stock)) * 100.0
        findings.append(
            f"CORE-FIRST -OT VS STOCK -FIT: `current_defaults` = {prose_tps(cur):.2f} tok/s vs "
            f"`stock_fit_baseline` = {prose_tps(stock):.2f} tok/s ({delta_pct:+.1f}%)."
        )

    if cur and ns and prose_tps(cur) and prose_tps(ns):
        delta_pct = ((prose_tps(cur) - prose_tps(ns)) / prose_tps(ns)) * 100.0
        if delta_pct < -8.0:
            findings.append(
                f"SPEC DECODE PENALTY: default `ngram-mod` slowed prose decode by {abs(delta_pct):.1f}% "
                f"({prose_tps(cur):.2f} vs {prose_tps(ns):.2f} tok/s with spec OFF)"
                + (" — hybrid/recurrent state rollback likely!" if model.get("is_hybrid_recurrent") else ".")
            )
        elif delta_pct > 8.0:
            findings.append(
                f"SPEC DECODE GAIN: default `ngram-mod` boosted prose decode by +{delta_pct:.1f}% "
                f"({prose_tps(cur):.2f} vs {prose_tps(ns):.2f} tok/s)."
            )

    if ng_sm and f256 and code_tps(ng_sm) and code_tps(f256):
        c_delta = ((code_tps(ng_sm) - code_tps(f256)) / code_tps(f256)) * 100.0
        p_delta = (((prose_tps(ng_sm) or 0) - (prose_tps(f256) or 1)) / (prose_tps(f256) or 1)) * 100.0
        findings.append(
            f"TUNED NGRAM (8..16): prose {p_delta:+.1f}% ({prose_tps(ng_sm):.2f} tok/s), "
            f"code-edit {c_delta:+.1f}% ({code_tps(ng_sm):.2f} vs {code_tps(f256):.2f} tok/s)."
        )

    if ns and f256:
        rt_ns = ns.get("log_runtime") or {}
        rt_256 = f256.get("log_runtime") or {}
        if (rt_256.get("gpu_model_mib") or 0) > (rt_ns.get("gpu_model_mib") or 0) + 20:
            findings.append(
                f"FITT-512 EVICTION: `-fitt 256` put {rt_256['gpu_model_mib']:.0f} MiB on GPU vs "
                f"{rt_ns['gpu_model_mib']:.0f} MiB at `-fitt 512` "
                f"(layers {rt_256.get('offloaded_layers')}/{rt_256.get('total_layers')} vs "
                f"{rt_ns.get('offloaded_layers')}/{rt_ns.get('total_layers')}; "
                f"decode {prose_tps(f256)} vs {prose_tps(ns)} tok/s)."
            )

    scored = [v for v in by_name.values() if prose_tps(v)]
    if scored:
        best = max(scored, key=lambda v: prose_tps(v) or 0.0)
        brt = best.get("log_runtime") or {}
        broof = best.get("roofline") or {}
        has_cpu_offload = (brt.get("cpu_model_mib") or 0) > 10 or (broof.get("cpu_read_mib_per_tok") or 0) > 10
        if has_cpu_offload:
            cpu_mib_label = (
                f"{brt['cpu_model_mib']:.0f} MiB weights on CPU ({brt.get('offloaded_layers')}/{brt.get('total_layers')} layers on GPU)"
                if (brt.get("cpu_model_mib") or 0) > 10
                else f"~{broof.get('cpu_read_mib_per_tok')} MiB/tok read from CPU RAM (inferred from VRAM delta)"
            )
            findings.append(
                f"CPU-RAM BOUND (PARTIAL OFFLOAD): best variant `{best['name']}` has {cpu_mib_label}. "
                f"All-GPU roofline = {broof.get('all_gpu_roofline_tok_s')} tok/s vs split roofline = {broof.get('split_roofline_tok_s')} tok/s "
                f"(measured {prose_tps(best):.2f} tok/s, {broof.get('pct_of_split_roofline')}% of split ceiling)."
            )
        else:
            findings.append(
                f"FULL GPU OFFLOAD: best variant `{best['name']}` achieved {prose_tps(best):.2f} tok/s "
                f"({broof.get('pct_of_all_gpu_roofline')}% of {broof.get('all_gpu_roofline_tok_s')} tok/s VRAM roofline; "
                f"effective BW {broof.get('effective_bw_gbs')} GB/s vs {broof.get('gpu_peak_bw_gbs')} GB/s peak)."
            )

        g = (best.get("prose_probe") or {}).get("gpu_telemetry") or {}
        if g.get("sample_count", 0) > 0:
            v_max = (g.get("vram_used_mib") or {}).get("max")
            v_tot = g.get("vram_total_mib")
            if v_max and v_tot and v_max >= v_tot * 0.96:
                findings.append(
                    f"WDDM VRAM SPILL RISK: peak nvidia-smi VRAM reached {v_max:.0f}/{v_tot:.0f} MiB "
                    f"({v_max / v_tot * 100:.1f}%) during `{best['name']}` decode."
                )
            gu = (g.get("gpu_util_pct") or {}).get("median")
            if gu is not None and gu < 55 and not has_cpu_offload:
                findings.append(
                    f"LOW GPU UTILIZATION ({gu:.0f}% median) despite 100% GPU weights: "
                    f"indicates GPU dispatch/sync overhead, CPU sampling/driver stall, or MSVC build issue."
                )
            mem_mhz = (g.get("mem_clock_mhz") or {}).get("median")
            max_mem = (hw.get("nvidia_smi") or {}).get("max_mem_clock_mhz")
            if mem_mhz and max_mem and mem_mhz < max_mem * 0.90:
                findings.append(
                    f"MEMORY CLOCK THROTTLE / P2 STATE: VRAM ran at {mem_mhz:.0f} MHz vs {max_mem:.0f} MHz max "
                    f"(pstates={g.get('pstates')}, throttle={g.get('throttle_reasons')}) — directly cuts decode ceiling!"
                )

    base_cmp = cur or f256 or ns
    if base_cmp and prose_tps(base_cmp):
        bt = prose_tps(base_cmp) or 1.0
        for label, var in [
            ("CUDA Pascal Graphs + WDDM spin", by_name.get("cuda_pascal_graphs")),
            ("CUDA disable fusion", by_name.get("cuda_no_fusion")),
            ("Hybrid ngram-mod + DFlash2", by_name.get("draft_dflash2_ngram")),
            ("DFlash2 speculative draft", by_name.get("draft_dflash2")),
            ("F16 KV cache", by_name.get("kv_f16")),
            ("Q8_0/Q5_1 KV cache", by_name.get("kv_q8_q5_1")),
            ("Q5_1 KV cache", by_name.get("kv_q5_1")),
            ("Q8_0 KV cache", q8),
            ("-fa off", fa_off),
            ("-t 6", t6),
            ("--poll 100", poll),
            ("--op-offload ON", op_on),
            ("-ub 256", ub256),
            ("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1", nohv),
            ("--no-op-offload", noop),
        ]:
            if var and var is not base_cmp and prose_tps(var):
                pct = ((prose_tps(var) - bt) / bt) * 100.0
                if abs(pct) >= 3.0:
                    findings.append(
                        f"{label}: {pct:+.1f}% vs `{base_cmp['name']}` ({prose_tps(var):.2f} vs {bt:.2f} tok/s)."
                    )

    comp = (hw.get("llama_server") or {}).get("compiler") or ""
    if comp == "MSVC":
        findings.append(
            "BUILD NOTE: `llama-server` appears MSVC-built — check `ggml-org/llama.cpp#28219` if speculative decoding stalls."
        )

    sweep = [r for r in (report.get("depth_sweep") or []) if r.get("decode_tok_s") and r.get("actual_prompt_tokens")]
    if len(sweep) >= 2:
        first, last = sweep[0], sweep[-1]
        ms1 = 1000.0 / first["decode_tok_s"]
        ms2 = 1000.0 / last["decode_tok_s"]
        dk = (last["actual_prompt_tokens"] - first["actual_prompt_tokens"]) / 1000.0
        if dk > 0.2:
            slope = (ms2 - ms1) / dk
            findings.append(
                f"CONTEXT DEPTH SCALING: {first['decode_tok_s']:.2f} tok/s @ {first['actual_prompt_tokens']} tok -> "
                f"{last['decode_tok_s']:.2f} tok/s @ {last['actual_prompt_tokens']} tok "
                f"(+{slope:.2f} ms/tok per 1K context)."
            )

    return findings


def render_markdown_report(report: dict[str, Any]) -> str:
    hw = report.get("hardware") or {}
    nv = hw.get("nvidia_smi") or {}
    host = hw.get("host") or {}
    m = report.get("model") or {}
    lines: list[str] = []

    backend = next(((v.get("log_runtime") or {}).get("backend") for v in report.get("variants", [])
                    if (v.get("log_runtime") or {}).get("backend")), report.get("backend"))
    label = "CUDA" if backend == "cuda" else "Vulkan"
    lines.append(f"# LocalAI {label} Decode Roofline Profile")
    lines.append(f"- **Timestamp:** {report.get('timestamp')}")
    lines.append(f"- **Mode:** {report.get('mode')}")
    lines.append("")

    lines.append("## Hardware & Roofline Ceilings")
    lines.append(f"- **GPU:** {hw.get('gpu_name') or 'unknown'} | Peak VRAM BW: **{hw.get('gpu_peak_bw_gbs') or '?'} GB/s**")
    if nv:
        lines.append(
            f"- **NVIDIA:** driver `{nv.get('driver_version')}` | VRAM `{nv.get('vram_free_mib')}/{nv.get('vram_total_mib')} MiB free` | "
            f"PCIe `Gen{nv.get('pcie_gen_cur')}/{nv.get('pcie_gen_max')} x{nv.get('pcie_width_cur')}/{nv.get('pcie_width_max')}` | "
            f"Max Clocks `gr={nv.get('max_gr_clock_mhz')} MHz, mem={nv.get('max_mem_clock_mhz')} MHz` | Power Limit `{nv.get('power_limit_w')} W`"
        )
    vk = hw.get("vulkaninfo") or {}
    if vk and backend != "cuda":
        lines.append(f"- **Vulkan:** API `{vk.get('api_version')}` | Driver `{vk.get('driver_info')}`")
    lines.append(
        f"- **CPU / RAM:** {host.get('cpu_name') or 'unknown'} "
        f"({host.get('physical_cores') or '?'}C/{host.get('logical_threads') or '?'}T) | "
        f"RAM `{host.get('ram_total_gib') or '?'} GiB` ({host.get('dimm_count') or '?'} DIMMs @ {host.get('ram_speed_mts') or '?'} MT/s, "
        f"est peak BW **{hw.get('ram_peak_bw_gbs') or '~51.2 (fallback)'} GB/s**)"
    )
    if host.get("power_scheme"):
        lines.append(f"- **Windows Power Plan:** {host['power_scheme']}")
    srv = hw.get("llama_server") or {}
    if srv.get("version_lines"):
        lines.append(f"- **llama-server:** `{srv['version_lines'][0]}` (compiler: {srv.get('compiler') or 'unknown'})")
    lines.append("")

    if m:
        lines.append("## Model Physics (GGUF)")
        lines.append(
            f"- **Model:** `{Path(m['path']).name}` ({m.get('file_gib')} GiB, {m.get('shards')} shard(s), arch=`{m.get('architecture')}`)"
        )
        lines.append(
            f"- **Shape:** {m.get('layers')} layers ({m.get('attention_layers')} attn), emb={m.get('embedding_length')}, "
            f"heads={m.get('head_count')} (kv_avg={m.get('head_count_kv_avg')}, kdim={m.get('key_dim')}, vdim={m.get('val_dim')})"
            + (f", MoE={m.get('expert_used')}/{m.get('expert_count')} active" if m.get("is_moe") else ", dense")
            + (", hybrid/recurrent" if m.get("is_hybrid_recurrent") else "")
            + (", embedded MTP" if m.get("has_embedded_mtp") else "")
        )
        lines.append(
            f"- **Active weights/token:** **{m.get('active_weight_mib_per_token')} MiB** "
            f"({m.get('active_weight_gib_per_token')} GiB) | "
            f"Dense non-emb: {m.get('non_emb_dense_mib')} MiB, Routed experts total: {m.get('routed_experts_mib')} MiB"
        )
        top_q = ", ".join(f"{k}: {v} MiB" for k, v in list((m.get("quant_mib") or {}).items())[:6])
        lines.append(f"- **Quant mix:** {top_q}")
        lines.append("")

    lines.append("## A/B Decode Matrix")
    lines.append("| Variant | Layers GPU | GPU / CPU Weights (MiB) | KV / Comp (MiB) | Prose tok/s | Code tok/s | ITL p50/p99 (ms) | Roofline % | GPU Util / MemClk |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in report.get("variants") or []:
        if v.get("error"):
            lines.append(f"| `{v['name']}` | ERR | — | — | ERR | — | — | — | {str(v['error'])[:40]} |")
            continue
        rt = v.get("log_runtime") or {}
        pp = v.get("prose_probe") or {}
        cp = v.get("code_probe") or {}
        rf = v.get("roofline") or {}
        itl = pp.get("itl_ms") or {}
        gt = pp.get("gpu_telemetry") or {}
        layers_s = f"{rt.get('offloaded_layers')}/{rt.get('total_layers')}" if rt.get("total_layers") is not None else "?"
        w_s = f"{rt.get('gpu_model_mib', 0):.0f} / {rt.get('cpu_model_mib', 0):.0f}"
        kc_s = f"{rt.get('gpu_kv_mib', 0):.0f} / {rt.get('gpu_compute_mib', 0):.0f}"
        pt = f"{pp['decode_tok_s']:.2f}" if pp.get("decode_tok_s") else (pp.get("error") or "—")[:12]
        ct = f"{cp['decode_tok_s']:.2f}" if cp.get("decode_tok_s") else "—"
        itl_s = f"{itl.get('p50', '?')} / {itl.get('p99', '?')}" if itl else "—"
        rf_s = f"{rf.get('pct_of_split_roofline')}% ({rf.get('split_roofline_tok_s')})" if rf.get("split_roofline_tok_s") else "—"
        gu = (gt.get("gpu_util_pct") or {}).get("median")
        mc = (gt.get("mem_clock_mhz") or {}).get("median")
        g_s = f"{gu:.0f}% / {mc:.0f}MHz" if (gu is not None and mc is not None) else "—"
        lines.append(f"| `{v['name']}` | {layers_s} | {w_s} | {kc_s} | **{pt}** | {ct} | {itl_s} | {rf_s} | {g_s} |")
    lines.append("")

    if report.get("mode") == "inkling-expert-cache":
        lines.append("## Single-stream CUDA efficiency")
        lines.append("| Variant | Expert cache MiB | Peak VRAM MiB | Prose tok/s/GiB | Code tok/s/GiB |")
        lines.append("|---|---:|---:|---:|---:|")
        for v in report["variants"]:
            peak = v.get("peak_vram_mib")
            cache = (v.get("log_runtime") or {}).get("gpu_expert_cache_mib") or 0
            rates = [(v.get(key) or {}).get("server_decode_tok_s") for key in ("prose_probe", "code_probe")]
            scores = [f"{rate * 1024 / peak:.2f}" if peak and rate else "—" for rate in rates]
            lines.append(f"| `{v['name']}` | {cache:.1f} | {peak or '—'} | {scores[0]} | {scores[1]} |")
        lines.append("")

    first_ok = next((v for v in (report.get("variants") or []) if not v.get("error")), None)
    if first_ok:
        rt = first_ok.get("log_runtime") or {}
        if rt.get("vulkan_device_line"):
            lines.append(f"- **Vulkan Device Caps:** `{rt['vulkan_device_line']}`")
        if first_ok.get("build_info"):
            lines.append(f"- **Server build_info:** `{first_ok['build_info']}`")
        for v in report.get("variants") or []:
            sp = (v.get("log_runtime") or {}).get("spec_stats") or []
            if sp:
                lines.append(f"- **`{v['name']}` spec stats:** `{sp[-1]}`")
        lines.append("")

    sweep = report.get("depth_sweep") or []
    if sweep:
        lines.append(f"## Context-Depth Scaling (`{report.get('depth_sweep_variant')}`)")
        lines.append("| Prompt Tokens | Prefill tok/s | Decode tok/s | ITL p50 (ms) | ITL p99 (ms) |")
        lines.append("|---:|---:|---:|---:|---:|")
        for r in sweep:
            lines.append(
                f"| {r.get('actual_prompt_tokens') or r.get('target_prompt_tokens')} | "
                f"{r.get('prefill_tok_s') or '—'} | **{r.get('decode_tok_s') or 'ERR'}** | "
                f"{r.get('itl_p50_ms') or '—'} | {r.get('itl_p99_ms') or '—'} |"
            )
        lines.append("")

    lines.append("## Automated Root-Cause & Roofline Findings")
    for f in report.get("findings") or ["(no findings)"]:
        lines.append(f"- {f}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def _resolve_model_path(args_model: str | None, settings: dict[str, Any]) -> str | None:
    if args_model:
        # Managed servers run from the binary's directory, not the caller's working directory.
        return str(Path(args_model).resolve())
    for key in ("selected_model", "default_model"):
        cand = settings.get(key)
        if cand and Path(cand).exists():
            return str(cand)
    folder = settings.get("models_folder")
    if folder and Path(folder).is_dir():
        ggufs = sorted(
            p for p in Path(folder).rglob("*.gguf")
            if "mmproj" not in p.name.lower() and p.stat().st_size >= 2 * 1024 * 1024
        )
        if ggufs:
            return str(ggufs[0])
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LocalAI CUDA/Vulkan Decode Roofline & A/B Profiler")
    ap.add_argument("--server", help="Path to llama-server binary (Vulkan or CUDA; defaults to settings.json)")
    ap.add_argument("--model", help="Path to GGUF model (defaults to selected_model in settings.json)")
    ap.add_argument("--mmproj", help="Optional multimodal projector GGUF")
    ap.add_argument("--draft-model", help="Optional speculative draft GGUF (e.g. Nanbeige4.3-3B-DFlash2-Q8_0.gguf)")
    ap.add_argument("--ctx", type=int, help="Override context size (-c)")
    ap.add_argument("--tokens", type=int, default=128, help="Decode tokens per probe (default: 128)")
    ap.add_argument("--bench-port", type=int, default=DEFAULT_BENCH_PORT, help=f"Isolated port for A/B runs (default: {DEFAULT_BENCH_PORT})")
    ap.add_argument("--live-port", type=int, help="Port of already-running llama-server for --live-only")
    ap.add_argument("--live-only", action="store_true", help="Profile the currently running llama-server without restarting it")
    ap.add_argument("--quick", action="store_true", help="Run only the 5 core A/B variants (faster)")
    ap.add_argument("--full", action="store_true", help="Run extended A/B matrix including -fa off, --load-mode none, and MTP")
    ap.add_argument("--variants", help="Comma-separated subset of variant names to run")
    ap.add_argument("--inkling-residency", action="store_true", help="Check Inkling residency, optionally testing --draft-model DSpark for 2x decode")
    ap.add_argument("--inkling-expert-cache-mib", type=int, nargs="+", metavar="MIB",
                    help="Test CUDA expert cache budgets against static residency (e.g. 512 1280 2560)")
    ap.add_argument("--no-depth-sweep", action="store_true", help="Skip context-depth scaling sweep")
    ap.add_argument("--out-dir", help=f"Output directory for JSON/MD reports (default: {DATA_DIR})")
    args = ap.parse_args(argv)
    cache_sizes = args.inkling_expert_cache_mib
    if cache_sizes:
        if min(cache_sizes) <= 0:
            ap.error("--inkling-expert-cache-mib must be positive")
        args.inkling_residency = True
    if args.inkling_residency and (args.live_only or args.variants or args.quick or args.full):
        ap.error("--inkling-residency is a standalone A/B run")

    settings = load_localai_settings()
    passed = True
    if args.ctx:
        settings["context_size"] = args.ctx

    server_path = str(Path(args.server).resolve()) if args.server else settings.get("llama_server_path")
    backend = _infer_backend(server_path)
    if cache_sizes and backend != "cuda":
        ap.error("--inkling-expert-cache-mib requires a CUDA server")
    if server_path:
        settings["llama_server_path"] = server_path
    model_path = _resolve_model_path(args.model, settings)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[profiler] Collecting hardware and {backend.upper()} binary inventory...", flush=True)
    child_env = _build_child_env(server_path) if server_path and Path(server_path).exists() else None
    hw = collect_hardware_inventory(server_path, env=child_env)

    ui_llama_port = int(args.live_port or settings.get("llama_port") or 8081)
    live_up = _is_port_open(ui_llama_port)

    if args.live_only:
        if not live_up:
            print(f"[profiler] ERROR: No llama-server listening on 127.0.0.1:{ui_llama_port}", file=sys.stderr)
            return 2
        _, props = http_get_json(ui_llama_port, "/props", timeout=4.0)
        if not model_path and isinstance(props, dict) and props.get("model_path"):
            model_path = str(props["model_path"])
        model_info = inspect_gguf_model(model_path) if (model_path and Path(model_path).exists()) else {}
        server_log_path = DATA_DIR / "server.log"
        last_block = ""
        if server_log_path.exists():
            txt = server_log_path.read_text(encoding="utf-8", errors="replace")
            blocks = txt.split("==== start ")
            last_block = blocks[-1] if blocks else txt
        log_rt = parse_llama_server_log(last_block)
        print(f"[profiler] Probing live server on :{ui_llama_port}...", flush=True)
        prose = run_decode_probe(ui_llama_port, PROSE_PROMPT, max_tokens=args.tokens, cache_prompt=False)
        code = run_decode_probe(ui_llama_port, CODE_EDIT_PROMPT, max_tokens=args.tokens, cache_prompt=False)
        metrics = http_get_metrics(ui_llama_port)
        ctk, ctv = _split_kv_type(settings.get("kv_cache_type"))
        rf = compute_roofline(
            model_info, log_rt, hw,
            ctx_pos=int(prose.get("prompt_n") or 128) + int(prose.get("predicted_n") or 0),
            ctk=ctk, ctv=ctv, measured_tok_s=prose.get("decode_tok_s"),
            gpu_telemetry=prose.get("gpu_telemetry"),
            is_live_only=True,
        ) if model_info else {}
        report: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": "live-only",
            "hardware": hw,
            "model": model_info,
            "variants": [{
                "name": "live_server",
                "description": f"Running llama-server on :{ui_llama_port}",
                "ctk": ctk,
                "ctv": ctv,
                "build_info": props.get("build_info") if isinstance(props, dict) else None,
                "metrics": metrics or None,
                "log_runtime": log_rt,
                "prose_probe": prose,
                "code_probe": code,
                "roofline": rf,
            }],
            "depth_sweep": [],
        }
        report["findings"] = analyze_bottlenecks(report)
    else:
        if live_up:
            print(
                f"[profiler] WARNING: A server is already listening on :{ui_llama_port} and may be occupying VRAM! "
                "Stop the UI/existing llama-server before A/B profiling for accurate VRAM fit numbers.",
                flush=True,
            )
        if not server_path or not Path(server_path).exists():
            print(f"[profiler] ERROR: llama-server not found at: {server_path}", file=sys.stderr)
            return 2
        if not model_path or not Path(model_path).exists():
            print("[profiler] ERROR: GGUF model not found. Pass --model <path.gguf> or select a model in settings.json.", file=sys.stderr)
            return 2

        print(f"[profiler] Inspecting GGUF tensor layout: {model_path}", flush=True)
        model_info = inspect_gguf_model(model_path)
        bench_port = _find_free_port(args.bench_port)
        mode = "full" if args.full else ("quick" if args.quick else "standard")
        free_vram_mib = (hw.get("nvidia_smi") or {}).get("vram_free_mib")
        if args.inkling_residency:
            mode = "inkling-expert-cache" if cache_sizes else "inkling-residency"
            settings.update(inkling_decode_residency=False, inkling_expert_cache_mib=0)
            if args.draft_model or cache_sizes:
                settings.update(draft_model=None, spec_decode="none")
        base_args = build_base_args(settings, model_path, bench_port, mmproj_path=args.mmproj, free_vram_mib=free_vram_mib)
        if args.inkling_residency:
            candidate = build_base_args({**settings, "inkling_decode_residency": True}, model_path, bench_port,
                                        mmproj_path=args.mmproj, free_vram_mib=free_vram_mib)
            if "-ot" not in base_args or "-ot" not in candidate or "--no-op-offload" not in candidate or candidate == base_args:
                ap.error("No distinct Inkling placement. Check Node, free VRAM, CUDA/Vulkan server path, F16 KV, auto offload and overrides.")
            variants = build_variant_matrix(base_args, model_info, backend=backend, only_names=["current_defaults"])
            if backend == "cuda":
                # Match LocalAI's Pascal defaults for all Inkling launches, not only the candidate.
                env = variants[0]["env"]
                env["GGML_CUDA_ALLOW_PASCAL_GRAPHS"] = os.environ.get("GGML_CUDA_ALLOW_PASCAL_GRAPHS", "1")
                if os.name == "nt":
                    env["GGML_CUDA_WDDM_SPIN_US"] = os.environ.get("GGML_CUDA_WDDM_SPIN_US", "2000")
            variants.append({**variants[0], "name": "inkling_residency", "args": candidate,
                             "description": "CPU embedding lookup + projection packing"})
            block_settings = {**settings, "inkling_decode_residency": True}
            draft = None
            if args.draft_model:
                draft = Path(args.draft_model).resolve()
                if not draft.is_file() or "dspark" not in draft.name.lower():
                    ap.error("Expected an Inkling DSpark GGUF for --draft-model")
                block_settings.update(draft_model=str(draft), spec_decode="draft-dspark", spec_ctx_reserve=0)
            for size in dict.fromkeys(cache_sizes or ([0] if draft else [])):
                block_settings["inkling_expert_cache_mib"] = size
                try:
                    block = build_base_args(block_settings, model_path, bench_port, free_vram_mib=free_vram_mib)
                except ValueError as exc:
                    ap.error(str(exc))
                if size and ("--moe-cache-mib" not in block or "-ot" not in block or "--no-op-offload" not in block
                             or block[block.index("--moe-cache-mib") + 1] != str(size)):
                    ap.error("No compatible Inkling cache plan. Check available VRAM, requested size and overrides.")
                if draft and ("-md" not in block or block[block.index("-md") + 1] != str(draft)
                        or "draft-dspark" not in block or "-ot" not in block or "--no-op-offload" not in block
                        or "--spec-type" in candidate):
                    ap.error("No paired DSpark residency plan; check draft name, VRAM and explicit spec overrides.")
                name = f"inkling_cache_{size}" if size else "inkling_dspark"
                variants.append({**variants[0], "name": name, "args": block,
                                 "description": f"{size} MiB CUDA expert cache" if size else "Three-token DSpark blocks"})
        else:
            q8_settings = {**settings, "kv_cache_type": "q8_0"}
            q8_base_args = build_base_args(q8_settings, model_path, bench_port, mmproj_path=args.mmproj, free_vram_mib=free_vram_mib)
            variants = build_variant_matrix(
                base_args,
                model_info,
                mode=mode,
                only_names=args.variants.split(",") if args.variants else None,
                q8_base_args=q8_base_args,
                backend=backend,
                draft_model=args.draft_model or settings.get("draft_model"),
            )

        results: list[dict[str, Any]] = []
        for idx, var in enumerate(variants, 1):
            print(f"[profiler] ({idx}/{len(variants)}) Running variant `{var['name']}` — {var['description']}...", flush=True)
            idle = _query_nvidia_smi_static() if cache_sizes else None
            res = run_managed_variant(
                server_path,
                var,
                bench_port,
                max_tokens=args.tokens,
            )
            if cache_sizes:
                res["idle_vram_mib"] = (idle or {}).get("vram_used_mib")
                res["peak_vram_mib"] = inkling_peak_mib(res, res["idle_vram_mib"])
            if not res.get("error"):
                pp = res.get("prose_probe") or {}
                # Static layer splits cannot predict the cache's hit rate or PCIe traffic.
                res["roofline"] = None if "--moe-cache-mib" in var["args"] else compute_roofline(
                    model_info,
                    res.get("log_runtime") or {},
                    hw,
                    ctx_pos=int(pp.get("prompt_n") or 128) + int(pp.get("predicted_n") or 0),
                    ctk=res["ctk"],
                    ctv=res["ctv"],
                    measured_tok_s=pp.get("decode_tok_s"),
                    gpu_telemetry=pp.get("gpu_telemetry"),
                )
                print(
                    f"           -> prose={pp.get('decode_tok_s')} tok/s, "
                    f"code={(res.get('code_probe') or {}).get('decode_tok_s')} tok/s, "
                    f"layers={(res.get('log_runtime') or {}).get('offloaded_layers')}/{(res.get('log_runtime') or {}).get('total_layers')}, "
                    f"GPU={(res.get('log_runtime') or {}).get('gpu_model_mib')} MiB, "
                    f"CPU={(res.get('log_runtime') or {}).get('cpu_model_mib')} MiB",
                    flush=True,
                )
            else:
                print(f"           -> ERROR: {res['error']}", flush=True)
            results.append(res)

        depth_sweep: list[dict[str, Any]] = []
        sweep_variant_name: str | None = None
        if not args.inkling_residency and not args.no_depth_sweep:
            ok_results = [r for r in results if not r.get("error") and (r.get("prose_probe") or {}).get("decode_tok_s")]
            if ok_results:
                best_res = max(ok_results, key=lambda r: (r.get("prose_probe") or {}).get("decode_tok_s") or 0.0)
                best_var = next((v for v in variants if v["name"] == best_res["name"]), None)
                if best_var is not None:
                    sweep_variant_name = best_var["name"]
                    ctx_lim = int(best_res.get("n_ctx_actual") or settings.get("context_size") or 8192)
                    print(f"[profiler] Running context-depth scaling sweep on winning variant `{sweep_variant_name}` (n_ctx={ctx_lim})...", flush=True)
                    depth_sweep = run_depth_sweep(server_path, best_var, bench_port, ctx_lim, max_tokens=min(96, args.tokens))

        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "settings_used": {
                "context_size": settings.get("context_size"),
                "threads": settings.get("threads"),
                "vulkan_device": settings.get("vulkan_device"),
                "gpu_layers": settings.get("gpu_layers"),
                "flash_attn": settings.get("flash_attn"),
                "kv_cache_type": settings.get("kv_cache_type"),
                "ubatch_size": settings.get("ubatch_size"),
                "spec_decode": settings.get("spec_decode"),
            },
            "hardware": hw,
            "model": model_info,
            "variants": results,
            "depth_sweep_variant": sweep_variant_name,
            "depth_sweep": depth_sweep,
        }
        if cache_sizes:
            report["findings"], passed = rank_inkling_caches(results)
        elif args.inkling_residency:
            residency_failures = check_inkling_residency(results[0], results[-1], results[1] if args.draft_model else None)
            if any((r.get("log_runtime") or {}).get("backend") != backend for r in results):
                residency_failures.append(f"Not all runs confirmed {backend.upper()} model buffers.")
            passed = not residency_failures
            success = ("DSpark matched both greedy probes and reached at least 2x decode vs both baselines."
                       if args.draft_model else "Both greedy probes matched exactly, decoded faster and used more GPU model memory.")
            report["findings"] = ["REJECT: " + message for message in residency_failures] or [success]
        else:
            report["findings"] = analyze_bottlenecks(report)

    report["backend"] = backend
    md = render_markdown_report(report)
    json_path = out_dir / "vulkan_decode_profile.json"
    md_path = out_dir / "vulkan_decode_profile.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")

    print("\n" + md, flush=True)
    print(f"[profiler] Saved JSON: {json_path}", flush=True)
    print(f"[profiler] Saved Markdown: {md_path}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
