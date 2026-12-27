"""Verification tests for Inkling-BNL (Track2_BNL_MicroLoop_Full) implementation."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import inkling_bnl_model as bnl  # noqa: E402


def test_tile_soa32_q4_0_and_q8_0_pack_unpack_and_dp4a_gemv() -> None:
    rng = np.random.default_rng(7)
    W = (rng.standard_normal((96, 128)) * 0.08).astype(np.float32)
    x = rng.standard_normal(128).astype(np.float32)

    blob_q4 = bnl.pack_tile_soa32_q4_0(W)
    assert len(blob_q4) == (96 // 32) * (128 // 32) * bnl.SOA32_Q4_0_TILE_BYTES
    assert len(blob_q4) % 32 == 0  # Exact GP104 32-byte GDDR5 sector alignment
    W_q4 = bnl.unpack_tile_soa32_q4_0(blob_q4, 96, 128)
    y_ref = W @ x
    y_dp4a = bnl.dp4a_soa32_q4_0_gemv(blob_q4, 96, 128, x)
    y_deq = W_q4 @ x
    cos_ref = float(np.dot(y_ref, y_dp4a) / (np.linalg.norm(y_ref) * np.linalg.norm(y_dp4a)))
    cos_deq = float(np.dot(y_deq, y_dp4a) / (np.linalg.norm(y_deq) * np.linalg.norm(y_dp4a)))
    assert cos_ref >= 0.992
    assert cos_deq >= 0.9995  # Integer dp4a identity matches dequantized float dot

    blob_q8 = bnl.pack_tile_soa32_q8_0(W)
    assert len(blob_q8) == (96 // 32) * (128 // 32) * bnl.SOA32_Q8_0_TILE_BYTES
    assert len(blob_q8) % 32 == 0
    W_q8 = bnl.unpack_tile_soa32_q8_0(blob_q8, 96, 128)
    assert float(np.max(np.abs(W - W_q8))) < 0.004


def test_mla_kv_cell_284_pack_unpack_fidelity() -> None:
    rng = np.random.default_rng(19)
    c_kv = (rng.standard_normal(384) * 0.5).astype(np.float32)
    k_r = (rng.standard_normal(64) * 0.5).astype(np.float32)
    blob = bnl.pack_mla_kv_cell_284(c_kv, k_r)
    assert len(blob) == 284
    c_dec, r_dec = bnl.unpack_mla_kv_cell_284(blob)
    cos_c = float(np.dot(c_kv, c_dec) / (np.linalg.norm(c_kv) * np.linalg.norm(c_dec)))
    cos_r = float(np.dot(k_r, r_dec) / (np.linalg.norm(k_r) * np.linalg.norm(r_dec)))
    assert cos_c >= 0.992
    assert cos_r >= 0.9999


def test_cuda_header_constants_and_sm61_safety_rules() -> None:
    cuh = (ROOT / "kernels" / "inkling_bnl_microloop.cuh").read_text(encoding="utf-8")
    expected_consts = {
        "GP104_SM_COUNT": 19,
        "PERSISTENT_BLOCKS": 38,
        "PERSISTENT_THREADS": 512,
        "D_MODEL": 2304,
        "D_FF_EXP": 1152,
        "MOE_DELTA_RANK": 128,
        "MICRO_LOOP_STEPS": 3,
        "MICRO_FFN_DIM": 320,
        "MLA_KV_LATENT_DIM": 384,
        "MLA_ROPE_DIM": 64,
        "MLA_CELL_BYTES": 284,
        "SOA32_Q4_0_TILE_BYTES": 576,
        "SOA32_Q8_0_TILE_BYTES": 1088,
    }
    for name, val in expected_consts.items():
        m = re.search(rf"static constexpr int {name}\s*=\s*(\d+);", cuh)
        assert m is not None and int(m.group(1)) == val, f"{name} mismatch in inkling_bnl_microloop.cuh"

    # Pascal sm_61 safety: ZERO 1/64-rate FP16 math intrinsics anywhere in the kernel header
    for forbidden in ("__hfma2", "__hmul2", "__hadd2", "__hfma(", "__hmul(", "__hadd("):
        assert forbidden not in cuh, f"Forbidden sm_61 FP16 arithmetic intrinsic {forbidden} found"
    assert "dp4a.s32.s32" in cuh
    assert "ld.global.cs." in cuh
    assert "ld.global.ca." in cuh


def test_production_budget_fits_gp104_with_headroom() -> None:
    b = bnl.compute_production_budget()
    assert 2400.0 <= b["total_vram_8k_mib"] <= 2700.0
    assert b["micro_cell_l2_mib"] <= 1.85  # Strictly fits in GP104's 2.0 MiB L2!
    assert b["wddm_margin_vs_6756_mib"] >= 4000.0


def test_scaled_end_to_end_bnl_forward_parity() -> None:
    res = bnl.run_scaled_parity_check(seed=104)
    z = res["zero_skip_soa32"]
    f = res["full_bnl_adaptive"]
    assert z["cosine"] >= 0.999
    assert z["kl_nats"] <= 0.002
    assert z["top1_pct"] == 100.0
    assert z["shortlist_exact_pct"] == 100.0

    assert f["cosine"] >= 0.999
    assert f["kl_nats"] <= 0.005
    assert f["top1_pct"] == 100.0
    assert f["shortlist_exact_pct"] == 100.0


def test_gguf_v3_export_roundtrip_with_node_interface(tmp_path: Path) -> None:
    gguf_path = bnl.export_inkling_bnl_gguf(tmp_path / "Inkling-2-Mini-BNL-MicroLoop.gguf")
    assert gguf_path.is_file()

    node_script = (
        "const { readGgufMeta, isInklingBnl, estimateKvMib, planInklingBnlLaunch } = require('./interface/server/ggufMeta');"
        "const { buildArgs, buildChildEnv } = require('./interface/server/llama');"
        "const { DEFAULTS } = require('./interface/server/settings');"
        "const p = process.argv[1];"
        "const meta = readGgufMeta(p);"
        "const kv8k = estimateKvMib(meta, 8192, 'q8_0', 'q4_0');"
        "const plan = planInklingBnlLaunch(meta, { freeVramMib: 6756, ctx: 8192, ctk: 'q8_0', ctv: 'q4_0' });"
        "const args = buildArgs({ ...DEFAULTS, llama_server_path: 'build-cuda-gp104/llama-server.exe' }, p, null, { meta, freeVramMib: 6756 });"
        "const env = buildChildEnv({}, 'build-cuda-gp104', { backend: 'cuda', inklingBnl: { enabled: true, adaptiveGate: true, nucleusP: 0.96 } });"
        "console.log(JSON.stringify({ arch: meta.architecture, isBnl: isInklingBnl(meta), layers: meta.layers, microLoop: meta.microLoopCount, deltaRank: meta.moeDeltaRank, kvLora: meta.kvLoraRank, kv8k, plan, args, env }));"
    )
    proc = subprocess.run(
        ["node", "-e", node_script, str(gguf_path)],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["arch"] == "inkling2_bnl"
    assert out["isBnl"] is True
    assert out["layers"] == 16
    assert out["microLoop"] == 3
    assert out["deltaRank"] == 128
    assert out["kvLora"] == 384
    assert 20 <= out["kv8k"] <= 35  # ~27 MiB Cross-Loop Shared MLA @ 8K ctx (vs 471 MiB baseline!)
    assert out["plan"] is not None
    assert out["plan"]["projectedGpuMib"] <= 2900
    assert out["plan"]["offloadEmbeddingToCpu"] is True
    assert "-ngl" in out["args"] and out["args"][out["args"].index("-ngl") + 1] == "999"
    assert "-fit" in out["args"] and out["args"][out["args"].index("-fit") + 1] == "off"
    assert "--spec-type" not in out["args"]  # Non-speculative!
    assert out["env"]["GGML_CUDA_BNL_MICROLOOP"] == "1"
    assert out["env"]["GGML_CUDA_BNL_SOA32"] == "1"
    assert out["env"]["GGML_CUDA_BNL_SVD_HEAD"] == "1"
    assert out["env"]["GGML_CUDA_BNL_AITKEN_GATE"] == "1"
    assert out["env"]["GGML_CUDA_BNL_NUCLEUS_P"] == "0.96"
