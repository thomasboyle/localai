"""Verification tests for Sync-Lattice ME-KV (scripts/nvenc_mekv_sim.py & kernels/nvenc_mekv.cuh)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import nvenc_mekv_sim as mekv  # noqa: E402


def test_sync_lattice_mathematical_bounds() -> None:
    res = mekv.verify_sync_lattice()
    assert res.coarse_4x4_means_all_equal is True
    assert res.coarse_4x4_mean == 127.5
    # Exhaustive adversarial bound across all 255 integer shifts mod 16
    assert res.adversarial_min_int_sad >= 14500
    # Exhaustive H.264 6-tap quarter-pel sync penalty across all 4,095 shifts
    assert res.min_h264_local_qpel_sad >= 5000
    assert res.min_h264_global_qpel_sad >= 5000


def test_cuda_header_sync_lattice_matches_python() -> None:
    cuh_text = (ROOT / "kernels" / "nvenc_mekv.cuh").read_text(encoding="utf-8")
    for sym in ("kSyncLatticeHost", "d_sync_lattice"):
        m = re.search(rf"{sym}\[8\]\[16\]\s*=\s*\{{(.*?)\}};", cuh_text, re.DOTALL)
        assert m is not None, f"Could not find {sym} in kernels/nvenc_mekv.cuh"
        vals = [int(x) for x in re.findall(r"\b(?:0|255)\b", m.group(1))]
        assert len(vals) == 128
        arr = np.array(vals, dtype=np.uint8).reshape(8, 16)
        assert np.array_equal(arr, mekv.SYNC_LATTICE_8X16), f"{sym} diverged from SYNC_LATTICE_8X16"


def test_exact_log_count_attention_equivalence() -> None:
    rng = np.random.default_rng(1234)
    head_dim = 128
    # 32 unique KV slots replicated 1..6 times each
    n_uniq = 32
    K_u = rng.standard_normal((n_uniq, head_dim)).astype(np.float32)
    V_u = rng.standard_normal((n_uniq, head_dim)).astype(np.float32)
    counts = rng.integers(1, 7, size=n_uniq)
    K_full = np.repeat(K_u, counts, axis=0)
    V_full = np.repeat(V_u, counts, axis=0)
    Q = rng.standard_normal((16, head_dim)).astype(np.float32)
    inv_d = 1.0 / np.sqrt(float(head_dim))

    lf = (Q @ K_full.T) * inv_d
    lf -= lf.max(axis=1, keepdims=True)
    pf = np.exp(lf)
    pf /= pf.sum(axis=1, keepdims=True)
    out_full = pf @ V_full

    lc = (Q @ K_u.T) * inv_d + np.log(counts.astype(np.float32))[None, :]
    lc -= lc.max(axis=1, keepdims=True)
    pc = np.exp(lc)
    pc /= pc.sum(axis=1, keepdims=True)
    out_comp = pc @ V_u

    assert float(np.max(np.abs(out_full - out_comp))) < 1e-5


def test_hierarchical_me_alignment_and_recall() -> None:
    for mode in ("rope_outliers", "isotropic_worst_case"):
        r = mekv.run_me_recall_benchmark(mode=mode, n_ref=256, n_new=64, coarse_fanout=4)
        assert r.alignment_lock_rate >= 0.98
        assert r.duplicate_recall >= 0.95
        assert r.false_positives_after_guard == 0


def test_e2e_streaming_kv_compaction_and_guard() -> None:
    sem = mekv.run_kv_compaction_e2e(seq_len=1024, head_profile="semantic_lowfreq")
    assert sem.nvenc_aligned_rate >= 0.98
    assert sem.compaction_ratio >= 2.0
    assert sem.oracle_capture_efficiency >= 0.85
    assert sem.merges_rejected_by_kv_guard > 0
    assert sem.attn_min_cosine >= 0.9999
    assert sem.attn_mean_rel_l2 <= 0.005

    pos = mekv.run_kv_compaction_e2e(seq_len=1024, head_profile="positional_uniform")
    assert pos.nvenc_aligned_rate >= 0.98
    assert pos.attn_min_cosine >= 0.9999
    assert pos.attn_mean_rel_l2 <= 0.002
