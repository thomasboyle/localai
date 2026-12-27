"""Verification tests for GP104 Non-Speculative Looped-Model Accelerator Simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gp104_loop_accel_sim as sim  # noqa: E402


def test_gp104_calibration_gate_within_5pct() -> None:
    points, passed = sim.run_calibration_gate()
    assert len(points) == 9
    assert passed is True
    for pt in points:
        assert abs(pt.rel_error_pct) <= 5.0, f"{pt.name} calibration error {pt.rel_error_pct}%"


def test_roofline_impossibility_and_10x_non_speculative_targets() -> None:
    hw = sim.GP104HardwareSpec()
    by_name = {c.name: c for c in sim.build_architecture_catalog()}

    # Stock unmodified Inkling 2 Mini cannot reach 10x (~110 tok/s) even with infinite VRAM
    inf_vram = sim.simulate_architecture(by_name["Roofline_InfVRAM_Unmodified"], ctx=128, hw=hw)
    assert inf_vram.tok_s_live < 60.0

    # Zero-retrain 3-bus split remains DDR4-walled below 10x
    t1a = sim.simulate_architecture(by_name["Track1A_ZeroRetrain_3Bus"], ctx=128, hw=hw)
    assert t1a.tok_s_live < 95.0

    # Track 1B Post-Training Aligned 2-Sided Tucker fits in 8 GiB VRAM and clears 10x even at fixed K=3
    t1b_fixed_128 = sim.simulate_architecture(by_name["Track1B_Tucker_FixedK3"], ctx=128, hw=hw)
    t1b_fixed_8k = sim.simulate_architecture(by_name["Track1B_Tucker_FixedK3"], ctx=8192, hw=hw)
    assert t1b_fixed_8k.fits_gp104_vram is True
    assert t1b_fixed_8k.vram_margin_mib >= 400.0
    assert t1b_fixed_128.tok_s_live >= 110.1
    assert t1b_fixed_8k.tok_s_live >= 110.1

    # Track 2 Upgraded Inkling-BNL clears >=13x-30x at both live (285.1 GB/s) and nominal (256.3 GB/s) clocks
    for name in ("Track2_BNL_ZeroSkip_K3", "Track2_BNL_MaxQual_r192", "Track2_BNL_MicroLoop_Full"):
        r128 = sim.simulate_architecture(by_name[name], ctx=128, hw=hw)
        r8k = sim.simulate_architecture(by_name[name], ctx=8192, hw=hw)
        r32k = sim.simulate_architecture(by_name[name], ctx=32768, hw=hw)
        assert r8k.fits_gp104_vram is True
        assert r8k.vram_margin_mib >= 400.0
        assert r128.cpu_active_mib == 0.0
        assert r128.tok_s_nom >= 115.6
        assert r8k.tok_s_nom >= 115.6
        assert r32k.tok_s_live >= 115.6
        assert r8k.nvenc_duty_pct <= 5.0


def test_vram_overflow_automatically_penalizes_to_ddr4() -> None:
    hw = sim.GP104HardwareSpec()
    base = next(c for c in sim.build_architecture_catalog() if c.name == "Track2_BNL_ZeroSkip_K3")
    oversized = sim.ArchConfig(**{**base.__dict__, "experts_vram_mib": 9000.0})
    r_fit = sim.simulate_architecture(base, ctx=1024, hw=hw)
    r_spill = sim.simulate_architecture(oversized, ctx=1024, hw=hw)
    assert r_spill.fits_gp104_vram is False
    assert r_spill.cpu_active_mib > 0.0
    assert r_spill.tok_s_live < r_fit.tok_s_live * 0.5


def test_pascal_sm61_kernel_audit_passes() -> None:
    rows, passed = sim.audit_gp104_kernels()
    assert len(rows) == 6
    assert passed is True
    for r in rows:
        assert r.fp16_ops == 0
        assert r.regs_per_thread <= 56
        assert r.smem_per_cta_kib <= 48.0
        assert r.occupancy_pct >= 50.0
        assert r.sector_eff == 1.0


def test_numerical_fidelity_verifiers() -> None:
    # 1. MoE factorization: Shared-Subspace Tucker beats naive per-expert SVD; Native SB-Delta >= 0.999
    moe = {r.mode: r for r in sim.verify_moe_factorization_fidelity()}
    assert moe["Track1B_SharedSubspace_Tucker_SparseFP8"].mean_cosine > moe["Track1_Naive_PerExpert_SVD_r1/8"].mean_cosine
    assert moe["Track1B_SharedSubspace_Tucker_SparseFP8"].passed is True
    assert moe["Track2_Native_SB_Delta_MoE_Q6Base_Q4Delta"].passed is True
    assert moe["Track2_Native_SB_Delta_MoE_Q6Base_Q4Delta"].mean_cosine >= 0.999

    # 2. Stabilized Channelwise Aitken Delta^2 in 2 loops beats 3-loop Picard by >= 2x
    ait = sim.verify_aitken_convergence()
    assert ait.passed is True
    assert ait.aitken_vs_picard3_ratio >= 2.0

    # 3. Provably Exact 2-Stage SVD-INT8 LM-Head Shortlist
    head = sim.verify_exact_svd_lm_head_shortlist()
    assert head.passed is True
    assert head.top1_agreement == 100.0
    assert head.top5_agreement == 100.0
    assert head.max_winner_logit_err < 1e-5
    assert head.bandwidth_reduction_x >= 5.0

    # 4. End-to-end Looped MoE Transformer (ZeroSkip & Balanced Composite Gate + Shared MLA > S4 Masking)
    e2e = {r.variant: r for r in sim.verify_end_to_end_looped_moe_transformer()}
    z = e2e["Track2_ZeroSkip_SBDelta_MLA_Q8KV"]
    b = e2e["Track2_Balanced_CompositeGate_SharedMLA"]
    s4 = e2e["Contrast_S4_NaiveZeroMask_Reject"]
    assert z.passed is True and z.mean_logit_cosine >= 0.999
    assert b.passed is True and 1.2 <= b.k_eff <= 2.3 and b.mean_kl_nats <= 0.01
    assert b.mean_kl_nats < s4.mean_kl_nats


def test_cauchy_schwarz_shortlist_adversarial_fallback_is_exact() -> None:
    """Adversarial orthogonal-residual input forces fallback verification and still preserves 100% exact top-1."""
    rng = np.random.default_rng(7)
    V, d, r, M = 512, 64, 8, 16
    W = rng.standard_normal((V, d)).astype(np.float32)
    u, sv, vt = np.linalg.svd(W, full_matrices=False)
    V_b = vt[:r, :].T
    U_p = u[:, :r] * sv[:r]
    rho = np.linalg.norm(W - U_p @ V_b.T, axis=1)

    # Deliberately pick h purely in the orthogonal complement of V_b so Stage-1 approx is zero!
    raw = rng.standard_normal(d).astype(np.float32)
    h = raw - V_b @ (V_b.T @ raw)
    exact = W @ h
    z = V_b.T @ h
    approx = U_p @ z
    ub = approx + rho * float(np.linalg.norm(h - V_b @ z))
    cand = np.argpartition(approx, -M)[-M:]
    exact_cand = W[cand] @ h
    best_top1 = float(np.max(exact_cand))
    mask = np.zeros(V, dtype=bool)
    mask[cand] = True
    extra = np.where((~mask) & (ub >= best_top1 - 1e-6))[0]
    assert len(extra) > 0, "Expected adversarial orthogonal input to trigger certificate fallback"
    all_idx = np.concatenate([cand, extra])
    all_scores = np.concatenate([exact_cand, W[extra] @ h])
    assert int(all_idx[np.argmax(all_scores)]) == int(np.argmax(exact))
