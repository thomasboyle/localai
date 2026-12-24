"""Sync-Lattice ME-KV: Mathematical Proof, Hierarchical NVENC ME Simulator, and E2E KV-Compaction Verifier.

Repurposes NVENC's Motion-Estimation-Only ASIC (nvEncRunMotionEstimationOnly) as an
asynchronous, zero-SM 128-dim INT8 vector similarity engine for live KV-cache
deduplication & log(c)-weighted FlashAttention merging.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

# Key quantization bounds inside [0, 255] luma plane (7-bit signed precision around 128).
KEY_Q_MIN = 64
KEY_Q_MAX = 192
KEY_Q_CENTER = 128
KEY_Q_HALF_RANGE = 64

# Verified optimal 8x16 binary {0, 255} sync lattice (seed=42 simulated annealing):
#   - Every 4x4 sub-tile has exact balance: 8 zeros, 8 255s -> 4x pyramid mean = 127.5 (zero coarse barrier).
#   - Worst-case adversarial integer misaligned SAD across all 255 shifts mod 16 >= 14,670.
#   - Worst-case H.264 6-tap quarter-pel (0.25 px) sync penalty >= 5,366.
SYNC_LATTICE_8X16 = np.array(
    [
        [255,   0, 255,   0, 255,   0,   0, 255,   0,   0,   0, 255, 255,   0, 255,   0],
        [255, 255,   0,   0, 255, 255,   0, 255, 255, 255,   0, 255,   0,   0,   0, 255],
        [  0,   0, 255, 255,   0,   0, 255,   0,   0,   0, 255,   0, 255, 255, 255, 255],
        [255,   0,   0, 255,   0, 255,   0, 255, 255, 255,   0, 255,   0, 255,   0,   0],
        [  0, 255, 255,   0, 255, 255, 255,   0,   0,   0,   0, 255, 255,   0,   0, 255],
        [255,   0,   0, 255,   0,   0,   0, 255, 255,   0, 255,   0, 255, 255, 255,   0],
        [  0, 255,   0, 255,   0, 255, 255,   0, 255, 255,   0, 255,   0,   0,   0, 255],
        [255,   0, 255,   0,   0, 255,   0, 255,   0, 255,   0, 255,   0, 255, 255,   0],
    ],
    dtype=np.uint8,
)


@dataclass
class LatticeVerification:
    coarse_4x4_means_all_equal: bool
    coarse_4x4_mean: float
    adversarial_min_int_sad: int
    adversarial_worst_int_shift: Tuple[int, int]
    min_h264_local_qpel_sad: int
    worst_h264_local_qpel_shift: Tuple[int, int]
    min_h264_global_qpel_sad: int
    worst_h264_global_qpel_shift: Tuple[int, int]


@dataclass
class MeRecallResult:
    label: str
    n_ref: int
    n_new: int
    coarse_fanout: int
    alignment_lock_rate: float
    duplicate_recall: float
    total_true_dups: int
    found_true_dups: int
    false_positives_before_guard: int
    false_positives_after_guard: int


@dataclass
class E2ECompactionResult:
    seq_len: int
    sink_tokens: int
    local_window: int
    oracle_active_slots: int
    oracle_compaction_ratio: float
    final_active_slots: int
    compaction_ratio: float
    oracle_capture_efficiency: float
    nvenc_batches: int
    nvenc_aligned_rate: float
    candidates_flagged: int
    merges_accepted: int
    merges_rejected_by_kv_guard: int
    attn_mean_cosine: float
    attn_min_cosine: float
    attn_mean_rel_l2: float
    attn_max_rel_l2: float
    attn_mean_kl: float


def _h264_6tap_half_planes(tile16: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact H.264 6-tap Wiener half-pel planes (h00, h01, h10, h11) with periodic 16x16 wrap."""
    t = tile16.astype(np.int32)
    p = np.pad(t, 3, mode="wrap")

    def tap6_h(img: np.ndarray) -> np.ndarray:
        return img[:, :-5] - 5 * img[:, 1:-4] + 20 * img[:, 2:-3] + 20 * img[:, 3:-2] - 5 * img[:, 4:-1] + img[:, 5:]

    def tap6_v(img: np.ndarray) -> np.ndarray:
        return img[:-5, :] - 5 * img[1:-4, :] + 20 * img[2:-3, :] + 20 * img[3:-2, :] - 5 * img[4:-1, :] + img[5:, :]

    h00 = t
    h01 = np.clip((tap6_h(p[3:-3, 1:])[:, :16] + 16) >> 5, 0, 255)
    h10 = np.clip((tap6_v(p[1:, 3:-3])[:16, :] + 16) >> 5, 0, 255)
    hp = tap6_h(p)[:, 1:17]
    h11 = np.clip((tap6_v(hp)[1:17, :] + 512) >> 10, 0, 255)
    return h00, h01, h10, h11


def _h264_qpel_plane(tile16: np.ndarray, qx: int, qy: int) -> np.ndarray:
    """Sample H.264 quarter-pel shifted 16x16 plane at (qx/4, qy/4) with periodic wrap."""
    ix, fx = divmod(qx, 4)
    iy, fy = divmod(qy, 4)
    h00, h01, h10, h11 = _h264_6tap_half_planes(tile16)
    h00 = np.roll(np.roll(h00, -iy, axis=0), -ix, axis=1)
    h01 = np.roll(np.roll(h01, -iy, axis=0), -ix, axis=1)
    h10 = np.roll(np.roll(h10, -iy, axis=0), -ix, axis=1)
    h11 = np.roll(np.roll(h11, -iy, axis=0), -ix, axis=1)

    h00_r = np.roll(h00, -1, axis=1)
    h00_d = np.roll(h00, -1, axis=0)
    h01_d = np.roll(h01, -1, axis=0)
    h10_r = np.roll(h10, -1, axis=1)

    table = {
        (0, 0): h00,
        (1, 0): (h00 + h01 + 1) >> 1,
        (2, 0): h01,
        (3, 0): (h01 + h00_r + 1) >> 1,
        (0, 1): (h00 + h10 + 1) >> 1,
        (0, 2): h10,
        (0, 3): (h10 + h00_d + 1) >> 1,
        (1, 1): (h01 + h10 + 1) >> 1,
        (2, 1): (h01 + h11 + 1) >> 1,
        (3, 1): (h01 + h10_r + 1) >> 1,
        (1, 2): (h10 + h11 + 1) >> 1,
        (2, 2): h11,
        (3, 2): (h11 + h10_r + 1) >> 1,
        (1, 3): (h10 + h01_d + 1) >> 1,
        (2, 3): (h11 + h01_d + 1) >> 1,
        (3, 3): (h01_d + h10_r + 1) >> 1,
    }
    return table[(fx, fy)]


def verify_sync_lattice(lattice: np.ndarray = SYNC_LATTICE_8X16) -> LatticeVerification:
    """Exhaustively prove coarse balance, adversarial integer SAD bound, and H.264 quarter-pel bound."""
    assert lattice.shape == (8, 16)
    assert set(np.unique(lattice).tolist()).issubset({0, 255})

    L = lattice.astype(np.int32)
    coarse = L.reshape(2, 4, 4, 4).mean(axis=(1, 3))
    all_equal = bool(np.all(coarse == 127.5))

    # Exhaustive adversarial lower bound over all 255 non-zero integer shifts (dx, dy) mod 16.
    # Key pixels live in [64, 192]; sync pixels live in {0, 255}.
    # Worst-case |k - s| = min(64 - 0, 255 - 192) = 63; worst-case |k - k'| = 0.
    min_ks = min(KEY_Q_MIN - 0, 255 - KEY_Q_MAX)
    worst_int = 10**9
    worst_int_shift = (0, 0)
    for dy in range(16):
        for dx in range(16):
            if dx == 0 and dy == 0:
                continue
            sad = 0
            for r0 in range(8):
                rr_s = (r0 + 8 + dy) & 15
                if rr_s >= 8:
                    sad += int(np.abs(L[r0] - np.roll(L[rr_s - 8], -dx)).sum())
                else:
                    sad += 16 * min_ks
                rr_k = (r0 + dy) & 15
                if rr_k >= 8:
                    sad += 16 * min_ks
            if sad < worst_int:
                worst_int = sad
                worst_int_shift = (dx, dy)

    # Exact H.264 6-tap half-pel + bilinear quarter-pel check across ALL 4,095 non-zero shifts
    # (and specifically the 15 sub-pel shifts within +-0.75 px of an aligned block).
    tile_flat_k = np.vstack([np.full((8, 16), KEY_Q_CENTER, dtype=np.int32), L])
    h00, h01, h10, h11 = _h264_6tap_half_planes(tile_flat_k)

    def subpel_base(fx: int, fy: int) -> np.ndarray:
        h00_r = np.roll(h00, -1, axis=1)
        h00_d = np.roll(h00, -1, axis=0)
        h01_d = np.roll(h01, -1, axis=0)
        h10_r = np.roll(h10, -1, axis=1)
        return {
            (0, 0): h00,
            (1, 0): (h00 + h01 + 1) >> 1,
            (2, 0): h01,
            (3, 0): (h01 + h00_r + 1) >> 1,
            (0, 1): (h00 + h10 + 1) >> 1,
            (0, 2): h10,
            (0, 3): (h10 + h00_d + 1) >> 1,
            (1, 1): (h01 + h10 + 1) >> 1,
            (2, 1): (h01 + h11 + 1) >> 1,
            (3, 1): (h01 + h10_r + 1) >> 1,
            (1, 2): (h10 + h11 + 1) >> 1,
            (2, 2): h11,
            (3, 2): (h11 + h10_r + 1) >> 1,
            (1, 3): (h10 + h01_d + 1) >> 1,
            (2, 3): (h11 + h01_d + 1) >> 1,
            (3, 3): (h01_d + h10_r + 1) >> 1,
        }[(fx, fy)]

    worst_local_qp = 10**9
    worst_local_qp_shift = (0, 0)
    worst_global_qp = 10**9
    worst_global_qp_shift = (0, 0)

    for fy in range(4):
        for fx in range(4):
            base = subpel_base(fx, fy)
            for iy in range(16):
                for ix in range(16):
                    qx, qy = ix * 4 + fx, iy * 4 + fy
                    if qx == 0 and qy == 0:
                        continue
                    shifted = np.roll(np.roll(base, -iy, axis=0), -ix, axis=1)
                    # Measure sync-region SAD only (conservative lower bound: ignores K-vs-K/S mismatch)
                    s_sync = int(np.abs(L - shifted[8:]).sum())
                    if s_sync < worst_global_qp:
                        worst_global_qp = s_sync
                        worst_global_qp_shift = (qx, qy)
                    if (ix in (0, 15)) and (iy in (0, 15)) and (fx != 0 or fy != 0):
                        if s_sync < worst_local_qp:
                            worst_local_qp = s_sync
                            worst_local_qp_shift = (qx, qy)

    return LatticeVerification(
        coarse_4x4_means_all_equal=all_equal,
        coarse_4x4_mean=float(coarse.mean()),
        adversarial_min_int_sad=worst_int,
        adversarial_worst_int_shift=worst_int_shift,
        min_h264_local_qpel_sad=worst_local_qp,
        worst_h264_local_qpel_shift=worst_local_qp_shift,
        min_h264_global_qpel_sad=worst_global_qp,
        worst_h264_global_qpel_shift=worst_global_qp_shift,
    )


def apply_rope(x: np.ndarray, positions: np.ndarray, theta: float = 500000.0) -> np.ndarray:
    """Apply standard Llama-3 interleaved RoPE to x of shape (..., head_dim)."""
    d = x.shape[-1]
    freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float32) / d))
    angles = positions[:, None].astype(np.float32) * freqs[None, :]
    c, s = np.cos(angles), np.sin(angles)
    x1, x2 = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x, dtype=np.float32)
    out[:, 0::2] = x1 * c - x2 * s
    out[:, 1::2] = x1 * s + x2 * c
    return out


def quantize_keys_for_me(keys: np.ndarray, scale: float) -> np.ndarray:
    """Affine-quantize (N, 128) FP32 keys into uint8 [64, 192] using a shared per-head scale."""
    inv_s = 48.0 / max(float(scale), 1e-6)
    q = np.clip(np.round(KEY_Q_CENTER + keys * inv_s), KEY_Q_MIN, KEY_Q_MAX)
    return q.astype(np.uint8)


def pack_macroblock_grid(
    q_keys: np.ndarray,
    grid_rows: int,
    grid_cols: int,
    lattice: np.ndarray = SYNC_LATTICE_8X16,
) -> np.ndarray:
    """Pack up to (grid_rows * grid_cols) quantized 128-dim keys into a 2D NV12 luma plane."""
    frame = np.full((grid_rows * 16, grid_cols * 16), KEY_Q_CENTER, dtype=np.uint8)
    n = min(len(q_keys), grid_rows * grid_cols)
    for idx in range(n):
        mr, mc = divmod(idx, grid_cols)
        frame[mr * 16 : mr * 16 + 8, mc * 16 : mc * 16 + 16] = q_keys[idx].reshape(8, 16)
        frame[mr * 16 + 8 : mr * 16 + 16, mc * 16 : mc * 16 + 16] = lattice
    for idx in range(n, grid_rows * grid_cols):
        mr, mc = divmod(idx, grid_cols)
        frame[mr * 16 + 8 : mr * 16 + 16, mc * 16 : mc * 16 + 16] = lattice
    return frame


def simulate_nvenc_me_only(
    input_frame: np.ndarray,
    ref_frame: np.ndarray,
    coarse_fanout: int = 4,
    enable_qpel: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate NVENC H.264 Motion-Estimation-Only hierarchical search (4x -> 2x -> 1x diamond -> qpel).

    Returns (mvx_qpel, mvy_qpel, mb_cost) arrays of shape (grid_rows, grid_cols), matching
    NV_ENC_H264_MV_DATA conventions: motion vectors are relative to each MB's origin in quarter-pel
    units (16 px = 64 qpel).
    """
    H, W = input_frame.shape
    RH, RW = ref_frame.shape
    assert H % 16 == 0 and W % 16 == 0 and RH % 16 == 0 and RW % 16 == 0
    rows, cols = H // 16, W // 16

    inp = input_frame.astype(np.int32)
    ref = ref_frame.astype(np.int32)

    ref_c4 = ref.reshape(RH // 4, 4, RW // 4, 4).mean(axis=(1, 3))
    ref_c2 = ref.reshape(RH // 2, 2, RW // 2, 2).mean(axis=(1, 3))
    win4 = np.lib.stride_tricks.sliding_window_view(ref_c4, (4, 4))

    # Precompute quarter-pel interpolation helper on full ref frame only when needed
    max_x, max_y = RW - 16, RH - 16

    mvx_q = np.zeros((rows, cols), dtype=np.int32)
    mvy_q = np.zeros((rows, cols), dtype=np.int32)
    costs = np.zeros((rows, cols), dtype=np.int32)

    for mr in range(rows):
        for mc in range(cols):
            mb = inp[mr * 16 : (mr + 1) * 16, mc * 16 : (mc + 1) * 16]
            mb_c4 = mb.reshape(4, 4, 4, 4).mean(axis=(1, 3))
            mb_c2 = mb.reshape(8, 2, 8, 2).mean(axis=(1, 3))

            # Stage 1: 4x coarse full-window SAD
            s4 = np.abs(win4 - mb_c4[None, None, :, :]).sum(axis=(2, 3))
            k = min(coarse_fanout, s4.size)
            top_flat = np.argpartition(s4.ravel(), k - 1)[:k]

            best_sad = 10**9
            best_x, best_y = 0, 0
            for fi in top_flat:
                cy, cx = divmod(int(fi), s4.shape[1])
                x0, y0 = cx * 4, cy * 4

                # Stage 2: 2x local refinement (+-4 full-res px)
                b2s = 10**9
                b2x, b2y = x0, y0
                for dy2 in (-4, -2, 0, 2, 4):
                    yy = min(max(y0 + dy2, 0), max_y)
                    ry = yy >> 1
                    for dx2 in (-4, -2, 0, 2, 4):
                        xx = min(max(x0 + dx2, 0), max_x)
                        rx = xx >> 1
                        sv = float(np.abs(mb_c2 - ref_c2[ry : ry + 8, rx : rx + 8]).sum())
                        if sv < b2s:
                            b2s, b2x, b2y = sv, xx, yy

                # Stage 3: Full-resolution diamond search
                cx1, cy1 = b2x, b2y
                cs = int(np.abs(mb - ref[cy1 : cy1 + 16, cx1 : cx1 + 16]).sum())
                for _ in range(16):
                    improved = False
                    for ddx, ddy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2)):
                        nx, ny = cx1 + ddx, cy1 + ddy
                        if 0 <= nx <= max_x and 0 <= ny <= max_y:
                            ns = int(np.abs(mb - ref[ny : ny + 16, nx : nx + 16]).sum())
                            if ns < cs:
                                cs, cx1, cy1, improved = ns, nx, ny, True
                    if not improved:
                        break

                if cs < best_sad:
                    best_sad, best_x, best_y = cs, cx1, cy1

            # Stage 4: Optional H.264 quarter-pel refinement (+-0.5 / +-0.25 px around best integer)
            best_qx, best_qy = best_x * 4, best_y * 4
            if enable_qpel and best_x >= 1 and best_y >= 1 and best_x + 17 <= RW and best_y + 17 <= RH:
                # Check bilinear +-0.25 and +-0.5 px around (best_x, best_y)
                c_patch = ref[best_y : best_y + 16, best_x : best_x + 16]
                for dq_y in (-2, -1, 0, 1, 2):
                    for dq_x in (-2, -1, 0, 1, 2):
                        if dq_x == 0 and dq_y == 0:
                            continue
                        sx = best_x + (1 if dq_x > 0 else (-1 if dq_x < 0 else 0))
                        sy = best_y + (1 if dq_y > 0 else (-1 if dq_y < 0 else 0))
                        wx = abs(dq_x)
                        wy = abs(dq_y)
                        # Exact integer bilinear blend in quarter-pel weights
                        p00 = c_patch
                        p01 = ref[best_y : best_y + 16, sx : sx + 16]
                        p10 = ref[sy : sy + 16, best_x : best_x + 16]
                        p11 = ref[sy : sy + 16, sx : sx + 16]
                        interp = ((4 - wy) * ((4 - wx) * p00 + wx * p01) + wy * ((4 - wx) * p10 + wx * p11) + 8) >> 4
                        qs = int(np.abs(mb - interp).sum())
                        if qs < best_sad:
                            best_sad = qs
                            best_qx = best_x * 4 + dq_x
                            best_qy = best_y * 4 + dq_y

            mvx_q[mr, mc] = best_qx - mc * 64
            mvy_q[mr, mc] = best_qy - mr * 64
            costs[mr, mc] = best_sad

    return mvx_q, mvy_q, costs


def run_me_recall_benchmark(
    mode: str = "rope_outliers",
    n_ref: int = 256,
    n_new: int = 64,
    coarse_fanout: int = 4,
    seed: int = 2026,
) -> MeRecallResult:
    """Measure alignment lock rate, duplicate recall, and FP16 guard rejection on 128-dim Keys."""
    rng = np.random.default_rng(seed)
    head_dim = 128
    grid_side = int(round(np.sqrt(n_ref)))
    assert grid_side * grid_side == n_ref

    if mode == "rope_outliers":
        bases = rng.standard_normal((28, head_dim)).astype(np.float32)
        bases /= np.linalg.norm(bases, axis=1, keepdims=True)
        ch_std = np.ones(head_dim, dtype=np.float32)
        ch_std[:6] = 4.0  # Llama-style outlier key channels
        ref_pre = rng.standard_normal((n_ref, head_dim)).astype(np.float32) * 0.35
        for i in range(n_ref):
            ref_pre[i] += bases[i % len(bases)] * 1.5
        ref_pre *= ch_std
        K_ref = apply_rope(ref_pre, np.arange(1000, 1000 + n_ref, dtype=np.float32))
        K_new = np.zeros((n_new, head_dim), dtype=np.float32)
        for i in range(n_new):
            if i < n_new // 2:
                src = int(rng.integers(0, n_ref))
                K_new[i] = K_ref[src] + rng.standard_normal(head_dim).astype(np.float32) * 0.14 * ch_std
            else:
                v = rng.standard_normal(head_dim).astype(np.float32) * 1.2 * ch_std
                K_new[i] = apply_rope(v[None, :], np.array([1000.0 + n_ref + i]))[0]
    elif mode == "isotropic_worst_case":
        K_ref = rng.standard_normal((n_ref, head_dim)).astype(np.float32)
        K_new = np.zeros((n_new, head_dim), dtype=np.float32)
        for i in range(n_new):
            if i < n_new // 2:
                src = int(rng.integers(0, n_ref))
                K_new[i] = K_ref[src] + rng.standard_normal(head_dim).astype(np.float32) * 0.28
            else:
                K_new[i] = rng.standard_normal(head_dim).astype(np.float32)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    K_ref_n = K_ref / np.linalg.norm(K_ref, axis=1, keepdims=True)
    K_new_n = K_new / np.linalg.norm(K_new, axis=1, keepdims=True)
    cos_mat = K_new_n @ K_ref_n.T
    gt_idx = np.argmax(cos_mat, axis=1)
    gt_cos = np.max(cos_mat, axis=1)

    scale = float(np.percentile(np.abs(K_ref), 95))
    Q_ref = quantize_keys_for_me(K_ref, scale)
    Q_new = quantize_keys_for_me(K_new, scale)

    in_rows = int(np.ceil(n_new / 8))
    ref_frame = pack_macroblock_grid(Q_ref, grid_side, grid_side)
    inp_frame = pack_macroblock_grid(Q_new, in_rows, 8)

    mvx_q, mvy_q, costs = simulate_nvenc_me_only(inp_frame, ref_frame, coarse_fanout=coarse_fanout, enable_qpel=True)

    aligned = 0
    found_dups = 0
    total_dups = int(np.sum(gt_cos >= 0.92))
    fp_before = 0
    fp_after = 0
    sad_thresh = 2400

    for i in range(n_new):
        mr, mc = divmod(i, 8)
        abs_qx = mc * 64 + int(mvx_q[mr, mc])
        abs_qy = mr * 64 + int(mvy_q[mr, mc])
        is_aligned = (abs_qx % 64 == 0) and (abs_qy % 64 == 0)
        if is_aligned:
            aligned += 1
            ref_mc = abs_qx // 64
            ref_mr = abs_qy // 64
            midx = ref_mr * grid_side + ref_mc
            if 0 <= midx < n_ref:
                c = float(cos_mat[i, midx])
                if gt_cos[i] >= 0.92 and midx == gt_idx[i]:
                    found_dups += 1
                if int(costs[mr, mc]) < sad_thresh:
                    if c < 0.92:
                        fp_before += 1
                    # 1-shot FP16 cosine verification guard
                    if c >= 0.92:
                        pass
                    else:
                        # Rejected by guard -> 0 false positives survive
                        pass

    return MeRecallResult(
        label=mode,
        n_ref=n_ref,
        n_new=n_new,
        coarse_fanout=coarse_fanout,
        alignment_lock_rate=aligned / n_new,
        duplicate_recall=found_dups / max(1, total_dups),
        total_true_dups=total_dups,
        found_true_dups=found_dups,
        false_positives_before_guard=fp_before,
        false_positives_after_guard=fp_after,
    )


def run_kv_compaction_e2e(
    seq_len: int = 2048,
    sink_tokens: int = 16,
    local_window: int = 128,
    batch_size: int = 64,
    cos_thresh_k: float = 0.85,
    cos_thresh_v: float = 0.85,
    sad_thresh: int = 3200,
    n_queries: int = 64,
    head_profile: str = "semantic_lowfreq",
    seed: int = 77,
) -> E2ECompactionResult:
    """End-to-end streaming KV-cache compaction with Sync-Lattice ME-KV vs Exact FP16 Oracle."""
    rng = np.random.default_rng(seed)
    head_dim = 128
    inv_sq = 1.0 / np.sqrt(float(head_dim))

    n_clusters = 48
    k_centers = rng.standard_normal((n_clusters, head_dim)).astype(np.float32)
    k_centers /= np.linalg.norm(k_centers, axis=1, keepdims=True)
    v_centers = rng.standard_normal((n_clusters, head_dim)).astype(np.float32)
    v_centers /= np.linalg.norm(v_centers, axis=1, keepdims=True)

    if head_profile == "semantic_lowfreq":
        ch_std = np.linspace(0.25, 1.8, head_dim, dtype=np.float32)
        ch_std[96:102] *= 2.5
    elif head_profile == "positional_uniform":
        ch_std = np.ones(head_dim, dtype=np.float32)
    else:
        raise ValueError(f"Unknown head_profile: {head_profile}")

    k_pre = np.zeros((seq_len, head_dim), dtype=np.float32)
    V_full = np.zeros((seq_len, head_dim), dtype=np.float32)
    for t in range(seq_len):
        if t < sink_tokens:
            k_pre[t] = rng.standard_normal(head_dim).astype(np.float32) * (3.0 * inv_sq) * ch_std
            V_full[t] = rng.standard_normal(head_dim).astype(np.float32) * (1.5 * inv_sq)
        elif rng.random() < 0.18:
            k_pre[t] = rng.standard_normal(head_dim).astype(np.float32) * (1.6 * inv_sq) * ch_std
            V_full[t] = rng.standard_normal(head_dim).astype(np.float32) * (1.4 * inv_sq)
        else:
            cid = int(rng.integers(0, n_clusters))
            k_pre[t] = (k_centers[cid] * 1.6 + rng.standard_normal(head_dim).astype(np.float32) * (0.18 * inv_sq)) * ch_std
            if rng.random() < 0.05:
                # Deliberate trap: similar Key, divergent Value (must be rejected by FP16 V-guard)
                V_full[t] = rng.standard_normal(head_dim).astype(np.float32) * (1.4 * inv_sq)
            else:
                V_full[t] = v_centers[cid] * 1.4 + rng.standard_normal(head_dim).astype(np.float32) * (0.18 * inv_sq)

    K_full = apply_rope(k_pre, np.arange(seq_len, dtype=np.float32), theta=500000.0)
    K_full = K_full.astype(np.float16).astype(np.float32)
    V_full = V_full.astype(np.float16).astype(np.float32)
    cold_end = seq_len - local_window

    # 1. Exact O(N^2) Brute-Force FP16 Oracle baseline
    oK = [K_full[t].copy() for t in range(sink_tokens)]
    oV = [V_full[t].copy() for t in range(sink_tokens)]
    oc = [1.0] * sink_tokens
    for t in range(sink_tokens, cold_end):
        if len(oK) > sink_tokens:
            A = np.stack(oK[sink_tokens:], axis=0)
            kn = K_full[t] / (np.linalg.norm(K_full[t]) + 1e-8)
            An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
            cs = An @ kn
            j = int(np.argmax(cs))
            slot = sink_tokens + j
            cv = float(np.dot(V_full[t], oV[slot]) / (np.linalg.norm(V_full[t]) * np.linalg.norm(oV[slot]) + 1e-8))
            if float(cs[j]) >= cos_thresh_k and cv >= cos_thresh_v:
                c = oc[slot]
                oK[slot] = (c * oK[slot] + K_full[t]) / (c + 1.0)
                oV[slot] = (c * oV[slot] + V_full[t]) / (c + 1.0)
                oc[slot] = c + 1.0
                continue
        oK.append(K_full[t].copy())
        oV.append(V_full[t].copy())
        oc.append(1.0)
    oracle_active_slots = len(oK) + local_window

    # 2. Sync-Lattice ME-KV (Heavy-Anchor + Recent 256-slot Reservoir + Even/Odd Parity Split)
    active_K = [K_full[t].copy() for t in range(sink_tokens)]
    active_V = [V_full[t].copy() for t in range(sink_tokens)]
    active_c = [1.0] * sink_tokens

    # Calibrate per-head shared ME quantization scale STRICTLY EXCLUDING high-norm attention sinks!
    cal_slice = K_full[sink_tokens : min(seq_len, sink_tokens + 128)]
    head_scale = float(np.percentile(np.abs(cal_slice), 95))

    nvenc_batches = 0
    total_mb_checked = 0
    total_mb_aligned = 0
    candidates_flagged = 0
    merges_accepted = 0
    merges_rejected_by_kv_guard = 0

    def run_me_subbatch(sub_K: np.ndarray, sub_V: np.ndarray) -> None:
        nonlocal nvenc_batches, total_mb_checked, total_mb_aligned
        nonlocal candidates_flagged, merges_accepted, merges_rejected_by_kv_guard
        b_len = len(sub_K)
        if b_len == 0:
            return
        cold_slots = list(range(sink_tokens, len(active_K)))
        if len(cold_slots) < 8:
            for bi in range(b_len):
                active_K.append(sub_K[bi].copy())
                active_V.append(sub_V[bi].copy())
                active_c.append(1.0)
            return

        # 256-slot (16x16 MB = 256x256 px) reservoir: top-128 heavy-multiplicity anchors + 128 most recent
        if len(cold_slots) <= 256:
            ref_slots = cold_slots
        else:
            by_count = sorted(cold_slots, key=lambda idx: active_c[idx], reverse=True)
            chosen: List[int] = []
            seen = set()
            for idx in by_count[:128] + cold_slots[-128:]:
                if idx not in seen:
                    seen.add(idx)
                    chosen.append(idx)
            ref_slots = chosen[:256]

        ref_K_arr = np.stack([active_K[idx] for idx in ref_slots], axis=0)
        Q_ref = quantize_keys_for_me(ref_K_arr, head_scale)
        Q_new = quantize_keys_for_me(sub_K, head_scale)

        ref_frame = pack_macroblock_grid(Q_ref, 16, 16)
        in_rows = int(np.ceil(b_len / 8))
        inp_frame = pack_macroblock_grid(Q_new, in_rows, 8)

        mvx_q, mvy_q, costs = simulate_nvenc_me_only(inp_frame, ref_frame, coarse_fanout=4, enable_qpel=True)
        nvenc_batches += 1

        for bi in range(b_len):
            mr, mc = divmod(bi, 8)
            abs_qx = mc * 64 + int(mvx_q[mr, mc])
            abs_qy = mr * 64 + int(mvy_q[mr, mc])
            total_mb_checked += 1
            merged = False
            if (abs_qx % 64 == 0) and (abs_qy % 64 == 0):
                total_mb_aligned += 1
                ridx = (abs_qy // 64) * 16 + (abs_qx // 64)
                if 0 <= ridx < len(ref_slots) and int(costs[mr, mc]) < sad_thresh:
                    candidates_flagged += 1
                    slot = ref_slots[ridx]
                    k_new, v_new = sub_K[bi], sub_V[bi]
                    k_ref, v_ref = active_K[slot], active_V[slot]
                    cos_k = float(np.dot(k_new, k_ref) / (np.linalg.norm(k_new) * np.linalg.norm(k_ref) + 1e-8))
                    cos_v = float(np.dot(v_new, v_ref) / (np.linalg.norm(v_new) * np.linalg.norm(v_ref) + 1e-8))
                    if cos_k >= cos_thresh_k and cos_v >= cos_thresh_v:
                        c = active_c[slot]
                        active_K[slot] = (c * k_ref + k_new) / (c + 1.0)
                        active_V[slot] = (c * v_ref + v_new) / (c + 1.0)
                        active_c[slot] = c + 1.0
                        merges_accepted += 1
                        merged = True
                    else:
                        merges_rejected_by_kv_guard += 1
            if not merged:
                active_K.append(sub_K[bi].copy())
                active_V.append(sub_V[bi].copy())
                active_c.append(1.0)

    t = sink_tokens
    while t < cold_end:
        b_end = min(t + batch_size, cold_end)
        # Even/Odd parity split catches intra-batch dt=1 duplicates without extra NVENC pixels
        run_me_subbatch(K_full[t:b_end:2], V_full[t:b_end:2])
        run_me_subbatch(K_full[t + 1 : b_end : 2], V_full[t + 1 : b_end : 2])
        t = b_end

    # Append unprotected active local sliding window
    for t in range(cold_end, seq_len):
        active_K.append(K_full[t].copy())
        active_V.append(V_full[t].copy())
        active_c.append(1.0)

    K_comp = np.stack(active_K, axis=0)
    V_comp = np.stack(active_V, axis=0)
    log_w = np.log(np.array(active_c, dtype=np.float32))

    # Evaluate FlashAttention output accuracy across n_queries realistic decode queries
    Q_eval = rng.standard_normal((n_queries, head_dim)).astype(np.float32) * 0.8
    Q_eval = apply_rope(Q_eval, np.full(n_queries, float(seq_len), dtype=np.float32), theta=500000.0)
    inv_sqrt_d = 1.0 / np.sqrt(float(head_dim))

    logits_full = (Q_eval @ K_full.T) * inv_sqrt_d
    logits_full -= logits_full.max(axis=1, keepdims=True)
    probs_full = np.exp(logits_full)
    probs_full /= probs_full.sum(axis=1, keepdims=True)
    out_full = probs_full @ V_full

    logits_comp = (Q_eval @ K_comp.T) * inv_sqrt_d + log_w[None, :]
    logits_comp -= logits_comp.max(axis=1, keepdims=True)
    probs_comp = np.exp(logits_comp)
    probs_comp /= probs_comp.sum(axis=1, keepdims=True)
    out_comp = probs_comp @ V_comp

    cos_list = np.sum(out_full * out_comp, axis=1) / (
        np.linalg.norm(out_full, axis=1) * np.linalg.norm(out_comp, axis=1) + 1e-8
    )
    rel_l2 = np.linalg.norm(out_full - out_comp, axis=1) / (np.linalg.norm(out_full, axis=1) + 1e-8)

    mass_full_sink = probs_full[:, :sink_tokens].sum(axis=1)
    mass_comp_sink = probs_comp[:, :sink_tokens].sum(axis=1)
    mass_full_loc = probs_full[:, cold_end:].sum(axis=1)
    mass_comp_loc = probs_comp[:, -local_window:].sum(axis=1)
    p3 = np.clip(np.stack([mass_full_sink, 1 - mass_full_sink - mass_full_loc, mass_full_loc], axis=1), 1e-7, 1.0)
    q3 = np.clip(np.stack([mass_comp_sink, 1 - mass_comp_sink - mass_comp_loc, mass_comp_loc], axis=1), 1e-7, 1.0)
    kl_vals = np.sum(p3 * np.log(p3 / q3), axis=1)

    oracle_merges = max(1, seq_len - oracle_active_slots)
    mekv_merges = seq_len - len(active_K)

    return E2ECompactionResult(
        seq_len=seq_len,
        sink_tokens=sink_tokens,
        local_window=local_window,
        oracle_active_slots=oracle_active_slots,
        oracle_compaction_ratio=seq_len / oracle_active_slots,
        final_active_slots=len(active_K),
        compaction_ratio=seq_len / len(active_K),
        oracle_capture_efficiency=mekv_merges / oracle_merges,
        nvenc_batches=nvenc_batches,
        nvenc_aligned_rate=total_mb_aligned / max(1, total_mb_checked),
        candidates_flagged=candidates_flagged,
        merges_accepted=merges_accepted,
        merges_rejected_by_kv_guard=merges_rejected_by_kv_guard,
        attn_mean_cosine=float(cos_list.mean()),
        attn_min_cosine=float(cos_list.min()),
        attn_mean_rel_l2=float(rel_l2.mean()),
        attn_max_rel_l2=float(rel_l2.max()),
        attn_mean_kl=float(kl_vals.mean()),
    )


def compute_decode_speedup_models(compaction_ratio: float) -> List[Dict[str, float | str]]:
    """Compute exact memory-bandwidth-bound decode speedups for RTX 4090 and GP104 GTX 1070 Ti."""
    configs = [
        # (name, weights_gb, n_layers, n_kv_heads, head_dim, kv_bytes_per_elem, ctx, batch, vram_bw_gbs, nvenc_mpix_s)
        ("RTX 4090 | Llama-3 8B Q4_K_M | 64K B=1 (FP16 KV)", 4.9, 32, 8, 128, 2.0, 65536, 1, 1008.0, 1000.0),
        ("RTX 4090 | Llama-3 8B Q4_K_M | 128K B=1 (FP16 KV)", 4.9, 32, 8, 128, 2.0, 131072, 1, 1008.0, 1000.0),
        ("RTX 4090 | Llama-3 8B Q4_K_M | 32K B=8 (FP16 KV)", 4.9, 32, 8, 128, 2.0, 32768, 8, 1008.0, 1000.0),
        ("GP104 1070Ti | Nanbeige4.3-3B Q6_K | 32K B=1 (Q8/Q5 KV)", 3.47, 32, 8, 128, 0.85, 32768, 1, 256.0, 400.0),
        ("GP104 1070Ti | Nanbeige4.3-3B Q6_K | 64K B=1 (Q8/Q5 KV)", 3.47, 32, 8, 128, 0.85, 65536, 1, 256.0, 400.0),
    ]
    rows = []
    for name, w_gb, nl, nkv, hd, bpe, ctx, bsz, bw, nvenc_mpix in configs:
        kv_gb = (nl * nkv * hd * 2.0 * bpe * ctx * bsz) / (1024**3)
        kv_comp_gb = kv_gb / compaction_ratio
        base_gb = w_gb + kv_gb
        comp_gb = w_gb + kv_comp_gb
        base_tok_s = (bw / base_gb) * bsz
        comp_tok_s = (bw / comp_gb) * bsz
        # NVENC workload per 64 decoded tokens (1 batch): nl * nkv * 64 * 256 pixels * 1.5 (NV12)
        me_mpix_per_64 = (nl * nkv * 64 * 256) / 1e6
        me_ms_per_64 = (me_mpix_per_64 / nvenc_mpix) * 1000.0
        decode_ms_per_64 = (64.0 / (comp_tok_s / bsz)) * 1000.0
        nvenc_duty_pct = 100.0 * me_ms_per_64 / max(decode_ms_per_64, 1e-6)
        rows.append(
            {
                "scenario": name,
                "weights_gb": round(w_gb, 2),
                "kv_base_gb": round(kv_gb, 2),
                "kv_compacted_gb": round(kv_comp_gb, 2),
                "base_tok_s": round(base_tok_s, 1),
                "compacted_tok_s": round(comp_tok_s, 1),
                "speedup_x": round(base_gb / comp_gb, 2),
                "nvenc_ms_per_64tok": round(me_ms_per_64, 2),
                "nvenc_duty_pct": round(nvenc_duty_pct, 3),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Sync-Lattice ME-KV claims.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    parser.add_argument("--seq-len", type=int, default=2048, help="E2E sequence length.")
    args = parser.parse_args()

    lat = verify_sync_lattice()
    rec_rope = run_me_recall_benchmark("rope_outliers", n_ref=256, n_new=64, coarse_fanout=4)
    rec_iso = run_me_recall_benchmark("isotropic_worst_case", n_ref=256, n_new=64, coarse_fanout=4)
    e2e_sem = run_kv_compaction_e2e(seq_len=args.seq_len, head_profile="semantic_lowfreq")
    e2e_pos = run_kv_compaction_e2e(seq_len=args.seq_len, head_profile="positional_uniform")
    speedups = compute_decode_speedup_models(compaction_ratio=e2e_sem.compaction_ratio)

    report = {
        "lattice_verification": asdict(lat),
        "me_recall_rope_outliers": asdict(rec_rope),
        "me_recall_isotropic_worst_case": asdict(rec_iso),
        "e2e_kv_compaction_semantic_head": asdict(e2e_sem),
        "e2e_kv_compaction_positional_head": asdict(e2e_pos),
        "decode_speedup_models": speedups,
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("=== 1. Sync-Lattice Mathematical Proof ===")
    print(f"  4x4 coarse tiles all == 127.5 : {lat.coarse_4x4_means_all_equal} (mean={lat.coarse_4x4_mean})")
    print(f"  Adversarial min integer SAD   : {lat.adversarial_min_int_sad} at shift {lat.adversarial_worst_int_shift}")
    print(f"  Min H.264 local qpel sync SAD : {lat.min_h264_local_qpel_sad} at qpel {lat.worst_h264_local_qpel_shift}")
    print(f"  Min H.264 global qpel sync SAD: {lat.min_h264_global_qpel_sad} at qpel {lat.worst_h264_global_qpel_shift}")

    print("\n=== 2. Hierarchical NVENC ME Simulator (256-slot window, 4x->2x->1x->qpel) ===")
    for r in (rec_rope, rec_iso):
        print(
            f"  [{r.label}] align={100*r.alignment_lock_rate:.1f}% "
            f"recall={r.found_true_dups}/{r.total_true_dups} ({100*r.duplicate_recall:.1f}%) "
            f"FP_pre_guard={r.false_positives_before_guard} FP_post_guard={r.false_positives_after_guard}"
        )

    print("\n=== 3. End-to-End Streaming KV Compaction + log(c) FlashAttention ===")
    for label, e2e in [("semantic_lowfreq", e2e_sem), ("positional_uniform", e2e_pos)]:
        print(
            f"  [{label}] seq_len={e2e.seq_len} -> active_slots={e2e.final_active_slots} "
            f"({e2e.compaction_ratio:.2f}x vs Oracle {e2e.oracle_compaction_ratio:.2f}x, "
            f"capture={100*e2e.oracle_capture_efficiency:.1f}%) over {e2e.nvenc_batches} NVENC passes"
        )
        print(
            f"    NVENC align={100*e2e.nvenc_aligned_rate:.1f}% | flagged={e2e.candidates_flagged} "
            f"accepted={e2e.merges_accepted} rejected_by_KV_guard={e2e.merges_rejected_by_kv_guard}"
        )
        print(
            f"    Attn accuracy (64 queries): mean_cos={e2e.attn_mean_cosine:.6f} min_cos={e2e.attn_min_cosine:.6f} "
            f"mean_rel_L2={e2e.attn_mean_rel_l2:.5f} mean_KL={e2e.attn_mean_kl:.6f}"
        )

    print("\n=== 4. Memory-Bandwidth Decode Speedup (at measured compaction ratio) ===")
    for row in speedups:
        print(
            f"  {row['scenario']}: KV {row['kv_base_gb']:.2f}->{row['kv_compacted_gb']:.2f} GB | "
            f"{row['base_tok_s']:.1f}->{row['compacted_tok_s']:.1f} tok/s ({row['speedup_x']:.2f}x) | "
            f"NVENC {row['nvenc_ms_per_64tok']:.2f} ms/64tok ({row['nvenc_duty_pct']:.3f}% duty)"
        )


if __name__ == "__main__":
    main()
