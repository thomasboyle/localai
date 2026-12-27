"""Inkling-BNL (Track2_BNL_MicroLoop_Full) Reference Engine, Tile-SoA32 Packer & GGUF v3 Exporter.

Bit-exact Python/NumPy companion to `kernels/inkling_bnl_microloop.cuh`:
  - Binary Tile-SoA32 Q4_0 (576 B/32x32 tile) & Q8_0 (1,088 B/32x32 tile) packer/unpacker
    matching GP104's 32-byte GDDR5 burst sectors and `dp4a_q4_0_block32` nibble layout.
  - Binary 284-byte `MlaKvCell284` Cross-Loop Shared MLA-384+64 KV packer & evaluator.
  - Full runnable `InklingBnlModel` (4+8+4 topology, M=3 micro-loop, Native SB-Delta-MoE r=128,
    Cross-Loop Shared MLA, Stabilized Channelwise Aitken Delta^2 + 3-Part Composite Gate,
    Dynamic Nucleus Top-k, Exact 2-Stage SVD-INT8 LM-Head with Cauchy-Schwarz certificate).
  - Valid GGUF v3 binary writer emitting `general.architecture = "inkling2_bnl"` files
    natively understood by `interface/server/ggufMeta.js` and `interface/server/llama.js`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SOA32_Q4_0_TILE_BYTES = 576   # 32*16 B nibbles + 32*2 B fp16 scales (18 exact 32B sectors)
SOA32_Q8_0_TILE_BYTES = 1088  # 32*32 B int8s   + 32*2 B fp16 scales (34 exact 32B sectors)
MLA_CELL_BYTES = 284          # 12*18 B Q4_0 c_KV (216 B) + 2*34 B Q8_0 k_R (68 B)

# GGML tensor type IDs matching interface/server/ggufMeta.js
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14

# GGUF KV value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8


@dataclass(frozen=True)
class InklingBnlConfig:
    """Architecture configuration for Track2_BNL_MicroLoop_Full (`inkling2_bnl`)."""

    entry_layers: int = 4
    core_layers: int = 8
    exit_layers: int = 4
    macro_loop_max: int = 3
    micro_loop_steps: int = 3
    micro_ffn_dim: int = 320
    micro_adapter_rank: int = 8
    d_model: int = 2304
    d_ff_exp: int = 1152
    n_experts: int = 128
    top_k_max: int = 8
    top_k_min: int = 3
    moe_delta_rank: int = 128
    n_heads_q: int = 24
    head_dim: int = 128
    kv_lora_rank: int = 384
    qk_rope_head_dim: int = 64
    sliding_window: int = 1024
    full_attn_interval: int = 4  # 4 full-attention physical layers + 12 SWA-1024 physical layers
    vocab_size: int = 201024
    lm_head_svd_rank: int = 96
    lm_head_shortlist_m: int = 1024
    nucleus_p_thresh: float = 0.96
    nucleus_margin_guard: float = 0.12
    tau_h_loop1: float = 0.085
    tau_h_loop2: float = 0.140
    tau_jaccard: float = 0.75
    tau_margin_loop1: float = 4.2
    tau_margin_loop2: float = 2.4
    aitken_beta: float = 0.92
    aitken_alpha_max: float = 2.5
    context_length: int = 32768

    @property
    def phys_layers(self) -> int:
        return self.entry_layers + self.core_layers + self.exit_layers

    @property
    def loop_start(self) -> int:
        return self.entry_layers

    @property
    def loop_end(self) -> int:
        return self.entry_layers + self.core_layers


# ---------------------------------------------------------------------------
# 1. Bit-Exact Tile-SoA32 Q4_0 & Q8_0 Binary Packer / Unpacker & DP4A Matvec
# ---------------------------------------------------------------------------


def pack_tile_soa32_q4_0(w: np.ndarray) -> bytes:
    """Pack FP32 matrix [n_rows, n_cols] (multiples of 32) into binary TileSoA32_Q4_0 tiles.

    Exact byte layout per 32x32 tile (576 B = 18 x 32B GDDR5 sectors), matching
    `struct TileSoA32_Q4_0` and `dp4a_q4_0_block32` in `kernels/inkling_bnl_microloop.cuh`:
      - bytes [0..511]  : 32 rows x 4 uint32 words; word g (0..3) packs columns 8*g..8*g+7
                          with low nibbles = cols 8*g + 0..3 and high nibbles = cols 8*g + 4..7,
                          each signed int4 in [-8..7] stored as unsigned (q + 8).
      - bytes [512..575]: 32 IEEE-754 float16 scales (d = max(|row|)/7).
    """
    w = np.asarray(w, dtype=np.float32)
    assert w.ndim == 2 and w.shape[0] % 32 == 0 and w.shape[1] % 32 == 0
    r_tiles = w.shape[0] // 32
    c_tiles = w.shape[1] // 32
    tiles = w.reshape(r_tiles, 32, c_tiles, 32).transpose(0, 2, 1, 3)  # [rt, ct, 32, 32]
    amax = np.max(np.abs(tiles), axis=-1)  # [rt, ct, 32]
    d_f16 = (amax / 7.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(tiles * inv_d[..., None]), -8, 7).astype(np.int32)
    nib = (q + 8).astype(np.uint8)  # [rt, ct, 32, 32]

    # Pack 4 groups of 8 cols: lo = sub 0..3, hi = sub 4..7 -> byte = lo | (hi << 4)
    nib_g = nib.reshape(r_tiles, c_tiles, 32, 4, 8)
    lo = nib_g[..., :4]  # [rt, ct, 32, 4, 4]
    hi = nib_g[..., 4:]  # [rt, ct, 32, 4, 4]
    packed_bytes = (lo | (hi << 4)).reshape(r_tiles, c_tiles, 512)  # 32 * 16 bytes
    scales_bytes = np.ascontiguousarray(d_f16).view(np.uint8).reshape(r_tiles, c_tiles, 64)
    combined = np.concatenate([packed_bytes, scales_bytes], axis=-1)
    assert combined.shape == (r_tiles, c_tiles, SOA32_Q4_0_TILE_BYTES)
    return combined.tobytes()


def unpack_tile_soa32_q4_0(blob: bytes, n_rows: int, n_cols: int) -> np.ndarray:
    """Inverse of `pack_tile_soa32_q4_0`: returns dequantized FP32 [n_rows, n_cols]."""
    r_tiles = n_rows // 32
    c_tiles = n_cols // 32
    arr = np.frombuffer(blob, dtype=np.uint8).reshape(r_tiles, c_tiles, SOA32_Q4_0_TILE_BYTES)
    packed = arr[..., :512].reshape(r_tiles, c_tiles, 32, 4, 4)
    lo = (packed & 0x0F).astype(np.int32) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int32) - 8
    q = np.concatenate([lo, hi], axis=-1).reshape(r_tiles, c_tiles, 32, 32)
    scales = np.ascontiguousarray(arr[..., 512:]).view(np.float16).reshape(r_tiles, c_tiles, 32).astype(np.float32)
    tiles = q.astype(np.float32) * scales[..., None]
    return tiles.transpose(0, 2, 1, 3).reshape(n_rows, n_cols)


def pack_tile_soa32_q8_0(w: np.ndarray) -> bytes:
    """Pack FP32 matrix [n_rows, n_cols] into binary TileSoA32_Q8_0 tiles (1,088 B/tile)."""
    w = np.asarray(w, dtype=np.float32)
    assert w.ndim == 2 and w.shape[0] % 32 == 0 and w.shape[1] % 32 == 0
    r_tiles = w.shape[0] // 32
    c_tiles = w.shape[1] // 32
    tiles = w.reshape(r_tiles, 32, c_tiles, 32).transpose(0, 2, 1, 3)
    amax = np.max(np.abs(tiles), axis=-1)
    d_f16 = (amax / 127.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(tiles * inv_d[..., None]), -127, 127).astype(np.int8)
    qs_bytes = np.ascontiguousarray(q).view(np.uint8).reshape(r_tiles, c_tiles, 1024)
    scales_bytes = np.ascontiguousarray(d_f16).view(np.uint8).reshape(r_tiles, c_tiles, 64)
    combined = np.concatenate([qs_bytes, scales_bytes], axis=-1)
    assert combined.shape == (r_tiles, c_tiles, SOA32_Q8_0_TILE_BYTES)
    return combined.tobytes()


def unpack_tile_soa32_q8_0(blob: bytes, n_rows: int, n_cols: int) -> np.ndarray:
    r_tiles = n_rows // 32
    c_tiles = n_cols // 32
    arr = np.frombuffer(blob, dtype=np.uint8).reshape(r_tiles, c_tiles, SOA32_Q8_0_TILE_BYTES)
    q = arr[..., :1024].view(np.int8).reshape(r_tiles, c_tiles, 32, 32).astype(np.float32)
    scales = np.ascontiguousarray(arr[..., 1024:]).view(np.float16).reshape(r_tiles, c_tiles, 32).astype(np.float32)
    return (q * scales[..., None]).transpose(0, 2, 1, 3).reshape(n_rows, n_cols)


def quantize_q8_1(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize 1D FP32 activation vector [N] into (int8 [N/32, 32], float32 scale [N/32])."""
    x = np.asarray(x, dtype=np.float32)
    assert x.ndim == 1 and x.shape[0] % 32 == 0
    blk = x.reshape(-1, 32)
    amax = np.max(np.abs(blk), axis=1)
    d = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    inv_d = np.where(amax > 0.0, 127.0 / amax, 0.0).astype(np.float32)
    q = np.clip(np.rint(blk * inv_d[:, None]), -127, 127).astype(np.int8)
    return q, d


def dp4a_soa32_q4_0_gemv(blob: bytes, n_rows: int, n_cols: int, x_f32: np.ndarray) -> np.ndarray:
    """Bit-exact integer-accumulation emulation of `bnl_gemv_soa32_q4_0_kernel` on sm_61."""
    r_tiles = n_rows // 32
    c_tiles = n_cols // 32
    arr = np.frombuffer(blob, dtype=np.uint8).reshape(r_tiles, c_tiles, SOA32_Q4_0_TILE_BYTES)
    packed = arr[..., :512].reshape(r_tiles, c_tiles, 32, 4, 4)
    w_nib = np.concatenate([(packed & 0x0F), ((packed >> 4) & 0x0F)], axis=-1).reshape(r_tiles, c_tiles, 32, 32)
    w_d = np.ascontiguousarray(arr[..., 512:]).view(np.float16).reshape(r_tiles, c_tiles, 32).astype(np.float32)

    x_q8, x_d = quantize_q8_1(x_f32)  # [c_tiles, 32], [c_tiles]
    # Exact integer dp4a identity: sum((w_nib - 8) * x_q8) == sum(w_nib * x_q8) - 8 * sum(x_q8)
    x_i32 = x_q8.astype(np.int32)
    x_sum = np.sum(x_i32, axis=1)  # [c_tiles]
    idot = np.einsum("rcik,ck->rci", w_nib.astype(np.int32), x_i32) - (x_sum[None, :, None] << 3)
    out = np.sum(idot.astype(np.float32) * w_d * x_d[None, :, None], axis=1)
    return out.reshape(n_rows).astype(np.float32)


def pack_mla_kv_cell_284(c_kv: np.ndarray, k_r: np.ndarray) -> bytes:
    """Pack (c_KV [384], k_R [64]) into exact 284-byte `MlaKvCell284` binary layout."""
    c_kv = np.asarray(c_kv, dtype=np.float32).reshape(12, 32)
    k_r = np.asarray(k_r, dtype=np.float32).reshape(2, 32)

    c_amax = np.max(np.abs(c_kv), axis=1)
    c_d = (c_amax / 7.0).astype(np.float16)
    c_inv = np.where(c_d.astype(np.float32) > 0.0, 1.0 / c_d.astype(np.float32), 0.0)
    c_q = (np.clip(np.rint(c_kv * c_inv[:, None]), -8, 7).astype(np.int32) + 8).astype(np.uint8)
    c_g = c_q.reshape(12, 4, 8)
    c_qs = (c_g[:, :, :4] | (c_g[:, :, 4:] << 4)).reshape(192)

    r_amax = np.max(np.abs(k_r), axis=1)
    r_d = (r_amax / 127.0).astype(np.float16)
    r_inv = np.where(r_d.astype(np.float32) > 0.0, 1.0 / r_d.astype(np.float32), 0.0)
    r_q = np.clip(np.rint(k_r * r_inv[:, None]), -127, 127).astype(np.int8).view(np.uint8).reshape(64)

    blob = c_qs.tobytes() + c_d.tobytes() + r_q.tobytes() + r_d.tobytes()
    assert len(blob) == MLA_CELL_BYTES
    return blob


def unpack_mla_kv_cell_284(blob: bytes) -> Tuple[np.ndarray, np.ndarray]:
    assert len(blob) == MLA_CELL_BYTES
    c_qs = np.frombuffer(blob, dtype=np.uint8, count=192, offset=0).reshape(12, 4, 4)
    c_d = np.frombuffer(blob, dtype=np.float16, count=12, offset=192).astype(np.float32)
    r_qs = np.frombuffer(blob, dtype=np.int8, count=64, offset=216).reshape(2, 32).astype(np.float32)
    r_d = np.frombuffer(blob, dtype=np.float16, count=2, offset=280).astype(np.float32)

    lo = (c_qs & 0x0F).astype(np.int32) - 8
    hi = ((c_qs >> 4) & 0x0F).astype(np.int32) - 8
    c_kv = (np.concatenate([lo, hi], axis=-1).reshape(12, 32).astype(np.float32) * c_d[:, None]).reshape(384)
    k_r = (r_qs * r_d[:, None]).reshape(64)
    return c_kv, k_r


# ---------------------------------------------------------------------------
# 2. Runnable Track2_BNL_MicroLoop_Full Reference Engine
# ---------------------------------------------------------------------------


def _rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x * (1.0 / math.sqrt(float(np.mean(x * x)) + eps))


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(x - m)
    return e / float(np.sum(e))


class InklingBnlModel:
    """Runnable Track2_BNL_MicroLoop_Full model supporting exact FP32 & packed Tile-SoA32 DP4A modes."""

    def __init__(self, cfg: InklingBnlConfig, seed: int = 104) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        d = cfg.d_model
        d_ff = cfg.d_ff_exp
        r_m = cfg.micro_ffn_dim
        r_d = cfg.moe_delta_rank
        d_c = cfg.kv_lora_rank
        d_r = cfg.qk_rope_head_dim
        n_h = cfg.n_heads_q
        n_e = cfg.n_experts

        self.layers: List[Dict[str, Any]] = []
        for l_idx in range(cfg.phys_layers):
            is_core = cfg.loop_start <= l_idx < cfg.loop_end
            sc = 0.70 if is_core else 1.0
            layer: Dict[str, Any] = {
                "is_core": is_core,
                "is_full_attn": (l_idx % cfg.full_attn_interval == cfg.full_attn_interval - 1),
                # Cross-Loop Shared MLA factored projections
                "W_q_abs": (rng.standard_normal((n_h * d_c, d)) * (0.04 * sc)).astype(np.float32),
                "W_q_rope": (rng.standard_normal((n_h * d_r, d)) * (0.04 * sc)).astype(np.float32),
                "W_dkv": (rng.standard_normal((d_c, d)) * (0.06 * sc)).astype(np.float32),
                "W_kr": (rng.standard_normal((d_r, d)) * (0.06 * sc)).astype(np.float32),
                "W_uv_o": (rng.standard_normal((d, n_h * d_c)) * (0.03 * sc)).astype(np.float32),
                # Router
                "W_router": (rng.standard_normal((n_e, d)) * 0.25).astype(np.float32),
                # Native Shared-Basis + Low-Rank Delta MoE (r=128)
                "B_gate": (rng.standard_normal((d_ff, d)) * (0.05 * sc)).astype(np.float32),
                "B_up": (rng.standard_normal((d_ff, d)) * (0.05 * sc)).astype(np.float32),
                "B_down": (rng.standard_normal((d, d_ff)) * (0.05 * sc)).astype(np.float32),
                "V_gate": (rng.standard_normal((n_e, r_d, d)) * (0.025 * sc)).astype(np.float32),
                "U_gate": (rng.standard_normal((n_e, d_ff, r_d)) * (0.025 * sc)).astype(np.float32),
                "V_up": (rng.standard_normal((n_e, r_d, d)) * (0.025 * sc)).astype(np.float32),
                "U_up": (rng.standard_normal((n_e, d_ff, r_d)) * (0.025 * sc)).astype(np.float32),
                "V_down": (rng.standard_normal((n_e, r_d, d_ff)) * (0.025 * sc)).astype(np.float32),
                "U_down": (rng.standard_normal((n_e, d, r_d)) * (0.025 * sc)).astype(np.float32),
            }
            if is_core:
                layer["m_gate"] = (rng.standard_normal((r_m, d)) * 0.04).astype(np.float32)
                layer["m_up"] = (rng.standard_normal((r_m, d)) * 0.04).astype(np.float32)
                layer["m_down"] = (rng.standard_normal((d, r_m)) * 0.04).astype(np.float32)
                layer["m_film"] = (1.0 + rng.standard_normal((cfg.micro_loop_steps, d)) * 0.05).astype(np.float32)

            # Pack binary Tile-SoA32 Q4_0 weights matching kernels/inkling_bnl_microloop.cuh
            layer["soa"] = {
                "W_q_abs": pack_tile_soa32_q4_0(layer["W_q_abs"]),
                "W_q_rope": pack_tile_soa32_q4_0(layer["W_q_rope"]),
                "W_dkv": pack_tile_soa32_q4_0(layer["W_dkv"]),
                "W_kr": pack_tile_soa32_q4_0(layer["W_kr"]),
                "W_uv_o": pack_tile_soa32_q4_0(layer["W_uv_o"]),
                "B_gate": pack_tile_soa32_q4_0(layer["B_gate"]),
                "B_up": pack_tile_soa32_q4_0(layer["B_up"]),
                "B_down": pack_tile_soa32_q4_0(layer["B_down"]),
                "V_gate": [pack_tile_soa32_q4_0(layer["V_gate"][e]) for e in range(n_e)],
                "U_gate": [pack_tile_soa32_q4_0(layer["U_gate"][e]) for e in range(n_e)],
                "V_up": [pack_tile_soa32_q4_0(layer["V_up"][e]) for e in range(n_e)],
                "U_up": [pack_tile_soa32_q4_0(layer["U_up"][e]) for e in range(n_e)],
                "V_down": [pack_tile_soa32_q4_0(layer["V_down"][e]) for e in range(n_e)],
                "U_down": [pack_tile_soa32_q4_0(layer["U_down"][e]) for e in range(n_e)],
            }
            if is_core:
                layer["soa"]["m_gate"] = pack_tile_soa32_q4_0(layer["m_gate"])
                layer["soa"]["m_up"] = pack_tile_soa32_q4_0(layer["m_up"])
                layer["soa"]["m_down"] = pack_tile_soa32_q4_0(layer["m_down"])
            self.layers.append(layer)

        # Output LM head + Exact 2-Stage SVD-INT8 Shortlist factors
        V = cfg.vocab_size
        U_raw = np.linalg.qr(rng.standard_normal((V, d)))[0].astype(np.float32)
        V_raw = np.linalg.qr(rng.standard_normal((d, d)))[0].astype(np.float32)
        sv = (1.0 / (np.arange(1, d + 1, dtype=np.float32) ** 1.1)) * 10.0
        W_head = ((U_raw * sv[None, :]) @ V_raw.T).astype(np.float32)
        self.W_head_blob = pack_tile_soa32_q8_0(W_head)
        self.W_head = unpack_tile_soa32_q8_0(self.W_head_blob, V, d)

        u, s, vt = np.linalg.svd(self.W_head, full_matrices=False)
        r_svd = cfg.lm_head_svd_rank
        self.V_head_basis = vt[:r_svd, :].T.astype(np.float32)  # [d, r_svd]
        U_proj = (u[:, :r_svd] * s[:r_svd]).astype(np.float32)
        self.U_head_blob = pack_tile_soa32_q8_0(U_proj)
        self.U_head_q = unpack_tile_soa32_q8_0(self.U_head_blob, V, r_svd)
        self.rho_head = np.linalg.norm(self.W_head - self.U_head_q @ self.V_head_basis.T, axis=1).astype(np.float32)

    def exact_2stage_lm_head(self, h_norm: np.ndarray) -> Tuple[np.ndarray, int, int]:
        """Exact 2-Stage SVD-INT8 LM-Head returning (top5_ids, exact_rows_checked, fallback_triggered)."""
        M = self.cfg.lm_head_shortlist_m
        z = self.V_head_basis.T @ h_norm
        h_perp = float(np.linalg.norm(h_norm - self.V_head_basis @ z))
        approx = self.U_head_q @ z
        ub = approx + self.rho_head * h_perp

        cand = np.argpartition(approx, -M)[-M:]
        exact_cand = self.W_head[cand] @ h_norm
        thresh = float(np.partition(exact_cand, -5)[-5])
        mask = np.zeros(self.cfg.vocab_size, dtype=bool)
        mask[cand] = True
        extra = np.where((~mask) & (ub >= thresh - 1e-6))[0]
        if len(extra) > 0:
            all_ids = np.concatenate([cand, extra])
            all_sc = np.concatenate([exact_cand, self.W_head[extra] @ h_norm])
            fb = 1
        else:
            all_ids = cand
            all_sc = exact_cand
            fb = 0
        order = np.argsort(all_sc)[-5:][::-1]
        return all_ids[order], len(all_ids), fb

    def forward_sequence(
        self,
        H_in: np.ndarray,
        *,
        use_soa32_dp4a: bool = True,
        adaptive_gate: bool = True,
        nucleus_routing: bool = True,
        apply_aitken: bool = True,
    ) -> Dict[str, Any]:
        """Run single-stream (B=1) causal autoregressive forward pass over H_in [seq_len, d_model]."""
        cfg = self.cfg
        seq_len = H_in.shape[0]
        d = cfg.d_model
        d_ff = cfg.d_ff_exp
        d_c = cfg.kv_lora_rank
        d_r = cfg.qk_rope_head_dim
        n_h = cfg.n_heads_q
        inv_sqrt_d = 1.0 / math.sqrt(float(d_c + d_r))

        # 1 shared physical MLA KV bank per physical layer (Zero KV inconsistency on early exit!)
        C_banks = [np.zeros((seq_len, d_c), dtype=np.float32) for _ in range(cfg.phys_layers)]
        R_banks = [np.zeros((seq_len, d_r), dtype=np.float32) for _ in range(cfg.phys_layers)]
        logits_all = np.zeros((seq_len, cfg.vocab_size), dtype=np.float32)
        k_macro_hist: List[int] = []
        k_exp_hist: List[int] = []
        shortlist_top1_exact = 0
        shortlist_rows_tot = 0

        def mv(L: Dict[str, Any], key: str, x: np.ndarray) -> np.ndarray:
            if use_soa32_dp4a:
                w_mat = L[key]
                return dp4a_soa32_q4_0_gemv(L["soa"][key], w_mat.shape[0], w_mat.shape[1], x)
            return L[key] @ x

        def mv_exp(L: Dict[str, Any], key: str, e: int, x: np.ndarray) -> np.ndarray:
            if use_soa32_dp4a:
                w_mat = L[key][e]
                return dp4a_soa32_q4_0_gemv(L["soa"][key][e], w_mat.shape[0], w_mat.shape[1], x)
            return L[key][e] @ x

        def run_layer(l_idx: int, t: int, h: np.ndarray, loop_k: int, write_kv: bool) -> Tuple[np.ndarray, set[int]]:
            L = self.layers[l_idx]
            x = _rmsnorm(h)

            # 1. Cross-Loop Shared MLA Attention (Loop 1 computes & packs c_KV, k_R once)
            q_abs = mv(L, "W_q_abs", x).reshape(n_h, d_c)
            q_rope = mv(L, "W_q_rope", x).reshape(n_h, d_r)
            if write_kv:
                c_t = mv(L, "W_dkv", x)
                r_t = mv(L, "W_kr", x)
                if use_soa32_dp4a and d_c == 384 and d_r == 64:
                    c_t, r_t = unpack_mla_kv_cell_284(pack_mla_kv_cell_284(c_t, r_t))
                C_banks[l_idx][t] = c_t
                R_banks[l_idx][t] = r_t

            t0 = 0 if L["is_full_attn"] else max(0, t + 1 - cfg.sliding_window)
            C_win = C_banks[l_idx][t0 : t + 1]
            R_win = R_banks[l_idx][t0 : t + 1]
            scores = (q_abs @ C_win.T + q_rope @ R_win.T) * inv_sqrt_d
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            o_abs = (probs @ C_win).reshape(n_h * d_c)
            h = h + 0.35 * mv(L, "W_uv_o", o_abs)

            # 2. On-Chip Depth-First M=3 Micro-Loop Refinement Cell (core layers only; 0B GDDR5 on m=1,2!)
            if L["is_core"]:
                for m in range(cfg.micro_loop_steps):
                    xm = _rmsnorm(h) * L["m_film"][m]
                    zm = _silu(mv(L, "m_gate", xm)) * mv(L, "m_up", xm)
                    h = h + 0.12 * mv(L, "m_down", zm)

            # 3. Dynamic Nucleus Top-k + Shared-Basis Low-Rank Delta MoE (exact algebraic commutation)
            x2 = _rmsnorm(h)
            r_logits = L["W_router"] @ x2
            top_ids = np.argsort(r_logits)[-cfg.top_k_max :][::-1]
            top_p = _softmax(r_logits[top_ids])
            if nucleus_routing:
                csum = np.cumsum(top_p)
                k_sel = int(np.searchsorted(csum, cfg.nucleus_p_thresh) + 1)
                k_sel = max(cfg.top_k_min, min(cfg.top_k_max, k_sel))
                while k_sel < cfg.top_k_max and (top_p[k_sel] / max(float(top_p[0]), 1e-8)) > cfg.nucleus_margin_guard:
                    k_sel += 1
                sel_ids = top_ids[:k_sel]
                sel_w = top_p[:k_sel]
                sel_w = sel_w / float(np.sum(sel_w))
            else:
                sel_ids = top_ids
                sel_w = top_p
            k_exp_hist.append(len(sel_ids))

            bg = mv(L, "B_gate", x2)
            bu = mv(L, "B_up", x2)
            z_sum = np.zeros(d_ff, dtype=np.float32)
            delta_down = np.zeros(d, dtype=np.float32)
            for e_id, w_e in zip(sel_ids, sel_w):
                e_i = int(e_id)
                g_e = bg + mv_exp(L, "U_gate", e_i, mv_exp(L, "V_gate", e_i, x2))
                u_e = bu + mv_exp(L, "U_up", e_i, mv_exp(L, "V_up", e_i, x2))
                z_e = _silu(g_e) * u_e
                z_sum += float(w_e) * z_e
                delta_down += float(w_e) * mv_exp(L, "U_down", e_i, mv_exp(L, "V_down", e_i, z_e))
            moe_out = mv(L, "B_down", z_sum) + delta_down
            step = (0.50 ** loop_k) if L["is_core"] else 0.50
            return h + step * moe_out, set(sel_ids.tolist())

        for t in range(seq_len):
            h = H_in[t].astype(np.float32).copy()
            for l in range(cfg.entry_layers):
                h, _ = run_layer(l, t, h, 0, write_kv=True)

            h_hist = [h.copy()]
            prev_routes: List[set[int]] | None = None
            loops_run = 0
            for k in range(cfg.macro_loop_max):
                curr_routes: List[set[int]] = []
                for l in range(cfg.loop_start, cfg.loop_end):
                    h, rset = run_layer(l, t, h, k, write_kv=(k == 0))
                    curr_routes.append(rset)
                loops_run = k + 1
                h_hist.append(h.copy())

                # Stabilized Channelwise Aitken Delta^2 after loop 2 (k == 1)
                if apply_aitken and k == 1:
                    r0 = h_hist[1] - h_hist[0]
                    r1 = h_hist[2] - h_hist[1]
                    dr = r1 - r0
                    lam = (0.02 * float(np.max(np.abs(r0)))) ** 2 + 1e-12
                    alpha = np.clip((-r1 * dr) / (dr * dr + lam), 0.0, cfg.aitken_alpha_max)
                    h = h + cfg.aitken_beta * alpha * r1

                if adaptive_gate and k < cfg.macro_loop_max - 1:
                    delta_k = float(np.linalg.norm(h - h_hist[-2]) / (np.linalg.norm(h) + 1e-6))
                    if prev_routes is not None:
                        jacc = float(
                            np.mean([
                                len(a & b) / max(1, len(a | b))
                                for a, b in zip(prev_routes, curr_routes)
                            ])
                        )
                    else:
                        jacc = 1.0
                    probe = self.W_head @ _rmsnorm(h)
                    top2 = np.partition(probe, -2)[-2:]
                    margin = float(top2[1] - top2[0])
                    tau_h = cfg.tau_h_loop1 if k == 0 else cfg.tau_h_loop2
                    tau_m = cfg.tau_margin_loop1 if k == 0 else cfg.tau_margin_loop2
                    if delta_k < tau_h and jacc >= cfg.tau_jaccard and margin > tau_m:
                        break
                prev_routes = curr_routes

            k_macro_hist.append(loops_run)
            for l in range(cfg.loop_end, cfg.phys_layers):
                h, _ = run_layer(l, t, h, 0, write_kv=True)

            h_final = _rmsnorm(h)
            full_logits = self.W_head @ h_final
            logits_all[t] = full_logits

            top5_sl, rows_checked, _ = self.exact_2stage_lm_head(h_final)
            shortlist_rows_tot += rows_checked
            if int(top5_sl[0]) == int(np.argmax(full_logits)):
                shortlist_top1_exact += 1

        return {
            "logits": logits_all,
            "k_macro_eff": float(np.mean(k_macro_hist)),
            "k_exp_eff": float(np.mean(k_exp_hist)),
            "shortlist_top1_exact_pct": 100.0 * shortlist_top1_exact / max(1, seq_len),
            "shortlist_avg_rows": shortlist_rows_tot / max(1, seq_len),
        }


# ---------------------------------------------------------------------------
# 3. Production VRAM & Active-Byte Accounting + Valid GGUF v3 Binary Exporter
# ---------------------------------------------------------------------------


def compute_production_budget(cfg: InklingBnlConfig = InklingBnlConfig(), ctx: int = 8192) -> Dict[str, float]:
    """Exact byte budget for Track2_BNL_MicroLoop_Full matching `gp104_loop_accel_sim.py`."""
    mib = 1024.0 * 1024.0
    # Tile-SoA32 Q4_0 = 576 B / 1024 weights = 0.5625 B/weight; Q6_K = 210 B / 256 = 0.8203125 B/weight
    b_q4 = SOA32_Q4_0_TILE_BYTES / 1024.0
    b_q6 = 210.0 / 256.0

    # Micro-loop cell per core layer (8 layers)
    micro_ffn_mib = (3 * cfg.d_model * cfg.micro_ffn_dim * b_q4) / mib  # 1.1865 MiB
    micro_rec_adapter_mib = (306.0 + 184.8) / 1024.0  # 0.479 MiB
    micro_cell_mib = micro_ffn_mib + micro_rec_adapter_mib

    # Shared-Basis + Low-Rank Delta MoE across all 16 physical layers
    w_base_per_l_mib = (3 * cfg.d_model * cfg.d_ff_exp * b_q6) / mib  # 6.17 MiB
    delta_per_exp_mib = (
        (2 * (cfg.d_model + cfg.d_ff_exp) * cfg.moe_delta_rank + (cfg.d_ff_exp + cfg.d_model) * cfg.moe_delta_rank)
        * b_q4
    ) / mib  # 0.7119 MiB/expert
    experts_vram_mib = cfg.phys_layers * (w_base_per_l_mib + cfg.n_experts * delta_per_exp_mib)

    # MLA dense per layer (16 layers) + 8 core micro-cells
    mla_dense_per_l_mib = 9.60
    dense_vram_mib = cfg.phys_layers * mla_dense_per_l_mib + cfg.core_layers * micro_cell_mib

    # 2-Stage SVD-INT8 LM Head (r=96 Q8_0 Stage-1 + full Q6_K Stage-2)
    head_s1_mib = (cfg.vocab_size * cfg.lm_head_svd_rank * (SOA32_Q8_0_TILE_BYTES / 1024.0)) / mib
    head_s2_mib = (cfg.vocab_size * cfg.d_model * b_q6) / mib
    head_vram_mib = head_s1_mib + head_s2_mib

    # Cross-Loop Shared MLA-384+64 KV (4 full + 12 SWA-1024 physical banks, 284 B/cell) + 15 MiB conv state
    n_full = cfg.phys_layers // cfg.full_attn_interval
    n_swa = cfg.phys_layers - n_full
    kv_vram_mib = ((n_full * ctx + n_swa * min(ctx, cfg.sliding_window)) * MLA_CELL_BYTES) / mib + 15.0
    runtime_mib = 420.0
    total_vram_mib = dense_vram_mib + experts_vram_mib + head_vram_mib + kv_vram_mib + runtime_mib

    return {
        "micro_ffn_mib": round(micro_ffn_mib, 4),
        "micro_cell_l2_mib": round(micro_cell_mib, 3),
        "dense_vram_mib": round(dense_vram_mib, 1),
        "experts_vram_mib": round(experts_vram_mib, 1),
        "head_vram_mib": round(head_vram_mib, 1),
        "kv_vram_8k_mib": round(kv_vram_mib, 1),
        "runtime_vram_mib": runtime_mib,
        "total_vram_8k_mib": round(total_vram_mib, 1),
        "wddm_margin_vs_6756_mib": round(6756.0 - total_vram_mib, 1),
    }


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def export_inkling_bnl_gguf(
    out_path: Path,
    cfg: InklingBnlConfig = InklingBnlConfig(),
    *,
    header_only_descriptors: bool = True,
) -> Path:
    """Write a valid GGUF v3 binary for `general.architecture = "inkling2_bnl"`.

    Readable directly by `interface/server/ggufMeta.js` (`readGgufMeta` + `planInklingBnlLaunch`).
    When `header_only_descriptors=True`, emits exact production tensor descriptors (2,552 MiB
    VRAM footprint) without writing multi-GiB dummy zero payloads on disk.
    """
    p = "inkling2_bnl."
    kv_items: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "inkling2_bnl"),
        ("general.name", GGUF_TYPE_STRING, "Inkling-2-Mini-BNL-MicroLoop"),
        ("general.size_label", GGUF_TYPE_STRING, "16L-4+8+4-M3-SBDelta128-MLA384"),
        (p + "block_count", GGUF_TYPE_UINT32, cfg.phys_layers),
        (p + "embedding_length", GGUF_TYPE_UINT32, cfg.d_model),
        (p + "feed_forward_length", GGUF_TYPE_UINT32, cfg.d_ff_exp),
        (p + "expert_count", GGUF_TYPE_UINT32, cfg.n_experts),
        (p + "expert_used_count", GGUF_TYPE_UINT32, cfg.top_k_max),
        (p + "expert_feed_forward_length", GGUF_TYPE_UINT32, cfg.d_ff_exp),
        (p + "attention.head_count", GGUF_TYPE_UINT32, cfg.n_heads_q),
        (p + "attention.head_count_kv", GGUF_TYPE_UINT32, 1),  # Unified MLA latent KV
        (p + "attention.key_length", GGUF_TYPE_UINT32, cfg.kv_lora_rank + cfg.qk_rope_head_dim),
        (p + "attention.value_length", GGUF_TYPE_UINT32, cfg.kv_lora_rank),
        (p + "attention.kv_lora_rank", GGUF_TYPE_UINT32, cfg.kv_lora_rank),
        (p + "attention.qk_rope_head_dim", GGUF_TYPE_UINT32, cfg.qk_rope_head_dim),
        (p + "attention.kv_shared_across_loops", GGUF_TYPE_BOOL, True),
        (p + "attention.sliding_window", GGUF_TYPE_UINT32, cfg.sliding_window),
        (p + "attention.full_attention_interval", GGUF_TYPE_UINT32, cfg.full_attn_interval),
        (p + "context_length", GGUF_TYPE_UINT32, cfg.context_length),
        (p + "loop.start", GGUF_TYPE_UINT32, cfg.loop_start),
        (p + "loop.end", GGUF_TYPE_UINT32, cfg.loop_end),
        (p + "loop.count", GGUF_TYPE_UINT32, cfg.macro_loop_max),
        (p + "micro_loop.count", GGUF_TYPE_UINT32, cfg.micro_loop_steps),
        (p + "micro_loop.ffn_length", GGUF_TYPE_UINT32, cfg.micro_ffn_dim),
        (p + "moe.delta_rank", GGUF_TYPE_UINT32, cfg.moe_delta_rank),
        (p + "moe.nucleus_p", GGUF_TYPE_FLOAT32, cfg.nucleus_p_thresh),
        (p + "lm_head.svd_rank", GGUF_TYPE_UINT32, cfg.lm_head_svd_rank),
    ]

    # Exact tensor table matching Track2_BNL_MicroLoop_Full (~2,130 MiB GPU weights + 469 MiB CPU emb)
    tensors: List[Tuple[str, Sequence[int], int]] = [
        ("token_embd.weight", (cfg.d_model, cfg.vocab_size), GGML_TYPE_Q8_0),
        ("output.weight", (cfg.d_model, cfg.vocab_size), GGML_TYPE_Q6_K),
        ("output.svd_u.weight", (cfg.lm_head_svd_rank, cfg.vocab_size), GGML_TYPE_Q8_0),
        ("output.svd_v.weight", (cfg.d_model, cfg.lm_head_svd_rank), GGML_TYPE_Q8_0),
        ("output.svd_rho.weight", (cfg.vocab_size,), GGML_TYPE_F16),
    ]
    for l in range(cfg.phys_layers):
        tensors.extend([
            (f"blk.{l}.attn_q_a.weight", (cfg.d_model, 768), GGML_TYPE_Q4_0),
            (f"blk.{l}.attn_q_b.weight", (768, cfg.n_heads_q * 192), GGML_TYPE_Q4_0),
            (f"blk.{l}.attn_kv_a_mqa.weight", (cfg.d_model, cfg.kv_lora_rank + cfg.qk_rope_head_dim), GGML_TYPE_Q6_K),
            (f"blk.{l}.attn_kv_b.weight", (cfg.kv_lora_rank, cfg.n_heads_q * 256), GGML_TYPE_Q4_0),
            (f"blk.{l}.attn_output.weight", (cfg.n_heads_q * 128, cfg.d_model), GGML_TYPE_Q4_0),
            (f"blk.{l}.ffn_gate_inp.weight", (cfg.d_model, cfg.n_experts), GGML_TYPE_F16),
            # Shared basis (read 1x/layer across all active experts!)
            (f"blk.{l}.ffn_gate_base.weight", (cfg.d_model, cfg.d_ff_exp), GGML_TYPE_Q6_K),
            (f"blk.{l}.ffn_up_base.weight", (cfg.d_model, cfg.d_ff_exp), GGML_TYPE_Q6_K),
            (f"blk.{l}.ffn_down_base.weight", (cfg.d_ff_exp, cfg.d_model), GGML_TYPE_Q6_K),
            # Native Low-Rank Expert Deltas (r=128, Tile-SoA32 Q4_0)
            (f"blk.{l}.ffn_gate_u_exps.weight", (cfg.moe_delta_rank, cfg.d_ff_exp, cfg.n_experts), GGML_TYPE_Q4_0),
            (f"blk.{l}.ffn_gate_v_exps.weight", (cfg.d_model, cfg.moe_delta_rank, cfg.n_experts), GGML_TYPE_Q4_0),
            (f"blk.{l}.ffn_up_u_exps.weight", (cfg.moe_delta_rank, cfg.d_ff_exp, cfg.n_experts), GGML_TYPE_Q4_0),
            (f"blk.{l}.ffn_up_v_exps.weight", (cfg.d_model, cfg.moe_delta_rank, cfg.n_experts), GGML_TYPE_Q4_0),
            (f"blk.{l}.ffn_down_u_exps.weight", (cfg.moe_delta_rank, cfg.d_model, cfg.n_experts), GGML_TYPE_Q4_0),
            (f"blk.{l}.ffn_down_v_exps.weight", (cfg.d_ff_exp, cfg.moe_delta_rank, cfg.n_experts), GGML_TYPE_Q4_0),
        ])
        if cfg.loop_start <= l < cfg.loop_end:
            tensors.extend([
                (f"blk.{l}.micro_gate.weight", (cfg.d_model, cfg.micro_ffn_dim), GGML_TYPE_Q4_0),
                (f"blk.{l}.micro_up.weight", (cfg.d_model, cfg.micro_ffn_dim), GGML_TYPE_Q4_0),
                (f"blk.{l}.micro_down.weight", (cfg.micro_ffn_dim, cfg.d_model), GGML_TYPE_Q4_0),
                (f"blk.{l}.micro_film.weight", (cfg.d_model, cfg.micro_loop_steps), GGML_TYPE_F16),
            ])

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for k, t, v in kv_items:
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", t)
        if t == GGUF_TYPE_STRING:
            buf += _pack_gguf_str(str(v))
        elif t == GGUF_TYPE_UINT32:
            buf += struct.pack("<I", int(v))
        elif t == GGUF_TYPE_FLOAT32:
            buf += struct.pack("<f", float(v))
        elif t == GGUF_TYPE_BOOL:
            buf += struct.pack("<B", 1 if v else 0)

    type_info = {
        GGML_TYPE_F32: (1, 4),
        GGML_TYPE_F16: (1, 2),
        GGML_TYPE_Q4_0: (32, 18),
        GGML_TYPE_Q8_0: (32, 34),
        GGML_TYPE_Q4_K: (256, 144),
        GGML_TYPE_Q6_K: (256, 210),
    }
    offset = 0
    for name, dims, ttype in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        n_elems = 1
        for dim in dims:
            buf += struct.pack("<Q", int(dim))
            n_elems *= int(dim)
        buf += struct.pack("<IQ", ttype, offset)
        bs, tb = type_info[ttype]
        nbytes = math.ceil(n_elems / bs) * tb
        offset = ((offset + nbytes + 31) // 32) * 32

    # Pad to 32-byte alignment
    while len(buf) % 32 != 0:
        buf.append(0)
    if not header_only_descriptors:
        buf += bytes(offset)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return out_path


def run_scaled_parity_check(seed: int = 104) -> Dict[str, Any]:
    """Run scaled Track2_BNL_MicroLoop_Full forward pass comparing FP32 vs packed Tile-SoA32 DP4A."""
    cfg = InklingBnlConfig(
        entry_layers=2,
        core_layers=2,
        exit_layers=2,
        macro_loop_max=3,
        micro_loop_steps=3,
        micro_ffn_dim=64,
        d_model=128,
        d_ff_exp=96,
        n_experts=16,
        top_k_max=4,
        top_k_min=2,
        moe_delta_rank=32,
        n_heads_q=4,
        head_dim=32,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
        sliding_window=32,
        full_attn_interval=2,
        vocab_size=512,
        lm_head_svd_rank=32,
        lm_head_shortlist_m=64,
        tau_h_loop1=0.35,
        tau_h_loop2=0.45,
        tau_jaccard=0.50,
        tau_margin_loop1=2.0,
        tau_margin_loop2=1.2,
    )
    model = InklingBnlModel(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    seq_len = 24
    # Build realistic token embeddings with clear target directions
    targets = rng.integers(0, cfg.vocab_size, size=seq_len)
    H_in = np.empty((seq_len, cfg.d_model), dtype=np.float32)
    for t in range(seq_len):
        wt = model.W_head[targets[t]]
        wt = wt / (np.linalg.norm(wt) + 1e-8)
        bg = rng.standard_normal(cfg.d_model).astype(np.float32)
        bg = bg / (np.linalg.norm(bg) + 1e-8)
        H_in[t] = (0.72 * wt + 0.69 * bg) * math.sqrt(cfg.d_model)

    ref = model.forward_sequence(
        H_in, use_soa32_dp4a=False, adaptive_gate=False, nucleus_routing=False, apply_aitken=False
    )
    zero_skip = model.forward_sequence(
        H_in, use_soa32_dp4a=True, adaptive_gate=False, nucleus_routing=False, apply_aitken=False
    )
    full_bnl = model.forward_sequence(
        H_in, use_soa32_dp4a=True, adaptive_gate=True, nucleus_routing=True, apply_aitken=True
    )

    def metrics(test_logits: np.ndarray) -> Tuple[float, float, float]:
        r = ref["logits"]
        cos = float(np.mean(
            np.sum(r * test_logits, axis=-1)
            / (np.linalg.norm(r, axis=-1) * np.linalg.norm(test_logits, axis=-1) + 1e-12)
        ))
        pr = np.exp(r - r.max(axis=-1, keepdims=True))
        pr /= pr.sum(axis=-1, keepdims=True)
        pt = np.exp(test_logits - test_logits.max(axis=-1, keepdims=True))
        pt /= pt.sum(axis=-1, keepdims=True)
        kl = float(np.mean(np.sum(np.clip(pr, 1e-8, 1.0) * np.log(np.clip(pr, 1e-8, 1.0) / np.clip(pt, 1e-8, 1.0)), axis=-1)))
        top1 = 100.0 * float(np.mean(np.argmax(r, axis=-1) == np.argmax(test_logits, axis=-1)))
        return cos, kl, top1

    z_cos, z_kl, z_t1 = metrics(zero_skip["logits"])
    f_cos, f_kl, f_t1 = metrics(full_bnl["logits"])

    return {
        "zero_skip_soa32": {
            "cosine": round(z_cos, 5),
            "kl_nats": round(z_kl, 5),
            "top1_pct": round(z_t1, 1),
            "shortlist_exact_pct": round(zero_skip["shortlist_top1_exact_pct"], 2),
        },
        "full_bnl_adaptive": {
            "cosine": round(f_cos, 5),
            "kl_nats": round(f_kl, 5),
            "top1_pct": round(f_t1, 1),
            "k_macro_eff": round(full_bnl["k_macro_eff"], 2),
            "k_exp_eff": round(full_bnl["k_exp_eff"], 2),
            "shortlist_exact_pct": round(full_bnl["shortlist_top1_exact_pct"], 2),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Inkling-BNL (Track2_BNL_MicroLoop_Full) Reference & GGUF Tool")
    ap.add_argument("--verify-parity", action="store_true", help="Run scaled FP32 vs Tile-SoA32 DP4A parity check")
    ap.add_argument("--production-budget", action="store_true", help="Print GP104 8 GiB VRAM budget")
    ap.add_argument("--emit-gguf", type=Path, default=None, help="Emit a valid inkling2_bnl GGUF v3 header file")
    args = ap.parse_args()

    if args.production_budget or (not args.verify_parity and not args.emit_gguf):
        print("=== Track2_BNL_MicroLoop_Full Production GP104 Budget ===")
        print(json.dumps(compute_production_budget(), indent=2))
    if args.verify_parity or (not args.production_budget and not args.emit_gguf):
        print("\n=== Scaled End-to-End Parity (FP32 vs Binary Tile-SoA32 DP4A) ===")
        print(json.dumps(run_scaled_parity_check(), indent=2))
    if args.emit_gguf:
        p = export_inkling_bnl_gguf(args.emit_gguf)
        print(f"\n[OK] Exported GGUF v3: {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
