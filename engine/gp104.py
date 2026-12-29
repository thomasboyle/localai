"""GP104 (sm_61, 8 GiB VRAM) Binary Pack Exporter, VRAM Planner, and __dp4a Parity Simulator.

Produces 32-byte GDDR5-sector-aligned `NXGP` binary packs readable directly by
`kernels/nexus_gp104.cuh` on NVIDIA Pascal GPUs (GTX 1070 / 1070 Ti / 1080).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import struct
from typing import Any
import numpy as np

from .embeddings import quantize_int8


PACK_MAGIC = 0x5047584E  # "NXGP" little-endian
PACK_VERSION = 1
SECTOR_BYTES = 32
HEADER_FMT = "<16I"
HEADER_BYTES = struct.calcsize(HEADER_FMT)
assert HEADER_BYTES == 64 and HEADER_BYTES % SECTOR_BYTES == 0


@dataclass
class GP104VRAMPlan:
    total_vram_mib: float
    wddm_reserve_mib: float
    usable_vram_mib: float
    tiny_core_mib: float
    tiny_core_state_mib: float
    int8_vectors_mib: float
    fast_memory_mib: float
    micro_loras_mib: float
    epistemic_net_mib: float
    engine_total_mib: float
    headroom_mib: float
    fits_100pct_vram: bool
    est_raw_tok_per_s: float
    est_parallel_tok_per_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_gp104_vram(
    *,
    tiny_core_params_b: float = 1.5,
    quant_bits: float = 4.5,
    context_tokens: int = 16384,
    num_vectors: int = 50_000,
    dim: int = 384,
    num_micro_loras: int = 32,
    lora_rank: int = 8,
    total_vram_mib: float = 8192.0,
    wddm_reserve_mib: float = 768.0,
    gp104_bw_gbps: float = 256.0,
    parallel_multiplier: float = 3.0,
) -> GP104VRAMPlan:
    """Compute exact 8 GiB GP104 VRAM residency & bandwidth-roofline throughput for NEXUS."""
    mib = 1024.0 * 1024.0
    tiny_core_mib = (tiny_core_params_b * 1e9 * (quant_bits / 8.0)) / mib
    # Compact KV/recurrent state for a tiny 0.5B-1.5B backbone (~18 KiB/token in Q8_0 GQA)
    tiny_core_state_mib = (context_tokens * 18_432.0) / mib
    int8_vectors_mib = (num_vectors * (dim + 4)) / mib
    fast_memory_mib = (dim * dim * 4) / mib
    micro_loras_mib = (num_micro_loras * (2 * lora_rank * dim + dim) * 4) / mib
    epistemic_net_mib = (838 * 4) / mib

    engine_total = tiny_core_mib + tiny_core_state_mib + int8_vectors_mib + fast_memory_mib + micro_loras_mib + epistemic_net_mib
    usable = total_vram_mib - wddm_reserve_mib
    headroom = usable - engine_total

    # Roofline decode tok/s on GP104 GDDR5 (80% achievable sustained memory bandwidth)
    eff_bw_mib_s = (gp104_bw_gbps * 0.80 * 1e9) / mib
    bytes_per_step_mib = max(1.0, tiny_core_mib + 0.15 * tiny_core_state_mib)
    raw_tps = eff_bw_mib_s / bytes_per_step_mib
    par_tps = raw_tps * parallel_multiplier

    return GP104VRAMPlan(
        total_vram_mib=round(total_vram_mib, 1),
        wddm_reserve_mib=round(wddm_reserve_mib, 1),
        usable_vram_mib=round(usable, 1),
        tiny_core_mib=round(tiny_core_mib, 2),
        tiny_core_state_mib=round(tiny_core_state_mib, 2),
        int8_vectors_mib=round(int8_vectors_mib, 2),
        fast_memory_mib=round(fast_memory_mib, 3),
        micro_loras_mib=round(micro_loras_mib, 3),
        epistemic_net_mib=round(epistemic_net_mib, 4),
        engine_total_mib=round(engine_total, 2),
        headroom_mib=round(headroom, 2),
        fits_100pct_vram=headroom >= 0.0,
        est_raw_tok_per_s=round(raw_tps, 1),
        est_parallel_tok_per_s=round(par_tps, 1),
    )


def dp4a_int8_reference_scores(query_fp32: np.ndarray, q_matrix: np.ndarray, row_scales: np.ndarray) -> np.ndarray:
    """Bit-exact CPU/NumPy mirror of `nexus_int8_cosine_dp4a_kernel` (INT8xINT8 -> INT32 acc)."""
    if q_matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)
    q_qry, q_scale = quantize_int8(np.asarray(query_fp32, dtype=np.float32).reshape(-1))
    # Exact int32 accumulation matching Pascal __dp4a
    acc_i32 = q_matrix.astype(np.int32) @ q_qry[0].astype(np.int32)
    return (acc_i32.astype(np.float32) * np.asarray(row_scales, dtype=np.float32) * float(q_scale[0])).astype(np.float32)


def _pad32(buf: bytearray) -> None:
    rem = len(buf) % SECTOR_BYTES
    if rem:
        buf.extend(b"\x00" * (SECTOR_BYTES - rem))


def _write_arr(buf: bytearray, arr: np.ndarray) -> None:
    assert len(buf) % SECTOR_BYTES == 0
    buf.extend(np.ascontiguousarray(arr).tobytes())
    _pad32(buf)


def _read_arr(data: memoryview, offset: int, shape: tuple[int, ...], dtype: np.dtype) -> tuple[np.ndarray, int]:
    assert offset % SECTOR_BYTES == 0
    nbytes = int(np.prod(shape)) * int(dtype.itemsize)
    arr = np.frombuffer(data[offset: offset + nbytes], dtype=dtype).reshape(shape).copy()
    offset += nbytes
    rem = offset % SECTOR_BYTES
    if rem:
        offset += SECTOR_BYTES - rem
    return arr, offset


def export_gp104_pack(engine: Any, out_path: Path | str) -> dict[str, Any]:
    """Export CompiledStore + FastMemory + MicroLoRAs + EpistemicNet to one 32B-aligned `NXGP` file."""
    store = engine.store
    fm = store.fast_memory
    loras = sorted(engine.micro_loras.adapters.values(), key=lambda a: a.cluster_id)
    ep = engine.epistemic_net

    dim = int(store.encoder.dim)
    max_rank = max((a.rank for a in loras), default=0)

    header = struct.pack(
        HEADER_FMT,
        PACK_MAGIC,
        PACK_VERSION,
        dim,
        len(store._facts),
        len(store._edges),
        len(store._macros),
        len(loras),
        max_rank,
        ep.IN_DIM,
        ep.HID_DIM,
        ep.OUT_DIM,
        0,  # flags
        0, 0, 0, 0,
    )

    buf = bytearray(header)
    _pad32(buf)

    # Vector banks (int8 matrices + float32 scales)
    _write_arr(buf, store._fact_q.astype(np.int8))
    _write_arr(buf, store._fact_s.astype(np.float32))
    _write_arr(buf, store._edge_q.astype(np.int8))
    _write_arr(buf, store._edge_s.astype(np.float32))
    _write_arr(buf, store._macro_q.astype(np.int8))
    _write_arr(buf, store._macro_s.astype(np.float32))

    # Delta-Rule Fast-Weight matrix M_t (dim x dim FP32)
    _write_arr(buf, fm.M.astype(np.float32))

    # Micro-LoRA adapters
    for ad in loras:
        _write_arr(buf, np.asarray([ad.rank], dtype=np.uint32))
        _write_arr(buf, ad.centroid.astype(np.float32))
        _write_arr(buf, ad.A.astype(np.float32))
        _write_arr(buf, ad.B.astype(np.float32))

    # EpistemicValueNet weights
    _write_arr(buf, ep.W1.astype(np.float32))
    _write_arr(buf, ep.b1.astype(np.float32))
    _write_arr(buf, ep.W2.astype(np.float32))
    _write_arr(buf, ep.b2.astype(np.float32))
    _write_arr(buf, ep.W_skip.astype(np.float32))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(bytes(buf))
    os.replace(tmp, p)

    return {
        "path": str(p),
        "bytes": len(buf),
        "sector_aligned": (len(buf) % SECTOR_BYTES == 0),
        "dim": dim,
        "facts": len(store._facts),
        "edges": len(store._edges),
        "macros": len(store._macros),
        "micro_loras": len(loras),
        "max_lora_rank": max_rank,
    }


def load_gp104_pack(path: Path | str) -> dict[str, Any]:
    """Read and validate a 32-byte-aligned `NXGP` binary pack."""
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_BYTES or len(raw) % SECTOR_BYTES != 0:
        raise ValueError("invalid NXGP pack size or alignment")
    vals = struct.unpack_from(HEADER_FMT, raw, 0)
    magic, ver, dim, n_f, n_e, n_m, n_l, max_r, ep_in, ep_hid, ep_out, flags = vals[:12]
    if magic != PACK_MAGIC or ver != PACK_VERSION:
        raise ValueError(f"unsupported NXGP header: magic={hex(magic)} ver={ver}")

    mv = memoryview(raw)
    off = HEADER_BYTES

    fact_q, off = _read_arr(mv, off, (n_f, dim), np.dtype(np.int8))
    fact_s, off = _read_arr(mv, off, (n_f,), np.dtype(np.float32))
    edge_q, off = _read_arr(mv, off, (n_e, dim), np.dtype(np.int8))
    edge_s, off = _read_arr(mv, off, (n_e,), np.dtype(np.float32))
    macro_q, off = _read_arr(mv, off, (n_m, dim), np.dtype(np.int8))
    macro_s, off = _read_arr(mv, off, (n_m,), np.dtype(np.float32))
    fast_M, off = _read_arr(mv, off, (dim, dim), np.dtype(np.float32))

    loras: list[dict[str, Any]] = []
    for _ in range(n_l):
        r_arr, off = _read_arr(mv, off, (1,), np.dtype(np.uint32))
        r = int(r_arr[0])
        centroid, off = _read_arr(mv, off, (dim,), np.dtype(np.float32))
        A, off = _read_arr(mv, off, (r, dim), np.dtype(np.float32))
        B, off = _read_arr(mv, off, (dim, r), np.dtype(np.float32))
        loras.append({"rank": r, "centroid": centroid, "A": A, "B": B})

    W1, off = _read_arr(mv, off, (ep_in, ep_hid), np.dtype(np.float32))
    b1, off = _read_arr(mv, off, (ep_hid,), np.dtype(np.float32))
    W2, off = _read_arr(mv, off, (ep_hid, ep_out), np.dtype(np.float32))
    b2, off = _read_arr(mv, off, (ep_out,), np.dtype(np.float32))
    W_skip, off = _read_arr(mv, off, (ep_in, ep_out), np.dtype(np.float32))

    return {
        "header": {
            "version": ver, "dim": dim, "n_facts": n_f, "n_edges": n_e, "n_macros": n_m,
            "n_loras": n_l, "max_lora_rank": max_r, "flags": flags,
        },
        "fact_q": fact_q, "fact_s": fact_s,
        "edge_q": edge_q, "edge_s": edge_s,
        "macro_q": macro_q, "macro_s": macro_s,
        "fast_M": fast_M,
        "loras": loras,
        "epistemic": {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W_skip": W_skip},
        "bytes_consumed": off,
    }
