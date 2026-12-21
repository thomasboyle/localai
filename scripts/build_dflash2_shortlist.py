#!/usr/bin/env python3
"""Build a reduced-vocabulary DFlash2 or Inkling DSpark GGUF using llama.cpp's native `d2t` LM head.

Upstream llama.cpp (`src/models/dflash.cpp`) natively supports a reduced draft LM head
when a DFlash2 GGUF ships two tensors:
  - `d2t`:           GGML_TYPE_I64 [K]            (sorted target vocabulary token IDs)
  - `output.weight`: <quant>       [n_embd, K]    (matching rows from target output.weight)

For Nanbeige4.3-3B (vocab = 166,144, hidden = 3,072), a headless DFlash2 draft normally
borrows and reads the target's full 420–542 MiB `output.weight` on every draft step.
Packing a top-32,768 shortlist (`K = 32768`, covering special/control/byte tokens plus
the lowest-ID/highest-frequency BPE tokens) shrinks draft LM-head VRAM reads to
~79 MiB (copy from Q6_K) or ~54 MiB (Q4_0) — a 5x–10x draft-head bandwidth cut with
0.000% target quality impact (target verification stays 100% lossless).

Usage:
  python scripts/build_dflash2_shortlist.py \\
    --target models/Nanbeige4.3-3B-Q6_K.gguf \\
    --draft  models/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \\
    --output models/Nanbeige4.3-3B-Dflash2-Q4_K_M-shortlist32k.gguf \\
    --vocab-size 32768 --quant copy
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCT = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# GGML tensor type ID -> (block_elements, block_bytes)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q6_K = 14
GGML_TYPE_I64 = 27
GGML_TYPE_BF16 = 30

GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    34: (256, 54),   # TQ1_0
    35: (256, 66),   # TQ2_0
    39: (32, 17),    # MXFP4
    40: (64, 36),    # NVFP4
    43: (1, 1),      # F8_E4M3
}


def _align_up(val: int, alignment: int) -> int:
    rem = val % alignment
    return val if rem == 0 else val + (alignment - rem)


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading {n} bytes (got {len(buf)})")
    return buf


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _skip_or_read_kv_value(f, vtype: int, keep: bool) -> Any:
    if vtype == GGUF_TYPE_STRING:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        if keep:
            return _read_exact(f, n).decode("utf-8", errors="replace")
        f.seek(n, os.SEEK_CUR)
        return None
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _SCALAR_STRUCT:
            fmt = _SCALAR_STRUCT[elem_type]
            sz = struct.calcsize(fmt)
            if keep:
                raw = _read_exact(f, sz * count)
                return list(struct.unpack(f"<{count}{fmt[1:]}", raw))
            f.seek(sz * count, os.SEEK_CUR)
            return None
        out = [] if keep else None
        for _ in range(count):
            v = _skip_or_read_kv_value(f, elem_type, keep)
            if keep:
                out.append(v)
        return out
    fmt = _SCALAR_STRUCT.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")
    raw = _read_exact(f, struct.calcsize(fmt))
    return struct.unpack(fmt, raw)[0] if keep else None


def tensor_nbytes(dims: list[int], ggml_type: int) -> int:
    if ggml_type not in GGML_BLOCK_INFO:
        raise ValueError(f"Unknown GGML tensor type: {ggml_type}")
    blk_el, blk_b = GGML_BLOCK_INFO[ggml_type]
    ne0 = dims[0] if dims else 0
    if ne0 % blk_el != 0:
        raise ValueError(f"Inner dim {ne0} not divisible by block size {blk_el} for type {ggml_type}")
    row_bytes = (ne0 // blk_el) * blk_b
    rows = 1
    for d in dims[1:]:
        rows *= d
    return row_bytes * rows


def parse_gguf(path: Path, keep_kv_keys: set[str] | None = None) -> dict[str, Any]:
    """Parse GGUF header, exact raw KV blob, and tensor table without loading tensor payloads."""
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version < 2:
            raise ValueError(f"Unsupported GGUF version {version} in {path}")

        kv_start = f.tell()
        kv_map: dict[str, Any] = {}
        alignment = DEFAULT_ALIGNMENT
        wanted = keep_kv_keys or set()
        for _ in range(kv_count):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            keep = (key == "general.alignment") or (key in wanted)
            val = _skip_or_read_kv_value(f, vtype, keep)
            if keep:
                kv_map[key] = val
                if key == "general.alignment" and isinstance(val, int) and val > 0:
                    alignment = val
        kv_end = f.tell()

        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = _read_str(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            nbytes = tensor_nbytes(dims, ggml_type)
            tensors.append({
                "name": name,
                "dims": dims,
                "type": ggml_type,
                "offset": offset,
                "nbytes": nbytes,
            })

        header_end = f.tell()
        data_start = _align_up(header_end, alignment)

        # Capture exact raw KV section bytes so metadata is preserved byte-for-byte.
        f.seek(kv_start)
        raw_kv_bytes = _read_exact(f, kv_end - kv_start)

    return {
        "path": path,
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "alignment": alignment,
        "kv": kv_map,
        "raw_kv_bytes": raw_kv_bytes,
        "tensors": tensors,
        "tensors_by_name": {t["name"]: t for t in tensors},
        "data_start": data_start,
    }


def select_shortlist_ids(
    n_vocab: int,
    vocab_size: int,
    tokens: list[str] | None = None,
    token_types: list[int] | None = None,
    special_ids: list[int] | None = None,
) -> list[int]:
    """Select `vocab_size` sorted target token IDs covering special, byte, and top-frequency BPE tokens."""
    if vocab_size <= 0 or vocab_size > n_vocab:
        raise ValueError(f"vocab_size ({vocab_size}) must be in 1..{n_vocab}")

    selected: set[int] = set()

    # 1. Explicit special IDs (BOS/EOS/PAD/mask).
    for tid in (special_ids or []):
        if 0 <= tid < n_vocab:
            selected.add(int(tid))

    # 2. Control (3), user-defined (4), and byte (6) tokens from tokenizer metadata.
    if token_types:
        for tid, ttype in enumerate(token_types[:n_vocab]):
            if ttype in (3, 4, 6):
                selected.add(tid)

    # 3. Single-byte / ASCII / special-tag tokens (e.g. <think>, </think>, <|im_end|>).
    if tokens:
        for tid, tok in enumerate(tokens[:n_vocab]):
            if len(tok) <= 1 or (tok.startswith("<") and tok.endswith(">") and len(tok) <= 32):
                selected.add(tid)

    if len(selected) > vocab_size:
        # Trim deterministically if metadata had more special tags than requested K.
        keep = sorted(selected)[:vocab_size]
        return keep

    # 4. Fill remaining slots with lowest-ID BPE tokens (ordered by merge frequency).
    for tid in range(n_vocab):
        if len(selected) >= vocab_size:
            break
        if tid not in selected:
            selected.add(tid)

    return sorted(selected)


def _f16_to_f32(u16: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u16))[0]


def _f32_to_f16_bytes(val: float) -> bytes:
    if not math.isfinite(val):
        val = 0.0
    elif val > 65504.0:
        val = 65504.0
    elif val < -65504.0:
        val = -65504.0
    return struct.pack("<e", val)


def _dequantize_row_to_f32(raw_row: bytes, ggml_type: int, n_embd: int) -> list[float]:
    """Dequantize a single 1D row of `n_embd` elements to float32 (F32, F16, BF16, Q8_0, Q4_0)."""
    if ggml_type == GGML_TYPE_F32:
        return list(struct.unpack(f"<{n_embd}f", raw_row))
    if ggml_type == GGML_TYPE_F16:
        return list(struct.unpack(f"<{n_embd}e", raw_row))
    if ggml_type == GGML_TYPE_BF16:
        u16s = struct.unpack(f"<{n_embd}H", raw_row)
        return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
    if ggml_type == GGML_TYPE_Q8_0:
        n_blocks = n_embd // 32
        out: list[float] = []
        pos = 0
        for _ in range(n_blocks):
            (d,) = struct.unpack_from("<e", raw_row, pos)
            qs = struct.unpack_from("<32b", raw_row, pos + 2)
            out.extend(d * q for q in qs)
            pos += 34
        return out
    if ggml_type == GGML_TYPE_Q4_0:
        n_blocks = n_embd // 32
        out = []
        pos = 0
        for _ in range(n_blocks):
            (d,) = struct.unpack_from("<e", raw_row, pos)
            qs = raw_row[pos + 2 : pos + 18]
            lo = [d * ((b & 0x0F) - 8) for b in qs]
            hi = [d * ((b >> 4) - 8) for b in qs]
            out.extend(lo)
            out.extend(hi)
            pos += 18
        return out
    raise ValueError(
        f"Re-quantization from GGML type {ggml_type} is not supported in pure Python; "
        f"use --quant copy (zero-loss raw block copy, supported for all GGML types including Q6_K/Q4_K)."
    )


def quantize_f32_row_to_q4_0(row: list[float]) -> bytes:
    """Quantize a float32 row (length divisible by 32) into GGML Q4_0 blocks (18 B / 32 elems)."""
    n = len(row)
    if n % 32 != 0:
        raise ValueError(f"Row length {n} must be divisible by 32 for Q4_0")
    out = bytearray((n // 32) * 18)
    write_pos = 0
    for base in range(0, n, 32):
        blk = row[base : base + 32]
        amax = 0.0
        max_signed = 0.0
        for v in blk:
            av = abs(v)
            if av > amax:
                amax = av
                max_signed = v
        d = max_signed / -8.0 if amax > 0.0 else 0.0
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        out[write_pos : write_pos + 2] = _f32_to_f16_bytes(d)
        for j in range(16):
            q0 = int(round(blk[j] * inv_d + 8.5))
            if q0 < 0:
                q0 = 0
            elif q0 > 15:
                q0 = 15
            q1 = int(round(blk[j + 16] * inv_d + 8.5))
            if q1 < 0:
                q1 = 0
            elif q1 > 15:
                q1 = 15
            out[write_pos + 2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
        write_pos += 18
    return bytes(out)


def build_shortlist_gguf(
    target_path: Path,
    draft_path: Path,
    output_path: Path,
    vocab_size: int = 32768,
    quant: str = "copy",
) -> dict[str, Any]:
    """Create a draft GGUF with native `d2t` and aligned output projections."""
    if output_path.resolve() in (target_path.resolve(), draft_path.resolve()):
        raise ValueError("Shortlist output must not replace the target or original draft")
    quant_mode = quant.strip().lower()
    if quant_mode not in ("copy", "q4_0"):
        raise ValueError(f"Unsupported --quant mode: {quant!r} (expected 'copy' or 'q4_0')")

    target_kv_keys = {
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
    }
    tgt = parse_gguf(target_path, keep_kv_keys=target_kv_keys)
    dft = parse_gguf(draft_path, keep_kv_keys={"dflash.mask_token_id"})

    out_tensor = tgt["tensors_by_name"].get("output.weight") or tgt["tensors_by_name"].get("token_embd.weight")
    if out_tensor is None:
        raise ValueError(f"Neither output.weight nor token_embd.weight found in {target_path}")
    if len(out_tensor["dims"]) != 2:
        raise ValueError(f"Expected 2D output.weight in {target_path}, got dims={out_tensor['dims']}")

    n_embd, n_vocab = int(out_tensor["dims"][0]), int(out_tensor["dims"][1])
    head_source = tgt
    draft_tensors = dft["tensors_by_name"]
    markov_rows: dict[str, int] = {}
    if "markov_w1.weight" in draft_tensors or "markov_w2.weight" in draft_tensors:
        # W1 is indexed by the previous *target* token. Only W2 and its bias use draft IDs.
        if "d2t" in draft_tensors:
            raise ValueError("DSpark already has a d2t map; use the original full-vocabulary draft")
        w1 = draft_tensors.get("markov_w1.weight")
        w2 = draft_tensors.get("markov_w2.weight")
        # Inkling's shared output can be padded beyond the last addressable token.
        tokens = tgt["kv"].get("tokenizer.ggml.tokens")
        if tokens:
            if len(tokens) > n_vocab:
                raise ValueError("Target output head is smaller than its vocabulary")
            n_vocab = len(tokens)
        if not w1 or not w2 or len(w1["dims"]) != 2 or w1["dims"] != w2["dims"] or w1["dims"][1] != n_vocab:
            raise ValueError("DSpark requires matching full-vocabulary Markov W1 and W2 matrices")
        markov_rows["markov_w2.weight"] = tensor_nbytes([w2["dims"][0]], w2["type"])
        bias = draft_tensors.get("markov_w2.bias")
        if bias:
            if bias["dims"] != [n_vocab]:
                raise ValueError("DSpark Markov bias does not match the target vocabulary")
            markov_rows["markov_w2.bias"] = tensor_nbytes([1], bias["type"])
        if "output.weight" in draft_tensors:
            head_source = dft
            out_tensor = draft_tensors["output.weight"]
            if len(out_tensor["dims"]) != 2 or out_tensor["dims"][1] < n_vocab:
                raise ValueError("DSpark output head does not match the target vocabulary")
            n_embd = out_tensor["dims"][0]
    src_type = int(out_tensor["type"])
    src_blk_el, src_blk_b = GGML_BLOCK_INFO[src_type]
    src_row_bytes = (n_embd // src_blk_el) * src_blk_b

    special_ids = []
    for k in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id"):
        v = tgt["kv"].get(k)
        if isinstance(v, int):
            special_ids.append(v)
    mask_id = dft["kv"].get("dflash.mask_token_id")
    if isinstance(mask_id, int):
        special_ids.append(mask_id)

    ids = select_shortlist_ids(
        n_vocab=n_vocab,
        vocab_size=vocab_size,
        tokens=tgt["kv"].get("tokenizer.ggml.tokens"),
        token_types=tgt["kv"].get("tokenizer.ggml.token_type"),
        special_ids=special_ids,
    )

    dst_type = src_type if (quant_mode == "copy" or src_type == GGML_TYPE_Q4_0) else GGML_TYPE_Q4_0
    dst_blk_el, dst_blk_b = GGML_BLOCK_INFO[dst_type]
    dst_row_bytes = (n_embd // dst_blk_el) * dst_blk_b

    # Keep all original draft tensors except any prior d2t/output.weight we are replacing.
    kept_tensors = [t for t in dft["tensors"] if t["name"] not in ("d2t", "output.weight")]
    alignment = int(dft["alignment"]) or DEFAULT_ALIGNMENT

    d2t_bytes = struct.pack(f"<{len(ids)}q", *ids)
    new_tensors: list[dict[str, Any]] = []
    cur_off = 0
    for t in kept_tensors:
        cur_off = _align_up(cur_off, alignment)
        row_bytes = markov_rows.get(t["name"])
        nbytes = row_bytes * len(ids) if row_bytes else t["nbytes"]
        new_tensors.append({
            "name": t["name"],
            "dims": [*t["dims"][:-1], len(ids)] if row_bytes else t["dims"],
            "type": t["type"],
            "offset": cur_off,
            "nbytes": nbytes,
            "source": "markov" if row_bytes else "draft",
            "src_offset": dft["data_start"] + t["offset"],
        })
        cur_off += nbytes

    cur_off = _align_up(cur_off, alignment)
    new_tensors.append({
        "name": "d2t",
        "dims": [len(ids)],
        "type": GGML_TYPE_I64,
        "offset": cur_off,
        "nbytes": len(d2t_bytes),
        "source": "d2t",
    })
    cur_off += len(d2t_bytes)

    cur_off = _align_up(cur_off, alignment)
    out_nbytes = dst_row_bytes * len(ids)
    new_tensors.append({
        "name": "output.weight",
        "dims": [n_embd, len(ids)],
        "type": dst_type,
        "offset": cur_off,
        "nbytes": out_nbytes,
        "source": "output",
    })
    cur_off += out_nbytes

    # Serialize header.
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", dft["version"], len(new_tensors), dft["kv_count"])
    header += dft["raw_kv_bytes"]
    for t in new_tensors:
        name_b = t["name"].encode("utf-8")
        header += struct.pack("<Q", len(name_b)) + name_b
        header += struct.pack("<I", len(t["dims"]))
        for d in t["dims"]:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", t["type"], t["offset"])

    data_start = _align_up(len(header), alignment)
    header += b"\x00" * (data_start - len(header))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    head_base = head_source["data_start"] + out_tensor["offset"]
    try:
        with open(dft["path"], "rb") as f_dft, open(head_source["path"], "rb") as f_head, open(tmp_path, "wb") as f_out:
            f_out.write(header)
            written_rel = 0

            for t in new_tensors:
                pad = t["offset"] - written_rel
                if pad > 0:
                    f_out.write(b"\x00" * pad)
                    written_rel += pad

                if t["source"] == "draft":
                    f_dft.seek(t["src_offset"])
                    rem = t["nbytes"]
                    while rem > 0:
                        chunk = f_dft.read(min(rem, 4 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Short read copying {t['name']} from {draft_path}")
                        f_out.write(chunk)
                        rem -= len(chunk)
                    written_rel += t["nbytes"]
                elif t["source"] == "markov":
                    row_bytes = markov_rows[t["name"]]
                    for tid in ids:
                        f_dft.seek(t["src_offset"] + tid * row_bytes)
                        f_out.write(_read_exact(f_dft, row_bytes))
                    written_rel += t["nbytes"]
                elif t["source"] == "d2t":
                    f_out.write(d2t_bytes)
                    written_rel += len(d2t_bytes)
                elif t["source"] == "output":
                    for tid in ids:
                        f_head.seek(head_base + tid * src_row_bytes)
                        raw_row = _read_exact(f_head, src_row_bytes)
                        if dst_type == src_type:
                            f_out.write(raw_row)
                        else:
                            f32_row = _dequantize_row_to_f32(raw_row, src_type, n_embd)
                            f_out.write(quantize_f32_row_to_q4_0(f32_row))
                    written_rel += out_nbytes

        os.replace(tmp_path, output_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    return {
        "output_path": str(output_path),
        "n_embd": n_embd,
        "target_vocab": n_vocab,
        "shortlist_vocab": len(ids),
        "src_head_mib": round(out_tensor["nbytes"] / (1024 ** 2), 2),
        "dst_head_mib": round(out_nbytes / (1024 ** 2), 2),
        "head_reduction_x": round(out_tensor["nbytes"] / max(1, out_nbytes), 2),
        "dst_type": dst_type,
        "output_file_mib": round(output_path.stat().st_size / (1024 ** 2), 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Pack a native llama.cpp `d2t` reduced-vocab LM head into a DFlash2 or DSpark GGUF."
    )
    ap.add_argument("--target", required=True, help="Path to target GGUF (e.g. Nanbeige4.3-3B-Q6_K.gguf)")
    ap.add_argument("--draft", required=True, help="Path to full-vocabulary DFlash2 or DSpark GGUF")
    ap.add_argument("--output", help="Output GGUF path (default: <draft>-shortlist<K>k.gguf)")
    ap.add_argument("--vocab-size", type=int, default=32768, help="Shortlist vocab size K (default: 32768)")
    ap.add_argument("--quant", choices=("copy", "q4_0"), default="copy",
                    help="'copy' preserves target head quant bit-for-bit (works on Q6_K/Q4_K/Q8_0); 'q4_0' requantizes from F32/F16/BF16/Q8_0.")
    args = ap.parse_args(argv)

    target_path = Path(args.target)
    draft_path = Path(args.draft)
    if args.output:
        output_path = Path(args.output)
    else:
        k_tag = f"{args.vocab_size // 1024}k" if args.vocab_size % 1024 == 0 else str(args.vocab_size)
        output_path = draft_path.with_name(f"{draft_path.stem}-shortlist{k_tag}{draft_path.suffix}")

    summary = build_shortlist_gguf(
        target_path=target_path,
        draft_path=draft_path,
        output_path=output_path,
        vocab_size=args.vocab_size,
        quant=args.quant,
    )
    print(
        f"[OK] Built {summary['output_path']} ({summary['output_file_mib']:.1f} MiB) | "
        f"draft LM head {summary['src_head_mib']:.1f} MiB -> {summary['dst_head_mib']:.1f} MiB "
        f"({summary['head_reduction_x']:.2f}x smaller, K={summary['shortlist_vocab']}/{summary['target_vocab']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
