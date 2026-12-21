"""Unit tests for scripts/build_dflash2_shortlist.py."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_dflash2_shortlist as bds  # noqa: E402


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(
    path: Path,
    kvs: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, list[int], int, bytes]],
    alignment: int = 32,
) -> None:
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, vb in kvs:
        header += _pack_str(k) + struct.pack("<I", vt) + vb

    offset = 0
    offsets: list[int] = []
    for name, dims, ttype, payload in tensors:
        offset = bds._align_up(offset, alignment)
        offsets.append(offset)
        header += _pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ttype, offset)
        offset += len(payload)

    data_start = bds._align_up(len(header), alignment)
    header += b"\x00" * (data_start - len(header))

    with open(path, "wb") as f:
        f.write(header)
        rel = 0
        for (_, _, _, payload), off in zip(tensors, offsets):
            if off > rel:
                f.write(b"\x00" * (off - rel))
                rel = off
            f.write(payload)
            rel += len(payload)


def test_shortlist_copy_and_q4_0_roundtrip(tmp_path: Path) -> None:
    n_embd = 64
    n_vocab = 20
    # Target tokens: 0..17 normal BPE, 18 = <think> (special), 19 = <|eos|> (control)
    tokens = [f"tok{i}" for i in range(18)] + ["<think>", "<|eos|>"]
    token_types = [1] * 18 + [4, 3]

    tok_arr = struct.pack("<IQ", bds.GGUF_TYPE_STRING, len(tokens)) + b"".join(_pack_str(t) for t in tokens)
    ttype_arr = struct.pack("<IQ", bds.GGUF_TYPE_INT32, len(token_types)) + struct.pack(f"<{len(token_types)}i", *token_types)
    tgt_kvs = [
        ("general.architecture", bds.GGUF_TYPE_STRING, _pack_str("nanbeige")),
        ("tokenizer.ggml.tokens", bds.GGUF_TYPE_ARRAY, tok_arr),
        ("tokenizer.ggml.token_type", bds.GGUF_TYPE_ARRAY, ttype_arr),
        ("tokenizer.ggml.eos_token_id", bds.GGUF_TYPE_UINT32, struct.pack("<I", 19)),
    ]

    # Build distinct Q8_0 rows for output.weight (64 elems = 2 blocks of 34 B = 68 B/row)
    row_bytes_q8 = 68
    out_payload = bytearray()
    for r in range(n_vocab):
        scale = struct.pack("<e", float(r + 1) * 0.1)
        qs = bytes([(r + 1) & 0x7F] * 32)
        out_payload += (scale + qs) * 2

    tgt_path = tmp_path / "target.gguf"
    _write_synthetic_gguf(tgt_path, tgt_kvs, [
        ("output.weight", [n_embd, n_vocab], bds.GGML_TYPE_Q8_0, bytes(out_payload)),
    ])

    dft_kvs = [
        ("general.architecture", bds.GGUF_TYPE_STRING, _pack_str("dflash")),
        ("dflash.mask_token_id", bds.GGUF_TYPE_UINT32, struct.pack("<I", 17)),
    ]
    fc_payload = struct.pack("<64f", *[float(i) for i in range(64)])
    dft_path = tmp_path / "draft.gguf"
    _write_synthetic_gguf(dft_path, dft_kvs, [
        ("fc.weight", [64], bds.GGML_TYPE_F32, fc_payload),
    ])

    # 1. Exact copy mode (K=8 -> must include special IDs 17, 18, 19 plus lowest 5 BPE IDs 0..4)
    out_copy = tmp_path / "draft-shortlist-copy.gguf"
    summary_copy = bds.build_shortlist_gguf(tgt_path, dft_path, out_copy, vocab_size=8, quant="copy")
    assert summary_copy["shortlist_vocab"] == 8
    assert summary_copy["dst_type"] == bds.GGML_TYPE_Q8_0

    parsed = bds.parse_gguf(out_copy)
    assert set(parsed["tensors_by_name"].keys()) == {"fc.weight", "d2t", "output.weight"}
    d2t_meta = parsed["tensors_by_name"]["d2t"]
    assert d2t_meta["type"] == bds.GGML_TYPE_I64
    assert d2t_meta["dims"] == [8]

    with open(out_copy, "rb") as f:
        f.seek(parsed["data_start"] + d2t_meta["offset"])
        ids = list(struct.unpack("<8q", f.read(64)))
        assert ids == [0, 1, 2, 3, 4, 17, 18, 19]

        # Verify copied output.weight rows match exact target rows bit-for-bit
        ow_meta = parsed["tensors_by_name"]["output.weight"]
        assert ow_meta["dims"] == [n_embd, 8]
        f.seek(parsed["data_start"] + ow_meta["offset"])
        copied_rows = f.read(ow_meta["nbytes"])
        for idx, tid in enumerate(ids):
            expected = out_payload[tid * row_bytes_q8 : (tid + 1) * row_bytes_q8]
            actual = copied_rows[idx * row_bytes_q8 : (idx + 1) * row_bytes_q8]
            assert actual == expected

        # Verify original draft tensor preserved verbatim
        fc_meta = parsed["tensors_by_name"]["fc.weight"]
        f.seek(parsed["data_start"] + fc_meta["offset"])
        assert f.read(fc_meta["nbytes"]) == fc_payload

    # 2. Q4_0 re-quantization mode (smaller than Q8_0 copy)
    out_q4 = tmp_path / "draft-shortlist-q4.gguf"
    summary_q4 = bds.build_shortlist_gguf(tgt_path, dft_path, out_q4, vocab_size=8, quant="q4_0")
    assert summary_q4["dst_type"] == bds.GGML_TYPE_Q4_0
    parsed_q4 = bds.parse_gguf(out_q4)
    assert parsed_q4["tensors_by_name"]["output.weight"]["nbytes"] == 8 * (2 * 18)


def test_dspark_keeps_target_w1_and_shortlists_markov_and_head_together(tmp_path: Path) -> None:
    target, draft, out = (tmp_path / name for name in ("target.gguf", "dspark.gguf", "short.gguf"))
    tokens = struct.pack("<IQ", bds.GGUF_TYPE_STRING, 10) + b"".join(_pack_str(f"tok{i}") for i in range(10))
    kvs = [("tokenizer.ggml.eos_token_id", bds.GGUF_TYPE_UINT32, struct.pack("<I", 9)),
           ("tokenizer.ggml.tokens", bds.GGUF_TYPE_ARRAY, tokens)]
    _write_synthetic_gguf(target, kvs, [("output.weight", [2, 12], bds.GGML_TYPE_F32, bytes(96))])
    rows = struct.pack("<20f", *range(20))
    _write_synthetic_gguf(draft, [], [
        ("markov_w1.weight", [2, 10], bds.GGML_TYPE_F32, rows),
        ("markov_w2.weight", [2, 10], bds.GGML_TYPE_F32, rows),
        ("markov_w2.bias", [10], bds.GGML_TYPE_F32, struct.pack("<10f", *range(10))),
        ("output.weight", [2, 10], bds.GGML_TYPE_F32, rows),
    ])
    bds.build_shortlist_gguf(target, draft, out, vocab_size=3)
    meta = bds.parse_gguf(out)
    with out.open("rb") as f:
        def read(name: str, shape: list[int]) -> bytes:
            tensor = meta["tensors_by_name"][name]
            assert tensor["dims"] == shape
            f.seek(meta["data_start"] + tensor["offset"])
            return f.read(tensor["nbytes"])

        assert read("d2t", [3]) == struct.pack("<3q", 0, 1, 9)
        assert read("markov_w1.weight", [2, 10]) == rows
        assert read("markov_w2.bias", [3]) == struct.pack("<3f", 0, 1, 9)
        for name in ("markov_w2.weight", "output.weight"):
            assert read(name, [2, 3]) == rows[:16] + rows[-8:]
