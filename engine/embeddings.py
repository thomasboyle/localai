"""Fast local neural embeddings + symmetric INT8 quantization for <1 ms recall.

Uses the local CPU ONNX MiniLM-L3 encoder (`models/workspace-reranker/encoder.onnx`)
when present, with a deterministic pure-NumPy hashed word+char-ngram fallback so
every component works offline with zero network calls.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
_ENCODER_DIR = _REPO_ROOT / "models" / "workspace-reranker"
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


def quantize_int8(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization (4x compression vs float32)."""
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    max_abs = np.max(np.abs(arr), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def dequantize_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * np.asarray(scales, dtype=np.float32)[:, None]


def int8_cosine_scores(query_fp32: np.ndarray, q_matrix: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Fast cosine similarity between L2-normalized query and INT8-quantized L2-normalized rows."""
    if q_matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)
    q_vec = np.asarray(query_fp32, dtype=np.float32).reshape(-1)
    return (q_matrix.astype(np.float32) @ q_vec) * np.asarray(scales, dtype=np.float32)


class LocalEncoder:
    """Offline neural encoder (ONNX MiniLM-L3 -> 384d) with deterministic NumPy fallback."""

    def __init__(self, *, force_hashed: bool = False, dim: int = 384) -> None:
        self.dim = int(dim)
        self.backend = "hashed"
        self._session = None
        self._tokenizer = None
        if not force_hashed:
            self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        enc_path = _ENCODER_DIR / "encoder.onnx"
        tok_path = _ENCODER_DIR / "encoder.json"
        if not enc_path.is_file() or not tok_path.is_file():
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            tok = Tokenizer.from_file(str(tok_path))
            tok.enable_truncation(max_length=128)
            tok.enable_padding()
            sess = ort.InferenceSession(str(enc_path), opts, providers=["CPUExecutionProvider"])
            self._session = sess
            self._tokenizer = tok
            self.backend = "onnx-minilm"
            probe = self.embed(["warmup"])
            self.dim = int(probe.shape[1])
        except Exception:
            self._session = None
            self._tokenizer = None
            self.backend = "hashed"

    def _embed_hashed(self, texts: list[str]) -> np.ndarray:
        """Deterministic signed feature-hashing over words + char trigrams (L2-normalized)."""
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, raw in enumerate(texts):
            text = (raw or "").lower()
            words = _WORD_RE.findall(text)
            feats: list[tuple[str, float]] = [(f"w:{w}", 1.5) for w in words]
            for w in words:
                if len(w) >= 4:
                    for i in range(len(w) - 2):
                        feats.append((f"c:{w[i:i+3]}", 0.45))
            if not feats:
                feats = [("empty", 1.0)]
            vec = mat[row_idx]
            for feat, weight in feats:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest[:4], "little")
                idx = h % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign * weight
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
        return mat

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._session is None or self._tokenizer is None:
            return self._embed_hashed(texts)

        cleaned = [re.sub(r"\s+", " ", (t or "")[:1024]).strip() or " " for t in texts]
        batch = self._tokenizer.encode_batch(cleaned)
        inp = {
            "input_ids": np.asarray([e.ids for e in batch], dtype=np.int64),
            "attention_mask": np.asarray([e.attention_mask for e in batch], dtype=np.int64),
            "token_type_ids": np.asarray([e.type_ids for e in batch], dtype=np.int64),
        }
        tokens = self._session.run(None, inp)[0]
        mask = inp["attention_mask"].astype(np.float32)
        pooled = np.einsum("btd,bt->bd", tokens, mask)
        norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
        return (pooled / norms).astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
