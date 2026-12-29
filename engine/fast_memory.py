"""Dual-Timescale Online Plasticity: Analytical Delta-Rule Fast Weights + Verbatim Store.

Implements true first-sight learning with zero gradient descent:
  1. DeltaRuleFastMemory: maintains an associative neural weight matrix M_t in R^{d_v x d_k}
     updated analytically during the forward pass via the surprise-gated Delta Rule:
         e_t = v_t - M_{t-1} k_t
         surprise = ||e_t||_2 / (||v_t||_2 + eps)
         M_t = lambda * M_{t-1} + beta_t * outer(e_t, k_t)
     For unit-norm keys k_t, a single rank-1 write with beta=1 yields exact one-shot recall
     M_t k_t = v_t in <0.1 ms, persisting cleanly to disk across sessions.
  2. VerbatimStore: exact hash + prefix store for lossless strings (paths, flags, error codes,
     signatures) that compressed neural weights must never blur.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any
import numpy as np


@dataclass
class FastWriteResult:
    written: bool
    surprise: float
    beta: float
    writes_total: int


class DeltaRuleFastMemory:
    """Analytical surprise-gated Delta-Rule neural fast-weight matrix M_t."""

    def __init__(
        self,
        dim_k: int = 384,
        dim_v: int | None = None,
        *,
        decay: float = 0.999,
        surprise_threshold: float = 0.12,
        one_shot_beta: bool = True,
    ) -> None:
        self.dim_k = int(dim_k)
        self.dim_v = int(dim_v if dim_v is not None else dim_k)
        self.decay = float(decay)
        self.surprise_threshold = float(surprise_threshold)
        self.one_shot_beta = bool(one_shot_beta)
        self.M = np.zeros((self.dim_v, self.dim_k), dtype=np.float32)
        self.writes = 0

    @staticmethod
    def _unit(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else v

    def read(self, key: np.ndarray) -> np.ndarray:
        """Recall value vector v_hat = M @ k_unit in O(d_v * d_k) (<0.1 ms)."""
        k = self._unit(key)
        return (self.M @ k).astype(np.float32)

    def surprise(self, key: np.ndarray, value: np.ndarray) -> float:
        """Prediction error norm relative to target value norm."""
        k = self._unit(key)
        v = np.asarray(value, dtype=np.float32).reshape(-1)
        err = v - (self.M @ k)
        return float(np.linalg.norm(err) / (float(np.linalg.norm(v)) + 1e-8))

    def write(self, key: np.ndarray, value: np.ndarray, *, force: bool = False) -> FastWriteResult:
        """Update M_t in one forward pass if prediction surprise exceeds threshold."""
        k = self._unit(key)
        v = np.asarray(value, dtype=np.float32).reshape(-1)
        pred = self.M @ k
        err = v - pred
        surp = float(np.linalg.norm(err) / (float(np.linalg.norm(v)) + 1e-8))
        if not force and surp < self.surprise_threshold:
            return FastWriteResult(written=False, surprise=surp, beta=0.0, writes_total=self.writes)

        # In one-shot mode, beta=1.0 guarantees exact first-sight recall (M_new @ k == v)
        # while slight decay preserves bounded capacity across hundreds of writes.
        beta = 1.0 if self.one_shot_beta else float(min(1.0, max(0.35, surp)))
        if self.decay < 1.0:
            self.M *= self.decay
            # Recompute residual after decay so M_new @ k matches v cleanly
            err = v - (self.M @ k)
        self.M += (beta * np.outer(err, k)).astype(np.float32)
        self.writes += 1
        return FastWriteResult(written=True, surprise=surp, beta=beta, writes_total=self.writes)

    def batch_write(self, keys: np.ndarray, values: np.ndarray, *, passes: int = 2) -> int:
        """Consolidate multiple (k, v) associations cleanly via iterative Delta-Rule projection."""
        k_arr = np.asarray(keys, dtype=np.float32)
        v_arr = np.asarray(values, dtype=np.float32)
        if k_arr.ndim == 1:
            k_arr = k_arr[None, :]
            v_arr = v_arr[None, :]
        written = 0
        for _ in range(max(1, int(passes))):
            for k, v in zip(k_arr, v_arr):
                res = self.write(k, v, force=True)
                if res.written:
                    written += 1
        return written

    def memory_bytes(self) -> int:
        return int(self.M.nbytes)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".tmp.{os.getpid()}.npz")
        np.savez_compressed(
            tmp,
            M=self.M,
            meta=np.asarray([self.dim_k, self.dim_v, self.writes], dtype=np.int64),
            params=np.asarray([self.decay, self.surprise_threshold, 1.0 if self.one_shot_beta else 0.0], dtype=np.float32),
        )
        os.replace(tmp, p)

    @classmethod
    def load(cls, path: Path | str) -> DeltaRuleFastMemory:
        p = Path(path)
        data = np.load(p)
        meta = data["meta"]
        params = data["params"]
        inst = cls(
            dim_k=int(meta[0]),
            dim_v=int(meta[1]),
            decay=float(params[0]),
            surprise_threshold=float(params[1]),
            one_shot_beta=bool(float(params[2]) > 0.5),
        )
        inst.M = data["M"].astype(np.float32)
        inst.writes = int(meta[2])
        return inst


class VerbatimStore:
    """Lossless exact-key + prefix sidecar for paths, symbols, flags, and error codes."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}

    def put(self, key: str, value: str, *, kind: str = "symbol", source_hash: str = "") -> None:
        norm = str(key or "").strip().lower()
        if not norm:
            return
        self._entries[norm] = {
            "key": str(key).strip(),
            "value": str(value),
            "kind": str(kind),
            "source_hash": str(source_hash),
        }

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(str(key or "").strip().lower())

    def search_prefix(self, prefix: str, *, limit: int = 8) -> list[dict[str, Any]]:
        norm = str(prefix or "").strip().lower()
        if not norm:
            return []
        hits = [v for k, v in self._entries.items() if k.startswith(norm) or norm in k]
        hits.sort(key=lambda d: (not d["key"].lower().startswith(norm), len(d["key"]), d["key"]))
        return hits[:limit]

    def match_in_text(self, text: str, *, limit: int = 6) -> list[dict[str, Any]]:
        low = (text or "").lower()
        if not low or not self._entries:
            return []
        hits = [v for k, v in self._entries.items() if len(k) >= 3 and k in low]
        hits.sort(key=lambda d: (-len(d["key"]), d["key"]))
        return hits[:limit]

    def invalidate_source(self, source_hash: str) -> int:
        if not source_hash:
            return 0
        drop = [k for k, v in self._entries.items() if v.get("source_hash") == source_hash]
        for k in drop:
            del self._entries[k]
        return len(drop)

    def __len__(self) -> int:
        return len(self._entries)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(self._entries, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    @classmethod
    def load(cls, path: Path | str) -> VerbatimStore:
        inst = cls()
        p = Path(path)
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                inst._entries = raw
        return inst
