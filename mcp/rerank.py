"""Optional offline passage scorer. Only the explicit --install command accesses the network."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import sys
import urllib.request


_DIR = Path(__file__).resolve().parents[1] / "models" / "workspace-reranker"
_RANKER = ("https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L-2-v2/resolve/"
           "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc/")
_ENCODER = ("https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/"
            "4ca70771034acceecb2e72475f72050fcdde4ddc/")
_FILES = {
    "model.onnx": (_RANKER + "onnx/model.onnx", "0eac39ee56a3edf98d0beee17fa1bb368a5a1d8c8671b5afd6dd71677f8d8496"),
    "tokenizer.json": (_RANKER + "tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    "encoder.onnx": (_ENCODER + "onnx/model.onnx", "84007b609c7a626b0adf825b1e36b839e705cd5995b4865b6e6696541d0a6350"),
    "encoder.json": (_ENCODER + "tokenizer.json", "a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393"),
}


def _verified(name: str, data: bytes) -> bytes:
    if hashlib.sha256(data).hexdigest() != _FILES[name][1]:
        raise ValueError(f"Unexpected checksum for {name}. Reinstall the workspace reranker.")
    return data


def install() -> None:
    _DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in _FILES.items():
        dest = _DIR / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        with urllib.request.urlopen(url, timeout=90) as response:
            data = _verified(name, response.read(80 * 1024 * 1024))
        dest.write_bytes(data)


class Reranker:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        def model(weights: str, vocab: str, length: int):
            tokenizer = Tokenizer.from_buffer(_verified(vocab, (_DIR / vocab).read_bytes()))
            tokenizer.enable_truncation(max_length=length)
            tokenizer.enable_padding()
            data = _verified(weights, (_DIR / weights).read_bytes())
            return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"]), tokenizer

        self.session, self.tokenizer = model("model.onnx", "tokenizer.json", 160)
        self.encoder, self.vocab = model("encoder.onnx", "encoder.json", 96)
        self.score("warm up", ["source passage"])

    @staticmethod
    def _inputs(batch):
        import numpy as np

        return {
            "input_ids": np.asarray([e.ids for e in batch], dtype=np.int64),
            "attention_mask": np.asarray([e.attention_mask for e in batch], dtype=np.int64),
            "token_type_ids": np.asarray([e.type_ids for e in batch], dtype=np.int64),
        }

    def score(self, request: str, documents: list[str]) -> list[float]:
        pairs = [(request[:512], re.sub(r"[\W_]+", " ", doc[:2400])) for doc in documents]
        return self.session.run(None, self._inputs(self.tokenizer.encode_batch(pairs)))[0][:, 0].tolist()

    def embed(self, texts: list[str]):
        import numpy as np

        batch = self._inputs(self.vocab.encode_batch(texts))
        tokens = self.encoder.run(None, batch)[0]
        pooled = np.einsum("btd,bt->bd", tokens, batch["attention_mask"].astype(np.float32))
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)


class PassageIndex:
    """Keep vectors private to this workspace; refresh by content, not reusable SQLite row IDs."""

    def __init__(self, scorer: Reranker):
        self.scorer = scorer
        self.cache = {}
        self.ids = []
        self.matrix = None

    def refresh(self, db) -> None:
        import numpy as np

        rows = db.execute("SELECT rowid, path, scope, tokens FROM passages ORDER BY rowid LIMIT 8193").fetchall()
        if not rows or len(rows) > 8192:
            if rows:
                print("Over 8192 passages; using lexical candidates with local reranking.", file=sys.stderr)
            self.ids, self.matrix, self.cache = [], None, {}
            return
        docs = [re.sub(r"[\W_]+", " ", f"{path} {scope} {tokens[:1200]}") for _, path, scope, tokens in rows]
        missing = list(dict.fromkeys(doc for doc in docs if doc not in self.cache))
        for i in range(0, len(missing), 32):
            batch = missing[i:i + 32]
            self.cache.update(zip(batch, self.scorer.embed(batch)))
        self.ids = [row[0] for row in rows]
        self.matrix = np.stack([self.cache[doc] for doc in docs])
        self.cache = dict(zip(docs, self.matrix))

    def nearest(self, request: str) -> list[int]:
        import numpy as np

        if self.matrix is None:
            return []
        scores = np.einsum("ij,j->i", self.matrix, self.scorer.embed([request[:512]])[0])
        return [self.ids[i] for i in np.argsort(-scores)[:24]]


@lru_cache(maxsize=1)
def load() -> Reranker | None:
    if not _DIR.exists():
        return None
    try:
        scorer = Reranker()
    except (ImportError, OSError, ValueError) as exc:
        print(f"Workspace reranker unavailable in {sys.executable}: {exc}. Using lexical retrieval.", file=sys.stderr)
        return None
    print("Workspace reranker ready (local CPU).", file=sys.stderr)
    return scorer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", required=True)
    parser.parse_args()
    install()
    if load() is None:
        parser.error("Install numpy, onnxruntime and tokenizers in the harness environment first.")
    print(f"Verified workspace reranker in {_DIR}")
