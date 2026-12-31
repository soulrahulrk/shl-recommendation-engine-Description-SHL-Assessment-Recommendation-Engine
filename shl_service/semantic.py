"""CPU inference with the same pinned MiniLM encoder for queries and documents."""

import json
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import catalog

DIR = Path(__file__).resolve().parents[1] / "data/minilm"


@lru_cache(maxsize=1)
def encoder():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(DIR / "model_quint8_avx2.onnx"), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    tokenizer = Tokenizer.from_file(str(DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    return session, tokenizer


def normalized(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-9)


def encode(texts):
    session, tokenizer = encoder()
    encoded = tokenizer.encode_batch(texts)
    ids = np.array([e.ids for e in encoded], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
    inputs = {"input_ids": ids, "token_type_ids": np.zeros_like(ids), "attention_mask": mask}
    hidden = session.run(["last_hidden_state"], inputs)[0]
    return normalized((hidden * mask[:, :, None].astype(np.float32)).sum(axis=1))


def document(row):
    return f"{row['test_name']}. {row['description']} {' '.join(row['test_types'])}."


def build():
    rows = catalog()
    texts = [document(r) for r in rows]
    vectors = np.concatenate([encode(texts[i : i + 12]) for i in range(0, len(texts), 12)])
    np.save(DIR / "catalog.npy", vectors, allow_pickle=False)
    (DIR / "order.json").write_text(
        json.dumps([row["url"] for row in rows], indent=2) + "\n", encoding="utf-8"
    )
    print("Encoded", vectors.shape)


class SemanticIndex:
    def __init__(self):
        self.metadata = catalog()
        self.lock = Lock()
        self.matrix = np.load(DIR / "catalog.npy", allow_pickle=False)
        if self.matrix.shape != (len(self.metadata), 384) or json.loads(
            (DIR / "order.json").read_text(encoding="utf-8")
        ) != [r["url"] for r in self.metadata]:
            raise ValueError("Catalog has changed. Rebuild the semantic index.")
        encoder()

    def similarity(self, query):
        # Overlap windows so that required skills near the end of a long JD survive truncation.
        words = query.split()
        chunks = [
            " ".join(words[i : i + 125])
            for i in range(0, len(words), 105)
            if i == 0 or len(words) - i > 20
        ][:10]
        with self.lock:
            vectors = encode(chunks)
        matches = self.matrix @ vectors.T
        scores = 0.55 * matches.max(axis=1) + 0.45 * matches.mean(axis=1)
        return {r["url"]: float(score) for r, score in zip(self.metadata, scores)}


if __name__ == "__main__":
    build()
