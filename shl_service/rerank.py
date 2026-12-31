"""In-process instruction model for scoring filtered catalog entries."""
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

MODEL = "google/flan-t5-small"
DIR = Path(__file__).resolve().parents[1] / "data/flan"
LOCK = threading.Lock()
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False

    def session(name):
        return ort.InferenceSession(
            str(DIR / f"{name}_model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )

    tokenizer = Tokenizer.from_file(str(DIR / "tokenizer.json"))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=192)
    return tokenizer, session("encoder"), session("decoder")


def configured(request=None):
    if os.getenv("SHL_RERANK") == "0":
        return False
    try:
        load()
        return True
    except Exception:
        log.warning("Instruction model unavailable")
        return False


def score(query, rows):
    """Score the first answer token instead of generating untrusted names or links."""
    import numpy as np

    tokenizer, encoder, decoder = load()
    yes, no = [tokenizer.encode(word).ids[0] for word in ("yes", "no")]
    role = " ".join(query.split()[:80])
    prompts = [
        f"Is the assessment relevant for this job? Answer yes or no. "
        f"Job: {role} Assessment: {r['name']}. {r['description'][:220]}"
        for r in rows
    ]
    encoded = tokenizer.encode_batch(prompts)
    ids = np.array([e.ids for e in encoded], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
    hidden = encoder.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
    logits = decoder.run(["logits"], {
        "input_ids": np.zeros((len(rows), 1), dtype=np.int64),
        "encoder_attention_mask": mask,
        "encoder_hidden_states": hidden,
    })[0]
    margins = logits[:, 0, yes] - logits[:, 0, no]
    if not np.isfinite(margins).all():
        raise ValueError("Invalid relevance values")
    return margins.tolist()


def reorder(query, candidates, limit, request=None):
    baseline = candidates[:limit]
    if len(candidates) < 2:
        return baseline, "not_needed"
    if not LOCK.acquire(timeout=2):
        return baseline, "busy"
    try:
        if not configured(request):
            return baseline, "unavailable"
        scores = []
        for start in range(0, len(candidates), 4):
            scores.extend(score(query, candidates[start:start + 4]))
        # Weighted Borda fusion. Preserve the influence of explicit skill matches.
        positions = sorted(range(len(candidates)), key=lambda i: -scores[i])
        ranks = {idx: rank for rank, idx in enumerate(positions)}
        order = sorted(range(len(candidates)), key=lambda i: 0.75 * i + 0.25 * ranks[i])
        return [candidates[i] for i in order[:limit]], "applied"
    except Exception:
        log.warning("Reranking failed, keeping hybrid order")
        return baseline, "inference_failed"
    finally:
        LOCK.release()
