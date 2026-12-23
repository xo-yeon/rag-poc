"""Hybrid retrieval: pg_trgm keyword + pgvector semantic -> RRF -> BGE rerank."""

import math
import os
import re
from functools import lru_cache

CANDIDATES = 30  # per retriever
FUSED = 12       # chunks sent to the reranker (CPU-bound on a 1 vCPU function)
RRF_K = 60
RERANKER = "BAAI/bge-reranker-v2-m3-int8"
RERANK_MIN_SCORE = float(os.getenv("RAG_RERANK_MIN_SCORE", "0.5"))


def keyword_terms(question):
    """Whitespace tokens (food names, codes). Exact matches rank first."""
    seen = []
    for token in re.findall(r"[0-9A-Za-z가-힣._\-]+", question):
        if len(token) >= 2 and token not in seen:
            seen.append(token)
    return seen[:8]


def rrf(*rankings, k=RRF_K):
    scores = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            entry = scores.setdefault(row["chunk_id"], {"row": row, "rrf": 0.0})
            entry["rrf"] += 1.0 / (k + rank)
            entry["row"] = {**entry["row"], **row}
    merged = sorted(scores.values(), key=lambda item: (-item["rrf"], item["row"]["chunk_id"]))
    return [{**item["row"], "rrf_score": item["rrf"]} for item in merged]


REPO = "onnx-community/bge-reranker-v2-m3-ONNX"


@lru_cache(maxsize=1)
def reranker():
    """INT8 ONNX session with the memory arena off, so RAM stays near the model size."""
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    cache = os.getenv("FASTEMBED_CACHE_PATH") or None
    model = hf_hub_download(REPO, "onnx/model_int8.onnx", cache_dir=cache)
    tokenizer = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", cache_dir=cache))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.add_session_config_entry("session.disable_prepacking", "1")
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def logits(question, texts, batch_size=2):
    import numpy as np

    tokenizer, session = reranker()
    names = {item.name for item in session.get_inputs()}
    out = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer.encode_batch([(question, text) for text in texts[start:start + batch_size]])
        inputs = {
            "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64),
        }
        out.extend(float(value) for value in session.run(None, {k: v for k, v in inputs.items() if k in names})[0].reshape(-1))
    return out


def rerank(question, rows):
    if not rows:
        return []
    texts = [f"{row['title']}\n{row['text']}"[:900] for row in rows]
    values = logits(question, texts)
    scored = [
        {**row, "score": 1.0 / (1.0 + math.exp(-logit))}
        for row, logit in zip(rows, values)
    ]
    return sorted(scored, key=lambda row: (-row["score"], row["chunk_id"]))
