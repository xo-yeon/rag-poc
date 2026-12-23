"""Hybrid retrieval: pg_trgm keyword + pgvector semantic -> RRF -> BGE rerank."""

import math
import os
import re
from functools import lru_cache

CANDIDATES = 30  # per retriever
FUSED = 20       # chunks sent to the reranker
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


@lru_cache(maxsize=1)
def reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=RERANKER)


def rerank(question, rows):
    if not rows:
        return []
    texts = [f"{row['title']}\n{row['text']}" for row in rows]
    logits = list(reranker().rerank(question, texts))
    scored = [
        {**row, "score": 1.0 / (1.0 + math.exp(-logit))}
        for row, logit in zip(rows, logits)
    ]
    return sorted(scored, key=lambda row: (-row["score"], row["chunk_id"]))
