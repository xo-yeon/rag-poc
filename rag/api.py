import os
from typing import Annotated

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from rag import search
from rag.answer import answer, compose
from rag.store import ROOT, DatabaseError, cache_get, cache_key, cache_put, retrieve, summary

load_dotenv(ROOT / ".env")
MIN_SCORE = search.RERANK_MIN_SCORE
INSUFFICIENT = "수집한 자료에서 질문에 답할 근거를 찾지 못했습니다."
app = FastAPI(title="공공정책 RAG PoC")


@app.get("/", include_in_schema=False)
def prototype():
    return FileResponse(ROOT / "web" / "index.html")


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    top_k: int = Field(default=5, ge=1, le=10)


def search(query):
    try:
        return retrieve(query.question, query.top_k)
    except (DatabaseError, ValueError) as exc:
        raise HTTPException(503, "Neon 색인 또는 DATABASE_URL을 확인해 주세요. python -m rag.store") from exc


@app.get("/health")
def health():
    try:
        return {**summary(), "min_score": MIN_SCORE}
    except (DatabaseError, ValueError) as exc:
        raise HTTPException(503, "Neon 색인 또는 DATABASE_URL을 확인해 주세요. python -m rag.store") from exc


@app.post("/search")
def search_only(query: Question):
    return {"chunks": search(query), "min_score": MIN_SCORE}


@app.post("/ask")
def ask(query: Question):
    cache_key_ = cache_key(query.question, query.top_k)
    try:
        cached = cache_get(cache_key_)
    except (DatabaseError, ValueError):
        cached = None
    if cached:
        return {**cached, "cached": True}
    chunks = search(query)
    eligible = [chunk for chunk in chunks if chunk["score"] >= MIN_SCORE]
    result = {
        "answer": INSUFFICIENT,
        "citations": [],
        "chunks": chunks,
        "min_score": MIN_SCORE,
        "model": None,
        "evaluation": None,
    }
    if not eligible:
        return result

    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, ".env에 ANTHROPIC_API_KEY를 설정해 주세요.")
    try:
        units, model, evaluation = answer(query.question, eligible, key)
    except anthropic.APIStatusError as exc:
        hint = "Claude 인증 또는 결제 설정을 확인해 주세요." if exc.status_code in (401, 402, 403) else "Claude 요청을 처리하지 못했습니다."
        raise HTTPException(502, f"{hint} (HTTP {exc.status_code})") from None
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Claude API에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요.") from None
    result["model"] = model
    result["evaluation"] = evaluation
    if units:
        text, citations = compose(units, eligible)
        if citations:
            result["answer"], result["citations"] = text, citations
    if result["citations"] and evaluation.get("passed"):
        try:
            cache_put(cache_key_, result)
        except DatabaseError:
            pass
    return result
