import json
import hashlib
import os
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from rag import e5, search

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DatabaseError = psycopg.Error
MODEL = e5.MODEL
REVISION = e5.REVISION
DIMENSION = 384

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
DROP TABLE IF EXISTS chunks, documents, index_metadata, answer_cache CASCADE;
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    publisher TEXT NOT NULL,
    published_at TEXT NOT NULL,
    url TEXT NOT NULL,
    license TEXT NOT NULL,
    license_url TEXT NOT NULL
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id),
    ordinal INTEGER NOT NULL,
    locator TEXT NOT NULL,
    text TEXT NOT NULL,
    search_text TEXT NOT NULL,
    embedding vector({DIMENSION}) NOT NULL,
    UNIQUE(document_id, ordinal)
);
CREATE INDEX chunks_trgm ON chunks USING gin (search_text gin_trgm_ops);
CREATE INDEX chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE TABLE answer_cache (
    key TEXT PRIMARY KEY,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE index_metadata (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    model TEXT NOT NULL,
    revision TEXT NOT NULL
);
"""


@contextmanager
def connect():
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise ValueError(".env 또는 Vercel 환경 변수에 DATABASE_URL(Neon)을 설정해 주세요.")
    with psycopg.connect(url, row_factory=dict_row, connect_timeout=10) as connection:
        yield connection


def embed(texts, *, query=False):
    vectors = e5.encode(texts, query=query)
    return ["[" + ",".join(f"{float(value):.6f}" for value in vector) + "]" for vector in vectors]


def cache_key(question, top_k):
    return hashlib.sha256(f"{' '.join(question.split()).lower()}|{top_k}".encode()).hexdigest()


def cache_get(key):
    with connect() as connection:
        row = connection.execute("SELECT payload FROM answer_cache WHERE key = %s", (key,)).fetchone()
        return row["payload"] if row else None


def cache_put(key, payload):
    from psycopg.types.json import Jsonb

    with connect() as connection:
        connection.execute(
            "INSERT INTO answer_cache (key, payload) VALUES (%s, %s) "
            "ON CONFLICT (key) DO NOTHING", (key, Jsonb(payload)))


def chunk_text(text, size=800, overlap=120):
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            lower = start + size * 3 // 4
            boundary = max(text.rfind(separator, lower, end) for separator in ("\n", ". ", " "))
            if boundary >= lower:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end == len(text):
            break
        start = end - overlap


def write_index(documents, chunks):
    """documents: dicts; chunks: dicts(document_id, ordinal, locator, text, embed_text).

    Everything is replaced in one transaction, so searches keep using the old data until commit.
    """
    print(f"문서 {len(documents)}건, 청크 {len(chunks)}개 임베딩 중", flush=True)
    vectors = []
    for start in range(0, len(chunks), 256):
        vectors.extend(embed([chunk["embed_text"] for chunk in chunks[start:start + 256]]))
        print(f"  {min(start + 256, len(chunks))}/{len(chunks)}", flush=True)
    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute(SCHEMA)
            cursor.executemany("""
                INSERT INTO documents VALUES (
                    %(id)s, %(title)s, %(publisher)s, %(published_at)s,
                    %(url)s, %(license)s, %(license_url)s
                )
            """, documents)
            cursor.executemany(
                "INSERT INTO chunks VALUES (%s, %s, %s, %s, %s, %s, %s::vector)",
                [(rowid, chunk["document_id"], chunk["ordinal"], chunk["locator"], chunk["text"],
                  chunk["embed_text"], vector)
                 for rowid, (chunk, vector) in enumerate(zip(chunks, vectors), start=1)],
            )
            cursor.execute(
                "INSERT INTO index_metadata VALUES (1, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET model = EXCLUDED.model, revision = EXCLUDED.revision",
                (MODEL, REVISION),
            )
    print("Neon 색인 완료", flush=True)


def summary():
    with connect() as connection:
        metadata = connection.execute(
            "SELECT model, revision FROM index_metadata WHERE id = 1"
        ).fetchone()
        if not metadata or (metadata["model"], metadata["revision"]) != (MODEL, REVISION):
            raise ValueError("색인을 다시 생성하세요. python -m rag.store")
        return {
            "documents": connection.execute("SELECT count(*) AS n FROM documents").fetchone()["n"],
            "chunks": connection.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"],
            "embedding_model": MODEL,
        }


COLUMNS = """d.title, d.publisher, d.published_at, d.url, d.license, d.license_url,
                   c.id AS chunk_id, c.ordinal AS chunk_number, c.locator, c.text"""


def semantic_rows(connection, vector):
    return connection.execute(f"""
        SELECT {COLUMNS}, 1.0 - (c.embedding <=> %(v)s::vector) AS semantic_score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        ORDER BY c.embedding <=> %(v)s::vector, c.id
        LIMIT %(n)s
    """, {"v": vector, "n": search.CANDIDATES}).fetchall()


def keyword_rows(connection, question):
    terms = search.keyword_terms(question)
    patterns = ["%" + re.sub(r"([%_\\])", r"\\\1", term) + "%" for term in terms]
    hits = " + ".join(["(c.search_text ILIKE %s)::int"] * len(patterns)) or "0"
    rows = connection.execute(f"""
        SELECT {COLUMNS}, ({hits}) AS exact_hits,
               word_similarity(%s, c.search_text) AS keyword_score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        ORDER BY exact_hits DESC, keyword_score DESC, c.id
        LIMIT %s
    """, [*patterns, question, search.CANDIDATES]).fetchall()
    return [row for row in rows if row["exact_hits"] > 0 or row["keyword_score"] > 0.2]


def retrieve(question, top_k):
    vector = embed([question], query=True)[0]
    with connect() as connection:
        semantic = semantic_rows(connection, vector)
        keyword = keyword_rows(connection, question)
    fused = search.rrf(keyword, semantic)[:search.FUSED]
    return search.rerank(question, fused)[:top_k]
