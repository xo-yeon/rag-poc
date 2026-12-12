import json
import os
from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path
import sqlite3
from threading import Lock

import sqlite_vec

from rag import e5

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "data" / "documents.json"
USE_E5 = os.getenv("RAG_EMBEDDING_BACKEND") == "e5"
if USE_E5 and not hasattr(sqlite3.Connection, "enable_load_extension"):
    import pysqlite3 as sqlite3

DatabaseError = sqlite3.Error
DATABASE = ROOT / "data" / ("rag-e5.sqlite3" if USE_E5 else "rag.sqlite3")
MODEL = e5.MODEL if USE_E5 else "BAAI/bge-m3"
REVISION = e5.REVISION if USE_E5 else "5617a9f61b028005a4858fdac845db406aefb181"
DIMENSION = 384 if USE_E5 else 1024
ENCODER_LOCK = Lock()

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    publisher TEXT NOT NULL,
    published_at TEXT NOT NULL,
    url TEXT NOT NULL,
    license TEXT NOT NULL,
    license_url TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id),
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    UNIQUE(document_id, ordinal)
);
CREATE VIRTUAL TABLE IF NOT EXISTS vectors USING vec0(
    embedding float[{DIMENSION}] distance_metric=cosine
);
CREATE TABLE IF NOT EXISTS index_metadata (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    model TEXT NOT NULL,
    revision TEXT NOT NULL
);
"""


@contextmanager
def connect(path=DATABASE, *, readonly=True):
    uri = f"{path.as_uri()}?mode={'ro' if readonly else 'rwc'}"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.enable_load_extension(True)
        try:
            sqlite_vec.load(connection)
        finally:
            connection.enable_load_extension(False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
    finally:
        connection.close()


@lru_cache(maxsize=1)
def encoder():
    # Load the pinned checkpoint without asking the Hub to convert it in the background.
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    return SentenceTransformer(
        MODEL,
        revision=REVISION,
        device="cpu",
        model_kwargs={"use_safetensors": False, "weights_only": True},
    )


def embed(texts, *, query=False):
    with ENCODER_LOCK:
        if USE_E5:
            vectors = e5.encode(texts, query=query)
        else:
            vectors = encoder().encode(texts, batch_size=8, normalize_embeddings=True)
    return [sqlite_vec.serialize_float32(vector) for vector in vectors]


def chunk_text(text, size=500, overlap=100):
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


def index_documents():
    documents = json.loads(DOCUMENTS.read_text(encoding="utf-8"))
    if not documents:
        raise ValueError("색인할 문서가 없습니다.")
    chunks = [
        (document, ordinal, chunk)
        for document in documents
        for ordinal, chunk in enumerate(chunk_text(document["text"]), start=1)
    ]
    if not chunks:
        raise ValueError("색인할 청크가 없습니다.")
    print(f"문서 {len(documents)}건, 청크 {len(chunks)}개 임베딩 중", flush=True)
    vectors = embed([f"{document['title']}\n{chunk}" for document, _, chunk in chunks])
    with connect(readonly=False) as connection:
        connection.executescript(SCHEMA)
        with connection:
            connection.execute("DELETE FROM vectors")
            connection.execute("DELETE FROM chunks")
            connection.execute("DELETE FROM documents")
            connection.executemany("""
                INSERT INTO documents VALUES (
                    :id, :title, :publisher, :published_at, :url, :license, :license_url
                )
            """, documents)
            connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                [(rowid, document["id"], ordinal, chunk)
                 for rowid, (document, ordinal, chunk) in enumerate(chunks, start=1)],
            )
            connection.executemany(
                "INSERT INTO vectors(rowid, embedding) VALUES (?, ?)",
                enumerate(vectors, start=1),
            )
            connection.execute(
                "INSERT OR REPLACE INTO index_metadata VALUES (1, ?, ?)", (MODEL, REVISION)
            )
    print(f"색인 완료  {DATABASE}", flush=True)


def check_index(connection):
    metadata = connection.execute(
        "SELECT model, revision FROM index_metadata WHERE id = 1"
    ).fetchone()
    if not metadata or tuple(metadata) != (MODEL, REVISION):
        raise ValueError("색인을 다시 생성하세요. python -m rag.store")


def summary():
    with connect() as connection:
        check_index(connection)
        return {
            "documents": connection.execute("SELECT count(*) FROM documents").fetchone()[0],
            "chunks": connection.execute("SELECT count(*) FROM chunks").fetchone()[0],
            "embedding_model": MODEL,
        }


def retrieve(question, top_k):
    with connect() as connection:
        check_index(connection)
        vector = embed([question], query=True)[0]
        rows = connection.execute("""
            WITH nearest AS (
                SELECT rowid, distance FROM vectors WHERE embedding MATCH ? AND k = ?
            )
            SELECT d.title, d.publisher, d.published_at, d.url, d.license, d.license_url,
                   c.id AS chunk_id, c.ordinal AS chunk_number, c.text,
                   1.0 - nearest.distance AS score
            FROM nearest
            JOIN chunks c ON c.id = nearest.rowid
            JOIN documents d ON d.id = c.document_id
            ORDER BY nearest.distance, c.id
        """, (vector, top_k))
        return [dict(row) for row in rows]


if __name__ == "__main__":
    index_documents()
