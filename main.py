"""FastAPI entry point for Vercel."""

import os

os.environ.setdefault("RAG_EMBEDDING_BACKEND", "e5")

from rag.api import app
