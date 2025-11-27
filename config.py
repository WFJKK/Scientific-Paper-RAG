"""
Configuration file for the LaTeX RAG system.

This module centralizes constants, API keys, model names, and hyperparameters
used across my RAG pipeline.


ANTHROPIC_MODEL : str
    The Claude model to use for answering questions.

EMBEDDING_MODEL : str
    HuggingFace sentence embedding model used to embed the document chunks.

CHUNK_SIZE : int
    Maximum number of characters per chunk extracted from LaTeX.

CONTEXT_WINDOW : int
    Maximum number of characters of surrounding context to include during
    extraction.

TOP_K : int
    Number of most similar chunks to retrieve during search.
"""

import os
from pathlib import Path

ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 10000
CONTEXT_WINDOW = 200
TOP_K = 8

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")


BASE_DIR = Path(__file__).parent
PAPERS_FOLDER = BASE_DIR / "papers"
VECTORSTORE_PATH = BASE_DIR / "vectorstore/faiss_index"

