"""
LaTeX document processing utilities for the RAG pipeline.

This module handles reading .tex files, chunking them into smaller segments,
and preparing metadata for vector store insertion. It wraps LaTeXRAGExtractor
into a clean interface for the rest of the system.

Functions
---------
process_latex_file(path: str) -> tuple[list[str], list[dict]]:
    Loads a LaTeX file, extracts text chunks, and returns text + metadata.
"""

from extractor import LaTeXRAGExtractor
from config import CHUNK_SIZE, CONTEXT_WINDOW


def process_latex_file(path: str):
    """
    Process a LaTeX (.tex) file into chunks suitable for a vector database.

    Parameters
    ----------
    path : str
        Path to the LaTeX file.

    Returns
    -------
    texts : list of str
        Text chunks extracted from the file.

    metadatas : list of dict
        Metadata associated with each text chunk (e.g., file name, position).
    """
    extractor = LaTeXRAGExtractor(
        chunk_size=CHUNK_SIZE,
        context_window=CONTEXT_WINDOW
    )

    result = extractor.process_file(path)
    entries = extractor.format_for_vector_db(result)

    texts = [entry["text"] for entry in entries]
    metadatas = [entry["metadata"] for entry in entries]

    return texts, metadatas
