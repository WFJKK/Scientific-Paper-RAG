"""
Ingest all LaTeX papers and build the vector store.

Run:
    python ingest.py
"""

import os
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from latex_processor import process_latex_file
from embeddings_store import build_vector_store
from config import PAPERS_FOLDER, VECTORSTORE_PATH


def ingest_all_papers(folder: Path = PAPERS_FOLDER) -> tuple[list[str], list[dict]]:
    """
    Load and process all LaTeX files in a directory.

    Parameters
    ----------
    folder : Path
        Directory containing LaTeX files.

    Returns
    -------
    texts : list[str]
        Extracted text chunks from LaTeX files.
    metas : list[dict]
        Metadata associated with each text chunk.
    """
    texts, metas = [], []

    for file_path in Path(folder).glob("*.tex"):
        file_texts, file_metas = process_latex_file(file_path)
        texts.extend(file_texts)
        metas.extend(file_metas)

    return texts, metas


def main() -> None:
    print("\nIngesting LaTeX papers...\n")
    texts, metas = ingest_all_papers()
    build_vector_store(texts, metas, save_path=VECTORSTORE_PATH)
    print(f"\nVector store saved to {VECTORSTORE_PATH}\n")


if __name__ == "__main__":
    main()



