"""
Embedding and vector store utilities for the LaTeX RAG system.
"""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List, Dict, Optional


def build_vector_store(
    texts: List[str], metadatas: List[Dict], save_path: Optional[str] = None
) -> FAISS:
    """
    Build and optionally save a FAISS vector store.

    Parameters
    ----------
    texts : list of str
        Documents to embed.
    metadatas : list of dict
        Metadata entries matching texts.
    save_path : str or None, optional
        If provided, saves FAISS index to this folder.

    Returns
    -------
    FAISS
        The vector store object.
    """
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_texts(texts=texts, embedding=embedding, metadatas=metadatas)

    if save_path is not None:
        db.save_local(save_path)

    return db


def load_vector_store(save_path: str) -> FAISS:
    """
    Load an existing FAISS vector store from disk.

    Parameters
    ----------
    save_path : str
        Folder where FAISS index was saved.

    Returns
    -------
    FAISS
        Loaded vector store.
    """
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.load_local(
        save_path, embeddings=embedding, allow_dangerous_deserialization=True
    )


def get_retriever(db: FAISS):
    """
    Create a retriever wrapper around the FAISS vector DB.

    Parameters
    ----------
    db : FAISS
        Vector store.

    Returns
    -------
    Retriever
        A retriever that returns top-k chunks.
    """
    return db.as_retriever(search_kwargs={"k": 5})


