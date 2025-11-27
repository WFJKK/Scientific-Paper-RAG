"""
Query interface for the LaTeX RAG system.

Run:
    python query.py
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from embeddings_store import load_vector_store, get_retriever
from rag_chain import create_rag_chain, query_rag
from config import VECTORSTORE_PATH



if __name__ == "__main__":
    print("\n=== Loading LaTeX RAG system ===\n")

    db = load_vector_store(VECTORSTORE_PATH)
    retriever = get_retriever(db)
    rag = create_rag_chain(retriever)

    print("Ready! Ask a question.\n")

    while True:
        q = input("Question: ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break

        result = query_rag(rag, retriever, q)

        print("\nAnswer:")
        print(result["answer"])

        print("\nSources:")
        for doc in result["source_documents"]:
            print(doc.metadata)

        print("\n" + "=" * 80 + "\n")
