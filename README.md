# Scientific PaperRAG

A Python-based assistant that extracts **text, equations, titles, authors, and abstracts** from LaTeX papers and ingests them directly into a **Retrieval-Augmented Generation (RAG)** pipeline. Unlike approaches that rely on PDF extraction, **Scientific PaperRAG** works with the original LaTeX documents to **preserve mathematical formulas, labels, and semantic structure**.

---

## Features

- Works directly on **LaTeX source files**, not PDFs
- Extracts **text chunks** with semantic sections (`Introduction`, `Results`, etc.)
- Extracts **equations** with surrounding context
- Extracts **title**, **authors**, and **abstract**
- Cleans LaTeX commands while preserving content
- Feeds data directly into a **RAG pipeline**
- Saves to **FAISS vector store** for retrieval

---

## Project Structure

```bash
.
├── config.py          # Paths and configuration (papers folder, vectorstore path, etc.)
├── embeddings_store.py # Build/load FAISS vector store
├── ingest.py         # Script to ingest all papers in the folder
├── extractor.py      # LaTeXRAGExtractor and helper classes
├── latex_processor.py # Low-level LaTeX parsing functions
├── papers/           # Folder containing LaTeX source papers
│   └── main_V2.tex #tex file of one of my papers
└── README.md






