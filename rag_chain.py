"""
RAG chain construction and querying utilities.

This module builds the LangChain RAG pipeline using:
    - A retriever (FAISS index)
    - A prompt template
    - The Claude LLM
    - Output parsing

It also exposes a single function `query_rag` that returns answers and sources.

Functions
---------
create_rag_chain(retriever) -> Runnable:
    Builds and returns the RAG pipeline.

query_rag(rag, retriever, question) -> dict:
    Runs a question through the RAG chain and returns the answer and source docs.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import RunnablePassthrough
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL


def create_rag_chain(retriever):
    """
    Create the LangChain RAG pipeline.

    Parameters
    ----------
    retriever : BaseRetriever
        Retriever that returns text chunks relevant to a query.

    Returns
    -------
    rag_chain : Runnable
        The full retrieval-augmented generation chain.
    """

    if not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY not set.")

    llm = ChatAnthropic(
        anthropic_api_key=ANTHROPIC_API_KEY,
        model=ANTHROPIC_MODEL,
        temperature=0.2,
        max_tokens=1500
    )

    template = """
    You are an expert assistant helping to answer questions about academic papers.
    Use only the provided context to answer. If the context does not contain the
    answer, say so.

    Context:
    {context}

    Question: {question}

    Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        """Join retrieved document chunks into a single context string."""
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def query_rag(rag, retriever, question):
    """
    Query the RAG pipeline and return the answer along with source chunks.

    Parameters
    ----------
    rag : Runnable
        The constructed RAG chain.

    retriever : BaseRetriever
        Retriever used to return source documents for inspection.

    question : str
        The question being asked.

    Returns
    -------
    output : dict
        {
            "answer": str,
            "source_documents": list[Document]
        }
    """
    answer = rag.invoke(question)
    sources = retriever.invoke(question)

    return {
        "answer": answer,
        "source_documents": sources
    }
