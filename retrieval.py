"""
retrieval.py — Load ChromaDB collection "ssl_knowledge" and retrieve
the top-K most similar chunks for a given query, with similarity scores.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_DIR = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "ssl_knowledge"
TOP_K = 4


def load_vectorstore() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


def retrieve_with_scores(
    query: str, k: int = TOP_K
) -> list[tuple[Document, float]]:
    """Return (document, similarity_score) pairs, highest score first.

    Chroma returns L2 distances — we convert to a cosine-like similarity
    in [0, 1] via  score = 1 / (1 + distance)  so that:
      distance → 0   ⟹  score → 1.0  (very relevant)
      distance → ∞   ⟹  score → 0.0  (irrelevant)
    """
    vectorstore = load_vectorstore()
    results = vectorstore.similarity_search_with_score(query, k=k)
    # Convert distance to similarity and sort best-first
    scored = [(doc, 1.0 / (1.0 + dist)) for doc, dist in results]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def retrieve(query: str, k: int = TOP_K) -> list[Document]:
    """Return top-K documents without scores (convenience wrapper)."""
    return [doc for doc, _ in retrieve_with_scores(query, k=k)]


def format_context(docs_with_scores: list[tuple[Document, float]]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt."""
    parts = []
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        source = doc.metadata.get("source", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", "?")
        parts.append(
            f"[{i}] source={source} | chunk={chunk_idx} | score={score:.3f}\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def build_citations(docs_with_scores: list[tuple[Document, float]]) -> list[dict]:
    """Return a structured citations list for the caller."""
    citations = []
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        citations.append(
            {
                "ref": i,
                "source": doc.metadata.get("source", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", "?"),
                "type": doc.metadata.get("type", "unknown"),
                "score": round(score, 3),
            }
        )
    return citations


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is the SSL?"
    results = retrieve_with_scores(query)
    print(format_context(results))
