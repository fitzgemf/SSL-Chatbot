"""
ingest.py — Document ingestion pipeline for the SSL/TLS RAG chatbot.

Sources:
  - Four UMB Sustainable Solutions Lab URLs (scraped via BeautifulSoup)
  - PDF files in data/ (loaded via pypdf)

Pipeline:
  1. Scrape / load raw text
  2. Chunk with RecursiveCharacterTextSplitter (~400 tokens, 50-token overlap)
  3. Embed with HuggingFace all-MiniLM-L6-v2
  4. Store in ChromaDB collection "ssl_knowledge" with source metadata
"""

from __future__ import annotations

import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

URLS = [
    "https://www.umb.edu/ssl/",
    "https://www.umb.edu/ssl/projects/",
    "https://www.cliircenter.org/",
]

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "ssl_knowledge"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ~400 tokens ≈ 1600 characters for this model (4 chars/token heuristic)
CHUNK_SIZE = 1600
CHUNK_OVERLAP = 200  # ~50 tokens


# ---------------------------------------------------------------------------
# Step 1 — Load documents
# ---------------------------------------------------------------------------

def scrape_url(url: str) -> Document | None:
    """Fetch a page, strip boilerplate tags, return a single Document."""
    print(f"  Scraping: {url}")
    try:
        resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    except requests.RequestException as exc:
        print(f"    WARNING: could not reach {url}: {exc}")
        return None

    if resp.status_code != 200:
        print(f"    WARNING: skipping {url} (HTTP {resp.status_code})")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    # Collapse runs of blank lines
    lines = [ln for ln in text.splitlines() if ln.strip()]
    clean_text = "\n".join(lines)

    if not clean_text:
        print(f"    WARNING: no text extracted from {url}")
        return None

    return Document(page_content=clean_text, metadata={"source": url, "type": "web"})


def load_urls(urls: list[str]) -> list[Document]:
    docs: list[Document] = []
    for url in urls:
        doc = scrape_url(url)
        if doc:
            docs.append(doc)
        time.sleep(0.5)  # be polite to the server
    return docs


def load_pdfs(data_dir: Path = DATA_DIR) -> list[Document]:
    """Load every PDF in data_dir using pypdf directly."""
    docs: list[Document] = []
    pdf_files = sorted(data_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"  No PDF files found in {data_dir}")
        return docs

    for pdf_path in pdf_files:
        print(f"  Loading PDF: {pdf_path.name}")
        try:
            reader = PdfReader(str(pdf_path))
            pages_text = []
            for page in reader.pages:
                page_text = page.extract_text() or ""
                pages_text.append(page_text)
            full_text = "\n".join(pages_text).strip()
            if full_text:
                docs.append(
                    Document(
                        page_content=full_text,
                        metadata={"source": pdf_path.name, "type": "pdf"},
                    )
                )
            else:
                print(f"    WARNING: no text extracted from {pdf_path.name}")
        except Exception as exc:
            print(f"    WARNING: failed to read {pdf_path.name}: {exc}")

    return docs


# ---------------------------------------------------------------------------
# Step 2 — Chunk
# ---------------------------------------------------------------------------

def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []
    for doc in docs:
        split = splitter.split_documents([doc])
        # Tag each chunk with its index within its source document
        for idx, chunk in enumerate(split):
            chunk.metadata["chunk_index"] = idx
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# Step 3 & 4 — Embed and store
# ---------------------------------------------------------------------------

def store_chunks(chunks: list[Document]) -> Chroma:
    print(f"\nEmbedding {len(chunks)} chunks with '{EMBEDDING_MODEL}'...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )
    return vectorstore


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_ingestion():
    print("=" * 60)
    print("SSL/TLS Chatbot — Document Ingestion Pipeline")
    print("=" * 60)

    # --- Load ---
    print("\n[1/4] Scraping URLs...")
    web_docs = load_urls(URLS)

    print("\n[2/4] Loading PDFs...")
    pdf_docs = load_pdfs()

    all_docs = web_docs + pdf_docs
    total_sources = len(all_docs)

    if total_sources == 0:
        print("\nNo documents loaded. Aborting.")
        return

    # --- Chunk ---
    print(f"\n[3/4] Chunking {total_sources} document(s)...")
    chunks = chunk_documents(all_docs)
    print(f"  → {len(chunks)} chunks created")

    # --- Embed + store ---
    print("\n[4/4] Storing embeddings in ChromaDB...")
    store_chunks(chunks)

    # --- Summary ---
    print("\n" + "=" * 60)
    print("Ingestion complete.")
    print(f"  Documents ingested : {total_sources}")
    print(f"    Web pages        : {len(web_docs)}")
    print(f"    PDFs             : {len(pdf_docs)}")
    print(f"  Chunks stored      : {len(chunks)}")
    print(f"  Collection         : {COLLECTION_NAME}")
    print(f"  ChromaDB path      : {CHROMA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    run_ingestion()
