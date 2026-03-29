# SSL/TLS RAG Chatbot

A retrieval-augmented generation (RAG) chatbot focused on SSL/TLS topics, built with:

- **Embeddings**: `all-MiniLM-L6-v2` via `sentence-transformers` (local, no API key needed)
- **Vector store**: ChromaDB (persisted locally in `chroma_db/`)
- **Generation**: `mistralai/Mistral-7B-Instruct-v0.2` via HuggingFace Hub Inference API
- **UI**: Streamlit

---

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env` and fill in your token:

```
HUGGINGFACEHUB_API_TOKEN=hf_...
```

Get a free token at https://huggingface.co/settings/tokens (read access is sufficient).

---

## Usage

### 1. Ingest documents

**PDFs** — drop `.pdf` files into the `data/` directory, then run:

```bash
python ingest.py --pdfs
```

**Web pages**:

```bash
python ingest.py --url https://example.com/ssl-article
```

### 2. Launch the chatbot

```bash
streamlit run app.py
```

The sidebar lets you ingest new documents without leaving the UI.

### 3. CLI usage

Ask a question directly:

```bash
python chatbot.py "What is the TLS handshake process?"
```

Retrieve raw chunks:

```bash
python retrieval.py "What is certificate pinning?"
```

---

## Project Structure

```
ssl_chatbot/
├── ingest.py        # Document loading, chunking, and ChromaDB ingestion
├── retrieval.py     # Vectorstore loading and semantic search
├── chatbot.py       # RAG chain (retrieval + Mistral-7B generation)
├── app.py           # Streamlit UI
├── requirements.txt
├── .env             # HUGGINGFACEHUB_API_TOKEN (not committed)
└── data/            # Drop PDF files here for ingestion
```

---

## Notes

- The ChromaDB index is persisted in `chroma_db/` (created on first ingest).
- Ingesting the same source multiple times will add duplicate chunks — clear `chroma_db/` to start fresh.
- The HuggingFace Inference API has rate limits on free accounts; paid tiers or a local model server remove this constraint.
