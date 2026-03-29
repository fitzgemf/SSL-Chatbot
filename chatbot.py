"""
chatbot.py — RAG pipeline: retrieve → prompt → Groq (llama3-8b-8192) generation.

Returns both the answer text and a citations list mapping each source chunk
that informed the response.
"""

from __future__ import annotations

import os
import textwrap
from dataclasses import dataclass, field

from groq import Groq
from dotenv import load_dotenv

from retrieval import build_citations, format_context, retrieve_with_scores

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GROQ_MODEL = "llama-3.1-8b-instant"
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.3

# Chunks below this similarity score are considered off-topic.
# Score range: 0 (irrelevant) → 1 (identical).
RELEVANCE_THRESHOLD = 0.15

REFUSAL_MESSAGE = "I don't have enough information to answer that."

# ---------------------------------------------------------------------------
# Response dataclass
# ---------------------------------------------------------------------------

@dataclass
class RAGResponse:
    answer: str
    citations: list[dict] = field(default_factory=list)
    refused: bool = False

    def pretty(self) -> str:
        lines = [f"Answer:\n{self.answer}"]
        if self.citations:
            lines.append("\nSources:")
            for c in self.citations:
                lines.append(
                    f"  [{c['ref']}] {c['source']}  "
                    f"(chunk {c['chunk_index']}, score {c['score']:.3f})"
                )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM — Groq Inference API
# ---------------------------------------------------------------------------

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def call_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(context: str, question: str) -> str:
    return (
        "<s>[INST] You are a knowledgeable assistant for the UMB Sustainable "
        "Solutions Lab (SSL). Answer the question using ONLY the context below. "
        "Where possible, cite the source reference numbers like [1], [2], etc. "
        "If the context does not contain enough information, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question} [/INST]"
    )


# ---------------------------------------------------------------------------
# Core RAG function
# ---------------------------------------------------------------------------

def answer(question: str) -> RAGResponse:
    """Retrieve relevant chunks, call the LLM, and return answer + citations."""

    # 1. Retrieve
    results = retrieve_with_scores(question)

    # 2. Filter by relevance threshold
    relevant = [(doc, score) for doc, score in results if score >= RELEVANCE_THRESHOLD]

    if not relevant:
        return RAGResponse(answer=REFUSAL_MESSAGE, citations=[], refused=True)

    # 3. Build context and citations
    context = format_context(relevant)
    citations = build_citations(relevant)

    # 4. Build prompt
    prompt = build_prompt(context, question)

    # 5. Call LLM
    raw_answer = call_llm(prompt)

    return RAGResponse(answer=raw_answer.strip(), citations=citations)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

DEMO_QUESTIONS = [
    "What is the mission of the Sustainable Solutions Lab?",
    "Who leads the SSL and what are their roles?",
    "What is the Northeast Climate Justice Research Collaborative?",
    "What research projects is SSL currently working on?",
    "What is the Climate Careers Curricula Initiative?",
    "What events has SSL hosted recently?",
    "What is the Climate Adaptation Forum?",
    "How does SSL work with community organizations?",
    "What research is available on the SSL Scholarworks page?",
    "How can someone contact or get involved with SSL?",
]


def run_demo():
    print("=" * 70)
    print("SSL RAG Chatbot — Demo")
    print("=" * 70)

    for i, question in enumerate(DEMO_QUESTIONS, 1):
        print(f"\n{'─' * 70}")
        print(f"Q{i}: {question}")
        print("─" * 70)

        response = answer(question)

        # Wrap long answer lines for readability
        wrapped = textwrap.fill(response.answer, width=70)
        print(wrapped)

        if response.citations:
            print("\nSources:")
            for c in response.citations:
                print(
                    f"  [{c['ref']}] {c['source']}  "
                    f"(chunk {c['chunk_index']}, score {c['score']:.3f})"
                )

    print(f"\n{'=' * 70}")
    print("Demo complete.")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        resp = answer(question)
        print(resp.pretty())
    else:
        run_demo()
