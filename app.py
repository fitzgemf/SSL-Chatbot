"""
app.py — Streamlit web interface for the SSL Knowledge Assistant.

Run with:
    streamlit run app.py
"""

import streamlit as st
from chatbot import answer, RAGResponse

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SSL Knowledge Assistant – UMass Boston Sustainable Solutions Lab",
    page_icon="🌱",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("About this Assistant")
    st.markdown(
        """
        This chatbot answers questions grounded exclusively in documents
        from the **UMass Boston Sustainable Solutions Lab (SSL)**,
        including:

        - SSL website pages (mission, research, about)
        - SSL Projects page
        - CLIIR Center website
        - Any PDFs you have added to the `data/` folder

        **It will not answer questions outside these sources.**
        If it cannot find relevant information it will say so rather
        than guessing.
        """
    )
    st.divider()
    st.caption("Model: llama-3.1-8b-instant via Groq")
    st.caption("Embeddings: all-MiniLM-L6-v2 · Store: ChromaDB")

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

st.title("SSL Knowledge Assistant")
st.subheader("UMass Boston Sustainable Solutions Lab")
st.markdown("Ask a question about the SSL's mission, research, projects, or team.")

st.divider()

question = st.text_input(
    label="Your question",
    placeholder="e.g. What is the mission of the Sustainable Solutions Lab?",
    label_visibility="collapsed",
)

ask_clicked = st.button("Ask", type="primary", use_container_width=False)

# ---------------------------------------------------------------------------
# Handle query
# ---------------------------------------------------------------------------

if ask_clicked and question.strip():
    with st.spinner("Searching documents and generating answer..."):
        try:
            response: RAGResponse = answer(question.strip())
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    # Answer box
    st.markdown("### Answer")
    if response.refused:
        st.warning(f"⚠️ {response.answer}")
    else:
        st.info(response.answer)

    # Sources expander
    if response.citations:
        with st.expander("Sources", expanded=False):
            for c in response.citations:
                st.markdown(
                    f"**[{c['ref']}]** `{c['source']}`  "
                    f"— chunk {c['chunk_index']}, relevance score {c['score']:.3f}"
                )

elif ask_clicked and not question.strip():
    st.warning("Please enter a question before clicking Ask.")
