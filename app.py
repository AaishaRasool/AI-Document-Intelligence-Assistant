import os
import streamlit as st
from src.pdf_processor import extract_and_chunk_pdf
from src.vector_store import LightweightVectorStore
from src.rag_engine import generate_grounded_answer

st.set_page_config(page_title="Document Intelligence Assistant", layout="wide")
st.title("AI-Powered Document Intelligence Assistant")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = LightweightVectorStore()

vector_store: LightweightVectorStore = st.session_state.vector_store

with st.sidebar:
    st.header("1. API Configuration")
    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key_input = st.text_input(
        "Gemini API Key (Free at aistudio.google.com)",
        value=env_key,
        type="password",
        help="Uses GEMINI_API_KEY environment variable automatically if set.",
    )
    model_name = st.selectbox(
        "Gemini Free-Tier Model",
        options=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        index=0,
    )

    st.header("2. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents", type="primary") and uploaded_files:
        with st.spinner("Extracting text and indexing chunks..."):
            total_chunks = 0
            for pdf in uploaded_files:
                chunks = extract_and_chunk_pdf(pdf.read(), pdf.name)
                total_chunks += vector_store.add_chunks(chunks)
            st.success(f"Indexed {total_chunks} chunks from {len(uploaded_files)} file(s).")

    if st.button("Clear Knowledge Base"):
        vector_store.clear()
        st.info("Document index cleared.")

st.header("Ask a Question")
question = st.text_input("Enter your question about the uploaded PDFs:")

if question:
    with st.spinner("Searching documents and generating answer..."):
        matches = vector_store.search(question, top_k=4)
        answer = generate_grounded_answer(
            question=question,
            retrieved_chunks=matches,
            api_key=api_key_input,
            model=model_name,
        )

    st.subheader("Answer")
    st.write(answer)

    if matches:
        st.subheader("Source References")
        for i, match in enumerate(matches, start=1):
            with st.expander(
                f"Source {i}: {match['source']} - Page {match['page']} (Relevance: {match['score']})"
            ):
                st.write(match["text"])

