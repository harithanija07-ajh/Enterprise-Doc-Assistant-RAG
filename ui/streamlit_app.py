"""Streamlit front end: upload PDFs, ask questions, see answers with sources."""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="PDF Q&A (RAG)", page_icon="📄", layout="wide")
st.title("📄 Ask your PDF")
st.caption("Streamlit → FastAPI → LangChain + FAISS → Gemini")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- sidebar: upload ----------
with st.sidebar:
    st.header("1. Upload a PDF")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded and st.button("Process PDF", type="primary"):
        with st.spinner("Splitting, embedding and indexing..."):
            try:
                r = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=300,
                )
                if r.ok:
                    info = r.json()
                    st.success(
                        f"{info['file']}: {info['pages']} pages, {info['chunks']} chunks")
                else:
                    st.error(r.json().get("detail", r.text))
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the API. Is uvicorn running?")

    st.header("Settings")
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 10, 4)

    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.caption(
            f"API ok · model: {health['model']} · index ready: {health['index_ready']}")
    except Exception:
        st.caption("API offline")

# ---------- chat history ----------


def render_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(
                f"**[{s['id']}] {s['file']} — page {s['page']}** (distance {s['score']})")
            st.caption(s["snippet"] + "...")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

# ---------- ask ----------
if question := st.chat_input("Ask a question about your PDF"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question, "top_k": top_k},
                    timeout=120,
                )
                if r.ok:
                    data = r.json()
                    st.markdown(data["answer"])
                    render_sources(data["sources"])
                    st.caption(
                        f"retrieval {data['retrieval_seconds']}s · generation {data['generation_seconds']}s"
                    )
                    st.session_state.messages.append(
                        {"role": "assistant",
                            "content": data["answer"], "sources": data["sources"]}
                    )
                else:
                    st.error(r.json().get("detail", r.text))
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the API. Is uvicorn running?")
