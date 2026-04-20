"""
app.py
------
Streamlit UI for the Insurance Policy RAG Agent.
Run with: streamlit run app.py
"""

import os
import requests
import streamlit as st
from pathlib import Path

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Insurance Policy Q&A",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1a365d;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #4a5568;
        margin-bottom: 2rem;
    }
    .answer-box {
        background: #f0f7ff;
        border-left: 4px solid #3182ce;
        padding: 1rem 1.5rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    .source-box {
        background: #f7fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
    }
    .source-tag {
        background: #ebf8ff;
        color: #2b6cb0;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🛡️ Insurance Policy Q&A Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload your policy documents and ask questions — get cited, grounded answers instantly.</div>', unsafe_allow_html=True)

# ── Sidebar — Document Upload ─────────────────────────────────────────────────
with st.sidebar:
    st.header("📄 Upload Policy Documents")
    st.caption("Supported: PDF files only")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("📥 Index Documents", type="primary", use_container_width=True):
            with st.spinner("Indexing documents..."):
                try:
                    files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_files]
                    response = requests.post(f"{API_URL}/ingest", files=files, timeout=120)
                    if response.status_code == 200:
                        data = response.json()
                        st.success(data["message"])
                        for fname in data["files_processed"]:
                            st.write(f"✅ {fname}")
                        st.session_state["indexed"] = True
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to API. Make sure the FastAPI server is running on port 8000.")

    st.divider()
    st.header("💡 Sample Questions")
    sample_questions = [
        "What is the deductible for collision coverage?",
        "What events are excluded from coverage?",
        "What is the maximum liability limit?",
        "How do I file a claim?",
        "What is the grace period for missed payments?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True, key=q):
            st.session_state["prefill_question"] = q

    st.divider()
    st.caption("Built with LangChain · ChromaDB · OpenAI · FastAPI")

# ── Main — Chat Interface ─────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source(s) cited"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(f"""
                    <div class="source-box">
                        <span class="source-tag">Source {i}</span>
                        &nbsp;📄 {src['source']} · Page {src['page']}<br><br>
                        <em>{src['content']}</em>
                    </div>
                    """, unsafe_allow_html=True)

# Prefill from sidebar sample questions
prefill = st.session_state.pop("prefill_question", None)

# Chat input
question = st.chat_input("Ask a question about your policy documents...") or prefill

if question:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Get answer from API
    with st.chat_message("assistant"):
        with st.spinner("Searching policy documents..."):
            try:
                response = requests.post(
                    f"{API_URL}/query",
                    json={"question": question},
                    timeout=60,
                )
                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    sources = data["sources"]

                    st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

                    if sources:
                        with st.expander(f"📎 {len(sources)} source(s) cited"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"""
                                <div class="source-box">
                                    <span class="source-tag">Source {i}</span>
                                    &nbsp;📄 {src['source']} · Page {src['page']}<br><br>
                                    <em>{src['content']}</em>
                                </div>
                                """, unsafe_allow_html=True)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

                elif response.status_code == 400:
                    err = response.json().get("detail", "Bad request")
                    st.warning(f"⚠️ {err}")
                else:
                    st.error("Something went wrong. Please try again.")

            except requests.exceptions.ConnectionError:
                st.error("🔌 Cannot connect to the API server. Make sure it's running:\n```\npython api.py\n```")
