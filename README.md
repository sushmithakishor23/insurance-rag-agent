# 🛡️ Insurance Policy RAG Agent

A production-grade Retrieval-Augmented Generation (RAG) system that lets underwriters and claims teams ask plain-English questions against insurance policy documents and get **grounded, cited answers** — powered by LangChain, ChromaDB, OpenAI, FastAPI, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green?logo=chainlink)
![FastAPI](https://img.shields.io/badge/FastAPI-0.112-teal?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.37-red?logo=streamlit)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-purple)

---

## 🎯 What It Does

| Feature | Details |
|---|---|
| 📄 PDF Ingestion | Upload one or many policy PDFs via UI or API |
| 🔍 Hybrid Retrieval | MMR-based semantic search over ChromaDB vector store |
| 🤖 Grounded Answers | GPT answers only from retrieved context — no hallucination |
| 📎 Source Citations | Every answer shows which document + page it came from |
| ⚡ FastAPI Backend | REST API for ingestion and querying |
| 🖥️ Streamlit UI | Clean chat interface with sidebar document upload |

---

## 🏗️ Architecture

```
User Question
      │
      ▼
Streamlit UI ──► FastAPI /query
                      │
                      ▼
              ChromaDB Retriever
              (MMR, top-5 chunks)
                      │
                      ▼
              LangChain RAG Chain
              (Insurance Prompt)
                      │
                      ▼
                 OpenAI GPT
                      │
                      ▼
          Answer + Source Citations
```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/insurance-rag-agent.git
cd insurance-rag-agent
```

### 2. Set up environment
```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add your OpenAI API key
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 4. Create data directories
```bash
mkdir -p data/uploads data/chroma_db
```

### 5. Start the FastAPI backend
```bash
python api.py
# API running at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 6. Start the Streamlit UI (new terminal)
```bash
streamlit run app.py
# UI running at http://localhost:8501
```

---

## 📡 API Reference

### `POST /ingest`
Upload and index PDF documents.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@policy1.pdf" \
  -F "files=@policy2.pdf"
```

**Response:**
```json
{
  "message": "Successfully indexed 2 file(s).",
  "files_processed": ["policy1.pdf", "policy2.pdf"]
}
```

### `POST /query`
Ask a question against indexed documents.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the deductible for collision coverage?"}'
```

**Response:**
```json
{
  "answer": "The deductible for collision coverage is $500 as stated in Section 3.2...",
  "sources": [
    {
      "content": "Section 3.2: The deductible for collision...",
      "source": "policy1.pdf",
      "page": 3
    }
  ]
}
```

### `GET /health`
Check if the API is running and documents are indexed.

---

## 🧠 Key Technical Decisions

| Decision | Reasoning |
|---|---|
| **chunk_size=800** | Captures full insurance clauses without splitting mid-sentence |
| **chunk_overlap=100** | Preserves context at chunk boundaries |
| **MMR retrieval** | Reduces redundant chunks, improves answer diversity |
| **temperature=0** | Deterministic answers — critical for insurance accuracy |
| **text-embedding-3-small** | Cost-efficient, strong semantic understanding |
| **ChromaDB persisted** | No re-embedding on restart — production ready |

---

## 🧪 Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## 📁 Project Structure

```
insurance-rag-agent/
├── src/
│   ├── ingestion.py      # PDF loading, chunking, ChromaDB indexing
│   └── rag_chain.py      # LangChain RAG chain with insurance prompt
├── tests/
│   └── test_rag_chain.py # Unit + integration tests
├── data/
│   ├── uploads/          # Uploaded PDFs (gitignored)
│   └── chroma_db/        # Vector store (gitignored)
├── api.py                # FastAPI backend
├── app.py                # Streamlit UI
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔧 Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | required | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-3.5-turbo` | Switch to `gpt-4o` for better quality |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | Where ChromaDB stores vectors |

---

## 🛣️ Roadmap

- [ ] Add hybrid search (BM25 + semantic) with re-ranking
- [ ] Multi-tenant support (separate collections per client)
- [ ] Streaming responses
- [ ] LangSmith tracing integration
- [ ] Docker Compose deployment

---

## 👩‍💻 Author

**Sushmitha Kishor** — GenAI & ML Engineer  
[LinkedIn](https://www.linkedin.com/in/kishorsushmitha/) · [Portfolio](https://sushmithakishor.github.io)
