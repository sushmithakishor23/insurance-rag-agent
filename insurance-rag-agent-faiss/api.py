"""
api.py
------
FastAPI backend exposing two endpoints:
  POST /ingest  - upload and index PDF documents
  POST /query   - ask a question against indexed documents
"""

import os
import shutil
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.ingestion import ingest, load_existing_vectorstore
from src.rag_chain import build_rag_chain, query

load_dotenv()

UPLOAD_DIR = "./data/uploads"
FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "./data/faiss_index")

Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Insurance Policy RAG API",
    description="Upload insurance PDFs and query them using RAG + LangChain + FAISS",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_chain = None


def get_chain():
    global _chain
    if _chain is None:
        if not Path(FAISS_INDEX_DIR).exists():
            raise HTTPException(
                status_code=400,
                detail="No documents indexed yet. Please upload PDFs first via /ingest."
            )
        vectorstore = load_existing_vectorstore()
        _chain = build_rag_chain(vectorstore)
    return _chain


class QueryRequest(BaseModel):
    question: str

class SourceDoc(BaseModel):
    content: str
    source: str
    page: int | str

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDoc]

class IngestResponse(BaseModel):
    message: str
    files_processed: List[str]


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(files: List[UploadFile] = File(...)):
    """Upload one or more PDF files and index them into FAISS."""
    global _chain

    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    saved_files = []
    for file in files:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} is not a PDF."
            )
        dest = Path(UPLOAD_DIR) / file.filename
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved_files.append(file.filename)

    vectorstore = ingest(UPLOAD_DIR)
    _chain = build_rag_chain(vectorstore)

    return IngestResponse(
        message=f"Successfully indexed {len(saved_files)} file(s).",
        files_processed=saved_files,
    )


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Ask a question about the indexed insurance documents."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chain = get_chain()
    result = query(chain, request.question)

    return QueryResponse(
        answer=result["answer"],
        sources=[SourceDoc(**s) for s in result["sources"]],
    )


@app.get("/health")
def health():
    return {"status": "ok", "indexed": Path(FAISS_INDEX_DIR).exists()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
