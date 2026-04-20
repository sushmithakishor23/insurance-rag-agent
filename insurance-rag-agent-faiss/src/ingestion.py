"""
ingestion.py
------------
Handles PDF loading, chunking, embedding, and storing into FAISS.
"""

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

load_dotenv()

FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "./data/faiss_index")


def load_pdfs(pdf_dir: str) -> List:
    """Load all PDFs from a directory."""
    docs = []
    pdf_paths = list(Path(pdf_dir).glob("*.pdf"))

    if not pdf_paths:
        raise ValueError(f"No PDF files found in {pdf_dir}")

    for path in pdf_paths:
        print(f"Loading: {path.name}")
        loader = PyPDFLoader(str(path))
        docs.extend(loader.load())

    print(f"Loaded {len(docs)} pages from {len(pdf_paths)} PDF(s)")
    return docs


def chunk_documents(docs: List, chunk_size: int = 800, chunk_overlap: int = 100) -> List:
    """
    Split documents into chunks.
    chunk_size=800 captures full insurance clauses.
    chunk_overlap=100 preserves context at boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks")
    return chunks


def build_vectorstore(chunks: List) -> FAISS:
    """Embed chunks and store in FAISS index."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    # Save index to disk
    Path(FAISS_INDEX_DIR).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(FAISS_INDEX_DIR)
    print(f"FAISS index saved to {FAISS_INDEX_DIR}")
    return vectorstore


def load_existing_vectorstore() -> FAISS:
    """Load an already-built FAISS index from disk."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(
        FAISS_INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def ingest(pdf_dir: str = "./data/uploads") -> FAISS:
    """Full ingestion pipeline: load -> chunk -> embed -> store."""
    docs = load_pdfs(pdf_dir)
    chunks = chunk_documents(docs)
    vectorstore = build_vectorstore(chunks)
    return vectorstore
