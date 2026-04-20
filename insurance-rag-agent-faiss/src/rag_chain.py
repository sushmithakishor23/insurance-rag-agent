"""
rag_chain.py
------------
Builds the RAG chain: retriever + prompt + LLM + source citation.
"""

import os
from typing import Dict, Any

from dotenv import load_dotenv
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

INSURANCE_PROMPT_TEMPLATE = """You are an expert insurance policy assistant helping
underwriters and claims teams find accurate information from policy documents.

Use ONLY the information from the provided context to answer the question.
If the answer is not in the context, say "I could not find this information in the
provided policy documents." Do NOT make up information.

Always cite the specific section or page where you found the information.

Context:
{summaries}

Question: {question}

Answer with citations:"""

PROMPT = PromptTemplate(
    template=INSURANCE_PROMPT_TEMPLATE,
    input_variables=["summaries", "question"],
)


def build_rag_chain(vectorstore: FAISS) -> RetrievalQAWithSourcesChain:
    """Build a RAG chain with FAISS retriever and insurance-specific prompt."""
    llm = ChatOpenAI(
        model=OPENAI_MODEL,
        temperature=0,
        max_tokens=1000,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )

    chain = RetrievalQAWithSourcesChain.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True,
    )
    return chain


def query(chain: RetrievalQAWithSourcesChain, question: str) -> Dict[str, Any]:
    """Run a question through the RAG chain. Returns answer + sources."""
    result = chain.invoke({"question": question})

    sources = []
    for doc in result.get("source_documents", []):
        sources.append({
            "content": doc.page_content[:300] + "...",
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "N/A"),
        })

    return {
        "answer": result["answer"],
        "sources": sources,
    }
