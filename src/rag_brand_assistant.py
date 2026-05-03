"""
Demo 2 — RAG over a brand knowledge document.

Ports the brand-reader subagent from the production system. In production it
is a Claude Code subagent with read access to the brand bible markdown files.
Here it is rebuilt as a classic LangChain RAG pipeline: chunk + embed +
retrieve + augment + answer.

The vector store is FAISS in-memory so no external service is required.
Embeddings are computed locally with a small sentence-transformer model.

Run:
    python src/rag_brand_assistant.py
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


load_dotenv()

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "rec_brand_sample.md"


def build_retrieval_chain() -> object:
    """Build a retrieval-augmented chain over the brand bible sample."""
    docs = TextLoader(str(DATA_PATH), encoding="utf-8").load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Responde en castellano peninsular usando solo la informacion "
                "del contexto proporcionado. Si la respuesta no esta en el "
                "contexto, di literalmente 'No esta en la biblia de marca'.\n\n"
                "Contexto:\n{context}",
            ),
            ("human", "{input}"),
        ]
    )

    model = ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=0.0,
        max_tokens=600,
    )

    document_chain = create_stuff_documents_chain(model, prompt)
    return create_retrieval_chain(retriever, document_chain)


def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("Missing ANTHROPIC_API_KEY in environment")

    chain = build_retrieval_chain()

    questions = [
        "Que palabras estan prohibidas al hablar de los jugadores?",
        "Cuales son los gates humanos obligatorios antes de publicar?",
        "Que hashtag se usa en piezas institucionales?",
    ]

    for question in questions:
        result = chain.invoke({"input": question})
        print(f"\nQ: {question}")
        print(f"A: {result['answer'].strip()}")


if __name__ == "__main__":
    main()
