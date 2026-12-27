
"""Reusable PDF RAG pipeline for the FastAPI chatbot."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Separate Gemini database.
# Do not mix old HuggingFace embeddings with Gemini embeddings.
CHROMA_DIR = BASE_DIR / "chroma_db_gemini"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

COLLECTION_NAME = "deep_learning_gemini"

NOT_FOUND = "I could not find the answer in the document."


# --------------------------------------------------
# PROMPT
# --------------------------------------------------

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a question-answering assistant for an uploaded PDF.

Rules:
1. Answer using ONLY the provided context.
2. Carefully read all provided context before answering.
3. If the answer is available in the context, explain it clearly.
4. Combine information from multiple retrieved passages when useful.
5. If the context does not contain the answer, reply exactly:
   "I could not find the answer in the document."
6. Keep the answer clear and concise.
7. Never use outside knowledge or invent facts.
"""
    ),
    (
        "human",
        """Context:
{context}

Question:
{question}
"""
    ),
])


# --------------------------------------------------
# GEMINI EMBEDDINGS
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_embeddings():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing in environment variables.")

    print("Initializing Gemini embeddings...")
    print("Google API key present:", bool(api_key))

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )


# --------------------------------------------------
# VECTOR DATABASE
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_vectorstore():

    embeddings = get_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )


# --------------------------------------------------
# GEMINI LLM
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_llm():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing.")

    print("Initializing Gemini LLM...")
    print("Google API key present:", bool(api_key))

    return ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        google_api_key=api_key,
        temperature=0,
    )


# --------------------------------------------------
# PDF INGESTION
# --------------------------------------------------

def ingest_pdf(path, doc_id, filename, on_progress=None):
    """
    Load PDF, split into chunks, generate Gemini embeddings
    and store chunks in ChromaDB.

    Returns:
        page_count, chunk_count
    """

    if on_progress is None:
        on_progress = lambda percent: None

    print(f"Processing PDF: {filename}")

    # 1. Load PDF
    docs = PyPDFLoader(str(path)).load()

    if not docs:
        raise ValueError("No pages could be read from this PDF.")

    # 2. Split PDF into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError(
            "No extractable text found. Scanned PDFs need OCR first."
        )

    # 3. Add metadata
    for chunk in chunks:
        chunk.metadata.update({
            "doc_id": doc_id,
            "filename": filename,
        })

    print("Total pages:", len(docs))
    print("Total chunks:", len(chunks))

    # 4. Get ChromaDB
    store = get_vectorstore()

    # Delete old chunks if this document is being reprocessed
    store.delete(where={"doc_id": doc_id})

    # 5. Generate embeddings and store in batches
    batch_size = 16

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        ids = [
            f"{doc_id}-{start + i}"
            for i in range(len(batch))
        ]

        store.add_documents(
            documents=batch,
            ids=ids,
        )

        progress = int(
            100 * (start + len(batch)) / len(chunks)
        )

        on_progress(progress)

        print(f"Processed {progress}% of chunks")

    print("PDF processing completed successfully.")

    return len(docs), len(chunks)


# --------------------------------------------------
# FOLLOW-UP QUESTION REWRITING
# --------------------------------------------------

def standalone_question(question, history):

    if not history:
        return question

    recent = history[-4:]

    chat_history = "\n".join(
        f"{message.get('role', 'user')}: "
        f"{str(message.get('content', ''))[:600]}"
        for message in recent
    )

    result = get_llm().invoke(
        "Rewrite the last question so it makes sense on its own. "
        "If it already makes sense, repeat it unchanged. "
        "Output only the question.\n\n"
        f"Chat history:\n{chat_history}\n\n"
        f"Last question: {question}"
    )

    rewritten = getattr(result, "content", result)

    return str(rewritten).strip() or question


# --------------------------------------------------
# ANSWER QUESTION
# --------------------------------------------------

def answer_question(doc_id, question, history=()):

    # 1. Rewrite follow-up question
    query = standalone_question(question, list(history))

    # 2. Get vector database
    vectorstore = get_vectorstore()

    # 3. MMR retrieval
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5,
            "filter": {"doc_id": doc_id},
        },
    )

    retrieved_docs = retriever.invoke(query)

    useful_docs = [
        doc for doc in retrieved_docs
        if doc.page_content.strip()
    ]

    if not useful_docs:
        return {
            "answer": NOT_FOUND,
            "sources": [],
        }

    # 4. Create context
    context = "\n\n".join(
        doc.page_content for doc in useful_docs
    )

    # 5. Generate answer using Gemini
    response = get_llm().invoke(
        PROMPT.invoke({
            "context": context,
            "question": query,
        })
    )

    answer_content = getattr(response, "content", response)

    if isinstance(answer_content, list):
        answer = "\n".join(
            str(item.get("text", ""))
            if isinstance(item, dict)
            else str(item)
            for item in answer_content
        ).strip()
    else:
        answer = str(answer_content).strip()

    # 6. Extract source pages
    sources = []

    if answer != NOT_FOUND:

        seen = set()

        for doc in useful_docs:

            page_index = doc.metadata.get("page", 0)

            try:
                page_number = int(page_index) + 1
            except (TypeError, ValueError):
                page_number = 1

            key = (page_number, doc.page_content[:500])

            if key in seen:
                continue

            seen.add(key)

            sources.append({
                "page": page_number,
                "snippet": doc.page_content[:500],
            })

        sources.sort(
            key=lambda source: source["page"]
        )

    return {
        "answer": answer,
        "sources": sources,
    }


# --------------------------------------------------
# FOLLOW-UP SUGGESTIONS
# --------------------------------------------------

def suggest_followups(question, answer):

    if answer == NOT_FOUND:
        return []

    result = get_llm().invoke(
        "Write 3 short follow-up questions a reader might ask next. "
        "One per line, no numbering, nothing else.\n\n"
        f"Question: {question}\n"
        f"Answer: {answer}"
    )

    content = getattr(result, "content", result)

    text = str(content)

    lines = [
        line.strip(" -*0123456789.)")
        for line in text.splitlines()
    ]

    return [
        line for line in lines
        if line.endswith("?")
    ][:3]

