"""Reusable PDF RAG pipeline for the FastAPI chatbot."""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings


from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
# Keep the web-upload database separate from the original chroma_db_hf.
CHROMA_DIR = BASE_DIR / os.getenv("CHROMA_DIR", "chroma_db_web")
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

NOT_FOUND = "I could not find the answer in the document."

PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a question-answering assistant for an uploaded PDF.

Rules:
1. Answer using ONLY the provided context.
2. Read all provided context before answering.
3. If the answer is available in the context, explain it clearly.
4. Combine information from multiple retrieved passages when useful.
5. If the context does not contain the answer, reply exactly:
   "I could not find the answer in the document."
6. Keep the answer clear and concise.
7. Never use outside knowledge or invent facts.
"""),
    ("human", """Context:
{context}

Question:
{question}
"""),
])


@lru_cache(maxsize=1)
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name="deep_learning_hf",
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )

@lru_cache(maxsize=1)
def get_llm():
    api_key = os.getenv("GOOGLE_API_KEY")

    # Debugging
    print("Google API key present:", bool(api_key))
    print("Google API key length:", len(api_key) if api_key else 0)
    print("Google API key prefix:", api_key[:5] if api_key else "MISSING")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing")

    return ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        google_api_key=api_key
    )





def ingest_pdf(path, doc_id, filename, on_progress=None):
    """Load, split, embed and store one PDF. Returns (page_count, chunk_count)."""
    if on_progress is None:
        on_progress = lambda percent: None

    docs = PyPDFLoader(str(path)).load()
    if not docs:
        raise ValueError("No pages could be read from this PDF.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError("No extractable text found. Scanned PDFs need OCR first.")

    for chunk in chunks:
        chunk.metadata.update(doc_id=doc_id, filename=filename)
        # PyPDFLoader stores page as a zero-based integer.

    store = get_vectorstore()

    # Remove any partial/old chunks from a previous failed attempt for this
    # same document, so a retry cannot leave stale extra chunks behind.
    store.delete(where={"doc_id": doc_id})

    for start in range(0, len(chunks), 32):
        batch = chunks[start:start + 32]
        ids = [f"{doc_id}-{start + i}" for i in range(len(batch))]
        store.add_documents(batch, ids=ids)
        on_progress(int(100 * (start + len(batch)) / len(chunks)))

    return len(docs), len(chunks)


def standalone_question(question, history):
    """Rewrite a follow-up question so retrieval can understand its context."""
    if not history:
        return question

    recent = history[-4:]
    chat_history = "\n".join(
        f"{message.get('role', 'user')}: {str(message.get('content', ''))[:600]}"
        for message in recent
    )
    result = get_llm().invoke(
        "Rewrite the last question so it makes sense on its own. "
        "If it already makes sense, repeat it unchanged. Output only the question.\n\n"
        f"Chat history:\n{chat_history}\n\nLast question: {question}"
    )
    rewritten = getattr(result, "content", result)
    return str(rewritten).strip() or question


def answer_question(doc_id, question, history=()):
    query = standalone_question(question, list(history))
    retriever = get_vectorstore().as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5,
            "filter": {"doc_id": doc_id},
        },
    )
    retrieved_docs = retriever.invoke(query)

    # Do not ask the LLM to answer from an empty context.
    useful_docs = [doc for doc in retrieved_docs if doc.page_content.strip()]
    if not useful_docs:
        return {"answer": NOT_FOUND, "sources": []}

    context = "\n\n".join(doc.page_content for doc in useful_docs)
    response = get_llm().invoke(
        PROMPT.invoke({"context": context, "question": query})
    )
    answer = str(getattr(response, "content", response)).strip()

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
        sources.sort(key=lambda source: source["page"])

    return {"answer": answer, "sources": sources}


def suggest_followups(question, answer):
    if answer == NOT_FOUND:
        return []

    result = get_llm().invoke(
        "Write 3 short follow-up questions a reader might ask next. "
        "One per line, no numbering, nothing else.\n\n"
        f"Question: {question}\nAnswer: {answer}"
    )
    text = str(getattr(result, "content", result))
    lines = [line.strip(" -*0123456789.)") for line in text.splitlines()]
    return [line for line in lines if line.endswith("?")][:3]
