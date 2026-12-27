"""FastAPI backend. Run: uvicorn app:app --reload"""
import hashlib
import json
import tempfile
import threading
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import rag

app = FastAPI(title="PDF RAG Chatbot")
MAX_BYTES = 50 * 1024 * 1024
rag.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
REGISTRY = rag.CHROMA_DIR / "documents.json"

# Protect registry reads/writes and serialize embedding jobs.
lock = threading.Lock()
ingest_lock = threading.Lock()


def load_registry():
    if not REGISTRY.exists():
        return {}
    try:
        data = json.loads(REGISTRY.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        # Keep a damaged registry for manual recovery instead of silently
        # overwriting it with an empty one.
        raise RuntimeError(f"Could not read document registry: {REGISTRY}")


documents = load_registry()
interrupted = False
for item in documents.values():
    if item.get("status") == "processing":
        item.update(status="failed", error="Server restarted during processing. Upload the PDF again.")
        interrupted = True


def persist_registry():
    """Atomically save the registry to avoid partially-written JSON."""
    temp_path = REGISTRY.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(REGISTRY)


if interrupted:
    with lock:
        persist_registry()


def update(doc_id, **fields):
    with lock:
        documents.setdefault(doc_id, {"id": doc_id}).update(fields)
        persist_registry()
        return dict(documents[doc_id])


def get_document(doc_id):
    with lock:
        item = documents.get(doc_id)
        return dict(item) if item else None


def process(path, doc_id, name):
    try:
        with ingest_lock:
            pages, chunks = rag.ingest_pdf(
                path, doc_id, name,
                lambda percent: update(doc_id, progress=percent),
            )
        update(doc_id, status="ready", progress=100, pages=pages, chunks=chunks, error=None)
    except Exception as exc:
        update(doc_id, status="failed", error=str(exc))
    finally:
        Path(path).unlink(missing_ok=True)


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class Question(BaseModel):
    doc_id: str
    question: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list)


class Answered(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=10000)


@app.get("/")
def home():
    index_path = rag.BASE_DIR / "static" / "index.html"
    if not index_path.is_file():
        raise HTTPException(500, "static/index.html was not found.")
    return FileResponse(index_path)


@app.get("/api/documents")
def list_documents():
    with lock:
        return [dict(item) for item in documents.values()]


@app.post("/api/documents")
def upload(background: BackgroundTasks, file: UploadFile = File(...)):
    try:
        data = file.file.read(MAX_BYTES + 1)
    finally:
        file.file.close()

    if len(data) > MAX_BYTES:
        raise HTTPException(413, "PDF is larger than 50 MB.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "That file is not a valid PDF.")

    # Content hash intentionally deduplicates identical PDF uploads.
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    current = get_document(doc_id)
    if current and current.get("status") in ("ready", "processing"):
        return current

    safe_name = Path(file.filename or "document.pdf").name
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(data)
        temp_name = tmp.name

    update(doc_id, name=safe_name, status="processing", progress=0, error=None)
    background.add_task(process, temp_name, doc_id, safe_name)
    return get_document(doc_id)


@app.post("/api/chat")
def chat(body: Question):
    doc = get_document(body.doc_id)
    if not doc or doc.get("status") != "ready":
        raise HTTPException(409, "This document is not ready yet.")

    try:
        history = [message.model_dump() for message in body.history]
        return rag.answer_question(body.doc_id, body.question.strip(), history)
    except Exception as exc:
        raise HTTPException(503, f"Could not answer. Check that Ollama is running. ({exc})")


@app.post("/api/followups")
def followups(body: Answered):
    try:
        return {"questions": rag.suggest_followups(body.question, body.answer)}
    except Exception:
        # Follow-up suggestions are optional and must not break chat.
        return {"questions": []}
