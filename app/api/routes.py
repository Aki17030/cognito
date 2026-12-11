import hmac
import logging
import re
from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter, UploadFile, File, HTTPException, Header
from pydantic import BaseModel, Field
from app.core.config import get_settings
from app.rag.workflow import ask
from app.rag.vectorstore import (
    add_documents,
    delete_session_documents,
    list_session_documents,
)
from app.services.ingestion import load_file, chunk_documents, SUPPORTED
from app.services.audit import clear_session_history, get_session_history, write_audit

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")
_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB


def _validate_session_id(raw: str) -> str:
    sid = raw.strip()
    if not sid:
        return ""
    if sid.lower() == "shared" or not _SESSION_RE.fullmatch(sid):
        raise HTTPException(status_code=400, detail="Invalid session ID")
    return sid


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


@router.get("/health")
def health():
    settings = get_settings()
    return {"status": "ok", "service": settings.app_name}


@router.get("/documents")
def get_documents(x_session_id: str = Header(default="")):
    session_id = _validate_session_id(x_session_id)
    return {"documents": list_session_documents(session_id or None)}


@router.delete("/documents")
def clear_documents(x_session_id: str = Header(default="")):
    session_id = _validate_session_id(x_session_id)
    if not session_id:
        raise HTTPException(status_code=401, detail="Provide X-Session-Id")
    deleted = delete_session_documents(session_id)
    return {"deleted_chunks": deleted}


@router.get("/history")
def get_history(x_session_id: str = Header(default="")):
    session_id = _validate_session_id(x_session_id)
    return {"history": get_session_history(session_id) if session_id else []}


@router.delete("/history")
def delete_history(x_session_id: str = Header(default="")):
    session_id = _validate_session_id(x_session_id)
    if not session_id:
        raise HTTPException(status_code=401, detail="Provide X-Session-Id")
    clear_session_history(session_id)
    return {"status": "cleared"}


@router.post("/chat")
def chat(payload: ChatRequest, x_session_id: str = Header(default="")):
    session_id = _validate_session_id(x_session_id)
    try:
        result = ask(payload.question, session_id=session_id)
        trace = result.get("trace", [])
        citations = result.get("citations", [])
        write_audit(
            payload.question,
            result["source_used"],
            trace,
            session_id=session_id,
            answer=result["answer"],
            citations=citations,
        )

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": trace,
            "citations": citations,
            "rewritten_query": result.get("current_query", payload.question),
        }
    except Exception as exc:
        logger.exception("Error processing chat request")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your request.",
        ) from exc


@router.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    x_session_id: str = Header(default=""),
    x_admin_key: str = Header(default=""),
):
    settings = get_settings()

    if x_admin_key:
        if not settings.admin_api_key:
            raise HTTPException(status_code=503, detail="Admin upload is not configured")
        if not hmac.compare_digest(x_admin_key, settings.admin_api_key):
            raise HTTPException(status_code=401, detail="Invalid admin key")
        target_session = "shared"
    else:
        session_id = _validate_session_id(x_session_id)
        if not session_id:
            raise HTTPException(status_code=401, detail="Provide X-Session-Id or X-Admin-Key")
        target_session = session_id

    safe_name = Path(file.filename or "").name
    suffix = Path(safe_name).suffix.lower()
    if not safe_name or suffix not in SUPPORTED:
        raise HTTPException(
            status_code=400,
            detail=f"Supported: {', '.join(sorted(SUPPORTED))}",
        )

    if target_session != "shared":
        existing = [
            d for d in list_session_documents(target_session) if d["scope"] == target_session
        ]
        if len(existing) >= settings.max_session_docs:
            raise HTTPException(
                status_code=429,
                detail=f"Session limit of {settings.max_session_docs} documents reached.",
            )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"{uuid4().hex}_{safe_name}"

    try:
        total_bytes = 0
        with dest.open("wb") as out:
            while True:
                chunk_bytes = await file.read(_READ_CHUNK_BYTES)
                if not chunk_bytes:
                    break
                total_bytes += len(chunk_bytes)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {settings.max_upload_mb} MB limit.",
                    )
                out.write(chunk_bytes)

        docs = load_file(dest)
        chunks = chunk_documents(docs)
        for chunk in chunks:
            chunk.metadata["source"] = safe_name
            chunk.metadata["session_id"] = target_session
        ids = add_documents(chunks)
        return {
            "message": "Document indexed",
            "file": safe_name,
            "scope": target_session,
            "chunks": len(chunks),
            "ids_created": len(ids),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error ingesting document")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while ingesting the document.",
        ) from exc
    finally:
        dest.unlink(missing_ok=True)
