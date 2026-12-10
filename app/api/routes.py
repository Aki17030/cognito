import hmac
import logging
import re
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Header
from pydantic import BaseModel, Field
from app.core.config import get_settings
from app.rag.workflow import ask
from app.rag.vectorstore import add_documents
from app.services.ingestion import load_file, chunk_documents, SUPPORTED
from app.services.audit import write_audit

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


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


@router.post("/chat")
def chat(payload: ChatRequest, x_session_id: str = Header(default="")):
    session_id = _validate_session_id(x_session_id)
    try:
        result = ask(payload.question, session_id=session_id)
        write_audit(payload.question, result["source_used"], result.get("trace", []))

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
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

    try:
        upload_dir = Path(settings.upload_dir) / target_session
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / safe_name
        dest.write_bytes(await file.read())
        docs = load_file(dest)
        chunks = chunk_documents(docs)
        for chunk in chunks:
            chunk.metadata["session_id"] = target_session
        ids = add_documents(chunks)
        return {
            "message": "Document indexed",
            "file": dest.name,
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
