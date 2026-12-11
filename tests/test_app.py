import hashlib
import sqlite3
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from app.core.config import Settings, get_settings
from app.rag import vectorstore, workflow
from app.rag.state import EvidenceGrade, RouteDecision
from app.services.audit import init_db


class DeterministicFakeEmbeddings(Embeddings):
    """Simple deterministic 16-dim embeddings for local ChromaDB tests."""

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.lower().encode("utf-8")).digest()
        return [b / 255.0 for b in digest[:16]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture()
def isolated_app(tmp_path, monkeypatch):
    chroma_dir = tmp_path / "chroma"
    audit_db = tmp_path / "audit.db"
    upload_dir = tmp_path / "uploads"

    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(chroma_dir))
    monkeypatch.setenv("AUDIT_DB_PATH", str(audit_db))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("ADMIN_API_KEY", "test-secret-key")
    monkeypatch.setenv("MAX_RETRIES", "1")
    monkeypatch.setenv("MAX_UPLOAD_MB", "10")
    monkeypatch.setenv("MAX_SESSION_DOCS", "5")

    get_settings.cache_clear()
    vectorstore._embeddings = DeterministicFakeEmbeddings()
    vectorstore._vectorstore = None
    workflow._llm = None
    init_db()

    from app.main import app

    with TestClient(app) as client:
        yield client, tmp_path

    vectorstore._embeddings = None
    vectorstore._vectorstore = None
    workflow._llm = None
    get_settings.cache_clear()


def test_default_admin_key_is_not_change_me(monkeypatch):
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    s = Settings(_env_file=None)
    assert s.admin_api_key == ""
    assert s.admin_api_key != "change-me"


def test_health(isolated_app):
    client, _ = isolated_app
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_ingest_deletes_temp_file_and_lists_documents(isolated_app):
    client, tmp_path = isolated_app

    res = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "wrong-key"},
        files={"file": ("notes.txt", b"Sample document text.", "text/plain")},
    )
    assert res.status_code == 401

    res = client.post(
        "/api/ingest",
        headers={"X-Session-Id": "session-docs-1111"},
        files={"file": ("architecture.txt", b"COGNITO uses LangGraph and ChromaDB.", "text/plain")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["file"] == "architecture.txt"
    assert body["scope"] == "session-docs-1111"
    assert body["chunks"] >= 1

    # Raw uploaded file must be deleted from disk immediately after indexing
    upload_files = list((tmp_path / "uploads").rglob("*"))
    assert all(p.is_dir() for p in upload_files)

    # /api/documents should list the indexed document
    docs_res = client.get("/api/documents", headers={"X-Session-Id": "session-docs-1111"})
    assert docs_res.status_code == 200
    docs = docs_res.json()["documents"]
    assert any(d["name"] == "architecture.txt" and d["chunks"] >= 1 for d in docs)

    # /api/documents DELETE should clear that session's vectors
    del_res = client.delete("/api/documents", headers={"X-Session-Id": "session-docs-1111"})
    assert del_res.status_code == 200
    assert del_res.json()["deleted_chunks"] >= 1
    after_docs = client.get("/api/documents", headers={"X-Session-Id": "session-docs-1111"}).json()["documents"]
    assert after_docs == []


def test_ingest_rejects_oversized_file(isolated_app, monkeypatch):
    client, tmp_path = isolated_app
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()

    oversized = b"x" * (1024 * 1024 + 128)
    res = client.post(
        "/api/ingest",
        headers={"X-Session-Id": "session-size-1111"},
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert res.status_code == 413
    upload_files = list((tmp_path / "uploads").rglob("*"))
    assert all(p.is_dir() for p in upload_files)


def test_session_isolation_between_visitors(isolated_app):
    client, _ = isolated_app

    res_a = client.post(
        "/api/ingest",
        headers={"X-Session-Id": "session-aaaa-1111"},
        files={"file": ("secret_a.txt", b"Visitor A secret token is ALPHA-999.", "text/plain")},
    )
    assert res_a.status_code == 200

    res_b = client.post(
        "/api/ingest",
        headers={"X-Session-Id": "session-bbbb-2222"},
        files={"file": ("secret_b.txt", b"Visitor B secret token is BETA-777.", "text/plain")},
    )
    assert res_b.status_code == 200

    res_spoof = client.post(
        "/api/ingest",
        headers={"X-Session-Id": "shared"},
        files={"file": ("bad.txt", b"nope", "text/plain")},
    )
    assert res_spoof.status_code == 400

    docs_a = vectorstore.get_retriever("session-aaaa-1111").invoke("secret token")
    sources_a = {d.metadata.get("session_id") for d in docs_a}
    assert "session-bbbb-2222" not in sources_a
    assert "session-aaaa-1111" in sources_a

    docs_b = vectorstore.get_retriever("session-bbbb-2222").invoke("secret token")
    sources_b = {d.metadata.get("session_id") for d in docs_b}
    assert "session-aaaa-1111" not in sources_b
    assert "session-bbbb-2222" in sources_b


def test_ingest_disabled_when_admin_key_empty(isolated_app, monkeypatch):
    client, _ = isolated_app
    monkeypatch.setenv("ADMIN_API_KEY", "")
    get_settings.cache_clear()

    res_no_auth = client.post(
        "/api/ingest",
        files={"file": ("doc.txt", b"hello", "text/plain")},
    )
    assert res_no_auth.status_code == 401

    res_admin = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "attempted-key"},
        files={"file": ("doc.txt", b"hello", "text/plain")},
    )
    assert res_admin.status_code == 503


def test_chat_upload_retrieve_answer_and_history(isolated_app):
    client, _ = isolated_app
    sid = "session-chat-1111"

    res = client.post(
        "/api/ingest",
        headers={"X-Session-Id": sid},
        files={
            "file": (
                "design_doc.md",
                b"# System Design\nCOGNITO uses ChromaDB with cosine similarity for semantic retrieval.",
                "text/markdown",
            )
        },
    )
    assert res.status_code == 200

    fake_llm = MagicMock()

    def fake_structured(schema):
        m = MagicMock()
        if schema is RouteDecision:
            m.invoke.return_value = RouteDecision(route="kb")
        elif schema is EvidenceGrade:
            m.invoke.return_value = EvidenceGrade(grade="good")
        return m

    fake_llm.with_structured_output.side_effect = fake_structured
    fake_llm.invoke.return_value = AIMessage(
        content="COGNITO uses ChromaDB with cosine similarity for semantic retrieval."
    )
    workflow._llm = fake_llm

    chat_res = client.post(
        "/api/chat",
        headers={"X-Session-Id": sid},
        json={"question": "How does COGNITO perform retrieval?"},
    )
    assert chat_res.status_code == 200
    data = chat_res.json()
    assert data["source_used"] == "documents"
    assert "ChromaDB" in data["answer"]
    assert any(c["title"] == "design_doc.md" for c in data["citations"])

    hist_res = client.get("/api/history", headers={"X-Session-Id": sid})
    assert hist_res.status_code == 200
    history = hist_res.json()["history"]
    assert len(history) == 1
    assert history[0]["source_used"] == "documents"
    assert "ChromaDB" in history[0]["answer"]

    del_hist = client.delete("/api/history", headers={"X-Session-Id": sid})
    assert del_hist.status_code == 200
    assert client.get("/api/history", headers={"X-Session-Id": sid}).json()["history"] == []


def test_chat_insufficient_evidence_flow(isolated_app):
    client, _ = isolated_app

    fake_llm = MagicMock()

    def fake_structured(schema):
        m = MagicMock()
        if schema is RouteDecision:
            m.invoke.return_value = RouteDecision(route="kb")
        elif schema is EvidenceGrade:
            m.invoke.return_value = EvidenceGrade(grade="weak")
        return m

    fake_llm.with_structured_output.side_effect = fake_structured
    fake_llm.invoke.return_value = AIMessage(content="quantum entanglement")
    workflow._llm = fake_llm

    chat_res = client.post(
        "/api/chat",
        headers={"X-Session-Id": "session-empty-1111"},
        json={"question": "Explain quantum entanglement"},
    )
    assert chat_res.status_code == 200
    data = chat_res.json()
    assert data["source_used"] == "insufficient_evidence"
    assert "indexed documents" in data["answer"].lower()


def test_chat_masks_internal_exceptions(isolated_app, monkeypatch):
    client, _ = isolated_app

    def boom(_question: str, session_id: str = ""):
        raise RuntimeError("sensitive internal boto3 arn:aws:iam::123456789012:secret")

    monkeypatch.setattr("app.api.routes.ask", boom)
    res = client.post("/api/chat", json={"question": "Hello?"})
    assert res.status_code == 500
    detail = res.json()["detail"]
    assert "sensitive internal" not in detail
    assert "123456789012" not in detail
