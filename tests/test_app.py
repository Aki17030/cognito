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


def test_ingest_auth_and_upload_flow(isolated_app):
    client, tmp_path = isolated_app

    res = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "wrong-key"},
        files={"file": ("vpn.txt", b"Connect via Cisco AnyConnect to vpn.novaretail.local.", "text/plain")},
    )
    assert res.status_code == 401

    res = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "test-secret-key"},
        files={"file": ("vpn.txt", b"Connect via Cisco AnyConnect to vpn.novaretail.local.", "text/plain")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["file"] == "vpn.txt"
    assert body["scope"] == "shared"
    assert body["chunks"] >= 1
    assert body["ids_created"] >= 1
    assert (tmp_path / "uploads" / "shared" / "vpn.txt").exists()


def test_session_isolation_between_visitors(isolated_app):
    client, tmp_path = isolated_app

    # Shared KB doc
    res_shared = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "test-secret-key"},
        files={"file": ("shared_kb.txt", b"Company WiFi is CorpNet.", "text/plain")},
    )
    assert res_shared.status_code == 200

    # Visitor A uploads a private doc
    res_a = client.post(
        "/api/ingest",
        headers={"X-Session-Id": "session-aaaa-1111"},
        files={"file": ("secret_a.txt", b"Visitor A secret token is ALPHA-999.", "text/plain")},
    )
    assert res_a.status_code == 200
    assert res_a.json()["scope"] == "session-aaaa-1111"
    assert (tmp_path / "uploads" / "session-aaaa-1111" / "secret_a.txt").exists()

    # Visitor B uploads a private doc
    res_b = client.post(
        "/api/ingest",
        headers={"X-Session-Id": "session-bbbb-2222"},
        files={"file": ("secret_b.txt", b"Visitor B secret token is BETA-777.", "text/plain")},
    )
    assert res_b.status_code == 200

    # Spoofing "shared" via X-Session-Id is rejected
    res_spoof = client.post(
        "/api/ingest",
        headers={"X-Session-Id": "shared"},
        files={"file": ("bad.txt", b"nope", "text/plain")},
    )
    assert res_spoof.status_code == 400

    # Visitor A sees shared + A, never B
    docs_a = vectorstore.get_retriever("session-aaaa-1111").invoke("secret token")
    sources_a = {d.metadata.get("session_id") for d in docs_a}
    assert "session-bbbb-2222" not in sources_a
    assert "session-aaaa-1111" in sources_a

    # Visitor B sees shared + B, never A
    docs_b = vectorstore.get_retriever("session-bbbb-2222").invoke("secret token")
    sources_b = {d.metadata.get("session_id") for d in docs_b}
    assert "session-aaaa-1111" not in sources_b
    assert "session-bbbb-2222" in sources_b


def test_ingest_disabled_when_admin_key_empty(isolated_app, monkeypatch):
    client, _ = isolated_app
    monkeypatch.setenv("ADMIN_API_KEY", "")
    get_settings.cache_clear()

    # Neither X-Session-Id nor X-Admin-Key -> 401
    res_no_auth = client.post(
        "/api/ingest",
        files={"file": ("vpn.txt", b"hello", "text/plain")},
    )
    assert res_no_auth.status_code == 401

    # Attempted X-Admin-Key when ADMIN_API_KEY is unset -> 503
    res_admin = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "attempted-key"},
        files={"file": ("vpn.txt", b"hello", "text/plain")},
    )
    assert res_admin.status_code == 503


def test_chat_upload_retrieve_answer_and_audit(isolated_app):
    client, tmp_path = isolated_app

    res = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "test-secret-key"},
        files={
            "file": (
                "vpn_guide.md",
                b"# VPN Guide\nTo connect to the company VPN, open Cisco AnyConnect and enter vpn.novaretail.local.",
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
        content="Based on the company's private knowledge base, open Cisco AnyConnect and connect to vpn.novaretail.local."
    )
    workflow._llm = fake_llm

    chat_res = client.post("/api/chat", json={"question": "How do I connect to the company VPN?"})
    assert chat_res.status_code == 200
    data = chat_res.json()
    assert data["source_used"] == "private_kb"
    assert "Cisco AnyConnect" in data["answer"]
    assert any(c["title"] == "vpn_guide.md" for c in data["citations"])

    con = sqlite3.connect(str(tmp_path / "audit.db"))
    rows = con.execute("SELECT question, source_used FROM query_audit").fetchall()
    con.close()
    assert len(rows) == 1
    assert rows[0][1] == "private_kb"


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
    fake_llm.invoke.return_value = AIMessage(content="crypto mining policy")
    workflow._llm = fake_llm

    chat_res = client.post("/api/chat", json={"question": "What is the policy on personal crypto mining?"})
    assert chat_res.status_code == 200
    data = chat_res.json()
    assert data["source_used"] == "insufficient_evidence"
    assert "company knowledge base" in data["answer"].lower()


def test_chat_masks_internal_exceptions(isolated_app, monkeypatch):
    client, _ = isolated_app

    def boom(_question: str):
        raise RuntimeError("sensitive internal boto3 arn:aws:iam::123456789012:secret")

    monkeypatch.setattr("app.api.routes.ask", boom)
    res = client.post("/api/chat", json={"question": "How do I reset my password?"})
    assert res.status_code == 500
    detail = res.json()["detail"]
    assert "sensitive internal" not in detail
    assert "123456789012" not in detail
