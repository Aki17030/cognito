# COGNITO

**Live Demo:** [https://cognito.sahilsagar876.workers.dev](https://cognito.sahilsagar876.workers.dev/)

**COGNITO** is a domain-agnostic, private-document **Agentic RAG System** built with **FastAPI**, **LangGraph**, **Amazon Bedrock**, and **ChromaDB**.

Upload any `.pdf`, `.txt`, `.md`, or `.docx` document (up to 10 MB) and ask questions across your indexed knowledge. COGNITO routes queries, retrieves relevant chunks, grades retrieval evidence, rewrites weak queries to retry retrieval, cites every grounded answer, and explicitly abstains when evidence is insufficient.

---

## Key Capabilities

- **Domain-Agnostic Agentic RAG**: Works with any uploaded documents—technical docs, research papers, manuals, or notes—without hardcoded domain assumptions.
- **Evidence Grading & Query Rewriting**: Retrieved chunks are graded (`good` vs `weak`). Weak evidence triggers query rewriting and re-retrieval before falling back to an `insufficient_evidence` response.
- **Session-Isolated Uploads & Guardrails**: Visitor uploads are scoped to their browser session (`X-Session-Id`), capped at `MAX_UPLOAD_MB=10` and `MAX_SESSION_DOCS=5`, and raw files are deleted from disk immediately after ChromaDB indexing.
- **Visible Indexed Documents & Persistent History**: Visitors can inspect which documents are currently indexed (`GET /api/documents`), clear their session documents (`DELETE /api/documents`), and resume or clear their session chat history (`GET/DELETE /api/history`).
- **Live Execution Trace & SQLite Audit Trail**: Every response includes its LangGraph state transitions in the UI Trace drawer and persists the query, answer, citations, and trace in SQLite (`audit.db`).

---

## Architecture

```text
Browser (HTML / CSS / JS)
  │
  ▼  POST /api/chat · POST /api/ingest · GET /api/documents · GET /api/history
FastAPI (app/api/routes.py)
  │
  ▼
LangGraph State Machine (app/rag/workflow.py)
  ├── route_question ──▶ direct_answer (greetings / casual chat)
  └── retrieve_kb ──▶ ChromaDB (cosine similarity, X-Session-Id scoped)
        │                ▲
        ▼                │ (weak, retry < MAX_RETRIES)
      grade_kb ──▶ rewrite_query
        │
        ├── good ──▶ generate_from_kb (Bedrock Nova Lite) + citations
        └── weak ──▶ insufficient_evidence
```

### Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **API & UI** | FastAPI + Jinja2 | REST endpoints and monochrome Obsidian/Paper web interface |
| **Orchestration** | LangGraph | Stateful routing, retrieval, grading, query rewriting, and abstention |
| **Embeddings** | Amazon Bedrock Titan v2 | `amazon.titan-embed-text-v2:0` (1024-dim vectors) |
| **Chat Model** | Amazon Bedrock Nova Lite | `us.amazon.nova-lite-v1:0` for routing, grading, rewriting, and synthesis |
| **Vector Store** | ChromaDB | Persistent vector store with cosine similarity (`hnsw:space: cosine`) |
| **History & Audit** | SQLite | Persists session history, citations, and LangGraph traces |

---

## API Reference

| Method | Endpoint | Headers | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Serves the web interface |
| `GET` | `/api/health` | — | Health check returning service status and name |
| `GET` | `/api/documents` | `X-Session-Id` | Lists indexed documents and chunk counts for the session |
| `DELETE` | `/api/documents` | `X-Session-Id` | Deletes all indexed chunks for the session |
| `GET` | `/api/history` | `X-Session-Id` | Returns persisted chat history for the session |
| `DELETE` | `/api/history` | `X-Session-Id` | Clears chat history for the session |
| `POST` | `/api/chat` | `X-Session-Id` | Runs the LangGraph workflow against session-scoped documents |
| `POST` | `/api/ingest` | `X-Session-Id` | Indexes `.pdf`, `.txt`, `.md`, or `.docx` (≤ 10 MB) and deletes temp file |

---

## Local Development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env
$env:PYTHONPATH="."; python scripts/verify_bedrock.py
python run.py
```

Open `http://localhost:8080`.

## Running Tests

```bash
pip install pytest httpx
pytest -v
```

---

## EC2 & Docker Deployment

Deployed in **Docker** on **AWS EC2 (`ap-south-1`)** with persistent **EBS** storage (`/opt/cognito/data:/data`), least-privilege **IAM instance role** authentication to Amazon Bedrock (zero AWS keys in `.env`), and a **Cloudflare Worker** HTTPS edge proxy.

```bash
docker build -t cognito .

docker run -d \
  --name cognito \
  --restart unless-stopped \
  -p 8080:8080 \
  --env-file .env \
  -e CHROMA_PERSIST_DIR=/data/chroma \
  -e AUDIT_DB_PATH=/data/audit.db \
  -e UPLOAD_DIR=/data/uploads \
  -v /opt/cognito/data:/data \
  cognito
```
