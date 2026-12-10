# COGNITO

**Live Demo:** [https://cognito.sahilsagar876.workers.dev](https://cognito.sahilsagar876.workers.dev/)

**COGNITO** is a private-knowledge-base IT support copilot built with **FastAPI**, **LangGraph**, **Amazon Bedrock**, and **ChromaDB**.

It answers employee IT support questions strictly from ingested internal documentation—grading retrieval evidence before generating a response, rewriting weak queries to retry retrieval, and explicitly reporting insufficient evidence when the knowledge base does not cover a question.

---

## Overview

Traditional chatbots risk hallucinating internal IT policies, while static keyword search struggles with natural-language troubleshooting. **COGNITO** solves this with a deterministic, inspectable agentic RAG pipeline:

- **Private-KB-Only Grounding**: Answers are generated exclusively from indexed company documents with source citations—never from external web search or ungrounded model memory.
- **Evidence Grading & Query Rewriting**: Retrieved chunks are graded for sufficiency (`good` vs `weak`). Weak evidence triggers query rewriting and re-retrieval before falling back to an `insufficient_evidence` response.
- **Session-Isolated Document Uploads**: Visitors can upload `.pdf`, `.txt`, `.md`, and `.docx` files scoped to their browser session (`X-Session-Id`), keeping user uploads private from other visitors while sharing the base IT knowledge base (`session_id="shared"`).
- **Live Execution Trace & Audit Trail**: Every response includes the exact LangGraph step trace in the UI drawer and logs the query, final source route, and trace to SQLite (`audit.db`).
- **Editorial Monochrome UI**: Minimalist Obsidian Dark (`#080808`) and Paper-White (`#F5F3EE`) interface with Markdown rendering, slide-over trace inspection, and zero frontend build dependencies.

---

## Architecture

```text
Browser (HTML / CSS / JS)
  │
  ▼  POST /api/chat · POST /api/ingest
FastAPI (app/api/routes.py)
  │
  ▼
LangGraph State Machine (app/rag/workflow.py)
  ├── route_question ──▶ direct_answer (greetings / casual chat)
  └── retrieve_kb ──▶ ChromaDB (cosine similarity, shared + X-Session-Id)
        │                ▲
        ▼                │ (weak, retry < MAX_RETRIES)
      grade_kb ──▶ rewrite_query
        │
        ├── good ──▶ generate_from_kb (Bedrock Nova Lite) + citations
        └── weak ──▶ insufficient_evidence
```

### AWS & Storage Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **API & UI** | FastAPI + Jinja2 | REST endpoints (`/api/chat`, `/api/ingest`, `/api/health`) and web UI |
| **Orchestration** | LangGraph | Stateful routing, retrieval, grading, query rewriting, and fallback |
| **Embeddings** | Amazon Bedrock Titan v2 | `amazon.titan-embed-text-v2:0` (1024-dim vectors) |
| **Chat Model** | Amazon Bedrock Nova Lite | `us.amazon.nova-lite-v1:0` for routing, grading, rewriting, and answers |
| **Vector Store** | ChromaDB | Persistent local vector store with cosine similarity (`hnsw:space: cosine`) |
| **Audit Log** | SQLite | Persists query timestamps, questions, source routes, and traces |

---

## Project Structure

```text
cognito/
├── app/
│   ├── api/routes.py          # Health, chat, and session-scoped ingestion endpoints
│   ├── core/config.py         # Pydantic settings loaded from .env
│   ├── core/logging.py        # Structured application logging
│   ├── main.py                # FastAPI entrypoint, static files, and templates
│   ├── rag/
│   │   ├── bedrock.py         # Bedrock Runtime client, embeddings, and chat model
│   │   ├── state.py           # LangGraph AgentState & structured output schemas
│   │   ├── vectorstore.py     # Persistent ChromaDB collection & session-filtered retriever
│   │   └── workflow.py        # LangGraph workflow definition
│   └── services/
│       ├── audit.py           # SQLite audit database initialization & writer
│       └── ingestion.py       # PDF, TXT, MD, and DOCX loaders + chunking
├── data/sample_kb/            # Sample IT handbook and service desk runbook
├── scripts/verify_bedrock.py  # Live Bedrock embedding and chat smoke test
├── static/                    # Monochrome CSS theme system & vanilla JS client
├── templates/index.html       # Web interface
├── tests/test_app.py          # Pytest integration & isolation test suite
├── .env.example               # Environment configuration template
├── Dockerfile                 # Production container image (port 8080)
├── ingest_sample_kb.py        # Seeds shared sample KB into ChromaDB
├── requirements.txt
└── run.py                     # Local development server (reload enabled)
```

---

## API Reference

| Method | Endpoint | Headers | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Serves the web interface |
| `GET` | `/api/health` | — | Health check returning service status and name |
| `POST` | `/api/chat` | `X-Session-Id` *(optional)* | Runs the LangGraph workflow against `shared` + session docs |
| `POST` | `/api/ingest` | `X-Session-Id` or `X-Admin-Key` | Indexes `.pdf`, `.txt`, `.md`, or `.docx` into ChromaDB |

---

## Configuration

Copy `.env.example` to `.env` and configure as needed:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_NAME` | `COGNITO` | Display title in health checks and UI |
| `ADMIN_API_KEY` | `""` | Secret key for `shared` KB uploads via `X-Admin-Key` |
| `AWS_REGION` | `us-east-1` | AWS region for Bedrock Runtime |
| `AWS_PROFILE` | `""` | Local AWS CLI profile (leave empty on EC2 to use IAM role) |
| `BEDROCK_CHAT_MODEL` | `us.amazon.nova-lite-v1:0` | Bedrock chat model or inference profile ID |
| `BEDROCK_EMBEDDING_MODEL` | `amazon.titan-embed-text-v2:0` | Bedrock embedding model ID |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | Persistent ChromaDB directory |
| `CHROMA_COLLECTION_NAME` | `company_it_kb` | ChromaDB collection name |
| `AUDIT_DB_PATH` | `./data/audit.db` | SQLite audit database path |
| `UPLOAD_DIR` | `./uploads` | Directory for uploaded source files |
| `TOP_K` | `4` | Number of chunks retrieved per query |
| `MAX_RETRIES` | `1` | Maximum query-rewrite retries on weak evidence |

---

## Local Development

1. **Create a virtual environment and install dependencies**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure `.env`**

   ```powershell
   Copy-Item .env.example .env
   ```

   Leave `AWS_PROFILE` blank to use your default AWS CLI profile (or set a named profile). Do not store AWS access keys in `.env`.

3. **Verify Bedrock access**

   ```powershell
   $env:PYTHONPATH="."; python scripts/verify_bedrock.py
   ```

4. **Ingest the sample knowledge base**

   ```powershell
   python ingest_sample_kb.py
   ```

5. **Start the development server**

   ```powershell
   python run.py
   ```

   Open `http://localhost:8080`.

---

## Testing

```bash
pip install pytest httpx
pytest -v
```

The test suite (`tests/test_app.py`) verifies config defaults, health checks, admin/session upload authorization, cross-session ChromaDB isolation, end-to-end retrieval + SQLite audit logging, insufficient-evidence fallback, and internal error masking.

---

## EC2 & Docker Deployment

1. **Attach an IAM instance role** to your Ubuntu 24.04 EC2 instance granting `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` for Titan Text Embeddings v2 and Nova Lite.
2. **Create persistent host storage and `.env` on EC2** (with `AWS_PROFILE=` empty so `boto3` uses the IAM role).
3. **Build and run the container** with `/opt/cognito/data` mounted to `/data`:

   ```bash
   docker build -t cognito .

   docker run -d \
     --name cognito \
     --restart unless-stopped \
     -p 127.0.0.1:8080:8080 \
     --env-file .env \
     -e CHROMA_PERSIST_DIR=/data/chroma \
     -e AUDIT_DB_PATH=/data/audit.db \
     -e UPLOAD_DIR=/data/uploads \
     -v /opt/cognito/data:/data \
     cognito
   ```

4. **Seed the shared sample KB and verify**:

   ```bash
   docker exec cognito python ingest_sample_kb.py
   curl http://localhost:8080/api/health
   ```

5. *(Optional)* **Expose via Tailscale Funnel** without opening inbound EC2 ports:

   ```bash
   sudo tailscale funnel --bg 8080
   ```
