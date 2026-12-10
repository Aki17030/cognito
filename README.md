# COGNITO

**COGNITO** is a private-knowledge-base IT support copilot built with **FastAPI**, **LangGraph**, **Amazon Bedrock**, and **ChromaDB**.

It answers employee IT questions strictly from ingested internal documentation, grades retrieval evidence before answering, rewrites weak queries to retry retrieval, and explicitly reports insufficient evidence when the private knowledge base does not cover a question.

---

## Architecture

```text
Browser (HTML / CSS / JS)
  → FastAPI (/api/chat, /api/ingest, /api/health)
  → LangGraph Workflow (Route → Retrieve → Grade → Rewrite/Retry → Answer or Insufficient)
  → Amazon Bedrock Titan Text Embeddings v2
  → Persistent ChromaDB (Cosine Similarity)
  → Amazon Bedrock Nova Lite
```

### Key Features

- **Private-KB-Only Grounding**: Answers are generated exclusively from uploaded company IT documents, with source citations and a live LangGraph execution trace.
- **Evidence Grading & Query Rewriting**: Retrieved chunks are graded for sufficiency; weak results trigger query rewriting and re-retrieval before falling back to an insufficient-evidence response.
- **Session-Isolated Document Uploads**: Visitors can upload `.pdf`, `.txt`, `.md`, and `.docx` files via `/api/ingest` scoped to their browser session (`X-Session-Id`), while shared KB seeding uses `X-Admin-Key` or `ingest_sample_kb.py`.
- **Audit Logging**: Every chat query, final source route, and workflow trace is recorded in a local SQLite database (`audit.db`).

---

## Project Structure

```text
cognito/
├── app/
│   ├── api/routes.py          # /api/health, /api/chat, /api/ingest
│   ├── core/config.py         # Pydantic settings (.env)
│   ├── core/logging.py        # Logging configuration
│   ├── main.py                # FastAPI app & UI mount
│   ├── rag/
│   │   ├── bedrock.py         # Bedrock Runtime client, embeddings, and chat model
│   │   ├── state.py           # LangGraph state & structured output schemas
│   │   ├── vectorstore.py     # Persistent ChromaDB setup & retriever
│   │   └── workflow.py        # LangGraph state machine
│   └── services/
│       ├── audit.py           # SQLite query audit log
│       └── ingestion.py       # Document loaders & chunking
├── data/sample_kb/            # Sample IT handbook & service desk runbook
├── scripts/verify_bedrock.py  # Live Bedrock embedding & chat check
├── static/                    # Frontend CSS & JS
├── templates/index.html       # Web UI
├── tests/test_app.py          # Pytest suite
├── Dockerfile
├── ingest_sample_kb.py        # Bulk sample KB ingestion script
├── requirements.txt
└── run.py
```

---

## Local Setup

1. **Create a virtual environment and install dependencies**

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure environment variables**

   Copy `.env.example` to `.env` and set `ADMIN_API_KEY`:

   ```bash
   cp .env.example .env
   ```

   For local development, set `AWS_PROFILE` to your configured AWS CLI profile (or leave it blank to use your default credential chain). On EC2, leave `AWS_PROFILE` blank so `boto3` uses the attached IAM instance role. Never store AWS access keys in `.env`.

3. **Verify Amazon Bedrock access**

   ```bash
   PYTHONPATH=. python scripts/verify_bedrock.py
   ```

4. **Ingest the sample knowledge base**

   ```bash
   python ingest_sample_kb.py
   ```

5. **Run the application**

   ```bash
   python run.py
   ```

   Open `http://localhost:8080`.

---

## Running Tests

```bash
pip install pytest httpx
pytest -v
```

---

## Docker / EC2 Deployment

Build the container image:

```bash
docker build -t cognito .
```

Run with persistent host storage mounted for ChromaDB, SQLite audit logs, and uploaded files:

```bash
docker run -d \
  --name cognito \
  -p 8080:8080 \
  --env-file .env \
  -e CHROMA_PERSIST_DIR=/data/chroma \
  -e AUDIT_DB_PATH=/data/audit.db \
  -e UPLOAD_DIR=/data/uploads \
  -v /opt/cognito/data:/data \
  cognito
```
