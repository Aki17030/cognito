import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from app.core.config import get_settings


def _connect() -> sqlite3.Connection:
    db_path = Path(get_settings().audit_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(db_path))


def init_db() -> None:
    con = _connect()
    con.execute(
        """CREATE TABLE IF NOT EXISTS query_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            session_id TEXT NOT NULL DEFAULT '',
            question TEXT NOT NULL,
            answer TEXT NOT NULL DEFAULT '',
            source_used TEXT NOT NULL,
            trace_json TEXT NOT NULL,
            citations_json TEXT NOT NULL DEFAULT '[]'
        )"""
    )
    existing_cols = {
        row[1] for row in con.execute("PRAGMA table_info(query_audit)").fetchall()
    }
    for col, ddl in {
        "session_id": "TEXT NOT NULL DEFAULT ''",
        "answer": "TEXT NOT NULL DEFAULT ''",
        "citations_json": "TEXT NOT NULL DEFAULT '[]'",
    }.items():
        if col not in existing_cols:
            con.execute(f"ALTER TABLE query_audit ADD COLUMN {col} {ddl}")
    con.commit()
    con.close()


def write_audit(
    question: str,
    source_used: str,
    trace: list[str],
    session_id: str = "",
    answer: str = "",
    citations: list[dict] | None = None,
) -> None:
    con = _connect()
    con.execute(
        """INSERT INTO query_audit(
            created_at, session_id, question, answer, source_used, trace_json, citations_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now(timezone.utc).isoformat(),
            session_id,
            question,
            answer,
            source_used,
            json.dumps(trace),
            json.dumps(citations or []),
        ),
    )
    con.commit()
    con.close()


def get_session_history(session_id: str, limit: int = 30) -> list[dict]:
    if not session_id:
        return []
    con = _connect()
    rows = con.execute(
        """SELECT id, created_at, question, answer, source_used, trace_json, citations_json
           FROM query_audit
           WHERE session_id = ?
           ORDER BY id ASC
           LIMIT ?""",
        (session_id, limit),
    ).fetchall()
    con.close()
    return [
        {
            "id": row[0],
            "created_at": row[1],
            "question": row[2],
            "answer": row[3],
            "source_used": row[4],
            "trace": json.loads(row[5] or "[]"),
            "citations": json.loads(row[6] or "[]"),
        }
        for row in rows
    ]


def clear_session_history(session_id: str) -> None:
    if not session_id:
        return
    con = _connect()
    con.execute("DELETE FROM query_audit WHERE session_id = ?", (session_id,))
    con.commit()
    con.close()
