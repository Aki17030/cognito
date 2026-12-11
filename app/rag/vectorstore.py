from collections import Counter
from pathlib import Path
from langchain_chroma import Chroma
from app.core.config import get_settings
from app.rag.bedrock import create_embeddings

_embeddings = None
_vectorstore = None


def get_embeddings():
    """Return a cached BedrockEmbeddings instance."""
    global _embeddings
    if _embeddings is None:
        _embeddings = create_embeddings()
    return _embeddings


def get_vectorstore() -> Chroma:
    """Return a cached persistent ChromaDB vector store configured for cosine similarity."""
    global _vectorstore
    if _vectorstore is None:
        settings = get_settings()
        persist_dir = Path(settings.chroma_persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        _vectorstore = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=get_embeddings(),
            persist_directory=str(persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
    return _vectorstore


def _session_filter(session_id: str | None) -> dict:
    if session_id:
        return {"session_id": {"$in": ["shared", session_id]}}
    return {"session_id": "shared"}


def get_retriever(session_id: str | None = None):
    """Return a ChromaDB retriever scoped to shared KB + optional visitor session_id."""
    settings = get_settings()
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.top_k, "filter": _session_filter(session_id)}
    )


def add_documents(chunks):
    """Add document chunks to ChromaDB and return created IDs."""
    if not chunks:
        return []
    store = get_vectorstore()
    return store.add_documents(chunks)


def list_session_documents(session_id: str | None = None) -> list[dict]:
    """Return indexed document names, scope, and chunk counts visible to this session."""
    store = get_vectorstore()
    result = store.get(where=_session_filter(session_id), include=["metadatas"])
    metadatas = result.get("metadatas") or []
    counts: Counter[tuple[str, str]] = Counter()
    for meta in metadatas:
        if not meta:
            continue
        name = Path(str(meta.get("source", "Uploaded Document"))).name
        scope = str(meta.get("session_id", "shared"))
        counts[(name, scope)] += 1
    return [
        {"name": name, "scope": scope, "chunks": count}
        for (name, scope), count in sorted(counts.items())
    ]


def delete_session_documents(session_id: str) -> int:
    """Delete all vectors belonging to a specific visitor session_id."""
    if not session_id or session_id == "shared":
        return 0
    store = get_vectorstore()
    result = store.get(where={"session_id": session_id}, include=[])
    ids = result.get("ids") or []
    if ids:
        store.delete(ids=ids)
    return len(ids)
