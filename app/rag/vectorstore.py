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


def get_retriever(session_id: str | None = None):
    """Return a ChromaDB retriever scoped to shared KB + optional visitor session_id."""
    settings = get_settings()
    if session_id:
        metadata_filter = {"session_id": {"$in": ["shared", session_id]}}
    else:
        metadata_filter = {"session_id": "shared"}
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.top_k, "filter": metadata_filter}
    )


def add_documents(chunks):
    """Add document chunks to ChromaDB and return created IDs."""
    if not chunks:
        return []
    store = get_vectorstore()
    return store.add_documents(chunks)
