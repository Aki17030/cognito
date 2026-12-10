"""Verify real Amazon Bedrock embedding and chat calls using local AWS credentials."""
from app.core.config import get_settings
from app.rag.bedrock import create_chat_model, create_embeddings


def main() -> None:
    settings = get_settings()
    print(f"Region: {settings.aws_region}")
    print(f"Profile: {settings.aws_profile or '(default credential chain)'}")
    print(f"Embedding model: {settings.bedrock_embedding_model}")
    print(f"Chat model: {settings.bedrock_chat_model}")

    embeddings = create_embeddings()
    vec = embeddings.embed_query("How do I connect to the company VPN?")
    print(f"Embedding OK: dimension={len(vec)}")

    chat = create_chat_model()
    resp = chat.invoke("Reply with exactly: BEDROCK_OK")
    print(f"Chat OK: {resp.content}")


if __name__ == "__main__":
    main()
