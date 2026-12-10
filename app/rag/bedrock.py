import os
import boto3
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from app.core.config import get_settings

_bedrock_client = None


def get_bedrock_client():
    """Return a cached boto3 bedrock-runtime client using AWS_PROFILE or default credentials."""
    global _bedrock_client
    if _bedrock_client is None:
        settings = get_settings()
        if os.environ.get("AWS_PROFILE") == "":
            os.environ.pop("AWS_PROFILE", None)
        session_kwargs = {"region_name": settings.aws_region}
        if settings.aws_profile and settings.aws_profile.strip():
            session_kwargs["profile_name"] = settings.aws_profile.strip()
        session = boto3.Session(**session_kwargs)
        _bedrock_client = session.client("bedrock-runtime")
    return _bedrock_client


def create_embeddings() -> BedrockEmbeddings:
    """Create a BedrockEmbeddings instance for the configured Titan embedding model."""
    settings = get_settings()
    return BedrockEmbeddings(
        client=get_bedrock_client(),
        model_id=settings.bedrock_embedding_model,
    )


def create_chat_model() -> ChatBedrockConverse:
    """Create a ChatBedrockConverse instance for the configured Nova Lite chat model."""
    settings = get_settings()
    return ChatBedrockConverse(
        client=get_bedrock_client(),
        model=settings.bedrock_chat_model,
        temperature=0,
    )
