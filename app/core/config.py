from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "COGNITO"
    app_env: str = "development"

    aws_region: str = "us-east-1"
    aws_profile: str = ""
    bedrock_chat_model: str = "us.amazon.nova-lite-v1:0"
    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"

    chroma_persist_dir: str = str(BASE_DIR / "data" / "chroma")
    chroma_collection_name: str = "company_it_kb"

    top_k: int = 4
    max_retries: int = 1
    admin_api_key: str = ""

    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")

    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
