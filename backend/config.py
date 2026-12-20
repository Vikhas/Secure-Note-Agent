from __future__ import annotations
"""
Note Agent — Application Configuration
"""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://noteagent:noteagent_secret@localhost:5432/noteagent"
    DATABASE_URL_SYNC: str = "postgresql://noteagent:noteagent_secret@localhost:5432/noteagent"

    # App-level DB credentials (for RLS-enforced connections)
    APP_DB_USER: str = "app_user"
    APP_DB_PASSWORD: str = "app_user_secret"
    APP_DB_HOST: str = "localhost"
    APP_DB_PORT: int = 5432
    APP_DB_NAME: str = "noteagent"

    # Auditor DB credentials (bypasses RLS for *-property checking)
    AUDITOR_DB_USER: str = "auditor_role"
    AUDITOR_DB_PASSWORD: str = "auditor_secret"

    # JWT
    JWT_SECRET: str = "note-agent-jwt-secret-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRATION_HOURS: int = 24

    # Embedding
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # LLM
    LLM_PROVIDER: str = "groq"  # openai, groq, or ollama
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o"
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.1-8b-instant"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"

    # Security
    # Tuned with eval/run_eval.py: 0.85 caught 5/24 test leaks; 0.60 caught 18/24
    # with 0/24 safe answers flagged. See eval/README.md.
    LEAKAGE_THRESHOLD: float = 0.60
    REDACTION_MESSAGE: str = "[REDACTED: Response contained information you are not authorized to access]"

    class Config:
        env_file = ".env"
        extra = "allow"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
