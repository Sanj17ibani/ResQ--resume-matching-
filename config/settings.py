"""Centralized application settings loaded securely from `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the project root directory (one level above `config/`)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed configuration for ResQ loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application branding
    app_name: str = "ResQ"
    app_tagline: str = "Match Smarter. Grow Further."
    app_env: str = Field(default="development")

    # Google Gemini API settings
    gemini_api_key: str = Field(default="")
    gemini_extraction_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_reasoning_model: str = Field(default="gemini-3.8-flash")

    # Embeddings & Vector Store settings
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    chroma_persist_dir: str = Field(default="data/chroma_db")

    # Security limits
    max_upload_size_mb: int = Field(default=5, ge=1, le=25)

    @property
    def has_valid_gemini_key(self) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    @property
    def chroma_path(self) -> Path:
        """Absolute path to the persistent ChromaDB directory."""
        return PROJECT_ROOT / self.chroma_persist_dir


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is read only once."""
    return Settings()