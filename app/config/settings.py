from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # extra="ignore" -> unknown keys in .env (e.g. GEMINI_EMBEDDING_MODEL) never crash startup
    model_config = SettingsConfigDict(env_file=".env", env_prefix="APP_", extra="ignore")

    environment: str = "development"
    log_level: str = "INFO"

    # validation_alias bypasses the APP_ prefix, so the plain names in your .env are read.
    gemini_api_key: str = Field(validation_alias=AliasChoices("GEMINI_API_KEY", "APP_GEMINI_API_KEY"))
    gemini_llm_model: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias=AliasChoices("GEMINI_LLM_MODEL", "APP_GEMINI_LLM_MODEL"),
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-2",
        validation_alias=AliasChoices("GEMINI_EMBEDDING_MODEL", "APP_GEMINI_EMBEDDING_MODEL"),
    )

    models_dir: Path = Path(__file__).resolve().parents[2] / "models" / "v1"

    
    cors_allowed_origins: list[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "https://zaika-ai-six.vercel.app",
    ]

    default_top_k: int = 5
    max_top_k: int = 20


settings = Settings()
