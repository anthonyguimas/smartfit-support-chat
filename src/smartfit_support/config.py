"""Application settings, read from environment variables and the project's `.env` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = None

    
    router_models: list[str] = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    chat_models: list[str] = ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite"]
    thinking_level: str | None = "low"
    llm_timeout_seconds: int = 30
    llm_max_retries: int = 2

    assistant_name: str = "Bell"
    history_window: int = Field(default=10, ge=1)

    database_path: Path = PROJECT_ROOT / "data" / "chat_memory.db"

    api_host: str = "localhost"
    api_port: int = 8080


@lru_cache
def get_settings() -> Settings:
    return Settings()
