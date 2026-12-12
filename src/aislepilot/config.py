"""Environment configuration. Settings do not open files, networks, or model clients."""

from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["local", "test", "staging", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: list[str] = ["http://127.0.0.1:5173", "http://localhost:5173"]
    docs_enabled: bool = True

    rank_base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:8001")
    model_provider: str | None = None
    model_name: str | None = None
    model_api_key: SecretStr | None = None
    max_tool_calls: int = Field(default=5, ge=1, le=50)
    tool_timeout_seconds: float = Field(default=10, gt=0, allow_inf_nan=False)
