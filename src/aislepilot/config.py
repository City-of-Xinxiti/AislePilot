"""AislePilot environment configuration."""

from typing import Literal

from pydantic import AnyHttpUrl, Field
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

    allowed_tools: set[str] = {
        "search_products",
        "get_product",
        "recommendations",
        "compare_products",
    }
    planner: Literal["single", "rules", "beam"] = "single"
    gateway_secret: str | None = Field(default=None, min_length=32, repr=False)
    service_secret: str | None = Field(default=None, min_length=32, repr=False)
    commerce_metrics: bool = False
    metrics_enabled: bool = False
    otlp_endpoint: str | None = None
    fast_path: bool = True
    single_pass: bool = True
    clarification: Literal["rules", "model", "gain", "hybrid"] = "hybrid"
    keep_alive: str = "20m"
    router_model: str | None = None
    native_recovery: bool = False
    database_path: str | None = "data/processed/pilot.sqlite3"
    rank_base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:8001")
    ollama_base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:11434")
    model_name: str = Field(default="qwen3:14b", min_length=1)
    model_timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    tool_quota_per_minute: int = Field(default=30, ge=1)
    max_tool_calls: int = Field(default=5, ge=1, le=50)
    tool_timeout_seconds: float = Field(default=10, gt=0, allow_inf_nan=False)
