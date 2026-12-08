"""Runtime configuration loaded from the environment.

Every field is ``LLMGATE_`` plus the name in upper case. The gateway reads
this once at startup. Routing, cache thresholds, and provider keys all
come from here.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Self

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Flat settings so every knob maps to one ``LLMGATE_*`` variable."""

    model_config = SettingsConfigDict(
        env_prefix="LLMGATE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "development"
    service_name: str = "llmgate"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    database_url: str = "postgresql+asyncpg://llmgate:llmgate@localhost:5432/llmgate"
    redis_url: str = "redis://localhost:6379/0"
    redis_prefix: str = "llmgate"
    run_migrations: bool = False

    admin_token: str = "change-me"
    auth_enabled: bool = True
    demo_key: str = ""

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com"

    openai_timeout_seconds: float = 60.0
    anthropic_timeout_seconds: float = 60.0
    gemini_timeout_seconds: float = 60.0

    retry_max_attempts: int = 3
    retry_base_seconds: float = 0.2
    retry_max_seconds: float = 2.0

    circuit_failure_threshold: int = 5
    circuit_recovery_seconds: float = 30.0
    circuit_half_open_max: int = 1

    default_provider: str = "openai"
    routes_json: str = ""
    routes_path: str = ""

    cache_enabled: bool = True
    exact_cache_ttl_seconds: int = 3600
    semantic_cache_enabled: bool = True
    semantic_cache_ttl_seconds: int = 3600
    semantic_cache_threshold: float = 0.95
    semantic_cache_dim: int = 128
    embedding_provider: str = "local"
    semantic_embedding_model: str = "text-embedding-3-small"

    pii_redaction_enabled: bool = True
    pii_restore_in_response: bool = False
    injection_policy: str = "block"
    injection_threshold: float = 0.6
    injection_classifier: str = "heuristic"

    pricing_json: str = ""

    otel_enabled: bool = False
    otel_endpoint: str = ""

    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @field_validator("injection_policy")
    @classmethod
    def _policy(cls, value: str) -> str:
        allowed = {"off", "flag", "block"}
        if value not in allowed:
            raise ValueError("injection_policy must be off, flag, or block")
        return value

    @field_validator("semantic_cache_threshold")
    @classmethod
    def _threshold(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("semantic_cache_threshold must be between 0 and 1")
        return value

    @field_validator("log_level")
    @classmethod
    def _level(cls, value: str) -> str:
        return value.upper()

    @model_validator(mode="after")
    def _production_guards(self) -> Self:
        if self.environment == "production":
            if self.admin_token in {"", "change-me"}:
                raise ValueError("LLMGATE_ADMIN_TOKEN must be set to a non-default value in production")
            if not self.auth_enabled:
                raise ValueError("LLMGATE_AUTH_ENABLED cannot be false in production")
            if self.demo_key:
                raise ValueError("LLMGATE_DEMO_KEY must be empty in production")
        return self

    def insecure_defaults(self) -> list[str]:
        """List human-readable warnings for demo tokens and auth disabled.

        Returns:
            Warning strings. Empty when the process is locked down.

        Raises:
            Nothing.
        """
        notes: list[str] = []
        if self.admin_token in {"", "change-me"}:
            notes.append("admin token is the default; set LLMGATE_ADMIN_TOKEN")
        if not self.auth_enabled:
            notes.append("API key auth is disabled")
        if self.demo_key:
            notes.append("a demo API key is seeded")
        return notes


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings, cached after the first read of the environment.

    Returns:
        Settings. Tests call reset_settings_cache after changing env vars.

    Raises:
        Nothing.
    """
    return Settings()


def reset_settings_cache() -> None:
    """Drop the cached Settings so the next get_settings rereads the environment.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    get_settings.cache_clear()
