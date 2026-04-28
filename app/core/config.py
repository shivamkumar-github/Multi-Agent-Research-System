"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.constants import (
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_MAX_AGENT_ITERATIONS,
    DEFAULT_MAX_PAGES_TO_SCRAPE,
    DEFAULT_MAX_SEARCH_RESULTS,
    DEFAULT_NVIDIA_BASE_URL,
    DEFAULT_NVIDIA_MODEL,
    HTTP_USER_AGENT,
)

load_dotenv()


class MissingConfigurationError(RuntimeError):
    """Raised when a required runtime setting is absent."""


class Settings(BaseSettings):
    """Application settings.

    API keys are optional at import time so tests and static analysis can run
    without secrets. Tool clients validate the keys when they are instantiated.
    """

    tavily_api_key: str | None = Field(default=None, validation_alias="TAVILY_API_KEY")
    nvidia_api_key: str | None = Field(default=None, validation_alias="NVIDIA_API_KEY")

    nvidia_base_url: str = DEFAULT_NVIDIA_BASE_URL
    nvidia_model: str = DEFAULT_NVIDIA_MODEL

    request_timeout_seconds: int = Field(default=20, ge=1, le=120)
    scraper_timeout_seconds: int = Field(default=12, ge=1, le=60)
    max_search_results: int = Field(default=DEFAULT_MAX_SEARCH_RESULTS, ge=1, le=20)
    max_pages_to_scrape: int = Field(default=DEFAULT_MAX_PAGES_TO_SCRAPE, ge=1, le=20)
    max_agent_iterations: int = Field(default=DEFAULT_MAX_AGENT_ITERATIONS, ge=3, le=20)

    llm_temperature: float = Field(default=DEFAULT_LLM_TEMPERATURE, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=DEFAULT_LLM_MAX_TOKENS, ge=256, le=16_384)
    llm_max_retries: int = Field(default=2, ge=0, le=8)
    llm_retry_base_seconds: float = Field(default=3.0, ge=0.1, le=60.0)
    llm_retry_max_seconds: float = Field(default=45.0, ge=1.0, le=300.0)
    llm_min_interval_seconds: float = Field(default=1.5, ge=0.0, le=30.0)
    llm_use_response_format: bool = False
    use_llm_coordinator: bool = False

    log_level: str = "INFO"
    user_agent: str = HTTP_USER_AGENT

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def require_tavily_key(self) -> str:
        if not self.tavily_api_key:
            raise MissingConfigurationError("TAVILY_API_KEY is required for web search.")
        return self.tavily_api_key

    def require_nvidia_key(self) -> str:
        if not self.nvidia_api_key:
            raise MissingConfigurationError("NVIDIA_API_KEY is required for LLM calls.")
        return self.nvidia_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
