"""Application configuration loaded from environment variables.

How this works / why:
- Uses `pydantic-settings` so every runtime knob (Neon DATABASE_URL, session
  secret, Groq model names, simulator speed, high-value threshold) lives in one
  typed Settings object instead of scattered `os.getenv` calls.
- Normalizes `postgres://` or `postgresql://` URLs to `postgresql+psycopg://`
  because Neon dashboard URLs omit `+psycopg`, while SQLAlchemy needs the
  explicit driver for psycopg v3.
"""

from functools import lru_cache
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment settings for Twiggy Genie."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./twiggy_dev.db"
    session_secret: str = "change-me-in-production"

    # LLM settings (free multi-provider chain, OpenAI-compatible SDK only)
    llm_providers: str = (
        "GROQ,GROQ_2,GROQ_FAST,GROQ_2_FAST,GROQ_QWEN,GROQ_2_QWEN,OPENROUTER"
    )
    groq_api_key: str = ""
    groq_2_api_key: str = ""
    openrouter_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_model: str = "openai/gpt-oss-20b"
    llm_temperature: float = 0.1
    llm_max_steps: int = 8
    llm_max_history_messages: int = 12
    llm_max_retries: int = 2
    llm_timeout_seconds: float = 20.0

    # MCP URL used by Genie client in Day 4
    mcp_url: str = "http://localhost:8000/mcp"

    # Commerce, simulator, and safety thresholds
    sim_speed: float = 1.0
    high_value_threshold: int = 2000
    eval_token_enabled: bool = True
    eval_token_rate_limit_per_min: int = 120

    # Delivery & ETA constants (documented in ARCHITECTURE.md and unit-tested)
    avg_speed_kmph: float = 20.0
    handoff_minutes: int = 5
    delivery_fee_rupees: int = 30
    confirmation_ttl_seconds: int = 300
    max_qty_per_item: int = 10
    max_distinct_cart_items: int = 20

    # Bonus: time-of-day & Open-Meteo weather suggestions
    weather_api_enabled: bool = True
    weather_timeout_seconds: float = 1.2
    weather_cache_ttl_seconds: int = 600

    @field_validator("database_url")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Ensure Postgres URLs use the psycopg v3 SQLAlchemy dialect."""
        if value.startswith("postgres://"):
            return "postgresql+psycopg://" + value[len("postgres://") :]
        if value.startswith("postgresql://"):
            return "postgresql+psycopg://" + value[len("postgresql://") :]
        return value


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so .env is parsed once per process."""
    return Settings()
