"""Resilient multi-provider OpenAI-compatible LLM client with Neon cooldowns.

How this works / why:
- Uses the official `openai` SDK (`AsyncOpenAI`) against an ordered list of
  free OpenAI-compatible providers (`LLM_PROVIDERS`), skipping any provider
  whose `<NAME>_API_KEY` is missing.
- Default order keeps the same `gpt-oss` family first across two Groq accounts
  (`GROQ`, `GROQ_2` -> `openai/gpt-oss-120b`; `GROQ_FAST`, `GROQ_2_FAST` ->
  `openai/gpt-oss-20b`), then Groq Qwen (`qwen/qwen3.8-27b`), then OpenRouter
  free (`openrouter/free`) last before falling back to degraded no-LLM mode.
- Daily-limit 429s (`x-should-retry: false`, large `retry-after`, or RPD/TPD
  messages) persist a shared `llm_cooldowns` row in Postgres so all Vercel
  serverless instances immediately skip exhausted providers.
- Short 429s retry once after a brief backoff; 5xx, timeouts, network errors,
  and malformed/invalid tool calls automatically fail over to the next provider.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import random
import time
from typing import Any
import weakref

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from twiggy.config import get_settings
import twiggy.db as db_mod
from twiggy.errors import VALIDATION_ERROR, TwiggyError
from twiggy.models import LLMCooldown, utcnow

logger = logging.getLogger("twiggy.llm")

_TABLE_READY_ENGINES: weakref.WeakSet[object] = weakref.WeakSet()
_ENV_FILE_CACHE: dict[str, str] | None = None

DEFAULT_PROVIDER_SPECS: dict[str, dict[str, str]] = {
    "GROQ": {
        "key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
    },
    "GROQ_2": {
        "key_env": "GROQ_2_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
    },
    "GROQ_FAST": {
        "key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
    },
    "GROQ_2_FAST": {
        "key_env": "GROQ_2_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
    },
    "GROQ_QWEN": {
        "key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "qwen/qwen3.8-27b",
    },
    "GROQ_2_QWEN": {
        "key_env": "GROQ_2_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "qwen/qwen3.8-27b",
    },
    "OPENROUTER": {
        "key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openrouter/free",
    },
}


@dataclass(frozen=True)
class LLMProviderConfig:
    """Resolved connection parameters for one OpenAI-compatible provider entry."""

    name: str
    api_key: str
    base_url: str
    model: str
    is_fallback: bool = False


@dataclass
class TokenUsage:
    """Cumulative token and provider metrics across one Genie user turn."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    model: str = ""
    provider: str = ""
    fallback_used: bool = False

    def add(
        self,
        prompt: int,
        completion: int,
        total: int,
        model: str,
        fallback: bool,
        provider: str = "",
    ) -> None:
        self.prompt_tokens += max(0, int(prompt))
        self.completion_tokens += max(0, int(completion))
        self.total_tokens += max(0, int(total))
        self.llm_calls += 1
        self.model = model
        if provider:
            self.provider = provider
        self.fallback_used = self.fallback_used or fallback

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "model": self.model,
            "provider": self.provider,
            "fallback_used": self.fallback_used,
            "actual_cost_usd": 0.0,
        }


def _read_dotenv_fallback() -> dict[str, str]:
    """Read optional .env values for dynamic `<NAME>_API_KEY` lookup in local dev."""
    global _ENV_FILE_CACHE
    if _ENV_FILE_CACHE is not None:
        return _ENV_FILE_CACHE
    parsed: dict[str, str] = {}
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            parsed[key.strip()] = val.strip().strip('"').strip("'")
    _ENV_FILE_CACHE = parsed
    return parsed


def _env_var(name: str) -> str:
    """Read an environment variable from `os.environ` with `.env` fallback."""
    val = os.environ.get(name)
    if val is not None and val.strip():
        return val.strip()
    return _read_dotenv_fallback().get(name, "").strip()


def resolve_llm_providers(*, include_unconfigured: bool = False) -> list[LLMProviderConfig]:
    """Build the ordered provider chain from `LLM_PROVIDERS` and `<NAME>_*` env vars."""
    settings = get_settings()
    raw_names = _env_var("LLM_PROVIDERS") or settings.llm_providers
    names = [part.strip().upper() for part in raw_names.split(",") if part.strip()]

    providers: list[LLMProviderConfig] = []
    for idx, name in enumerate(names):
        spec = DEFAULT_PROVIDER_SPECS.get(name, {})
        api_key = _env_var(f"{name}_API_KEY")
        if not api_key and "key_env" in spec:
            api_key = _env_var(spec["key_env"])
        if not api_key and name in ("GROQ", "GROQ_FAST", "GROQ_QWEN"):
            api_key = settings.groq_api_key.strip()
        if not api_key and name in ("GROQ_2", "GROQ_2_FAST", "GROQ_2_QWEN"):
            api_key = settings.groq_2_api_key.strip()
        if not api_key and name == "OPENROUTER":
            api_key = settings.openrouter_api_key.strip()

        base_url = _env_var(f"{name}_BASE_URL")
        if not base_url:
            if name == "GROQ":
                base_url = settings.llm_base_url
            else:
                base_url = spec.get("base_url", "")

        model = _env_var(f"{name}_MODEL")
        if not model:
            if name == "GROQ":
                model = settings.llm_model
            elif name == "GROQ_FAST":
                model = settings.llm_fallback_model
            else:
                model = spec.get("model", "")

        if not api_key and not include_unconfigured:
            continue
        if not base_url or not model:
            continue

        providers.append(
            LLMProviderConfig(
                name=name,
                api_key=api_key,
                base_url=base_url,
                model=model,
                is_fallback=(idx > 0 and name != "GROQ"),
            )
        )
    return providers


def ensure_cooldowns_table(db: Session) -> None:
    """Ensure `llm_cooldowns` exists on Postgres/SQLite in a committed DDL txn."""
    bind = db.get_bind()
    engine_obj = getattr(bind, "engine", bind)
    if engine_obj in _TABLE_READY_ENGINES:
        return
    with engine_obj.begin() as ddl_conn:
        ddl_conn.execute(CreateTable(LLMCooldown.__table__, if_not_exists=True))
    _TABLE_READY_ENGINES.add(engine_obj)


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_active_cooldowns(
    db: Session,
    *,
    now: datetime | None = None,
) -> dict[str, LLMCooldown]:
    """Return currently active provider cooldown rows keyed by `provider_name`."""
    ensure_cooldowns_table(db)
    current = _normalize_utc(now) if now is not None else utcnow()
    rows = list(db.scalars(select(LLMCooldown)).all())
    return {
        row.provider_name: row
        for row in rows
        if _normalize_utc(row.cooldown_until) > current
    }


def set_provider_cooldown(
    db: Session,
    *,
    provider_name: str,
    model: str,
    cooldown_until: datetime,
    reason: str = "",
) -> None:
    """Upsert a shared cooldown window for `provider_name` in Postgres/SQLite."""
    ensure_cooldowns_table(db)
    dialect_name = db.bind.dialect.name if db.bind is not None else "postgresql"
    insert_fn = sqlite_insert if dialect_name == "sqlite" else pg_insert
    until_utc = _normalize_utc(cooldown_until)
    clean_reason = reason[:160]
    now_utc = utcnow()
    stmt = insert_fn(LLMCooldown).values(
        provider_name=provider_name,
        model=model,
        cooldown_until=until_utc,
        reason=clean_reason,
        updated_at=now_utc,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["provider_name"],
        set_={
            "model": model,
            "cooldown_until": until_utc,
            "reason": clean_reason,
            "updated_at": now_utc,
        },
    )
    db.execute(stmt)
    db.flush()


def _load_active_cooldowns_safe() -> dict[str, LLMCooldown]:
    """Load shared cooldowns without crashing if DB is uninitialized."""
    try:
        with db_mod.session_scope() as db:
            return get_active_cooldowns(db)
    except Exception:
        return {}


def _persist_cooldown_safe(
    provider_name: str,
    model: str,
    seconds: float,
    reason: str,
) -> datetime:
    """Persist a provider cooldown to DB and return the resulting UTC timestamp."""
    until = utcnow() + timedelta(seconds=max(60.0, min(86400.0, seconds)))
    try:
        with db_mod.session_scope() as db:
            set_provider_cooldown(
                db,
                provider_name=provider_name,
                model=model,
                cooldown_until=until,
                reason=reason,
            )
    except Exception:
        pass
    return until


def get_earliest_cooldown_retry() -> datetime | None:
    """Return the earliest `cooldown_until` across active cooldowns, if any."""
    active = _load_active_cooldowns_safe()
    if not active:
        return None
    return min(_normalize_utc(row.cooldown_until) for row in active.values())


def _extract_retry_after_seconds(exc: RateLimitError | APIStatusError) -> float | None:
    """Read numeric Retry-After or reset header from an OpenAI/httpx exception."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    raw = response.headers.get("retry-after") or response.headers.get("x-ratelimit-reset-tokens")
    if not raw:
        return None
    cleaned = raw.strip().lower()
    if cleaned.endswith("ms"):
        try:
            return max(0.25, float(cleaned[:-2]) / 1000.0)
        except ValueError:
            return None
    if cleaned.endswith("s"):
        cleaned = cleaned[:-1]
    try:
        return max(0.25, float(cleaned))
    except ValueError:
        return None


def _is_daily_or_hard_rate_limit(exc: RateLimitError | APIStatusError) -> tuple[bool, float]:
    """Detect non-retryable / daily RPD/TPD limits and return `(is_daily, cooldown_seconds)`."""
    response = getattr(exc, "response", None)
    retry_after = _extract_retry_after_seconds(exc)
    err_text = str(exc).lower()
    daily_markers = ("requests per day", "per day", "rpd", "tpd", "daily")
    has_daily_text = any(marker in err_text for marker in daily_markers)

    if response is not None:
        should_retry = str(response.headers.get("x-should-retry") or "").strip().lower()
        remaining_req = str(response.headers.get("x-ratelimit-remaining-requests") or "").strip()
        if should_retry == "false" or remaining_req == "0" or has_daily_text:
            wait = retry_after if (retry_after is not None and retry_after >= 60.0) else 900.0
            return True, wait

    if retry_after is not None and retry_after > 30.0:
        return True, retry_after
    if has_daily_text:
        return True, 900.0
    return False, min(4.0, retry_after) if retry_after is not None else 1.0


def _compute_short_backoff(attempt: int, exc: Exception | None = None) -> float:
    """Return brief bounded backoff (<= 4.0s) for transient 429 or network hiccups."""
    if isinstance(exc, (RateLimitError, APIStatusError)):
        retry_after = _extract_retry_after_seconds(exc)
        if retry_after is not None:
            return min(4.0, retry_after)
    return min(3.0, 0.5 * (2**attempt) + random.uniform(0.0, 0.25))


def _validate_tool_calls(
    tool_calls: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> str | None:
    """Validate streamed tool calls against declared schemas; return error text or None."""
    if not tool_calls:
        return None
    allowed_names = {
        str((t.get("function") or {}).get("name") or "")
        for t in (tools or [])
        if isinstance(t, dict)
    }
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name or (allowed_names and name not in allowed_names):
            return f"Unknown or empty tool name '{name}'."
        raw_args = str(fn.get("arguments") or "{}").strip() or "{}"
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return f"Malformed JSON arguments for {name}: {exc.msg}."
        if not isinstance(parsed, dict):
            return f"Tool arguments for {name} must be a JSON object."
    return None


class GroqLLMClient:
    """Multi-provider OpenAI-compatible streaming client with shared Neon cooldowns."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        providers: list[LLMProviderConfig] | None = None,
        temperature: float | None = None,
        max_retries: int | None = None,
        timeout: float | None = None,
        use_db_cooldowns: bool | None = None,
    ) -> None:
        settings = get_settings()
        self.temperature = (
            settings.llm_temperature if temperature is None else float(temperature)
        )
        self.max_retries = (
            settings.llm_max_retries if max_retries is None else max(1, int(max_retries))
        )
        self.timeout = settings.llm_timeout_seconds if timeout is None else float(timeout)

        # Preserve single-client construction for unit tests while using full chain in prod.
        self._explicit_mode = any(
            v is not None for v in (api_key, base_url, model, fallback_model, providers)
        )
        self.api_key = api_key if api_key is not None else settings.groq_api_key
        self.base_url = base_url or settings.llm_base_url
        self.model = model or settings.llm_model
        self.fallback_model = fallback_model or settings.llm_fallback_model
        self._custom_providers = providers
        self._use_db_cooldowns = (
            not self._explicit_mode if use_db_cooldowns is None else bool(use_db_cooldowns)
        )
        self._client: AsyncOpenAI | None = None  # Used when unit tests inject FakeAsyncOpenAI
        self._clients_by_provider: dict[str, AsyncOpenAI] = {}
        self._local_cooldown_until: dict[str, float] = {}

    def _build_provider_chain(self) -> list[LLMProviderConfig]:
        if self._custom_providers is not None:
            return list(self._custom_providers)
        if self._explicit_mode:
            chain: list[LLMProviderConfig] = []
            if self.api_key:
                chain.append(
                    LLMProviderConfig(
                        name=f"CUSTOM:{self.model}",
                        api_key=self.api_key,
                        base_url=self.base_url,
                        model=self.model,
                        is_fallback=False,
                    )
                )
                if self.fallback_model and self.fallback_model != self.model:
                    chain.append(
                        LLMProviderConfig(
                            name=f"CUSTOM:{self.fallback_model}",
                            api_key=self.api_key,
                            base_url=self.base_url,
                            model=self.fallback_model,
                            is_fallback=True,
                        )
                    )
            return chain
        return resolve_llm_providers(include_unconfigured=False)

    def _get_client_for(self, provider: LLMProviderConfig) -> AsyncOpenAI:
        if self._client is not None:
            return self._client
        if not provider.api_key:
            raise TwiggyError(
                VALIDATION_ERROR,
                f"API key missing for provider {provider.name}.",
                status_code=503,
            )
        cached = self._clients_by_provider.get(provider.name)
        if cached is not None:
            return cached
        extra_headers: dict[str, str] = {}
        if "openrouter.ai" in provider.base_url.lower():
            extra_headers = {
                "HTTP-Referer": "https://twiggy-genie-aks.vercel.app",
                "X-Title": "Twiggy Genie",
            }
        client = AsyncOpenAI(
            api_key=provider.api_key,
            base_url=provider.base_url,
            timeout=self.timeout,
            max_retries=0,
            default_headers=extra_headers or None,
        )
        self._clients_by_provider[provider.name] = client
        return client

    async def stream_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream one completion round across configured providers with cooldowns & failover."""
        chain = self._build_provider_chain()
        if not chain:
            raise TwiggyError(
                "LLM_UNAVAILABLE",
                "No LLM providers are configured with an API key.",
                status_code=503,
            )

        db_cooldowns = _load_active_cooldowns_safe() if self._use_db_cooldowns else {}
        now_mono = time.monotonic()

        active_providers: list[LLMProviderConfig] = []
        for prov in chain:
            if prov.name in db_cooldowns:
                logger.info(
                    "Skipping provider=%s model=%s (shared cooldown until %s)",
                    prov.name,
                    prov.model,
                    db_cooldowns[prov.name].cooldown_until.isoformat(),
                )
                continue
            local_until = self._local_cooldown_until.get(prov.name, 0.0)
            if now_mono < local_until:
                continue
            active_providers.append(prov)

        if not active_providers:
            raise TwiggyError(
                "LLM_UNAVAILABLE",
                "All configured LLM providers are currently in cooldown.",
                status_code=503,
            )

        last_exc: Exception | None = None
        last_was_tool_schema_400 = False

        for prov_idx, prov in enumerate(active_providers):
            has_more_providers = prov_idx + 1 < len(active_providers)
            for attempt in range(self.max_retries):
                started = time.perf_counter()
                final_response: dict[str, Any] | None = None
                emitted_to_caller = False
                try:
                    async for event in self._stream_once(
                        provider=prov,
                        messages=messages,
                        tools=tools,
                        tool_choice=tool_choice,
                    ):
                        if event["type"] == "token":
                            emitted_to_caller = True
                            yield event
                        elif event["type"] == "response":
                            final_response = event

                    if final_response is None:
                        break

                    tool_calls = final_response.get("tool_calls") or []
                    content_text = str(final_response.get("content") or "").strip()

                    tool_err = _validate_tool_calls(tool_calls, tools)
                    if tool_err and not emitted_to_caller:
                        last_exc = ValueError(tool_err)
                        last_was_tool_schema_400 = True
                        logger.warning(
                            "Provider failover provider=%s model=%s reason=%s",
                            prov.name,
                            prov.model,
                            tool_err,
                        )
                        break

                    if not tool_calls and not content_text and not emitted_to_caller:
                        last_exc = ValueError("Empty completion with no tool calls.")
                        logger.warning(
                            "Provider failover provider=%s model=%s reason=empty_completion",
                            prov.name,
                            prov.model,
                        )
                        break

                    latency_ms = max(1, int((time.perf_counter() - started) * 1000))
                    u = final_response.get("usage") or {}
                    logger.info(
                        "LLM call OK provider=%s model=%s latency_ms=%d prompt_tokens=%s completion_tokens=%s total_tokens=%s",
                        prov.name,
                        prov.model,
                        latency_ms,
                        u.get("prompt_tokens", 0),
                        u.get("completion_tokens", 0),
                        u.get("total_tokens", 0),
                    )
                    yield final_response
                    return

                except RateLimitError as exc:
                    last_exc = exc
                    last_was_tool_schema_400 = False
                    if emitted_to_caller:
                        raise
                    is_daily, wait_sec = _is_daily_or_hard_rate_limit(exc)
                    if is_daily:
                        self._local_cooldown_until[prov.name] = time.monotonic() + wait_sec
                        if self._use_db_cooldowns:
                            _persist_cooldown_safe(
                                prov.name, prov.model, wait_sec, "rate_limit_daily"
                            )
                        logger.warning(
                            "Provider daily 429 provider=%s model=%s cooldown_s=%.0f",
                            prov.name,
                            prov.model,
                            wait_sec,
                        )
                        break

                    raw_wait = _extract_retry_after_seconds(exc) or 1.0
                    if has_more_providers and raw_wait > 2.5:
                        self._local_cooldown_until[prov.name] = time.monotonic() + max(10.0, raw_wait)
                        logger.info(
                            "Provider short-cooldown failover provider=%s model=%s retry_after=%.2f",
                            prov.name,
                            prov.model,
                            raw_wait,
                        )
                        break

                    # Short 429: retry once after a brief backoff, then move on.
                    if attempt == 0 and self.max_retries > 1:
                        brief = min(4.0, raw_wait)
                        logger.info(
                            "Short 429 provider=%s model=%s backoff_s=%.2f",
                            prov.name,
                            prov.model,
                            brief,
                        )
                        await asyncio.sleep(brief)
                        continue
                    self._local_cooldown_until[prov.name] = time.monotonic() + max(10.0, raw_wait)
                    break

                except (APIConnectionError, APITimeoutError) as exc:
                    last_exc = exc
                    last_was_tool_schema_400 = False
                    if emitted_to_caller:
                        raise
                    logger.warning(
                        "Provider network/timeout provider=%s model=%s err=%s",
                        prov.name,
                        prov.model,
                        type(exc).__name__,
                    )
                    if attempt == 0 and self.max_retries > 1:
                        await asyncio.sleep(_compute_short_backoff(attempt, exc))
                        continue
                    break

                except APIStatusError as exc:
                    last_exc = exc
                    if emitted_to_caller:
                        raise
                    err_text = str(exc).lower()
                    is_tool_schema_400 = exc.status_code == 400 and (
                        "tool_use_failed" in err_text
                        or "tool call validation failed" in err_text
                        or "did not match schema" in err_text
                        or "tool" in err_text
                    )
                    last_was_tool_schema_400 = is_tool_schema_400
                    if is_tool_schema_400:
                        logger.warning(
                            "Tool schema 400 provider=%s model=%s attempt=%d",
                            prov.name,
                            prov.model,
                            attempt + 1,
                        )
                        if attempt + 1 < min(2, self.max_retries):
                            await asyncio.sleep(0.2)
                            continue
                        break

                    if exc.status_code == 429:
                        is_daily, wait_sec = _is_daily_or_hard_rate_limit(exc)
                        if is_daily:
                            self._local_cooldown_until[prov.name] = time.monotonic() + wait_sec
                            if self._use_db_cooldowns:
                                _persist_cooldown_safe(
                                    prov.name, prov.model, wait_sec, "rate_limit_daily"
                                )
                            break
                        if attempt == 0 and self.max_retries > 1:
                            await asyncio.sleep(min(4.0, wait_sec))
                            continue
                        break

                    if exc.status_code in (400, 401, 402, 403, 404, 500, 502, 503, 504):
                        logger.warning(
                            "Provider HTTP %d provider=%s model=%s -> failover",
                            exc.status_code,
                            prov.name,
                            prov.model,
                        )
                        if exc.status_code in (401, 402, 403) and self._use_db_cooldowns:
                            _persist_cooldown_safe(
                                prov.name, prov.model, 3600.0, f"http_{exc.status_code}"
                            )
                        if exc.status_code >= 500 and attempt == 0 and self.max_retries > 1:
                            await asyncio.sleep(_compute_short_backoff(attempt, exc))
                            continue
                        break
                    raise

        if last_was_tool_schema_400:
            raise TwiggyError(
                "TOOL_SCHEMA_400",
                f"Tool call schema validation failed across providers: {last_exc}",
                status_code=503,
            )

        raise TwiggyError(
            "LLM_UNAVAILABLE",
            f"All configured LLM providers failed or are cooling down: {last_exc}",
            status_code=503,
        )

    async def _stream_once(
        self,
        *,
        provider: LLMProviderConfig,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        client = self._get_client_for(provider)
        kwargs: dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"

        stream = await client.chat.completions.create(**kwargs)
        content_parts: list[str] = []
        tool_calls_by_index: dict[int, dict[str, Any]] = {}
        usage_dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        async for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage_dict = {
                    "prompt_tokens": int(getattr(chunk_usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(
                        getattr(chunk_usage, "completion_tokens", 0) or 0
                    ),
                    "total_tokens": int(getattr(chunk_usage, "total_tokens", 0) or 0),
                }

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = choices[0].delta

            delta_content = getattr(delta, "content", None)
            if delta_content:
                content_parts.append(delta_content)
                yield {"type": "token", "text": delta_content}

            delta_calls = getattr(delta, "tool_calls", None) or []
            for tc in delta_calls:
                idx = int(getattr(tc, "index", 0) or 0)
                entry = tool_calls_by_index.setdefault(
                    idx,
                    {
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if getattr(tc, "id", None):
                    entry["id"] = tc.id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        entry["function"]["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        entry["function"]["arguments"] += fn.arguments

        ordered_calls = [
            tool_calls_by_index[idx] for idx in sorted(tool_calls_by_index.keys())
        ]
        yield {
            "type": "response",
            "content": "".join(content_parts),
            "tool_calls": ordered_calls,
            "usage": usage_dict,
            "model": provider.model,
            "provider": provider.name,
            "fallback_used": provider.is_fallback,
        }


# Clear alias emphasizing the ordered multi-provider chain
ResilientLLMClient = GroqLLMClient
