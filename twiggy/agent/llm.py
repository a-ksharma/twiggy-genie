"""Groq OpenAI-compatible async LLM client with retry, rate-limit backoff, and fallback.

How this works / why:
- Uses the official `openai` SDK (`AsyncOpenAI`) pointed at Groq's OpenAI-compatible
  endpoint (`https://api.groq.com/openai/v1`), keeping the stack free of heavy
  agent frameworks like LangChain/LangGraph.
- Free-tier Groq limits are per model per org and tight on tokens/minute. This
  client handles HTTP 429 by honoring `Retry-After` headers with exponential
  backoff, and automatically falls back from `LLM_MODEL` (`openai/gpt-oss-120b`)
  to `LLM_FALLBACK_MODEL` (`openai/gpt-oss-20b`) when rate limits or temporary
  unavailability persist.
- Accumulates token usage (`prompt_tokens`, `completion_tokens`, `total_tokens`)
  so the UI/evals harness can report usage and equivalent cost cleanly.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
import random
import time
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from twiggy.config import get_settings
from twiggy.errors import VALIDATION_ERROR, TwiggyError


@dataclass
class TokenUsage:
    """Cumulative token and model metrics across one Genie user turn."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    model: str = ""
    fallback_used: bool = False

    def add(self, prompt: int, completion: int, total: int, model: str, fallback: bool) -> None:
        self.prompt_tokens += max(0, int(prompt))
        self.completion_tokens += max(0, int(completion))
        self.total_tokens += max(0, int(total))
        self.llm_calls += 1
        self.model = model
        self.fallback_used = self.fallback_used or fallback

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "model": self.model,
            "fallback_used": self.fallback_used,
            "actual_cost_usd": 0.0,
        }


def _extract_retry_after_seconds(exc: RateLimitError | APIStatusError) -> float | None:
    """Read numeric Retry-After header from an OpenAI/httpx exception if present."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    raw = response.headers.get("retry-after") or response.headers.get("x-ratelimit-reset-tokens")
    if not raw:
        return None
    cleaned = raw.strip().lower()
    if cleaned.endswith("ms"):
        try:
            return max(0.25, min(25.0, float(cleaned[:-2]) / 1000.0))
        except ValueError:
            return None
    if cleaned.endswith("s"):
        cleaned = cleaned[:-1]
    try:
        return max(0.25, min(25.0, float(cleaned)))
    except ValueError:
        return None


def _is_exhausted_rate_limit(exc: RateLimitError | APIStatusError) -> bool:
    """Return True when Groq marks a quota/RPD limit as non-retryable or >30s wait."""
    response = getattr(exc, "response", None)
    if response is None:
        return False
    should_retry = str(response.headers.get("x-should-retry") or "").strip().lower()
    if should_retry == "false":
        return True
    raw = response.headers.get("retry-after")
    if raw:
        cleaned = raw.strip().lower().rstrip("s")
        try:
            if float(cleaned) > 30.0:
                return True
        except ValueError:
            pass
    return False


def _compute_backoff_seconds(
    attempt: int,
    exc: Exception | None = None,
) -> float:
    """Return bounded exponential backoff (honoring Retry-After when available)."""
    if isinstance(exc, (RateLimitError, APIStatusError)):
        retry_after = _extract_retry_after_seconds(exc)
        if retry_after is not None:
            return retry_after
    base = min(8.0, 0.8 * (2**attempt))
    jitter = random.uniform(0.0, 0.35)
    return base + jitter


class GroqLLMClient:
    """Async streaming chat-completions wrapper for Groq free-tier models."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        temperature: float | None = None,
        max_retries: int | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.groq_api_key
        self.base_url = base_url or settings.llm_base_url
        self.model = model or settings.llm_model
        self.fallback_model = fallback_model or settings.llm_fallback_model
        self.temperature = (
            settings.llm_temperature if temperature is None else float(temperature)
        )
        self.max_retries = (
            settings.llm_max_retries if max_retries is None else int(max_retries)
        )
        self.timeout = settings.llm_timeout_seconds if timeout is None else float(timeout)
        self._client: AsyncOpenAI | None = None
        self._cooldown_until: dict[str, float] = {}

    def _get_client(self) -> AsyncOpenAI:
        if not self.api_key:
            raise TwiggyError(
                VALIDATION_ERROR,
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in .env to use Genie.",
                status_code=503,
            )
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,  # We manage 429 + fallback explicitly below.
            )
        return self._client

    async def stream_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream one LLM completion round, yielding `token` events and a final `response`.

        Retries HTTP 429 / transient network failures and falls back to
        `self.fallback_model` if the primary model remains rate-limited.
        """
        candidate_models = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            candidate_models.append(self.fallback_model)
        now_mono = time.monotonic()
        active_models = [m for m in candidate_models if now_mono >= self._cooldown_until.get(m, 0.0)]
        cooled_models = [m for m in candidate_models if now_mono < self._cooldown_until.get(m, 0.0)]
        ordered_models = [*active_models, *cooled_models]

        last_exc: Exception | None = None
        last_was_tool_schema_400 = False
        total_backoff_slept = 0.0
        max_round_backoff = 6.0
        for model_idx, model_name in enumerate(ordered_models):
            is_fallback = model_name != self.model
            has_more_models = model_idx + 1 < len(ordered_models)
            for attempt in range(self.max_retries):
                emitted_any = False
                try:
                    async for event in self._stream_once(
                        model_name=model_name,
                        is_fallback=is_fallback,
                        messages=messages,
                        tools=tools,
                        tool_choice=tool_choice,
                    ):
                        if event["type"] == "token":
                            emitted_any = True
                        yield event
                    return
                except RateLimitError as exc:
                    last_exc = exc
                    last_was_tool_schema_400 = False
                    if emitted_any:
                        raise
                    if _is_exhausted_rate_limit(exc):
                        self._cooldown_until[model_name] = time.monotonic() + 300.0
                        break
                    wait_sec = _compute_backoff_seconds(attempt, exc)
                    # Record short cooldown so subsequent steps in this turn skip exhausted buckets.
                    if wait_sec > 2.5 or attempt + 1 >= self.max_retries:
                        self._cooldown_until[model_name] = time.monotonic() + max(10.0, wait_sec)
                    if has_more_models and wait_sec > 2.5:
                        break
                    if (
                        attempt + 1 < self.max_retries
                        and total_backoff_slept + wait_sec <= max_round_backoff
                    ):
                        total_backoff_slept += wait_sec
                        await asyncio.sleep(wait_sec)
                        continue
                    break
                except (APIConnectionError, APITimeoutError) as exc:
                    last_exc = exc
                    last_was_tool_schema_400 = False
                    if emitted_any:
                        raise
                    wait_sec = _compute_backoff_seconds(attempt, exc)
                    if (
                        attempt + 1 < self.max_retries
                        and total_backoff_slept + wait_sec <= max_round_backoff
                    ):
                        total_backoff_slept += wait_sec
                        await asyncio.sleep(wait_sec)
                        continue
                    break
                except APIStatusError as exc:
                    last_exc = exc
                    if emitted_any:
                        raise
                    err_text = str(exc).lower()
                    is_tool_schema_400 = exc.status_code == 400 and (
                        "tool_use_failed" in err_text
                        or "tool call validation failed" in err_text
                        or "did not match schema" in err_text
                    )
                    last_was_tool_schema_400 = is_tool_schema_400
                    if is_tool_schema_400:
                        if attempt + 1 < min(2, self.max_retries):
                            await asyncio.sleep(0.2)
                            continue
                        break
                    if exc.status_code in (429, 500, 502, 503, 504):
                        if exc.status_code == 429 and _is_exhausted_rate_limit(exc):
                            self._cooldown_until[model_name] = time.monotonic() + 300.0
                            break
                        wait_sec = _compute_backoff_seconds(attempt, exc)
                        if has_more_models and exc.status_code == 429 and wait_sec > 2.5:
                            self._cooldown_until[model_name] = time.monotonic() + max(10.0, wait_sec)
                            break
                        if (
                            attempt + 1 < self.max_retries
                            and total_backoff_slept + wait_sec <= max_round_backoff
                        ):
                            total_backoff_slept += wait_sec
                            await asyncio.sleep(wait_sec)
                            continue
                        break
                    raise

        if last_was_tool_schema_400:
            raise TwiggyError(
                "TOOL_SCHEMA_400",
                f"Tool call schema validation failed after retries/fallback: {last_exc}",
                status_code=503,
            )

        raise TwiggyError(
            "LLM_UNAVAILABLE",
            f"Groq LLM request failed after retries/fallback: {last_exc}",
            status_code=503,
        )

    async def _stream_once(
        self,
        *,
        model_name: str,
        is_fallback: bool,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": model_name,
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
            "model": model_name,
            "fallback_used": is_fallback,
        }
