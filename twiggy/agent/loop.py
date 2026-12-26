"""Hand-written async MCP tool-calling loop for Twiggy Genie.

How this works / why:
- Transparent ~180-line tool loop without LangChain/LangGraph:
    1. Open a FastMCP `Client` session to `/mcp` with the caller's bearer token.
    2. Discover the 8 MCP tools dynamically and convert them to OpenAI `tools`.
    3. Loop up to `max_steps` (default 8): stream completion -> execute one or
       more tool calls via `/mcp` (parallel/multi-tool rounds supported cleanly) ->
       append compact results -> repeat until final answer.
- Guarantees `Ref: <confirmation_id>` is preserved whenever `preview_order`
  succeeds in a turn so Turn 2 `"yes"` never wastes extra LLM calls re-previewing.
- Falls back cleanly into Degraded No-LLM Mode (`twiggy/agent/degraded.py`) when
  every LLM provider fails or is cooling down, never showing raw errors.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
import time
from typing import Any

from mcp.shared._httpx_utils import McpHttpClientFactory

from twiggy.agent.degraded import run_degraded_mcp_turn
from twiggy.agent.llm import (
    GroqLLMClient,
    TokenUsage,
    get_earliest_cooldown_retry,
)
from twiggy.agent.mcp_client import TwiggyMCPClient
from twiggy.agent.prompt import build_system_prompt
from twiggy.config import get_settings
from twiggy.errors import TwiggyError

_EMPTY_CART_EVENT: dict[str, Any] = {
    "restaurant_id": None,
    "restaurant_name": None,
    "is_open": None,
    "items": [],
    "item_count": 0,
    "subtotal": 0,
    "delivery_fee": 0,
    "total": 0,
    "eta_minutes": None,
    "over_budget": False,
    "requires_high_value_ack": False,
    "warnings": [],
}


def _trim_history(
    history: list[dict[str, str]] | None,
    max_messages: int,
) -> list[dict[str, str]]:
    """Keep only recent valid user/assistant turns to stay within TPM limits."""
    if not history or max_messages <= 0:
        return []
    cleaned: list[dict[str, str]] = []
    for item in history:
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})
    return cleaned[-max_messages:]


def _parse_tool_args(raw_arguments: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse JSON arguments emitted by the LLM without crashing on syntax slips."""
    raw = (raw_arguments or "").strip()
    if not raw:
        return {}, None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON arguments ({exc.msg}). Pass a valid JSON object."
    if not isinstance(parsed, dict):
        return None, "Tool arguments must be a JSON object."
    return parsed, None


async def _llm_friendly_recovery(
    llm: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    usage: TokenUsage,
    reason: str,
) -> AsyncIterator[dict[str, Any]]:
    """Ask the LLM (without tools) to explain a recoverable issue in simple words."""
    recovery_messages = [
        *messages,
        {
            "role": "system",
            "content": (
                f"Internal note: {reason}. Respond to the user in 1-2 friendly, simple "
                "sentences (e.g., ask them to rephrase or clarify what dish/cuisine they want). "
                "Never mention errors, schemas, JSON, HTTP codes, or internal tools."
            ),
        },
    ]
    collected: list[str] = []
    try:
        async for chunk in llm.stream_turn(recovery_messages, tools, tool_choice="none"):
            if chunk["type"] == "token":
                collected.append(chunk["text"])
                yield {"event": "token", "data": {"text": chunk["text"]}}
            elif chunk["type"] == "response":
                round_usage = chunk.get("usage") or {}
                usage.add(
                    round_usage.get("prompt_tokens", 0),
                    round_usage.get("completion_tokens", 0),
                    round_usage.get("total_tokens", 0),
                    chunk.get("model", usage.model),
                    bool(chunk.get("fallback_used", False)),
                    str(chunk.get("provider") or ""),
                )
                if not collected and chunk.get("content"):
                    collected.append(chunk["content"])
                    yield {"event": "token", "data": {"text": chunk["content"]}}
    except Exception:
        pass

    yield {"event": "recovery_done", "data": {"reply": "".join(collected).strip()}}


def _ensure_preview_ref_suffix(
    reply_text: str,
    latest_preview: dict[str, Any] | None,
) -> str:
    """Return missing `Ref: <confirmation_id>` suffix if reply omitted it."""
    if not latest_preview:
        return ""
    conf_id = str(latest_preview.get("confirmation_id") or "").strip()
    if not conf_id or conf_id in reply_text:
        return ""
    return f"\n\nRef: `{conf_id}`"


async def run_genie_turn(
    *,
    user: Any,
    bearer_token: str,
    message: str,
    history: list[dict[str, str]] | None = None,
    session_id: str | None = None,
    llm_client: Any | None = None,
    mcp_url: str | None = None,
    httpx_client_factory: McpHttpClientFactory | None = None,
    max_steps: int | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Run one multi-step Genie turn over MCP and yield SSE-ready event dicts."""
    settings = get_settings()
    step_limit = max(1, int(max_steps or settings.llm_max_steps))
    llm = llm_client or GroqLLMClient()
    usage = TokenUsage(model=getattr(llm, "model", settings.llm_model))

    trimmed = _trim_history(history, settings.llm_max_history_messages)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(user)},
        *trimmed,
        {"role": "user", "content": message},
    ]

    tool_call_count = 0
    search_call_count = 0
    turn_started = time.monotonic()
    latest_cart: dict[str, Any] | None = None
    latest_order: dict[str, Any] | None = None
    latest_preview: dict[str, Any] | None = None
    reply_chunks: list[str] = []
    tools: list[dict[str, Any]] | None = None
    search_tool_msg_indices: list[int] = []

    async with TwiggyMCPClient(
        bearer_token=bearer_token,
        mcp_url=mcp_url,
        httpx_client_factory=httpx_client_factory,
    ) as mcp_client:
        try:
            tools = await mcp_client.list_openai_tools()

            for step in range(step_limit):
                elapsed_sec = time.monotonic() - turn_started
                is_final_step = (
                    step == step_limit - 1
                    or search_call_count >= 3
                    or elapsed_sec >= 35.0
                )
                round_response: dict[str, Any] | None = None

                stream_kwargs: dict[str, Any] = {}
                if is_final_step:
                    stream_kwargs["tool_choice"] = "none"

                try:
                    async for chunk in llm.stream_turn(messages, tools, **stream_kwargs):
                        if chunk["type"] == "token":
                            text = chunk["text"]
                            reply_chunks.append(text)
                            yield {"event": "token", "data": {"text": text}}
                        elif chunk["type"] == "response":
                            round_response = chunk
                except TwiggyError as exc:
                    if exc.code == "TOOL_SCHEMA_400":
                        recovered_reply = ""
                        async for rec in _llm_friendly_recovery(
                            llm,
                            messages,
                            tools,
                            usage,
                            "A tool argument formatting step failed",
                        ):
                            if rec["event"] == "recovery_done":
                                recovered_reply = rec["data"]["reply"]
                            else:
                                yield rec
                        if recovered_reply:
                            final_reply = ("".join(reply_chunks) + recovered_reply).strip()
                            ref_suffix = _ensure_preview_ref_suffix(final_reply, latest_preview)
                            if ref_suffix:
                                final_reply += ref_suffix
                                yield {"event": "token", "data": {"text": ref_suffix}}
                            yield {
                                "event": "done",
                                "data": {
                                    "session_id": session_id,
                                    "reply": final_reply,
                                    "tool_calls": tool_call_count,
                                    "usage": usage.to_dict(),
                                    "cart": latest_cart,
                                    "order": latest_order,
                                    "preview": latest_preview,
                                    "degraded": False,
                                },
                            }
                            return
                    raise

                if round_response is None:
                    break

                round_usage = round_response.get("usage") or {}
                usage.add(
                    round_usage.get("prompt_tokens", 0),
                    round_usage.get("completion_tokens", 0),
                    round_usage.get("total_tokens", 0),
                    round_response.get("model", usage.model),
                    bool(round_response.get("fallback_used", False)),
                    str(round_response.get("provider") or ""),
                )

                tool_calls = round_response.get("tool_calls") or []
                content_text = round_response.get("content") or ""

                if not tool_calls:
                    final_reply = "".join(reply_chunks).strip() or content_text.strip()
                    if not final_reply:
                        last_tool = next(
                            (m["content"] for m in reversed(messages) if m["role"] == "tool"),
                            "",
                        )
                        final_reply = (
                            last_tool
                            or "I could not generate a response for that request. Please try again."
                        )
                        yield {"event": "token", "data": {"text": final_reply}}
                    ref_suffix = _ensure_preview_ref_suffix(final_reply, latest_preview)
                    if ref_suffix:
                        final_reply += ref_suffix
                        yield {"event": "token", "data": {"text": ref_suffix}}
                    yield {
                        "event": "done",
                        "data": {
                            "session_id": session_id,
                            "reply": final_reply,
                            "tool_calls": tool_call_count,
                            "usage": usage.to_dict(),
                            "cart": latest_cart,
                            "order": latest_order,
                            "preview": latest_preview,
                            "degraded": False,
                        },
                    }
                    return

                messages.append(
                    {
                        "role": "assistant",
                        "content": content_text or None,
                        "tool_calls": tool_calls,
                    }
                )
                if content_text:
                    reply_chunks.append("\n\n")
                    yield {"event": "token", "data": {"text": "\n\n"}}

                # Execute all tool calls emitted in this round in order (supports parallel/multi-tool batches).
                for tc in tool_calls:
                    tool_call_count += 1
                    tc_id = str(tc.get("id") or f"call_{tool_call_count}")
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "")
                    raw_args = str(fn.get("arguments") or "{}")
                    parsed_args, parse_err = _parse_tool_args(raw_args)

                    yield {
                        "event": "tool_call",
                        "data": {
                            "id": tc_id,
                            "name": fn_name,
                            "arguments": parsed_args if parsed_args is not None else raw_args,
                        },
                    }

                    if parse_err is not None or parsed_args is None:
                        err_msg = f"ERROR: {parse_err}"
                        yield {
                            "event": "tool_result",
                            "data": {
                                "id": tc_id,
                                "name": fn_name,
                                "summary": err_msg,
                                "is_error": True,
                                "latency_ms": 0,
                            },
                        }
                        messages.append(
                            {"role": "tool", "tool_call_id": tc_id, "content": err_msg}
                        )
                        continue

                    tool_res = await mcp_client.call_tool(fn_name, parsed_args)
                    yield {
                        "event": "tool_result",
                        "data": {
                            "id": tc_id,
                            "name": fn_name,
                            "summary": tool_res.text,
                            "is_error": tool_res.is_error,
                            "latency_ms": tool_res.latency_ms,
                        },
                    }

                    if tool_res.structured is not None:
                        if fn_name in ("add_to_cart", "view_cart"):
                            latest_cart = tool_res.structured
                            if fn_name == "add_to_cart":
                                latest_preview = None
                            yield {"event": "cart", "data": latest_cart}
                        elif fn_name == "preview_order":
                            latest_preview = tool_res.structured
                        elif fn_name == "place_order":
                            latest_order = tool_res.structured
                            latest_cart = dict(_EMPTY_CART_EVENT)
                            latest_preview = None
                            yield {"event": "order", "data": latest_order}
                            yield {"event": "cart", "data": latest_cart}
                        elif fn_name in ("track_order", "cancel_order"):
                            latest_order = tool_res.structured
                            yield {"event": "order", "data": latest_order}

                    if fn_name in ("search_restaurants", "get_menu"):
                        search_call_count += 1
                    if fn_name in ("search_restaurants", "get_menu", "add_to_cart", "preview_order"):
                        for old_idx in search_tool_msg_indices:
                            messages[old_idx]["content"] = "[earlier search summary compacted]"
                        search_tool_msg_indices.clear()

                    messages.append(
                        {"role": "tool", "tool_call_id": tc_id, "content": tool_res.text}
                    )
                    if fn_name in ("search_restaurants", "get_menu"):
                        search_tool_msg_indices.append(len(messages) - 1)

            fallback_text = (
                "".join(reply_chunks).strip()
                or "I reached the step limit for this turn. Please tell me how you'd like to continue."
            )
            ref_suffix = _ensure_preview_ref_suffix(fallback_text, latest_preview)
            if ref_suffix:
                fallback_text += ref_suffix
                yield {"event": "token", "data": {"text": ref_suffix}}
            yield {
                "event": "done",
                "data": {
                    "session_id": session_id,
                    "reply": fallback_text,
                    "tool_calls": tool_call_count,
                    "usage": usage.to_dict(),
                    "cart": latest_cart,
                    "order": latest_order,
                    "preview": latest_preview,
                    "degraded": False,
                },
            }

        except Exception:
            # Every LLM provider failed or is in cooldown -> run Degraded No-LLM Mode over MCP.
            retry_at = get_earliest_cooldown_retry()
            degraded = await run_degraded_mcp_turn(
                mcp_client,
                message=message,
                retry_at=retry_at,
            )
            for tc in degraded["tool_calls"]:
                tool_call_count += 1
                yield {"event": "tool_call", "data": tc}
            for tr in degraded["tool_results"]:
                yield {"event": "tool_result", "data": tr}
            if degraded["cart"] is not None:
                latest_cart = degraded["cart"]
                yield {"event": "cart", "data": latest_cart}
            if degraded["order"] is not None:
                latest_order = degraded["order"]
                yield {"event": "order", "data": latest_order}

            yield {
                "event": "degraded",
                "data": {
                    "banner": degraded["banner"],
                    "retry_message": degraded["retry_message"],
                    "restaurants": degraded["restaurants"],
                    "requested_qty": degraded["requested_qty"],
                },
            }
            yield {"event": "token", "data": {"text": degraded["reply"]}}
            yield {
                "event": "done",
                "data": {
                    "session_id": session_id,
                    "reply": degraded["reply"],
                    "tool_calls": tool_call_count,
                    "usage": usage.to_dict(),
                    "cart": latest_cart,
                    "order": latest_order,
                    "preview": latest_preview,
                    "degraded": True,
                },
            }
