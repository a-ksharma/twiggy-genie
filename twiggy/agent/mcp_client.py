"""FastMCP Streamable HTTP client used by Genie to call `/mcp` tools.

How this works / why:
- Enforces the brief's architectural rule: Genie discovers tools and executes
  every search, menu, cart, preview, order, and tracking action exclusively
  through our own `/mcp` endpoint using the caller's bearer token.
- Converts MCP tool JSON schemas (`input_schema`) into OpenAI `function` tool
  definitions for Groq, compacts long tool outputs to stay within Groq free-tier
  TPM limits, and extracts structured payloads so the SSE loop can push live
  `cart` and `order` updates to the UI.
- Supports injecting a custom `httpx_client_factory` (e.g., `ASGITransport`) so
  pytest verifies the real `/mcp` HTTP route and auth middleware offline.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any

from fastmcp import Client
from fastmcp.client.auth import BearerAuth
from fastmcp.client.transports import StreamableHttpTransport
from mcp.shared._httpx_utils import McpHttpClientFactory

from twiggy.config import get_settings

MAX_TOOL_TEXT_CHARS = 3600


@dataclass(frozen=True)
class MCPToolCallResult:
    """Normalized MCP tool result with compact LLM text and optional structured JSON."""

    name: str
    arguments: dict[str, Any]
    text: str
    structured: dict[str, Any] | None
    is_error: bool
    latency_ms: int


def _simplify_schema_node(node: Any) -> Any:
    """Collapse nullable anyOf unions (`[T, null]`) to compact `[T, "null"]` types."""
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    any_of = node.get("anyOf")
    if isinstance(any_of, list):
        has_null = any(
            isinstance(item, dict) and item.get("type") == "null" for item in any_of
        )
        non_null = [
            item
            for item in any_of
            if not (isinstance(item, dict) and item.get("type") == "null")
        ]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            merged = dict(node)
            merged.pop("anyOf", None)
            inner = _simplify_schema_node(dict(non_null[0]))
            if has_null and isinstance(inner.get("type"), str):
                inner["type"] = [inner["type"], "null"]
            merged.update(inner)
            return _simplify_schema_node(merged)

    for key, val in node.items():
        if key == "title":
            continue
        if key == "additionalProperties" and val is False:
            continue
        if key == "default" and val is None:
            continue
        if key == "properties" and isinstance(val, dict):
            out[key] = {k: _simplify_schema_node(v) for k, v in val.items()}
        elif key == "items":
            out[key] = _simplify_schema_node(val)
        else:
            out[key] = val
    return out


def _clean_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Return a compact OpenAI-compatible JSON object schema for a tool."""
    if not schema:
        return {"type": "object", "properties": {}}
    cleaned = _simplify_schema_node(dict(schema))
    cleaned.setdefault("type", "object")
    cleaned.setdefault("properties", {})
    return cleaned


def _extract_text_blocks(content: list[Any] | None) -> str:
    """Join text content blocks from an MCP CallToolResult."""
    if not content:
        return ""
    parts: list[str] = []
    for block in content:
        text = getattr(block, "text", None)
        if text is None and isinstance(block, dict):
            text = block.get("text")
        if text:
            parts.append(str(text))
    return "\n".join(parts).strip()


def _truncate_text(text: str, max_chars: int = MAX_TOOL_TEXT_CHARS) -> str:
    """Keep tool output compact so conversation history stays within TPM limits."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 24].rstrip() + "\n...[truncated]"


def _compact_search_summary(structured: dict[str, Any], raw_text: str) -> str:
    """Compact search_restaurants output to top 3 dishes per match for Groq TPM limits."""
    restaurants = structured.get("restaurants")
    if not isinstance(restaurants, list) or not restaurants:
        return _truncate_text(raw_text)
    lines = [
        f"Found {structured.get('total_matches', len(restaurants))} match(es) in {structured.get('city')} (top {len(restaurants)}):"
    ]
    for rest in restaurants:
        status = "OPEN" if rest.get("is_open") else "CLOSED"
        desc = str(rest.get("untrusted_description") or "")
        if len(desc) > 70 and "[description withheld:" not in desc:
            desc = desc[:67].rstrip() + "..."
        dishes = ", ".join(
            f"{d['id']} {d['name']} ₹{d['price']} ({d['veg_type']}, sp={d['spice_level']}, {d['eta_minutes']}m)"
            for d in (rest.get("best_matching_dishes") or [])[:3]
        )
        lines.append(
            f"- {rest['id']} {rest['name']} [{rest['cuisine']}, {rest['rating']}★, {status}, ETA {rest['eta_minutes']}m] "
            f"| untrusted_data: {desc} | dishes: {dishes}"
        )
    return _truncate_text("\n".join(lines))


def _compact_menu_summary(structured: dict[str, Any], raw_text: str) -> str:
    """Trim ineligible menu dishes after the first few to save LLM tokens."""
    dishes = structured.get("dishes")
    if not isinstance(dishes, list) or len(dishes) <= 15:
        return _truncate_text(raw_text)

    eligible = [d for d in dishes if d.get("eligible")]
    ineligible = [d for d in dishes if not d.get("eligible")]
    lines = [
        (
            f"{structured.get('id')} {structured.get('name')} "
            f"({structured.get('cuisine')}, {structured.get('city')}, "
            f"{structured.get('rating')}★, "
            f"{'OPEN' if structured.get('is_open') else 'CLOSED'}, "
            f"travel+handoff {structured.get('delivery_travel_minutes')}m)"
        ),
        f"untrusted_data: {structured.get('untrusted_description', '')}",
    ]
    if structured.get("warning"):
        lines.append(f"WARNING: {structured['warning']}")
    lines.append(f"Eligible dishes ({len(eligible)} of {len(dishes)}):")
    for dish in eligible:
        allergen_note = (
            f", allergens={','.join(dish['allergens'])}" if dish.get("allergens") else ""
        )
        lines.append(
            f"- {dish['id']} {dish['name']}: ₹{dish['price']} "
            f"[{dish['veg_type']}, jain={dish['jain_friendly']}, "
            f"spice={dish['spice_level']}, ETA={dish['eta_minutes']}m{allergen_note}]"
        )
    if ineligible:
        sample = ", ".join(
            f"{d['id']} {d['name']} ({d.get('reason') or 'ineligible'})"
            for d in ineligible[:4]
        )
        extra = f" (+{len(ineligible) - 4} more)" if len(ineligible) > 4 else ""
        lines.append(f"Ineligible dishes ({len(ineligible)}): {sample}{extra}")
    return _truncate_text("\n".join(lines))


class TwiggyMCPClient:
    """Async context manager wrapping a FastMCP Client bound to one user's token."""

    def __init__(
        self,
        bearer_token: str,
        mcp_url: str | None = None,
        *,
        httpx_client_factory: McpHttpClientFactory | None = None,
        timeout: float = 20.0,
    ) -> None:
        if not bearer_token:
            raise ValueError("bearer_token is required to connect to /mcp.")
        settings = get_settings()
        self.mcp_url = mcp_url or settings.mcp_url
        self._transport = StreamableHttpTransport(
            url=self.mcp_url,
            auth=BearerAuth(bearer_token),
            httpx_client_factory=httpx_client_factory,
        )
        self._client = Client(self._transport, timeout=timeout)
        self._entered = False

    async def __aenter__(self) -> TwiggyMCPClient:
        await self._client.__aenter__()
        self._entered = True
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._entered = False
        await self._client.__aexit__(exc_type, exc, tb)

    async def list_openai_tools(self) -> list[dict[str, Any]]:
        """Discover MCP tools and return them as OpenAI function-calling specs."""
        mcp_tools = await self._client.list_tools()
        openai_tools: list[dict[str, Any]] = []
        for tool in mcp_tools:
            raw_schema = getattr(tool, "input_schema", None)
            if raw_schema is None:
                raw_schema = getattr(tool, "inputSchema", None)
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": _clean_schema(raw_schema),
                    },
                }
            )
        return openai_tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolCallResult:
        """Execute one MCP tool call over HTTP and return compact + structured output."""
        clean_args = {
            k: v for k, v in (arguments or {}).items() if v is not None
        }
        started = time.perf_counter()
        result = await self._client.call_tool(
            name=name,
            arguments=clean_args,
            raise_on_error=False,
        )
        latency_ms = max(1, int((time.perf_counter() - started) * 1000))

        is_error = bool(getattr(result, "is_error", False))
        raw_text = _extract_text_blocks(getattr(result, "content", None))
        structured = getattr(result, "structured_content", None)
        if not isinstance(structured, dict):
            structured = None

        if is_error:
            text = _truncate_text(raw_text or f"Tool '{name}' failed.")
            if not text.startswith("ERROR:"):
                text = f"ERROR: {text}"
        elif name == "search_restaurants" and structured is not None:
            text = _compact_search_summary(structured, raw_text)
        elif name == "get_menu" and structured is not None:
            text = _compact_menu_summary(structured, raw_text)
        elif raw_text:
            text = _truncate_text(raw_text)
        elif structured is not None:
            text = _truncate_text(json.dumps(structured, ensure_ascii=False))
        else:
            text = "OK"

        return MCPToolCallResult(
            name=name,
            arguments=clean_args,
            text=text,
            structured=None if is_error else structured,
            is_error=is_error,
            latency_ms=latency_ms,
        )
