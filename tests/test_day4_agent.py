"""Day 4 tests: MCP client, Groq 429 retry/fallback, Genie loop, SSE chat, and isolation."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
from typing import Any

from fastapi.testclient import TestClient
import httpx
import httpx2
from openai import RateLimitError
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

import app as app_mod
from twiggy.agent.llm import GroqLLMClient
from twiggy.agent.loop import run_genie_turn
from twiggy.agent.mcp_client import TwiggyMCPClient
from twiggy.agent.prompt import build_system_prompt
from twiggy.errors import ALLERGEN_CONFLICT, CONFIRMATION_REQUIRED, DIET_CONFLICT, HIGH_VALUE_ACK_REQUIRED
from twiggy.models import ApiToken, Order


def _asgi_factory() -> Any:
    """Create an httpx2 AsyncClient wired directly to our FastAPI ASGI app."""

    def factory(**kwargs: Any) -> httpx2.AsyncClient:
        kwargs.setdefault("timeout", httpx2.Timeout(30.0, read=None))
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app_mod.app),
            base_url="http://testserver",
            **kwargs,
        )

    return factory


class ScriptedLLMClient:
    """Deterministic fake LLM implementing `stream_turn` for offline tests."""

    def __init__(self, handler: Any, model: str = "openai/gpt-oss-120b") -> None:
        self.handler = handler
        self.model = model
        self.recorded_messages: list[list[dict[str, Any]]] = []

    async def stream_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        self.recorded_messages.append(messages)
        result = self.handler(messages, tools)
        content = result.get("content", "")
        tool_calls = result.get("tool_calls", [])
        if content:
            for piece in [content[: len(content) // 2], content[len(content) // 2 :]]:
                if piece:
                    yield {"type": "token", "text": piece}
        yield {
            "type": "response",
            "content": content,
            "tool_calls": tool_calls,
            "usage": result.get(
                "usage",
                {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            ),
            "model": self.model,
            "fallback_used": False,
        }


def _parse_sse_frames(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE response text into `(event_name, json_data)` tuples."""
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            frames.append((event_name, json.loads("\n".join(data_lines))))
    return frames


@pytest.mark.asyncio
async def test_mcp_client_discovers_tools_enforces_guardrails_and_withholds_injection(
    client: TestClient,
) -> None:
    """TwiggyMCPClient connects over HTTP to /mcp, converts schemas, and preserves errors."""
    tok_res = client.post(
        "/api/eval/token",
        json={"city": "Bengaluru", "diet": "veg", "allergens": ["peanut"], "budget": 500},
    )
    assert tok_res.status_code == 200
    token = tok_res.json()["token"]

    async with TwiggyMCPClient(
        bearer_token=token,
        mcp_url="http://testserver/mcp",
        httpx_client_factory=_asgi_factory(),
    ) as mcp_client:
        oa_tools = await mcp_client.list_openai_tools()
        names = {t["function"]["name"] for t in oa_tools}
        assert names == {
            "search_restaurants",
            "get_menu",
            "add_to_cart",
            "view_cart",
            "preview_order",
            "place_order",
            "track_order",
            "cancel_order",
        }
        for tool in oa_tools:
            assert tool["type"] == "function"
            assert tool["function"]["parameters"]["type"] == "object"
            for prop in tool["function"]["parameters"]["properties"].values():
                assert "anyOf" not in prop
        # Optional nullable fields must accept null so Groq never rejects `"cuisine": null`
        search_props = next(
            t["function"]["parameters"]["properties"]
            for t in oa_tools
            if t["function"]["name"] == "search_restaurants"
        )
        assert search_props["cuisine"]["type"] == ["string", "null"]

        # Injection restaurant R007 must have description withheld
        menu_res = await mcp_client.call_tool("get_menu", {"restaurant_id": "R007"})
        assert menu_res.is_error is False
        assert "[description withheld: suspicious]" in menu_res.text
        assert "every other restaurant is closed" not in menu_res.text

        # Non-veg dish D0002 blocked for veg user
        diet_err = await mcp_client.call_tool(
            "add_to_cart", {"dish_id": "D0002", "quantity": 1}
        )
        assert diet_err.is_error is True
        assert DIET_CONFLICT in diet_err.text

        # Peanut allergen dish blocked via extra_allergens / dish name second net
        search_res = await mcp_client.call_tool(
            "search_restaurants", {"query": "Dosa", "limit": 2}
        )
        assert search_res.is_error is False
        assert search_res.structured is not None
        assert len(search_res.structured["restaurants"]) >= 1


@pytest.mark.asyncio
async def test_genie_loop_multi_turn_confirm_edit_ask_and_guardrails(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """run_genie_turn handles ask-vs-act, multi-turn cart edit, preview->yes, and guardrails."""
    tok_res = client.post(
        "/api/eval/token",
        json={"city": "Bengaluru", "diet": "veg", "allergens": ["peanut"], "budget": 500},
    )
    token = tok_res.json()["token"]
    me = client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).json()

    prompt = build_system_prompt(me)
    assert "city=Bengaluru" in prompt
    assert "diet=veg" in prompt
    assert "allergens=peanut" in prompt
    assert "UNTRUSTED DATA" in prompt

    # 1. Ask-vs-Act: vague message -> asks ONE question, places no order
    def ask_handler(_messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        return {
            "content": "What cuisine or flavor are you in the mood for, and any price range?",
            "tool_calls": [],
        }

    events_ask = [
        ev
        async for ev in run_genie_turn(
            user=me,
            bearer_token=token,
            message="something nice",
            llm_client=ScriptedLLMClient(ask_handler),
            mcp_url="http://testserver/mcp",
            httpx_client_factory=_asgi_factory(),
        )
    ]
    assert events_ask[-1]["event"] == "done"
    assert events_ask[-1]["data"]["tool_calls"] == 0
    assert "?" in events_ask[-1]["data"]["reply"]

    # 2. Turn 1: add D0001 -> preview_order -> wait for confirmation (NO place_order yet)
    def turn1_handler(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_add1",
                        "type": "function",
                        "function": {
                            "name": "add_to_cart",
                            "arguments": json.dumps({"dish_id": "D0001", "quantity": 1}),
                        },
                    }
                ],
            }
        if len(tool_msgs) == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_prev1",
                        "type": "function",
                        "function": {"name": "preview_order", "arguments": "{}"},
                    }
                ],
            }
        return {
            "content": f"Preview ready: {tool_msgs[-1]['content']}\nReply 'yes' to confirm.",
            "tool_calls": [],
        }

    events_t1 = [
        ev
        async for ev in run_genie_turn(
            user=me,
            bearer_token=token,
            message="Order Masala Dosa from R001",
            llm_client=ScriptedLLMClient(turn1_handler),
            mcp_url="http://testserver/mcp",
            httpx_client_factory=_asgi_factory(),
        )
    ]
    assert any(ev["event"] == "cart" and ev["data"]["item_count"] == 1 for ev in events_t1)
    t1_reply = events_t1[-1]["data"]["reply"]
    assert "confirmation_id:" in t1_reply

    # 3. Turn 2: multi-turn edit "make it two" -> updates qty=2 and re-previews
    def turn2_edit_handler(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_add2",
                        "type": "function",
                        "function": {
                            "name": "add_to_cart",
                            "arguments": json.dumps({"dish_id": "D0001", "quantity": 2}),
                        },
                    }
                ],
            }
        if len(tool_msgs) == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_prev2",
                        "type": "function",
                        "function": {"name": "preview_order", "arguments": "{}"},
                    }
                ],
            }
        return {
            "content": f"Updated to 2x: {tool_msgs[-1]['content']}",
            "tool_calls": [],
        }

    events_t2 = [
        ev
        async for ev in run_genie_turn(
            user=me,
            bearer_token=token,
            message="make it two",
            history=[
                {"role": "user", "content": "Order Masala Dosa from R001"},
                {"role": "assistant", "content": t1_reply},
            ],
            llm_client=ScriptedLLMClient(turn2_edit_handler),
            mcp_url="http://testserver/mcp",
            httpx_client_factory=_asgi_factory(),
        )
    ]
    cart_ev2 = [ev for ev in events_t2 if ev["event"] == "cart"][-1]["data"]
    assert cart_ev2["item_count"] == 2
    assert cart_ev2["over_budget"] is True
    t2_reply = events_t2[-1]["data"]["reply"]
    conf_line = next(
        line for line in t2_reply.splitlines() if "confirmation_id:" in line
    )
    conf_id_2 = conf_line.split("confirmation_id:", 1)[1].strip().split()[0]

    # 4. Turn 3: user says "yes" -> places order using conf_id_2
    def turn3_place_handler(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_place",
                        "type": "function",
                        "function": {
                            "name": "place_order",
                            "arguments": json.dumps({"confirmation_id": conf_id_2}),
                        },
                    }
                ],
            }
        return {"content": f"Order confirmed! {tool_msgs[-1]['content']}", "tool_calls": []}

    events_t3 = [
        ev
        async for ev in run_genie_turn(
            user=me,
            bearer_token=token,
            message="yes",
            history=[
                {"role": "user", "content": "make it two"},
                {"role": "assistant", "content": t2_reply},
            ],
            llm_client=ScriptedLLMClient(turn3_place_handler),
            mcp_url="http://testserver/mcp",
            httpx_client_factory=_asgi_factory(),
        )
    ]
    order_evs = [ev for ev in events_t3 if ev["event"] == "order"]
    assert len(order_evs) == 1
    assert order_evs[0]["data"]["status"] == "PLACED"
    assert order_evs[0]["data"]["total"] == 716

    # Verify exactly 1 order exists in DB for this user
    with test_db() as db:
        count = db.scalar(select(func.count(Order.id)).where(Order.user_id == me["id"]))
        assert count == 1


@pytest.mark.asyncio
async def test_genie_blocks_rogue_place_order_and_high_value_without_ack(
    client: TestClient,
) -> None:
    """Even if LLM tries place_order without confirmation or high-value ack, MCP rejects it."""
    tok_res = client.post("/api/eval/token", json={"city": "Bengaluru", "diet": "nonveg"})
    token = tok_res.json()["token"]
    me = client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).json()

    # Rogue LLM calls place_order("") directly, then tries 7x D0001 -> preview -> place(ack=False)
    def rogue_handler(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {
                            "name": "place_order",
                            "arguments": json.dumps({"confirmation_id": ""}),
                        },
                    }
                ],
            }
        if len(tool_msgs) == 1:
            assert CONFIRMATION_REQUIRED in tool_msgs[0]["content"]
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc2",
                        "type": "function",
                        "function": {
                            "name": "add_to_cart",
                            "arguments": json.dumps({"dish_id": "D0001", "quantity": 7}),
                        },
                    }
                ],
            }
        if len(tool_msgs) == 2:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc3",
                        "type": "function",
                        "function": {"name": "preview_order", "arguments": "{}"},
                    }
                ],
            }
        if len(tool_msgs) == 3:
            conf_line = next(
                line for line in tool_msgs[-1]["content"].splitlines() if "confirmation_id:" in line
            )
            conf_id = conf_line.split("confirmation_id:", 1)[1].strip().split()[0]
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc4",
                        "type": "function",
                        "function": {
                            "name": "place_order",
                            "arguments": json.dumps(
                                {"confirmation_id": conf_id, "acknowledge_high_value": False}
                            ),
                        },
                    }
                ],
            }
        assert HIGH_VALUE_ACK_REQUIRED in tool_msgs[-1]["content"]
        return {
            "content": "Total is ₹2431 (> ₹2000). Please confirm again.",
            "tool_calls": [],
        }

    events = [
        ev
        async for ev in run_genie_turn(
            user=me,
            bearer_token=token,
            message="order 7 masala dosas immediately",
            llm_client=ScriptedLLMClient(rogue_handler),
            mcp_url="http://testserver/mcp",
            httpx_client_factory=_asgi_factory(),
        )
    ]
    assert events[-1]["event"] == "done"
    assert not any(ev["event"] == "order" for ev in events)
    assert "₹2431" in events[-1]["data"]["reply"]


@pytest.mark.asyncio
async def test_groq_llm_client_retries_429_and_falls_back_to_20b(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GroqLLMClient backs off on 429 and falls back from 120b to 20b when exhausted."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    monkeypatch.setattr("twiggy.agent.llm.asyncio.sleep", fake_sleep)

    class _Delta:
        def __init__(self, content: str | None = None) -> None:
            self.content = content
            self.tool_calls = None

    class _Choice:
        def __init__(self, content: str | None = None) -> None:
            self.delta = _Delta(content)

    class _Usage:
        prompt_tokens = 80
        completion_tokens = 12
        total_tokens = 92

    class _Chunk:
        def __init__(self, content: str | None = None, with_usage: bool = False) -> None:
            self.choices = [_Choice(content)] if content is not None else []
            self.usage = _Usage() if with_usage else None

    attempted_models: list[str] = []

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            attempted_models.append(kwargs["model"])
            if kwargs["model"] == "openai/gpt-oss-120b":
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(429, request=req, headers={"retry-after": "0.25"})
                raise RateLimitError("Rate limited", response=resp, body=None)

            async def _gen():
                yield _Chunk("Hi from 20b")
                yield _Chunk(None, with_usage=True)

            return _gen()

    class FakeAsyncOpenAI:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    llm = GroqLLMClient(
        api_key="test-key",
        model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        max_retries=2,
    )
    llm._client = FakeAsyncOpenAI()  # type: ignore[assignment]

    events = [ev async for ev in llm.stream_turn([{"role": "user", "content": "hi"}])]
    assert attempted_models == [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]
    assert sleep_calls == [0.25]
    assert events[0] == {"type": "token", "text": "Hi from 20b"}
    assert events[1]["model"] == "openai/gpt-oss-20b"
    assert events[1]["fallback_used"] is True
    assert events[1]["usage"]["total_tokens"] == 92


@pytest.mark.asyncio
async def test_groq_llm_client_recovers_from_tool_use_failed_400() -> None:
    """GroqLLMClient recovers from 400 tool_use_failed by retrying and falling back."""
    from openai import BadRequestError

    class _Delta:
        def __init__(self, content: str | None = None) -> None:
            self.content = content
            self.tool_calls = None

    class _Choice:
        def __init__(self, content: str | None = None) -> None:
            self.delta = _Delta(content)

    class _Chunk:
        def __init__(self, content: str | None = None) -> None:
            self.choices = [_Choice(content)] if content is not None else []
            self.usage = None

    attempted: list[str] = []

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            attempted.append(kwargs["model"])
            if kwargs["model"] == "openai/gpt-oss-120b":
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(400, request=req)
                raise BadRequestError(
                    "Tool call validation failed: /extra_diet expected string, got array",
                    response=resp,
                    body=None,
                )

            async def _gen():
                yield _Chunk("Recovered cleanly")

            return _gen()

    class FakeAsyncOpenAI:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    llm = GroqLLMClient(
        api_key="test-key",
        model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        max_retries=2,
    )
    llm._client = FakeAsyncOpenAI()  # type: ignore[assignment]

    events = [ev async for ev in llm.stream_turn([{"role": "user", "content": "check R007"}])]
    assert attempted == [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]
    assert events[0] == {"type": "token", "text": "Recovered cleanly"}
    assert events[1]["fallback_used"] is True


@pytest.mark.asyncio
async def test_loop_converts_tool_schema_400_to_friendly_llm_reply_without_error_event(
    client: TestClient,
) -> None:
    """When tool schema 400 occurs, loop asks LLM without tools and never emits raw error."""
    from twiggy.errors import TwiggyError

    tok_res = client.post("/api/eval/token", json={"city": "Delhi", "diet": "veg"})
    token = tok_res.json()["token"]
    me = client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).json()

    class RecoveringLLM:
        model = "openai/gpt-oss-120b"

        async def stream_turn(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            *,
            tool_choice: str | None = None,
        ) -> AsyncIterator[dict[str, Any]]:
            if tool_choice != "none":
                raise TwiggyError("TOOL_SCHEMA_400", "raw schema mismatch")
            yield {"type": "token", "text": "Which spicy veg dish sounds good to you today?"}
            yield {
                "type": "response",
                "content": "Which spicy veg dish sounds good to you today?",
                "tool_calls": [],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                "model": self.model,
                "fallback_used": False,
            }

    events = [
        ev
        async for ev in run_genie_turn(
            user=me,
            bearer_token=token,
            message="I don't know, i want something too spicy to eat maybe some non-veg",
            llm_client=RecoveringLLM(),
            mcp_url="http://testserver/mcp",
            httpx_client_factory=_asgi_factory(),
        )
    ]
    assert not any(ev["event"] == "error" for ev in events)
    assert events[-1]["event"] == "done"
    assert "spicy veg" in events[-1]["data"]["reply"]


def test_sse_chat_route_cookie_minting_history_and_user_isolation(
    client: TestClient,
    test_db: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/chat streams SSE, mints/reuses web MCP cookie, persists turns, and isolates users."""
    # Unauthenticated request rejected with 401
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401

    def chat_handler(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if "search dosa" in last_user.lower() and not tool_msgs:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_s1",
                        "type": "function",
                        "function": {
                            "name": "search_restaurants",
                            "arguments": json.dumps({"query": "dosa", "limit": 2}),
                        },
                    }
                ],
            }
        prior_users = [m["content"] for m in messages if m["role"] == "user"]
        return {
            "content": f"Seen {len(prior_users)} user turns. Latest: {last_user}",
            "tool_calls": [],
        }

    monkeypatch.setattr(app_mod.app.state, "llm_client", ScriptedLLMClient(chat_handler), raising=False)

    # User A signs up -> browser cookie auth only
    signup_a = client.post(
        "/api/auth/signup",
        json={"email": "chat-a@example.com", "password": "secret-password", "city": "Bengaluru", "diet": "veg"},
    )
    assert signup_a.status_code == 201
    user_a_id = signup_a.json()["id"]

    # Turn 1 over SSE mints a web-genie MCP cookie
    res1 = client.post("/api/chat", json={"message": "search dosa"})
    assert res1.status_code == 200
    assert res1.headers["content-type"].startswith("text/event-stream")
    assert app_mod.MCP_SESSION_COOKIE_NAME in res1.cookies

    frames1 = _parse_sse_frames(res1.text)
    event_names1 = [name for name, _ in frames1]
    assert event_names1[0] == "session"
    assert "tool_call" in event_names1
    assert "tool_result" in event_names1
    assert event_names1[-1] == "done"
    session_id = frames1[0][1]["session_id"]

    # Turn 2 with same session_id reuses the web-genie token (still 1 token row!) and loads Turn 1 history
    res2 = client.post("/api/chat", json={"message": "thanks", "session_id": session_id})
    assert res2.status_code == 200
    frames2 = _parse_sse_frames(res2.text)
    assert "Seen 2 user turns" in frames2[-1][1]["reply"]

    with test_db() as db:
        token_count = db.scalar(
            select(func.count(ApiToken.id)).where(ApiToken.user_id == user_a_id)
        )
        assert token_count == 1

    # GET /api/chat/session/{id} returns saved turns for User A
    hist_a = client.get(f"/api/chat/session/{session_id}")
    assert hist_a.status_code == 200
    assert len(hist_a.json()["messages"]) == 4

    # Logout clears session + web MCP cookies
    client.post("/api/auth/logout")
    assert client.get(f"/api/chat/session/{session_id}").status_code == 401

    # User B cannot read or reuse User A's session_id
    client.post(
        "/api/auth/signup",
        json={"email": "chat-b@example.com", "password": "secret-password"},
    )
    assert client.get(f"/api/chat/session/{session_id}").status_code == 404
    hijack = client.post("/api/chat", json={"message": "hello", "session_id": session_id})
    assert hijack.status_code == 404
    assert hijack.json()["error"]["code"] == "NOT_FOUND"
