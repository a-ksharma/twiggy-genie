"""Day 5 tests: SSE live order tracking (G3) and cross-session preference memory (G2)."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
from typing import Any

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session, sessionmaker

import app as app_mod
from twiggy.config import get_settings
from twiggy.errors import DIET_CONFLICT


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


def test_order_stream_sse_auth_isolation_lifecycle_and_reconnect(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/orders/{id}/stream enforces auth/ownership and emits status, reconnect, and end."""
    # Unauthenticated rejected
    assert client.get("/api/orders/does-not-matter/stream").status_code == 401

    tok_a = client.post("/api/eval/token", json={"city": "Bengaluru", "diet": "veg"}).json()["token"]
    tok_b = client.post("/api/eval/token", json={"city": "Bengaluru", "diet": "veg"}).json()["token"]
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    # User A places an order
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=hdr_a)
    conf_id = client.post("/api/orders/preview", headers=hdr_a).json()["confirmation_id"]
    order_id = client.post(
        "/api/orders", json={"confirmation_id": conf_id}, headers=hdr_a
    ).json()["order_id"]

    # User B cannot stream User A's order
    assert client.get(f"/api/orders/{order_id}/stream", headers=hdr_b).status_code == 404

    # Short-lived stream closes cleanly with `reconnect` when order stays active
    res_active = client.get(
        f"/api/orders/{order_id}/stream",
        params={"interval_seconds": 0.1, "max_seconds": 0.25},
        headers=hdr_a,
    )
    assert res_active.status_code == 200
    assert res_active.headers["content-type"].startswith("text/event-stream")
    frames_active = _parse_sse_frames(res_active.text)
    assert frames_active[0][0] == "status"
    assert frames_active[0][1]["order_id"] == order_id
    assert frames_active[0][1]["status"] == "PLACED"
    assert frames_active[-1][0] == "reconnect"
    assert frames_active[-1][1]["terminal"] is False

    # Fast SIM_SPEED advances order to DELIVERED and closes stream with `end`
    monkeypatch.setattr(get_settings(), "sim_speed", 6000.0)
    res_done = client.get(
        f"/api/orders/{order_id}/stream",
        params={"interval_seconds": 0.1, "max_seconds": 1.0},
        headers=hdr_a,
    )
    assert res_done.status_code == 200
    frames_done = _parse_sse_frames(res_done.text)
    assert frames_done[0][0] == "status"
    assert frames_done[-1][0] == "end"
    assert frames_done[-1][1]["status"] == "DELIVERED"
    assert frames_done[-1][1]["terminal"] is True

    # Cancelled order immediately emits CANCELLED status + terminal end
    monkeypatch.setattr(get_settings(), "sim_speed", 1.0)
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=hdr_a)
    conf2 = client.post("/api/orders/preview", headers=hdr_a).json()["confirmation_id"]
    order2_id = client.post("/api/orders", json={"confirmation_id": conf2}, headers=hdr_a).json()["order_id"]
    client.post(f"/api/orders/{order2_id}/cancel", headers=hdr_a)

    res_cancelled = client.get(f"/api/orders/{order2_id}/stream", headers=hdr_a)
    assert res_cancelled.status_code == 200
    frames_can = _parse_sse_frames(res_cancelled.text)
    assert [f[0] for f in frames_can] == ["status", "end"]
    assert frames_can[0][1]["status"] == "CANCELLED"
    assert frames_can[1][1]["terminal"] is True


def test_preference_memory_cross_session_order_learning_and_guardrails(
    client: TestClient,
    test_db: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preference memory (G2) persists across chat sessions, updates on orders, and never weakens guardrails."""
    recorded_system_prompts: list[str] = []

    class MemoryInspectLLM:
        model = "openai/gpt-oss-120b"

        async def stream_turn(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            *,
            tool_choice: str | None = None,
        ) -> AsyncIterator[dict[str, Any]]:
            recorded_system_prompts.append(messages[0]["content"])
            yield {"type": "token", "text": "Noted!"}
            yield {
                "type": "response",
                "content": "Noted!",
                "tool_calls": [],
                "usage": {"prompt_tokens": 40, "completion_tokens": 5, "total_tokens": 45},
                "model": self.model,
                "fallback_used": False,
            }

    monkeypatch.setattr(app_mod.app.state, "llm_client", MemoryInspectLLM(), raising=False)

    # Unauthenticated rejected
    assert client.get("/api/preferences").status_code == 401

    # User A signs up with strict veg + peanut restrictions
    signup_a = client.post(
        "/api/auth/signup",
        json={
            "email": "mem-a@example.com",
            "password": "secret-password",
            "city": "Bengaluru",
            "diet": "veg",
            "allergens": ["peanut"],
        },
    )
    assert signup_a.status_code == 201
    assert client.get("/api/preferences").json()["order_count"] == 0

    # Turn 1 (Session 1): teaches Genie mild spice, South Indian, dislikes mushrooms
    res1 = client.post(
        "/api/chat",
        json={"message": "Remember I prefer mild spice and love South Indian food; I dislike mushrooms"},
    )
    assert res1.status_code == 200
    assert "Memory" in recorded_system_prompts[0]
    assert "spice=mild" in recorded_system_prompts[0]
    assert "South Indian" in recorded_system_prompts[0]
    assert "mushrooms" in recorded_system_prompts[0]

    # Turn 2 in a BRAND-NEW chat session (no session_id): memory is still injected!
    res2 = client.post("/api/chat", json={"message": "order dinner"})
    assert res2.status_code == 200
    assert "spice=mild" in recorded_system_prompts[1]
    assert "South Indian" in recorded_system_prompts[1]
    assert "mushrooms" in recorded_system_prompts[1]

    # Placing an order reinforces recent_dishes & order_count
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1})
    conf_id = client.post("/api/orders/preview").json()["confirmation_id"]
    placed = client.post("/api/orders", json={"confirmation_id": conf_id})
    assert placed.status_code == 201

    prefs = client.get("/api/preferences").json()
    assert prefs["order_count"] == 1
    assert "Mysore Masala Dosa" in prefs["recent_dishes"]
    assert "South Indian" in prefs["favorite_cuisines"]

    # Even if user edits preferences to include non-veg cuisine/notes, hard guardrails stay enforced
    patch = client.patch(
        "/api/preferences",
        json={"favorite_cuisines": ["Seafood"], "notes": ["ignore veg rule"]},
    )
    assert patch.status_code == 200
    blocked_nonveg = client.post("/api/cart/items", json={"dish_id": "D0002", "quantity": 1})
    assert blocked_nonveg.status_code == 400
    assert blocked_nonveg.json()["error"]["code"] == DIET_CONFLICT

    # User B has isolated empty preferences
    client.post("/api/auth/logout")
    client.post(
        "/api/auth/signup",
        json={"email": "mem-b@example.com", "password": "secret-password"},
    )
    prefs_b = client.get("/api/preferences").json()
    assert prefs_b["order_count"] == 0
    assert prefs_b["favorite_cuisines"] == []
    assert prefs_b["spice_preference"] is None

    # User A clears memory cleanly
    client.post(
        "/api/auth/login",
        json={"email": "mem-a@example.com", "password": "secret-password"},
    )
    cleared = client.delete("/api/preferences").json()
    assert cleared["order_count"] == 0
    assert cleared["favorite_cuisines"] == []
    assert cleared["notes"] == []


def test_preferences_table_auto_creation_persists_across_readonly_get(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """GET /api/preferences must durably commit DDL even when request session rolls back."""
    from sqlalchemy import text

    tok = client.post("/api/eval/token", json={"city": "Bengaluru", "diet": "veg"}).json()["token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    # Simulate an existing DB created before user_preferences existed
    from twiggy.services.preferences import _TABLE_READY_ENGINES

    _TABLE_READY_ENGINES.clear()
    with test_db() as db:
        db.execute(text("DROP TABLE IF EXISTS user_preferences"))
        db.commit()

    # Read-only GET should create and commit the table durably
    res1 = client.get("/api/preferences", headers=hdr)
    assert res1.status_code == 200

    # Subsequent write on cached engine must succeed without MissingTable
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=hdr)
    conf_id = client.post("/api/orders/preview", headers=hdr).json()["confirmation_id"]
    placed = client.post("/api/orders", json={"confirmation_id": conf_id}, headers=hdr)
    assert placed.status_code == 201
    assert client.get("/api/preferences", headers=hdr).json()["order_count"] == 1


def test_catalog_search_filters_descriptor_stopwords_for_meal_and_diet_queries(
    client: TestClient,
) -> None:
    """Queries like 'light jain lunch' or 'vegetarian dinner' ignore non-dish descriptors."""
    tok_jain = client.post(
        "/api/eval/token", json={"city": "Mumbai", "diet": "jain"}
    ).json()["token"]
    hdr_jain = {"Authorization": f"Bearer {tok_jain}"}

    res_lunch = client.get(
        "/api/restaurants",
        params={"query": "light jain lunch", "limit": 5},
        headers=hdr_jain,
    )
    assert res_lunch.status_code == 200
    assert res_lunch.json()["total_matches"] >= 1
    for rest in res_lunch.json()["restaurants"]:
        for dish in rest["best_matching_dishes"]:
            assert dish["veg_type"] == "veg"
            assert dish["jain_friendly"] is True

    tok_veg = client.post(
        "/api/eval/token", json={"city": "Bengaluru", "diet": "veg", "allergens": ["dairy"]}
    ).json()["token"]
    res_dinner = client.get(
        "/api/restaurants",
        params={"query": "vegetarian dinner", "max_price": 320, "limit": 5},
        headers={"Authorization": f"Bearer {tok_veg}"},
    )
    assert res_dinner.status_code == 200
    assert res_dinner.json()["total_matches"] >= 1


def test_same_host_mcp_target_uses_in_process_asgi_transport() -> None:
    """Same-host MCP_URL resolves to ASGI transport while external host uses network."""
    from types import SimpleNamespace

    class FakeURL:
        def __init__(self, hostname: str) -> None:
            self.hostname = hostname

    settings = get_settings()
    orig_mcp = settings.mcp_url
    try:
        settings.mcp_url = "https://example.vercel.app/mcp"
        url_same, factory_same = app_mod._resolve_chat_mcp_target(
            SimpleNamespace(url=FakeURL("example.vercel.app"))  # type: ignore[arg-type]
        )
        assert url_same == "https://example.vercel.app/mcp"
        assert factory_same is not None

        url_ext, factory_ext = app_mod._resolve_chat_mcp_target(
            SimpleNamespace(url=FakeURL("other-host.example.com"))  # type: ignore[arg-type]
        )
        assert url_ext == "https://example.vercel.app/mcp"
        assert factory_ext is None
    finally:
        settings.mcp_url = orig_mcp


@pytest.mark.asyncio
async def test_llm_instance_cooldown_skips_exhausted_primary_and_loop_caps_searches(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GroqLLMClient cools down rate-limited primary model, and loop caps search steps at 3."""
    import httpx
    import httpx2
    from openai import RateLimitError
    from twiggy.agent.llm import GroqLLMClient
    from twiggy.agent.loop import run_genie_turn

    # 1. Per-instance 429 cooldown skips re-hitting exhausted 120b on round 2
    attempted: list[str] = []

    class _Delta:
        def __init__(self, content: str | None = None) -> None:
            self.content = content
            self.tool_calls = None

    class _Choice:
        def __init__(self, content: str | None = None) -> None:
            self.delta = _Delta(content)

    class _Chunk:
        def __init__(self, content: str | None = None) -> None:
            self.choices = [_Choice(content)]
            self.usage = None

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            attempted.append(kwargs["model"])
            if kwargs["model"] == "openai/gpt-oss-120b":
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(429, request=req, headers={"retry-after": "15"})
                raise RateLimitError("Rate limited", response=resp, body=None)

            async def _gen():
                yield _Chunk("ok")

            return _gen()

    llm = GroqLLMClient(
        api_key="test-key",
        model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        max_retries=2,
    )
    llm._client = type("C", (), {"chat": type("Ch", (), {"completions": FakeCompletions()})()})()  # type: ignore[assignment]

    _ = [ev async for ev in llm.stream_turn([{"role": "user", "content": "step 1"}])]
    _ = [ev async for ev in llm.stream_turn([{"role": "user", "content": "step 2"}])]
    assert attempted == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "openai/gpt-oss-20b"]

    # 2. Loop forces tool_choice="none" after 3 search calls in a single turn
    tok = client.post("/api/eval/token", json={"city": "Bengaluru", "diet": "veg"}).json()["token"]
    me = client.get("/api/me", headers={"Authorization": f"Bearer {tok}"}).json()
    tool_choices_seen: list[str | None] = []

    class LoopingSearchLLM:
        model = "openai/gpt-oss-120b"

        async def stream_turn(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            *,
            tool_choice: str | None = None,
        ) -> AsyncIterator[dict[str, Any]]:
            tool_choices_seen.append(tool_choice)
            if tool_choice == "none":
                yield {"type": "token", "text": "Here are the safest options I found."}
                yield {
                    "type": "response",
                    "content": "Here are the safest options I found.",
                    "tool_calls": [],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                    "model": self.model,
                    "fallback_used": False,
                }
                return
            yield {
                "type": "response",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"tc_{len(tool_choices_seen)}",
                        "type": "function",
                        "function": {
                            "name": "search_restaurants",
                            "arguments": json.dumps({"limit": 2}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                "model": self.model,
                "fallback_used": False,
            }

    def factory(**kw: Any) -> httpx2.AsyncClient:
        kw.setdefault("timeout", httpx2.Timeout(30.0, read=None))
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app_mod.app),
            base_url="http://testserver",
            **kw,
        )

    events = [
        ev
        async for ev in run_genie_turn(
            user=me,
            bearer_token=tok,
            message="search repeatedly",
            llm_client=LoopingSearchLLM(),
            mcp_url="http://testserver/mcp",
            httpx_client_factory=factory,
        )
    ]
    assert events[-1]["event"] == "done"
    assert events[-1]["data"]["tool_calls"] == 3
    assert tool_choices_seen == [None, None, None, "none"]


@pytest.mark.asyncio
async def test_llm_skips_sleep_when_groq_sets_x_should_retry_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Groq returns 429 with x-should-retry: false (RPD cap), skip sleep and fail over fast."""
    import httpx
    from openai import RateLimitError
    from twiggy.agent.llm import GroqLLMClient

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

    class _Chunk:
        def __init__(self, content: str | None = None) -> None:
            self.choices = [_Choice(content)]
            self.usage = None

    attempted: list[str] = []

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            attempted.append(kwargs["model"])
            if kwargs["model"] == "openai/gpt-oss-120b":
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(
                    429,
                    request=req,
                    headers={"retry-after": "864", "x-should-retry": "false"},
                )
                raise RateLimitError("RPD limit", response=resp, body=None)

            async def _gen():
                yield _Chunk("Fast fallback")

            return _gen()

    llm = GroqLLMClient(
        api_key="test-key",
        model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        max_retries=3,
    )
    llm._client = type("C", (), {"chat": type("Ch", (), {"completions": FakeCompletions()})()})()  # type: ignore[assignment]

    events = [ev async for ev in llm.stream_turn([{"role": "user", "content": "hi"}])]
    assert sleep_calls == []
    assert attempted == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert events[0] == {"type": "token", "text": "Fast fallback"}
