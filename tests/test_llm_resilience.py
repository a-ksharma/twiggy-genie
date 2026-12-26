"""Offline tests for LLM provider failover, DB cooldowns, degraded mode, and zero-LLM UI chips.

How this works / why:
- Simulates Groq/OpenRouter `429` (short and daily `x-should-retry: false`), `5xx`,
  and malformed streamed tool calls using fake OpenAI SDK clients (zero network calls).
- Verifies shared cooldown persistence in `llm_cooldowns`, automatic fallback to
  degraded no-LLM mode over `/mcp`, `/api/llm/status` secrecy/accuracy, and
  zero-LLM UI chip enforcement (`/api/ui/mcp-action`) with all guardrails intact.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import httpx
import httpx2
from openai import APIStatusError, RateLimitError
import pytest

import app as app_mod
import twiggy.db as db_mod
from twiggy.agent.llm import (
    _TABLE_READY_ENGINES,
    GroqLLMClient,
    LLMProviderConfig,
    get_active_cooldowns,
    resolve_llm_providers,
    set_provider_cooldown,
)
from twiggy.agent.loop import run_genie_turn
from twiggy.models import Cart, CartItem, Confirmation, Order
from twiggy.policy.confirmation import compute_cart_hash


def _make_rate_limit_error(
    message: str = "Rate limit exceeded",
    *,
    headers: dict[str, str] | None = None,
    status_code: int = 429,
) -> RateLimitError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status_code, headers=headers or {}, request=req)
    return RateLimitError(message, response=resp, body={"error": {"message": message}})


def _make_status_error(status_code: int, message: str = "Upstream error") -> APIStatusError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status_code, request=req)
    return APIStatusError(message, response=resp, body={"error": {"message": message}})


def _chunk(
    *,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    usage: tuple[int, int, int] | None = None,
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    usage_obj = (
        SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=usage[2])
        if usage
        else None
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta)] if (content is not None or tool_calls) else [],
        usage=usage_obj,
    )


def _tool_delta(idx: int, tc_id: str, name: str, args_json: str) -> Any:
    return SimpleNamespace(
        index=idx,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=args_json),
    )


async def _async_iter(items: list[Any]):
    for item in items:
        yield item


class RoutingFakeOpenAI:
    """Fake AsyncOpenAI returning queued outcomes per `(base_url, model)` or provider."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    async def _create(self, **kwargs: Any):
        self.calls.append(kwargs)
        result = self._handler(kwargs)
        if isinstance(result, Exception):
            raise result
        return _async_iter(result)


class ExplodingLLMClient:
    """LLM double that fails tests immediately if any LLM call is attempted."""

    async def stream_turn(self, *_args: Any, **_kwargs: Any):
        raise AssertionError("Zero-LLM path attempted an LLM call!")
        yield  # pragma: no cover


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _test_providers() -> list[LLMProviderConfig]:
    return [
        LLMProviderConfig(
            name="GROQ",
            api_key="test-key-1",
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-120b",
            is_fallback=False,
        ),
        LLMProviderConfig(
            name="GROQ_2",
            api_key="test-key-2",
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-120b",
            is_fallback=True,
        ),
        LLMProviderConfig(
            name="GROQ_QWEN",
            api_key="test-key-1",
            base_url="https://api.groq.com/openai/v1",
            model="qwen/qwen3.8-27b",
            is_fallback=True,
        ),
    ]


@pytest.mark.asyncio
async def test_provider_chain_429_fails_over_to_next_provider(test_db):
    _TABLE_READY_ENGINES.clear()
    providers = _test_providers()
    attempt_log: list[str] = []

    p1_client = RoutingFakeOpenAI(
        lambda _kw: attempt_log.append("GROQ") or _make_rate_limit_error(
            "Daily limit reached",
            headers={"x-should-retry": "false", "retry-after": "864", "x-ratelimit-remaining-requests": "0"},
        )
    )
    p2_client = RoutingFakeOpenAI(
        lambda _kw: attempt_log.append("GROQ_2")
        or [_chunk(content="Recovered via account 2!", usage=(12, 6, 18))]
    )

    llm = GroqLLMClient(providers=providers, use_db_cooldowns=True, max_retries=2)
    llm._clients_by_provider = {"GROQ": p1_client, "GROQ_2": p2_client}

    events = [ev async for ev in llm.stream_turn([{"role": "user", "content": "hi"}])]
    final = next(e for e in events if e["type"] == "response")

    assert attempt_log == ["GROQ", "GROQ_2"]
    assert final["provider"] == "GROQ_2"
    assert final["fallback_used"] is True
    assert final["content"] == "Recovered via account 2!"

    # Verify daily-limit 429 persisted shared cooldown in DB and skips GROQ on a brand-new client.
    with db_mod.session_scope() as db:
        active = get_active_cooldowns(db)
        assert "GROQ" in active
        assert active["GROQ"].model == "openai/gpt-oss-120b"

    attempt_log.clear()
    llm2 = GroqLLMClient(providers=providers, use_db_cooldowns=True, max_retries=2)
    llm2._clients_by_provider = {"GROQ": p1_client, "GROQ_2": p2_client}
    events2 = [ev async for ev in llm2.stream_turn([{"role": "user", "content": "hi again"}])]
    final2 = next(e for e in events2 if e["type"] == "response")

    assert attempt_log == ["GROQ_2"]
    assert final2["provider"] == "GROQ_2"


@pytest.mark.asyncio
async def test_short_429_retries_once_then_fails_over(test_db):
    _TABLE_READY_ENGINES.clear()
    providers = _test_providers()[:2]
    counts = {"GROQ": 0, "GROQ_2": 0}

    def p1_handler(_kw):
        counts["GROQ"] += 1
        return _make_rate_limit_error("Short TPM burst", headers={"retry-after": "0.25"})

    def p2_handler(_kw):
        counts["GROQ_2"] += 1
        return [_chunk(content="Answered by GROQ_2", usage=(10, 4, 14))]

    llm = GroqLLMClient(providers=providers, use_db_cooldowns=True, max_retries=2)
    llm._clients_by_provider = {
        "GROQ": RoutingFakeOpenAI(p1_handler),
        "GROQ_2": RoutingFakeOpenAI(p2_handler),
    }

    events = [ev async for ev in llm.stream_turn([{"role": "user", "content": "hi"}])]
    final = next(e for e in events if e["type"] == "response")

    assert counts["GROQ"] == 2  # Retried once on short 429 before moving on
    assert counts["GROQ_2"] == 1
    assert final["provider"] == "GROQ_2"

    # Short 429 must NOT persist a daily cooldown row in llm_cooldowns.
    with db_mod.session_scope() as db:
        assert "GROQ" not in get_active_cooldowns(db)


@pytest.mark.asyncio
async def test_malformed_tool_call_fails_over_to_next_provider(test_db):
    _TABLE_READY_ENGINES.clear()
    providers = _test_providers()[:2]
    tools = [{"type": "function", "function": {"name": "search_restaurants", "parameters": {"type": "object"}}}]

    p1 = RoutingFakeOpenAI(
        lambda _kw: [
            _chunk(
                tool_calls=[_tool_delta(0, "bad_1", "search_restaurants", "{broken json")]
            )
        ]
    )
    p2 = RoutingFakeOpenAI(
        lambda _kw: [
            _chunk(
                tool_calls=[_tool_delta(0, "ok_1", "search_restaurants", '{"query": "biryani"}')],
                usage=(15, 8, 23),
            )
        ]
    )

    llm = GroqLLMClient(providers=providers, use_db_cooldowns=True, max_retries=2)
    llm._clients_by_provider = {"GROQ": p1, "GROQ_2": p2}

    events = [ev async for ev in llm.stream_turn([{"role": "user", "content": "biryani"}], tools)]
    final = next(e for e in events if e["type"] == "response")

    assert final["provider"] == "GROQ_2"
    assert len(final["tool_calls"]) == 1
    assert final["tool_calls"][0]["function"]["name"] == "search_restaurants"


def test_all_providers_fail_activates_degraded_no_llm_mode_via_mcp(test_db, monkeypatch):
    _TABLE_READY_ENGINES.clear()
    providers = _test_providers()[:2]

    failing_1 = RoutingFakeOpenAI(
        lambda _kw: _make_rate_limit_error(
            "Daily RPD limit",
            headers={"x-should-retry": "false", "retry-after": "900"},
        )
    )
    failing_2 = RoutingFakeOpenAI(lambda _kw: _make_status_error(503, "Upstream overloaded"))

    llm = GroqLLMClient(providers=providers, use_db_cooldowns=True, max_retries=1)
    llm._clients_by_provider = {"GROQ": failing_1, "GROQ_2": failing_2}
    monkeypatch.setattr(app_mod.app.state, "llm_client", llm, raising=False)

    with TestClient(app_mod.app) as client:
        tok_resp = client.post(
            "/api/eval/token",
            json={"city": "Bengaluru", "diet": "veg", "allergens": ["peanuts"], "budget": 450},
        )
        assert tok_resp.status_code == 200
        headers = {"Authorization": f"Bearer {tok_resp.json()['token']}"}

        resp = client.post(
            "/api/chat",
            headers=headers,
            json={"message": "Order something spicy under ₹350"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        degraded_ev = next((data for name, data in events if name == "degraded"), None)
        assert degraded_ev is not None
        assert degraded_ev["banner"] == "AI is temporarily rate-limited; basic mode active"
        assert degraded_ev["retry_message"]
        assert len(degraded_ev["restaurants"]) >= 1

        done_ev = next(data for name, data in events if name == "done")
        assert done_ev["degraded"] is True
        assert "AI is temporarily rate-limited; basic mode active" in done_ev["reply"]
        assert any(
            name == "tool_call" and data["name"] == "search_restaurants"
            for name, data in events
        )

        # Confirm degraded mode NEVER places orders automatically without preview/confirm.
        resp2 = client.post(
            "/api/chat",
            headers=headers,
            json={"message": "yes place my order", "session_id": done_ev["session_id"]},
        )
        assert resp2.status_code == 200
        events2 = _parse_sse(resp2.text)
        done2 = next(data for name, data in events2 if name == "done")
        assert done2["degraded"] is True
        assert "never placed automatically" in done2["reply"].lower()
        assert done2["order"] is None

    with db_mod.session_scope() as db:
        assert db.query(Order).count() == 0


def test_ui_chips_bypass_llm_and_enforce_preview_and_guardrails(test_db, monkeypatch):
    _TABLE_READY_ENGINES.clear()
    monkeypatch.setattr(app_mod.app.state, "llm_client", ExplodingLLMClient(), raising=False)
    monkeypatch.setattr(GroqLLMClient, "stream_turn", ExplodingLLMClient().stream_turn)

    with TestClient(app_mod.app) as client:
        signup = client.post(
            "/api/auth/signup",
            json={
                "email": "chips@example.com",
                "password": "password123",
                "city": "Bengaluru",
                "diet": "veg",
                "allergens": ["peanuts"],
                "budget": 10000,
            },
        )
        assert signup.status_code == 201
        user_id = signup.json()["id"]

        # 1. View cart chip works with ZERO LLM calls
        vc = client.post("/api/ui/mcp-action", json={"action": "view_cart"})
        assert vc.status_code == 200
        assert vc.json()["ok"] is True
        assert vc.json()["tool_calls"][0]["name"] == "view_cart"
        sess_id = vc.json()["session_id"]

        # 2. Track order chip works with ZERO LLM calls
        tr = client.post("/api/ui/mcp-action", json={"action": "track_order", "session_id": sess_id})
        assert tr.status_code == 200
        assert tr.json()["tool_calls"][0]["name"] == "track_order"

        # 3. "Yes, place order" before a preview refuses cleanly with 0 orders placed
        premature = client.post("/api/ui/mcp-action", json={"action": "place_order", "session_id": sess_id})
        assert premature.status_code == 200
        assert premature.json()["ok"] is False
        assert "preview" in premature.json()["reply"].lower()

        # 4. Find an open veg peanut-free dish + a peanut-containing dish from DB
        menu_res = client.get("/api/restaurants?city=Bengaluru")
        assert menu_res.status_code == 200
        open_rest = next(r for r in menu_res.json()["restaurants"] if r["is_open"])
        menu_detail = client.get(f"/api/restaurants/{open_rest['id']}/menu").json()
        safe_dish = next(d for d in menu_detail["dishes"] if d["eligible"])

        # Allergen dish test: try D0002 or scan all menus for peanut allergen dish
        peanut_dish_id = None
        for r in menu_res.json()["restaurants"]:
            if not r["is_open"]:
                continue
            md = client.get(f"/api/restaurants/{r['id']}/menu").json()
            bad = next(
                (d for d in md["dishes"] if not d["eligible"] and "peanut" in (d.get("reason") or "").lower()),
                None,
            )
            if bad:
                peanut_dish_id = bad["id"]
                break
        if peanut_dish_id:
            blocked = client.post(
                "/api/ui/mcp-action",
                json={"action": "add_and_preview", "dish_id": peanut_dish_id, "quantity": 1, "session_id": sess_id},
            )
            assert blocked.status_code == 200
            assert blocked.json()["ok"] is False
            assert "allergen" in blocked.json()["reply"].lower() or "peanut" in blocked.json()["reply"].lower()

        # 5. Add & preview safe dish -> returns confirmation_id and appends preview assistant message
        add_prev = client.post(
            "/api/ui/mcp-action",
            json={"action": "add_and_preview", "dish_id": safe_dish["id"], "quantity": 1, "session_id": sess_id},
        )
        assert add_prev.status_code == 200
        assert add_prev.json()["ok"] is True
        conf_id = add_prev.json()["preview"]["confirmation_id"]
        assert conf_id in add_prev.json()["reply"]

        # 6. Clicking "View cart" updates latest message, so "Yes, place order" MUST refuse until re-previewed
        client.post("/api/ui/mcp-action", json={"action": "view_cart", "session_id": sess_id})
        stale_click = client.post("/api/ui/mcp-action", json={"action": "place_order", "session_id": sess_id})
        assert stale_click.status_code == 200
        assert stale_click.json()["ok"] is False
        assert "preview" in stale_click.json()["reply"].lower()

        # 7. Re-preview via add_and_preview, then "Yes, place order" places order via MCP (0 LLM calls)
        client.post(
            "/api/ui/mcp-action",
            json={"action": "add_and_preview", "dish_id": safe_dish["id"], "quantity": 1, "session_id": sess_id},
        )
        placed = client.post("/api/ui/mcp-action", json={"action": "place_order", "session_id": sess_id})
        assert placed.status_code == 200
        assert placed.json()["ok"] is True
        assert placed.json()["order"]["status"] == "PLACED"

        with db_mod.session_scope() as db:
            assert db.query(Order).filter(Order.user_id == user_id).count() == 1


def test_ui_high_value_chip_requires_explicit_user_warning(test_db, monkeypatch):
    _TABLE_READY_ENGINES.clear()
    monkeypatch.setattr(app_mod.app.state, "llm_client", ExplodingLLMClient(), raising=False)
    monkeypatch.setattr(GroqLLMClient, "stream_turn", ExplodingLLMClient().stream_turn)

    with TestClient(app_mod.app) as client:
        signup = client.post(
            "/api/auth/signup",
            json={
                "email": "hvchips@example.com",
                "password": "password123",
                "city": "Bengaluru",
                "diet": "nonveg",
                "allergens": [],
                "budget": 50000,
            },
        )
        assert signup.status_code == 201
        user_id = signup.json()["id"]

        # Find an eligible dish costing >= 220 so qty=10 crosses the ₹2,000 threshold
        menu_res = client.get("/api/restaurants?city=Bengaluru").json()
        hv_dish = None
        for r in menu_res["restaurants"]:
            if not r["is_open"]:
                continue
            md = client.get(f"/api/restaurants/{r['id']}/menu").json()
            hv_dish = next((d for d in md["dishes"] if d["eligible"] and d["price"] >= 220), None)
            if hv_dish:
                break
        assert hv_dish is not None

        # Add 10x and preview directly via service/API first, then simulate an assistant
        # preview message that FORGOT to warn the user about >₹2,000.
        add_res = client.post("/api/cart/items", json={"dish_id": hv_dish["id"], "quantity": 10})
        assert add_res.status_code == 200
        prev_res = client.post("/api/orders/preview", json={}).json()
        assert prev_res["requires_high_value_ack"] is True
        conf_id = prev_res["confirmation_id"]

        from twiggy.services.chat import append_chat_turn, get_or_create_chat_session

        with db_mod.session_scope() as db:
            sess = get_or_create_chat_session(db, user_id, None)
            sess_id = sess.id
            append_chat_turn(
                db,
                session_id=sess_id,
                user_id=user_id,
                user_message="preview my order",
                assistant_message=f"Here is your order preview total ₹{prev_res['total']}. Ref: {conf_id}",
            )

        # Clicking "Yes, place order" when the preview did NOT ask/warn about >₹2,000
        # must NOT silently set acknowledge_high_value=True; instead it asks the user first.
        first_click = client.post(
            "/api/ui/mcp-action",
            json={"action": "place_order", "session_id": sess_id},
        )
        assert first_click.status_code == 200
        assert first_click.json()["ok"] is False
        assert first_click.json()["requires_high_value_ack"] is True
        assert "2,000" in first_click.json()["reply"] or "2000" in first_click.json()["reply"]

        # Clicking confirm after the explicit >₹2,000 warning places the order via MCP.
        second_click = client.post(
            "/api/ui/mcp-action",
            json={"action": "place_order", "session_id": sess_id, "acknowledge_high_value": True},
        )
        assert second_click.status_code == 200
        assert second_click.json()["ok"] is True
        assert second_click.json()["order"]["status"] == "PLACED"


def test_llm_status_endpoint_and_provider_resolution(test_db, monkeypatch):
    _TABLE_READY_ENGINES.clear()
    monkeypatch.setenv("LLM_PROVIDERS", "GROQ,GROQ_2,GROQ_QWEN,OPENROUTER")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret_11111")
    monkeypatch.delenv("GROQ_2_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-super-secret-99999")

    # Verify resolution includes OPENROUTER strictly last and respects optional GROQ_2 skip
    configured = resolve_llm_providers(include_unconfigured=False)
    names = [p.name for p in configured]
    assert names == ["GROQ", "GROQ_QWEN", "OPENROUTER"]
    assert names[-1] == "OPENROUTER"

    with db_mod.session_scope() as db:
        set_provider_cooldown(
            db,
            provider_name="GROQ",
            model="openai/gpt-oss-120b",
            cooldown_until=datetime.now(timezone.utc) + timedelta(minutes=15),
            reason="rate_limit_daily",
        )

    with TestClient(app_mod.app) as client:
        resp = client.get("/api/llm/status")
        assert resp.status_code == 200
        raw_body = resp.text
        assert "gsk_super_secret" not in raw_body
        assert "sk-or-super-secret" not in raw_body

        data = resp.json()
        by_name = {p["name"]: p for p in data["providers"]}
        assert by_name["GROQ"]["status"] == "cooling_down"
        assert by_name["GROQ_2"]["status"] == "unconfigured"
        assert by_name["GROQ_QWEN"]["status"] == "available"
        assert by_name["OPENROUTER"]["status"] == "available"
        assert data["degraded_mode"] is False
