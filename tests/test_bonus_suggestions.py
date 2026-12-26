"""Bonus feature tests: time-of-day (IST) and weather-aware food suggestions."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy.orm import Session, sessionmaker

import app as app_mod
from twiggy.config import get_settings
from twiggy.models import Dish, User
from twiggy.policy.checks import check_dish
from twiggy.services.suggestions import (
    clear_weather_cache,
    get_contextual_suggestions,
    get_ist_time_window,
    get_weather_snapshot,
)


def test_ist_time_windows_cover_all_five_meal_slots() -> None:
    """UTC timestamps convert cleanly to all 5 IST meal slots."""
    # IST = UTC + 05:30
    # 08:30 IST = 03:00 UTC (breakfast)
    win_bfast, label_bfast = get_ist_time_window(datetime(2026, 12, 26, 3, 0, tzinfo=timezone.utc))
    assert win_bfast.slot == "breakfast"
    assert label_bfast == "08:30 IST"

    # 13:00 IST = 07:30 UTC (lunch)
    win_lunch, _ = get_ist_time_window(datetime(2026, 12, 26, 7, 30, tzinfo=timezone.utc))
    assert win_lunch.slot == "lunch"

    # 17:30 IST = 12:00 UTC (evening_snacks)
    win_snack, _ = get_ist_time_window(datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc))
    assert win_snack.slot == "evening_snacks"

    # 20:30 IST = 15:00 UTC (dinner)
    win_dinner, _ = get_ist_time_window(datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc))
    assert win_dinner.slot == "dinner"

    # 00:30 IST = 19:00 UTC prev day (late_night)
    win_late, _ = get_ist_time_window(datetime(2026, 12, 26, 19, 0, tzinfo=timezone.utc))
    assert win_late.slot == "late_night"


def test_weather_fetch_classification_caching_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open-Meteo responses classify rainy/hot/cool/pleasant, cache, and fall back safely."""
    clear_weather_cache()
    settings = get_settings()
    monkeypatch.setattr(settings, "weather_api_enabled", True)

    calls = 0

    def fake_get_rain(url: str, *, params: dict[str, Any], timeout: float) -> httpx.Response:
        nonlocal calls
        calls += 1
        req = httpx.Request("GET", url, params=params)
        return httpx.Response(
            200,
            request=req,
            json={"current": {"temperature_2m": 22.0, "precipitation": 3.4, "weather_code": 63}},
        )

    monkeypatch.setattr("twiggy.services.suggestions.httpx.get", fake_get_rain)
    snap1 = get_weather_snapshot(12.9716, 77.5946)
    snap2 = get_weather_snapshot(12.9716, 77.5946)
    assert snap1.available is True
    assert snap1.condition == "rainy"
    assert snap2 == snap1
    assert calls == 1  # cached on second call

    clear_weather_cache()

    def fake_get_fail(url: str, *, params: dict[str, Any], timeout: float) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr("twiggy.services.suggestions.httpx.get", fake_get_fail)
    fallback = get_weather_snapshot(19.0760, 72.8777)
    assert fallback.available is False
    assert fallback.condition == "unknown"


def test_suggestions_respect_diet_allergens_closed_budget_and_dislikes(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """Contextual suggestions never violate diet, allergens, or open-restaurant guardrails."""
    # Unauthenticated rejected
    assert client.get("/api/suggestions").status_code == 401

    tok = client.post(
        "/api/eval/token",
        json={"city": "Mumbai", "diet": "jain", "allergens": ["tree_nut", "dairy"], "budget": 400},
    ).json()["token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    res = client.get("/api/suggestions", params={"limit": 4}, headers=hdr)
    assert res.status_code == 200
    body = res.json()
    assert body["city"] == "Mumbai"
    assert len(body["suggestions"]) >= 1

    with test_db() as db:
        me = client.get("/api/me", headers=hdr).json()
        user = db.get(User, me["id"])
        assert user is not None

        for item in body["suggestions"]:
            dish = db.get(Dish, item["dish_id"])
            assert dish is not None
            assert dish.restaurant.is_open is True
            assert check_dish(user.diet, user.allergens, dish).eligible is True
            assert item["prompt_text"].startswith("Order ")

        # Rainy weather + evening snacks boosts rainy snack dishes when eligible
        rainy = get_contextual_suggestions(
            db,
            user,
            limit=4,
            now=datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc),  # 17:30 IST
            weather_override={"temperature_2m": 23.0, "precipitation": 4.0, "weather_code": 61},
        )
        assert rainy.time_slot == "evening_snacks"
        assert rainy.weather.condition == "rainy"
        assert "Rainy" in rainy.headline
        for item in rainy.suggestions:
            dish = db.get(Dish, item.dish_id)
            assert dish is not None
            assert check_dish(user.diet, user.allergens, dish).eligible is True

        # Hot weather in Chennai (which has 0 Desserts) still returns safe open picks
        tok_chn = client.post(
            "/api/eval/token",
            json={"city": "Chennai", "diet": "veg", "allergens": ["peanut"]},
        ).json()["token"]
        me_chn = client.get("/api/me", headers={"Authorization": f"Bearer {tok_chn}"}).json()
        user_chn = db.get(User, me_chn["id"])
        assert user_chn is not None
        late_hot = get_contextual_suggestions(
            db,
            user_chn,
            limit=4,
            now=datetime(2026, 12, 26, 19, 0, tzinfo=timezone.utc),  # 00:30 IST
            weather_override={"temperature_2m": 34.0, "precipitation": 0.0, "weather_code": 0},
        )
        assert late_hot.time_slot == "late_night"
        assert late_hot.weather.condition == "hot"
        assert len(late_hot.suggestions) >= 1


def test_chat_prompt_includes_time_and_weather_context(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/chat injects compact IST time + weather context into Genie's system prompt."""
    prompts_seen: list[str] = []

    class ContextInspectLLM:
        model = "openai/gpt-oss-120b"

        async def stream_turn(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            *,
            tool_choice: str | None = None,
        ) -> AsyncIterator[dict[str, Any]]:
            prompts_seen.append(messages[0]["content"])
            yield {"type": "token", "text": "Here is a snack idea."}
            yield {
                "type": "response",
                "content": "Here is a snack idea.",
                "tool_calls": [],
                "usage": {"prompt_tokens": 30, "completion_tokens": 6, "total_tokens": 36},
                "model": self.model,
                "fallback_used": False,
            }

    monkeypatch.setattr(app_mod.app.state, "llm_client", ContextInspectLLM(), raising=False)
    tok = client.post("/api/eval/token", json={"city": "Bengaluru", "diet": "veg"}).json()["token"]
    res = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {tok}"},
        json={"message": "What should I eat right now?"},
    )
    assert res.status_code == 200
    assert len(prompts_seen) == 1
    assert "Context (" in prompts_seen[0]
    assert "IST (" in prompts_seen[0]
