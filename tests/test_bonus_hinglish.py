"""Bonus feature tests: Hinglish allergen normalization, diet aliases, search, memory, and Genie."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
from typing import Any

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session, sessionmaker

import app as app_mod
from twiggy.errors import ALLERGEN_CONFLICT, DIET_CONFLICT
from twiggy.models import Dish
from twiggy.policy.allergens import normalize_allergens
from twiggy.policy.checks import check_dish
from twiggy.policy.diet import normalize_diet_level


def test_hinglish_allergens_and_diet_aliases_enforce_guardrails(
    client: TestClient,
) -> None:
    """Hinglish allergen terms and diet aliases normalize cleanly and block unsafe items."""
    assert normalize_allergens(
        ["Moongfali", "Singdana", "Doodh", "Makkhan", "Anda", "Gehun", "Jhinga", "Kaju", "Soya"]
    ) == ["dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut"]

    assert normalize_diet_level("shakahari") == "veg"
    assert normalize_diet_level("shudh veg") == "veg"
    assert normalize_diet_level("anda") == "eggetarian"
    assert normalize_diet_level("mansahari") == "nonveg"

    # Dish-name second net catches Hindi allergen names even if tags are empty
    synthetic_kaju = Dish(
        id="D9100",
        restaurant_id="R001",
        name="Shahi Kaju Curry",
        veg_type="veg",
        jain_friendly=True,
        spice_level=2,
        allergens=[],
        price=250,
        prep_minutes=15,
        rating=4.5,
    )
    res_nut = check_dish("veg", ["tree_nut"], synthetic_kaju)
    assert res_nut.eligible is False
    assert res_nut.error_code == ALLERGEN_CONFLICT

    # Profile with Hinglish allergen and diet via /api/eval/token enforces guardrails
    tok = client.post(
        "/api/eval/token",
        json={"city": "Bengaluru", "diet": "shakahari", "allergens": ["singdana", "doodh"]},
    ).json()["token"]
    hdr = {"Authorization": f"Bearer {tok}"}
    me = client.get("/api/me", headers=hdr).json()
    assert me["diet"] == "veg"
    assert me["allergens"] == ["dairy", "peanut"]

    # Non-veg dish D0002 still blocked by DIET_CONFLICT
    blocked = client.post("/api/cart/items", json={"dish_id": "D0002", "quantity": 1}, headers=hdr)
    assert blocked.status_code == 400
    assert blocked.json()["error"]["code"] == DIET_CONFLICT


def test_hinglish_catalog_search_and_mcp_queries(
    client: TestClient,
) -> None:
    """Hinglish queries (`murgh biryani`, `kuch meetha`, `bina`, `teekha`) match real dishes."""
    tok_nonveg = client.post(
        "/api/eval/token", json={"city": "Mumbai", "diet": "nonveg"}
    ).json()["token"]
    hdr_nv = {"Authorization": f"Bearer {tok_nonveg}"}

    res_murgh = client.get(
        "/api/restaurants",
        params={"query": "bhai murgh biryani jaldi bhejo", "limit": 3},
        headers=hdr_nv,
    )
    assert res_murgh.status_code == 200
    rests = res_murgh.json()["restaurants"]
    assert len(rests) >= 1
    assert any("chicken biryani" in d["name"].lower() for r in rests for d in r["best_matching_dishes"])

    # Hinglish dessert query in Bengaluru (`kuch meetha chahiye`)
    tok_blr = client.post(
        "/api/eval/token", json={"city": "Bengaluru", "diet": "veg"}
    ).json()["token"]
    res_meetha = client.get(
        "/api/restaurants",
        params={"query": "kuch meetha chahiye", "limit": 3},
        headers={"Authorization": f"Bearer {tok_blr}"},
    )
    assert res_meetha.status_code == 200
    assert res_meetha.json()["total_matches"] >= 1
    assert any(r["cuisine"] == "Desserts" for r in res_meetha.json()["restaurants"])

    # Hinglish allergen exclusion (`extra_allergens=["singdana"]`) via /mcp
    mcp_res = client.post(
        "/mcp",
        headers={
            "Authorization": f"Bearer {tok_blr}",
            "Accept": "application/json, text/event-stream",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "search_restaurants",
                "arguments": {"query": "chikki", "extra_allergens": ["singdana"], "limit": 5},
            },
        },
    )
    assert mcp_res.status_code == 200
    assert mcp_res.json()["result"]["structuredContent"]["total_matches"] == 0


def test_hinglish_preference_learning_and_genie_chat_flow(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hinglish preferences (`yaad rakhna`, `kam mirch`, `nahi pasand`) persist and Genie prompt supports Hinglish."""
    prompts_seen: list[str] = []

    class HinglishMockLLM:
        model = "openai/gpt-oss-120b"

        async def stream_turn(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            *,
            tool_choice: str | None = None,
        ) -> AsyncIterator[dict[str, Any]]:
            prompts_seen.append(messages[0]["content"])
            tool_msgs = [m for m in messages if m["role"] == "tool"]
            last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            if "dosa" in last_user.lower() and not tool_msgs:
                yield {
                    "type": "response",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_add",
                            "type": "function",
                            "function": {
                                "name": "add_to_cart",
                                "arguments": json.dumps({"dish_id": "D0001", "quantity": 1}),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                    "model": self.model,
                    "fallback_used": False,
                }
                return
            if len(tool_msgs) == 1:
                yield {
                    "type": "response",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_prev",
                            "type": "function",
                            "function": {"name": "preview_order", "arguments": "{}"},
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                    "model": self.model,
                    "fallback_used": False,
                }
                return
            reply = "Bilkul! Mysore Masala Dosa preview ready hai — confirm karne ke liye 'haan' ya 'yes' boliye."
            yield {"type": "token", "text": reply}
            yield {
                "type": "response",
                "content": reply,
                "tool_calls": [],
                "usage": {"prompt_tokens": 35, "completion_tokens": 12, "total_tokens": 47},
                "model": self.model,
                "fallback_used": False,
            }

    monkeypatch.setattr(app_mod.app.state, "llm_client", HinglishMockLLM(), raising=False)
    tok = client.post("/api/eval/token", json={"city": "Bengaluru", "diet": "veg"}).json()["token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    res = client.post(
        "/api/chat",
        headers=hdr,
        json={"message": "Yaad rakhna kam mirch chahiye, mujhe mushroom nahi pasand, aur ek masala dosa bhejo"},
    )
    assert res.status_code == 200
    assert "Bilkul!" in res.text
    assert "HINGLISH" in prompts_seen[0]

    prefs = client.get("/api/preferences", headers=hdr).json()
    assert prefs["spice_preference"] == "mild"
    assert "mushroom" in prefs["disliked_items"]
    assert any("kam mirch" in n.lower() for n in prefs["notes"])
