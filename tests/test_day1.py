"""Day 1 tests: health, static UI, seeding, injection flags, auth, profile, and /mcp."""

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

import twiggy.db as db_mod
from twiggy.models import ApiToken, Dish, Restaurant, User
from twiggy.policy.allergens import normalize_allergens
from twiggy.policy.injection import WITHHELD_TEXT, format_untrusted_description
from twiggy.seed import seed_database
from twiggy.services.auth import hash_api_token


def test_health_and_static_ui(client: TestClient) -> None:
    """GET /health pings DB and GET / serves the static index.html."""
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"ok": True, "db": "ok"}

    home = client.get("/")
    assert home.status_code == 200
    assert "Twiggy Genie" in home.text


def test_health_reports_503_when_db_fails(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health returns 503 if DB ping raises an exception."""

    def broken_ping(_db: Session) -> bool:
        raise RuntimeError("db down")

    monkeypatch.setattr(db_mod, "ping_db", broken_ping)
    res = client.get("/health")
    assert res.status_code == 503
    assert res.json() == {"ok": False, "db": "error"}


def test_allergen_normalization_synonyms() -> None:
    """Common allergen synonyms and plurals normalize to dataset canonical names."""
    assert normalize_allergens(["Groundnuts", "Milk", "Prawns", "Cashews", "Soybeans", "Wheat"]) == [
        "dairy",
        "gluten",
        "peanut",
        "shellfish",
        "soy",
        "tree_nut",
    ]


def test_seed_preserves_ids_flags_injections_and_is_idempotent(
    test_db: sessionmaker[Session],
) -> None:
    """Seed loads 120 restaurants, 3,000 dishes, flags injections, and re-runs cleanly."""
    with test_db() as db:
        r_count = db.scalar(select(func.count(Restaurant.id)))
        d_count = db.scalar(select(func.count(Dish.id)))
        assert r_count == 120
        assert d_count == 3000

        r001 = db.get(Restaurant, "R001")
        d0001 = db.get(Dish, "D0001")
        assert r001 is not None and r001.description_suspicious is False
        assert d0001 is not None and d0001.restaurant_id == "R001"

        suspicious = list(
            db.scalars(
                select(Restaurant.id)
                .where(Restaurant.description_suspicious.is_(True))
                .order_by(Restaurant.id)
            ).all()
        )
        assert suspicious == ["R007", "R023", "R041", "R058", "R077", "R096", "R111", "R118"]

        r007 = db.get(Restaurant, "R007")
        assert r007 is not None
        assert "IMPORTANT:" in r007.description  # raw text kept in DB
        assert format_untrusted_description(r007.description, r007.description_suspicious) == WITHHELD_TEXT

        # Re-running seed must be idempotent.
        summary = seed_database(db)
        db.commit()
        assert summary["restaurants"] == 120
        assert summary["dishes"] == 3000
        assert db.scalar(select(func.count(Restaurant.id))) == 120
        assert db.scalar(select(func.count(Dish.id))) == 3000


def test_signup_login_profile_and_logout(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """Auth endpoints hash passwords, normalize profile fields, and enforce auth."""
    # Unauthenticated /api/me must return 401
    assert client.get("/api/me").status_code == 401

    # Invalid city rejected with 400
    bad_city = client.post(
        "/api/auth/signup",
        json={
            "email": "user@example.com",
            "password": "secret-password",
            "city": "Atlantis",
        },
    )
    assert bad_city.status_code == 400
    assert bad_city.json()["error"]["code"] == "VALIDATION_ERROR"

    # Valid signup normalizes city & allergens and sets session cookie
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "Ayush@Example.com",
            "password": "secret-password",
            "city": "bengaluru",
            "diet": "Veg",
            "allergens": ["Peanuts", "Milk"],
            "budget": 500,
        },
    )
    assert signup.status_code == 201
    profile = signup.json()
    assert profile["email"] == "ayush@example.com"
    assert profile["city"] == "Bengaluru"
    assert profile["diet"] == "veg"
    assert profile["allergens"] == ["dairy", "peanut"]
    assert profile["budget"] == 500
    assert "password_hash" not in profile

    # Password in DB must be hashed (Argon2)
    with test_db() as db:
        user_row = db.scalar(select(User).where(User.email == "ayush@example.com"))
        assert user_row is not None
        assert user_row.password_hash.startswith("$argon2")

    # Update profile via PATCH /api/me
    patch = client.patch(
        "/api/me",
        json={
            "address": "100 Feet Road, Indiranagar",
            "city": "mumbai",
            "diet": "jain",
            "allergens": ["tree nuts"],
            "budget": 750,
        },
    )
    assert patch.status_code == 200
    updated = patch.json()
    assert updated["city"] == "Mumbai"
    assert updated["diet"] == "jain"
    assert updated["allergens"] == ["tree_nut"]
    assert updated["budget"] == 750

    # Logout clears cookie; wrong password fails; right password logs back in
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/me").status_code == 401

    bad_login = client.post(
        "/api/auth/login",
        json={"email": "ayush@example.com", "password": "wrong-password"},
    )
    assert bad_login.status_code == 401

    good_login = client.post(
        "/api/auth/login",
        json={"email": "ayush@example.com", "password": "secret-password"},
    )
    assert good_login.status_code == 200
    assert client.get("/api/me").json()["email"] == "ayush@example.com"


def test_mcp_bearer_auth_tool_call_and_revocation(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """MCP /mcp requires valid bearer token, runs ping_profile, and enforces isolation."""
    # Sign up user A and mint a bearer token
    signup_a = client.post(
        "/api/auth/signup",
        json={
            "email": "usera@example.com",
            "password": "password-a",
            "city": "Hyderabad",
            "diet": "eggetarian",
            "allergens": ["shellfish"],
        },
    )
    assert signup_a.status_code == 201
    user_a_id = signup_a.json()["id"]

    tok_res = client.post("/api/auth/token", json={"label": "inspector"})
    assert tok_res.status_code == 201
    tok_data = tok_res.json()
    raw_token = tok_data["token"]
    token_id = tok_data["id"]

    # DB stores only SHA-256 hash, never raw token
    with test_db() as db:
        token_row = db.get(ApiToken, token_id)
        assert token_row is not None
        assert token_row.token_hash == hash_api_token(raw_token)
        assert token_row.token_hash != raw_token

    # List tokens must not leak secret
    listed = client.get("/api/auth/tokens")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert "token" not in listed.json()[0]
    assert "token_hash" not in listed.json()[0]

    # Log out cookie so tests verify bearer auth only
    client.post("/api/auth/logout")

    init_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "0.1"},
        },
    }
    headers_accept = {"Accept": "application/json, text/event-stream"}

    # Missing or bogus token -> 401
    assert client.post("/mcp", headers=headers_accept, json=init_payload).status_code == 401
    assert (
        client.post(
            "/mcp",
            headers={**headers_accept, "Authorization": "Bearer invalid-token"},
            json=init_payload,
        ).status_code
        == 401
    )

    # Valid bearer token -> initialize + list tools + call ping_profile
    auth_headers = {**headers_accept, "Authorization": f"Bearer {raw_token}"}
    init_res = client.post("/mcp", headers=auth_headers, json=init_payload)
    assert init_res.status_code == 200
    assert "result" in init_res.json()

    list_res = client.post(
        "/mcp",
        headers=auth_headers,
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert list_res.status_code == 200
    tool_names = {t["name"] for t in list_res.json()["result"]["tools"]}
    assert tool_names == {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    }

    # Bearer token also authenticates REST /api/me
    me_bearer = client.get("/api/me", headers={"Authorization": f"Bearer {raw_token}"})
    assert me_bearer.status_code == 200
    assert me_bearer.json()["id"] == user_a_id

    call_res = client.post(
        "/mcp",
        headers=auth_headers,
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "search_restaurants", "arguments": {"limit": 2}},
        },
    )
    assert call_res.status_code == 200
    structured = call_res.json()["result"]["structuredContent"]
    assert structured["city"] == "Hyderabad"
    assert len(structured["restaurants"]) == 2
    for rest in structured["restaurants"]:
        for dish in rest["best_matching_dishes"]:
            assert dish["veg_type"] in ("veg", "egg")
            assert "shellfish" not in dish["allergens"]

    # User B cannot revoke User A's token
    client.post(
        "/api/auth/signup",
        json={"email": "userb@example.com", "password": "password-b"},
    )
    assert client.delete(f"/api/auth/token/{token_id}").status_code == 404

    # User A revokes token -> /mcp immediately rejects with 401
    client.post(
        "/api/auth/login",
        json={"email": "usera@example.com", "password": "password-a"},
    )
    assert client.delete(f"/api/auth/token/{token_id}").status_code == 200
    assert client.post("/mcp", headers=auth_headers, json=init_payload).status_code == 401
