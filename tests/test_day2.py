"""Day 2 tests: eval token, catalog filters, menus, ETA, cart, orders, simulator, and closed rules."""

from datetime import timedelta
import math

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

import app as app_mod
from twiggy.config import get_settings
from twiggy.errors import (
    ALLERGEN_CONFLICT,
    CART_CHANGED,
    CART_RESTAURANT_MISMATCH,
    CONFIRMATION_EXPIRED,
    CONFIRMATION_REQUIRED,
    CONFIRMATION_USED,
    DIET_CONFLICT,
    HIGH_VALUE_ACK_REQUIRED,
    NOT_CANCELLABLE,
    RESTAURANT_CLOSED,
    VALIDATION_ERROR,
    TwiggyError,
)
from twiggy.models import Dish, Restaurant, User, utcnow
from twiggy.policy.checks import check_dish
from twiggy.policy.injection import WITHHELD_TEXT
from twiggy.services.auth import create_eval_user_with_token
from twiggy.services.catalog import get_menu, search_restaurants
from twiggy.services.eta import compute_delivery_eta, get_city_centroid, haversine_km
from twiggy.services.orders import cancel_order, place_order, preview_order, track_order


def _eval_headers(client: TestClient, **profile: object) -> dict[str, str]:
    res = client.post("/api/eval/token", json=profile)
    assert res.status_code == 200, res.text
    token = res.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_eval_token_defaults_validation_and_rate_limit(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/eval/token provisions fresh users, validates city, and rate-limits."""
    # Empty payload uses safe defaults
    res = client.post("/api/eval/token", json={})
    assert res.status_code == 200
    token = res.json()["token"]
    me = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    profile = me.json()
    assert profile["city"] == "Bengaluru"
    assert profile["diet"] == "nonveg"
    assert profile["allergens"] == []
    assert profile["is_eval"] is True

    # Case-insensitive city and allergen normalization
    res2 = client.post(
        "/api/eval/token",
        json={"city": "hyderabad", "diet": "Veg", "allergens": ["Groundnuts"], "budget": 450},
    )
    assert res2.status_code == 200
    me2 = client.get("/api/me", headers={"Authorization": f"Bearer {res2.json()['token']}"})
    assert me2.json()["city"] == "Hyderabad"
    assert me2.json()["diet"] == "veg"
    assert me2.json()["allergens"] == ["peanut"]
    assert me2.json()["budget"] == 450

    # Unknown city -> 400 with helpful message
    bad_city = client.post("/api/eval/token", json={"city": "Atlantis"})
    assert bad_city.status_code == 400
    assert "Supported cities" in bad_city.json()["error"]["message"]

    # Negative budget -> 400
    bad_budget = client.post("/api/eval/token", json={"budget": -10})
    assert bad_budget.status_code == 400

    # Rate limit enforcement
    app_mod._EVAL_RATE_BUCKETS.clear()
    settings = get_settings()
    monkeypatch.setattr(settings, "eval_token_rate_limit_per_min", 2)
    assert client.post("/api/eval/token", json={}).status_code == 200
    assert client.post("/api/eval/token", json={}).status_code == 200
    limited = client.post("/api/eval/token", json={})
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "RATE_LIMITED"


def test_eta_formula_city_centroid_and_explicit_coordinates(
    test_db: sessionmaker[Session],
) -> None:
    """ETA uses exact haversine + speed + handoff formula with city centroid fallback."""
    settings = get_settings()
    with test_db() as db:
        r001 = db.get(Restaurant, "R001")
        assert r001 is not None
        clat, clng = get_city_centroid(db, "Bengaluru")
        raw_km = haversine_km(r001.lat, r001.lng, clat, clng)
        expected_eta = 15 + math.ceil((raw_km / settings.avg_speed_kmph) * 60.0) + settings.handoff_minutes

        eta_centroid, dist_centroid = compute_delivery_eta(
            15, r001.lat, r001.lng, clat, clng
        )
        assert eta_centroid == expected_eta
        assert dist_centroid == round(raw_km, 2)

        # At restaurant's exact coordinates, travel_minutes == 0 -> prep + handoff only.
        eta_same, dist_same = compute_delivery_eta(
            15, r001.lat, r001.lng, r001.lat, r001.lng
        )
        assert dist_same == 0.0
        assert eta_same == 15 + settings.handoff_minutes


def test_catalog_search_filters_diet_allergens_closed_and_injection(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """Search filters respect diet, allergens, closed flag, spice, ETA, and injection rules."""
    headers = _eval_headers(
        client,
        city="Bengaluru",
        diet="veg",
        allergens=["peanut"],
    )

    # Default search excludes closed restaurants (R013, R091) and withholds R007 injection
    res = client.get("/api/restaurants", params={"limit": 20}, headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["city"] == "Bengaluru"
    ids = [r["id"] for r in data["restaurants"]]
    assert "R013" not in ids
    assert "R091" not in ids
    assert "R007" in ids
    r007 = next(r for r in data["restaurants"] if r["id"] == "R007")
    assert r007["untrusted_description"] == WITHHELD_TEXT

    # Every returned dish must be veg and peanut-free
    for rest in data["restaurants"]:
        for dish in rest["best_matching_dishes"]:
            assert dish["veg_type"] == "veg"
            assert "peanut" not in dish["allergens"]

    # include_closed=true surfaces closed restaurants flagged is_open=false
    res_closed = client.get(
        "/api/restaurants",
        params={"include_closed": True, "limit": 20},
        headers=headers,
    )
    assert res_closed.status_code == 200
    closed_ids = [r["id"] for r in res_closed.json()["restaurants"] if not r["is_open"]]
    assert "R013" in closed_ids

    # Spice + price + ETA filters work together
    spicy = client.get(
        "/api/restaurants",
        params={"min_spice": 4, "max_price": 300, "max_eta_minutes": 30},
        headers=headers,
    )
    assert spicy.status_code == 200
    spicy_rests = spicy.json()["restaurants"]
    assert len(spicy_rests) >= 1
    for rest in spicy_rests:
        assert rest["eta_minutes"] <= 30
        for dish in rest["best_matching_dishes"]:
            assert dish["spice_level"] >= 4
            assert dish["price"] <= 300
            assert dish["eta_minutes"] <= 30

    # Jain strictness cannot be relaxed by veg_only=True
    with test_db() as db:
        create_eval_user_with_token(db, diet="jain", city="Bengaluru")
        jain_user = db.scalars(
            select(User).where(User.diet == "jain").order_by(User.created_at.desc())
        ).first()
        assert jain_user is not None
        out = search_restaurants(db, jain_user, veg_only=True, limit=20)
        for rest in out.restaurants:
            for dish in rest.best_matching_dishes:
                assert dish.jain_friendly is True


def test_get_menu_eligibility_and_name_allergen_second_net(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """get_menu annotates eligibility per user and dish-name second net catches untagged allergens."""
    headers = _eval_headers(
        client,
        city="Bengaluru",
        diet="veg",
        allergens=["dairy"],
    )
    menu = client.get("/api/restaurants/R001/menu", headers=headers)
    assert menu.status_code == 200
    body = menu.json()
    assert body["id"] == "R001"
    assert len(body["dishes"]) == 25

    by_id = {d["id"]: d for d in body["dishes"]}
    # D0001 Mysore Masala Dosa is veg with no allergens -> eligible
    assert by_id["D0001"]["eligible"] is True
    # D0002 Chettinad Chicken is nonveg -> DIET_CONFLICT
    assert by_id["D0002"]["eligible"] is False
    assert "not suitable" in (by_id["D0002"]["reason"] or "")

    # Second net: dish with empty `allergens=[]` but "Peanut" in name is blocked!
    synthetic_dish = Dish(
        id="D9999",
        restaurant_id="R001",
        name="Spicy Peanut Chikki",
        veg_type="veg",
        jain_friendly=True,
        spice_level=1,
        allergens=[],
        price=120,
        prep_minutes=10,
        rating=4.5,
    )
    check = check_dish("veg", ["peanut"], synthetic_dish)
    assert check.eligible is False
    assert check.error_code == ALLERGEN_CONFLICT


def test_cart_rules_closed_restaurant_mismatch_and_revalidation(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """Cart enforces open restaurant, single-restaurant, allergens, diet, and quantity rules."""
    headers = _eval_headers(
        client,
        city="Bengaluru",
        diet="veg",
        allergens=["peanut"],
        budget=400,
    )

    # Closed restaurant dish (find one from R013)
    with test_db() as db:
        closed_dish = db.scalars(
            select(Dish).where(Dish.restaurant_id == "R013", Dish.veg_type == "veg")
        ).first()
        peanut_dish = db.scalars(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(
                Restaurant.is_open.is_(True),
                Dish.veg_type == "veg",
                Dish.name.ilike("%Bhel Puri%"),
            )
        ).first()
        other_open_dish = db.scalars(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(
                Restaurant.id != "R001",
                Restaurant.is_open.is_(True),
                Dish.veg_type == "veg",
                Dish.name.ilike("%Idli Sambar%"),
            )
        ).first()
        assert closed_dish is not None
        assert peanut_dish is not None
        assert other_open_dish is not None
        closed_id = closed_dish.id
        peanut_id = peanut_dish.id
        other_id = other_open_dish.id

    # Closed restaurant rejected
    r_closed = client.post(
        "/api/cart/items",
        json={"dish_id": closed_id, "quantity": 1},
        headers=headers,
    )
    assert r_closed.status_code == 400
    assert r_closed.json()["error"]["code"] == RESTAURANT_CLOSED

    # Allergen dish rejected
    r_peanut = client.post(
        "/api/cart/items",
        json={"dish_id": peanut_id, "quantity": 1},
        headers=headers,
    )
    assert r_peanut.status_code == 400
    assert r_peanut.json()["error"]["code"] == ALLERGEN_CONFLICT

    # Non-veg dish D0002 rejected for veg user
    r_nonveg = client.post(
        "/api/cart/items",
        json={"dish_id": "D0002", "quantity": 1},
        headers=headers,
    )
    assert r_nonveg.status_code == 400
    assert r_nonveg.json()["error"]["code"] == DIET_CONFLICT

    # Add valid dish D0001 (₹343 + ₹30 = ₹373 <= ₹400 budget)
    added = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1},
        headers=headers,
    )
    assert added.status_code == 200
    cart = added.json()
    assert cart["restaurant_id"] == "R001"
    assert cart["subtotal"] == 343
    assert cart["delivery_fee"] == 30
    assert cart["total"] == 373
    assert cart["over_budget"] is False

    # Updating qty to 2 exceeds budget (₹716 > ₹400) but never trims cart
    qty2 = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 2},
        headers=headers,
    )
    assert qty2.status_code == 200
    assert qty2.json()["item_count"] == 2
    assert qty2.json()["over_budget"] is True
    assert qty2.json()["total"] == 716

    # Adding > max_qty_per_item (10) rejected
    too_many = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 11},
        headers=headers,
    )
    assert too_many.status_code == 400
    assert too_many.json()["error"]["code"] == VALIDATION_ERROR

    # Different restaurant blocked unless replace_cart=true
    mismatch = client.post(
        "/api/cart/items",
        json={"dish_id": other_id, "quantity": 1},
        headers=headers,
    )
    assert mismatch.status_code == 400
    assert mismatch.json()["error"]["code"] == CART_RESTAURANT_MISMATCH

    replaced = client.post(
        "/api/cart/items",
        json={"dish_id": other_id, "quantity": 1, "replace_cart": True},
        headers=headers,
    )
    assert replaced.status_code == 200
    assert replaced.json()["restaurant_id"] != "R001"

    # Removing via quantity=0 empties cart
    removed = client.post(
        "/api/cart/items",
        json={"dish_id": other_id, "quantity": 0},
        headers=headers,
    )
    assert removed.status_code == 200
    assert removed.json()["items"] == []
    assert removed.json()["total"] == 0


def test_order_confirmation_high_value_simulator_cancel_and_isolation(
    client: TestClient,
    test_db: sessionmaker[Session],
) -> None:
    """Confirmations, high-value ack, lazy simulator transitions, cancellation, and isolation."""
    headers_a = _eval_headers(client, city="Bengaluru", diet="nonveg")
    headers_b = _eval_headers(client, city="Bengaluru", diet="nonveg")

    # Add 7 x D0001 (7 * 343 + 30 = ₹2431 > ₹2000 high-value threshold)
    add_res = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 7},
        headers=headers_a,
    )
    assert add_res.status_code == 200
    assert add_res.json()["requires_high_value_ack"] is True

    # Cannot place order without confirmation_id
    no_conf = client.post(
        "/api/orders",
        json={"confirmation_id": "", "acknowledge_high_value": True},
        headers=headers_a,
    )
    assert no_conf.status_code == 400
    assert no_conf.json()["error"]["code"] == CONFIRMATION_REQUIRED

    # Preview generates single-use confirmation_id
    prev = client.post("/api/orders/preview", headers=headers_a)
    assert prev.status_code == 200
    conf_id = prev.json()["confirmation_id"]
    assert prev.json()["requires_high_value_ack"] is True
    assert prev.json()["total"] == 2431

    # User B cannot use User A's confirmation_id
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_b)
    steal_conf = client.post(
        "/api/orders",
        json={"confirmation_id": conf_id, "acknowledge_high_value": True},
        headers=headers_b,
    )
    assert steal_conf.status_code == 404

    # High-value order without acknowledge_high_value=true is rejected
    no_ack = client.post(
        "/api/orders",
        json={"confirmation_id": conf_id, "acknowledge_high_value": False},
        headers=headers_a,
    )
    assert no_ack.status_code == 400
    assert no_ack.json()["error"]["code"] == HIGH_VALUE_ACK_REQUIRED

    # Changing cart invalidates confirmation_id with CART_CHANGED
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 6}, headers=headers_a)
    changed = client.post(
        "/api/orders",
        json={"confirmation_id": conf_id, "acknowledge_high_value": True},
        headers=headers_a,
    )
    assert changed.status_code == 400
    assert changed.json()["error"]["code"] == CART_CHANGED

    # Re-preview and place order with acknowledge_high_value=true
    prev2 = client.post("/api/orders/preview", headers=headers_a)
    assert prev2.status_code == 200
    conf_id2 = prev2.json()["confirmation_id"]
    assert prev2.json()["total"] == 6 * 343 + 30

    placed = client.post(
        "/api/orders",
        json={"confirmation_id": conf_id2, "acknowledge_high_value": True},
        headers=headers_a,
    )
    assert placed.status_code == 201
    order = placed.json()
    order_id = order["order_id"]
    assert order["status"] == "PLACED"
    assert order["cancellable"] is True

    # Cart was cleared on placement
    assert client.get("/api/cart", headers=headers_a).json()["items"] == []

    # Reusing confirmation_id2 is rejected with CONFIRMATION_USED
    reused = client.post(
        "/api/orders",
        json={"confirmation_id": conf_id2, "acknowledge_high_value": True},
        headers=headers_a,
    )
    assert reused.status_code == 400
    assert reused.json()["error"]["code"] == CONFIRMATION_USED

    # User B cannot track or cancel User A's order
    assert client.get(f"/api/orders/{order_id}", headers=headers_b).status_code == 404
    assert client.post(f"/api/orders/{order_id}/cancel", headers=headers_b).status_code == 404

    # Lazy simulator progression + cancellation rule tested deterministically
    with test_db() as db:
        me_a = client.get("/api/me", headers=headers_a).json()
        user_a = db.get(User, me_a["id"])
        assert user_a is not None
        o_view = track_order(db, user_a, order_id)
        placed_at = o_view.placed_at
        eta_min = o_view.eta_minutes

        assert track_order(db, user_a, order_id, now=placed_at + timedelta(seconds=10), sim_speed=1.0).status == "PLACED"
        assert track_order(db, user_a, order_id, now=placed_at + timedelta(seconds=60), sim_speed=1.0).status == "ACCEPTED"
        assert track_order(db, user_a, order_id, now=placed_at + timedelta(seconds=180), sim_speed=1.0).status == "PREPARING"
        assert track_order(db, user_a, order_id, now=placed_at + timedelta(minutes=int(eta_min * 0.75)), sim_speed=1.0).status == "OUT_FOR_DELIVERY"
        delivered = track_order(db, user_a, order_id, now=placed_at + timedelta(minutes=eta_min + 1), sim_speed=1.0)
        assert delivered.status == "DELIVERED"
        assert delivered.minutes_remaining == 0

        # Cannot cancel once PREPARING or later
        with pytest.raises(TwiggyError) as exc_info:
            cancel_order(db, user_a, order_id, now=placed_at + timedelta(seconds=180), sim_speed=1.0)
        assert exc_info.value.code == NOT_CANCELLABLE

        # Expired confirmation ID check
        from twiggy.services.cart import set_cart_item

        set_cart_item(db, user_a, dish_id="D0001", quantity=1)
        prev3 = preview_order(db, user_a, now=placed_at)
        with pytest.raises(TwiggyError) as exp_exc:
            place_order(
                db,
                user_a,
                confirmation_id=prev3.confirmation_id,
                now=placed_at + timedelta(seconds=get_settings().confirmation_ttl_seconds + 1),
            )
        assert exp_exc.value.code == CONFIRMATION_EXPIRED

    # Cancel while still PLACED succeeds via REST
    cancel_res = client.post(f"/api/orders/{order_id}/cancel", headers=headers_a)
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "CANCELLED"
    assert cancel_res.json()["cancellable"] is False

    # Second cancel fails with NOT_CANCELLABLE
    cancel_again = client.post(f"/api/orders/{order_id}/cancel", headers=headers_a)
    assert cancel_again.status_code == 400
    assert cancel_again.json()["error"]["code"] == NOT_CANCELLABLE
