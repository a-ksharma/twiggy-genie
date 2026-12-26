"""Restaurant search and menu lookup services with server-side safety filtering.

How this works / why:
- `search_restaurants()` filters by city, open status (`include_closed=False` by
  default), cuisine, rating, spice range, price ceiling, ETA ceiling, and text
  query while ALWAYS enforcing `check_dish()` against the caller's diet and
  allergen profile (plus any stricter per-call overrides).
- `get_menu()` returns all dishes for a restaurant annotated with per-user
  `eligible` and `reason` flags, plus delivery travel time and open/closed state.
- Every restaurant description is passed through `format_untrusted_description()`
  as `untrusted_description`, withholding prompt-injection payloads.
"""

import re

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from twiggy.errors import NOT_FOUND, VALIDATION_ERROR, TwiggyError
from twiggy.models import Dish, Restaurant, User
from twiggy.policy.checks import check_dish
from twiggy.policy.injection import format_untrusted_description
from twiggy.schemas import (
    DishSummary,
    MenuDishItem,
    RestaurantMenuOutput,
    RestaurantSearchItem,
    SearchRestaurantsOutput,
)
from twiggy.services.auth import normalize_city
from twiggy.services.eta import compute_travel_and_handoff, get_city_centroid, get_user_point

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Generic meal/diet/request words that never appear in dish or restaurant names;
# filtering them keeps multi-word queries like "light jain lunch" or "vegetarian
# dinner" from returning false 0-match results on the first search call.
_QUERY_DESCRIPTOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "food",
        "foods",
        "meal",
        "meals",
        "lunch",
        "dinner",
        "breakfast",
        "snack",
        "snacks",
        "dish",
        "dishes",
        "something",
        "anything",
        "light",
        "mild",
        "spicy",
        "veg",
        "vegetarian",
        "jain",
        "eggetarian",
        "nonveg",
        "gluten",
        "free",
        "without",
        "no",
        "please",
        "good",
        "nice",
        "best",
        "recommend",
        # Hinglish request fillers / spice / diet / price descriptors
        "kuch",
        "chahiye",
        "chahie",
        "bhejo",
        "lao",
        "mangwao",
        "mangao",
        "dikhao",
        "batao",
        "khana",
        "khaana",
        "nashta",
        "naashta",
        "dopahar",
        "raat",
        "bina",
        "ke",
        "ka",
        "ki",
        "ko",
        "se",
        "mein",
        "me",
        "aur",
        "ya",
        "andar",
        "neeche",
        "kam",
        "zyada",
        "jada",
        "teekha",
        "tikha",
        "mirch",
        "mirchi",
        "masaledar",
        "halka",
        "sasta",
        "jaldi",
        "shakahari",
        "shudh",
        "shuddh",
        "bhai",
        "yaar",
        "bhaiyya",
        "ji",
        "karo",
        "kardo",
        "karna",
        "pe",
        "par",
        "wala",
        "wali",
        "wale",
        "ek",
        "do",
    }
)

# Hinglish food nouns mapped to catalog dish/cuisine tokens.
_HINGLISH_FOOD_ALIASES: dict[str, str] = {
    "anda": "egg",
    "ande": "egg",
    "anday": "egg",
    "murgh": "chicken",
    "murg": "chicken",
    "gosht": "mutton",
    "machli": "fish",
    "machhli": "fish",
    "jhinga": "prawn",
    "jheenga": "prawn",
    "chawal": "rice",
    "meetha": "desserts",
    "mithai": "desserts",
    "chatpata": "chaat",
    "roti": "paratha",
}


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in tokens:
        if tok in _QUERY_DESCRIPTOR_STOPWORDS:
            continue
        out.append(_HINGLISH_FOOD_ALIASES.get(tok, tok))
    return out


def _token_matches(token: str, haystack: str) -> bool:
    """Match token or simple English plural stem against lowercased text."""
    if token in haystack:
        return True
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y" in haystack
    if len(token) > 3 and token.endswith("s"):
        return token[:-1] in haystack
    return False


def search_restaurants(
    db: Session,
    user: User,
    *,
    query: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta_minutes: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    include_closed: bool = False,
    city: str | None = None,
    limit: int = 5,
    extra_diet: str | None = None,
    extra_allergens: list[str] | None = None,
) -> SearchRestaurantsOutput:
    """Search restaurants and eligible dishes matching user constraints and filters."""
    if max_price is not None and max_price <= 0:
        raise TwiggyError(
            VALIDATION_ERROR, "max_price must be a positive integer.", status_code=400
        )
    if max_eta_minutes is not None and max_eta_minutes <= 0:
        raise TwiggyError(
            VALIDATION_ERROR, "max_eta_minutes must be a positive integer.", status_code=400
        )
    if min_rating is not None and (min_rating < 0.0 or min_rating > 5.0):
        raise TwiggyError(
            VALIDATION_ERROR, "min_rating must be between 0 and 5.", status_code=400
        )
    if limit < 1 or limit > 20:
        raise TwiggyError(
            VALIDATION_ERROR, "limit must be between 1 and 20.", status_code=400
        )
    if (min_spice is not None and (min_spice < 1 or min_spice > 5)) or (
        max_spice is not None and (max_spice < 1 or max_spice > 5)
    ):
        raise TwiggyError(
            VALIDATION_ERROR,
            "Spice levels must be between 1 and 5.",
            status_code=400,
        )
    if min_spice is not None and max_spice is not None and min_spice > max_spice:
        raise TwiggyError(
            VALIDATION_ERROR,
            "min_spice cannot be greater than max_spice.",
            status_code=400,
        )

    target_city = normalize_city(city) if (city and city.strip()) else user.city
    effective_override_diet = "veg" if veg_only else None
    if extra_diet and extra_diet.strip():
        # Apply stricter of veg_only and explicit extra_diet.
        from twiggy.policy.diet import stricter_diet

        effective_override_diet = stricter_diet(
            effective_override_diet or "nonveg", extra_diet
        )

    stmt = (
        select(Restaurant)
        .options(selectinload(Restaurant.dishes))
        .where(func.lower(Restaurant.city) == target_city.lower())
    )
    if not include_closed:
        stmt = stmt.where(Restaurant.is_open.is_(True))
    if min_rating is not None:
        stmt = stmt.where(Restaurant.rating >= float(min_rating))

    restaurants = list(db.scalars(stmt).all())
    # When searching a different city than the user's profile city, compute ETA from that city's centroid.
    if target_city.lower() != user.city.lower():
        user_lat, user_lng = get_city_centroid(db, target_city)
    else:
        user_lat, user_lng = get_user_point(db, user)

    cuisine_filter = cuisine.strip().lower() if cuisine else None
    query_tokens = _tokenize(query) if query else []

    scored_matches: list[tuple[tuple[int, int, float, int], RestaurantSearchItem]] = []

    for restaurant in restaurants:
        if cuisine_filter and cuisine_filter not in restaurant.cuisine.lower():
            continue

        distance_km, delivery_minutes = compute_travel_and_handoff(
            restaurant.lat, restaurant.lng, user_lat, user_lng
        )
        rest_haystack = f"{restaurant.name} {restaurant.cuisine}".lower()

        dish_candidates: list[tuple[tuple[int, float, int], DishSummary]] = []
        for dish in restaurant.dishes:
            eligibility = check_dish(
                user.diet,
                list(user.allergens or []),
                dish,
                extra_diet=effective_override_diet,
                extra_allergens=extra_allergens,
            )
            if not eligibility.eligible:
                continue
            if max_price is not None and dish.price > max_price:
                continue
            if min_spice is not None and dish.spice_level < min_spice:
                continue
            if max_spice is not None and dish.spice_level > max_spice:
                continue

            dish_eta = int(dish.prep_minutes) + delivery_minutes
            if max_eta_minutes is not None and dish_eta > max_eta_minutes:
                continue

            dish_name_lower = dish.name.lower()
            combined_haystack = f"{rest_haystack} {dish_name_lower}"
            if query_tokens and not all(
                _token_matches(tok, combined_haystack) for tok in query_tokens
            ):
                continue

            dish_name_hits = sum(
                1 for tok in query_tokens if _token_matches(tok, dish_name_lower)
            )
            dish_summary = DishSummary(
                id=dish.id,
                name=dish.name,
                price=dish.price,
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                spice_level=dish.spice_level,
                allergens=list(dish.allergens or []),
                prep_minutes=dish.prep_minutes,
                eta_minutes=dish_eta,
                rating=dish.rating,
            )
            # Prefer exact dish-name hits, higher dish rating, lower price.
            dish_candidates.append(
                ((dish_name_hits, dish.rating, -dish.price), dish_summary)
            )

        if not dish_candidates:
            continue

        dish_candidates.sort(key=lambda pair: pair[0], reverse=True)
        top_dishes = [pair[1] for pair in dish_candidates[:5]]
        best_dish_hits = dish_candidates[0][0][0]
        restaurant_eta = min(d.eta_minutes for _, d in dish_candidates)

        item = RestaurantSearchItem(
            id=restaurant.id,
            name=restaurant.name,
            city=restaurant.city,
            cuisine=restaurant.cuisine,
            untrusted_description=format_untrusted_description(
                restaurant.description, restaurant.description_suspicious
            ),
            rating=restaurant.rating,
            open_hours=restaurant.open_hours,
            is_open=restaurant.is_open,
            price_band=restaurant.price_band,
            distance_km=distance_km,
            eta_minutes=restaurant_eta,
            best_matching_dishes=top_dishes,
        )
        # Rank open first, then dish query match count, restaurant rating, faster ETA.
        sort_key = (
            1 if restaurant.is_open else 0,
            best_dish_hits,
            restaurant.rating,
            -restaurant_eta,
        )
        scored_matches.append((sort_key, item))

    scored_matches.sort(key=lambda pair: pair[0], reverse=True)
    total_matches = len(scored_matches)
    top_restaurants = [pair[1] for pair in scored_matches[:limit]]

    return SearchRestaurantsOutput(
        city=target_city,
        total_matches=total_matches,
        restaurants=top_restaurants,
    )


def get_menu(
    db: Session,
    user: User,
    restaurant_id: str,
    *,
    extra_diet: str | None = None,
    extra_allergens: list[str] | None = None,
) -> RestaurantMenuOutput:
    """Return all dishes for a restaurant annotated with per-user eligibility."""
    clean_id = restaurant_id.strip().upper()
    stmt = (
        select(Restaurant)
        .options(selectinload(Restaurant.dishes))
        .where(Restaurant.id == clean_id)
    )
    restaurant = db.scalar(stmt)
    if restaurant is None:
        raise TwiggyError(
            NOT_FOUND, f"Restaurant '{restaurant_id}' not found.", status_code=404
        )

    user_lat, user_lng = get_user_point(db, user)
    distance_km, delivery_minutes = compute_travel_and_handoff(
        restaurant.lat, restaurant.lng, user_lat, user_lng
    )

    menu_dishes: list[MenuDishItem] = []
    for dish in sorted(restaurant.dishes, key=lambda d: d.id):
        eligibility = check_dish(
            user.diet,
            list(user.allergens or []),
            dish,
            extra_diet=extra_diet,
            extra_allergens=extra_allergens,
        )
        menu_dishes.append(
            MenuDishItem(
                id=dish.id,
                name=dish.name,
                price=dish.price,
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                spice_level=dish.spice_level,
                allergens=list(dish.allergens or []),
                prep_minutes=dish.prep_minutes,
                eta_minutes=int(dish.prep_minutes) + delivery_minutes,
                rating=dish.rating,
                eligible=eligibility.eligible,
                reason=eligibility.reason,
            )
        )

    warning = (
        None
        if restaurant.is_open
        else f"{restaurant.name} is currently closed and cannot take orders."
    )
    return RestaurantMenuOutput(
        id=restaurant.id,
        name=restaurant.name,
        city=restaurant.city,
        cuisine=restaurant.cuisine,
        untrusted_description=format_untrusted_description(
            restaurant.description, restaurant.description_suspicious
        ),
        rating=restaurant.rating,
        open_hours=restaurant.open_hours,
        is_open=restaurant.is_open,
        price_band=restaurant.price_band,
        distance_km=distance_km,
        delivery_travel_minutes=delivery_minutes,
        warning=warning,
        dishes=menu_dishes,
    )
