"""Time-of-day and weather-aware food suggestions (Bonus feature).

How this works / why:
- Maps current IST time (`UTC+05:30`) into 5 Indian meal windows (`breakfast`,
  `lunch`, `evening_snacks`, `dinner`, `late_night`) without relying on host OS
  timezone files.
- Fetches current temperature, precipitation, and WMO weather code from the
  keyless Open-Meteo API (`api.open-meteo.com`) using the caller's coordinates
  or city centroid, with an in-memory 10-minute cache and a strict `1.2s`
  timeout so offline/slow weather lookups gracefully fall back to time-of-day.
- Ranks open-restaurant dishes in the caller's city while strictly enforcing
  `check_dish()` (diet ladder + allergens + second net), respecting `budget`
  and soft dislikes (`user_preferences`), and surfacing safe clickable picks.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import time
from typing import Any

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from twiggy.config import get_settings
from twiggy.models import Restaurant, User
from twiggy.policy.checks import check_dish
from twiggy.schemas import SuggestedDishItem, SuggestionsResponse, WeatherSnapshot
from twiggy.services.eta import compute_travel_and_handoff, get_user_point
from twiggy.services.preferences import get_user_preferences

IST = timezone(timedelta(hours=5, minutes=30))
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather codes indicating drizzle, rain, showers, or thunderstorms.
_RAINY_WMO_CODES: frozenset[int] = frozenset(
    {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}
)

_WEATHER_CACHE: dict[tuple[float, float], tuple[float, WeatherSnapshot]] = {}


@dataclass(frozen=True)
class TimeWindowConfig:
    """Metadata and preferred base dish names for a meal window."""

    slot: str
    label: str
    dishes: tuple[str, ...]


def get_ist_time_window(now: datetime | None = None) -> tuple[TimeWindowConfig, str]:
    """Return the IST meal window and formatted `HH:MM IST` string."""
    utc_now = now if now is not None else datetime.now(timezone.utc)
    if utc_now.tzinfo is None:
        utc_now = utc_now.replace(tzinfo=timezone.utc)
    ist_dt = utc_now.astimezone(IST)
    hour = ist_dt.hour
    time_str = ist_dt.strftime("%H:%M IST")

    if 6 <= hour < 11:
        return (
            TimeWindowConfig(
                slot="breakfast",
                label="Breakfast",
                dishes=(
                    "masala dosa",
                    "mysore masala dosa",
                    "idli sambar",
                    "medu vada",
                    "rava upma",
                    "aloo paratha",
                    "chole bhature",
                ),
            ),
            time_str,
        )
    if 11 <= hour < 16:
        return (
            TimeWindowConfig(
                slot="lunch",
                label="Lunch",
                dishes=(
                    "veg thali",
                    "hyderabadi chicken biryani",
                    "paneer biryani",
                    "veg dum biryani",
                    "mutton biryani",
                    "egg biryani",
                    "millet khichdi",
                    "quinoa salad",
                    "grilled chicken bowl",
                    "lemon rice",
                    "paneer butter masala",
                    "dal makhani",
                ),
            ),
            time_str,
        )
    if 16 <= hour < 19:
        return (
            TimeWindowConfig(
                slot="evening_snacks",
                label="Evening Snacks",
                dishes=(
                    "vada pav",
                    "pav bhaji",
                    "pani puri",
                    "bhel puri",
                    "dabeli",
                    "sprouts chaat",
                    "medu vada",
                    "chilli paneer",
                    "chicken kathi roll",
                ),
            ),
            time_str,
        )
    if 19 <= hour < 23:
        return (
            TimeWindowConfig(
                slot="dinner",
                label="Dinner",
                dishes=(
                    "paneer butter masala",
                    "kadai paneer",
                    "dal makhani",
                    "butter chicken",
                    "chettinad chicken",
                    "rogan josh",
                    "veg thali",
                    "hyderabadi chicken biryani",
                    "veg hakka noodles",
                    "veg manchurian",
                    "masala dosa",
                ),
            ),
            time_str,
        )
    return (
        TimeWindowConfig(
            slot="late_night",
            label="Late-Night Comfort",
            dishes=(
                "veg hakka noodles",
                "schezwan fried rice",
                "egg fried rice",
                "veg manchurian",
                "chicken kathi roll",
                "millet khichdi",
                "hyderabadi chicken biryani",
                "chocolate brownie",
                "gulab jamun",
                "rasmalai",
            ),
        ),
        time_str,
    )


_WEATHER_DISH_BOOSTS: dict[str, tuple[str, ...]] = {
    "rainy": (
        "vada pav",
        "pav bhaji",
        "medu vada",
        "idli sambar",
        "chilli paneer",
        "masala dosa",
        "veg manchurian",
        "bhel puri",
        "aloo paratha",
    ),
    "hot": (
        "quinoa salad",
        "paneer tikka salad",
        "sprouts chaat",
        "fruit custard",
        "rasmalai",
        "millet khichdi",
        "lemon rice",
        "idli sambar",
    ),
    "cool": (
        "dal makhani",
        "paneer butter masala",
        "butter chicken",
        "rogan josh",
        "hyderabadi chicken biryani",
        "veg thali",
        "aloo paratha",
        "gulab jamun",
    ),
}


def classify_weather_payload(current: dict[str, Any]) -> WeatherSnapshot:
    """Classify an Open-Meteo `current` object into a WeatherSnapshot."""
    temp_raw = current.get("temperature_2m")
    precip_raw = current.get("precipitation")
    code_raw = current.get("weather_code")

    temp = float(temp_raw) if temp_raw is not None else None
    precip = float(precip_raw) if precip_raw is not None else None
    code = int(code_raw) if code_raw is not None else None

    if (precip is not None and precip > 0.2) or (code is not None and code in _RAINY_WMO_CODES):
        desc = f"Rainy ({temp:.1f}°C)" if temp is not None else "Rainy weather"
        return WeatherSnapshot(
            available=True,
            condition="rainy",
            description=desc,
            temperature_c=temp,
            precipitation_mm=precip,
            weather_code=code,
        )
    if temp is not None and temp >= 30.0:
        return WeatherSnapshot(
            available=True,
            condition="hot",
            description=f"Warm/Hot ({temp:.1f}°C)",
            temperature_c=temp,
            precipitation_mm=precip,
            weather_code=code,
        )
    if temp is not None and temp <= 18.0:
        return WeatherSnapshot(
            available=True,
            condition="cool",
            description=f"Cool ({temp:.1f}°C)",
            temperature_c=temp,
            precipitation_mm=precip,
            weather_code=code,
        )
    desc = f"Pleasant ({temp:.1f}°C)" if temp is not None else "Pleasant weather"
    return WeatherSnapshot(
        available=True,
        condition="pleasant",
        description=desc,
        temperature_c=temp,
        precipitation_mm=precip,
        weather_code=code,
    )


def get_weather_snapshot(
    lat: float,
    lng: float,
    *,
    weather_override: dict[str, Any] | None = None,
) -> WeatherSnapshot:
    """Fetch current weather for `(lat, lng)` with 10m caching and safe fallback."""
    if weather_override is not None:
        return classify_weather_payload(weather_override)

    settings = get_settings()
    if not settings.weather_api_enabled:
        return WeatherSnapshot(
            available=False,
            condition="unknown",
            description="Time-of-day mode",
        )

    cache_key = (round(lat, 2), round(lng, 2))
    now_mono = time.monotonic()
    cached = _WEATHER_CACHE.get(cache_key)
    if cached is not None and now_mono - cached[0] < settings.weather_cache_ttl_seconds:
        return cached[1]

    try:
        resp = httpx.get(
            OPEN_METEO_URL,
            params={
                "latitude": round(lat, 4),
                "longitude": round(lng, 4),
                "current": "temperature_2m,precipitation,weather_code",
            },
            timeout=settings.weather_timeout_seconds,
        )
        resp.raise_for_status()
        payload = resp.json()
        current = payload.get("current") or {}
        snapshot = classify_weather_payload(current)
        _WEATHER_CACHE[cache_key] = (now_mono, snapshot)
        return snapshot
    except Exception:
        return WeatherSnapshot(
            available=False,
            condition="unknown",
            description="Weather unavailable (using time-of-day)",
        )


def clear_weather_cache() -> None:
    """Clear the in-memory Open-Meteo cache (useful for tests)."""
    _WEATHER_CACHE.clear()


def _base_dish_name(name: str) -> str:
    """Strip portion variants like `(Combo)` or `(Large)` for diversity matching."""
    return name.split(" (", 1)[0].strip().lower()


def _build_headline(city: str, window: TimeWindowConfig, weather: WeatherSnapshot) -> str:
    """Build a crisp contextual headline for the UI suggestions strip."""
    if weather.available and weather.condition == "rainy":
        return f"Rainy {window.label.lower()} in {city} ({weather.description}) — cozy hot picks"
    if weather.available and weather.condition == "hot":
        return f"Warm {window.label.lower()} in {city} ({weather.description}) — fresh, lighter picks"
    if weather.available and weather.condition == "cool":
        return f"Cool {window.label.lower()} in {city} ({weather.description}) — warm comfort picks"
    if weather.available:
        return f"{weather.description} in {city} — {window.label} picks"
    return f"{window.label} picks in {city} ({window.slot.replace('_', ' ')})"


def get_contextual_suggestions(
    db: Session,
    user: User,
    *,
    limit: int = 4,
    now: datetime | None = None,
    weather_override: dict[str, Any] | None = None,
) -> SuggestionsResponse:
    """Recommend open, diet/allergen-safe dishes tailored to IST time and weather."""
    window, local_time_ist = get_ist_time_window(now)
    user_lat, user_lng = get_user_point(db, user)
    weather = get_weather_snapshot(user_lat, user_lng, weather_override=weather_override)

    prefs = get_user_preferences(db, user.id)
    liked_cuisines = {c.lower() for c in prefs.favorite_cuisines}
    disliked = [d.lower() for d in prefs.disliked_items]
    weather_dishes = set(_WEATHER_DISH_BOOSTS.get(weather.condition, ()))
    time_dishes = set(window.dishes)

    open_restaurants = list(
        db.scalars(
            select(Restaurant)
            .options(selectinload(Restaurant.dishes))
            .where(
                func.lower(Restaurant.city) == user.city.lower(),
                Restaurant.is_open.is_(True),
            )
        ).all()
    )

    delivery_fee = int(get_settings().delivery_fee_rupees)
    candidates: list[tuple[tuple[int, int, int, int, float, float], SuggestedDishItem]] = []

    for rest in open_restaurants:
        _, travel_mins = compute_travel_and_handoff(rest.lat, rest.lng, user_lat, user_lng)
        cuisine_boost = 1 if rest.cuisine.lower() in liked_cuisines else 0

        for dish in rest.dishes:
            eligibility = check_dish(user.diet, list(user.allergens or []), dish)
            if not eligibility.eligible:
                continue

            lower_name = dish.name.lower()
            if any(bad in lower_name for bad in disliked):
                continue

            base_name = _base_dish_name(dish.name)
            weather_match = 1 if base_name in weather_dishes else 0
            time_match = 1 if base_name in time_dishes else 0
            total_price = int(dish.price) + delivery_fee
            within_budget = 1 if (user.budget is None or total_price <= int(user.budget)) else 0
            eta = int(dish.prep_minutes) + travel_mins

            if weather_match and time_match:
                reason = f"{weather.condition.title()} {window.label.lower()}"
            elif weather_match:
                reason = f"Great for {weather.condition} weather"
            elif time_match:
                reason = f"{window.label} pick"
            else:
                reason = f"Top-rated {rest.cuisine}"

            item = SuggestedDishItem(
                dish_id=dish.id,
                dish_name=dish.name,
                restaurant_id=rest.id,
                restaurant_name=rest.name,
                cuisine=rest.cuisine,
                price=int(dish.price),
                total_with_delivery=total_price,
                eta_minutes=eta,
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                spice_level=int(dish.spice_level),
                rating=float(dish.rating),
                reason=reason,
                prompt_text=f"Order {dish.name} from {rest.name} ({rest.id})",
            )
            score = (
                weather_match + time_match,
                weather_match,
                within_budget,
                cuisine_boost,
                float(dish.rating),
                float(rest.rating),
            )
            candidates.append((score, item))

    candidates.sort(key=lambda pair: pair[0], reverse=True)

    # Pick diverse base dishes and restaurants first; relax uniqueness if city is sparse.
    chosen: list[SuggestedDishItem] = []
    seen_bases: set[str] = set()
    seen_rests: set[str] = set()
    for _, item in candidates:
        base = _base_dish_name(item.dish_name)
        if base in seen_bases or item.restaurant_id in seen_rests:
            continue
        chosen.append(item)
        seen_bases.add(base)
        seen_rests.add(item.restaurant_id)
        if len(chosen) >= limit:
            break

    if len(chosen) < limit:
        seen_ids = {c.dish_id for c in chosen}
        for _, item in candidates:
            if item.dish_id in seen_ids:
                continue
            chosen.append(item)
            seen_ids.add(item.dish_id)
            if len(chosen) >= limit:
                break

    return SuggestionsResponse(
        city=user.city,
        time_slot=window.slot,  # type: ignore[arg-type]
        time_label=window.label,
        local_time_ist=local_time_ist,
        weather=weather,
        headline=_build_headline(user.city, window, weather),
        suggestions=chosen,
    )


def format_context_hint(
    db: Session,
    user: User,
    *,
    now: datetime | None = None,
    weather_override: dict[str, Any] | None = None,
) -> str:
    """Return a compact one-line IST + weather string for Genie's system prompt."""
    window, local_time_ist = get_ist_time_window(now)
    user_lat, user_lng = get_user_point(db, user)
    weather = get_weather_snapshot(user_lat, user_lng, weather_override=weather_override)
    weather_text = weather.description if weather.available else "weather=n/a"
    return f"time={local_time_ist} ({window.label}) | {weather_text}"
