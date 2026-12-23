"""Delivery distance and ETA calculation helpers.

How this works / why:
- Computes delivery ETA using the exact documented formula:
    eta = max(prep_minutes) + ceil(haversine_km / AVG_SPEED_KMPH * 60) + HANDOFF_MIN
- If the user has saved GPS coordinates (`user.lat`, `user.lng`), travel time is
  measured to that point; otherwise it falls back to the city centroid (mean
  lat/lng of all restaurants in `user.city`).
- Keeps every constant in `twiggy.config.Settings` so tests and ARCHITECTURE.md
  reference the same values.
"""

import math

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from twiggy.config import get_settings
from twiggy.errors import NOT_FOUND, TwiggyError
from twiggy.models import Restaurant, User

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Calculate great-circle distance in kilometers between two coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.asin(min(1.0, math.sqrt(a)))
    return EARTH_RADIUS_KM * c


def get_city_centroid(db: Session, city: str) -> tuple[float, float]:
    """Compute mean (lat, lng) of seeded restaurants in the requested city."""
    row = db.execute(
        select(func.avg(Restaurant.lat), func.avg(Restaurant.lng)).where(
            func.lower(Restaurant.city) == city.strip().lower()
        )
    ).one()
    avg_lat, avg_lng = row
    if avg_lat is None or avg_lng is None:
        raise TwiggyError(
            NOT_FOUND,
            f"No restaurants found in city '{city}' to compute delivery centroid.",
            status_code=404,
        )
    return float(avg_lat), float(avg_lng)


def get_user_point(db: Session, user: User) -> tuple[float, float]:
    """Return user's explicit lat/lng if set, else the centroid of user.city."""
    if user.lat is not None and user.lng is not None:
        return float(user.lat), float(user.lng)
    return get_city_centroid(db, user.city)


def compute_travel_and_handoff(
    restaurant_lat: float,
    restaurant_lng: float,
    user_lat: float,
    user_lng: float,
) -> tuple[float, int]:
    """Return (distance_km_rounded, travel_plus_handoff_minutes)."""
    settings = get_settings()
    raw_dist = haversine_km(restaurant_lat, restaurant_lng, user_lat, user_lng)
    travel_minutes = math.ceil((raw_dist / settings.avg_speed_kmph) * 60.0)
    total_delivery = int(travel_minutes) + int(settings.handoff_minutes)
    return round(raw_dist, 2), total_delivery


def compute_delivery_eta(
    max_prep_minutes: int,
    restaurant_lat: float,
    restaurant_lng: float,
    user_lat: float,
    user_lng: float,
) -> tuple[int, float]:
    """Return (eta_minutes, distance_km) using max prep time + travel + handoff."""
    distance_km, delivery_minutes = compute_travel_and_handoff(
        restaurant_lat, restaurant_lng, user_lat, user_lng
    )
    return int(max_prep_minutes) + delivery_minutes, distance_km
