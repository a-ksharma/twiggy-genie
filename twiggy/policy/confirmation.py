"""Cart hashing and single-use confirmation token helpers.

How this works / why:
- Confirmation IDs are created ONLY by `preview_order` and stored in Postgres
  with `user_id`, `cart_hash`, `total`, `requires_high_value_ack`, and
  `expires_at` (`utcnow + 5 min`).
- `place_order` validates ownership, expiry, `cart_hash` equality, and
  high-value acknowledgement, then atomically flips `used_at` in SQL so a
  confirmation ID cannot be forged, reused, or carried over after a cart edit.
"""

from datetime import datetime, timedelta, timezone
import hashlib
import json
import uuid

from sqlalchemy import update
from sqlalchemy.orm import Session

from twiggy.config import get_settings
from twiggy.errors import (
    CART_CHANGED,
    CONFIRMATION_EXPIRED,
    CONFIRMATION_REQUIRED,
    CONFIRMATION_USED,
    HIGH_VALUE_ACK_REQUIRED,
    NOT_FOUND,
    TwiggyError,
)
from twiggy.models import CartItem, Confirmation, utcnow


def normalize_utc(dt: datetime) -> datetime:
    """Ensure a datetime loaded from Postgres or SQLite is timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_cart_hash(
    user_id: str,
    restaurant_id: str,
    items: list[CartItem],
) -> str:
    """Compute deterministic SHA-256 hash over cart owner, restaurant, and line items."""
    canonical = {
        "user_id": user_id,
        "restaurant_id": restaurant_id,
        "items": sorted(
            [
                [item.dish_id, int(item.qty), int(item.dish.price)]
                for item in items
            ]
        ),
    }
    encoded = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def create_confirmation(
    db: Session,
    *,
    user_id: str,
    cart_hash: str,
    total: int,
    requires_high_value_ack: bool,
    now: datetime | None = None,
) -> Confirmation:
    """Persist a short-lived, single-use confirmation record for preview_order."""
    issued_at = normalize_utc(now) if now is not None else utcnow()
    ttl = get_settings().confirmation_ttl_seconds
    row = Confirmation(
        id=str(uuid.uuid4()),
        user_id=user_id,
        cart_hash=cart_hash,
        total=int(total),
        requires_high_value_ack=requires_high_value_ack,
        expires_at=issued_at + timedelta(seconds=ttl),
        used_at=None,
        created_at=issued_at,
    )
    db.add(row)
    db.flush()
    return row


def get_usable_confirmation(
    db: Session,
    *,
    user_id: str,
    confirmation_id: str,
    now: datetime | None = None,
) -> Confirmation:
    """Validate that confirmation_id exists, belongs to user, is unused, and unexpired."""
    clean_id = (confirmation_id or "").strip()
    if not clean_id:
        raise TwiggyError(
            CONFIRMATION_REQUIRED,
            "A confirmation_id from preview_order is required before placing an order.",
            status_code=400,
        )

    conf = db.get(Confirmation, clean_id)
    if conf is None or conf.user_id != user_id:
        raise TwiggyError(
            NOT_FOUND,
            "Confirmation ID not found for this user. Call preview_order first.",
            status_code=404,
        )

    if conf.used_at is not None:
        raise TwiggyError(
            CONFIRMATION_USED,
            "This confirmation ID has already been used. Run preview_order again.",
            status_code=400,
        )

    check_time = normalize_utc(now) if now is not None else utcnow()
    if normalize_utc(conf.expires_at) <= check_time:
        raise TwiggyError(
            CONFIRMATION_EXPIRED,
            "This confirmation ID has expired. Run preview_order again.",
            status_code=400,
        )
    return conf


def verify_confirmation_for_cart(
    db: Session,
    *,
    user_id: str,
    confirmation_id: str,
    current_cart_hash: str,
    current_total: int,
    acknowledge_high_value: bool,
    now: datetime | None = None,
) -> Confirmation:
    """Validate a confirmation ID against user, expiry, cart hash, and high-value ack."""
    conf = get_usable_confirmation(
        db, user_id=user_id, confirmation_id=confirmation_id, now=now
    )

    if conf.cart_hash != current_cart_hash or int(conf.total) != int(current_total):
        raise TwiggyError(
            CART_CHANGED,
            "Your cart changed after preview_order. Run preview_order again.",
            status_code=400,
        )

    threshold = get_settings().high_value_threshold
    needs_ack = conf.requires_high_value_ack or current_total > threshold
    if needs_ack and not acknowledge_high_value:
        raise TwiggyError(
            HIGH_VALUE_ACK_REQUIRED,
            (
                f"Order total ₹{current_total} exceeds ₹{threshold}. "
                "Ask the user to confirm again and pass acknowledge_high_value=true."
            ),
            status_code=400,
        )

    return conf


def consume_confirmation_atomically(
    db: Session,
    *,
    confirmation_id: str,
    user_id: str,
    now: datetime | None = None,
) -> None:
    """Atomically mark confirmation used_at so concurrent calls cannot double-order."""
    used_time = normalize_utc(now) if now is not None else utcnow()
    result = db.execute(
        update(Confirmation)
        .where(
            Confirmation.id == confirmation_id,
            Confirmation.user_id == user_id,
            Confirmation.used_at.is_(None),
            Confirmation.expires_at > used_time,
        )
        .values(used_at=used_time)
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        raise TwiggyError(
            CONFIRMATION_USED,
            "Confirmation ID could not be redeemed (already used or expired).",
            status_code=400,
        )
    loaded = db.get(Confirmation, confirmation_id)
    if loaded is not None:
        db.expire(loaded)
