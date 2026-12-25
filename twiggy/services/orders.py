"""Order preview, transactional placement, tracking, and cancellation services.

How this works / why:
- `preview_order()` re-validates the entire cart (open restaurant + diet/allergen
  guardrails), computes totals/ETA/warnings, and issues a single-use
  `confirmation_id` bound to `user_id` and `cart_hash`.
- `place_order()` refuses without a valid confirmation ID, verifies cart hash,
  re-checks guardrails + high-value acknowledgement (> ₹2,000), atomically marks
  the confirmation used in SQL, creates the `Order` snapshot, and clears the cart.
- `track_order()`, `list_orders()`, and `cancel_order()` are strictly scoped to
  `user.id` and derive lifecycle status lazily via `simulator.compute_order_progress`.
"""

from datetime import datetime
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from twiggy.errors import CART_CHANGED, NOT_CANCELLABLE, NOT_FOUND, TwiggyError
from twiggy.models import Order, Restaurant, User, utcnow
from twiggy.policy.confirmation import (
    compute_cart_hash,
    consume_confirmation_atomically,
    create_confirmation,
    get_usable_confirmation,
    normalize_utc,
    verify_confirmation_for_cart,
)
from twiggy.schemas import OrderItemSnapshot, OrderPreviewOutput, OrderView
from twiggy.services.cart import (
    build_cart_view,
    load_user_cart,
    validate_cart_for_checkout,
)
from twiggy.services.preferences import record_order_preferences
from twiggy.services.simulator import compute_order_progress


def _order_to_view(
    db: Session,
    order: Order,
    *,
    restaurant_name: str | None = None,
    now: datetime | None = None,
    sim_speed: float | None = None,
) -> OrderView:
    """Serialize an Order ORM row with lazy simulator status."""
    name = restaurant_name
    if name is None:
        rest = db.get(Restaurant, order.restaurant_id)
        name = rest.name if rest is not None else order.restaurant_id

    progress = compute_order_progress(order, now=now, sim_speed=sim_speed)
    return OrderView(
        order_id=order.id,
        restaurant_id=order.restaurant_id,
        restaurant_name=name,
        status=progress.status,
        cancellable=progress.cancellable,
        items=[OrderItemSnapshot(**entry) for entry in order.items],
        subtotal=order.subtotal,
        delivery_fee=order.delivery_fee,
        total=order.total,
        eta_minutes=order.eta_minutes,
        minutes_remaining=progress.minutes_remaining,
        placed_at=normalize_utc(order.placed_at),
        cancelled_at=normalize_utc(order.cancelled_at)
        if order.cancelled_at is not None
        else None,
    )


def preview_order(
    db: Session,
    user: User,
    *,
    extra_diet: str | None = None,
    extra_allergens: list[str] | None = None,
    now: datetime | None = None,
) -> OrderPreviewOutput:
    """Validate cart, compute totals/ETA/warnings, and mint a confirmation_id."""
    cart = load_user_cart(db, user.id)
    validated_cart, restaurant, items = validate_cart_for_checkout(
        cart, user, extra_diet=extra_diet, extra_allergens=extra_allergens
    )
    cart_view = build_cart_view(db, user, validated_cart)
    cart_hash = compute_cart_hash(user.id, restaurant.id, items)

    confirmation = create_confirmation(
        db,
        user_id=user.id,
        cart_hash=cart_hash,
        total=cart_view.total,
        requires_high_value_ack=cart_view.requires_high_value_ack,
        now=now,
    )

    return OrderPreviewOutput(
        confirmation_id=confirmation.id,
        restaurant_id=restaurant.id,
        restaurant_name=restaurant.name,
        items=cart_view.items,
        subtotal=cart_view.subtotal,
        delivery_fee=cart_view.delivery_fee,
        total=cart_view.total,
        eta_minutes=cart_view.eta_minutes or 0,
        expires_at=normalize_utc(confirmation.expires_at),
        over_budget=cart_view.over_budget,
        requires_high_value_ack=cart_view.requires_high_value_ack,
        warnings=cart_view.warnings,
    )


def place_order(
    db: Session,
    user: User,
    *,
    confirmation_id: str,
    acknowledge_high_value: bool = False,
    extra_diet: str | None = None,
    extra_allergens: list[str] | None = None,
    now: datetime | None = None,
) -> OrderView:
    """Verify confirmation, re-validate cart, consume token atomically, and create Order."""
    get_usable_confirmation(
        db, user_id=user.id, confirmation_id=confirmation_id, now=now
    )
    cart = load_user_cart(db, user.id)
    if cart is None or not cart.items:
        raise TwiggyError(
            CART_CHANGED,
            "Your cart is empty since preview_order. Add items and preview again.",
            status_code=400,
        )
    validated_cart, restaurant, items = validate_cart_for_checkout(
        cart, user, extra_diet=extra_diet, extra_allergens=extra_allergens
    )
    cart_view = build_cart_view(db, user, validated_cart)
    cart_hash = compute_cart_hash(user.id, restaurant.id, items)

    confirmation = verify_confirmation_for_cart(
        db,
        user_id=user.id,
        confirmation_id=confirmation_id,
        current_cart_hash=cart_hash,
        current_total=cart_view.total,
        acknowledge_high_value=acknowledge_high_value,
        now=now,
    )

    placed_time = normalize_utc(now) if now is not None else utcnow()
    consume_confirmation_atomically(
        db,
        confirmation_id=confirmation.id,
        user_id=user.id,
        now=placed_time,
    )

    item_snapshots = [item.model_dump() for item in cart_view.items]
    order = Order(
        id=str(uuid.uuid4()),
        user_id=user.id,
        restaurant_id=restaurant.id,
        items=item_snapshots,
        subtotal=cart_view.subtotal,
        delivery_fee=cart_view.delivery_fee,
        total=cart_view.total,
        placed_at=placed_time,
        cancelled_at=None,
        eta_minutes=cart_view.eta_minutes or 0,
    )
    db.add(order)

    validated_cart.items.clear()
    validated_cart.restaurant_id = None
    record_order_preferences(
        db,
        user.id,
        restaurant_cuisine=restaurant.cuisine,
        dish_names=[item.name for item in cart_view.items],
    )
    db.flush()

    return _order_to_view(
        db, order, restaurant_name=restaurant.name, now=placed_time
    )


def track_order(
    db: Session,
    user: User,
    order_id: str | None = None,
    *,
    now: datetime | None = None,
    sim_speed: float | None = None,
) -> OrderView:
    """Fetch a user's order (or latest order) and compute simulated status."""
    if order_id and order_id.strip():
        order = db.scalar(
            select(Order).where(
                Order.id == order_id.strip(),
                Order.user_id == user.id,
            )
        )
    else:
        order = db.scalar(
            select(Order)
            .where(Order.user_id == user.id)
            .order_by(Order.placed_at.desc(), Order.id.desc())
        )
    if order is None:
        raise TwiggyError(NOT_FOUND, "Order not found.", status_code=404)
    return _order_to_view(db, order, now=now, sim_speed=sim_speed)


def list_orders(
    db: Session,
    user: User,
    *,
    now: datetime | None = None,
    sim_speed: float | None = None,
) -> list[OrderView]:
    """List all orders belonging to the authenticated user (newest first)."""
    rows = list(
        db.scalars(
            select(Order)
            .where(Order.user_id == user.id)
            .order_by(Order.placed_at.desc())
        ).all()
    )
    if not rows:
        return []
    rest_ids = {row.restaurant_id for row in rows}
    restaurants = {
        r.id: r.name
        for r in db.scalars(select(Restaurant).where(Restaurant.id.in_(rest_ids))).all()
    }
    return [
        _order_to_view(
            db,
            row,
            restaurant_name=restaurants.get(row.restaurant_id, row.restaurant_id),
            now=now,
            sim_speed=sim_speed,
        )
        for row in rows
    ]


def cancel_order(
    db: Session,
    user: User,
    order_id: str,
    *,
    now: datetime | None = None,
    sim_speed: float | None = None,
) -> OrderView:
    """Cancel a user's order if it has not yet reached PREPARING."""
    clean_id = (order_id or "").strip()
    order = db.scalar(
        select(Order).where(
            Order.id == clean_id,
            Order.user_id == user.id,
        )
    )
    if order is None:
        raise TwiggyError(NOT_FOUND, "Order not found.", status_code=404)

    check_time = normalize_utc(now) if now is not None else utcnow()
    progress = compute_order_progress(order, now=check_time, sim_speed=sim_speed)
    if not progress.cancellable:
        raise TwiggyError(
            NOT_CANCELLABLE,
            f"Order cannot be cancelled in status '{progress.status}'.",
            status_code=400,
        )

    order.cancelled_at = check_time
    db.flush()
    return _order_to_view(db, order, now=check_time, sim_speed=sim_speed)
