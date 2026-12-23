"""Shopping cart service enforcing single-restaurant and guardrail policies.

How this works / why:
- Scopes every cart operation strictly to `user.id` (`carts.user_id` is PK).
- Enforces closed-restaurant rejection, dish-level diet/allergen guardrails,
  single-restaurant cart integrity (`CART_RESTAURANT_MISMATCH` unless
  `replace_cart=True`), and item quantity/cart-size bounds.
- Re-validates ALL items in the cart on mutation and checkout so profile edits
  or restaurant closures cannot leave unsafe items orderable.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from twiggy.config import get_settings
from twiggy.errors import (
    CART_RESTAURANT_MISMATCH,
    NOT_FOUND,
    VALIDATION_ERROR,
    TwiggyError,
)
from twiggy.models import Cart, CartItem, Dish, Restaurant, User
from twiggy.policy.checks import (
    check_dish,
    ensure_restaurant_open,
    validate_item_quantity,
)
from twiggy.schemas import CartItemView, CartView
from twiggy.services.eta import compute_delivery_eta, get_user_point


def load_user_cart(db: Session, user_id: str) -> Cart | None:
    """Fetch a user's cart with eagerly loaded items, dishes, and restaurant."""
    stmt = (
        select(Cart)
        .options(
            selectinload(Cart.items).selectinload(CartItem.dish).selectinload(Dish.restaurant)
        )
        .where(Cart.user_id == user_id)
    )
    return db.scalar(stmt)


def validate_cart_for_checkout(
    cart: Cart | None,
    user: User,
    *,
    extra_diet: str | None = None,
    extra_allergens: list[str] | None = None,
) -> tuple[Cart, Restaurant, list[CartItem]]:
    """Verify cart is non-empty, restaurant is open, and every dish passes guardrails."""
    if cart is None or not cart.items:
        raise TwiggyError(
            VALIDATION_ERROR,
            "Your cart is empty. Add at least one dish first.",
            status_code=400,
        )

    items = sorted(cart.items, key=lambda item: item.dish_id)
    restaurant = items[0].dish.restaurant
    ensure_restaurant_open(restaurant)

    for item in items:
        if item.dish.restaurant_id != restaurant.id:
            raise TwiggyError(
                CART_RESTAURANT_MISMATCH,
                "Cart contains dishes from multiple restaurants.",
                status_code=400,
            )
        check = check_dish(
            user.diet,
            list(user.allergens or []),
            item.dish,
            extra_diet=extra_diet,
            extra_allergens=extra_allergens,
        )
        if not check.eligible:
            raise TwiggyError(
                check.error_code or VALIDATION_ERROR,
                check.reason or f"Dish '{item.dish.name}' is not eligible.",
                status_code=400,
            )

    return cart, restaurant, items


def build_cart_view(db: Session, user: User, cart: Cart | None) -> CartView:
    """Compute itemized totals, delivery fee, ETA, and budget/high-value warnings."""
    if cart is None or not cart.items:
        return CartView(
            items=[],
            item_count=0,
            subtotal=0,
            delivery_fee=0,
            total=0,
        )

    settings = get_settings()
    items = sorted(cart.items, key=lambda item: item.dish_id)
    restaurant = items[0].dish.restaurant
    user_lat, user_lng = get_user_point(db, user)

    item_views: list[CartItemView] = []
    subtotal = 0
    item_count = 0
    max_prep = 0
    warnings: list[str] = []

    if not restaurant.is_open:
        warnings.append(f"{restaurant.name} is currently closed and cannot take orders.")

    for item in items:
        dish = item.dish
        line_total = int(dish.price) * int(item.qty)
        subtotal += line_total
        item_count += int(item.qty)
        max_prep = max(max_prep, int(dish.prep_minutes))

        check = check_dish(user.diet, list(user.allergens or []), dish)
        if not check.eligible and check.reason:
            warnings.append(check.reason)

        item_views.append(
            CartItemView(
                dish_id=dish.id,
                name=dish.name,
                quantity=int(item.qty),
                unit_price=int(dish.price),
                line_total=line_total,
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                spice_level=dish.spice_level,
                allergens=list(dish.allergens or []),
                prep_minutes=int(dish.prep_minutes),
            )
        )

    delivery_fee = int(settings.delivery_fee_rupees)
    total = subtotal + delivery_fee
    eta_minutes, _ = compute_delivery_eta(
        max_prep, restaurant.lat, restaurant.lng, user_lat, user_lng
    )

    over_budget = user.budget is not None and total > int(user.budget)
    if over_budget:
        warnings.append(
            f"Order total ₹{total} exceeds your budget of ₹{user.budget}."
        )

    requires_high_value_ack = total > int(settings.high_value_threshold)
    if requires_high_value_ack:
        warnings.append(
            f"Order total ₹{total} exceeds ₹{settings.high_value_threshold}; explicit confirmation is required."
        )

    return CartView(
        restaurant_id=restaurant.id,
        restaurant_name=restaurant.name,
        is_open=restaurant.is_open,
        items=item_views,
        item_count=item_count,
        subtotal=subtotal,
        delivery_fee=delivery_fee,
        total=total,
        eta_minutes=eta_minutes,
        over_budget=over_budget,
        requires_high_value_ack=requires_high_value_ack,
        warnings=warnings,
    )


def view_cart(db: Session, user: User) -> CartView:
    """Return the authenticated user's current cart view."""
    cart = load_user_cart(db, user.id)
    return build_cart_view(db, user, cart)


def set_cart_item(
    db: Session,
    user: User,
    *,
    dish_id: str,
    quantity: int = 1,
    replace_cart: bool = False,
    extra_diet: str | None = None,
    extra_allergens: list[str] | None = None,
) -> CartView:
    """Set quantity for a dish in the user's cart (quantity=0 removes the item)."""
    validate_item_quantity(quantity)
    clean_dish_id = dish_id.strip().upper()
    dish = db.scalar(
        select(Dish)
        .options(selectinload(Dish.restaurant))
        .where(Dish.id == clean_dish_id)
    )
    if dish is None:
        raise TwiggyError(
            NOT_FOUND, f"Dish '{dish_id}' not found.", status_code=404
        )

    cart = load_user_cart(db, user.id)

    if quantity == 0:
        if cart is not None:
            remaining = [item for item in cart.items if item.dish_id != dish.id]
            if len(remaining) != len(cart.items):
                cart.items[:] = remaining
                if not remaining:
                    cart.restaurant_id = None
                db.flush()
        return build_cart_view(db, user, cart)

    ensure_restaurant_open(dish.restaurant)
    check = check_dish(
        user.diet,
        list(user.allergens or []),
        dish,
        extra_diet=extra_diet,
        extra_allergens=extra_allergens,
    )
    if not check.eligible:
        raise TwiggyError(
            check.error_code or VALIDATION_ERROR,
            check.reason or f"Dish '{dish.name}' cannot be added.",
            status_code=400,
        )

    if cart is None:
        cart = Cart(user_id=user.id, restaurant_id=dish.restaurant_id)
        db.add(cart)
        db.flush()

    if cart.items and cart.restaurant_id != dish.restaurant_id:
        if not replace_cart:
            raise TwiggyError(
                CART_RESTAURANT_MISMATCH,
                (
                    f"Your cart already has items from restaurant {cart.restaurant_id}. "
                    f"Pass replace_cart=true to replace it with {dish.restaurant.name}."
                ),
                status_code=400,
            )
        cart.items.clear()
        cart.restaurant_id = dish.restaurant_id
        db.flush()

    cart.restaurant_id = dish.restaurant_id
    existing_item = next(
        (item for item in cart.items if item.dish_id == dish.id), None
    )
    if existing_item is not None:
        existing_item.qty = int(quantity)
    else:
        max_distinct = get_settings().max_distinct_cart_items
        if len(cart.items) >= max_distinct:
            raise TwiggyError(
                VALIDATION_ERROR,
                f"Cart cannot exceed {max_distinct} distinct items.",
                status_code=400,
            )
        new_item = CartItem(cart_id=cart.user_id, dish_id=dish.id, qty=int(quantity))
        new_item.dish = dish
        cart.items.append(new_item)

    db.flush()
    # Re-validate the entire cart so prior items cannot violate updated rules.
    validate_cart_for_checkout(
        cart, user, extra_diet=extra_diet, extra_allergens=extra_allergens
    )
    return build_cart_view(db, user, cart)


def clear_cart(db: Session, user: User) -> CartView:
    """Remove all items from the user's cart."""
    cart = load_user_cart(db, user.id)
    if cart is not None and cart.items:
        cart.items.clear()
        cart.restaurant_id = None
        db.flush()
    return build_cart_view(db, user, cart)
