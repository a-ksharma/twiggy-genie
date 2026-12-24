"""Server-side dish eligibility, allergen second-net, and restaurant/cart checks.

How this works / why:
- Single enforcement point called by catalog search, menus, cart mutations,
  preview_order, and place_order so no caller can sneak in an unsafe dish.
- Combines dataset `dish.allergens` with a word-boundary scan of `dish.name`
  (the "second net" from guardrails) so obvious allergens like "Peanut Chikki"
  or "Butter Chicken" are caught even if metadata were ever incomplete.
- Also enforces open-restaurant rules and quantity/cart-size bounds.
"""

from dataclasses import dataclass
import re

from twiggy.config import get_settings
from twiggy.errors import (
    ALLERGEN_CONFLICT,
    DIET_CONFLICT,
    RESTAURANT_CLOSED,
    VALIDATION_ERROR,
    TwiggyError,
)
from twiggy.models import Dish, Restaurant
from twiggy.policy.allergens import ALLERGEN_SYNONYMS, normalize_allergens
from twiggy.policy.diet import dish_matches_diet, stricter_diet

_WORD_RE = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class DishCheckResult:
    """Result of evaluating a single dish against a user's dietary/allergen rules."""

    eligible: bool
    error_code: str | None = None
    reason: str | None = None


def effective_allergens(
    profile_allergens: list[str] | None,
    extra_allergens: list[str] | None = None,
) -> list[str]:
    """Union of saved profile allergens and stricter per-request exclusions."""
    combined = list(profile_allergens or []) + list(extra_allergens or [])
    return normalize_allergens(combined)


def dish_name_allergens(dish_name: str) -> set[str]:
    """Extract canonical allergens implied by obvious words in a dish name."""
    words = _WORD_RE.findall(dish_name.lower())
    found: set[str] = set()
    for idx, word in enumerate(words):
        if word in ALLERGEN_SYNONYMS:
            found.add(ALLERGEN_SYNONYMS[word])
        elif len(word) > 3 and word.endswith("s") and word[:-1] in ALLERGEN_SYNONYMS:
            found.add(ALLERGEN_SYNONYMS[word[:-1]])
        if idx + 1 < len(words):
            bigram = f"{word} {words[idx + 1]}"
            if bigram in ALLERGEN_SYNONYMS:
                found.add(ALLERGEN_SYNONYMS[bigram])
    return found


def dish_effective_allergens(dish: Dish) -> set[str]:
    """Combine explicit dish allergen tags with name-based allergen detection."""
    tagged = set(normalize_allergens(list(dish.allergens or [])))
    from_name = dish_name_allergens(dish.name)
    return tagged | from_name


def check_dish(
    user_diet: str,
    user_allergens: list[str] | None,
    dish: Dish,
    *,
    extra_diet: str | None = None,
    extra_allergens: list[str] | None = None,
) -> DishCheckResult:
    """Verify whether a dish is safe and diet-compatible for a user."""
    blocked_allergens = set(effective_allergens(user_allergens, extra_allergens))
    dish_allergens = dish_effective_allergens(dish)
    conflicts = sorted(blocked_allergens & dish_allergens)
    if conflicts:
        joined = ", ".join(conflicts)
        return DishCheckResult(
            eligible=False,
            error_code=ALLERGEN_CONFLICT,
            reason=f"'{dish.name}' contains blocked allergen(s): {joined}.",
        )

    eff_diet = stricter_diet(user_diet, extra_diet)
    diet_ok, diet_reason = dish_matches_diet(dish, eff_diet)
    if not diet_ok:
        return DishCheckResult(
            eligible=False,
            error_code=DIET_CONFLICT,
            reason=diet_reason,
        )

    return DishCheckResult(eligible=True)


def ensure_restaurant_open(restaurant: Restaurant) -> None:
    """Raise RESTAURANT_CLOSED if a restaurant is not accepting orders."""
    if not restaurant.is_open:
        raise TwiggyError(
            RESTAURANT_CLOSED,
            f"{restaurant.name} ({restaurant.id}) is currently closed and cannot take orders.",
            status_code=400,
        )


def validate_item_quantity(quantity: int) -> None:
    """Enforce allowed line-item quantity bounds (0 removes; 1..max_qty_per_item adds)."""
    max_qty = get_settings().max_qty_per_item
    if quantity < 0 or quantity > max_qty:
        raise TwiggyError(
            VALIDATION_ERROR,
            f"Quantity must be between 0 and {max_qty} per item.",
            status_code=400,
        )
