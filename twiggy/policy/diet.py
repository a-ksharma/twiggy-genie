"""Diet ladder normalization and dish-compatibility rules.

How this works / why:
- Encodes the dataset diet hierarchy (`nonveg` < `eggetarian` < `veg` < `jain`)
  in pure Python so REST routes, MCP tools, and Genie enforce the exact same
  rules regardless of what an LLM prompt asks for.
- `stricter_diet()` merges a user's saved profile diet with any per-request
  constraint (e.g. `veg_only=True` or "I'm vegetarian") by always picking the
  stricter level — it never relaxes the user's saved dietary profile.
"""

from twiggy.errors import VALIDATION_ERROR, TwiggyError
from twiggy.models import Dish

# Higher integer = stricter dietary rule.
DIET_STRICTNESS: dict[str, int] = {
    "nonveg": 0,
    "eggetarian": 1,
    "veg": 2,
    "jain": 3,
}

_DIET_ALIASES: dict[str, str] = {
    "nonveg": "nonveg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
    "mansahari": "nonveg",
    "eggetarian": "eggetarian",
    "egg": "eggetarian",
    "anda": "eggetarian",
    "veg": "veg",
    "vegetarian": "veg",
    "shakahari": "veg",
    "shudh veg": "veg",
    "shuddh veg": "veg",
    "jain": "jain",
}


def normalize_diet_level(raw_diet: str) -> str:
    """Normalize a diet label to one of jain, veg, eggetarian, or nonveg."""
    cleaned = raw_diet.strip().lower()
    if cleaned not in _DIET_ALIASES:
        allowed = ", ".join(DIET_STRICTNESS.keys())
        raise TwiggyError(
            VALIDATION_ERROR,
            f"Invalid diet '{raw_diet}'. Supported diets: {allowed}.",
            status_code=400,
        )
    return _DIET_ALIASES[cleaned]


def stricter_diet(profile_diet: str, override_diet: str | None = None) -> str:
    """Return the stricter of profile_diet and an optional request override."""
    base = normalize_diet_level(profile_diet)
    if not override_diet or not override_diet.strip():
        return base
    override = normalize_diet_level(override_diet)
    return override if DIET_STRICTNESS[override] > DIET_STRICTNESS[base] else base


def dish_matches_diet(dish: Dish, effective_diet: str) -> tuple[bool, str | None]:
    """Check whether a dish satisfies the effective diet on the diet ladder."""
    diet = normalize_diet_level(effective_diet)
    if diet == "jain":
        if dish.veg_type == "veg" and dish.jain_friendly:
            return True, None
        return (
            False,
            f"'{dish.name}' is not Jain-friendly (veg_type={dish.veg_type}, jain_friendly={dish.jain_friendly}).",
        )
    if diet == "veg":
        if dish.veg_type == "veg":
            return True, None
        return False, f"'{dish.name}' is {dish.veg_type}, not suitable for a veg diet."
    if diet == "eggetarian":
        if dish.veg_type in ("veg", "egg"):
            return True, None
        return (
            False,
            f"'{dish.name}' is {dish.veg_type}, not suitable for an eggetarian diet.",
        )
    return True, None
