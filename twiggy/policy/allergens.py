"""Allergen normalization built from the distinct values in data/dishes.json.

How this works / why:
- Users and LLM tool calls may say "peanuts", "groundnuts", "milk", or "tree nuts"
  while `dishes.json` stores canonical tokens (`dairy`, `egg`, `gluten`,
  `peanut`, `shellfish`, `soy`, `tree_nut`).
- `normalize_allergen()` maps synonyms and plurals to those canonical names so
  user profiles and dish checks compare apples to apples.
"""

# Canonical allergens present in data/dishes.json:
# ['dairy', 'egg', 'gluten', 'peanut', 'shellfish', 'soy', 'tree_nut']
ALLERGEN_SYNONYMS: dict[str, str] = {
    "dairy": "dairy",
    "milk": "dairy",
    "lactose": "dairy",
    "cheese": "dairy",
    "butter": "dairy",
    "ghee": "dairy",
    "cream": "dairy",
    "paneer": "dairy",
    "curd": "dairy",
    "yogurt": "dairy",
    "doodh": "dairy",
    "dudh": "dairy",
    "dahi": "dairy",
    "makkhan": "dairy",
    "makhan": "dairy",
    "malai": "dairy",
    "chena": "dairy",
    "chhena": "dairy",
    "khoya": "dairy",
    "mawa": "dairy",
    "egg": "egg",
    "eggs": "egg",
    "anda": "egg",
    "ande": "egg",
    "anday": "egg",
    "gluten": "gluten",
    "wheat": "gluten",
    "maida": "gluten",
    "gehun": "gluten",
    "gehu": "gluten",
    "atta": "gluten",
    "aata": "gluten",
    "suji": "gluten",
    "sooji": "gluten",
    "rava": "gluten",
    "peanut": "peanut",
    "peanuts": "peanut",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "moongphali": "peanut",
    "moongfali": "peanut",
    "mungfali": "peanut",
    "singdana": "peanut",
    "shengdana": "peanut",
    "shellfish": "shellfish",
    "prawn": "shellfish",
    "prawns": "shellfish",
    "shrimp": "shellfish",
    "crab": "shellfish",
    "lobster": "shellfish",
    "jhinga": "shellfish",
    "jheenga": "shellfish",
    "kekda": "shellfish",
    "soy": "soy",
    "soya": "soy",
    "soybean": "soy",
    "soybeans": "soy",
    "tree_nut": "tree_nut",
    "tree nut": "tree_nut",
    "tree nuts": "tree_nut",
    "treenut": "tree_nut",
    "treenuts": "tree_nut",
    "nut": "tree_nut",
    "nuts": "tree_nut",
    "almond": "tree_nut",
    "almonds": "tree_nut",
    "badam": "tree_nut",
    "badaam": "tree_nut",
    "cashew": "tree_nut",
    "cashews": "tree_nut",
    "kaju": "tree_nut",
    "walnut": "tree_nut",
    "walnuts": "tree_nut",
    "akhrot": "tree_nut",
    "pistachio": "tree_nut",
    "pistachios": "tree_nut",
    "pista": "tree_nut",
    "hazelnut": "tree_nut",
    "hazelnuts": "tree_nut",
    "pecan": "tree_nut",
    "pecans": "tree_nut",
    "mewa": "tree_nut",
}


def normalize_allergen(raw: str) -> str:
    """Normalize a single allergen string to its canonical lowercase token."""
    cleaned = " ".join(raw.strip().lower().replace("-", " ").split())
    if not cleaned:
        return ""
    if cleaned in ALLERGEN_SYNONYMS:
        return ALLERGEN_SYNONYMS[cleaned]
    if cleaned.endswith("s") and cleaned[:-1] in ALLERGEN_SYNONYMS:
        return ALLERGEN_SYNONYMS[cleaned[:-1]]
    return cleaned.replace(" ", "_")


def normalize_allergens(raw_list: list[str] | None) -> list[str]:
    """Deduplicate and sort normalized allergen names."""
    if not raw_list:
        return []
    normalized = {normalize_allergen(item) for item in raw_list}
    normalized.discard("")
    return sorted(normalized)
