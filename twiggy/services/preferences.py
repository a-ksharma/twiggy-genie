"""Cross-session user preference memory service (G2).

How this works / why:
- Stores soft, non-safety user preferences (`favorite_cuisines`, `disliked_items`,
  `spice_preference`, `notes`, `recent_dishes`, `order_count`) in the
  `user_preferences` Postgres table scoped 1:1 by `user_id`.
- Learns automatically in two deterministic, zero-LLM-cost ways:
  1. Explicit memory statements in chat (`"remember I prefer mild spice"`,
     `"I dislike mushrooms"`, `"I love South Indian food"`).
  2. Completed orders in `place_order()` (records the ordered restaurant's
     cuisine and dish names).
- Injected into Genie's system prompt only when non-empty, and treated strictly
  as soft defaults: current-turn instructions always win, and hard profile
  guardrails (`diet`, `allergens`, `budget`) in `twiggy/policy/` are never relaxed.
"""

from __future__ import annotations

import re
import weakref

from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from twiggy.errors import VALIDATION_ERROR, TwiggyError
from twiggy.models import UserPreference, utcnow
from twiggy.schemas import UserPreferenceResponse

_TABLE_READY_ENGINES: weakref.WeakSet[object] = weakref.WeakSet()


def ensure_preferences_table(db: Session) -> None:
    """Ensure `user_preferences` exists on Postgres/SQLite in a committed DDL txn."""
    bind = db.get_bind()
    engine_obj = getattr(bind, "engine", bind)
    if engine_obj in _TABLE_READY_ENGINES:
        return
    with engine_obj.begin() as ddl_conn:
        ddl_conn.execute(CreateTable(UserPreference.__table__, if_not_exists=True))
    _TABLE_READY_ENGINES.add(engine_obj)

SUPPORTED_CUISINES: tuple[str, ...] = (
    "Biryani",
    "Chinese",
    "Desserts",
    "Healthy",
    "North Indian",
    "Seafood",
    "South Indian",
    "Street Food",
)
_CUISINE_BY_LOWER: dict[str, str] = {c.lower(): c for c in SUPPORTED_CUISINES}
VALID_SPICE_PREFS: tuple[str, ...] = ("mild", "medium", "spicy")

MAX_CUISINES = 5
MAX_DISLIKES = 8
MAX_NOTES = 8
MAX_RECENT_DISHES = 6

_REMEMBER_RE = re.compile(
    r"\b(?:remember(?:\s+that)?|note(?:\s+that)?|keep\s+in\s+mind(?:\s+that)?|from\s+now\s+on|yaad\s+rakh(?:na)?(?:\s+ki)?)\s*[:,]?\s*(.+)",
    re.IGNORECASE,
)
_DISLIKE_RE = re.compile(
    r"\b(?:i\s+(?:really\s+)?(?:hate|dislike|avoid)|i\s+don't\s+like|i\s+do\s+not\s+like|no\s+more|mujhe\s+nahi\s+pasand)\s+([a-z][a-z\s-]{1,28})",
    re.IGNORECASE,
)
_HINGLISH_DISLIKE_RE = re.compile(
    r"\bmujhe\s+([a-z][a-z\s-]{1,24}?)\s+(?:nahi|bilkul\s+nahi)\s+pasand\b",
    re.IGNORECASE,
)
_MILD_PREF_RE = re.compile(
    r"(?:\b(?:prefer|like|want|keep\s+it|make\s+it|remember.*)\b.*\b(?:mild|not\s+spicy|less\s+spicy|low\s+spice)\b)|(?:\b(?:kam\s+mirch|kam\s+teekha|halka\s+mirch|halka\s+khana)\b)",
    re.IGNORECASE,
)
_SPICY_PREF_RE = re.compile(
    r"(?:\b(?:i\s+(?:usually\s+|always\s+)?prefer|i\s+(?:really\s+)?love|remember.*)\b.*\b(?:spicy|extra\s+spicy)\b)|(?:\b(?:zyada\s+teekha|teekha\s+pasand|mirchi\s+pasand)\b)",
    re.IGNORECASE,
)
_MEDIUM_PREF_RE = re.compile(
    r"\b(?:prefer|like|remember.*)\b.*\bmedium\s+spice\b",
    re.IGNORECASE,
)
_CUISINE_CUE_RE = re.compile(
    r"\b(?:love|like|prefer|favorite(?:\s+cuisine)?(?:\s+is)?|enjoy|remember|pasand|yaad\s+rakh(?:na)?)\b",
    re.IGNORECASE,
)


def _dedupe_keep_order(items: list[str], limit: int) -> list[str]:
    """Deduplicate strings case-insensitively while preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        clean = " ".join(str(raw).split()).strip()
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(clean)
        if len(out) >= limit:
            break
    return out


def _normalize_cuisines(cuisines: list[str]) -> list[str]:
    """Normalize cuisine names against the 8 dataset cuisines when recognized."""
    out: list[str] = []
    for item in cuisines:
        clean = " ".join(item.split()).strip()
        if not clean:
            continue
        canonical = _CUISINE_BY_LOWER.get(clean.lower(), clean[:40])
        out.append(canonical)
    return _dedupe_keep_order(out, MAX_CUISINES)


def _to_response(row: UserPreference | None) -> UserPreferenceResponse:
    """Serialize UserPreference ORM row or empty default."""
    if row is None:
        return UserPreferenceResponse()
    return UserPreferenceResponse(
        favorite_cuisines=list(row.favorite_cuisines or []),
        disliked_items=list(row.disliked_items or []),
        spice_preference=row.spice_preference,  # type: ignore[arg-type]
        notes=list(row.notes or []),
        recent_dishes=list(row.recent_dishes or []),
        order_count=int(row.order_count or 0),
        updated_at=row.updated_at,
    )


def _get_or_create_row(db: Session, user_id: str) -> UserPreference:
    """Fetch existing preference row or create a blank one."""
    ensure_preferences_table(db)
    row = db.get(UserPreference, user_id)
    if row is None:
        row = UserPreference(
            user_id=user_id,
            favorite_cuisines=[],
            disliked_items=[],
            spice_preference=None,
            notes=[],
            recent_dishes=[],
            order_count=0,
        )
        db.add(row)
        db.flush()
    return row


def get_user_preferences(db: Session, user_id: str) -> UserPreferenceResponse:
    """Return saved preferences for `user_id` (empty defaults if never set)."""
    ensure_preferences_table(db)
    return _to_response(db.get(UserPreference, user_id))


def update_user_preferences(
    db: Session,
    user_id: str,
    *,
    favorite_cuisines: list[str] | None = None,
    disliked_items: list[str] | None = None,
    spice_preference: str | None = None,
    clear_spice_preference: bool = False,
    notes: list[str] | None = None,
) -> UserPreferenceResponse:
    """Apply validated partial updates to a user's persistent preference memory."""
    row = _get_or_create_row(db, user_id)
    if favorite_cuisines is not None:
        row.favorite_cuisines = _normalize_cuisines(favorite_cuisines)
    if disliked_items is not None:
        row.disliked_items = _dedupe_keep_order(
            [item[:40] for item in disliked_items], MAX_DISLIKES
        )
    if clear_spice_preference:
        row.spice_preference = None
    elif spice_preference is not None:
        clean_spice = spice_preference.strip().lower()
        if clean_spice not in VALID_SPICE_PREFS:
            raise TwiggyError(
                VALIDATION_ERROR,
                f"Invalid spice_preference '{spice_preference}'. Use mild, medium, or spicy.",
                status_code=400,
            )
        row.spice_preference = clean_spice
    if notes is not None:
        row.notes = _dedupe_keep_order([n[:100] for n in notes], MAX_NOTES)

    row.updated_at = utcnow()
    db.flush()
    return _to_response(row)


def clear_user_preferences(db: Session, user_id: str) -> UserPreferenceResponse:
    """Reset all learned preferences for `user_id`."""
    ensure_preferences_table(db)
    row = db.get(UserPreference, user_id)
    if row is not None:
        db.delete(row)
        db.flush()
    return UserPreferenceResponse()


def record_order_preferences(
    db: Session,
    user_id: str,
    *,
    restaurant_cuisine: str,
    dish_names: list[str],
) -> None:
    """Reinforce favorite cuisines and recent dishes when an order is placed."""
    row = _get_or_create_row(db, user_id)
    cuisines = _normalize_cuisines([restaurant_cuisine, *list(row.favorite_cuisines or [])])
    recent = _dedupe_keep_order(
        [*dish_names, *list(row.recent_dishes or [])], MAX_RECENT_DISHES
    )
    row.favorite_cuisines = cuisines
    row.recent_dishes = recent
    row.order_count = int(row.order_count or 0) + 1
    row.updated_at = utcnow()
    db.flush()


def learn_preferences_from_message(db: Session, user_id: str, message: str) -> bool:
    """Extract explicit soft preferences from a user's chat turn without LLM calls.

    Returns True if any preference field was updated.
    """
    text = " ".join((message or "").split()).strip()
    if not text:
        return False

    lower = text.lower()
    changed = False
    new_cuisines: list[str] = []
    new_dislikes: list[str] = []
    new_notes: list[str] = []
    new_spice: str | None = None

    # 1. Explicit "remember ..." statements
    rem_match = _REMEMBER_RE.search(text)
    if rem_match:
        snippet = rem_match.group(1).strip(" .!?")
        for sep in (". ", "; ", " and now ", " so "):
            if sep in snippet.lower():
                idx = snippet.lower().index(sep)
                snippet = snippet[:idx].strip(" .!?")
        if snippet and len(snippet) >= 4:
            new_notes.append(snippet[:90])

    # 2. Cuisine likes (only when accompanied by preference cue)
    if _CUISINE_CUE_RE.search(text):
        for cuisine_lower, canonical in _CUISINE_BY_LOWER.items():
            if re.search(rf"\b{re.escape(cuisine_lower)}\b", lower):
                new_cuisines.append(canonical)

    # 3. Spice preference
    if _MILD_PREF_RE.search(text):
        new_spice = "mild"
    elif _MEDIUM_PREF_RE.search(text):
        new_spice = "medium"
    elif _SPICY_PREF_RE.search(text):
        new_spice = "spicy"

    # 4. Disliked ingredients / items (soft preference, e.g. "I dislike mushrooms" / "mujhe mushroom nahi pasand")
    for pattern in (_DISLIKE_RE, _HINGLISH_DISLIKE_RE):
        for match in pattern.finditer(text):
            phrase = match.group(1).strip(" .,!?;:")
            for stop in (" and ", " or ", " aur ", " because ", " so ", " today ", " right now"):
                if stop in phrase.lower():
                    phrase = phrase[: phrase.lower().index(stop)].strip()
            words = phrase.split()
            if 1 <= len(words) <= 3 and words[0].lower() not in ("that", "this", "it", "waiting", "ye", "woh"):
                new_dislikes.append(phrase.lower())

    if not (new_cuisines or new_dislikes or new_notes or new_spice):
        return False

    row = _get_or_create_row(db, user_id)
    if new_cuisines:
        merged_cuisines = _normalize_cuisines([*new_cuisines, *list(row.favorite_cuisines or [])])
        if merged_cuisines != list(row.favorite_cuisines or []):
            row.favorite_cuisines = merged_cuisines
            changed = True
    if new_dislikes:
        merged_dislikes = _dedupe_keep_order(
            [*new_dislikes, *list(row.disliked_items or [])], MAX_DISLIKES
        )
        if merged_dislikes != list(row.disliked_items or []):
            row.disliked_items = merged_dislikes
            changed = True
    if new_spice and new_spice != row.spice_preference:
        row.spice_preference = new_spice
        changed = True
    if new_notes:
        merged_notes = _dedupe_keep_order([*new_notes, *list(row.notes or [])], MAX_NOTES)
        if merged_notes != list(row.notes or []):
            row.notes = merged_notes
            changed = True

    if changed:
        row.updated_at = utcnow()
        db.flush()
    return changed


def format_preference_memory(prefs: UserPreferenceResponse | dict | None) -> str:
    """Format preference memory as a compact one-line prompt hint (or empty string)."""
    if prefs is None:
        return ""
    if isinstance(prefs, dict):
        cuisines = prefs.get("favorite_cuisines") or []
        dislikes = prefs.get("disliked_items") or []
        spice = prefs.get("spice_preference")
        notes = prefs.get("notes") or []
        recent = prefs.get("recent_dishes") or []
    else:
        cuisines = prefs.favorite_cuisines
        dislikes = prefs.disliked_items
        spice = prefs.spice_preference
        notes = prefs.notes
        recent = prefs.recent_dishes

    parts: list[str] = []
    if spice:
        parts.append(f"spice={spice}")
    if cuisines:
        parts.append(f"likes={', '.join(cuisines[:3])}")
    if dislikes:
        parts.append(f"avoid={', '.join(dislikes[:4])}")
    if recent:
        parts.append(f"recent={', '.join(recent[:3])}")
    if notes:
        parts.append(f"notes={'; '.join(notes[:2])}")
    return " | ".join(parts)
